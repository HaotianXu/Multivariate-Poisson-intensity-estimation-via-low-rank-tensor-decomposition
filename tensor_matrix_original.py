"""Local-basis Matrix/Tensor — ORIGINAL aggregation.

Per (s, m), aggregate the per-cluster B-tensor of shape (m^|c_0|, ..., m^|c_{s-1}|)
directly. Oracle CV recomputes the full einsum y_hat = b'^T B_soft b for every
(gamma, fold) pair.

Entry point: fit_local_basis_all(...) — runs both s=2 (matrix) and s>=3
(sample-split tensor) for every (s, m), returning errs/times/meta dicts keyed
by 'local_s{s}_m{m}'.
"""

from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from numpy.linalg import svd

from common import (
    cluster_basis_eval, greedy_corr_clustering, soft_svt, matricize,
    matrix_estimate_on_grid, tensor_estimate_on_grid, select_tucker_ranks,
    select_gamma_frobenius, relative_L2,
    make_fold_partition, make_three_way_partition,
    B_AGG_CHUNK,
)


def aggregate_B_per_partition(X_events: np.ndarray, process_ids: np.ndarray,
                                clusters: List[List[int]], m: int,
                                process_partition: np.ndarray,
                                n_partitions: int,
                                chunk: int = B_AGG_CHUNK
                                ) -> Tuple[List[np.ndarray], np.ndarray]:
    """For each partition g, return B_g = (1/|g|) * sum_{i in g} T_i.
    Counts are over PROCESSES — empty processes still divide.
    """
    s = len(clusters)
    dims = tuple(m ** len(c) for c in clusters)
    B = [np.zeros(dims) for _ in range(n_partitions)]
    counts = np.bincount(process_partition, minlength=n_partitions).astype(int)

    if X_events.shape[0] == 0:
        for g in range(n_partitions):
            if counts[g] > 0:
                B[g] /= float(counts[g])
        return B, counts

    event_groups = process_partition[process_ids]
    labels = "abcdefghij"[:s]
    estr = ",".join(f"n{labels[j]}" for j in range(s)) + "->" + labels

    for g in range(n_partitions):
        mask = event_groups == g
        if not mask.any():
            continue
        Xg = X_events[mask]
        for s0 in range(0, Xg.shape[0], chunk):
            Xc = Xg[s0:s0 + chunk]
            Ps = [cluster_basis_eval(Xc, c, m) for c in clusters]
            B[g] += np.einsum(estr, *Ps, optimize=True)
    for g in range(n_partitions):
        if counts[g] > 0:
            B[g] /= float(counts[g])
    return B, counts


def select_gamma_oracle(B_folds: List[np.ndarray], counts: np.ndarray,
                          clusters: List[List[int]], m: int,
                          gammas: np.ndarray, lam_true: Callable,
                          probe: np.ndarray) -> float:
    k = len(B_folds)
    total_n = float(counts.sum())
    y_true = lam_true(probe)
    P1 = cluster_basis_eval(probe, clusters[0], m)
    P2 = cluster_basis_eval(probe, clusters[1], m)
    best_gamma = float(gammas[0])
    best_score = float("inf")
    for gamma in gammas:
        scores = []
        for t in range(k):
            train_w = total_n - counts[t]
            if train_w <= 0:
                continue
            num = np.zeros_like(B_folds[0])
            for j in range(k):
                if j == t:
                    continue
                num += counts[j] * B_folds[j]
            B_train = num / train_w
            B_soft = soft_svt(B_train, float(gamma))
            y_hat = np.maximum(np.einsum("bi,ij,bj->b", P1, B_soft, P2), 0.0)
            scores.append(relative_L2(y_hat, y_true))
        score = float(np.mean(scores)) if scores else float("inf")
        if score < best_score:
            best_score = score
            best_gamma = float(gamma)
    return best_gamma


def fit_local_basis_all(X: np.ndarray, pids: np.ndarray, n_processes: int,
                          D: int, m_values: Tuple[int, ...],
                          corr: np.ndarray,
                          lam_true: Callable, grid: np.ndarray,
                          probe: np.ndarray,
                          gamma_grid: np.ndarray, k_folds_gamma: int,
                          tau_rank: float, max_rank: Optional[int],
                          cv_objective: str,
                          rng: np.random.Generator,
                          y_true: Optional[np.ndarray] = None,
                          ) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, str]]:
    """Compute local-basis Matrix/Tensor errors for all s in 2..D and all
    m in m_values. Returns (errs, times, meta) keyed by 'local_s{s}_m{m}'.
    """
    if y_true is None:
        y_true = lam_true(grid)
    s_values = list(range(2, D + 1))
    clusters_by_s = {s: greedy_corr_clustering(corr, s) for s in s_values}
    errs: Dict[str, float] = {}
    times: Dict[str, float] = {}
    meta: Dict[str, str] = {}
    for s in s_values:
        meta[f"s{s}_clusters"] = ",".join(
            "(" + "+".join(str(i) for i in c) + ")" for c in clusters_by_s[s])

    for s in s_values:
        clusters = clusters_by_s[s]
        for m in m_values:
            key = f"local_s{s}_m{m}"
            t0 = time.time()
            try:
                if s == 2:
                    fold_rng = np.random.default_rng(int(rng.integers(1, 2**31 - 1)))
                    part = make_fold_partition(n_processes, k_folds_gamma, fold_rng)
                    B_folds, counts = aggregate_B_per_partition(
                        X, pids, clusters, m, part, k_folds_gamma)
                    if cv_objective == "oracle":
                        gamma = select_gamma_oracle(
                            B_folds, counts, clusters, m, gamma_grid, lam_true, probe)
                    else:
                        gamma = select_gamma_frobenius(B_folds, counts, gamma_grid)
                    total_n = float(counts.sum())
                    B_hat = sum(c_ * B_ for c_, B_ in zip(counts, B_folds)) / total_n
                    y_hat = matrix_estimate_on_grid(B_hat, clusters, m, grid, gamma)
                    errs[key] = relative_L2(y_hat, y_true)
                    meta[f"{key}_gamma"] = f"{gamma:.4g}"
                else:
                    ss_rng = np.random.default_rng(int(rng.integers(1, 2**31 - 1)))
                    part = make_three_way_partition(n_processes, ss_rng)
                    B_groups, _ = aggregate_B_per_partition(
                        X, pids, clusters, m, part, 3)
                    B_avg = (B_groups[0] + B_groups[1] + B_groups[2]) / 3.0
                    ranks = select_tucker_ranks(B_avg, tau_rank, max_rank)
                    y_hat = tensor_estimate_on_grid(B_groups, ranks, clusters, m, grid)
                    errs[key] = relative_L2(y_hat, y_true)
                    meta[f"{key}_ranks"] = ",".join(str(r) for r in ranks)
            except Exception as e:
                errs[key] = float("nan")
                meta[f"{key}_error"] = repr(e)
            times[key] = time.time() - t0
    return errs, times, meta
