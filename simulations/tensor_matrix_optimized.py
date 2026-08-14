"""Local-basis Matrix/Tensor — OPTIMIZED aggregation.

Two algorithmic improvements over tensor_matrix_original:

  1. B_full caching: aggregate the full D-mode b-tensor (m,)*D once per
     (m, partition), reuse across s by reshape/transpose (cluster_view) —
     saves a factor of (D-2) at s>=3.

  2. Pre-SVD oracle CV: SVD B_train once per fold and share P1@U, P2@Vt.T
     across gamma values — one matmul per fold instead of one per (gamma, fold).

Same statistical estimator as the original (matrix soft-SVT, sample-split
Tucker, spectral-gap rank rule); only the aggregation and oracle-CV machinery
differ.
"""

from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from numpy.linalg import svd

from common import (
    cluster_basis_eval, get_poly, greedy_corr_clustering,
    matrix_estimate_on_grid, tensor_estimate_on_grid,
    select_tucker_ranks, select_gamma_frobenius, relative_L2,
    make_fold_partition, make_three_way_partition,
    B_AGG_CHUNK,
)


def aggregate_B_full_per_partition(X_events: np.ndarray, process_ids: np.ndarray,
                                      m: int, D: int,
                                      process_partition: np.ndarray,
                                      n_partitions: int,
                                      chunk: int = B_AGG_CHUNK
                                      ) -> Tuple[List[np.ndarray], np.ndarray]:
    """Aggregate the full D-mode coefficient tensor B[k_0,...,k_{D-1}] per
    partition. Output shape (m,)*D per partition; reusable across cluster
    choices via cluster_view().
    """
    poly = get_poly(m)
    counts = np.bincount(process_partition, minlength=n_partitions).astype(int)
    B_full = [np.zeros((m,) * D) for _ in range(n_partitions)]

    if X_events.shape[0] == 0:
        for g in range(n_partitions):
            if counts[g] > 0:
                B_full[g] /= float(counts[g])
        return B_full, counts

    event_groups = process_partition[process_ids]
    labels = "abcdefghij"[:D]
    estr = ",".join(f"n{labels[d]}" for d in range(D)) + "->" + labels

    for g in range(n_partitions):
        mask = event_groups == g
        if not mask.any():
            continue
        Xg = X_events[mask]
        for s0 in range(0, Xg.shape[0], chunk):
            Xc = Xg[s0:s0 + chunk]
            phi = [poly.eval_all(Xc[:, d]) for d in range(D)]
            B_full[g] += np.einsum(estr, *phi, optimize=True)
    for g in range(n_partitions):
        if counts[g] > 0:
            B_full[g] /= float(counts[g])
    return B_full, counts


def cluster_view(B_full: np.ndarray, clusters: List[List[int]], m: int) -> np.ndarray:
    """Reshape a (m,)*D b-tensor to per-cluster (m^|c_0|, ..., m^|c_{s-1}|) form."""
    coord_order = []
    for c in clusters:
        coord_order.extend(c)
    B_perm = np.transpose(B_full, coord_order)
    return np.ascontiguousarray(B_perm).reshape(tuple(m ** len(c) for c in clusters))


def select_gamma_oracle_fast(B_folds: List[np.ndarray], counts: np.ndarray,
                                clusters: List[List[int]], m: int,
                                gammas: np.ndarray, lam_true: Callable,
                                probe: np.ndarray) -> float:
    """SVD B_train once per fold, share A=P1@U and C=P2@Vt.T across gammas."""
    k = len(B_folds)
    total_n = float(counts.sum())
    y_true = lam_true(probe)
    P1 = cluster_basis_eval(probe, clusters[0], m)
    P2 = cluster_basis_eval(probe, clusters[1], m)
    cv_err = np.zeros(len(gammas))
    n_folds_used = 0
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
        U, sv, Vt = svd(B_train, full_matrices=False)
        A = P1 @ U
        C = P2 @ Vt.T
        for gi, gamma in enumerate(gammas):
            sg = np.maximum(sv - float(gamma), 0.0)
            y_hat = np.maximum((A * sg[None, :] * C).sum(axis=1), 0.0)
            cv_err[gi] += relative_L2(y_hat, y_true)
        n_folds_used += 1
    if n_folds_used == 0:
        return float(gammas[0])
    cv_err /= n_folds_used
    return float(gammas[int(np.argmin(cv_err))])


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
    """Optimized version: per m, compute fold and split B_full ONCE; view per
    cluster for each s.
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

    for m in m_values:
        fold_rng = np.random.default_rng(int(rng.integers(1, 2**31 - 1)))
        fold_part = make_fold_partition(n_processes, k_folds_gamma, fold_rng)
        split_rng = np.random.default_rng(int(rng.integers(1, 2**31 - 1)))
        split_part = make_three_way_partition(n_processes, split_rng)

        # Time and try/except the shared aggregation: a deterministic failure
        # here (OOM at large D, m=8) must not propagate out of fit_local_basis_all
        # — otherwise the worker returns ok=False, no done flag is recorded, and
        # the rep retries forever on resume. Instead, fail every cell in this
        # m-block to NaN with an aggregation_error meta entry, and let the run
        # complete cleanly.
        t_agg0 = time.time()
        agg_failed = False
        try:
            B_full_folds, fold_counts = aggregate_B_full_per_partition(
                X, pids, m, D, fold_part, k_folds_gamma)
            B_full_groups, _ = aggregate_B_full_per_partition(
                X, pids, m, D, split_part, 3)
        except Exception as e:
            agg_failed = True
            agg_error_repr = repr(e)
        t_agg = time.time() - t_agg0
        # Amortize the shared aggregation cost evenly across the s cells in
        # this m-block, so per-cell `times[key]` reflects the total wall an
        # orchestrator would actually pay if it ran just this cell.
        t_agg_per_cell = t_agg / max(len(s_values), 1)

        for s in s_values:
            clusters = clusters_by_s[s]
            key = f"local_s{s}_m{m}"
            if agg_failed:
                errs[key] = float("nan")
                meta[f"{key}_error"] = f"aggregation: {agg_error_repr}"
                times[key] = t_agg_per_cell
                continue
            t0 = time.time()
            try:
                if s == 2:
                    B_folds = [cluster_view(b, clusters, m) for b in B_full_folds]
                    if cv_objective == "oracle":
                        gamma = select_gamma_oracle_fast(
                            B_folds, fold_counts, clusters, m, gamma_grid, lam_true, probe)
                    else:
                        gamma = select_gamma_frobenius(B_folds, fold_counts, gamma_grid)
                    total_n = float(fold_counts.sum())
                    B_hat = sum(c_ * B_ for c_, B_ in zip(fold_counts, B_folds)) / total_n
                    y_hat = matrix_estimate_on_grid(B_hat, clusters, m, grid, gamma)
                    errs[key] = relative_L2(y_hat, y_true)
                    meta[f"{key}_gamma"] = f"{gamma:.4g}"
                else:
                    B_groups = [cluster_view(b, clusters, m) for b in B_full_groups]
                    B_avg = (B_groups[0] + B_groups[1] + B_groups[2]) / 3.0
                    ranks = select_tucker_ranks(B_avg, tau_rank, max_rank)
                    y_hat = tensor_estimate_on_grid(B_groups, ranks, clusters, m, grid)
                    errs[key] = relative_L2(y_hat, y_true)
                    meta[f"{key}_ranks"] = ",".join(str(r) for r in ranks)
            except Exception as e:
                errs[key] = float("nan")
                meta[f"{key}_error"] = repr(e)
            times[key] = (time.time() - t0) + t_agg_per_cell
    return errs, times, meta
