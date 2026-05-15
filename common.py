"""Shared utilities for the modular 7-scenario simulation:
  - scenario intensities S1..S7 + simulation helpers
  - hat basis (HatPolynomial), greedy correlation clustering
  - vectorized Poisson process simulation (rejection thinning + grid thinning + NSP)
  - test grid, relative_L2, partition helpers
  - tensor primitives: matricize, soft_svt, mode_product, ...
  - tensor-product grid evaluation (mode-product trick)
  - matrix_estimate_on_grid, tensor_estimate_on_grid (the core estimators that
    consume a per-cluster B-tensor — same code is used by both the original
    and optimized aggregation paths)

The two tensor_matrix_*.py files only need to differ in HOW the per-cluster
B-tensor is aggregated and HOW oracle CV is performed; everything else is
imported from this module.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from numpy.linalg import svd

# ============================================================
# Default constants (importers may override)
# ============================================================

BASIS_ALPHA = 1.0
GRID_PER_DIM = 6
CAND_CHUNK = 1_000_000
GRID_EVAL_CHUNK = 1_000
B_AGG_CHUNK = 50_000


# ============================================================
# Scenario intensities
# ============================================================

def lambda_S4(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    D = X.shape[1]
    if D >= 2:
        diffs = (X[:, :-1] - X[:, 1:]) * (D + 1.0)
        t1 = 0.01 * np.sum(diffs * diffs, axis=1)
    else:
        t1 = np.zeros(X.shape[0])
    t2 = 1.25 * np.sum((X * X - 1.0) ** 2, axis=1)
    return np.exp(-(t1 + t2) / 8.0)

LAM_MAX_S4 = 1.0


# S2: centered LGCP, lambda(x) = exp(Y(x) - sigma^2/2), simulated by grid
# thinning so per-rep N concentrates near n_processes.
S2_RFF_M = 1000
S2_KERNEL_LEN = 0.20
S2_SIGMA2 = 0.5
S2_GRID_PER_DIM = {2: 40, 3: 20, 4: 15, 5: 12, 6: 10}
S2_RFF_BATCH = 20_000   # peak Z buffer in Y() = batch * S2_RFF_M * 8 B


def make_S2_field(D: int, rng: np.random.Generator) -> Callable:
    M = S2_RFF_M
    omega = rng.normal(0.0, 1.0 / S2_KERNEL_LEN, size=(M, D))
    b = rng.uniform(0.0, 2.0 * np.pi, size=M)
    scale = np.sqrt(2.0 * S2_SIGMA2 / M)
    def Y(X: np.ndarray, batch_size: int = S2_RFF_BATCH) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        out = np.empty(X.shape[0])
        for s in range(0, X.shape[0], batch_size):
            Z = X[s:s + batch_size] @ omega.T + b[None, :]
            out[s:s + batch_size] = scale * np.cos(Z).sum(axis=1)
        return out
    return Y


def make_S2_intensity(D: int, rng: np.random.Generator) -> Callable:
    Y = make_S2_field(D, rng)
    def lam(X):
        return np.exp(Y(X) - 0.5 * S2_SIGMA2)
    return lam


def _S2_pooled_grid(lam: Callable, n_processes: int, D: int,
                      rng: np.random.Generator
                      ) -> Tuple[np.ndarray, np.ndarray]:
    n_grid = S2_GRID_PER_DIM[D]
    edges = np.linspace(0.0, 1.0, n_grid + 1)
    centers_1d = 0.5 * (edges[:-1] + edges[1:])
    grids = np.meshgrid(*([centers_1d] * D), indexing="ij")
    cell_centers = np.column_stack([g.ravel() for g in grids])
    lam_cells = lam(cell_centers)
    cell_vol = (1.0 / n_grid) ** D
    counts = rng.poisson(n_processes * lam_cells * cell_vol)
    total = int(counts.sum())
    if total == 0:
        return np.empty((0, D)), np.empty(0, dtype=np.int64)
    cell_idx = np.repeat(np.arange(cell_centers.shape[0]), counts)
    base = cell_centers[cell_idx]
    half = 0.5 / n_grid
    jitter = rng.uniform(-half, half, size=(total, D))
    pts = np.clip(base + jitter, 0.0, 1.0)
    pids = rng.integers(0, n_processes, size=total)
    return pts, pids


# S3: three Gaussian bumps along the diagonal. SIGMA=0.40 (was 0.20) keeps
# bump volume manageable in high D so per-process event count stays >1 at D=6,
# letting Tucker recover the underlying rank-3 mixture structure.
S3_SIGMA = 0.40
S3_WEIGHT = 5.0

def lambda_S3(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    D = X.shape[1]
    inv = 1.0 / (2.0 * S3_SIGMA ** 2)
    centers = [np.full(D, 0.2), np.full(D, 0.8), np.full(D, 0.5)]
    out = np.zeros(X.shape[0])
    for c in centers:
        out = out + np.exp(-np.sum((X - c) ** 2, axis=1) * inv)
    return S3_WEIGHT * out

LAM_MAX_S3 = 3.0 * S3_WEIGHT


# S1: Neyman-Scott. Parents drawn once per rep; n_processes share parents,
# each process gets Poisson(MU) children per parent. SIGMA=0.35 (wider parent
# kernels, less boundary clipping) gives a smoother NSP intensity that the
# structured estimator can recover; MU=1.0 keeps per-process counts modest.
S1_KAPPA = 30
S1_SIGMA = 0.35
S1_MU = 1.0

def make_S1_intensity(D: int, rng: np.random.Generator) -> Tuple[Callable, np.ndarray]:
    K = int(rng.poisson(S1_KAPPA))
    parents = rng.uniform(0.0, 1.0, size=(K, D))
    sigma2 = S1_SIGMA ** 2
    norm = 1.0 / (2.0 * np.pi * sigma2) ** (D / 2.0)
    inv = 1.0 / (2.0 * sigma2)
    def lam(X: np.ndarray, batch_size: int = 200_000) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if K == 0:
            return np.zeros(X.shape[0])
        out = np.zeros(X.shape[0])
        for s in range(0, X.shape[0], batch_size):
            Xb = X[s:s + batch_size]
            chunk_out = np.zeros(Xb.shape[0])
            for c in parents:
                chunk_out += np.exp(-np.sum((Xb - c) ** 2, axis=1) * inv)
            out[s:s + batch_size] = chunk_out
        return out * (S1_MU * norm)
    return lam, parents


# S6, S7, S5.
S6_K = 10; S6_DECAY_S = 2.0
S7_K = 10; S7_DECAY_ALPHA = 1.0
S6_S7_AMPLITUDE = 0.5

def _cosine_sigma(K: int, kind: str, param: float, D: int,
                   amp: float = S6_S7_AMPLITUDE) -> np.ndarray:
    ks = np.arange(1, K + 1, dtype=float)
    base = ks ** (-param) if kind == "poly" else np.exp(-param * ks)
    return amp * base / (2.0 ** (D / 2.0) * base.sum())


def _cosine_series(X: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    N, D = X.shape
    root2 = np.sqrt(2.0)
    out = np.zeros(N)
    for k_idx, sig in enumerate(sigma, start=1):
        term = np.ones(N)
        for d in range(D):
            term *= root2 * np.cos(np.pi * k_idx * X[:, d])
        out += sig * term
    return out


def lambda_S6(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    D = X.shape[1]
    return 1.0 + _cosine_series(X, _cosine_sigma(S6_K, "poly", S6_DECAY_S, D))


def lambda_S7(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    D = X.shape[1]
    return 1.0 + _cosine_series(X, _cosine_sigma(S7_K, "exp", S7_DECAY_ALPHA, D))

LAM_MAX_S6 = LAM_MAX_S7 = 1.0 + S6_S7_AMPLITUDE


def lambda_S5(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    D = X.shape[1]
    s = X.sum(axis=1) / float(D)
    return np.where(s <= 1.0 / 3.0, 0.85, np.where(s <= 2.0 / 3.0, 1.0, 1.15))

LAM_MAX_S5 = 1.15


def get_scenario(name: str):
    if name == "S1":   return ("neyman_scott",  None,      None)
    if name == "S2":   return ("lgcp",          None,      None)
    if name == "S3":   return ("deterministic", lambda_S3, LAM_MAX_S3)
    if name == "S4":   return ("deterministic", lambda_S4, LAM_MAX_S4)
    if name == "S5":   return ("deterministic", lambda_S5, LAM_MAX_S5)
    if name == "S6":   return ("deterministic", lambda_S6, LAM_MAX_S6)
    if name == "S7":   return ("deterministic", lambda_S7, LAM_MAX_S7)
    raise ValueError(name)


# ============================================================
# Hat basis
# ============================================================

def gram_matrix_one_hat(n: int) -> np.ndarray:
    if n == 1:
        return np.array([[1.0]])
    h = 1.0 / (n - 1)
    G = np.zeros((n, n))
    G[0, 0] = 1.0
    G[0, 1] = G[1, 0] = h / 2.0
    for i in range(1, n - 1):
        G[0, i + 1] = G[i + 1, 0] = h
    G[1, 1] = h / 3.0
    for i in range(2, n):
        G[i, i] = 2.0 * h / 3.0
    for i in range(1, n - 1):
        G[i, i + 1] = G[i + 1, i] = h / 6.0
    return G


class HatPolynomial:
    def __init__(self, n: int, alpha: float):
        self.n = int(n)
        G = gram_matrix_one_hat(self.n)
        L = np.linalg.cholesky(G)
        self.Linvt = np.linalg.inv(L).T
        self.alpha_vec = np.full(self.n, float(alpha))
        self.alpha_vec[0] = 1.0

    def _hat_values(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float).reshape(-1)
        n = self.n
        N = x.size
        B = np.zeros((N, n))
        B[:, 0] = ((x >= 0.0) & (x <= 1.0)).astype(float)
        if n == 1:
            return B
        m = n - 1
        h = 1.0 / m
        m0 = (x >= 0.0) & (x <= h)
        B[m0, 1] = 1.0 - x[m0] / h
        for i in range(1, n - 1):
            left = (i - 1) * h
            mid = i * h
            right = (i + 1) * h
            ml = (x >= left) & (x <= mid)
            B[ml, i + 1] = (x[ml] - left) / h
            mr = (x >= mid) & (x <= right)
            B[mr, i + 1] = np.maximum(B[mr, i + 1], (right - x[mr]) / h)
        return B

    def eval_all(self, x: np.ndarray) -> np.ndarray:
        return (self._hat_values(x) @ self.Linvt) * self.alpha_vec[None, :]


_poly_cache: Dict[Tuple[int, float], HatPolynomial] = {}

def get_poly(m: int, alpha: float = BASIS_ALPHA) -> HatPolynomial:
    key = (m, float(alpha))
    if key not in _poly_cache:
        _poly_cache[key] = HatPolynomial(m, alpha)
    return _poly_cache[key]


def cluster_basis_eval(X_full: np.ndarray, coords: List[int], m: int,
                        alpha: float = BASIS_ALPHA) -> np.ndarray:
    poly = get_poly(m, alpha)
    X_full = np.asarray(X_full, dtype=float)
    N = X_full.shape[0]
    out = poly.eval_all(X_full[:, coords[0]])
    for c in coords[1:]:
        v = poly.eval_all(X_full[:, c])
        out = (out[:, :, None] * v[:, None, :]).reshape(N, -1)
    return out


# ============================================================
# Greedy correlation-based clustering
# ============================================================

def estimate_corr(points: np.ndarray) -> np.ndarray:
    if points.shape[0] < 5:
        return np.eye(points.shape[1])
    cov = np.cov(points, rowvar=False)
    std = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    corr = cov / np.outer(std, std)
    np.fill_diagonal(corr, 1.0)
    return np.clip(corr, -1.0, 1.0)


def greedy_corr_clustering(corr: np.ndarray, s: int) -> List[List[int]]:
    D = corr.shape[0]
    clusters: List[List[int]] = [[i] for i in range(D)]
    if s >= D:
        return clusters
    if s < 1:
        raise ValueError("s must be >= 1")
    while len(clusters) > s:
        best = (-1.0, -1, -1)
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                sub = np.abs(corr[np.ix_(clusters[i], clusters[j])])
                sc = float(np.mean(sub))
                if sc > best[0]:
                    best = (sc, i, j)
        _, i, j = best
        merged = sorted(clusters[i] + clusters[j])
        clusters = [c for k, c in enumerate(clusters) if k not in (i, j)] + [merged]
        clusters.sort(key=lambda z: (len(z), z))
    return clusters


# ============================================================
# Vectorized simulation
# ============================================================

def _pooled_thinning(lam_func: Callable, lam_max: float, D: int,
                       n_processes: int, rng: np.random.Generator,
                       chunk: int = CAND_CHUNK
                       ) -> Tuple[np.ndarray, np.ndarray]:
    """One Poisson(n_processes * lam_max) batch with multinomial process
    assignment — distributionally equivalent to n_processes independent
    rejection-thinned processes.
    """
    expected = n_processes * lam_max
    N_total = int(rng.poisson(expected))
    if N_total == 0:
        return np.empty((0, D)), np.empty(0, dtype=np.int64)
    Xs, pids = [], []
    for s in range(0, N_total, chunk):
        n = min(chunk, N_total - s)
        Xc = rng.random((n, D))
        pid = rng.integers(0, n_processes, size=n)
        acc = rng.random(n) < (lam_func(Xc) / lam_max)
        if acc.any():
            Xs.append(Xc[acc])
            pids.append(pid[acc])
    if not Xs:
        return np.empty((0, D)), np.empty(0, dtype=np.int64)
    return np.concatenate(Xs), np.concatenate(pids)


def _S1_pooled(parents: np.ndarray, n_processes: int, D: int,
                 rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """Per parent, draw Poisson(n_processes * MU) children at once and assign
    each to a uniform process."""
    K = parents.shape[0]
    if K == 0:
        return np.empty((0, D)), np.empty(0, dtype=np.int64)
    n_per_parent = rng.poisson(n_processes * S1_MU, size=K)
    total = int(n_per_parent.sum())
    if total == 0:
        return np.empty((0, D)), np.empty(0, dtype=np.int64)
    parent_idx = np.repeat(np.arange(K), n_per_parent)
    parent_pos = parents[parent_idx]
    displ = rng.standard_normal((total, D)) * S1_SIGMA
    X = parent_pos + displ
    inside = np.all((X >= 0.0) & (X <= 1.0), axis=1)
    X = X[inside]
    pid = rng.integers(0, n_processes, size=X.shape[0])
    return X, pid


def simulate_pooled_for_rep(scenario: str, D: int, n_processes: int,
                              rng: np.random.Generator,
                              grid_per_dim: Optional[int] = None,
                              ) -> Tuple[np.ndarray, np.ndarray, Callable, np.ndarray]:
    """Returns (X_events, process_ids, lam_true, test_grid)."""
    kind, lam_func, lam_max = get_scenario(scenario)
    grid = make_test_grid(D, grid_per_dim)
    if kind == "deterministic":
        X, pid = _pooled_thinning(lam_func, lam_max, D, n_processes, rng)
        return X, pid, lam_func, grid
    if kind == "lgcp":
        lam = make_S2_intensity(D, rng)
        X, pid = _S2_pooled_grid(lam, n_processes, D, rng)
        return X, pid, lam, grid
    if kind == "neyman_scott":
        lam, parents = make_S1_intensity(D, rng)
        X, pid = _S1_pooled(parents, n_processes, D, rng)
        return X, pid, lam, grid
    raise ValueError(kind)


def make_test_grid(D: int, n_per_dim: Optional[int] = None) -> np.ndarray:
    n_per_dim = GRID_PER_DIM if n_per_dim is None else int(n_per_dim)
    pts = np.linspace(0.0, 1.0, n_per_dim)
    grids = np.meshgrid(*([pts] * D), indexing="ij")
    return np.column_stack([g.ravel() for g in grids])


def relative_L2(y_hat: np.ndarray, y_true: np.ndarray) -> float:
    num = float(np.sqrt(np.mean((y_hat - y_true) ** 2)))
    den = float(np.sqrt(np.mean(y_true ** 2)))
    return num / max(den, 1e-12)


def pooled_subsample(X: np.ndarray, cap: Optional[int],
                       rng: np.random.Generator) -> np.ndarray:
    if cap is None or X.shape[0] <= cap:
        return X
    idx = rng.choice(X.shape[0], size=cap, replace=False)
    return X[idx]


def make_fold_partition(n_processes: int, k: int,
                          rng: np.random.Generator) -> np.ndarray:
    perm = rng.permutation(n_processes)
    out = np.empty(n_processes, dtype=int)
    sizes = [n_processes // k + (1 if i < n_processes % k else 0) for i in range(k)]
    start = 0
    for f, sz in enumerate(sizes):
        out[perm[start:start + sz]] = f
        start += sz
    return out


def make_three_way_partition(n_processes: int,
                                rng: np.random.Generator) -> np.ndarray:
    perm = rng.permutation(n_processes)
    out = np.empty(n_processes, dtype=int)
    n1 = n_processes // 3
    n2 = n_processes // 3
    out[perm[:n1]] = 0
    out[perm[n1:n1 + n2]] = 1
    out[perm[n1 + n2:]] = 2
    return out


# ============================================================
# Tensor / matrix primitives shared by both methods
# ============================================================

def soft_svt(B: np.ndarray, gamma: float) -> np.ndarray:
    U, sv, Vt = svd(B, full_matrices=False)
    return (U * np.maximum(sv - gamma, 0.0)) @ Vt


def matricize(B: np.ndarray, mode: int) -> np.ndarray:
    return np.moveaxis(B, mode, 0).reshape(B.shape[mode], -1)


def proj(U: np.ndarray) -> np.ndarray:
    return U @ U.T


def kron_excluding(Us: List[np.ndarray], exclude: int) -> np.ndarray:
    K = None
    for k, U in enumerate(Us):
        if k == exclude:
            continue
        K = U if K is None else np.kron(K, U)
    return K


def mode_product(B: np.ndarray, M: np.ndarray, mode: int) -> np.ndarray:
    Bm = matricize(B, mode)
    other = [B.shape[k] for k in range(B.ndim) if k != mode]
    return np.moveaxis((M @ Bm).reshape(M.shape[0], *other), 0, mode)


def select_tucker_ranks(B_hat: np.ndarray, tau: float,
                          max_rank: Optional[int]) -> List[int]:
    """Spectral-gap rule: R_j = max_k(sigma_k/sigma_{k+1} > tau) + 2."""
    s = B_hat.ndim
    ranks = []
    for j in range(s):
        sv = svd(matricize(B_hat, j), full_matrices=False, compute_uv=False)
        if len(sv) <= 1 or sv[0] <= 1e-12:
            Rj = 1
        else:
            ratios = sv[:-1] / np.maximum(sv[1:], 1e-12)
            idx = np.where(ratios > tau)[0]
            Rj = (int(np.max(idx)) + 2) if len(idx) > 0 else 1
        Rj = min(Rj, B_hat.shape[j])
        if max_rank is not None:
            Rj = min(Rj, int(max_rank))
        ranks.append(int(Rj))
    return ranks


def select_gamma_frobenius(B_folds: List[np.ndarray], counts: np.ndarray,
                             gammas: np.ndarray) -> float:
    k = len(B_folds)
    total_n = float(counts.sum())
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
            d = B_folds[t] - soft_svt(B_train, float(gamma))
            scores.append(float(np.sum(d * d)))
        score = float(np.mean(scores)) if scores else float("inf")
        if score < best_score:
            best_score = score
            best_gamma = float(gamma)
    return best_gamma


# ============================================================
# Tensor-product grid evaluation
# ============================================================
# y[i_0..i_{D-1}] = sum_k B[k] * prod_d phi[i_d, k_d] is a chain of mode
# products at cost O(n_per_dim^D * m * D), not O(n_per_dim^D * m^D).

_grid_basis_cache: Dict[Tuple[int, int, float], np.ndarray] = {}


def get_grid_basis_1d(m: int, n_per_dim: Optional[int] = None,
                        alpha: float = BASIS_ALPHA) -> np.ndarray:
    n_per_dim = GRID_PER_DIM if n_per_dim is None else int(n_per_dim)
    key = (int(m), int(n_per_dim), float(alpha))
    if key not in _grid_basis_cache:
        poly = get_poly(m, alpha)
        _grid_basis_cache[key] = poly.eval_all(np.linspace(0.0, 1.0, n_per_dim))
    return _grid_basis_cache[key]


def reshape_B_to_D_modes(B: np.ndarray, clusters: List[List[int]],
                           m: int, D: int) -> np.ndarray:
    """Reshape per-cluster (m^|c0|, ..., m^|c_{s-1}|) to (m,)*D with axis d
    aligned to coord d in the standard 0..D-1 order."""
    B = B.reshape([m] * sum(len(c) for c in clusters))
    coord_order: List[int] = []
    for c in clusters:
        coord_order.extend(list(c))
    perm = [coord_order.index(d) for d in range(D)]
    return B.transpose(perm)


def eval_on_product_grid(B_md: np.ndarray, basis_1d: np.ndarray,
                          D: int) -> np.ndarray:
    labels_in = "abcdefghij"[:D]
    labels_out = "ABCDEFGHIJ"[:D]
    spec = (",".join(f"{labels_out[d]}{labels_in[d]}" for d in range(D))
            + "," + labels_in + "->" + labels_out)
    Y = np.einsum(spec, *([basis_1d] * D), B_md, optimize=True)
    return Y.reshape(-1)


def matrix_estimate_on_grid(B_hat: np.ndarray, clusters: List[List[int]],
                              m: int, grid: np.ndarray, gamma: float,
                              chunk: int = GRID_EVAL_CHUNK) -> np.ndarray:
    """`grid` is unused — assumes the tensor-product grid linspace(0,1,GRID_PER_DIM)^D."""
    B_soft = soft_svt(B_hat, gamma)
    D = sum(len(c) for c in clusters)
    B_md = reshape_B_to_D_modes(B_soft, clusters, m, D)
    y = eval_on_product_grid(B_md, get_grid_basis_1d(m), D)
    return np.maximum(y, 0.0)


def tensor_estimate_on_grid(B_groups: List[np.ndarray], ranks: List[int],
                              clusters: List[List[int]], m: int,
                              grid: np.ndarray) -> np.ndarray:
    """Three-way sample-split Tucker (Algorithm 1): H1 -> U0, H2 -> U1
    via kron-excluded refinement, H3 -> projected core.
    `grid` is unused; assumes the tensor-product grid linspace(0,1,GRID_PER_DIM)^D.
    """
    s = len(clusters)
    B1, B2, B3 = B_groups[0], B_groups[1], B_groups[2]
    U0 = []
    for j in range(s):
        U, _, _ = svd(matricize(B1, j), full_matrices=False)
        U0.append(U[:, :ranks[j]])
    U1 = []
    for j in range(s):
        K = kron_excluding(U0, exclude=j)
        U, _, _ = svd(matricize(B2, j) @ K, full_matrices=False)
        U1.append(U[:, :ranks[j]])
    B_til = B3
    for j in range(s):
        B_til = mode_product(B_til, proj(U1[j]), j)
    D = sum(len(c) for c in clusters)
    B_md = reshape_B_to_D_modes(B_til, clusters, m, D)
    y = eval_on_product_grid(B_md, get_grid_basis_1d(m), D)
    return np.maximum(y, 0.0)
