from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Callable, Optional, Dict, Tuple, Any, Literal, Iterable

import numpy as np
import pandas as pd
from numpy.linalg import svd

RunMode = Literal["tucker_grouped", "kie", "both"]


# ======================================================
# Timing utilities
# ======================================================

class BlockTimer:
    """Measure named blocks, summed over calls."""
    def __init__(self) -> None:
        self._acc: Dict[str, float] = {}

    def add(self, name: str, dt: float) -> None:
        self._acc[name] = self._acc.get(name, 0.0) + float(dt)

    def get(self, name: str) -> float:
        return float(self._acc.get(name, 0.0))


# ======================================================
# Held-out sample metric: sliced Wasserstein on test set
# ======================================================

def _random_directions(d: int, n_proj: int, rng: np.random.Generator) -> np.ndarray:
    """(d, n_proj) unit directions."""
    Dirs = rng.normal(size=(d, n_proj))
    Dirs /= (np.linalg.norm(Dirs, axis=0, keepdims=True) + 1e-12)
    return Dirs


def w2_1d_squared_exact(u: np.ndarray, v: np.ndarray) -> float:
    """
    Exact empirical 1D W2^2 between two empirical measures with uniform weights.
    Works for unequal sample sizes.
    """
    u = np.sort(np.asarray(u).ravel())
    v = np.sort(np.asarray(v).ravel())
    n, m = u.size, v.size
    if n == 0 or m == 0:
        raise ValueError("Empty input to w2_1d_squared_exact.")

    i = 0
    j = 0
    t = 0.0
    w2 = 0.0
    inv_n = 1.0 / n
    inv_m = 1.0 / m

    while i < n and j < m:
        next_t_u = (i + 1) * inv_n
        next_t_v = (j + 1) * inv_m
        next_t = min(next_t_u, next_t_v)

        dt = next_t - t
        diff = u[i] - v[j]
        w2 += dt * (diff * diff)

        t = next_t
        if next_t_u <= next_t_v:
            i += 1
        if next_t_v <= next_t_u:
            j += 1

    return float(w2)


def sliced_wasserstein_2(
    X: np.ndarray,
    Y: np.ndarray,
    n_proj: int = 200,
    seed: int = 0,
    standardize: bool = True,
    chunk_size: int = 64,
) -> float:
    """
    SW2(X,Y) = sqrt( mean_l W2^2(<X,theta_l>, <Y,theta_l>) )
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)

    if X.ndim != 2 or Y.ndim != 2 or X.shape[1] != Y.shape[1]:
        raise ValueError("X and Y must be 2D with same number of columns.")
    if X.shape[0] == 0 or Y.shape[0] == 0:
        return float("nan")

    d = X.shape[1]

    if standardize:
        Z = np.vstack([X, Y])
        mu = Z.mean(axis=0, keepdims=True)
        sd = Z.std(axis=0, ddof=0, keepdims=True)
        sd = np.where(sd < 1e-12, 1.0, sd)
        X = (X - mu) / sd
        Y = (Y - mu) / sd

    rng = np.random.default_rng(seed)
    dirs = _random_directions(d, n_proj, rng)

    total_w2 = 0.0
    done = 0
    while done < n_proj:
        k = min(chunk_size, n_proj - done)
        Dchunk = dirs[:, done:done + k]
        Xp = X @ Dchunk
        Yp = Y @ Dchunk

        for j in range(k):
            total_w2 += w2_1d_squared_exact(Xp[:, j], Yp[:, j])

        done += k

    return float(np.sqrt(total_w2 / n_proj))


def _sampling_grid_centers(D: int, grid_per_dim: int) -> np.ndarray:
    axes = [(np.arange(grid_per_dim, dtype=float) + 0.5) / grid_per_dim for _ in range(D)]
    mesh = np.meshgrid(*axes, indexing="ij")
    grid = np.stack([m.reshape(-1) for m in mesh], axis=1)
    return grid


def _sampling_grid_per_dim_from_cap(
    D: int,
    max_grid_points: int,
    min_per_dim: int = 4,
) -> int:
    g = int(np.floor(max_grid_points ** (1.0 / D)))
    return max(min_per_dim, g)


def sample_from_estimated_intensity_on_grid(
    lam_hat: Callable[[np.ndarray], float],
    D: int,
    n_samples: int,
    rng: np.random.Generator,
    max_grid_points: int = 20000,
) -> np.ndarray:
    """
    Sample from normalized estimated intensity by:
      1) evaluating lam_hat on a regular grid of cell centers,
      2) normalizing positive weights,
      3) sampling cells according to weights,
      4) jittering uniformly inside each selected cell.
    """
    if n_samples <= 0:
        return np.zeros((0, D), dtype=float)

    g = _sampling_grid_per_dim_from_cap(D=D, max_grid_points=max_grid_points, min_per_dim=4)
    centers = _sampling_grid_centers(D=D, grid_per_dim=g)

    lam_hat_batch = getattr(lam_hat, "batch", None)
    if callable(lam_hat_batch):
        vals = np.asarray(lam_hat_batch(centers), dtype=float)
    else:
        vals = np.array([lam_hat(x) for x in centers], dtype=float)

    vals = np.where(np.isfinite(vals), vals, 0.0)
    vals = np.maximum(vals, 0.0)

    total = float(np.sum(vals))
    if total <= 1e-15:
        probs = np.ones(centers.shape[0], dtype=float) / float(centers.shape[0])
    else:
        probs = vals / total

    idx = rng.choice(centers.shape[0], size=n_samples, replace=True, p=probs)
    chosen = centers[idx]

    cell_width = 1.0 / g
    jitter = (rng.random((n_samples, D)) - 0.5) * cell_width
    X = np.clip(chosen + jitter, 0.0, 1.0)
    return X


# ======================================================
# Orthonormalized one-sided hat basis on [0,1]
# ======================================================

def gram_matrix_one_hat(n: int) -> np.ndarray:
    """
    Gram matrix on [0,1] for the collection
        {1, phi_0, phi_1, ..., phi_{n-2}}
    where phi_i are hat functions on the uniform mesh
        x_i = i / (n - 1),   i = 0, 1, ..., n - 1.

    Total number of basis functions = n:
        1 constant + (n - 1) hats.
    """
    if n < 1:
        raise ValueError("n must be a positive integer.")

    if n == 1:
        return np.array([[1.0]], dtype=float)

    h = 1.0 / (n - 1)
    G = np.zeros((n, n), dtype=float)

    G[0, 0] = 1.0
    G[0, 1] = h / 2.0
    G[1, 0] = h / 2.0

    for i in range(1, n - 1):
        G[0, i + 1] = h
        G[i + 1, 0] = h

    G[1, 1] = h / 3.0
    for i in range(2, n):
        G[i, i] = 2.0 * h / 3.0

    for i in range(1, n - 1):
        G[i, i + 1] = h / 6.0
        G[i + 1, i] = h / 6.0

    return G


class polynomial:
    """
    Basis collection:
        {1, phi_0, phi_1, ..., phi_{n-2}}

    Then orthonormalize via the Gram matrix and finally apply alpha scaling.
    The returned basis values are exactly what the rest of the Tucker_grouped code uses.
    """

    def __init__(self, n: int, alpha: float) -> None:
        if n < 1:
            raise ValueError("n must be a positive integer.")

        self.n = int(n)
        self.num_basis = int(n)

        G = gram_matrix_one_hat(self.n)
        self.L = np.linalg.cholesky(G)
        self.Linvt = np.linalg.inv(self.L).T

        self.alpha_vec = float(alpha) * np.ones(self.num_basis, dtype=float)
        self.alpha_vec[0] = 1.0

        raw_integrals = G[0, :].copy()
        self.integral_vec = (raw_integrals @ self.Linvt) * self.alpha_vec

    def _hat_basis_values(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float).reshape(-1)
        n = self.n

        basis = np.zeros((x.size, n), dtype=float)
        basis[:, 0] = ((x >= 0.0) & (x <= 1.0)).astype(float)

        if n == 1:
            return basis

        m = n - 1
        h = 1.0 / m

        mask0 = (x >= 0.0) & (x <= h)
        basis[mask0, 1] = 1.0 - x[mask0] / h

        for i in range(1, n - 1):
            left = (i - 1) * h
            mid = i * h
            right = (i + 1) * h

            mask_left = (x >= left) & (x <= mid)
            basis[mask_left, i + 1] = (x[mask_left] - left) / h

            mask_right = (x >= mid) & (x <= right)
            basis[mask_right, i + 1] = np.maximum(
                basis[mask_right, i + 1],
                (right - x[mask_right]) / h,
            )

        return basis

    def eval_all(self, x: np.ndarray) -> np.ndarray:
        raw_basis = self._hat_basis_values(x)
        return (raw_basis @ self.Linvt) * self.alpha_vec[None, :]

    def multivariate_all_basis_alpha(self, x: np.ndarray) -> np.ndarray:
        return self.eval_all(x)

    def scalar_all_basis_alpha(self, x: float) -> np.ndarray:
        return self.eval_all(np.array([x], dtype=float))[0]


def one_dim_basis_integral_vector(poly: polynomial) -> np.ndarray:
    return np.asarray(poly.integral_vec, dtype=float)


@dataclass
class ClusterBasis:
    coords: List[int]
    m: int
    alpha: float
    poly: polynomial

    def eval(self, x_full: np.ndarray) -> np.ndarray:
        vals_1d: List[np.ndarray] = []
        for c in self.coords:
            v = self.poly.eval_all(np.array([float(x_full[c])]))[0]
            vals_1d.append(v)

        out = vals_1d[0]
        for v in vals_1d[1:]:
            out = np.kron(out, v)
        return out

    def eval_batch(self, X_full: np.ndarray) -> np.ndarray:
        X_full = np.asarray(X_full, dtype=float)
        if X_full.ndim != 2:
            raise ValueError("X_full must be (N,D)")
        N = X_full.shape[0]

        out = self.poly.eval_all(X_full[:, self.coords[0]])
        for c in self.coords[1:]:
            v2 = self.poly.eval_all(X_full[:, c])
            out = (out[:, :, None] * v2[:, None, :]).reshape(N, -1)
        return out

    @property
    def dim(self) -> int:
        return len(self.coords)

    @property
    def p(self) -> int:
        return int(self.m ** self.dim)


# ======================================================
# Exact marginal helpers for Tucker_grouped
# ======================================================

def integrated_cluster_feature(
    cb: ClusterBasis,
    x12: np.ndarray,
    kept_coords: Tuple[int, ...] = (0, 1),
) -> np.ndarray:
    x12 = np.asarray(x12, dtype=float).reshape(-1)
    if x12.size != len(kept_coords):
        raise ValueError("x12 must contain only the kept coordinates.")

    coord_to_val = {c: float(x12[i]) for i, c in enumerate(kept_coords)}
    int_vec = one_dim_basis_integral_vector(cb.poly)

    pieces: List[np.ndarray] = []
    for c in cb.coords:
        if c in kept_coords:
            v = cb.poly.eval_all(np.array([coord_to_val[c]], dtype=float))[0]
        else:
            v = int_vec
        pieces.append(v)

    out = pieces[0]
    for v in pieces[1:]:
        out = np.kron(out, v)
    return out


def integrated_cluster_feature_batch(
    cb: ClusterBasis,
    X12: np.ndarray,
    kept_coords: Tuple[int, ...] = (0, 1),
) -> np.ndarray:
    X12 = np.asarray(X12, dtype=float)
    if X12.ndim != 2 or X12.shape[1] != len(kept_coords):
        raise ValueError("X12 must be shape (N, len(kept_coords)).")

    N = X12.shape[0]
    coord_to_col = {c: i for i, c in enumerate(kept_coords)}
    int_vec = one_dim_basis_integral_vector(cb.poly)

    pieces: List[np.ndarray] = []
    for c in cb.coords:
        if c in kept_coords:
            col = coord_to_col[c]
            v = cb.poly.eval_all(X12[:, col])
        else:
            v = np.tile(int_vec, (N, 1))
        pieces.append(v)

    out = pieces[0]
    for v in pieces[1:]:
        out = (out[:, :, None] * v[:, None, :]).reshape(N, -1)
    return out


def matrix_exact_marginal2d_from_B(
    B_hat: np.ndarray,
    cluster_bases: List[ClusterBasis],
    gamma: float,
    kept_coords: Tuple[int, ...] = (0, 1),
) -> Callable[[np.ndarray], float]:
    B_soft = soft_svt(B_hat, float(gamma))
    cb1, cb2 = cluster_bases

    def lam_marg(x12: np.ndarray) -> float:
        v1 = integrated_cluster_feature(cb1, x12, kept_coords=kept_coords)
        v2 = integrated_cluster_feature(cb2, x12, kept_coords=kept_coords)
        return max(float(v1 @ B_soft @ v2), 0.0)

    def lam_marg_batch(X12: np.ndarray) -> np.ndarray:
        X12 = np.asarray(X12, dtype=float)
        V1 = integrated_cluster_feature_batch(cb1, X12, kept_coords=kept_coords)
        V2 = integrated_cluster_feature_batch(cb2, X12, kept_coords=kept_coords)
        vals = np.einsum("bi,ij,bj->b", V1, B_soft, V2)
        return np.maximum(vals, 0.0)

    lam_marg.batch = lam_marg_batch  # type: ignore[attr-defined]
    return lam_marg


def build_tensor_core_from_summaries(
    summaries: List[np.ndarray],
    cluster_bases: List[ClusterBasis],
    ranks: List[int],
    rng: np.random.Generator,
    sample_split: bool = True,
) -> np.ndarray:
    n = len(summaries)
    s = len(cluster_bases)
    idx_all = np.arange(n, dtype=int)

    if sample_split:
        perm = rng.permutation(n)
        n1 = n // 3
        n2 = n // 3
        H1 = perm[:n1]
        H2 = perm[n1:n1 + n2]
        H3 = perm[n1 + n2:]
        if len(H1) == 0 or len(H2) == 0 or len(H3) == 0:
            H1 = H2 = H3 = idx_all
    else:
        H1 = H2 = H3 = idx_all

    B1 = aggregate_B_from_summaries(summaries, H1)
    B2 = aggregate_B_from_summaries(summaries, H2)
    B3 = aggregate_B_from_summaries(summaries, H3)

    U0: List[np.ndarray] = []
    for j in range(s):
        Mj = matricize(B1, j)
        U, _, _ = svd(Mj, full_matrices=False)
        U0.append(U[:, :ranks[j]])

    U1: List[np.ndarray] = []
    for j in range(s):
        Mj = matricize(B2, j)
        K = kron_excluding(U0, exclude=j)
        Sj = Mj @ K
        U, _, _ = svd(Sj, full_matrices=False)
        U1.append(U[:, :ranks[j]])

    B_tilde = B3
    for j in range(s):
        Pj = proj_onto_columns(U1[j])
        B_tilde = mode_product(B_tilde, Pj, j)

    expected_shape = tuple(cb.p for cb in cluster_bases)
    if B_tilde.shape != expected_shape:
        raise RuntimeError(f"B_tilde shape {B_tilde.shape} != expected {expected_shape}")

    return B_tilde


def tensor_exact_marginal2d_from_B(
    B_tilde: np.ndarray,
    cluster_bases: List[ClusterBasis],
    kept_coords: Tuple[int, ...] = (0, 1),
) -> Callable[[np.ndarray], float]:
    s = len(cluster_bases)

    def lam_marg(x12: np.ndarray) -> float:
        val: Any = B_tilde
        for cb in cluster_bases:
            v = integrated_cluster_feature(cb, x12, kept_coords=kept_coords)
            val = np.tensordot(val, v, axes=(0, 0))
        return max(float(val), 0.0)

    def lam_marg_batch(X12: np.ndarray) -> np.ndarray:
        X12 = np.asarray(X12, dtype=float)
        V = [integrated_cluster_feature_batch(cb, X12, kept_coords=kept_coords)
             for cb in cluster_bases]

        if s == 3:
            vals = np.einsum("ijk,bi,bj,bk->b", B_tilde, V[0], V[1], V[2])
        elif s == 4:
            vals = np.einsum("ijkl,bi,bj,bk,bl->b", B_tilde, V[0], V[1], V[2], V[3])
        else:
            vals = np.zeros(X12.shape[0], dtype=float)
            for i in range(X12.shape[0]):
                vals[i] = lam_marg(X12[i])

        return np.maximum(vals, 0.0)

    lam_marg.batch = lam_marg_batch  # type: ignore[attr-defined]
    return lam_marg


# ======================================================
# Clustering utilities
# ======================================================

def estimate_corr_from_points(points: np.ndarray) -> np.ndarray:
    if points.shape[0] < 5:
        D = points.shape[1]
        return np.eye(D)
    cov = np.cov(points, rowvar=False)
    std = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    corr = cov / np.outer(std, std)
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    return corr


def greedy_corr_clustering(corr: np.ndarray, s: int) -> List[List[int]]:
    D = corr.shape[0]
    clusters: List[List[int]] = [[i] for i in range(D)]
    if s >= D:
        return clusters
    if s < 1:
        raise ValueError("s must be >= 1")

    def cluster_score(a: List[int], b: List[int]) -> float:
        sub = np.abs(corr[np.ix_(a, b)])
        return float(np.mean(sub))

    while len(clusters) > s:
        best = (-1.0, -1, -1)
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                sc = cluster_score(clusters[i], clusters[j])
                if sc > best[0]:
                    best = (sc, i, j)
        _, i, j = best
        merged = clusters[i] + clusters[j]
        clusters = [c for k, c in enumerate(clusters) if k not in (i, j)]
        clusters.append(sorted(merged))
        clusters = sorted(clusters, key=lambda z: (len(z), z))
    return clusters


# ======================================================
# Real data ingestion: earthquakes -> daily point processes in [0,1]^4
# ======================================================

def load_earthquake_processes_daily(
    csv_path: str,
    start_date: str = "1990-01-01",
    end_date: str = "2025-01-01",
    lat_bounds: Tuple[float, float] = (24.6, 50.0),
    lon_bounds: Tuple[float, float] = (-125.0, -65.0),
    depth_clip: Optional[Tuple[float, float]] = None,
    mag_clip: Optional[Tuple[float, float]] = None,
    depth_norm: Literal["minmax", "p995"] = "minmax",
    mag_norm: Literal["minmax", "p995"] = "minmax",
) -> Tuple[List[np.ndarray], np.ndarray, Dict[str, Any]]:
    """
    Reads earthquake CSV with columns:
      time, latitude, longitude, depth, mag
    Treat EACH DAY as one point process realization.
    """
    df = pd.read_csv(csv_path)

    colmap = {c.lower(): c for c in df.columns}
    for need in ["time", "latitude", "longitude", "depth", "mag"]:
        if need not in colmap:
            raise ValueError(f"CSV missing required column '{need}'. Found columns: {list(df.columns)[:20]} ...")

    tcol = colmap["time"]
    df[tcol] = pd.to_datetime(df[tcol], utc=True, errors="coerce")
    df = df.dropna(subset=[tcol, colmap["latitude"], colmap["longitude"], colmap["depth"], colmap["mag"]]).copy()

    df["date"] = df[tcol].dt.floor("D")
    df = df[(df["date"] >= pd.to_datetime(start_date, utc=True)) &
            (df["date"] <  pd.to_datetime(end_date, utc=True))].copy()

    lat = df[colmap["latitude"]].astype(float)
    lon = df[colmap["longitude"]].astype(float)
    df = df[lat.between(lat_bounds[0], lat_bounds[1]) & lon.between(lon_bounds[0], lon_bounds[1])].copy()

    if depth_clip is not None:
        df[colmap["depth"]] = df[colmap["depth"]].astype(float).clip(depth_clip[0], depth_clip[1])
    if mag_clip is not None:
        df[colmap["mag"]] = df[colmap["mag"]].astype(float).clip(mag_clip[0], mag_clip[1])

    df["x_lat"] = (df[colmap["latitude"]].astype(float) - lat_bounds[0]) / (lat_bounds[1] - lat_bounds[0])
    df["x_lon"] = (df[colmap["longitude"]].astype(float) - lon_bounds[0]) / (lon_bounds[1] - lon_bounds[0])

    depth_vals = df[colmap["depth"]].astype(float).to_numpy()
    mag_vals = df[colmap["mag"]].astype(float).to_numpy()

    def get_range(v: np.ndarray, mode: str) -> Tuple[float, float]:
        if v.size == 0:
            return (0.0, 1.0)
        if mode == "minmax":
            return (float(np.min(v)), float(np.max(v)))
        if mode == "p995":
            lo = float(np.quantile(v, 0.005))
            hi = float(np.quantile(v, 0.995))
            if hi <= lo:
                return (float(np.min(v)), float(np.max(v)))
            return (lo, hi)
        raise ValueError("mode must be 'minmax' or 'p995'")

    dmin, dmax = get_range(depth_vals, depth_norm)
    mmin, mmax = get_range(mag_vals, mag_norm)

    df["x_depth"] = (df[colmap["depth"]].astype(float) - dmin) / (dmax - dmin + 1e-12)
    df["x_mag"]   = (df[colmap["mag"]].astype(float) - mmin) / (mmax - mmin + 1e-12)

    for c in ["x_lat", "x_lon", "x_depth", "x_mag"]:
        df[c] = df[c].clip(0.0, 1.0)

    processes: List[np.ndarray] = []
    dates: List[pd.Timestamp] = []
    for d, g in df.groupby("date"):
        pts = g[["x_lat", "x_lon", "x_depth", "x_mag"]].to_numpy(dtype=float)
        processes.append(pts)
        dates.append(d)

    info = {
        "csv_path": csv_path,
        "start_date": start_date,
        "end_date": end_date,
        "lat_bounds": lat_bounds,
        "lon_bounds": lon_bounds,
        "depth_range_used": (dmin, dmax),
        "mag_range_used": (mmin, mmax),
        "n_days": len(processes),
        "n_events_total": int(sum(p.shape[0] for p in processes)),
        "depth_norm": depth_norm,
        "mag_norm": mag_norm,
    }

    dates_naive = [pd.Timestamp(d).tz_convert(None) for d in dates]
    return processes, np.array(dates_naive, dtype="datetime64[ns]"), info


# ======================================================
# Pooling utility
# ======================================================

def pooled_points_from_processes(
    processes: List[np.ndarray],
    cap: Optional[int],
    rng: Optional[np.random.Generator] = None
) -> Tuple[np.ndarray, int]:
    """
    Pool events across processes.

    Returns:
      pooled_points: (N_used, D)
      total_events: total number of events across ALL processes before cap
    """
    if len(processes) == 0:
        return np.zeros((0, 0)), 0

    D = processes[0].shape[1]
    total_events = int(sum(int(ev.shape[0]) for ev in processes))

    if total_events == 0:
        return np.zeros((0, D)), 0

    if cap is None or cap >= total_events:
        pooled = np.vstack([ev for ev in processes if ev.size != 0])
        return pooled, total_events

    if cap <= 0:
        return np.zeros((0, D)), total_events

    if rng is None:
        rng = np.random.default_rng(0)

    reservoir = np.empty((cap, D), dtype=float)
    filled = 0
    seen = 0
    for ev in processes:
        if ev.size == 0:
            continue
        for x in ev:
            seen += 1
            if filled < cap:
                reservoir[filled, :] = x
                filled += 1
            else:
                j = int(rng.integers(1, seen + 1))
                if j <= cap:
                    reservoir[j - 1, :] = x
    return reservoir[:filled].copy(), total_events


# ======================================================
# Empirical coefficient tensor: per-process sufficient stats
# ======================================================

def tensor_outer_from_cluster_feats(feats: List[np.ndarray]) -> np.ndarray:
    out = feats[0]
    for f in feats[1:]:
        out = np.tensordot(out, f, axes=0)
    return out


def compute_process_summaries(
    processes: List[np.ndarray],
    cluster_bases: List[ClusterBasis],
) -> List[np.ndarray]:
    p = [cb.p for cb in cluster_bases]
    out: List[np.ndarray] = []
    for ev in processes:
        Ti = np.zeros(p, dtype=float)
        if ev.size != 0:
            for x in ev:
                feats = [cb.eval(x) for cb in cluster_bases]
                Ti += tensor_outer_from_cluster_feats(feats)
        out.append(Ti)
    return out


def aggregate_B_from_summaries(
    summaries: List[np.ndarray],
    indices: np.ndarray,
) -> np.ndarray:
    if indices.size == 0:
        raise ValueError("indices must be nonempty")
    B = np.zeros_like(summaries[0])
    for i in indices:
        B += summaries[int(i)]
    B /= float(indices.size)
    return B


# ======================================================
# Matrix method (s=2)
# ======================================================

def soft_svt(B: np.ndarray, gamma: float) -> np.ndarray:
    U, svals, Vt = svd(B, full_matrices=False)
    s_thr = np.maximum(svals - gamma, 0.0)
    return (U * s_thr) @ Vt


def make_folds(n: int, k: int, rng: np.random.Generator) -> List[np.ndarray]:
    if k < 2:
        raise ValueError("k must be >= 2")
    perm = rng.permutation(n)
    sizes = [n // k] * k
    for i in range(n - sum(sizes)):
        sizes[i] += 1
    folds: List[np.ndarray] = []
    start = 0
    for sz in sizes:
        folds.append(perm[start:start + sz])
        start += sz
    return folds


def choose_gamma_cv_from_summaries(
    summaries: List[np.ndarray],
    gammas: List[float],
    k_folds: int,
    rng: np.random.Generator
) -> float:
    n = len(summaries)
    folds = make_folds(n, k_folds, rng)
    fold_sizes = np.array([len(idx) for idx in folds], dtype=float)

    B_fold = [aggregate_B_from_summaries(summaries, idx) for idx in folds]

    best_gamma = float(gammas[0])
    best_score = float("inf")
    total_n = float(np.sum(fold_sizes))

    for gamma in gammas:
        scores: List[float] = []
        for t in range(k_folds):
            test_w = fold_sizes[t]
            train_w = total_n - test_w
            if train_w <= 0:
                continue

            B_train_num = np.zeros_like(B_fold[0])
            for j in range(k_folds):
                if j == t:
                    continue
                B_train_num += fold_sizes[j] * B_fold[j]
            B_train = B_train_num / train_w

            B_soft = soft_svt(B_train, float(gamma))
            diff = B_fold[t] - B_soft
            scores.append(float(np.sum(diff * diff)))

        score = float(np.mean(scores)) if scores else float("inf")
        if score < best_score:
            best_score = score
            best_gamma = float(gamma)

    return best_gamma


def matrix_estimator_from_B(
    B_hat: np.ndarray,
    cluster_bases: List[ClusterBasis],
    gamma: float
) -> Callable[[np.ndarray], float]:
    B_soft = soft_svt(B_hat, float(gamma))
    cb1, cb2 = cluster_bases

    def lam_hat(x: np.ndarray) -> float:
        v1 = cb1.eval(x)
        v2 = cb2.eval(x)
        return max(float(v1 @ B_soft @ v2), 0.0)

    def lam_hat_batch(X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        V1 = cb1.eval_batch(X)
        V2 = cb2.eval_batch(X)
        vals = np.einsum("bi,ij,bj->b", V1, B_soft, V2)
        return np.maximum(vals, 0.0)

    lam_hat.batch = lam_hat_batch  # type: ignore[attr-defined]
    return lam_hat


# ======================================================
# Tensor method (s>=3)
# ======================================================

def matricize(B: np.ndarray, mode: int) -> np.ndarray:
    return np.reshape(np.moveaxis(B, mode, 0), (B.shape[mode], -1))


def mode_product(B: np.ndarray, M: np.ndarray, mode: int) -> np.ndarray:
    Bm = matricize(B, mode)
    Bm_new = M @ Bm
    other_dims = [B.shape[k] for k in range(B.ndim) if k != mode]
    shaped = np.reshape(Bm_new, (M.shape[0], *other_dims))
    return np.moveaxis(shaped, 0, mode)


def proj_onto_columns(U: np.ndarray) -> np.ndarray:
    return U @ U.T


def kron_excluding(U_list: List[np.ndarray], exclude: int) -> np.ndarray:
    mats = [U_list[k] for k in range(len(U_list)) if k != exclude]
    K = mats[0]
    for M in mats[1:]:
        K = np.kron(K, M)
    return K


def select_tucker_ranks_by_ratio(
    B_hat: np.ndarray,
    tau: float,
    max_rank: Optional[int] = None
) -> List[int]:
    s = B_hat.ndim
    ranks: List[int] = []
    for j in range(s):
        Mj = matricize(B_hat, j)
        svals = svd(Mj, full_matrices=False, compute_uv=False)
        if len(svals) <= 1 or svals[0] <= 1e-12:
            Rj = 1
        else:
            ratios = svals[:-1] / np.maximum(svals[1:], 1e-12)
            idx = np.where(ratios > tau)[0]
            if len(idx) == 0:
                Rj = 1
            else:
                k = int(np.max(idx))
                Rj = k + 2
        if max_rank is not None:
            Rj = min(Rj, int(max_rank), B_hat.shape[j])
        else:
            Rj = min(Rj, B_hat.shape[j])
        ranks.append(int(Rj))
    return ranks


def tensor_estimator_alg1_from_summaries(
    summaries: List[np.ndarray],
    cluster_bases: List[ClusterBasis],
    ranks: List[int],
    rng: np.random.Generator,
    sample_split: bool = True
) -> Callable[[np.ndarray], float]:
    s = len(cluster_bases)
    assert s >= 3
    assert len(ranks) == s

    B_tilde = build_tensor_core_from_summaries(
        summaries=summaries,
        cluster_bases=cluster_bases,
        ranks=ranks,
        rng=rng,
        sample_split=sample_split,
    )

    def lam_hat(x: np.ndarray) -> float:
        x = np.asarray(x).reshape(-1)
        val: Any = B_tilde
        for j in range(s):
            vj = cluster_bases[j].eval(x)
            val = np.tensordot(val, vj, axes=(0, 0))
        return max(float(val), 0.0)

    def lam_hat_batch(X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        V = [cb.eval_batch(X) for cb in cluster_bases]
        if s == 3:
            vals = np.einsum("ijk,bi,bj,bk->b", B_tilde, V[0], V[1], V[2])
        elif s == 4:
            vals = np.einsum("ijkl,bi,bj,bk,bl->b", B_tilde, V[0], V[1], V[2], V[3])
        else:
            vals = np.zeros(X.shape[0], dtype=float)
            for i in range(X.shape[0]):
                vals[i] = lam_hat(X[i])
        return np.maximum(vals, 0.0)

    lam_hat.batch = lam_hat_batch  # type: ignore[attr-defined]
    return lam_hat


# ======================================================
# KIE baseline
# ======================================================

def scott_bandwidth(points: np.ndarray) -> float:
    n_eff, D = points.shape
    if n_eff <= 1:
        return 1.0
    std = np.std(points, axis=0, ddof=1)
    s = float(np.mean(std))
    h = (n_eff ** (-1.0 / (D + 4.0))) * s
    return max(h, 1e-6)


def kie_gaussian_from_points(
    pooled_points: np.ndarray,
    n_processes: int,
    c_scott: float = 1.0,
    bandwidth: Optional[float] = None,
    grid_batch_size: int = 256,
    point_batch_size: int = 5000,
) -> Callable[[np.ndarray], float]:
    X = np.asarray(pooled_points, dtype=float)
    if X.shape[0] == 0:
        return lambda x: 0.0

    D = X.shape[1]
    if bandwidth is None:
        h = float(c_scott) * scott_bandwidth(X)
    else:
        h = float(bandwidth)
    h = max(h, 1e-6)

    inv_h = 1.0 / h
    const = (2.0 * np.pi) ** (-D / 2.0) * (inv_h ** D)
    X_norm2 = np.sum(X * X, axis=1)

    def lam_hat(x: np.ndarray) -> float:
        x = np.asarray(x, dtype=float).reshape(1, -1)
        x_norm2 = float(np.sum(x * x))
        cross = (X @ x.T).reshape(-1)
        sq = (x_norm2 + X_norm2 - 2.0 * cross) * (inv_h ** 2)
        k = const * np.exp(-0.5 * sq)
        return float(np.sum(k) / n_processes)

    def lam_hat_batch(points: np.ndarray) -> np.ndarray:
        G = np.asarray(points, dtype=float)
        out = np.zeros(G.shape[0], dtype=float)
        inv_h2 = inv_h ** 2

        for a in range(0, G.shape[0], grid_batch_size):
            Gb = G[a:a + grid_batch_size]
            Gb_norm2 = np.sum(Gb * Gb, axis=1)
            acc = np.zeros(Gb.shape[0], dtype=float)

            for b in range(0, X.shape[0], point_batch_size):
                Xb = X[b:b + point_batch_size]
                Xb_norm2 = X_norm2[b:b + point_batch_size]
                cross = Gb @ Xb.T
                sq = (Gb_norm2[:, None] + Xb_norm2[None, :] - 2.0 * cross) * inv_h2
                acc += np.sum(np.exp(-0.5 * sq), axis=1)

            out[a:a + grid_batch_size] = (const * acc) / n_processes

        return out

    lam_hat.batch = lam_hat_batch  # type: ignore[attr-defined]
    return lam_hat


# ======================================================
# Real-data fitting wrappers: Tucker_grouped / KIE
# ======================================================

def fit_tucker_grouped_estimator_realdata(
    train_processes: List[np.ndarray],
    D: int,
    s: int,
    m: int,
    basis_alpha: float,
    gammas: List[float],
    k_folds_gamma: int,
    tau_rank: float,
    max_rank: Optional[int],
    rng: np.random.Generator,
    pilot_cap_for_corr: int = 20000,
    sample_split_tensor: bool = True,
) -> Tuple[Callable[[np.ndarray], float], Dict[str, Any]]:
    pilot_points, pilot_total = pooled_points_from_processes(train_processes, cap=pilot_cap_for_corr, rng=rng)
    corr = estimate_corr_from_points(pilot_points) if pilot_points.shape[0] > 0 else np.eye(D)
    clusters = greedy_corr_clustering(corr, s=s)

    poly = polynomial(m, basis_alpha)
    cluster_bases = [ClusterBasis(coords=cl, m=m, alpha=basis_alpha, poly=poly) for cl in clusters]

    summaries = compute_process_summaries(train_processes, cluster_bases)
    idx_all = np.arange(len(train_processes), dtype=int)
    B_all = aggregate_B_from_summaries(summaries, idx_all)

    meta: Dict[str, Any] = {
        "clusters": clusters,
        "pilot_points_used": int(pilot_points.shape[0]),
        "pilot_total_events": int(pilot_total),
        "B_shape": tuple(B_all.shape),
    }

    if s == 2:
        gamma_star = choose_gamma_cv_from_summaries(
            summaries=summaries,
            gammas=gammas,
            k_folds=k_folds_gamma,
            rng=rng
        )
        lam_hat = matrix_estimator_from_B(B_all, cluster_bases, gamma=gamma_star)
        lam_marg_exact = matrix_exact_marginal2d_from_B(B_all, cluster_bases, gamma=gamma_star)
        lam_hat.marginal2d_exact = lam_marg_exact  # type: ignore[attr-defined]
        meta["gamma_star"] = float(gamma_star)
    else:
        ranks = select_tucker_ranks_by_ratio(B_all, tau=tau_rank, max_rank=max_rank)

        fit_seed = int(rng.integers(1, 2**31 - 1))
        fit_rng1 = np.random.default_rng(fit_seed)
        fit_rng2 = np.random.default_rng(fit_seed)

        lam_hat = tensor_estimator_alg1_from_summaries(
            summaries=summaries,
            cluster_bases=cluster_bases,
            ranks=ranks,
            rng=fit_rng1,
            sample_split=sample_split_tensor
        )

        B_tilde = build_tensor_core_from_summaries(
            summaries=summaries,
            cluster_bases=cluster_bases,
            ranks=ranks,
            rng=fit_rng2,
            sample_split=sample_split_tensor,
        )
        lam_marg_exact = tensor_exact_marginal2d_from_B(B_tilde, cluster_bases)
        lam_hat.marginal2d_exact = lam_marg_exact  # type: ignore[attr-defined]

        meta["ranks"] = [int(r) for r in ranks]

    return lam_hat, meta


def fit_kie_realdata(
    train_processes: List[np.ndarray],
    c_scott: float,
    max_points_kie: Optional[int],
    rng: np.random.Generator,
) -> Tuple[Callable[[np.ndarray], float], Dict[str, Any]]:
    pooled_points, total_events = pooled_points_from_processes(train_processes, cap=max_points_kie, rng=rng)
    lam_hat = kie_gaussian_from_points(
        pooled_points=pooled_points,
        n_processes=len(train_processes),
        c_scott=c_scott,
        bandwidth=None
    )
    meta = {
        "pooled_points_used": int(pooled_points.shape[0]),
        "pooled_total_events": int(total_events),
        "max_points_kie": max_points_kie,
    }
    return lam_hat, meta


# ======================================================
# Splits over DAYS
# ======================================================

def make_day_splits(
    n_days: int,
    n_splits: int = 30,
    train_frac: float = 0.75,
    rng: Optional[np.random.Generator] = None
) -> List[Tuple[np.ndarray, np.ndarray]]:
    if rng is None:
        rng = np.random.default_rng(0)
    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    for _ in range(n_splits):
        perm = rng.permutation(n_days)
        n_train = int(train_frac * n_days)
        tr = perm[:n_train]
        te = perm[n_train:]
        splits.append((tr, te))
    return splits


# ======================================================
# Labels / summaries
# ======================================================

def _mean_std(x: List[float]) -> Tuple[float, float]:
    if len(x) == 0:
        return (float("nan"), float("nan"))
    arr = np.asarray(x, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return (float("nan"), float("nan"))
    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return mu, sd


def _label_tucker_grouped(D: int, m: int, s: int) -> str:
    return f"Tucker_grouped(D={D},m={m},s={s})"


def _label_kie(D: int, c_scott: float) -> str:
    return f"KIE(D={D})"










# ======================================================
# SW2-only runner
# ======================================================

def run_realdata_earthquake_experiment_sw2_only(
    csv_path: str,
    start_date: str = "1990-01-01",
    end_date: str = "2025-01-01",
    depth_norm: Literal["minmax", "p995"] = "minmax",
    mag_norm: Literal["minmax", "p995"] = "minmax",

    D: int = 4,
    ms: Iterable[int] = (6,),
    ss: Iterable[int] = (2, 3, 4),
    basis_alpha: float = 1.0,
    gammas: Optional[List[float]] = None,
    k_folds_gamma: int = 5,
    tau_rank: float = 2.3,
    max_rank: Optional[int] = 50,
    sample_split_tensor: bool = True,
    pilot_cap_for_corr: int = 20000,

    c_scotts: Iterable[float] = (1.0,),
    max_points_kie: Optional[int] = None,

    compute_sw2: bool = True,
    sw2_n_proj: int = 200,
    sw2_standardize: bool = True,
    sw2_chunk_size: int = 64,
    sw2_sampling_grid_cap_points: int = 20000,
    sw2_max_test_points: Optional[int] = 5000,

    n_splits: int = 30,
    train_frac: float = 0.75,
    rng_seed: int = 123,
    mode: RunMode = "both",

    verbose: bool = True,
) -> Dict[str, Any]:

    if D != 4:
        raise ValueError("For this earthquake adapter, D is expected to be 4 (lat, lon, depth, mag).")

    if gammas is None:
        gammas = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]

    ms = list(ms)
    ss = list(ss)
    c_scotts = list(c_scotts)

    rng = np.random.default_rng(rng_seed)

    processes, dates, info = load_earthquake_processes_daily(
        csv_path=csv_path,
        start_date=start_date,
        end_date=end_date,
        depth_norm=depth_norm,
        mag_norm=mag_norm,
    )

    n_days = len(processes)
    if n_days < 10:
        raise RuntimeError(f"Too few days after filtering: n_days={n_days}")

    splits = make_day_splits(
        n_days=n_days,
        n_splits=n_splits,
        train_frac=train_frac,
        rng=rng,
    )

    tucker_grouped_configs = [(m, s) for m in ms for s in ss]
    kie_configs = list(c_scotts)

    sw2_by_model: Dict[str, List[float]] = {}
    split_logs: List[Dict[str, Any]] = []
    timer = BlockTimer()

    for split_id, (tr_idx, te_idx) in enumerate(splits):
        split_rng = np.random.default_rng(int(rng.integers(1, 2**31 - 1)))

        train_procs = [processes[int(i)] for i in tr_idx]
        test_procs = [processes[int(i)] for i in te_idx]

        t0 = time.perf_counter()
        X_test_sw2, total_test_events = pooled_points_from_processes(
            test_procs,
            cap=sw2_max_test_points,
            rng=split_rng,
        )
        t_build_sw2_test = time.perf_counter() - t0
        timer.add("build_sw2_test_points", t_build_sw2_test)

        estimators: Dict[str, Callable[[np.ndarray], float]] = {}

        meta_this_split: Dict[str, Any] = {
            "split_id": int(split_id),
            "train_days": int(len(train_procs)),
            "test_days": int(len(test_procs)),
            "test_events_total": int(total_test_events),
            "sw2_test_points_used": int(X_test_sw2.shape[0]),
            "models": {},
            "timing": {
                "build_sw2_test_points": float(t_build_sw2_test),
            },
            "sw2_per_model": {},
        }

        if mode in ("kie", "both"):
            for c in kie_configs:
                t0 = time.perf_counter()
                lam_kie, mk = fit_kie_realdata(
                    train_processes=train_procs,
                    c_scott=float(c),
                    max_points_kie=max_points_kie,
                    rng=split_rng,
                )
                dt = time.perf_counter() - t0
                timer.add("fit_kie", dt)

                lbl = _label_kie(D=D, c_scott=float(c))
                estimators[lbl] = lam_kie
                meta_this_split["models"][lbl] = {
                    "type": "KIE",
                    **mk,
                    "fit_time": float(dt),
                }

        if mode in ("tucker_grouped", "both"):
            for (m, s) in tucker_grouped_configs:
                t0 = time.perf_counter()
                lam_s, ms_meta = fit_tucker_grouped_estimator_realdata(
                    train_processes=train_procs,
                    D=D,
                    s=int(s),
                    m=int(m),
                    basis_alpha=basis_alpha,
                    gammas=gammas,
                    k_folds_gamma=k_folds_gamma,
                    tau_rank=tau_rank,
                    max_rank=max_rank,
                    rng=split_rng,
                    pilot_cap_for_corr=pilot_cap_for_corr,
                    sample_split_tensor=sample_split_tensor,
                )
                dt = time.perf_counter() - t0
                timer.add(f"fit_tucker_grouped_s{s}_m{m}", dt)

                lbl = _label_tucker_grouped(D=D, m=int(m), s=int(s))
                estimators[lbl] = lam_s
                meta_this_split["models"][lbl] = {
                    "type": "Tucker_grouped",
                    "m": int(m),
                    "s": int(s),
                    **ms_meta,
                    "fit_time": float(dt),
                }

        labels = sorted(list(estimators.keys()))

        # ======================================================
        # SW2 evaluation only
        # ======================================================

        t0 = time.perf_counter()

        if compute_sw2 and X_test_sw2.shape[0] > 0:
            for lbl in labels:
                X_gen = sample_from_estimated_intensity_on_grid(
                    lam_hat=estimators[lbl],
                    D=D,
                    n_samples=X_test_sw2.shape[0],
                    rng=np.random.default_rng(
                        int(split_rng.integers(1, 2**31 - 1))
                    ),
                    max_grid_points=sw2_sampling_grid_cap_points,
                )

                sw2_val = sliced_wasserstein_2(
                    X_gen,
                    X_test_sw2,
                    n_proj=sw2_n_proj,
                    seed=int(split_rng.integers(1, 2**31 - 1)),
                    standardize=sw2_standardize,
                    chunk_size=sw2_chunk_size,
                )

                sw2_by_model.setdefault(lbl, []).append(float(sw2_val))
                meta_this_split["sw2_per_model"][lbl] = float(sw2_val)

        else:
            for lbl in labels:
                sw2_by_model.setdefault(lbl, []).append(float("nan"))
                meta_this_split["sw2_per_model"][lbl] = float("nan")

        t_sw2 = time.perf_counter() - t0
        timer.add("eval_sw2", t_sw2)
        meta_this_split["timing"]["eval_sw2"] = float(t_sw2)

        split_logs.append(meta_this_split)

        if verbose:
            print(
                f"[split {split_id+1:02d}/{n_splits}] "
                f"trainDays={len(train_procs)} testDays={len(test_procs)} "
                f"sw2TestPts={X_test_sw2.shape[0]} "
                f"models={len(labels)} sw2Eval={t_sw2:.2f}s"
            )

    sw2_summary: Dict[str, Any] = {}
    for lbl, vals in sw2_by_model.items():
        mu, sd = _mean_std(vals)
        sw2_summary[lbl] = {
            "mean": float(mu),
            "std": float(sd),
            "all": vals,
        }

    out: Dict[str, Any] = {
        "data_info": info,
        "settings": {
            "D": D,
            "ms": ms,
            "ss": ss,
            "basis_alpha": basis_alpha,
            "gammas": gammas,
            "k_folds_gamma": k_folds_gamma,
            "tau_rank": tau_rank,
            "max_rank": max_rank,
            "sample_split_tensor": sample_split_tensor,
            "pilot_cap_for_corr": pilot_cap_for_corr,


            "max_points_kie": max_points_kie,

            "compute_sw2": compute_sw2,
            "sw2_n_proj": sw2_n_proj,
            "sw2_standardize": sw2_standardize,
            "sw2_chunk_size": sw2_chunk_size,
            "sw2_sampling_grid_cap_points": sw2_sampling_grid_cap_points,
            "sw2_max_test_points": sw2_max_test_points,
            "n_splits": n_splits,
            "train_frac": train_frac,
            "rng_seed": rng_seed,
            "mode": mode,
        },
        "results": {
            "sw2_vs_testset_by_model": sw2_summary,
        },
        "timing_seconds_total": {
            "build_sw2_test_points": timer.get("build_sw2_test_points"),
            "fit_kie": timer.get("fit_kie"),
            "eval_sw2": timer.get("eval_sw2"),
        },
        "timing_seconds_per_split": split_logs,
    }

    if verbose:
        print("\n=== SUMMARY: SW2 VS TEST SET (mean ± std over splits) ===")
        rows = []
        for lbl, d in sw2_summary.items():
            rows.append((d["mean"], d["std"], lbl))
        rows.sort(key=lambda z: z[0])

        for mu, sd, lbl in rows:
            print(f"  {lbl} : SW2={mu:.4f} ± {sd:.4f}")

    return out

# ======================================================
# Executable configuration
# ======================================================

if __name__ == "__main__":
    from pathlib import Path

    BASE_DIR = Path(__file__).resolve().parents[1]
    DATA_DIR = BASE_DIR / "data"
    CSV_PATH = DATA_DIR / "earthquake.csv"

    KIE_INTERNAL_SCOTT_MULTIPLIER = 2.3

    results = run_realdata_earthquake_experiment_sw2_only(
        csv_path=str(CSV_PATH),
        start_date="1990-01-01",
        end_date="2025-01-01",
        depth_norm="minmax",
        mag_norm="minmax",

        D=4,
        ms=[10],
        ss=[2, 3, 4],
        basis_alpha=1.0,
        gammas=[0.0, 0.7, 1.0, 2.0, 5.0],
        k_folds_gamma=5,
        tau_rank=-10000,
        max_rank=10000,
        sample_split_tensor=True,
        pilot_cap_for_corr=200000,

        c_scotts=[KIE_INTERNAL_SCOTT_MULTIPLIER],
        max_points_kie=None,

        compute_sw2=True,
        sw2_n_proj=200,
        sw2_standardize=True,
        sw2_chunk_size=64,
        sw2_sampling_grid_cap_points=20000,
        sw2_max_test_points=5000,

        n_splits=1,
        train_frac=0.75,
        rng_seed=123,
        mode="both",

        verbose=True,
    )

    print("\nCompleted paper-method SW2 computation.")
