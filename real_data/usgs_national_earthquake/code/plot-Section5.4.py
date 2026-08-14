from __future__ import annotations

import os
import time
from pathlib import Path
from dataclasses import dataclass
from typing import List, Callable, Optional, Dict, Tuple, Any, Literal, Iterable

import numpy as np
import pandas as pd
from numpy.linalg import svd


# Clear external PROJ/GDAL environment overrides.
for k in ("PROJ_DATA", "PROJ_LIB", "GDAL_DATA", "GDAL_DRIVER_PATH"):
    os.environ.pop(k, None)

# Use rasterio's bundled projection data when available.
try:
    import rasterio
    import pathlib

    cand = pathlib.Path(rasterio.__file__).resolve().parent / "proj_data"
    if cand.exists():
        os.environ["PROJ_DATA"] = str(cand)
except Exception:
    pass


RunMode = Literal["struct", "kie", "both"]
PlotProjection = Literal["empirical_avg", "slice", "bin", "uniform_mc", "exact_marginal"]


def _iter_polygon_exteriors_xy(geom):
    """Yield (xs, ys) exterior coordinates for Polygon/MultiPolygon/GeometryCollection."""
    if geom is None:
        return
    gt = getattr(geom, "geom_type", None)
    if gt == "Polygon":
        xs, ys = geom.exterior.xy
        yield xs, ys
        return
    if gt == "MultiPolygon":
        for g in geom.geoms:
            xs, ys = g.exterior.xy
            yield xs, ys
        return
    if hasattr(geom, "geoms"):
        for g in geom.geoms:
            yield from _iter_polygon_exteriors_xy(g)


# ======================================================
# Timing utilities
# ======================================================

class BlockTimer:
    """Measure named blocks (sum over calls)."""
    def __init__(self) -> None:
        self._acc: Dict[str, float] = {}

    def add(self, name: str, dt: float) -> None:
        self._acc[name] = self._acc.get(name, 0.0) + float(dt)

    def get(self, name: str) -> float:
        return float(self._acc.get(name, 0.0))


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

    # <1,1>
    G[0, 0] = 1.0

    # <1, phi_0>
    G[0, 1] = h / 2.0
    G[1, 0] = h / 2.0

    # <1, phi_i>, i = 1,...,n-2
    for i in range(1, n - 1):
        G[0, i + 1] = h
        G[i + 1, 0] = h

    # hat-hat diagonal
    G[1, 1] = h / 3.0
    for i in range(2, n):
        G[i, i] = 2.0 * h / 3.0

    # nearest-neighbor off-diagonal
    for i in range(1, n - 1):
        G[i, i + 1] = h / 6.0
        G[i + 1, i] = h / 6.0

    return G


class polynomial:
    """
    Basis collection:
        {1, phi_0, phi_1, ..., phi_{n-2}}

    Then orthonormalize via the Gram matrix and finally apply alpha scaling.
    The returned basis values are exactly what the rest of the STRUCT code uses.
    """

    def __init__(self, n: int, alpha: float) -> None:
        if n < 1:
            raise ValueError("n must be a positive integer.")

        self.n = int(n)
        self.num_basis = int(n)

        G = gram_matrix_one_hat(self.n)

        # Cholesky-based orthonormalization
        self.L = np.linalg.cholesky(G)
        self.Linvt = np.linalg.inv(self.L).T

        self.alpha_vec = float(alpha) * np.ones(self.num_basis, dtype=float)
        self.alpha_vec[0] = 1.0

        raw_integrals = G[0, :].copy()
        self.integral_vec = (raw_integrals @ self.Linvt) * self.alpha_vec

    def _hat_basis_values(self, x: np.ndarray) -> np.ndarray:
        """
        Evaluate the raw basis {1, phi_0, ..., phi_{n-2}} on [0,1].

        Returns shape (len(x), n).
        """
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

        v = self.poly.eval_all(X_full[:, self.coords[0]])
        out = v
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
# Exact marginal helpers for STRUCT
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
# Real-data fitting wrappers (STRUCT / KIE)
# ======================================================

def fit_structured_estimator_realdata(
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
        "c_scott": float(c_scott),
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
# Deterministic RNG alignment
# ======================================================

def _consume_rng_like_removed_sw2_setup(
    test_processes: List[np.ndarray],
    rng: np.random.Generator,
    sw2_max_test_points_for_alignment: Optional[int] = 20000,
) -> None:
    """
    Advance the generator through capped reservoir sampling so subsequent
    estimator inputs remain deterministic for the documented configuration.
    """
    _ = pooled_points_from_processes(
        test_processes,
        cap=sw2_max_test_points_for_alignment,
        rng=rng,
    )

# ======================================================
# CONUS map plotting utilities
# ======================================================

def make_conus_lonlat_grid(
    lon_bounds: Tuple[float, float],
    lat_bounds: Tuple[float, float],
    nx: int = 80,
    ny: int = 50
) -> Tuple[np.ndarray, np.ndarray]:
    lons = np.linspace(lon_bounds[0], lon_bounds[1], nx)
    lats = np.linspace(lat_bounds[0], lat_bounds[1], ny)
    LON, LAT = np.meshgrid(lons, lats)
    return LON, LAT


def normalize_lonlat_to_unit(
    LON: np.ndarray,
    LAT: np.ndarray,
    lon_bounds: Tuple[float, float],
    lat_bounds: Tuple[float, float]
) -> Tuple[np.ndarray, np.ndarray]:
    x_lon = (LON - lon_bounds[0]) / (lon_bounds[1] - lon_bounds[0])
    x_lat = (LAT - lat_bounds[0]) / (lat_bounds[1] - lat_bounds[0])
    return np.clip(x_lon, 0.0, 1.0), np.clip(x_lat, 0.0, 1.0)


def _pooled_marks_from_test(test_processes: List[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    pooled, _ = pooled_points_from_processes(test_processes, cap=None, rng=rng)
    if pooled.shape[0] == 0:
        return np.zeros((0, 2), dtype=float)
    return np.clip(pooled[:, 2:4], 0.0, 1.0)


def sample_marks_empirical(test_processes: List[np.ndarray], n_samples: int, rng: np.random.Generator) -> np.ndarray:
    marks_all = _pooled_marks_from_test(test_processes, rng=rng)
    if marks_all.shape[0] == 0:
        return rng.uniform(0.0, 1.0, size=(n_samples, 2))
    idx = rng.integers(0, marks_all.shape[0], size=n_samples)
    return marks_all[idx]


def sample_marks_empirical_in_bin(
    test_processes: List[np.ndarray],
    n_samples: int,
    depth_bin: Tuple[float, float],
    mag_bin: Tuple[float, float],
    rng: np.random.Generator,
) -> np.ndarray:
    marks_all = _pooled_marks_from_test(test_processes, rng=rng)
    if marks_all.shape[0] == 0:
        return rng.uniform(0.0, 1.0, size=(n_samples, 2))

    lo_d, hi_d = depth_bin
    lo_m, hi_m = mag_bin
    sel = (
        (marks_all[:, 0] >= lo_d) & (marks_all[:, 0] <= hi_d) &
        (marks_all[:, 1] >= lo_m) & (marks_all[:, 1] <= hi_m)
    )
    marks_bin = marks_all[sel]
    if marks_bin.shape[0] == 0:
        idx = rng.integers(0, marks_all.shape[0], size=n_samples)
        return marks_all[idx]
    idx = rng.integers(0, marks_bin.shape[0], size=n_samples)
    return marks_bin[idx]


def sample_marks_uniform(n_samples: int, rng: np.random.Generator) -> np.ndarray:
    return rng.uniform(0.0, 1.0, size=(n_samples, 2))


def project_intensity_to_spatial_map(
    lam_hat: Callable[[np.ndarray], float],
    LON: np.ndarray,
    LAT: np.ndarray,
    lon_bounds: Tuple[float, float],
    lat_bounds: Tuple[float, float],
    marks: np.ndarray,
) -> np.ndarray:
    x_lon, x_lat = normalize_lonlat_to_unit(LON, LAT, lon_bounds, lat_bounds)
    ny, nx = LON.shape
    G = ny * nx
    XY = np.column_stack([x_lat.reshape(-1), x_lon.reshape(-1)])

    lam_batch = getattr(lam_hat, "batch", None)
    use_batch = callable(lam_batch)

    Z_acc = np.zeros(G, dtype=float)
    M = int(marks.shape[0])

    for j in range(M):
        dm = float(marks[j, 0])
        mm = float(marks[j, 1])
        P = np.zeros((G, 4), dtype=float)
        P[:, 0:2] = XY
        P[:, 2] = dm
        P[:, 3] = mm

        if use_batch:
            vals = lam_batch(P)  # type: ignore[misc]
        else:
            vals = np.array([lam_hat(P[i]) for i in range(G)], dtype=float)

        Z_acc += np.asarray(vals, dtype=float)

    return (Z_acc / max(M, 1)).reshape(ny, nx)


def exact_marginal2d_to_spatial_map(
    lam_marg2d: Callable[[np.ndarray], float],
    LON: np.ndarray,
    LAT: np.ndarray,
    lon_bounds: Tuple[float, float],
    lat_bounds: Tuple[float, float],
) -> np.ndarray:
    x_lon, x_lat = normalize_lonlat_to_unit(LON, LAT, lon_bounds, lat_bounds)
    ny, nx = LON.shape
    X12 = np.column_stack([x_lat.reshape(-1), x_lon.reshape(-1)])

    lam_batch = getattr(lam_marg2d, "batch", None)
    if callable(lam_batch):
        vals = lam_batch(X12)
    else:
        vals = np.array([lam_marg2d(x) for x in X12], dtype=float)

    return np.asarray(vals, dtype=float).reshape(ny, nx)


def slice_intensity_to_spatial_map(
    lam_hat: Callable[[np.ndarray], float],
    LON: np.ndarray,
    LAT: np.ndarray,
    lon_bounds: Tuple[float, float],
    lat_bounds: Tuple[float, float],
    depth0: float,
    mag0: float,
) -> np.ndarray:
    depth0 = float(np.clip(depth0, 0.0, 1.0))
    mag0 = float(np.clip(mag0, 0.0, 1.0))

    x_lon, x_lat = normalize_lonlat_to_unit(LON, LAT, lon_bounds, lat_bounds)
    ny, nx = LON.shape
    G = ny * nx
    XY = np.column_stack([x_lat.reshape(-1), x_lon.reshape(-1)])

    P = np.zeros((G, 4), dtype=float)
    P[:, 0:2] = XY
    P[:, 2] = depth0
    P[:, 3] = mag0

    lam_batch = getattr(lam_hat, "batch", None)
    if callable(lam_batch):
        vals = lam_batch(P)  # type: ignore[misc]
    else:
        vals = np.array([lam_hat(P[i]) for i in range(G)], dtype=float)

    return np.asarray(vals, dtype=float).reshape(ny, nx)


def empirical_test_spatial_intensity_map(
    test_processes: List[np.ndarray],
    LON: np.ndarray,
    LAT: np.ndarray,
    lon_bounds: Tuple[float, float],
    lat_bounds: Tuple[float, float],
    smooth_sigma_cells: float = 1.0,
) -> np.ndarray:
    """
    Empirical spatial intensity map from pooled test events using only (lat, lon).
    Output scale:
        (# events in cell) / (# test days * cell area in normalized [0,1]^2)
    """
    pooled, _ = pooled_points_from_processes(
        test_processes,
        cap=None,
        rng=np.random.default_rng(0),
    )

    ny, nx = LON.shape
    n_test_days = max(len(test_processes), 1)

    if pooled.shape[0] == 0:
        return np.zeros((ny, nx), dtype=float)

    x_lat = np.clip(pooled[:, 0], 0.0, 1.0)
    x_lon = np.clip(pooled[:, 1], 0.0, 1.0)

    H, _, _ = np.histogram2d(
        x_lat,
        x_lon,
        bins=[ny, nx],
        range=[[0.0, 1.0], [0.0, 1.0]],
    )

    if smooth_sigma_cells > 0:
        try:
            from scipy.ndimage import gaussian_filter
            H_sum = float(H.sum())
            H = gaussian_filter(H, sigma=float(smooth_sigma_cells), mode="nearest")
            if H.sum() > 0:
                H = H * (H_sum / H.sum())
        except Exception:
            pass

    cell_area = (1.0 / ny) * (1.0 / nx)
    Z = H / (n_test_days * cell_area)
    return np.asarray(Z, dtype=float)


def lonlat_grid_to_mercator_xy(LON: np.ndarray, LAT: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    from pyproj import Transformer
    tf = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    X, Y = tf.transform(LON, LAT)
    return np.asarray(X, dtype=float), np.asarray(Y, dtype=float)


def load_conus_geom_3857_from_local_admin0(
    admin0_shp_path: str,
    lon_bounds: Tuple[float, float],
    lat_bounds: Tuple[float, float],
):
    import geopandas as gpd
    from shapely.geometry import box

    gdf = gpd.read_file(admin0_shp_path)
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")

    cand = None
    for col in ["ADMIN", "NAME", "name", "admin", "SOVEREIGNT", "sovereignt"]:
        if col in gdf.columns:
            m = gdf[col].astype(str).str.strip().str.lower().eq("united states of america")
            if m.any():
                cand = gdf[m]
                break
    if cand is None:
        for col in gdf.columns:
            if gdf[col].dtype == object:
                m = gdf[col].astype(str).str.contains("United States", case=False, na=False)
                if m.any():
                    cand = gdf[m]
                    break
    if cand is None or cand.shape[0] == 0:
        raise RuntimeError("USA geometry not found in local admin0 shapefile.")

    usa = cand.dissolve().geometry.iloc[0]

    bbox = box(lon_bounds[0], lat_bounds[0], lon_bounds[1], lat_bounds[1])
    conus = usa.intersection(bbox)
    if conus.is_empty:
        raise RuntimeError("CONUS geometry empty after bbox intersection")

    conus_gdf = gpd.GeoDataFrame({"geometry": [conus]}, crs="EPSG:4326").to_crs("EPSG:3857")
    return conus_gdf.geometry.iloc[0]


def load_states_3857_from_local_admin1(
    admin1_shp_path: str,
    conus_geom_3857,
):
    import geopandas as gpd
    gdf = gpd.read_file(admin1_shp_path)
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    gdf_3857 = gdf.to_crs("EPSG:3857")

    states = gdf_3857[gdf_3857.geometry.intersects(conus_geom_3857)].copy()
    if states.shape[0] == 0:
        return None
    states["geometry"] = states.geometry.intersection(conus_geom_3857)
    states = states[~states.is_empty]
    return states


def _geom_to_mpl_path(geom_3857):
    import numpy as np
    from matplotlib.path import Path

    if geom_3857 is None:
        return None

    paths = []

    def _ring_to_path(coords):
        verts = np.asarray(coords, dtype=float)
        if verts.shape[0] < 3:
            return None
        if not (verts[0] == verts[-1]).all():
            verts = np.vstack([verts, verts[0]])
        codes = np.full(len(verts), Path.LINETO, dtype=np.uint8)
        codes[0] = Path.MOVETO
        codes[-1] = Path.CLOSEPOLY
        return Path(verts, codes)

    def _poly_to_paths(poly):
        p = _ring_to_path(list(poly.exterior.coords))
        if p is not None:
            paths.append(p)
        for ring in poly.interiors:
            p = _ring_to_path(list(ring.coords))
            if p is not None:
                paths.append(p)

    gt = getattr(geom_3857, "geom_type", None)
    if gt == "Polygon":
        _poly_to_paths(geom_3857)
    elif gt == "MultiPolygon":
        for poly in geom_3857.geoms:
            _poly_to_paths(poly)
    elif hasattr(geom_3857, "geoms"):
        for g in geom_3857.geoms:
            sub = _geom_to_mpl_path(g)
            if sub is not None:
                paths.append(sub)
    else:
        return None

    if not paths:
        return None

    vertices = np.concatenate([p.vertices for p in paths])
    codes = np.concatenate([p.codes for p in paths])
    return Path(vertices, codes)


def _add_carto_positron_basemap_no_attrib(ax, zoom: int = 5):
    import contextily as cx
    cx.add_basemap(
        ax,
        source=cx.providers.CartoDB.Positron,
        zoom=zoom,
        crs="EPSG:3857",
        attribution_size=6,
    )
    for t in list(ax.texts):
        s = (t.get_text() or "").lower()
        if ("openstreetmap" in s) or ("carto" in s):
            t.remove()


def plot_conus_maps_shared_scale_ctx(
    maps: Dict[str, np.ndarray],
    LON: np.ndarray,
    LAT: np.ndarray,
    lon_bounds: Tuple[float, float],
    lat_bounds: Tuple[float, float],
    title: str = "Estimated earthquake intensity (projected to CONUS)",
    cmap: str = "viridis",
    save_path: Optional[str] = None,
    clip_to_us: bool = True,
    local_admin0_shp: Optional[str] = None,
    outline_lw: float = 1.6,
    local_states_shp: Optional[str] = None,
    draw_states: bool = True,
    lw_states: float = 0.9,
    alpha_states: float = 0.85,
    suptitle_fontsize: int = 26,
    panel_title_fontsize: int = 18,
    panel_w: float = 4.8,
    panel_h: float = 3.2,
    hspace: float = 0.02,
    wspace: float = 0.01,
    basemap_zoom: int = 5,
    raster_alpha: float = 0.78,
) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    labels = list(maps.keys())
    Zs = [np.asarray(maps[k], dtype=float) for k in labels]

    all_vals = np.concatenate([
        z[np.isfinite(z)].ravel() for z in Zs if np.isfinite(z).any()
    ])

    if all_vals.size == 0:
        vmin, vmax = 0.0, 1.0
    else:
        vmin = 0.0
        vmax = float(np.percentile(all_vals, 99))
        if vmax <= vmin:
            vmax = vmin + 1e-12

    X, Y = lonlat_grid_to_mercator_xy(LON, LAT)

    conus_path = None
    conus_geom_3857 = None
    if clip_to_us and local_admin0_shp is not None:
        try:
            conus_geom_3857 = load_conus_geom_3857_from_local_admin0(
                admin0_shp_path=local_admin0_shp,
                lon_bounds=lon_bounds,
                lat_bounds=lat_bounds,
            )
            conus_path = _geom_to_mpl_path(conus_geom_3857)
        except Exception as e:
            print("[plot ctx] WARNING: clip_to_us requested but failed:", repr(e))
            conus_path = None
            conus_geom_3857 = None

    states_gdf = None
    if draw_states and (local_states_shp is not None) and (conus_geom_3857 is not None):
        try:
            states_gdf = load_states_3857_from_local_admin1(local_states_shp, conus_geom_3857)
        except Exception as e:
            print("[plot ctx] WARNING: failed to load states shapefile:", repr(e))
            states_gdf = None

    cmap_obj = plt.get_cmap(cmap).copy()
    cmap_obj.set_bad((1, 1, 1, 0))

    kie_candidates = [k for k in labels if r"\mathrm{KIE}" in k]
    test_candidates = [k for k in labels if r"\mathrm{Test}" in k]
    struct_candidates = [k for k in labels if (r"\mathrm{Mat}" in k and r"\mathrm{Ten}" in k)]

    def _parse_s(lbl: str) -> Optional[int]:
        try:
            j = lbl.index("s=") + 2
            k2 = lbl.index(")", j)
            return int(lbl[j:k2])
        except Exception:
            return None

    struct_with_s = [(k, _parse_s(k)) for k in struct_candidates]
    struct_with_s = [(k, s) for (k, s) in struct_with_s if s is not None]
    struct_with_s.sort(key=lambda t: int(t[1]))
    struct_labels = [k for (k, _) in struct_with_s]

    last_im = None

    def _draw_on_ax(ax, lbl):
        nonlocal last_im
        Z = np.asarray(maps[lbl], dtype=float)

        last_im = ax.pcolormesh(
            X, Y, Z,
            shading="nearest",
            vmin=vmin, vmax=vmax,
            cmap=cmap_obj,
            alpha=raster_alpha,
            zorder=10,
            antialiased=False,
            linewidth=0.0,
            edgecolors="none",
        )

        if conus_path is not None:
            last_im.set_clip_path(conus_path, transform=ax.transData)

        _add_carto_positron_basemap_no_attrib(ax, zoom=basemap_zoom)

        if conus_geom_3857 is not None:
            for xs, ys in _iter_polygon_exteriors_xy(conus_geom_3857):
                ax.plot(xs, ys, linewidth=outline_lw, color="black", alpha=0.95, zorder=30)

        if states_gdf is not None:
            states_gdf.boundary.plot(ax=ax, linewidth=lw_states, color="black", alpha=alpha_states, zorder=29)

        ax.set_axis_off()
        ax.set_title(lbl, fontsize=panel_title_fontsize, fontweight="bold", pad=10)

    preferred_order: List[str] = []

    # First row, first column: empirical test map
    if len(test_candidates) > 0:
        preferred_order.append(sorted(test_candidates)[0])

    # First row, second column: KIE
    if len(kie_candidates) > 0:
        preferred_order.append(sorted(kie_candidates)[0])

    # Matrix and tensor estimators
    preferred_order.extend(struct_labels)

    # Add any remaining labels not already included
    extra_labels = [k for k in labels if k not in preferred_order]
    ordered_labels = preferred_order + extra_labels

    n = len(ordered_labels)
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))

    fig = plt.figure(figsize=(6.2 * ncols, 4.3 * nrows))
    fig.suptitle(title, fontsize=suptitle_fontsize, fontweight="bold", y=0.96)

    for i, lbl in enumerate(ordered_labels, start=1):
        ax = fig.add_subplot(nrows, ncols, i)
        if lbl == "__EMPTY__":
            ax.axis("off")
        else:
            _draw_on_ax(ax, lbl)

    if last_im is not None:
        cax = fig.add_axes([0.905, 0.14, 0.018, 0.74])
        cb = fig.colorbar(last_im, cax=cax)
        cb.ax.tick_params(labelsize=13)

    fig.subplots_adjust(
        left=0.03,
        right=0.89,
        bottom=0.06,
        top=0.86,
        wspace=wspace,
        hspace=hspace,
    )

    if save_path is not None:
        plt.savefig(save_path, dpi=220, bbox_inches="tight")
        print(f"[plot ctx] saved figure to: {save_path}")

    plt.show()



def _label_struct(D: int, m: int, s: int) -> str:
    return rf"$\boldsymbol{{\widehat{{\lambda}}}}_{{\mathrm{{Mat}}/\mathrm{{Ten}}}}\ (m={m},\,D={D},\,s={s})$"


def _label_kie(D: int, c_scott: float) -> str:
    return rf"$\widehat{{\lambda}}_{{\mathrm{{KIE}}}}$"



def _label_test_empirical() -> str:
    return r"$\lambda_{\mathrm{Test}}$"


# ======================================================
# Main runner
# ======================================================

def run_realdata_earthquake_experiment_paper_methods(
    csv_path: str,
    start_date: str = "1990-01-01",
    end_date: str = "2025-01-01",
    depth_norm: Literal["minmax", "p995"] = "minmax",
    mag_norm: Literal["minmax", "p995"] = "minmax",
    D: int = 4,

    # STRUCT
    ms: Iterable[int] = (6,),
    ss: Iterable[int] = (2, 3, 4),
    basis_alpha: float = 1.0,
    gammas: Optional[List[float]] = None,
    k_folds_gamma: int = 5,
    tau_rank: float = 2.3,
    max_rank: Optional[int] = 50,
    sample_split_tensor: bool = True,
    pilot_cap_for_corr: int = 20000,

    # KIE
    c_scotts: Iterable[float] = (1.0,),
    max_points_kie: Optional[int] = None,

    # splits
    n_splits: int = 30,
    train_frac: float = 0.75,
    rng_seed: int = 123,
    mode: RunMode = "both",
    verbose: bool = True,
    # plotting
    make_conus_plots: bool = False,
    plot_split_id: int = 0,
    plot_grid_nx: int = 80,
    plot_grid_ny: int = 50,
    plot_mark_samples: int = 50,
    plot_save_path: Optional[str] = None,
    plot_clip_to_us: bool = True,
    plot_local_admin0_shp: Optional[str] = None,
    plot_local_states_shp: Optional[str] = None,
    plot_projection: PlotProjection = "empirical_avg",
    plot_slice_depth0: float = 0.25,
    plot_slice_mag0: float = 0.50,
    plot_depth_bin: Tuple[float, float] = (0.0, 0.35),
    plot_mag_bin: Tuple[float, float] = (0.0, 0.60),
    basemap_zoom: int = 5,
    raster_alpha: float = 0.78,

    # test-set plotting
    add_test_map_to_plots: bool = True,
    test_map_smooth_sigma_cells: float = 1.0,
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

    splits = make_day_splits(n_days, n_splits=n_splits, train_frac=train_frac, rng=rng)

    struct_configs = [(m, s) for m in ms for s in ss]
    kie_configs = list(c_scotts)

    split_logs: List[Dict[str, Any]] = []
    timer = BlockTimer()
    plot_payload: Optional[Dict[str, Any]] = None

    for split_id, (tr_idx, te_idx) in enumerate(splits):
        split_rng = np.random.default_rng(int(rng.integers(1, 2**31 - 1)))

        train_procs = [processes[int(i)] for i in tr_idx]
        test_procs = [processes[int(i)] for i in te_idx]

        _consume_rng_like_removed_sw2_setup(
            test_processes=test_procs,
            rng=split_rng,
            sw2_max_test_points_for_alignment=20000,
        )

        test_events_total = int(sum(p.shape[0] for p in test_procs))

        estimators: Dict[str, Callable[[np.ndarray], float]] = {}

        meta_this_split: Dict[str, Any] = {
            "split_id": int(split_id),
            "train_days": int(len(train_procs)),
            "test_days": int(len(test_procs)),
            "test_events_total": test_events_total,
            "models": {},
            "timing": {},
        }

        if mode in ("kie", "both"):
            for c in kie_configs:
                t0 = time.perf_counter()
                lam_kie, mk = fit_kie_realdata(
                    train_processes=train_procs,
                    c_scott=float(c),
                    max_points_kie=max_points_kie,
                    rng=split_rng
                )
                dt = time.perf_counter() - t0
                timer.add("fit_kie", dt)
                lbl = _label_kie(D=D, c_scott=float(c))
                estimators[lbl] = lam_kie
                meta_this_split["models"][lbl] = {
                    "type": "KIE",
                    "comparison_object": "raw intensity",
                    **mk,
                    "fit_time": float(dt),
                }

        if mode in ("struct", "both"):
            for (m, s) in struct_configs:
                t0 = time.perf_counter()
                lam_s, ms_meta = fit_structured_estimator_realdata(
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
                    sample_split_tensor=sample_split_tensor
                )
                dt = time.perf_counter() - t0
                timer.add(f"fit_struct_s{s}_m{m}", dt)
                lbl = _label_struct(D=D, m=int(m), s=int(s))
                estimators[lbl] = lam_s
                meta_this_split["models"][lbl] = {
                    "type": "STRUCT",
                    "comparison_object": "raw intensity",
                    "m": int(m),
                    "s": int(s),
                    **ms_meta,
                    "fit_time": float(dt)
                }

        labels = sorted(list(estimators.keys()))

        split_logs.append(meta_this_split)

        if verbose:
            print(
                f"[split {split_id+1:02d}/{n_splits}] "
                f"trainDays={len(train_procs)} testDays={len(test_procs)} "
                f"testEvents={test_events_total} models={len(labels)}"
            )

        if make_conus_plots and split_id == plot_split_id:
            plot_payload = {
                "estimators": estimators,
                "test_processes": test_procs,
                "data_info": info,
                "split_id": split_id,
            }

    out: Dict[str, Any] = {
        "data_info": info,
        "settings": {
            "D": D,
            "ms": list(ms),
            "ss": list(ss),
            "basis_alpha": basis_alpha,
            "gammas": gammas,
            "k_folds_gamma": k_folds_gamma,
            "tau_rank": tau_rank,
            "max_rank": max_rank,
            "sample_split_tensor": sample_split_tensor,
            "pilot_cap_for_corr": pilot_cap_for_corr,
            "c_scotts": c_scotts,
            "max_points_kie": max_points_kie,
            "n_splits": n_splits,
            "train_frac": train_frac,
            "rng_seed": rng_seed,
            "mode": mode,
            "plot_projection": plot_projection,
            "basemap_zoom": basemap_zoom,
            "raster_alpha": raster_alpha,
            "add_test_map_to_plots": add_test_map_to_plots,
            "test_map_smooth_sigma_cells": test_map_smooth_sigma_cells,
        },
        "timing_seconds_total": {
            "fit_kie": timer.get("fit_kie"),
        },
        "timing_seconds_per_split": split_logs,
    }

    # ---- CONUS plots (one split) ----
    if make_conus_plots and plot_payload is not None:
        info2 = plot_payload["data_info"]
        lon_bounds = tuple(info2["lon_bounds"])
        lat_bounds = tuple(info2["lat_bounds"])
        estimators = plot_payload["estimators"]
        test_procs = plot_payload["test_processes"]

        LON, LAT = make_conus_lonlat_grid(lon_bounds, lat_bounds, nx=plot_grid_nx, ny=plot_grid_ny)
        prng = np.random.default_rng(rng_seed + 999 + int(plot_payload["split_id"]))

        proj = plot_projection
        marks = None

        if proj == "empirical_avg":
            marks = sample_marks_empirical(test_procs, n_samples=plot_mark_samples, rng=prng)
        elif proj == "bin":
            marks = sample_marks_empirical_in_bin(
                test_procs,
                n_samples=plot_mark_samples,
                depth_bin=plot_depth_bin,
                mag_bin=plot_mag_bin,
                rng=prng,
            )
        elif proj in ("uniform_mc", "exact_marginal"):
            marks = sample_marks_uniform(n_samples=plot_mark_samples, rng=prng)

        maps: Dict[str, np.ndarray] = {}
        t0 = time.perf_counter()
        for lbl, lam in estimators.items():
            print(f"[plot ctx] computing map for {lbl} ...")

            lam_marg_exact = getattr(lam, "marginal2d_exact", None)

            if proj == "exact_marginal" and callable(lam_marg_exact):
                Z = exact_marginal2d_to_spatial_map(
                    lam_marg2d=lam_marg_exact,
                    LON=LON,
                    LAT=LAT,
                    lon_bounds=lon_bounds,
                    lat_bounds=lat_bounds,
                )
            elif proj == "slice":
                Z = slice_intensity_to_spatial_map(
                    lam_hat=lam,
                    LON=LON,
                    LAT=LAT,
                    lon_bounds=lon_bounds,
                    lat_bounds=lat_bounds,
                    depth0=plot_slice_depth0,
                    mag0=plot_slice_mag0,
                )
            else:
                assert marks is not None
                Z = project_intensity_to_spatial_map(
                    lam_hat=lam,
                    LON=LON,
                    LAT=LAT,
                    lon_bounds=lon_bounds,
                    lat_bounds=lat_bounds,
                    marks=marks,
                )

            maps[lbl] = Z

        if add_test_map_to_plots:
            test_label = _label_test_empirical()
            print("[plot ctx] computing empirical TEST map ...")
            Z_test = empirical_test_spatial_intensity_map(
                test_processes=test_procs,
                LON=LON,
                LAT=LAT,
                lon_bounds=lon_bounds,
                lat_bounds=lat_bounds,
                smooth_sigma_cells=test_map_smooth_sigma_cells,
            )
            maps[test_label] = Z_test

        dt = time.perf_counter() - t0
        print(f"[plot ctx] computed {len(maps)} maps in {dt:.2f}s (grid={plot_grid_nx}x{plot_grid_ny}, mode={proj})")

        if proj == "empirical_avg":
            proj_title = "Mark-averaged spatial intensity"
        elif proj == "bin":
            proj_title = f"Projected over marks in bin depth∈{plot_depth_bin}, mag∈{plot_mag_bin} (M={plot_mark_samples})"
        elif proj == "uniform_mc":
            proj_title = f"Projected over marks Uniform([0,1]^2), M={plot_mark_samples}"
        elif proj == "exact_marginal":
            proj_title = "Marginal over depth and magnitude"
        else:
            proj_title = f"Slice at (depth0={plot_slice_depth0:.2f}, mag0={plot_slice_mag0:.2f})"

        title_main = f"Earthquake data: projected estimated intensity\n{proj_title}"

        plot_conus_maps_shared_scale_ctx(
            maps=maps,
            LON=LON,
            LAT=LAT,
            lon_bounds=lon_bounds,
            lat_bounds=lat_bounds,
            title=title_main,
            save_path=plot_save_path,
            clip_to_us=plot_clip_to_us,
            local_admin0_shp=plot_local_admin0_shp,
            local_states_shp=plot_local_states_shp,
            draw_states=True,
            panel_w=4.8,
            panel_h=3.5,
            hspace=0.1,
            wspace=0.01,
            basemap_zoom=basemap_zoom,
            raster_alpha=raster_alpha,
        )

    return out
# ======================================================
# Executable configuration
# ======================================================

if __name__ == "__main__":
    ROOT_DIR = Path(__file__).resolve().parents[1]

    DATA_DIR = ROOT_DIR / "data"
    FIGURES_DIR = ROOT_DIR / "figures"
    SHAPEFILES_DIR = ROOT_DIR / "shapefiles"

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    CSV_PATH = DATA_DIR / "earthquake.csv"

    ADMIN0_SHP = SHAPEFILES_DIR / "ne_50m_admin_0_countries" / "ne_50m_admin_0_countries.shp"
    ADMIN1_SHP = SHAPEFILES_DIR / "ne_50m_admin_1_states_provinces" / "ne_50m_admin_1_states_provinces.shp"

    results = run_realdata_earthquake_experiment_paper_methods(
        csv_path=str(CSV_PATH),
        start_date="1990-01-01",
        end_date="2025-01-01",
        depth_norm="minmax",
        mag_norm="minmax",
        D=4,

        # STRUCT
        ms=[10],
        ss=[2, 3, 4],
        basis_alpha=1.0,
        gammas=[0.1, 0.3, 1.0, 2.0, 5.0],
        k_folds_gamma=5,
        tau_rank=-100000,
        max_rank=100000,
        sample_split_tensor=True,
        pilot_cap_for_corr=20000,

        # KIE
        c_scotts=[1.9],
        max_points_kie=None,

        n_splits=1,
        train_frac=0.75,
        rng_seed=100,
        mode="both",
        verbose=True,
        # Plots
        make_conus_plots=True,
        plot_split_id=0,
        plot_grid_nx=180,
        plot_grid_ny=110,
        plot_mark_samples=100,
        plot_save_path=str(FIGURES_DIR / "conus_intensity_maps_split1_ctx.png"),
        plot_clip_to_us=True,
        plot_local_admin0_shp=str(ADMIN0_SHP),
        plot_local_states_shp=str(ADMIN1_SHP),
        plot_projection="exact_marginal",
        basemap_zoom=5,
        raster_alpha=0.75,

        # include the test map
        add_test_map_to_plots=True,
        test_map_smooth_sigma_cells=4.5,
    )
