"""KIE Gaussian baseline.

When the cap kicks in, the kernel sum is rescaled by N_full / n_eff so the
magnitude matches full-cloud KIE; bandwidth uses N_full ** (-1/(D+4)).
"""

from __future__ import annotations

import time
from typing import Callable, Optional, Tuple

import numpy as np

from common import pooled_subsample, relative_L2


def kie_estimate_on_grid(X_events: np.ndarray, n_processes: int,
                           grid: np.ndarray,
                           c_scott: float,
                           max_points: Optional[int],
                           rng: Optional[np.random.Generator] = None) -> np.ndarray:
    if X_events.shape[0] == 0:
        return np.zeros(grid.shape[0])
    N_full = int(X_events.shape[0])
    pts = pooled_subsample(X_events, max_points, rng) if rng is not None else X_events
    n_eff, D = pts.shape
    subsample_scale = N_full / float(n_eff)
    h = c_scott * (N_full ** (-1.0 / (D + 4.0))) * float(np.mean(np.std(pts, axis=0, ddof=1)))
    h = max(h, 1e-6)
    inv_h2 = 1.0 / (h * h)
    const = (2.0 * np.pi) ** (-D / 2.0) * (1.0 / h) ** D
    pts_norm2 = np.sum(pts * pts, axis=1)
    out = np.empty(grid.shape[0])
    grid_chunk = 256
    pt_chunk = 5_000
    for a in range(0, grid.shape[0], grid_chunk):
        Gb = grid[a:a + grid_chunk]
        Gn = np.sum(Gb * Gb, axis=1)
        acc = np.zeros(Gb.shape[0])
        for b in range(0, pts.shape[0], pt_chunk):
            Pb = pts[b:b + pt_chunk]
            Pn = pts_norm2[b:b + pt_chunk]
            sq = (Gn[:, None] + Pn[None, :] - 2.0 * Gb @ Pb.T) * inv_h2
            acc += np.exp(-0.5 * sq).sum(axis=1)
        out[a:a + grid_chunk] = (const * acc) * subsample_scale / n_processes
    return out


def fit_kie(X: np.ndarray, n_processes: int, grid: np.ndarray,
              c_scott: float, max_points: Optional[int],
              rng: np.random.Generator,
              lam_true: Callable,
              y_true: Optional[np.ndarray] = None,
              ) -> Tuple[float, float]:
    """Run KIE on the events, evaluate on the test grid, return (relative_L2, wall)."""
    if y_true is None:
        y_true = lam_true(grid)
    t0 = time.time()
    y_kie = kie_estimate_on_grid(X, n_processes, grid, c_scott, max_points, rng)
    err = relative_L2(y_kie, y_true)
    return err, time.time() - t0
