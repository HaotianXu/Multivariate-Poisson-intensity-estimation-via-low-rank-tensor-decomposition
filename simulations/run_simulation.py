"""7-scenario simulation driver.

Imports the three method modules — KIE, tensor_matrix_original,
tensor_matrix_optimized — and orchestrates the per-rep pipeline:
  - simulate the point process
  - run KIE
  - run the local-basis Matrix/Tensor estimator (reference or optimized)
  - aggregate per-rep results into a resume-aware npz with done/meta schema.

Toggle FAST_AGGREGATION between the two tensor_matrix backends.
"""

from __future__ import annotations

import os

# These must be set BEFORE numpy is imported (anywhere in the parent process)
# so the BLAS/OpenMP libraries pick them up. Subprocess workers inherit the
# env, so this also covers the ProcessPoolExecutor children.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import gc
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

# Local imports work whether the script is launched from inside this directory
# or as a module from a parent.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import common
from common import (
    estimate_corr, pooled_subsample, simulate_pooled_for_rep, relative_L2,
)
from kie import fit_kie
import tensor_matrix_original as tm_original
import tensor_matrix_optimized as tm_optimized


# ============================================================
# CONFIG
# ============================================================

METHOD_LOCAL_BASIS = "local-basis Matrix/Tensor"
METHOD_KIE = "KIE"
ESTIMATION_METHODS = (METHOD_LOCAL_BASIS, METHOD_KIE)

SCENARIO_NAMES = ("S1", "S2", "S3", "S4", "S5", "S6", "S7")
DEFAULT_N_FOR_D = {2: 100_000, 3: 100_000, 4: 100_000, 5: 100_000, 6: 100_000}

D_VALUES = (2, 3, 4, 5, 6)
M_VALUES = (4, 6, 8)
MC_REPS = 100
SEED_BASE = 2026

GRID_PER_DIM = 6
common.GRID_PER_DIM = GRID_PER_DIM   # propagate to common's helpers

PILOT_CAP_FOR_CORR = 5_000
GAMMA_GRID = np.array([0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0])
K_FOLDS_GAMMA = 5
# "oracle"    selects gamma against lam_true on a CV_N_PROBE-point uniform
#             sample — UNATTAINABLE BENCHMARK, not a data-driven comparison.
# "frobenius" minimizes ||B_test - softSVT(B_train, gamma)||_F in k-fold CV.
CV_OBJECTIVE = "oracle"
CV_N_PROBE = 5_000

TAU_RANK = 2.3
MAX_RANK: Optional[int] = 50

C_SCOTT = 1.0
MAX_POINTS_KIE: Optional[int] = 200_000

# True: use tensor_matrix_optimized (B_full caching + pre-SVD CV).
# False: use tensor_matrix_original (per-(s, m) cluster-grouped aggregation).
FAST_AGGREGATION = True

WORKERS_BY_D = {2: 14, 3: 12, 4: 10, 5: 10, 6: 6}

PROJ = os.path.dirname(os.path.abspath(__file__))
RESULTS_FILE = os.path.join(PROJ, "simulation_results.npz")
LOG_FILE = os.path.join(PROJ, "simulation_results.log")

# Schema-versioned store: when SCHEMA_VERSION is bumped, _store_load walks the
# SCHEMA_INVALIDATIONS map and clears the `done` flag for any (scenario, D)
# cell whose generating procedure changed. Lets a partial run resume safely
# after a code change without recomputing untouched cells.
SCHEMA_VERSION = 7
SCHEMA_INVALIDATIONS: Dict[int, list] = {}


# ============================================================
# Per-rep pipeline
# ============================================================

@dataclass
class RepResult:
    scenario: str
    D: int
    rep: int
    n_processes: int
    total_events: int
    errs: Dict[str, float]
    times: Dict[str, float]
    meta: Dict[str, str]


def run_one(scenario: str, D: int, n_processes: int, rep: int,
              m_values=M_VALUES, mc_seed: int = SEED_BASE) -> RepResult:
    seed = (mc_seed
            + 1_000 * rep
            + 1_000_000 * D
            + 1_000_000_000 * (ord(scenario[1]) - ord('1')))
    rng = np.random.default_rng(seed)

    X, pids, lam_true, grid = simulate_pooled_for_rep(
        scenario, D, n_processes, rng, grid_per_dim=GRID_PER_DIM)
    total_events = int(X.shape[0])
    y_true = lam_true(grid)

    errs: Dict[str, float] = {}
    times: Dict[str, float] = {}
    meta: Dict[str, str] = {}

    # ---- KIE ----
    kie_rng = np.random.default_rng(int(rng.integers(1, 2**31 - 1)))
    kie_err, kie_time = fit_kie(
        X, n_processes, grid, c_scott=C_SCOTT, max_points=MAX_POINTS_KIE,
        rng=kie_rng, lam_true=lam_true, y_true=y_true)
    errs["kie"] = kie_err
    times["kie"] = kie_time

    # ---- local-basis Matrix/Tensor ----
    pilot_rng = np.random.default_rng(int(rng.integers(1, 2**31 - 1)))
    pilot = pooled_subsample(X, PILOT_CAP_FOR_CORR, pilot_rng)
    corr = estimate_corr(pilot) if pilot.shape[0] >= 5 else np.eye(D)

    probe_rng = np.random.default_rng(int(rng.integers(1, 2**31 - 1)))
    probe = probe_rng.random((CV_N_PROBE, D))

    backend = tm_optimized if FAST_AGGREGATION else tm_original
    struct_errs, struct_times, struct_meta = backend.fit_local_basis_all(
        X, pids, n_processes, D, m_values, corr,
        lam_true, grid, probe, GAMMA_GRID, K_FOLDS_GAMMA,
        TAU_RANK, MAX_RANK, CV_OBJECTIVE, rng, y_true=y_true)

    errs.update(struct_errs)
    times.update(struct_times)
    meta.update(struct_meta)

    return RepResult(scenario=scenario, D=D, rep=rep,
                     n_processes=n_processes, total_events=total_events,
                     errs=errs, times=times, meta=meta)


# ============================================================
# Driver
# ============================================================

def _store_load() -> Dict[str, np.ndarray]:
    """Load store and run schema migrations (see SCHEMA_INVALIDATIONS)."""
    try:
        d = np.load(RESULTS_FILE, allow_pickle=True)
        store = {k: d[k].copy() for k in d.files}
    except FileNotFoundError:
        return {"_schema_version": np.asarray(SCHEMA_VERSION)}

    # Loop over the full D range so invalidations targeting (sc, D) outside
    # the active D_VALUES still find a flag to clear.
    for sc in SCENARIO_NAMES:
        for D in (2, 3, 4, 5, 6):
            done_key = f"{sc}_D{D}_done"
            if done_key in store:
                continue
            kie_key = f"{sc}_D{D}_kie"
            if kie_key in store:
                store[done_key] = np.isfinite(store[kie_key])
            else:
                store[done_key] = np.zeros(MC_REPS, dtype=bool)

    saved_version = (
        int(np.asarray(store["_schema_version"]).item())
        if "_schema_version" in store else 0
    )
    if saved_version < SCHEMA_VERSION:
        invalidated = []
        for v in range(saved_version + 1, SCHEMA_VERSION + 1):
            for sc, D in SCHEMA_INVALIDATIONS.get(v, []):
                done_key = f"{sc}_D{D}_done"
                if done_key in store and store[done_key].any():
                    n_cleared = int(store[done_key].sum())
                    store[done_key][:] = False
                    invalidated.append((sc, D, n_cleared))
        if invalidated:
            print(f"[migration] schema {saved_version} -> {SCHEMA_VERSION}: "
                  f"invalidated done flags for "
                  + ", ".join(f"{sc} D={D} ({n} reps)" for sc, D, n in invalidated),
                  flush=True)
        store["_schema_version"] = np.asarray(SCHEMA_VERSION)
    return store


def _store_save(store: Dict[str, np.ndarray]) -> None:
    tmp = RESULTS_FILE + ".tmp"
    with open(tmp, "wb") as f:
        np.savez(f, **store)   # file handle suppresses np.savez's .npz suffix coercion
    os.replace(tmp, RESULTS_FILE)


def _expected_keys(scenario: str, D: int) -> List[str]:
    keys = [f"{scenario}_D{D}_kie"]
    for s in range(2, D + 1):
        for m in M_VALUES:
            keys.append(f"{scenario}_D{D}_local_s{s}_m{m}")
    return keys


def _is_rep_done(store, scenario, D, rep):
    """NaN error cells are deterministic failures, not retry triggers."""
    done_key = f"{scenario}_D{D}_done"
    if done_key not in store:
        return False
    return bool(store[done_key][rep])


def _missing(store):
    out = []
    for D in D_VALUES:
        for sc in SCENARIO_NAMES:
            for r in range(MC_REPS):
                if not _is_rep_done(store, sc, D, r):
                    out.append((sc, D, r))
    return out


def _apply(store, res: RepResult):
    sc, D, rep = res.scenario, res.D, res.rep
    for k, v in res.errs.items():
        full = f"{sc}_D{D}_{k}"
        if full not in store:
            store[full] = np.full(MC_REPS, np.nan)
        store[full][rep] = v
    for k, v in res.times.items():
        full = f"{sc}_D{D}_time_{k}"
        if full not in store:
            store[full] = np.full(MC_REPS, np.nan)
        store[full][rep] = v
    nkey = f"{sc}_D{D}_N_obs"
    if nkey not in store:
        store[nkey] = np.full(MC_REPS, np.nan)
    store[nkey][rep] = res.total_events
    mkey = f"{sc}_D{D}_meta"
    if mkey not in store:
        store[mkey] = np.empty(MC_REPS, dtype=object)
    store[mkey][rep] = res.meta
    # done flag is set even when individual error cells are NaN (deterministic failures)
    dkey = f"{sc}_D{D}_done"
    if dkey not in store:
        store[dkey] = np.zeros(MC_REPS, dtype=bool)
    store[dkey][rep] = True


def _worker(task):
    sc, D, rep = task
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass
    n = DEFAULT_N_FOR_D[D]
    t0 = time.time()
    try:
        res = run_one(sc, D, n, rep)
        gc.collect()
        return dict(ok=True, res=res, wall=time.time() - t0)
    except Exception:
        return dict(ok=False, scenario=sc, D=D, rep=rep,
                    wall=time.time() - t0, traceback=traceback.format_exc())


def main():
    print(f"# unified 7-scenario simulation")
    print(f"  estimation methods: {', '.join(ESTIMATION_METHODS)}")
    if CV_OBJECTIVE == "oracle":
        print(f"  ** matrix gamma is tuned by ORACLE CV (uses true lambda) — "
              f"unattainable benchmark, NOT a data-driven comparison **")
    print(f"  CV objective: {CV_OBJECTIVE} (probe size: {CV_N_PROBE})")
    print(f"  tensor: three-way sample-split (Algorithm 1), spectral-gap tau={TAU_RANK}")
    print(f"  backend: {'optimized (B_full+cluster_view+pre-SVD CV)' if FAST_AGGREGATION else 'original (per-(s, m) aggregation)'}")
    print(f"  schema_version={SCHEMA_VERSION}")
    print(f"  D_VALUES={D_VALUES}  M_VALUES={M_VALUES}  MC_REPS={MC_REPS}")
    print(f"  scenarios={SCENARIO_NAMES}")
    print(f"  output={RESULTS_FILE}", flush=True)

    store = _store_load()
    tasks = _missing(store)
    if not tasks:
        print("All reps already complete.")
        return

    by_D: Dict[int, List] = {}
    for t in tasks:
        by_D.setdefault(t[1], []).append(t)

    log_lines = [f"# RUN at {time.strftime('%Y-%m-%d %H:%M:%S')} — {len(tasks)} missing tasks"]
    t_start = time.time()

    for D in sorted(by_D):
        D_tasks = by_D[D]
        workers = WORKERS_BY_D.get(D, 4)
        print(f"\n[batch D={D}] tasks={len(D_tasks)}  workers={workers}", flush=True)
        t_batch = time.time()
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_worker, t): t for t in D_tasks}
            done = 0
            for fut in as_completed(futs):
                r = fut.result()
                done += 1
                if r["ok"]:
                    res: RepResult = r["res"]
                    _apply(store, res)
                    bas = "  ".join(
                        f"{k}={v:.4f}" for k, v in res.errs.items()
                        if k == "kie" or k.endswith("_m6")
                    )
                    line = (f"  [{done:4d}/{len(D_tasks)}] sc={res.scenario} "
                            f"D={res.D} rep={res.rep:02d} "
                            f"N={res.total_events:>7} wall={r['wall']:.1f}s  {bas}")
                else:
                    line = (f"  [{done:4d}/{len(D_tasks)}] sc={r['scenario']} "
                            f"D={r['D']} rep={r['rep']:02d}  FAIL  wall={r['wall']:.1f}s")
                    log_lines.append(r["traceback"])
                print(line, flush=True)
                log_lines.append(line)
                if done % 10 == 0 or done == len(D_tasks):
                    _store_save(store)
        _store_save(store)
        print(f"[batch D={D}] {(time.time() - t_batch)/60:.1f} min", flush=True)

    with open(LOG_FILE, "a") as f:
        f.write("\n" + "\n".join(log_lines))
    print(f"\nALL DONE.  wall={(time.time() - t_start)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
