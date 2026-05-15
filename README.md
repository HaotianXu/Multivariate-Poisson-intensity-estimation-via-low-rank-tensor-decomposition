# Reproducibility code for "Multivariate Poisson intensity estimation via low-rank tensor decomposition"

This folder contains the Python implementation of the simulation study reported in
Section 5 of the main paper and Appendix B of the supplementary material, together
with the pre-computed results used to produce the figures.

## Contents

| File | Purpose |
|------|---------|
| `common.py` | Scenario intensities (S1-S7), Poisson process simulation, hat-spline basis, greedy correlation clustering, tensor primitives (matricization, soft-SVT, mode product, Tucker rank selection, gamma CV). |
| `kie.py` | Gaussian kernel intensity estimator (KIE) baseline with Scott's-rule bandwidth and optional subsampling. |
| `tensor_matrix_original.py` | Local-basis Matrix/Tensor estimator, per-`(s, m)` aggregation (reference implementation). |
| `tensor_matrix_optimized.py` | Same estimator with two optimizations: full D-mode coefficient-tensor caching and pre-SVD oracle CV. |
| `run_simulation.py` | Driver. Iterates over `(scenario, D, rep)`, runs KIE and Matrix/Tensor (with `m in {4,6,8}` and `s in {2,...,D}`), saves results to `simulation_results.npz` with resume-aware schema versioning. |
| `figure_main.py` | Reproduces Figure 4 of the main paper (panels S1-S4). |
| `figure_supp.py` | Reproduces the supplementary figure (panels S5-S7). |
| `simulation_results.npz` | Pre-computed results from 100 Monte-Carlo replicates per `(scenario, D)`. Loading this file allows the figures to be regenerated without re-running the simulation. |
| `figures/` | Output directory for `figure1_main.{pdf,png}` and `figure_supp.{pdf,png}`. |

## Dependencies

- Python 3.9 or later
- NumPy (1.22+)
- Matplotlib (3.5+, used only by `figure_*.py`)
- (Optional) PyTorch — only imported in `run_simulation.py` to pin `torch.set_num_threads(1)` in worker processes; if it is not installed, the import is silently skipped.

No GPU is required.

## Quick start: regenerate the figures from the shipped `.npz`

```bash
cd supplemental_material
python figure_main.py          # writes figures/figure1_main.pdf and .png
python figure_supp.py          # writes figures/figure_supp.pdf and .png
```

Both scripts take only a few seconds.

## Reproducing the simulation from scratch

```bash
cd supplemental_material
python run_simulation.py
```

This writes (and resumes from) `simulation_results.npz` in the same folder, and
appends a log to `simulation_results.log`. On a multi-core workstation the full
sweep (7 scenarios × 5 dimensions × 100 reps) takes a few hours; the runtime is
dominated by the `D=5` and `D=6` cells.

The driver supports re-entry: on each launch it loads the existing `.npz`, finds
the `(scenario, D, rep)` cells whose `done` flag is unset, and only computes
those. Killing the process and restarting it is safe.

### Configuration

All toggles are constants at the top of `run_simulation.py` (lines ~55-90):

| Constant | Default | Meaning |
|---|---|---|
| `SCENARIO_NAMES` | `("S1",...,"S7")` | Subset of scenarios to run. |
| `D_VALUES` | `(2, 3, 4, 5, 6)` | Dimensions to sweep. |
| `M_VALUES` | `(4, 6, 8)` | Per-coordinate basis sizes. |
| `MC_REPS` | `100` | Number of Monte-Carlo replicates per `(scenario, D)`. |
| `DEFAULT_N_FOR_D` | `100_000` for every `D` | Number of point-process realizations per replicate. |
| `GRID_PER_DIM` | `6` | Test grid: `6^D` points per replicate. |
| `FAST_AGGREGATION` | `True` | Use `tensor_matrix_optimized` (recommended). Set `False` to validate against the reference `tensor_matrix_original`; the two paths produce numerically identical estimators. |
| `CV_OBJECTIVE` | `"oracle"` | See note below. |
| `WORKERS_BY_D` | `{2:14, 3:12, 4:10, 5:10, 6:6}` | Number of parallel worker processes per dimension. **Reduce these to match your machine** (e.g. set every entry to `os.cpu_count() // 2`). |
| `SEED_BASE` | `2026` | Master seed; results are deterministic at fixed seed. |

### Important: `CV_OBJECTIVE = "oracle"`

The threshold `gamma` for the matrix soft-SVT estimator (`s=2`) is selected by
k-fold CV. The driver supports two objectives:

- `"oracle"` — minimizes the relative L² error against the true intensity
  `lam_true` evaluated on a probe sample. 
- `"frobenius"` — minimizes `||B_test - softSVT(B_train, gamma)||_F` in k-fold
  CV. Fully data-driven; reproduces the practical procedure that a real user
  would run.

The driver prints a prominent warning whenever `CV_OBJECTIVE == "oracle"`. To
run the data-driven variant, change the constant to `"frobenius"` in
`run_simulation.py:76`. Tensor-branch results (`s >= 3`) are unaffected; only
the matrix branch (`s = 2`) changes.

## Reading `simulation_results.npz`

Each cell stores per-replicate quantities under predictable keys:

```python
import numpy as np
d = np.load("simulation_results.npz", allow_pickle=True)

# KIE relative L^2 error for scenario S3 at D=4, all 100 reps:
d["S3_D4_kie"]                  # shape (100,), NaN where rep failed

# Matrix/Tensor relative L^2 error, scenario S3, D=4, s=2, m=6:
d["S3_D4_local_s2_m6"]

# Wall time for the same cell:
d["S3_D4_time_local_s2_m6"]

# Number of events observed per replicate:
d["S3_D4_N_obs"]

# Done flag per replicate (True iff the rep was completed):
d["S3_D4_done"]

# Per-rep metadata (gamma, selected Tucker ranks, cluster groups, errors):
d["S3_D4_meta"]                 # dtype=object; each entry is a dict
```

Helper for collapsing across `s` (median over reps of the smallest median):
see `_best_over_s_curve` in `figure_main.py` / `figure_supp.py`.

## Scenarios

The seven scenarios used in the paper. All are defined on `[0,1]^D`.

| ID  | Description | Random per replicate? |
|-----|-------------|-----------------------|
| S1  | Neyman-Scott clustered process, parent kernels with `sigma = 0.35`, `kappa = 30` | parent locations |
| S2  | Log-Gaussian Cox process via random Fourier features, `sigma^2 = 0.5`, kernel length `0.20` | latent field |
| S3  | Three-component Gaussian mixture along the diagonal | deterministic |
| S4  | Ginzburg-Landau-type smooth intensity (non-low-rank) | deterministic |
| S5  | Piecewise-constant step intensity along the coordinate-mean direction | deterministic |
| S6  | Cosine series with polynomial coefficient decay (`k^{-2}`) | deterministic |
| S7  | Cosine series with exponential coefficient decay (`e^{-k}`) | deterministic |

## Numerical notes

- BLAS/OpenMP are pinned to a single thread per worker (see the `os.environ`
  block at the top of `run_simulation.py` and `common.py`). The parallelism
  comes from `ProcessPoolExecutor`, not threaded BLAS. Do not undo this -
  letting BLAS multi-thread inside each worker leads to oversubscription and
  large slowdowns on most platforms.
- All quantitative results in the paper use `FAST_AGGREGATION = True`. The
  `original` path is retained as a slower reference implementation; setting
  `FAST_AGGREGATION = False` should produce identical errors (modulo
  floating-point order-of-summation noise far below the standard error).
- Schema versioning: `run_simulation.py` writes a `_schema_version` key into
  the `.npz`. Bumping `SCHEMA_VERSION` and adding entries to
  `SCHEMA_INVALIDATIONS` lets a partial run be safely resumed after a code
  change to a specific cell.

## Contact

Questions about the code or the simulation study should be addressed to the
corresponding author of the paper.
