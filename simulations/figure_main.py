"""Reproduce the main-paper figure: relative L^2 error vs D for KIE and
best Matrix/Tensor at each m, on scenarios S1-S4.

For each panel we plot:
  - KIE (gray dashed circles)
  - For m in {4, 6, 8}: median over reps of min_s(local_s_m{m}) per D

The "best-over-s" curve combines matrix (s=2) and tensor (s>=3) into a single
"Matrix/Tensor m={m}" line, matching the layout of figure_supp.py.

This script reads simulation_results.npz (produced by run_simulation.py) and
writes figures/figure1_main.{pdf,png}.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJ = os.path.dirname(os.path.abspath(__file__))
NPZ = os.path.join(PROJ, "simulation_results.npz")
FIG_DIR = os.path.join(PROJ, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# (panel title shown in the paper, code-side scenario id)
PANELS = [
    ("S1: Neyman-Scott",        "S1"),
    ("S2: Log-Gaussian Cox",    "S2"),
    ("S3: Gaussian mixture",    "S3"),
    ("S4: Ginzburg-Landau",     "S4"),
]

D_VALUES = (2, 3, 4, 5, 6)
M_VALUES = (4, 6, 8)
M_COLORS  = {4: "#c44e52", 6: "#4c72b0", 8: "#55a868"}
M_MARKERS = {4: "^",       6: "s",       8: "D"}


def _finite(arr):
    arr = np.asarray(arr, dtype=float)
    return arr[np.isfinite(arr)]


def _med_se(arr):
    a = _finite(arr)
    if a.size == 0:
        return np.nan, np.nan
    return float(np.median(a)), float(a.std(ddof=1) / np.sqrt(a.size))


def _best_over_s_curve(d, sc, m):
    """For each D, return (median, SE) of the s that gives the smallest median."""
    meds, ses = [], []
    for D in D_VALUES:
        candidates = []
        for s in range(2, D + 1):
            key = f"{sc}_D{D}_local_s{s}_m{m}"
            if key in d.files:
                a = _finite(d[key])
                if a.size:
                    candidates.append((float(np.median(a)), a))
        if not candidates:
            meds.append(np.nan); ses.append(np.nan); continue
        med, arr = min(candidates, key=lambda x: x[0])
        meds.append(med)
        ses.append(float(arr.std(ddof=1) / np.sqrt(arr.size)))
    return np.array(meds), np.array(ses)


def main():
    d = np.load(NPZ, allow_pickle=True)
    fig, axes = plt.subplots(1, len(PANELS), figsize=(4 * len(PANELS), 4.2),
                              sharey=True)

    for ax, (title, sc) in zip(axes, PANELS):
        # KIE
        kie_med, kie_se = [], []
        for D in D_VALUES:
            m_, s_ = _med_se(d[f"{sc}_D{D}_kie"])
            kie_med.append(m_); kie_se.append(s_)
        ax.errorbar(D_VALUES, kie_med, yerr=kie_se,
                    fmt="--o", color="gray", markerfacecolor="white",
                    capsize=2, label="KIE")

        # Best Matrix/Tensor (over s) per m
        for m in M_VALUES:
            meds, ses = _best_over_s_curve(d, sc, m)
            ax.errorbar(D_VALUES, meds, yerr=ses,
                        fmt="-" + M_MARKERS[m], color=M_COLORS[m],
                        capsize=2, label=f"Matrix/Tensor $m={m}$")

        ax.set_title(title)
        ax.set_xlabel("dimension $D$")
        ax.set_xticks(D_VALUES)
        ax.set_xlim(1.7, 6.3)
        ax.set_ylim(0.0, 0.85)
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("relative $L^2$ error")
    axes[0].legend(loc="upper left", frameon=True, fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "figure1_main.pdf"), bbox_inches="tight")
    plt.savefig(os.path.join(FIG_DIR, "figure1_main.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {os.path.join('figures', 'figure1_main.pdf')}, "
          f"{os.path.join('figures', 'figure1_main.png')}")


if __name__ == "__main__":
    main()
