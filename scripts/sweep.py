"""Sweep bump diameter/pitch and plot effective conductivity of the bump layer.

The x axis is the copper volume fraction actually present in the voxel grid. The
stair-stepped voxel circle does not grow smoothly with diameter, so plotting
against nominal diameter/pitch puts kinks in the curves. The printed table also
gives the closed-form fraction pi d^2 / (4 p^2) so the voxel error is visible.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from prochw.bumps import BumpLayerParams, bump_volume_fraction
from prochw.solver import (
    K_COPPER,
    K_UNDERFILL,
    effective_conductivity,
    parallel_bound,
    series_bound,
    voxelize_bump_layer,
)

PITCH = 20.0
HEIGHT = PITCH
ROWS = COLS = 3
N_PER_PITCH = 40  # highest resolution that keeps the script under about a minute
K = {0: K_UNDERFILL, 1: K_COPPER}
OUT = Path(__file__).resolve().parents[1] / "docs" / "img" / "sweep.png"


def main() -> None:
    ratios = np.linspace(0.2, 0.9, 15)
    rows = []
    for r in ratios:
        labels = voxelize_bump_layer(PITCH, r * PITCH, HEIGHT, ROWS, COLS, N_PER_PITCH)
        f = float(labels.mean())
        f_exact = bump_volume_fraction(BumpLayerParams(PITCH, r * PITCH, HEIGHT, ROWS, COLS))
        fr, ks = [1 - f, f], [K_UNDERFILL, K_COPPER]
        kz = effective_conductivity(labels, K, axis=2)
        kx = effective_conductivity(labels, K, axis=0)
        rows.append((r, f_exact, f, kz, kx, series_bound(fr, ks), parallel_bound(fr, ks)))

    print(
        f"{'d/p':>5} {'f_exact':>8} {'f_voxel':>8} {'k_z':>9} {'k_xy':>8} "
        f"{'series':>8} {'parallel':>9}   W/(m K)"
    )
    for r, fe, f, kz, kx, lo, hi in rows:
        print(f"{r:5.2f} {fe:8.4f} {f:8.4f} {kz:9.3f} {kx:8.3f} {lo:8.3f} {hi:9.3f}")

    a = np.array(rows)
    fig, ax = plt.subplots(figsize=(8, 5), dpi=200, facecolor="white")
    ax.plot(a[:, 2], a[:, 3], "o-", color="#c0392b", lw=3, ms=8, label="Solver, through layer (z)")
    ax.plot(a[:, 2], a[:, 4], "s-", color="#2471a3", lw=2, ms=6, label="Solver, in plane (x)")
    # Full-height columns make k_z equal the parallel bound exactly; draw it on top.
    ax.plot(a[:, 2], a[:, 6], color="black", lw=1.2, ls="--", label="Parallel bound (equals z here)")
    ax.plot(a[:, 2], a[:, 5], color="black", lw=1.2, ls=":", label="Series bound")
    ax.set_yscale("log")
    ax.set_xlabel("Copper volume fraction in the voxel grid")
    ax.set_ylabel("Effective conductivity, W/(m K)")
    ax.set_title(
        f"Cu bumps in underfill: pitch {PITCH:.0f} um, height {HEIGHT:.0f} um, "
        f"{ROWS}x{COLS} cells, {N_PER_PITCH} voxels/pitch",
        fontsize=10,
    )
    ax.grid(True, which="both", color="0.9", lw=0.6)
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, facecolor="white")
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
