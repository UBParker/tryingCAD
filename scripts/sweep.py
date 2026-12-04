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
    hashin_shtrikman_2d,
    parallel_bound,
    series_bound,
    square_array_series,
    voxelize_bump_layer,
)

PITCH = 20.0
HEIGHT = PITCH
ROWS = COLS = 3
N_PER_PITCH = 40  # highest resolution that keeps the script under about a minute
# Material conductivities are imported from prochw.solver, where each carries its
# citation: K_COPPER = 401 W/(m K), Engineering ToolBox, "Copper, pure" at 0 C,
# https://www.engineeringtoolbox.com/thermal-conductivity-metals-d_858.html
# (reference website, not peer-reviewed); K_UNDERFILL = 0.5 W/(m K), a
# representative value within 0.4 to 0.61 W/(m K) from a YINCAE white paper
# (https://www.smtnet.com/library/files/upload/WP112213.pdf, vendor white paper)
# and the Henkel LOCTITE ECCOBOND FP4531 data sheet
# (https://datasheets.tdx.henkel.com/LOCTITE-ECCOBOND-FP4531-en_GL.pdf, vendor
# data sheet). The bound functions imported above cite their sources in their
# docstrings in src/prochw/solver.py.
K = {0: K_UNDERFILL, 1: K_COPPER}
OUT = Path(__file__).resolve().parents[1] / "docs" / "img" / "sweep.png"
# The square-array series (Godin 2012, eq. (76), to f^12) is drawn only up to this
# copper fraction; above about 0.5 the omitted terms reach a percent or more (see
# the square_array_series docstring in src/prochw/solver.py).
SERIES_MAX_FRACTION = 0.5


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
        hs_lo, hs_hi = hashin_shtrikman_2d(f, K_UNDERFILL, K_COPPER)
        sq = square_array_series(f, K_UNDERFILL, K_COPPER)
        rows.append(
            (r, f_exact, f, kz, kx, series_bound(fr, ks), parallel_bound(fr, ks), hs_lo, hs_hi, sq)
        )

    # harmonic is the harmonic-mean (series) bound; series is the square-array
    # series of Godin 2012 to f^12.
    print(
        f"{'d/p':>5} {'f_exact':>8} {'f_voxel':>8} {'k_z':>9} {'k_xy':>8} "
        f"{'harmonic':>10} {'parallel':>9} {'hs_lower':>9} {'series':>8} "
        f"{'k_xy/hs_lower':>14} {'k_xy/series':>12}   W/(m K)"
    )
    for r, fe, f, kz, kx, lo, hi, hs_lo, _, sq in rows:
        print(
            f"{r:5.2f} {fe:8.4f} {f:8.4f} {kz:9.3f} {kx:8.3f} {lo:10.3f} {hi:9.3f} "
            f"{hs_lo:9.3f} {sq:8.3f} {kx / hs_lo:14.4f} {kx / sq:12.4f}"
        )

    a = np.array(rows)
    f = a[:, 2]
    f_fine = np.linspace(0.0, SERIES_MAX_FRACTION, 200)
    sq_fine = np.array([square_array_series(x, K_UNDERFILL, K_COPPER) for x in f_fine])
    hs_fine = np.array([hashin_shtrikman_2d(x, K_UNDERFILL, K_COPPER)[0] for x in f_fine])
    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(8, 10.4), dpi=200, facecolor="white", sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.36},
    )
    # Through-layer group. Full-height columns make k_z equal the parallel bound
    # exactly, so the bound is drawn as a thin dashed line on top of the solver curve.
    ax.plot(f, a[:, 3], "o-", color="#c0392b", lw=3, ms=8, label="Solver, through layer (z)")
    ax.plot(f, a[:, 6], color="black", lw=1.2, ls="--", label="Parallel bound (equals z here)")
    ax.plot(f, a[:, 8], color="0.35", lw=1.4, ls="-.", label="Hashin-Shtrikman upper (2D)")
    # In-plane group. The solver, the 2D lower bound and the square-array series
    # nearly coincide on this scale, so the solver is drawn as open markers on a
    # thin line, the bound as a thin dark line and the series as a dashed orange
    # line; the lower panel separates them.
    ax.plot(
        f, a[:, 4], "s-", color="#2471a3", lw=1.0, ms=7, mfc="white", mew=1.5,
        label="Solver, in plane (x)", zorder=3,
    )
    ax.plot(
        f, a[:, 7], color="#1b2631", lw=1.0, ls="-", label="Hashin-Shtrikman lower (2D)",
        zorder=4,
    )
    ax.plot(
        f_fine, sq_fine, color="#e67e22", lw=1.6, ls=(0, (4, 2)),
        label="Square-array series, to f^12 (Godin 2012)", zorder=5,
    )
    ax.plot(f, a[:, 5], color="black", lw=1.2, ls=":", label="Harmonic-mean bound")
    ax.text(
        0.33, 4.0,
        "The 2D Hashin-Shtrikman bounds apply to in-plane\n"
        "conduction only; they do not bound k_z.",
        fontsize=8.5, color="0.25", ha="left", va="center",
    )
    ax.set_yscale("log")
    ax.set_ylabel("Effective conductivity, W/(m K)")
    ax.set_title(
        f"Cu bumps in underfill: pitch {PITCH:.0f} um, height {HEIGHT:.0f} um, "
        f"{ROWS}x{COLS} cells, {N_PER_PITCH} voxels/pitch",
        fontsize=10,
    )
    ax.grid(True, which="both", color="0.9", lw=0.6)
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=2, frameon=False, fontsize=8.5
    )

    # Lower panel: in-plane values divided by the 2D Hashin-Shtrikman lower bound.
    ax2.axhline(1.0, color="#1b2631", lw=1.0, label="Hashin-Shtrikman lower (2D) = 1")
    ax2.plot(
        f_fine, sq_fine / hs_fine, color="#e67e22", lw=1.6, ls=(0, (4, 2)),
        label="Square-array series / lower bound",
    )
    ax2.plot(
        f, a[:, 4] / a[:, 7], "s-", color="#2471a3", lw=1.0, ms=6, mfc="white", mew=1.5,
        label="Solver, in plane / lower bound",
    )
    # The y range is chosen to resolve the few-percent region; the two highest
    # fractions are off scale and are labelled instead.
    y_top = 1.05
    ax2.set_ylim(0.995, y_top)
    for fi, ri in zip(f, a[:, 4] / a[:, 7]):
        if ri > y_top:
            ax2.annotate(
                f"{ri:.3f}", (fi, y_top), xytext=(0, -12), textcoords="offset points",
                ha="center", va="top", fontsize=8, color="#2471a3",
                arrowprops={"arrowstyle": "-|>", "color": "#2471a3", "lw": 0.8},
            )
    ax2.text(
        0.03, 1.025,
        "Gap between solver and series: grid error at 40 voxels/pitch,\n"
        "an overestimate that shrinks under refinement (see README)",
        fontsize=8, color="0.25", ha="left", va="center",
    )
    ax2.set_ylabel("In-plane k / HS lower bound")
    ax2.set_xlabel("Copper volume fraction in the voxel grid")
    ax2.grid(True, color="0.9", lw=0.6)
    ax2.legend(loc="upper left", frameon=False, fontsize=8.5)
    fig.subplots_adjust(left=0.11, right=0.97, top=0.96, bottom=0.06)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, facecolor="white")
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
