"""Effect of a solder cap on the conductivity of a copper-pillar bump layer.

Fixed geometry: pitch 20 um, pillar diameter 11 um (0.55 of the pitch), layer
height 20 um, no pads. The solder cap, of the pillar's cross-section, takes a
growing fraction of the height and the copper pillar the rest. One pitch cell
is solved: its faces are symmetry planes of the square array, so insulated
sides and fixed-temperature ends give the periodic answer.

For kz the two analytic estimates are printed and drawn (see
insulated_columns_estimate and isothermal_planes_estimate in
src/prochw/solver.py): insulated columns, a lower bound, and isothermal
planes, an upper bound. Both are evaluated on the same voxel grid as the solver.
The in-plane reference values are the same geometry with an all-copper and an
all-solder pillar, which bound kx with a cap because the effective
conductivity cannot decrease when any local conductivity increases.

Material values are DEFAULT_K_BY_LABEL from prochw.solver, each cited there:
underfill 0.5, copper 401, solder 57.26 W/(m K).

Run: uv run python scripts/cap_effect.py   (about a minute)
Writes docs/img/cap_effect.png.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from prochw.bumps import COPPER, SOLDER, UNDERFILL, BumpLayerParams  # noqa: E402
from prochw.solver import (  # noqa: E402
    DEFAULT_K_BY_LABEL,
    effective_conductivity,
    insulated_columns_estimate,
    isothermal_planes_estimate,
    voxelize_layer,
)

PITCH = 20.0
DIAMETER = 11.0
HEIGHT = 20.0
N_PER_PITCH = 40  # 0.5 um voxels, so every cap below is a whole number of voxels
CAP_FRACTIONS = np.round(np.arange(0.0, 0.501, 0.05), 2)
K = DEFAULT_K_BY_LABEL
OUT = Path(__file__).resolve().parents[1] / "docs" / "img" / "cap_effect.png"


def solve(cap_fraction: float) -> tuple[float, ...]:
    p = BumpLayerParams(PITCH, DIAMETER, HEIGHT, 1, 1, cap_height_um=cap_fraction * HEIGHT)
    labels = voxelize_layer(p, N_PER_PITCH)
    h = PITCH / N_PER_PITCH
    cap_vox = float(np.mean(labels[N_PER_PITCH // 2, N_PER_PITCH // 2, :] == SOLDER))
    kz = effective_conductivity(labels, K, axis=2, voxel_size=h)
    kx = effective_conductivity(labels, K, axis=0, voxel_size=h)
    lo = insulated_columns_estimate(labels, K)
    hi = isothermal_planes_estimate(labels, K)
    return cap_vox, kz, lo, hi, kx


def main() -> None:
    rows = [solve(c) for c in CAP_FRACTIONS]
    plain = BumpLayerParams(PITCH, DIAMETER, HEIGHT, 1, 1)
    labels = voxelize_layer(plain, N_PER_PITCH)
    h = PITCH / N_PER_PITCH
    f = float(np.mean(labels[:, :, 0] == COPPER))
    kx_cu = effective_conductivity(labels, K, axis=0, voxel_size=h)
    k_sn = {UNDERFILL: K[UNDERFILL], COPPER: K[SOLDER]}
    kx_sn = effective_conductivity(labels, k_sn, axis=0, voxel_size=h)

    print(
        f"pitch {PITCH:.0f} um, diameter {DIAMETER:.0f} um, height {HEIGHT:.0f} um, "
        f"no pads, {N_PER_PITCH} voxels per pitch, pillar area fraction {f:.4f}; "
        f"k in W/(m K)"
    )
    print(
        f"{'cap/H':>6} {'columns':>9} {'k_z':>9} {'planes':>9} {'planes/columns':>15} "
        f"{'position':>9} {'k_x':>8}"
    )
    for cap, kz, lo, hi, kx in rows:
        position = (kz - lo) / (hi - lo) if hi > lo else float("nan")
        print(
            f"{cap:6.2f} {lo:9.3f} {kz:9.3f} {hi:9.3f} {hi / lo:15.6f} "
            f"{position:9.3f} {kx:8.4f}"
        )
    print(f"k_x with an all-copper pillar {kx_cu:.4f}, with an all-solder pillar {kx_sn:.4f}")
    print("position = (k_z - columns) / (planes - columns): 0 at the lower bound, 1 at the upper")

    a = np.array(rows)
    cap = a[:, 0]
    fig, (ax, ax2, ax3) = plt.subplots(
        3, 1, figsize=(7.5, 10.5), dpi=200, facecolor="white", sharex=True,
        gridspec_kw={"height_ratios": [2, 1.1, 1.4], "hspace": 0.12},
    )
    ax.plot(cap, a[:, 1], "o-", color="#c0392b", lw=2.5, ms=7, label="Solver, k_z")
    ax.plot(cap, a[:, 2], color="black", lw=1.2, ls=":", label="Insulated columns (lower bound)")
    ax.plot(cap, a[:, 3], color="0.35", lw=1.2, ls="--", label="Isothermal planes (upper bound)")
    ax.set_ylabel("k_z, W/(m K)")
    ax.set_title(
        f"Copper pillar with solder cap in underfill: pitch {PITCH:.0f} um, "
        f"diameter {DIAMETER:.0f} um, height {HEIGHT:.0f} um",
        fontsize=10,
    )
    ax.grid(True, color="0.9", lw=0.6)
    ax.legend(frameon=False, fontsize=9)

    ax2.axhline(1.0, color="black", lw=1.0, ls=":", label="Insulated columns = 1")
    ax2.plot(cap, a[:, 3] / a[:, 2], color="0.35", lw=1.2, ls="--", label="Isothermal planes")
    ax2.plot(cap, a[:, 1] / a[:, 2], "o-", color="#c0392b", lw=1.5, ms=5, label="Solver")
    ax2.set_ylabel("k_z / columns")
    ax2.grid(True, color="0.9", lw=0.6)
    ax2.legend(frameon=False, fontsize=8.5, loc="upper left")

    ax3.axhline(kx_cu, color="#b9770e", lw=1.2, ls="--", label="All-copper pillar")
    ax3.axhline(kx_sn, color="0.45", lw=1.2, ls=":", label="All-solder pillar")
    ax3.plot(cap, a[:, 4], "s-", color="#2471a3", lw=1.2, ms=6, mfc="white", mew=1.5,
             label="Solver, k_x with cap")
    ax3.set_ylabel("k_x, W/(m K)")
    ax3.set_xlabel("Solder cap height / layer height (voxel grid)")
    ax3.grid(True, color="0.9", lw=0.6)
    ax3.legend(frameon=False, fontsize=8.5, loc="center right")
    fig.subplots_adjust(left=0.12, right=0.97, top=0.96, bottom=0.06)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, facecolor="white")
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
