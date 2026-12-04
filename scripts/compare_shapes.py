"""Compare circular and octagonal pillars at matched copper fraction.

For each target area fraction f the circle and the octagon get the diameters
that give exactly f in closed form (circle: d = 2 p sqrt(f / pi); regular n-gon
of circumdiameter D: D = 2 p sqrt(2 f / (n sin(2 pi / n)))). Each is voxelized
in one pitch cell and solved for in-plane (x) and through-layer (z)
conductivity. One cell is enough: its faces are symmetry planes of the square
array, so insulated sides and fixed-temperature ends give the periodic answer.

Each in-plane value is divided by the 2D Hashin-Shtrikman lower bound at its
own voxel fraction, which removes most of the effect of the two shapes landing
on slightly different voxel fractions; the last-but-two column is the ratio of
those two normalized values. Both shapes are also divided by the square-array
series for circular cylinders (Godin 2012, eq. (76); see square_array_series in
src/prochw/solver.py) at their own voxel fraction: for the circle this is its
grid error at that resolution, for the octagon it is octagon over the exact
circle at the same fraction, carrying only the octagon's own grid error.

Run: uv run python scripts/compare_shapes.py [voxels per pitch ...]
With no argument it prints tables at 40 and 320 voxels per pitch, a few seconds.
kz is solved on a full-height cell only up to 40 voxels per pitch.
"""

import math
import sys

from prochw.bumps import BumpLayerParams, bump_volume_fraction
from prochw.solver import (
    K_COPPER,
    K_UNDERFILL,
    effective_conductivity,
    hashin_shtrikman_2d,
    square_array_series,
    voxelize_bump_layer,
)

PITCH = 20.0
SIDES = 8
TARGET_FRACTIONS = (0.05, 0.15, 0.25, 0.35, 0.50)
K = {0: K_UNDERFILL, 1: K_COPPER}


def diameter_for_fraction(fraction: float, sides: int | None) -> float:
    if sides is None:
        return 2 * PITCH * math.sqrt(fraction / math.pi)
    return 2 * PITCH * math.sqrt(2 * fraction / (sides * math.sin(2 * math.pi / sides)))


def solve(diameter: float, sides: int | None, n: int, with_kz: bool):
    """Voxel fraction, kx from one voxel layer, and kz from a full-height cell."""
    labels = voxelize_bump_layer(PITCH, diameter, PITCH / n, 1, 1, n, sides=sides)
    f = float(labels.mean())
    kx = effective_conductivity(labels, K, axis=0)
    kz = float("nan")
    if with_kz:
        full = voxelize_bump_layer(PITCH, diameter, PITCH, 1, 1, n, sides=sides)
        kz = effective_conductivity(full, K, axis=2)
    return f, kx, kz


def _kz(k: float) -> str:
    return f"{'-':>8}" if math.isnan(k) else f"{k:8.2f}"


def main(n: int) -> None:
    with_kz = n <= 40
    print(f"pitch {PITCH:.0f} um, {n} voxels per pitch, octagon = {SIDES} sides; k in W/(m K)")
    print(
        f"{'f':>5} {'d_circ/p':>8} {'D_oct/p':>8} {'f_vox_c':>8} {'f_vox_o':>8} "
        f"{'kz_c':>8} {'kz_o':>8} {'kx_c':>7} {'kx_o':>7} "
        f"{'kx_c/hs':>8} {'kx_o/hs':>8} {'kx_o/kx_c':>10} {'(o/hs)/(c/hs)':>14} "
        f"{'kx_c/ser':>9} {'kx_o/ser':>9}"
    )
    for target in TARGET_FRACTIONS:
        dc = diameter_for_fraction(target, None)
        do = diameter_for_fraction(target, SIDES)
        # The closed forms in the package must agree with the diameters chosen here.
        assert math.isclose(bump_volume_fraction(BumpLayerParams(PITCH, dc, PITCH, 1, 1)), target)
        assert math.isclose(
            bump_volume_fraction(BumpLayerParams(PITCH, do, PITCH, 1, 1, sides=SIDES)), target
        )
        fc, kxc, kzc = solve(dc, None, n, with_kz)
        fo, kxo, kzo = solve(do, SIDES, n, with_kz)
        hc = hashin_shtrikman_2d(fc, K_UNDERFILL, K_COPPER)[0]
        ho = hashin_shtrikman_2d(fo, K_UNDERFILL, K_COPPER)[0]
        ser_c = square_array_series(fc, K_UNDERFILL, K_COPPER)
        ser_o = square_array_series(fo, K_UNDERFILL, K_COPPER)
        print(
            f"{target:5.2f} {dc / PITCH:8.4f} {do / PITCH:8.4f} {fc:8.4f} {fo:8.4f} "
            f"{_kz(kzc)} {_kz(kzo)} {kxc:7.4f} {kxo:7.4f} "
            f"{kxc / hc:8.4f} {kxo / ho:8.4f} {kxo / kxc:10.4f} "
            f"{(kxo / ho) / (kxc / hc):14.4f} {kxc / ser_c:9.4f} {kxo / ser_o:9.4f}"
        )


if __name__ == "__main__":
    for i, n in enumerate([int(a) for a in sys.argv[1:]] or [40, 320]):
        if i:
            print()
        main(n)
