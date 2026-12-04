"""Micro-bump layer generator.

A patch is a rectangular block of underfill with a square grid of bumps running
through its full thickness. Each bump is a circular cylinder by default, or a
right prism with a regular-polygon cross-section when ``sides`` is given. Model units are micrometres. The
patch spans x in [0, cols * pitch], y in [0, rows * pitch], z in [0, height],
and each bump sits at the centre of its pitch cell.

Every sampling range below cites its source; see docs/sources.md.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass

import numpy as np
from build123d import Box, Compound, Cylinder, Part, Pos, RegularPolygon, extrude

# Pitch range, 15 to 20 um.
# Source: Vinci (getvinci.ai), research page on thermal and warpage analysis of
# 2.5D HBM packages, which says "micro-bump arrays (~15-20 um pitch)".
# Source type: vendor page, not peer-reviewed.
# https://www.getvinci.ai/research/deterministic-solver-accurate-thermal-and-warpage-analysis-at-manufacturing-resolution-for-advanced-2-5d-hbm-packages/
PITCH_RANGE_UM = (15.0, 20.0)

# Bump diameter as a fraction of pitch, 0.50 to 0.60.
# Lower end, 0.50: De Vos et al. 2011, "High density 20um pitch CuSn microbump
# process for high-end 3D applications", IEEE 61st ECTC, pp. 27 to 31. The
# abstract reports "10um diameter bumps" at "20um pitch".
# Source type: conference paper (IEEE ECTC).
# https://doi.org/10.1109/ECTC.2011.5898486
# (record: https://imec-publications.be/handle/20.500.12860/18808)
# Upper end, 0.60: LaPedus 2019, "The Race To Next-Gen 2.5D/3D Packages",
# Semiconductor Engineering: "A 20um pitch involves a 11 to 12um pillar size
# with 8 to 9um spacing" (0.55 to 0.60).
# Source type: trade press, not peer-reviewed.
# https://semiengineering.com/the-race-to-next-gen
DIAMETER_TO_PITCH_RANGE = (0.50, 0.60)

# Bump height as a fraction of pitch, 1.0 to 1.1.
# Source: LaPedus 2021, "Scaling Bump Pitches In Advanced Packaging",
# Semiconductor Engineering, quoting Onto Innovation: "18um pitch with 9um
# diameter and 20um tall" (1.11) and "10um pitch with 5um diameter and 10um
# tall" (1.0).
# Source type: trade press, not peer-reviewed.
# https://semiengineering.com/scaling-bump-pitches-in-advanced-packaging
# Caveat: these are as-plated pillar heights, not the bonded joint gap, which is
# what the patch thickness should represent. A better source for bonded gap at
# this pitch was not found.
HEIGHT_TO_PITCH_RANGE = (1.0, 1.1)

# Rows and columns per patch, 4 to 8 each.
# Illustrative, no source: a patch size chosen to keep CAD and later solves fast.
ROWS_RANGE = (4, 8)
COLS_RANGE = (4, 8)


@dataclass(frozen=True)
class BumpLayerParams:
    """Geometry of one bump-layer patch. Lengths in micrometres.

    ``sides`` selects the bump cross-section. ``None`` (the default) gives a
    circle of diameter ``diameter_um``. An integer n >= 3 gives a regular n-gon
    whose circumscribed circle has diameter ``diameter_um``, so for even n that
    is the corner-to-corner width; the flat-to-flat width is
    ``diameter_um * cos(pi / n)``. Orientation: one side faces +x, which puts
    the corners at angles (2k + 1) pi / n from the +x axis, k = 0 .. n - 1. For
    n divisible by 4 (the square, the octagon) the flats are then parallel to
    both x and y and no corner lies on an axis. The polygon lies inside its
    circumscribed circle, so ``diameter_um < pitch_um`` still keeps neighbours
    apart.

    Any n >= 3 builds, but not every n gives a property of the periodic layer.
    The solver's insulated side walls and fixed-temperature ends stand in for an
    infinite square array only when the pillar is mirror-symmetric about both
    cell axes, which in this orientation means even n, and kx = ky (so that the
    2D Hashin-Shtrikman bounds apply) needs the full symmetry of the square
    cell, n divisible by 4. Measured at d/p = 0.8 and 40 voxels per pitch
    (tests/test_polygon_pillars.py): for n = 4, 8 and 12, kx and ky are equal
    and the same for 1x1 and 2x5 patches; for n = 6 they do not depend on the
    patch but kx / ky = 0.984; for n = 3, kx is 0.85354 for a 1x1 patch and
    0.84590 for 2x5, and kx / ky = 0.970.
    """

    pitch_um: float
    diameter_um: float
    height_um: float
    rows: int
    cols: int
    sides: int | None = None

    def __post_init__(self) -> None:
        for name in ("pitch_um", "diameter_um", "height_um"):
            value = getattr(self, name)
            if not (value > 0 and math.isfinite(value)):
                raise ValueError(f"{name} must be positive and finite, got {value}")
        if not self.diameter_um < self.pitch_um:
            raise ValueError(
                f"diameter_um ({self.diameter_um}) must be smaller than "
                f"pitch_um ({self.pitch_um}) or neighbouring bumps touch"
            )
        for name in ("rows", "cols"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, numbers.Integral)
                or value < 1
            ):
                raise ValueError(f"{name} must be an integer of at least 1, got {value!r}")
        if self.sides is not None and (
            isinstance(self.sides, bool)
            or not isinstance(self.sides, numbers.Integral)
            or self.sides < 3
        ):
            raise ValueError(f"sides must be None or an integer of at least 3, got {self.sides!r}")


@dataclass(frozen=True)
class BumpLayer:
    """The generated solids and the parameters that made them."""

    bumps: Compound
    underfill: Part
    params: BumpLayerParams


def _round_in_ratio(value: float, pitch: float, ratio_range: tuple[float, float]) -> float:
    """Round ``value`` to 0.01 um, then step it by 0.01 um until value / pitch is in range.

    Rounding alone can move the ratio just outside the cited range (diameter /
    pitch reached 0.6004); a value already inside is returned as plain rounding.
    """
    lo, hi = ratio_range
    v = round(value, 2)
    while v / pitch > hi:
        v = round(v - 0.01, 2)
    while v / pitch < lo:
        v = round(v + 0.01, 2)
    return v


def sample_params(seed: int) -> BumpLayerParams:
    """Draw one parameter set from the cited ranges, reproducibly from ``seed``."""
    rng = np.random.default_rng(seed)
    pitch = float(rng.uniform(*PITCH_RANGE_UM))
    diameter = pitch * float(rng.uniform(*DIAMETER_TO_PITCH_RANGE))
    height = pitch * float(rng.uniform(*HEIGHT_TO_PITCH_RANGE))
    rows = int(rng.integers(ROWS_RANGE[0], ROWS_RANGE[1] + 1))
    cols = int(rng.integers(COLS_RANGE[0], COLS_RANGE[1] + 1))
    pitch_r = round(pitch, 2)
    return BumpLayerParams(
        pitch_um=pitch_r,
        diameter_um=_round_in_ratio(diameter, pitch_r, DIAMETER_TO_PITCH_RANGE),
        height_um=_round_in_ratio(height, pitch_r, HEIGHT_TO_PITCH_RANGE),
        rows=rows,
        cols=cols,
    )


def bump_centres(params: BumpLayerParams) -> list[tuple[float, float]]:
    """(x, y) centre of every bump, one per pitch cell."""
    p = params.pitch_um
    return [
        ((c + 0.5) * p, (r + 0.5) * p) for r in range(params.rows) for c in range(params.cols)
    ]


def polygon_rotation_deg(sides: int) -> float:
    """Angle of the first corner from +x, in degrees: 180 / n puts a side facing +x."""
    return 180.0 / sides


def in_cross_section(
    dx: np.ndarray, dy: np.ndarray, diameter_um: float, sides: int | None = None
) -> np.ndarray:
    """True where (dx, dy), measured from a bump centre, lies in its cross-section.

    Points on the boundary count as inside. For a polygon the test is against
    its n sides: the outward normal of side k points at angle 2 pi k / n (side 0
    faces +x, matching ``polygon_rotation_deg``), and a point is inside when its
    projection on every normal is at most the apothem R cos(pi / n).
    """
    r = diameter_um / 2
    if sides is None:
        return dx**2 + dy**2 <= r**2
    apothem = r * math.cos(math.pi / sides)
    inside = np.ones(np.broadcast(dx, dy).shape, dtype=bool)
    for k in range(sides):
        t = 2 * math.pi * k / sides
        inside &= dx * math.cos(t) + dy * math.sin(t) <= apothem
    return inside


def cross_section_vertices(
    diameter_um: float, sides: int | None = None, n_circle: int = 180
) -> np.ndarray:
    """(n, 2) outline of a pillar cross-section about its centre, for drawing.

    For a polygon these are its corners, at radius ``diameter_um / 2`` and angles
    (2k + 1) pi / n from +x, the same polygon as ``in_cross_section`` and the CAD
    solid. For ``sides=None`` they are ``n_circle`` points on the circle.
    """
    r = diameter_um / 2
    if sides is None:
        t = 2 * math.pi * np.arange(n_circle) / n_circle
    else:
        t = (2 * np.arange(sides) + 1) * math.pi / sides
    return np.column_stack([r * np.cos(t), r * np.sin(t)])


def diameter_for_fraction(fraction: float, pitch_um: float, sides: int | None = None) -> float:
    """Diameter (circumdiameter for a polygon) giving copper area ``fraction`` of a pitch cell.

    Inverts ``bump_volume_fraction``: circle d = 2 p sqrt(f / pi); regular n-gon
    D = 2 p sqrt(2 f / (n sin(2 pi / n))).
    """
    if sides is None:
        return 2 * pitch_um * math.sqrt(fraction / math.pi)
    return 2 * pitch_um * math.sqrt(2 * fraction / (sides * math.sin(2 * math.pi / sides)))


def _bump_solid(params: BumpLayerParams) -> Part:
    """One bump centred on the z axis, from z = 0 to z = height."""
    h, radius = params.height_um, params.diameter_um / 2
    if params.sides is None:
        return Pos(0, 0, h / 2) * Cylinder(radius, h)
    # build123d 0.13: radius is the circumradius (major_radius=True), corner 0
    # sits at angle `rotation` degrees, and align=None keeps the circumcentre at
    # the origin.
    section = RegularPolygon(
        radius, params.sides, rotation=polygon_rotation_deg(params.sides), align=None
    )
    return extrude(section, amount=h)


def generate_bump_layer(params: BumpLayerParams) -> BumpLayer:
    """Build the bump compound and the underfill block with the bumps cut out."""
    p, h = params.pitch_um, params.height_um
    if params.sides is None:
        radius = params.diameter_um / 2
        solids = [Pos(x, y, h / 2) * Cylinder(radius, h) for x, y in bump_centres(params)]
    else:
        bump = _bump_solid(params)
        solids = [Pos(x, y, 0) * bump for x, y in bump_centres(params)]
    bumps = Compound(solids)
    bumps.label = "bumps"
    width, depth = params.cols * p, params.rows * p
    block = Pos(width / 2, depth / 2, h / 2) * Box(width, depth, h)
    underfill = block - bumps
    underfill.label = "underfill"
    return BumpLayer(bumps=bumps, underfill=underfill, params=params)


def bump_volume_fraction(params: BumpLayerParams) -> float:
    """Closed-form bump volume over patch volume: one cross-section per pitch cell.

    Circle: pi d^2 / 4. Regular n-gon of circumradius R = d / 2: n isosceles
    triangles with apex angle 2 pi / n at the centre, each of area
    (1/2) R^2 sin(2 pi / n), so (n / 2) R^2 sin(2 pi / n); 2 sqrt(2) R^2 for the
    octagon. Divided by pitch squared.
    """
    if params.sides is None:
        return math.pi * params.diameter_um**2 / 4 / params.pitch_um**2
    n, r = params.sides, params.diameter_um / 2
    return n / 2 * r**2 * math.sin(2 * math.pi / n) / params.pitch_um**2
