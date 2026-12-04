"""Micro-bump layer generator.

A patch is a rectangular block of underfill with a square grid of bumps running
through its full thickness. Each bump is a circular cylinder by default, or a
right prism with a regular-polygon cross-section when ``sides`` is given. By
default a bump is one copper pillar; with ``cap_height_um`` or
``pad_thickness_um`` set it becomes a stack of coaxial segments along z (pad,
pillar, solder cap, pad; see ``bump_segments``). Model units are micrometres. The
patch spans x in [0, cols * pitch], y in [0, rows * pitch], z in [0, height],
and each bump sits at the centre of its pitch cell.

Every sampling range below cites its source; see docs/sources.md.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass, field, replace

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

# Ranges used only by sample_capped_params; sample_params does not draw them.
#
# Solder cap thickness as a fraction of the layer height, 0.1 to 0.4.
# Upper end: Hsiao, Trigg and Chai 2015, "Failure Mechanism for Fine Pitch
# Microbump in Cu/Sn/Cu System During Current Stressing", IEEE Trans. Compon.
# Packag. Manuf. Technol. 5(3), 314 to 319, doi:10.1109/TCPMT.2015.2398416. At
# 40 um pitch ("664 bumps on a pitch of 40 um"), "Cu pillar (diameter 20 um)",
# pillar thickness 20 um ("The thickness of Cu pillar decreased from 20um to
# 7um" after current stressing), and "Before assembly the tin layer on top of
# the Cu pillar was about 12 um thick": a cap of 12 / 32 = 0.375 of the
# as-plated stack. Their cap is pure Sn, not SnAg. Read in the author manuscript on the A*STAR open access repository,
# https://oar.a-star.edu.sg/storage/v/vdqy837gm2/failure-mechanism-for-fine-pitch-micro-bump-in-cusncu-system-during-current-stressing.pdf
# (journal reference confirmed on Crossref). Source type: peer-reviewed journal
# paper, read as the author manuscript.
# Lower end, 0.1: illustrative, no source. Bonding squeezes the cap and turns
# part of it into intermetallic, so the bonded cap is thinner than as plated.
CAP_TO_HEIGHT_RANGE = (0.1, 0.4)
# Pad diameter as a multiple of the pillar diameter, 1.0 to 1.3, capped at 0.95
# of the pitch, and pad thickness 1 to 2 um. Illustrative, no source.
PAD_TO_DIAMETER_RANGE = (1.0, 1.3)
PAD_MAX_TO_PITCH = 0.95
PAD_THICKNESS_RANGE_UM = (1.0, 2.0)

# Integer material labels, shared by the CAD groups and the voxel grids. 0 and 1
# keep the meaning they had before segments existed (underfill, bump copper).
UNDERFILL = 0
COPPER = 1
SOLDER = 2
MATERIAL_NAMES = {UNDERFILL: "underfill", COPPER: "copper", SOLDER: "solder"}


@dataclass(frozen=True)
class Segment:
    """One coaxial piece of a bump: a prism of one material from z0_um to z1_um.

    ``diameter_um`` is the circle diameter, or the circumdiameter for a polygon
    bump, with the cross-section shape of ``BumpLayerParams.sides``.
    """

    material: int
    diameter_um: float
    z0_um: float
    z1_um: float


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

    Each bump is a stack of coaxial segments along z, listed bottom to top by
    ``bump_segments``: an optional copper pad of thickness ``pad_thickness_um``
    and diameter ``pad_diameter_um`` (the pillar diameter when ``None``), the
    copper pillar, an optional solder cap of height ``cap_height_um`` with the
    pillar's cross-section, and an optional copper pad equal to the bottom one.
    The pillar fills whatever height is left. With the defaults (no cap, no
    pads) the bump is one full-height copper pillar, as before segments existed.
    """

    pitch_um: float
    diameter_um: float
    height_um: float
    rows: int
    cols: int
    sides: int | None = None
    cap_height_um: float = 0.0
    pad_diameter_um: float | None = None
    pad_thickness_um: float = 0.0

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
        self._check_stack()

    def _check_stack(self) -> None:
        """Validate the cap and pad parameters; the pillar must keep a positive height."""
        for name in ("cap_height_um", "pad_thickness_um"):
            value = getattr(self, name)
            if not value >= 0:
                raise ValueError(f"{name} must be zero or positive, got {value}")
        if self.pad_diameter_um is not None:
            if self.pad_thickness_um == 0:
                raise ValueError("pad_diameter_um is set but pad_thickness_um is 0: no pad to size")
            if not 0 < self.pad_diameter_um < self.pitch_um:
                raise ValueError(
                    f"pad_diameter_um ({self.pad_diameter_um}) must be positive and smaller "
                    f"than pitch_um ({self.pitch_um}) or neighbouring pads touch"
                )
        pillar = self.height_um - self.cap_height_um - 2 * self.pad_thickness_um
        if not pillar > 0:
            raise ValueError(
                f"cap_height_um + 2 * pad_thickness_um must be less than height_um, "
                f"leaving the pillar {pillar} um"
            )


@dataclass(frozen=True)
class BumpLayer:
    """The generated solids and the parameters that made them.

    ``bumps`` holds every segment solid of every bump. ``materials`` groups the
    same solids by material name ("copper", "solder" when there is a cap) plus
    "underfill", each with its build123d ``label`` set to that name.
    """

    bumps: Compound
    underfill: Part
    params: BumpLayerParams
    materials: dict = field(default_factory=dict)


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


def sample_capped_params(seed: int) -> BumpLayerParams:
    """``sample_params(seed)`` with a solder cap and two copper pads added.

    The pitch, diameter, height and grid are exactly those of
    ``sample_params(seed)``; the cap and pads come from a separate random
    stream, so adding this function changes no existing draw. Ranges:
    ``CAP_TO_HEIGHT_RANGE`` (upper end sourced, lower end illustrative),
    ``PAD_TO_DIAMETER_RANGE`` and ``PAD_THICKNESS_RANGE_UM`` (illustrative, no
    source).
    """
    base = sample_params(seed)
    rng = np.random.default_rng([seed, 1])
    cap = base.height_um * float(rng.uniform(*CAP_TO_HEIGHT_RANGE))
    pad_d = base.diameter_um * float(rng.uniform(*PAD_TO_DIAMETER_RANGE))
    pad_d = min(pad_d, PAD_MAX_TO_PITCH * base.pitch_um)
    pad_t = float(rng.uniform(*PAD_THICKNESS_RANGE_UM))
    return replace(
        base,
        cap_height_um=round(cap, 2),
        pad_diameter_um=round(pad_d, 2),
        pad_thickness_um=round(pad_t, 2),
    )


def bump_segments(params: BumpLayerParams) -> tuple[Segment, ...]:
    """The segments of one bump, bottom to top, between z = 0 and z = height.

    Bottom pad (if ``pad_thickness_um > 0``), copper pillar, solder cap (if
    ``cap_height_um > 0``), top pad. Adjacent segments share their boundary
    z exactly, so the stack tiles [0, height] with no gap or overlap.
    """
    h, t, cap = params.height_um, params.pad_thickness_um, params.cap_height_um
    d = params.diameter_um
    pad_d = d if params.pad_diameter_um is None else params.pad_diameter_um
    top_of_pillar = h - t - cap
    segments = []
    if t > 0:
        segments.append(Segment(COPPER, pad_d, 0.0, t))
    segments.append(Segment(COPPER, d, float(t), top_of_pillar))
    if cap > 0:
        segments.append(Segment(SOLDER, d, top_of_pillar, h - t))
    if t > 0:
        segments.append(Segment(COPPER, pad_d, h - t, h))
    return tuple(segments)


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


def _segment_solids(params: BumpLayerParams, segment: Segment) -> list[Part]:
    """One solid per bump for ``segment``, each placed at its bump centre."""
    z0, z1 = segment.z0_um, segment.z1_um
    if params.sides is None:
        radius = segment.diameter_um / 2
        return [
            Pos(x, y, (z0 + z1) / 2) * Cylinder(radius, z1 - z0) for x, y in bump_centres(params)
        ]
    # build123d 0.13: see _bump_solid for the polygon conventions.
    section = RegularPolygon(
        segment.diameter_um / 2,
        params.sides,
        rotation=polygon_rotation_deg(params.sides),
        align=None,
    )
    piece = extrude(section, amount=z1 - z0)
    return [Pos(x, y, z0) * piece for x, y in bump_centres(params)]


def generate_bump_layer(params: BumpLayerParams) -> BumpLayer:
    """Build the bump solids, grouped by material, and the underfill with them cut out.

    Every segment of every bump (``bump_segments``) is its own solid. The
    underfill is the block minus all of them, so the material volumes add up to
    the block. With no cap and no pads there is one solid per bump, built
    exactly as before segments existed.
    """
    p, h = params.pitch_um, params.height_um
    segments = bump_segments(params)
    if len(segments) == 1 and params.sides is None:
        radius = params.diameter_um / 2
        by_segment = [[Pos(x, y, h / 2) * Cylinder(radius, h) for x, y in bump_centres(params)]]
    elif len(segments) == 1:
        bump = _bump_solid(params)
        by_segment = [[Pos(x, y, 0) * bump for x, y in bump_centres(params)]]
    else:
        by_segment = [_segment_solids(params, s) for s in segments]
    solids = [s for group in by_segment for s in group]
    bumps = Compound(solids)
    bumps.label = "bumps"
    width, depth = params.cols * p, params.rows * p
    block = Pos(width / 2, depth / 2, h / 2) * Box(width, depth, h)
    underfill = block - bumps
    underfill.label = "underfill"
    materials = {}
    for label in sorted({s.material for s in segments}):
        group = Compound(
            [s for seg, g in zip(segments, by_segment) if seg.material == label for s in g]
        )
        group.label = MATERIAL_NAMES[label]
        materials[MATERIAL_NAMES[label]] = group
    materials["underfill"] = underfill
    return BumpLayer(bumps=bumps, underfill=underfill, params=params, materials=materials)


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
