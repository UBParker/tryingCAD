"""Micro-bump layer generator.

A patch is a rectangular block of underfill with a square grid of cylindrical
bumps running through its full thickness. Model units are micrometres. The
patch spans x in [0, cols * pitch], y in [0, rows * pitch], z in [0, height],
and each bump sits at the centre of its pitch cell.

Every sampling range below cites its source; see docs/sources.md.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from build123d import Box, Compound, Cylinder, Part, Pos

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
    """Geometry of one bump-layer patch. Lengths in micrometres."""

    pitch_um: float
    diameter_um: float
    height_um: float
    rows: int
    cols: int

    def __post_init__(self) -> None:
        for name in ("pitch_um", "diameter_um", "height_um"):
            value = getattr(self, name)
            if not value > 0:
                raise ValueError(f"{name} must be positive, got {value}")
        if not self.diameter_um < self.pitch_um:
            raise ValueError(
                f"diameter_um ({self.diameter_um}) must be smaller than "
                f"pitch_um ({self.pitch_um}) or neighbouring bumps touch"
            )
        for name in ("rows", "cols"):
            value = getattr(self, name)
            if int(value) != value or value < 1:
                raise ValueError(f"{name} must be an integer of at least 1, got {value}")


@dataclass(frozen=True)
class BumpLayer:
    """The generated solids and the parameters that made them."""

    bumps: Compound
    underfill: Part
    params: BumpLayerParams


def sample_params(seed: int) -> BumpLayerParams:
    """Draw one parameter set from the cited ranges, reproducibly from ``seed``."""
    rng = np.random.default_rng(seed)
    pitch = float(rng.uniform(*PITCH_RANGE_UM))
    diameter = pitch * float(rng.uniform(*DIAMETER_TO_PITCH_RANGE))
    height = pitch * float(rng.uniform(*HEIGHT_TO_PITCH_RANGE))
    rows = int(rng.integers(ROWS_RANGE[0], ROWS_RANGE[1] + 1))
    cols = int(rng.integers(COLS_RANGE[0], COLS_RANGE[1] + 1))
    return BumpLayerParams(
        pitch_um=round(pitch, 2),
        diameter_um=round(diameter, 2),
        height_um=round(height, 2),
        rows=rows,
        cols=cols,
    )


def bump_centres(params: BumpLayerParams) -> list[tuple[float, float]]:
    """(x, y) centre of every bump, one per pitch cell."""
    p = params.pitch_um
    return [
        ((c + 0.5) * p, (r + 0.5) * p) for r in range(params.rows) for c in range(params.cols)
    ]


def generate_bump_layer(params: BumpLayerParams) -> BumpLayer:
    """Build the bump compound and the underfill block with the bumps cut out."""
    p, h = params.pitch_um, params.height_um
    radius = params.diameter_um / 2
    cylinders = [Pos(x, y, h / 2) * Cylinder(radius, h) for x, y in bump_centres(params)]
    bumps = Compound(cylinders)
    bumps.label = "bumps"
    width, depth = params.cols * p, params.rows * p
    block = Pos(width / 2, depth / 2, h / 2) * Box(width, depth, h)
    underfill = block - bumps
    underfill.label = "underfill"
    return BumpLayer(bumps=bumps, underfill=underfill, params=params)


def bump_volume_fraction(params: BumpLayerParams) -> float:
    """Closed-form bump volume over patch volume: one disc per pitch cell."""
    return math.pi * params.diameter_um**2 / 4 / params.pitch_um**2
