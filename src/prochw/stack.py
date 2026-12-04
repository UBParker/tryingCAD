"""A bump layer between two silicon slabs: resolved geometry against effective properties.

The stack along z is a silicon slab of thickness t_bot, the bump layer of
height H (copper pillars in underfill, from ``voxelize_bump_layer`` so the
pillar shapes are those of the rest of the project) and a silicon slab of
thickness t_top. The model is one pitch cell, p by p, with the pillar at its
centre and the four sides insulated. For a circle, or a regular polygon with an
even number of sides in this project's orientation, the pillar is mirror
symmetric about both mid-planes of the cell, so the insulated cell is exactly
one cell of the infinite periodic array (each cell side is a mirror plane of
the array). The outer silicon faces are isothermal, T_hot below and T_cold
above. This is one-dimensional heating: no hotspots, no lateral spreading.

Lengths are in micrometres and conductivities in W/(m K), so a resistance per
unit area L / k comes out in um m K / W = 1e-6 m^2 K / W = mm^2 K / W.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from prochw.solver import (
    K_COPPER,
    K_UNDERFILL,
    ConductionField,
    conduction_field,
    effective_conductivity,
    voxelize_bump_layer,
)

# Silicon thermal conductivity, 144 W/(m K) at 300 K, for natural (unenriched)
# single-crystal silicon. Kremer et al. 2004 measured natural Si alongside
# 28Si in three laboratories and fit the thermal resistance between 220 and
# 320 K as 1 / k [m K / W] = 1.60(2)e-5 T + 2.37(6)e-8 T^2, which gives
# 144.2 W/(m K) at 300 K. They report their natural-Si values to be "about 3%
# smaller than the standard values" recommended by Touloukian et al. (1970),
# which is where the often-quoted 148 to 150 W/(m K) sits.
# R. K. Kremer, K. Graf, M. Cardona et al. 2004, "Thermal conductivity of
# isotopically enriched 28Si: revisited", Solid State Communications 131,
# 499-503, doi:10.1016/j.ssc.2004.06.022 (journal reference confirmed on
# Crossref). Read in the arXiv version, https://arxiv.org/abs/cond-mat/0407060
# (page 4, the fit equation). Peer-reviewed journal paper; read in the preprint.
# Temperature dependent: the same fit gives 114 W/(m K) at 358 K (85 C), past
# its stated range; Engineering ToolBox lists 168 W/(m K) at 0 C and 98.9 at
# 127 C (https://www.engineeringtoolbox.com/thermal-conductivity-metals-d_858.html,
# reference website, not peer-reviewed). Doping and thin films lower it further.
K_SILICON = 144.0

# Label of silicon voxels; 0 is underfill and 1 pillar, as in voxelize_bump_layer.
SILICON = 2


def _voxel_count(length_um: float, voxel_um: float, name: str) -> int:
    n = length_um / voxel_um
    m = int(round(n))
    if abs(n - m) > 1e-6 or m < 0:
        raise ValueError(
            f"{name} = {length_um} um is not a whole number of voxels of {voxel_um} um"
        )
    return m


def _symmetric(mask: np.ndarray) -> bool:
    return bool(np.array_equal(mask, mask[::-1, :]) and np.array_equal(mask, mask[:, ::-1]))


def stack_labels(
    pitch_um: float,
    diameter_um: float,
    height_um: float,
    silicon_um: float,
    n_per_pitch: int,
    sides: int | None = None,
    silicon_top_um: float | None = None,
    use_symmetry: bool = True,
) -> np.ndarray:
    """Labels (x, y, z) of the stack: 0 underfill, 1 pillar, 2 silicon.

    ``silicon_um`` is the bottom slab and, unless ``silicon_top_um`` is given,
    also the top one. Heights must be whole numbers of voxels of
    ``pitch_um / n_per_pitch``. With ``use_symmetry`` and an even
    ``n_per_pitch``, and when the voxel mask is mirror symmetric in x and in y,
    only the quarter cell x, y < p / 2 is returned; its insulated cut faces are
    mirror planes, so it has the same conductance per unit area as the full cell.
    """
    h = pitch_um / n_per_pitch
    n_layer = _voxel_count(height_um, h, "height_um")
    if n_layer < 1:
        raise ValueError("height_um must be at least one voxel")
    n_bot = _voxel_count(silicon_um, h, "silicon_um")
    top = silicon_um if silicon_top_um is None else silicon_top_um
    n_top = _voxel_count(top, h, "silicon_top_um")
    layer = voxelize_bump_layer(pitch_um, diameter_um, height_um, 1, 1, n_per_pitch, sides)
    if use_symmetry and n_per_pitch % 2 == 0 and _symmetric(layer[:, :, 0]):
        half = n_per_pitch // 2
        layer = layer[:half, :half, :]
    nx, ny, _ = layer.shape
    return np.concatenate(
        [
            np.full((nx, ny, n_bot), SILICON, dtype=np.int8),
            layer.astype(np.int8),
            np.full((nx, ny, n_top), SILICON, dtype=np.int8),
        ],
        axis=2,
    )


@dataclass(frozen=True)
class StackResult:
    """Through-stack resistance per unit area, resolved and homogenized.

    All resistances are per unit area of the stack, in mm^2 K / W (lengths in
    um, k in W/(m K)), for heat flowing along z between the two isothermal
    outer silicon faces.

    ``height_um``, ``silicon_bottom_um``, ``silicon_top_um``: the thicknesses on
    the voxel grid (whole numbers of voxels).
    ``copper_fraction``: pillar volume fraction of the bump layer in the voxel grid.
    ``kz_layer``: the project's effective conductivity of the bump layer alone,
    from ``effective_conductivity`` with isothermal planes on the layer's own
    top and bottom faces. For full-height pillars it equals the parallel mean
    f k_pillar + (1 - f) k_fill exactly.
    ``r_resolved``: (T_hot - T_cold) / q, q the heat flow through the stack
    divided by the cell area, from one finite-volume solve of the whole stack
    with the pillar geometry resolved.
    ``r_homogenized``: t_bot / k_si + H / kz_layer + t_top / k_si, the bump
    layer replaced by a uniform slab of conductivity kz_layer and the three
    slabs added in series.
    ``ratio``: r_resolved / r_homogenized. It is at least 1 (see
    ``stack_resistance``); ratio - 1 is the fraction by which homogenization
    understates the stack resistance.
    ``k_implied``: H / (r_resolved - t_bot / k_si - t_top / k_si), the
    conductivity a uniform layer would need for the series model to reproduce
    r_resolved. It depends on the silicon (k_si and thicknesses), so it is a
    property of the layer in this stack, not of the layer alone.
    ``r_excess``: r_resolved - r_homogenized = H / k_implied - H / kz_layer, the
    extra resistance from heat constricting into and spreading out of the
    pillars (both interfaces together).
    """

    pitch_um: float
    diameter_um: float
    sides: int | None
    height_um: float
    silicon_bottom_um: float
    silicon_top_um: float
    n_per_pitch: int
    k_pillar: float
    k_fill: float
    k_silicon: float
    copper_fraction: float
    kz_layer: float
    r_resolved: float
    r_homogenized: float
    ratio: float
    k_implied: float
    r_excess: float


def stack_resistance(
    pitch_um: float,
    diameter_um: float,
    height_um: float,
    silicon_um: float,
    n_per_pitch: int,
    k_pillar: float = K_COPPER,
    k_fill: float = K_UNDERFILL,
    k_silicon: float = K_SILICON,
    sides: int | None = None,
    silicon_top_um: float | None = None,
    use_symmetry: bool = True,
) -> StackResult:
    """Solve the silicon / bump layer / silicon stack and its homogenized model.

    See ``StackResult`` for the definitions of the returned quantities.

    Why r_resolved >= r_homogenized for any positive conductivities. The
    steady field minimises the dissipation, sum over conductances g (T_i - T_j)^2
    in the finite-volume network, among fields with the given outer
    temperatures, and that minimum is the conductance times (T_hot - T_cold)^2
    (Thomson's or Dirichlet's principle). Split each face conductance of the
    network into its two half-cell conductances in series with a node on the
    face; this changes nothing, since 2 k_a h and 2 k_b h in series is the
    harmonic-mean face conductance the solver uses. Now force all face nodes on
    each layer/silicon interface plane to share one temperature. That shrinks
    the admissible set, so the minimum, the conductance, can only go up. With
    the interfaces isothermal the three slabs decouple: each silicon slab
    conducts k_si / t per unit area exactly, and the bump layer is exactly the
    problem ``effective_conductivity`` solves (half-cell conductances to an
    isothermal plane), so the conductance is the series value 1 / r_homogenized.
    Hence 1 / r_resolved <= 1 / r_homogenized, with equality when the resolved
    interfaces are already isothermal (equal pillar and fill conductivities, or
    no silicon). The same argument holds in the continuum.
    """
    h = pitch_um / n_per_pitch
    top = silicon_um if silicon_top_um is None else silicon_top_um
    labels = stack_labels(
        pitch_um, diameter_um, height_um, silicon_um, n_per_pitch, sides, top, use_symmetry
    )
    n_bot = _voxel_count(silicon_um, h, "silicon_um")
    n_top = _voxel_count(top, h, "silicon_top_um")
    layer = labels[:, :, n_bot : labels.shape[2] - n_top]
    k_map = {0: k_fill, 1: k_pillar, SILICON: k_silicon}

    t_bot, t_top, H = n_bot * h, n_top * h, layer.shape[2] * h
    kz_layer = effective_conductivity(layer, {0: k_fill, 1: k_pillar}, 2, h)
    k_stack = effective_conductivity(labels, k_map, 2, h)
    r_resolved = labels.shape[2] * h / k_stack
    r_si = (t_bot + t_top) / k_silicon
    r_homogenized = r_si + H / kz_layer
    return StackResult(
        pitch_um=pitch_um,
        diameter_um=diameter_um,
        sides=sides,
        height_um=H,
        silicon_bottom_um=t_bot,
        silicon_top_um=t_top,
        n_per_pitch=n_per_pitch,
        k_pillar=k_pillar,
        k_fill=k_fill,
        k_silicon=k_silicon,
        copper_fraction=float(layer[:, :, 0].mean()),
        kz_layer=kz_layer,
        r_resolved=r_resolved,
        r_homogenized=r_homogenized,
        ratio=r_resolved / r_homogenized,
        k_implied=H / (r_resolved - r_si),
        r_excess=r_resolved - r_homogenized,
    )


def stack_field(
    pitch_um: float,
    diameter_um: float,
    height_um: float,
    silicon_um: float,
    n_per_pitch: int,
    k_pillar: float = K_COPPER,
    k_fill: float = K_UNDERFILL,
    k_silicon: float = K_SILICON,
    sides: int | None = None,
    silicon_top_um: float | None = None,
) -> tuple[np.ndarray, ConductionField]:
    """Full-cell labels and the temperature and flux field of the stack.

    T = 1 on the bottom silicon face (z = 0), T = 0 on the top one; see
    ``prochw.solver.ConductionField`` for the layout and units of the fields.
    """
    labels = stack_labels(
        pitch_um, diameter_um, height_um, silicon_um, n_per_pitch, sides, silicon_top_um,
        use_symmetry=False,
    )
    k_map = {0: k_fill, 1: k_pillar, SILICON: k_silicon}
    return labels, conduction_field(labels, k_map, 2, pitch_um / n_per_pitch)
