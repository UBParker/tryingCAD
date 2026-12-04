"""Steady heat conduction on a voxel grid: effective conductivity of a bump layer.

Finite volume, one unknown per voxel centre. Faces between voxels use the
harmonic mean of the two conductivities. The two faces normal to the chosen
axis are held at T = 1 and T = 0 (Dirichlet, half-cell conductance); the
other four faces are insulated.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from prochw.bumps import BumpLayerParams, in_cross_section

DIRECT_MAX_UNKNOWNS = 40_000

# Material conductivities in W/(m K), defined here once and imported elsewhere;
# see docs/materials.md.
#
# Copper, 401 W/(m K): Engineering ToolBox, "Metals, Metallic Elements and Alloys:
# Thermal Conductivities", row "Copper, pure", at 0 C.
# Source type: reference website, not peer-reviewed.
# https://www.engineeringtoolbox.com/thermal-conductivity-metals-d_858.html
K_COPPER = 401.0
# Epoxy underfill, 0.5 W/(m K): a representative value within the cited range of
# 0.4 to 0.61 W/(m K), not the value of one product.
# Liu and Yin 2013, "A Novel High Thermal Conductive Underfill for Flip Chip
# Application", YINCAE white paper: "silica filled underfill is normally known as
# 0.4-0.5W/mk". Source type: vendor white paper, not peer-reviewed.
# https://www.smtnet.com/library/files/upload/WP112213.pdf
# Henkel, LOCTITE ECCOBOND FP4531 technical data sheet (March 2019), an epoxy
# flip chip on flex underfill, 62 % filler: "Thermal Conductivity, W/(m-K) 0.61".
# Source type: vendor data sheet, typical value.
# https://datasheets.tdx.henkel.com/LOCTITE-ECCOBOND-FP4531-en_GL.pdf
K_UNDERFILL = 0.5


def voxelize_bump_layer(
    pitch_um: float,
    diameter_um: float,
    height_um: float,
    rows: int,
    cols: int,
    n_per_pitch: int,
    sides: int | None = None,
) -> np.ndarray:
    """Labels (x, y, z): 0 underfill, 1 bump. One full-height pillar per cell.

    A voxel is bump when its centre lies inside the pillar cross-section: a
    circle of diameter ``diameter_um`` for ``sides=None``, otherwise the regular
    polygon of ``BumpLayerParams`` with the same size and orientation as the CAD
    solid (``prochw.bumps.in_cross_section``).
    """
    h = pitch_um / n_per_pitch
    nz = max(1, int(round(height_um / h)))
    c = (np.arange(n_per_pitch) + 0.5) * h - pitch_um / 2  # voxel centres in a cell
    if sides is None:
        inside = (c[:, None] ** 2 + c[None, :] ** 2) <= (diameter_um / 2) ** 2
    else:
        inside = in_cross_section(c[:, None], c[None, :], diameter_um, sides)
    plane = np.tile(inside, (cols, rows)).astype(np.int8)  # x spans cols, y spans rows
    return np.repeat(plane[:, :, None], nz, axis=2)


@dataclass(frozen=True)
class _Solution:
    """Solved temperatures and the pieces needed to turn them into fluxes."""

    k: np.ndarray
    temperature: np.ndarray
    g_lo: np.ndarray
    g_hi: np.ndarray
    i_lo: np.ndarray
    i_hi: np.ndarray


def _solve(
    labels: np.ndarray, k_by_label: Mapping[int, float], axis: int, voxel_size: float
) -> _Solution:
    """Assemble and solve the finite-volume system with T = 1 / T = 0 on ``axis``."""
    labels = np.asarray(labels)
    present = [int(lab) for lab in np.unique(labels)]
    missing = [lab for lab in present if lab not in k_by_label]
    if missing:
        raise ValueError(f"labels {missing} are in the voxel grid but not in k_by_label")
    for lab, kv in k_by_label.items():
        if not (kv > 0 and math.isfinite(kv)):
            raise ValueError(f"conductivity for label {lab} must be positive and finite, got {kv}")
    k = np.zeros(labels.shape)
    for lab in present:
        k[labels == lab] = float(k_by_label[lab])
    shape = k.shape
    n = k.size
    idx = np.arange(n).reshape(shape)
    h = voxel_size
    # Conductance between neighbours: k_harm * A / h = k_harm * h.
    rows, cols, vals = [], [], []
    diag = np.zeros(n)
    for d in range(3):
        a = [slice(None)] * 3
        b = [slice(None)] * 3
        a[d] = slice(0, -1)
        b[d] = slice(1, None)
        ka, kb = k[tuple(a)], k[tuple(b)]
        g = (2 * ka * kb / (ka + kb) * h).ravel()
        ia, ib = idx[tuple(a)].ravel(), idx[tuple(b)].ravel()
        rows += [ia, ib]
        cols += [ib, ia]
        vals += [-g, -g]
        np.add.at(diag, ia, g)
        np.add.at(diag, ib, g)
    # Dirichlet faces: half-cell conductance k * A / (h/2) = 2 k h.
    lo = [slice(None)] * 3
    hi = [slice(None)] * 3
    lo[axis] = 0
    hi[axis] = -1
    g_lo = (2 * k[tuple(lo)] * h).ravel()
    g_hi = (2 * k[tuple(hi)] * h).ravel()
    i_lo, i_hi = idx[tuple(lo)].ravel(), idx[tuple(hi)].ravel()
    np.add.at(diag, i_lo, g_lo)
    np.add.at(diag, i_hi, g_hi)
    rhs = np.zeros(n)
    np.add.at(rhs, i_lo, g_lo * 1.0)  # T = 1 at the low face, T = 0 at the high face
    rows.append(np.arange(n))
    cols.append(np.arange(n))
    vals.append(diag)
    A = sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)
    )
    if n <= DIRECT_MAX_UNKNOWNS:
        T = spla.spsolve(A.tocsc(), rhs)
    else:
        M = sp.diags(1.0 / diag)
        T, info = spla.cg(A, rhs, M=M, rtol=1e-11, maxiter=20_000)
        if info != 0:
            raise RuntimeError(f"CG did not converge (info={info})")
    return _Solution(k=k, temperature=T, g_lo=g_lo, g_hi=g_hi, i_lo=i_lo, i_hi=i_hi)


def _conductivity(sol: _Solution, axis: int, voxel_size: float) -> float:
    """Heat entering through the T = 1 face, scaled to a conductivity for a unit drop."""
    shape = sol.k.shape
    h = voxel_size
    q = float(np.sum(sol.g_lo * (1.0 - sol.temperature[sol.i_lo])))
    length = shape[axis] * h
    area = sol.k.size / shape[axis] * h * h
    return q * length / (area * 1.0)


def effective_conductivity(
    labels: np.ndarray,
    k_by_label: Mapping[int, float],
    axis: int,
    voxel_size: float = 1.0,
) -> float:
    return _conductivity(_solve(labels, k_by_label, axis, voxel_size), axis, voxel_size)


@dataclass(frozen=True)
class ConductionField:
    """Steady temperature and heat flux for one drive direction.

    ``temperature`` has the shape of the labels and holds T at voxel centres,
    with T = 1 on the low face of ``axis`` and T = 0 on the high face.
    ``flux[d]`` is the heat flux density through the faces normal to axis d,
    positive toward +d, with one more entry than the labels along d (boundary
    faces included; insulated faces carry zero). Its unit is the conductivity
    unit times the temperature unit over the length unit of ``voxel_size``: with
    k in W/(m K), a 1 K drop and lengths in micrometres it is in W/(m um), that
    is 1e6 W/m^2. ``conductivity`` equals ``effective_conductivity`` for the
    same input.
    """

    temperature: np.ndarray
    flux: tuple[np.ndarray, np.ndarray, np.ndarray]
    conductivity: float
    axis: int
    voxel_size: float


def conduction_field(
    labels: np.ndarray,
    k_by_label: Mapping[int, float],
    axis: int,
    voxel_size: float = 1.0,
) -> ConductionField:
    """Solve as ``effective_conductivity`` does and return the whole field.

    Interior face fluxes are k_harm (T_a - T_b) / h, the same conductances the
    solve used; on the two driven faces they are 2 k (1 - T) / h and 2 k T / h.
    """
    sol = _solve(labels, k_by_label, axis, voxel_size)
    k, h = sol.k, voxel_size
    T = sol.temperature.reshape(k.shape)
    flux = []
    for d in range(3):
        face_shape = list(k.shape)
        face_shape[d] += 1
        q = np.zeros(face_shape)
        a = [slice(None)] * 3
        b = [slice(None)] * 3
        a[d] = slice(0, -1)
        b[d] = slice(1, None)
        ka, kb = k[tuple(a)], k[tuple(b)]
        inner = [slice(None)] * 3
        inner[d] = slice(1, -1)
        q[tuple(inner)] = 2 * ka * kb / (ka + kb) * (T[tuple(a)] - T[tuple(b)]) / h
        if d == axis:
            first = [slice(None)] * 3
            last = [slice(None)] * 3
            first[d] = slice(0, 1)
            last[d] = slice(-1, None)
            q[tuple(first)] = 2 * k[tuple(first)] * (1.0 - T[tuple(first)]) / h
            q[tuple(last)] = 2 * k[tuple(last)] * T[tuple(last)] / h
        flux.append(q)
    return ConductionField(
        temperature=T,
        flux=(flux[0], flux[1], flux[2]),
        conductivity=_conductivity(sol, axis, voxel_size),
        axis=axis,
        voxel_size=voxel_size,
    )


def effective_tensor(
    labels: np.ndarray, k_by_label: Mapping[int, float]
) -> tuple[float, float, float]:
    return tuple(effective_conductivity(labels, k_by_label, ax) for ax in range(3))  # type: ignore[return-value]


def series_bound(fractions: Sequence[float], ks: Sequence[float]) -> float:
    """Lower Wiener bound: the volume-weighted harmonic mean, 1 / sum(f_i / k_i).

    Exact for layers stacked across the heat flow. Source: T. R. Ferguson and
    M. Z. Bazant 2012, "Nonequilibrium Thermodynamics of Porous Electrodes",
    J. Electrochem. Soc. 159, A1967, doi:10.1149/2.048212jes; eqs. (20) and (21)
    as read in the arXiv version, https://arxiv.org/abs/1204.2934 (v3).
    Peer-reviewed journal paper; equations read in the arXiv preprint.
    """
    return 1.0 / sum(f / kv for f, kv in zip(fractions, ks))


def parallel_bound(fractions: Sequence[float], ks: Sequence[float]) -> float:
    """Upper Wiener bound: the volume-weighted arithmetic mean, sum(f_i k_i).

    Exact for layers lying along the heat flow. Source: T. R. Ferguson and
    M. Z. Bazant 2012, "Nonequilibrium Thermodynamics of Porous Electrodes",
    J. Electrochem. Soc. 159, A1967, doi:10.1149/2.048212jes; eqs. (19) and (21)
    as read in the arXiv version, https://arxiv.org/abs/1204.2934 (v3).
    Peer-reviewed journal paper; equations read in the arXiv preprint.
    """
    return sum(f * kv for f, kv in zip(fractions, ks))


def hashin_shtrikman_2d(
    fraction_high: float, k_low: float, k_high: float
) -> tuple[float, float]:
    """Hashin-Shtrikman bounds on the conductivity of a 2D two-phase composite.

    Returns (lower, upper). Valid for any two-phase material in two dimensions
    whose effective conductivity tensor is isotropic, which includes a square
    array of parallel cylinders conducting in the plane normal to their axes.

    With phase 1 the low conductor (k1 = k_low, fraction f1 = 1 - f2) and phase 2
    the high conductor (k2 = k_high, fraction f2 = fraction_high), <k> = f1 k1 + f2 k2
    and dimension d, Torquato and Chen (2018), eqs. (38) to (40), give

        lower = <k> - f1 f2 (k2 - k1)^2 / (d k1 + (k2 - k1) f1)
        upper = <k> - f1 f2 (k2 - k1)^2 / (d k2 + (k1 - k2) f2)

    which for d = 2 simplify to

        lower = k1 (k1 + k2 + f2 (k2 - k1)) / (k1 + k2 - f2 (k2 - k1))
        upper = k2 (k1 + k2 - f1 (k2 - k1)) / (k1 + k2 + f1 (k2 - k1))

    The lower bound is the Maxwell Garnett value for circular high-conductivity
    inclusions in a low-conductivity matrix (coated cylinders with the low phase
    outside); the upper bound swaps the roles.

    Source: S. Torquato and D. Chen 2018, "Multifunctional hyperuniform cellular
    networks: optimality, anisotropy and disorder", Multifunct. Mater. 1, 015001,
    doi:10.1088/2399-7532/aaca91, eqs. (38) to (40). Peer-reviewed journal paper,
    but the equations were read in the arXiv preprint,
    https://arxiv.org/abs/1808.02553 (PDF page 7, section 3.3), not in the journal.
    The original derivation is Z. Hashin and S. Shtrikman 1962, J. Appl. Phys. 33,
    3125, which was not opened here.
    """
    if not 0.0 <= fraction_high <= 1.0:
        raise ValueError("fraction_high must be in [0, 1]")
    if not 0.0 < k_low <= k_high:
        raise ValueError("need 0 < k_low <= k_high")
    d = 2
    f1, f2 = 1.0 - fraction_high, fraction_high
    k1, k2 = k_low, k_high
    mean = f1 * k1 + f2 * k2
    num = f1 * f2 * (k2 - k1) ** 2
    lower = mean - num / (d * k1 + (k2 - k1) * f1)
    upper = mean - num / (d * k2 + (k1 - k2) * f2)
    return lower, upper


# Square-lattice sums printed in Godin 2012 below eq. (76), "correct to five
# decimal places" (full citation in square_array_series):
#   S2 = sum over (m, n) != (0, 0) of 1 / (m + i n)^4 = 3.15121
#   S4 = sum over (m, n) != (0, 0) of 1 / (m + i n)^8 = 4.25577
# Direct sums over |m|, |n| <= 1500 give 3.1512119 and 4.2557730, which agree.
SQUARE_LATTICE_S2 = 3.15121
SQUARE_LATTICE_S4 = 4.25577
SQUARE_ARRAY_SERIES_MAX_ORDER = 12


def _square_array_coefficients(a: float) -> list[float]:
    """Coefficients c_0 .. c_12 of k / k_matrix = sum c_n f^n, Godin 2012 eq. (76)."""
    s2, s4 = SQUARE_LATTICE_S2, SQUARE_LATTICE_S4
    p4 = math.pi**4
    p8 = math.pi**8
    return [
        1.0,
        2 * a,
        2 * a**2,
        2 * a**3,
        2 * a**4,
        2 * (a**5 + 3 * a**3 * s2**2 / p4),
        2 * (a**6 + 6 * a**4 * s2**2 / p4),
        2 * (a**7 + 9 * a**5 * s2**2 / p4),
        2 * (a**8 + 12 * a**6 * s2**2 / p4),
        2 * (a**9 + (9 * a**5 * s2**4 + 15 * p4 * a**7 * s2**2 + 7 * a**3 * s4**2) / p8),
        2 * (a**10 + (27 * a**6 * s2**4 + 18 * p4 * a**8 * s2**2 + 14 * a**4 * s4**2) / p8),
        2 * (a**11 + (54 * a**7 * s2**4 + 21 * p4 * a**9 * s2**2 + 21 * a**5 * s4**2) / p8),
        2 * (a**12 + (90 * a**8 * s2**4 + 24 * p4 * a**10 * s2**2 + 28 * a**6 * s4**2) / p8),
    ]


def square_array_series(
    fraction: float, k_matrix: float, k_cylinder: float, order: int = 12
) -> float:
    """In-plane effective conductivity of a square array of circular cylinders.

    Classical series in the cylinder area fraction f, truncated after the f^order
    term (error O(f^(order + 1))); the default and maximum order is 12, the last
    term printed in the source:

        k / k_matrix = 1 + 2 a f + 2 a^2 f^2 + 2 a^3 f^3 + 2 a^4 f^4
            + 2 (a^5 + 3 a^3 S2^2 / pi^4) f^5 + 2 (a^6 + 6 a^4 S2^2 / pi^4) f^6
            + 2 (a^7 + 9 a^5 S2^2 / pi^4) f^7 + 2 (a^8 + 12 a^6 S2^2 / pi^4) f^8
            + 2 (a^9 + (9 a^5 S2^4 + 15 pi^4 a^7 S2^2 + 7 a^3 S4^2) / pi^8) f^9
            + 2 (a^10 + (27 a^6 S2^4 + 18 pi^4 a^8 S2^2 + 14 a^4 S4^2) / pi^8) f^10
            + 2 (a^11 + (54 a^7 S2^4 + 21 pi^4 a^9 S2^2 + 21 a^5 S4^2) / pi^8) f^11
            + 2 (a^12 + (90 a^8 S2^4 + 24 pi^4 a^10 S2^2 + 28 a^6 S4^2) / pi^8) f^12

    with a = (k_cylinder - k_matrix) / (k_cylinder + k_matrix), f = pi r^2 / l^2
    for cylinders of radius r on a square lattice of period l, and the lattice
    sums S2 = 3.15121 and S4 = 4.25577. Through f^4 this equals the expansion of
    the 2D Hashin-Shtrikman lower bound k_matrix (1 + a f) / (1 - a f); the
    lattice term 6 a^3 S2^2 / pi^4 f^5 is the first difference.

    Where it can be trusted, from this project's measurements for copper in
    underfill (a = 0.9975), comparing order 12 with the solver refined to 640
    voxels per pitch: the two agree within 0.1 % up to f = 0.45 and within 0.2 %
    at f = 0.51; at f = 0.57 the solver is 0.7 % above the series and at
    f = 0.64 3.1 % above, still falling slowly with refinement, so the omitted
    terms matter there. The terms grow as the cylinders approach touching at
    f = pi / 4. Truncating early costs more: order 5 drops 0.05 % at f = 0.24,
    0.8 % at f = 0.385 and 4 % at f = 0.51, and above f = 0.236 the order-5 sum
    falls below the Hashin-Shtrikman lower bound, which the exact value cannot do.

    Source: Y. A. Godin 2012, "The effective conductivity of a periodic lattice of
    circular inclusions", J. Math. Phys. 53, 063703, doi:10.1063/1.4726213
    (journal reference confirmed on Crossref). Read in the arXiv version,
    https://arxiv.org/abs/1201.1419 (v2), section V.A "Square lattice": eq. (76)
    on PDF page 14, with a defined below eq. (21) and again below eq. (71), f
    defined on page 13 below Fig. 2, and S2 and S4 given below eq. (76). Godin
    cites Rayleigh 1892 (Phil. Mag. 34, 481) as the first treatment of the square
    array; that paper was not opened here. Peer-reviewed journal paper; equations
    read in the arXiv preprint.
    """
    if not 0 <= order <= SQUARE_ARRAY_SERIES_MAX_ORDER:
        raise ValueError(f"order must be in [0, {SQUARE_ARRAY_SERIES_MAX_ORDER}]")
    a = (k_cylinder - k_matrix) / (k_cylinder + k_matrix)
    c = _square_array_coefficients(a)
    return k_matrix * sum(c[n] * fraction**n for n in range(order + 1))


def effective_tensor_for(
    params: BumpLayerParams, n_per_pitch: int, k_bump: float, k_fill: float
) -> tuple[float, float, float]:
    """Voxelize a generated layer at ``n_per_pitch`` voxels per pitch and return kx, ky, kz."""
    labels = voxelize_bump_layer(
        params.pitch_um,
        params.diameter_um,
        params.height_um,
        params.rows,
        params.cols,
        n_per_pitch,
        sides=params.sides,
    )
    voxel_size = params.pitch_um / n_per_pitch
    return tuple(  # type: ignore[return-value]
        effective_conductivity(labels, {0: k_fill, 1: k_bump}, ax, voxel_size)
        for ax in range(3)
    )
