"""Steady heat conduction on a voxel grid: effective conductivity of a bump layer.

Finite volume, one unknown per voxel centre. Faces between voxels use the
harmonic mean of the two conductivities. The two faces normal to the chosen
axis are held at T = 1 and T = 0 (Dirichlet, half-cell conductance); the
other four faces are insulated.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from prochw.bumps import BumpLayerParams

DIRECT_MAX_UNKNOWNS = 40_000

# Material conductivities in W/(m K), defined here once and imported elsewhere;
# see docs/materials.md.
#
# Copper, 401 W/(m K): Engineering ToolBox, "Metals, Metallic Elements and Alloys:
# Thermal Conductivities", row "Copper, pure", at 0 C.
# Source type: reference website, not peer-reviewed.
# https://www.engineeringtoolbox.com/thermal-conductivity-metals-d_858.html
K_COPPER = 401.0
# Epoxy underfill, 0.5 W/(m K): illustrative, no source.
K_UNDERFILL = 0.5


def voxelize_bump_layer(
    pitch_um: float,
    diameter_um: float,
    height_um: float,
    rows: int,
    cols: int,
    n_per_pitch: int,
) -> np.ndarray:
    """Labels (x, y, z): 0 underfill, 1 bump. One full-height cylinder per cell."""
    h = pitch_um / n_per_pitch
    nz = max(1, int(round(height_um / h)))
    c = (np.arange(n_per_pitch) + 0.5) * h - pitch_um / 2  # voxel centres in a cell
    inside = (c[:, None] ** 2 + c[None, :] ** 2) <= (diameter_um / 2) ** 2
    plane = np.tile(inside, (cols, rows)).astype(np.int8)  # x spans cols, y spans rows
    return np.repeat(plane[:, :, None], nz, axis=2)


def effective_conductivity(
    labels: np.ndarray,
    k_by_label: Mapping[int, float],
    axis: int,
    voxel_size: float = 1.0,
) -> float:
    labels = np.asarray(labels)
    lut = np.zeros(int(labels.max()) + 1)
    for lab, kv in k_by_label.items():
        if lab < lut.size:
            lut[lab] = kv
    k = lut[labels].astype(float)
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
    q = float(np.sum(g_lo * (1.0 - T[i_lo])))
    length = shape[axis] * h
    area = n / shape[axis] * h * h
    return q * length / (area * 1.0)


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


# Lattice sum S2 = sum over (m, n) != (0, 0) of 1 / (m + i n)^4 for the square
# lattice, as printed in Godin 2012 below eq. (76): "3.15121, correct to five
# decimal places" (see square_array_series for the full citation). A direct sum
# over |m|, |n| <= 1500 gives 3.1512119, which agrees.
SQUARE_LATTICE_S2 = 3.15121


def square_array_series(fraction: float, k_matrix: float, k_cylinder: float) -> float:
    """In-plane effective conductivity of a square array of circular cylinders.

    Classical series in the cylinder area fraction f, truncated after the f^5
    term (error O(f^6)):

        k / k_matrix = 1 + 2 a f + 2 a^2 f^2 + 2 a^3 f^3 + 2 a^4 f^4
                       + 2 (a^5 + 3 a^3 S2^2 / pi^4) f^5

    with a = (k_cylinder - k_matrix) / (k_cylinder + k_matrix), f = pi r^2 / l^2
    for cylinders of radius r on a square lattice of period l, and the lattice sum
    S2 = 3.15121 (``SQUARE_LATTICE_S2``). Through f^4 this equals the expansion of
    the 2D Hashin-Shtrikman lower bound k_matrix (1 + a f) / (1 - a f); the
    lattice term 6 a^3 S2^2 / pi^4 f^5 is the first difference.

    Unreliable at high fraction: the higher-order terms grow as the cylinders
    approach touching at f = pi / 4. The paper prints terms through f^12; they are
    left out here. For copper in underfill (a close to 1) the omitted terms are
    about 0.05 % of the result at f = 0.24, 0.8 % at f = 0.385 and 4 % at
    f = 0.51, and above about f = 0.23 the truncated sum falls below the
    Hashin-Shtrikman lower bound, which the exact value cannot do.

    Source: Y. A. Godin 2012, "The effective conductivity of a periodic lattice of
    circular inclusions", J. Math. Phys. 53, 063703, doi:10.1063/1.4726213
    (journal reference confirmed on Crossref). Read in the arXiv version,
    https://arxiv.org/abs/1201.1419 (v2), section V.A "Square lattice": eq. (76)
    on PDF page 14, with a defined below eq. (21) and again below eq. (71), f
    defined on page 13 below Fig. 2, and S2 given below eq. (76). Peer-reviewed
    journal paper; equations read in the arXiv preprint.
    """
    a = (k_cylinder - k_matrix) / (k_cylinder + k_matrix)
    f = fraction
    s2 = SQUARE_LATTICE_S2
    return k_matrix * (
        1.0
        + 2 * a * f
        + 2 * a**2 * f**2
        + 2 * a**3 * f**3
        + 2 * a**4 * f**4
        + 2 * (a**5 + 3 * a**3 * s2**2 / math.pi**4) * f**5
    )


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
    )
    voxel_size = params.pitch_um / n_per_pitch
    return tuple(  # type: ignore[return-value]
        effective_conductivity(labels, {0: k_fill, 1: k_bump}, ax, voxel_size)
        for ax in range(3)
    )
