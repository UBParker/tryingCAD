import math

import numpy as np
import pytest

from prochw.solver import (
    K_COPPER,
    K_UNDERFILL,
    effective_conductivity,
    effective_tensor,
    hashin_shtrikman_2d,
    parallel_bound,
    series_bound,
    square_array_series,
    voxelize_bump_layer,
)

K = {0: 0.5, 1: 400.0}


def rel(a, b):
    return abs(a - b) / abs(b)


def test_uniform_block():
    labels = np.zeros((5, 4, 3), dtype=int)
    kx, ky, kz = effective_tensor(labels, {0: 3.7})
    for k in (kx, ky, kz):
        assert rel(k, 3.7) < 1e-8


@pytest.mark.parametrize(
    "thicknesses, ks",
    [((3, 5), (1.0, 20.0)), ((2, 4, 3), (5.0, 0.3, 80.0))],
)
def test_stacked_slabs(thicknesses, ks):
    # Slabs stacked along z, boundaries on voxel faces.
    nz = sum(thicknesses)
    labels = np.zeros((4, 3, nz), dtype=int)
    z = 0
    for i, t in enumerate(thicknesses):
        labels[:, :, z : z + t] = i
        z += t
    kmap = dict(enumerate(ks))
    fractions = [t / nz for t in thicknesses]
    kx, ky, kz = effective_tensor(labels, kmap)
    assert rel(kz, series_bound(fractions, ks)) < 1e-6
    assert rel(kx, parallel_bound(fractions, ks)) < 1e-6
    assert rel(ky, parallel_bound(fractions, ks)) < 1e-6


def fractions_of(labels):
    f1 = labels.mean()
    return [1 - f1, f1], [K[0], K[1]]


def test_bump_layer_bounds_and_symmetry():
    labels = voxelize_bump_layer(20.0, 10.0, 20.0, 2, 2, 12)
    kx, ky, kz = effective_tensor(labels, K)
    f, ks = fractions_of(labels)
    lo, hi = series_bound(f, ks), parallel_bound(f, ks)
    for k in (kx, kz):
        assert lo <= k <= hi * (1 + 1e-9)
    assert kz > kx
    assert rel(kx, ky) < 1e-6


def test_through_layer_is_exactly_parallel():
    # Cylinders span the full height, so every voxel column along z holds a
    # single material. Each column then conducts independently with a linear
    # temperature profile, and k_z equals the arithmetic (parallel) mean of the
    # voxel volume fractions exactly. This is the exact through-layer check.
    labels = voxelize_bump_layer(20.0, 13.0, 15.0, 3, 2, 10)
    kz = effective_conductivity(labels, K, axis=2)
    f, ks = fractions_of(labels)
    assert rel(kz, parallel_bound(f, ks)) < 1e-6


def test_refinement_converges():
    ks_inplane = []
    for n in (8, 16, 32):
        labels = voxelize_bump_layer(20.0, 12.0, 20.0 / n, 1, 1, n)  # one voxel thick
        ks_inplane.append(effective_conductivity(labels, K, axis=0))
    d1 = abs(ks_inplane[1] - ks_inplane[0])
    d2 = abs(ks_inplane[2] - ks_inplane[1])
    assert d2 < d1


def test_volume_fraction_converges():
    p, d = 20.0, 11.0
    exact = math.pi * d**2 / (4 * p**2)
    errs = []
    for n in (8, 32, 128):
        labels = voxelize_bump_layer(p, d, p / n, 1, 1, n)
        errs.append(abs(labels.mean() - exact))
    assert errs[2] < errs[1] < errs[0]
    assert errs[2] < 0.01


# Hashin-Shtrikman bounds in two dimensions.

HS_FRACTIONS = np.linspace(0.0, 1.0, 41)
HS_PAIRS = [(1.0, 1.0001), (1.0, 2.0), (0.5, 5.0), (0.5, 401.0), (1.0, 1e4)]


@pytest.mark.parametrize("k_low, k_high", HS_PAIRS)
def test_hs_2d_limits_ordering_and_wiener(k_low, k_high):
    lo0, hi0 = hashin_shtrikman_2d(0.0, k_low, k_high)
    lo1, hi1 = hashin_shtrikman_2d(1.0, k_low, k_high)
    assert lo0 == pytest.approx(k_low, rel=1e-12)
    assert hi0 == pytest.approx(k_low, rel=1e-12)
    assert lo1 == pytest.approx(k_high, rel=1e-12)
    assert hi1 == pytest.approx(k_high, rel=1e-12)
    for f in HS_FRACTIONS:
        fr, ks = [1 - f, f], [k_low, k_high]
        lo, hi = hashin_shtrikman_2d(f, k_low, k_high)
        s, p = series_bound(fr, ks), parallel_bound(fr, ks)
        eps = 1e-12 * p
        assert s - eps <= lo <= hi + eps
        assert hi <= p + eps


def test_hs_2d_equal_conductivities():
    for f in HS_FRACTIONS:
        lo, hi = hashin_shtrikman_2d(f, 3.7, 3.7)
        assert lo == pytest.approx(3.7, rel=1e-14)
        assert hi == pytest.approx(3.7, rel=1e-14)


def test_hs_2d_hand_value():
    # f = 1/2, k = 1 and 3: <k> = 2, f1 f2 (k2 - k1)^2 = 1, so the lower bound
    # is 2 - 1/(2*1 + 2*0.5) = 5/3 and the upper is 2 - 1/(2*3 - 2*0.5) = 9/5.
    lo, hi = hashin_shtrikman_2d(0.5, 1.0, 3.0)
    assert lo == pytest.approx(5 / 3, rel=1e-14)
    assert hi == pytest.approx(9 / 5, rel=1e-14)


def test_hs_2d_rejects_bad_input():
    with pytest.raises(ValueError):
        hashin_shtrikman_2d(0.5, 2.0, 1.0)
    with pytest.raises(ValueError):
        hashin_shtrikman_2d(1.2, 1.0, 2.0)
    with pytest.raises(ValueError):
        hashin_shtrikman_2d(0.5, 0.0, 2.0)


# Solver against the bounds. The in-plane problem of full-height pillars is
# two-dimensional, and the square array has square symmetry, so its in-plane
# conductivity tensor is isotropic and the 2D Hashin-Shtrikman bounds apply.
#
# Discretisation error, measured by refining the circle: voxelizing the same
# cylinder at 40, 80, 160, 320 and 640 voxels per pitch and comparing with the
# square-array series to f^12 (Godin 2012) at each grid's own copper fraction.
# At 40 voxels per pitch the solver lies above the series by 0.02 to 0.8 % for
# copper fractions up to 0.45 (0.40 % at d/p = 0.5, 0.81 % at 0.7 and 0.75) and
# 1.0 % at f = 0.51. The excess falls toward 0 from above, though not at a
# clean first order (observed orders 0.46 to 1.27 per doubling over d/p 0.25
# to 0.75, docs/convergence.txt; d/p = 0.2 is not monotone, 1.0002 at 40 and
# 1.0005 at 80), and at 640 voxels per pitch it is within 0.1 % up to f = 0.45.
# Above about f = 0.5 the series' omitted terms dominate: at 640 voxels per
# pitch the solver is still 0.7 % above it at f = 0.57 and 3.1 % at 0.64. Subdividing each voxel of a fixed 40-per-pitch
# geometry instead (2x2 to 8x8 sub-voxels, same copper fraction) isolates the
# solver's own field error, which has the opposite sign: k_xy of that voxel
# geometry is underestimated by 0.30 % at d/p = 0.2 to 1.07 % at 0.7. The
# stair-stepped boundary adds more than that back, so the net error is upward.
N_PER_PITCH = 40
SWEEP_D_OVER_P = np.linspace(0.2, 0.9, 15)  # the points of scripts/sweep.py


def in_plane_and_fraction(d_over_p):
    p = 20.0
    labels = voxelize_bump_layer(p, d_over_p * p, 2 * p / N_PER_PITCH, 2, 2, N_PER_PITCH)
    k = effective_conductivity(labels, {0: K_UNDERFILL, 1: K_COPPER}, axis=0)
    return k, float(labels.mean())


@pytest.mark.parametrize("d_over_p", SWEEP_D_OVER_P)
def test_bump_layer_in_plane_within_hs_2d(d_over_p):
    # The bounds constrain the exact continuum conductivity of the voxel
    # geometry, not the finite-volume answer, which may fall below the lower
    # bound by its field discretisation error. Solving every distinct circle
    # mask with diameter below the pitch, the smallest k_xy / lower is 0.99960
    # at 40 voxels per pitch (a 2x2-voxel pillar), 0.99354 at 10 and 0.99551 at
    # 12 (see test_known_case_below_hs_lower_bound). So allow 0.1 % below. Over
    # the sweep points themselves the smallest ratio is 1.0002 (d/p = 0.2).
    k, f = in_plane_and_fraction(d_over_p)
    lo, hi = hashin_shtrikman_2d(f, K_UNDERFILL, K_COPPER)
    assert k >= lo * (1 - 1e-3)
    assert k <= hi


def test_known_case_below_hs_lower_bound():
    # A documented below-bound result, not a bug to fix: at 10 voxels per pitch
    # and d/p = 0.15 the pillar is a 2x2-voxel square (f = 0.04) and the solver
    # gives 0.99354 of the lower bound. A square pillar on a square lattice has
    # an isotropic in-plane tensor, so the exact answer for this geometry lies
    # at or above the bound; the shortfall is the field discretisation error of
    # a pillar two voxels wide.
    p, n = 20.0, 10
    labels = voxelize_bump_layer(p, 0.15 * p, p / n, 1, 1, n)
    assert int(labels.sum()) == 4
    f = float(labels.mean())
    k = effective_conductivity(labels, {0: K_UNDERFILL, 1: K_COPPER}, axis=0, voxel_size=p / n)
    lo, _ = hashin_shtrikman_2d(f, K_UNDERFILL, K_COPPER)
    assert k / lo == pytest.approx(0.99354, abs=1e-5)
    assert k < lo


@pytest.mark.parametrize("d_over_p", [0.2, 0.3])
def test_bump_layer_in_plane_near_hs_lower_at_low_fraction(d_over_p):
    # Dilute circular inclusions: the 2D lower bound is exact to first order in
    # the fraction, so the solver should sit within a few percent of it.
    k, f = in_plane_and_fraction(d_over_p)
    lo, _ = hashin_shtrikman_2d(f, K_UNDERFILL, K_COPPER)
    assert abs(k / lo - 1) < 0.03


# Square-array series (Godin 2012, eq. (76)), printed through f^12.


def test_square_array_series_at_zero_fraction():
    for k_m, k_c in [(K_UNDERFILL, K_COPPER), (1.0, 3.0), (2.0, 0.5)]:
        assert square_array_series(0.0, k_m, k_c) == pytest.approx(k_m, rel=1e-15)


def test_square_array_series_equal_conductivities():
    # a = 0, so every term after the 1 vanishes.
    for f in (0.0, 0.1, 0.3, 0.5, 0.7):
        assert square_array_series(f, 3.7, 3.7) == pytest.approx(3.7, rel=1e-15)


@pytest.mark.parametrize(
    "k_m, k_c, f", [(K_UNDERFILL, K_COPPER, 0.01), (1.0, 3.0, 0.02), (1.0, 3.0, 0.01)]
)
def test_square_array_series_matches_hs_lower_through_f4(k_m, k_c, f):
    # The 2D lower bound for circular inclusions is k_m (1 + a f) / (1 - a f)
    # = k_m (1 + 2 a f + 2 a^2 f^2 + ...), which shares the series' terms through
    # f^4. So series - lower = k_m [6 a^3 S2^2 / pi^4 f^5 - 2 a^6 f^6 / (1 - a f)],
    # and halving f divides the difference by 32 (1 - r f) / (1 - r f / 2) with
    # r = a^3 pi^4 / (3 S2^2), about 3.3 for copper in underfill. At f = 0.01
    # that ratio is about 31.5, 1.6 % below 32; the 3 % tolerance covers this
    # next-order correction with margin and fails if the f^5 coefficient or any
    # lower-order term is wrong (an error in the f^4 term would give a ratio of 16).
    def diff(x):
        return square_array_series(x, k_m, k_c, order=5) - hashin_shtrikman_2d(x, k_m, k_c)[0]

    ratio = diff(f) / diff(f / 2)
    assert abs(ratio / 32 - 1) < 0.03
    assert diff(f) > 0


def test_square_array_series_order_limits():
    with pytest.raises(ValueError):
        square_array_series(0.1, 1.0, 3.0, order=13)
    with pytest.raises(ValueError):
        square_array_series(0.1, 1.0, 3.0, order=-1)
    # Adding the f^6 to f^12 terms changes a dilute result by O(f^6) only: the
    # f^6 coefficient 2 (a^6 + 6 a^4 S2^2 / pi^4) is about 3.2 for copper in
    # underfill, and the f^7 to f^12 terms are smaller by a factor near f.
    lo5 = square_array_series(0.01, K_UNDERFILL, K_COPPER, order=5)
    lo12 = square_array_series(0.01, K_UNDERFILL, K_COPPER)
    assert 0 < lo12 - lo5 < 4 * K_UNDERFILL * 0.01**6


def single_cell_in_plane(d_over_p, n):
    p = 20.0
    labels = voxelize_bump_layer(p, d_over_p * p, p / n, 1, 1, n)  # one voxel layer
    k = effective_conductivity(labels, {0: K_UNDERFILL, 1: K_COPPER}, axis=0)
    return k, float(labels.mean())


def test_solver_converges_to_square_array_series():
    # One cell is enough: the cell faces are symmetry planes of the square array,
    # so insulated sides and fixed-temperature ends give the periodic answer.
    # Measured ratios at d/p = 0.5: 1.0040, 1.0021, 1.0011.
    ratios = []
    for n in (40, 80, 160):
        k, f = single_cell_in_plane(0.5, n)
        ratios.append(k / square_array_series(f, K_UNDERFILL, K_COPPER))
    assert ratios[0] > ratios[1] > ratios[2] >= 1.0
    assert ratios[2] - 1 < 0.0025


@pytest.mark.parametrize("d_over_p", [r for r in SWEEP_D_OVER_P if r <= 0.75])
def test_solver_agrees_with_square_array_series(d_over_p):
    # Sweep points with copper fraction at most 0.45 (d/p up to 0.75). From the
    # refinement measurements above, the solver at 40 voxels per pitch lies
    # 0.02 to 0.81 % above the series here, and the series to f^12 agrees with
    # the 640-per-pitch solver to 0.1 %. So allow up to 1.0 % above and at most
    # 0.1 % below (the series' own measured uncertainty, since the grid error is
    # upward).
    k, f = in_plane_and_fraction(d_over_p)
    assert f <= 0.45
    ratio = k / square_array_series(f, K_UNDERFILL, K_COPPER)
    assert 1 - 0.001 <= ratio <= 1 + 0.010


# Conductivity map validation.


def two_label_block():
    labels = np.zeros((4, 4, 3), dtype=int)
    labels[1:3, 1:3, :] = 1
    return labels


def test_label_missing_from_conductivity_map_raises():
    with pytest.raises(ValueError, match=r"\b1\b"):
        effective_conductivity(two_label_block(), {0: 0.5}, axis=0)
    labels = two_label_block()
    labels[0, 0, 0] = 7
    with pytest.raises(ValueError, match=r"\[1, 7\]"):
        effective_tensor(labels, {0: 0.5})


@pytest.mark.parametrize("bad", [0.0, -1.0, math.inf, math.nan])
def test_non_positive_or_non_finite_conductivity_raises(bad):
    with pytest.raises(ValueError, match="conductivity"):
        effective_conductivity(two_label_block(), {0: 0.5, 1: bad}, axis=0)


def test_unused_labels_in_map_are_allowed():
    k = effective_conductivity(np.zeros((3, 3, 3), dtype=int), {0: 2.0, 1: 400.0}, axis=0)
    assert rel(k, 2.0) < 1e-8
