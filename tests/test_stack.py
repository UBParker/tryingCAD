"""Bump layer between two silicon slabs: resolved stack against homogenized layer.

The stack along z is silicon (thickness t), bump layer (height H), silicon
(thickness t), one pitch cell with insulated sides, T = 1 on the bottom silicon
face and T = 0 on the top one. ``r_resolved`` solves it with the pillar
geometry; ``r_homogenized`` is 2 t / k_si + H / kz_layer with kz_layer the
layer's own isothermal-face conductivity (the parallel mean of the voxel
fractions). Resistances per unit area are in mm^2 K / W when lengths are in
micrometres and conductivities in W/(m K).
"""

import itertools

import numpy as np
import pytest

from prochw.solver import (
    K_COPPER,
    K_UNDERFILL,
    effective_conductivity,
    parallel_bound,
    voxelize_bump_layer,
)
from prochw.stack import K_SILICON, SILICON, stack_field, stack_labels, stack_resistance

PITCH = 20.0


def test_silicon_constant_is_room_temperature_value():
    # Kremer et al. 2004 fit, 1 / k = 1.60e-5 T + 2.37e-8 T^2 (m K / W), at 300 K.
    t = 300.0
    assert K_SILICON == pytest.approx(1.0 / (1.60e-5 * t + 2.37e-8 * t * t), abs=0.5)


def test_labels_are_silicon_layer_silicon():
    labels = stack_labels(PITCH, 11.0, 20.0, 5.0, 8, use_symmetry=False)
    h = PITCH / 8
    n_si, n_layer = round(5.0 / h), round(20.0 / h)
    assert labels.shape == (8, 8, 2 * n_si + n_layer)
    assert np.all(labels[:, :, :n_si] == SILICON)
    assert np.all(labels[:, :, -n_si:] == SILICON)
    assert set(np.unique(labels[:, :, n_si:-n_si])) == {0, 1}


def test_thickness_off_the_grid_is_rejected():
    with pytest.raises(ValueError):
        stack_resistance(PITCH, 11.0, 20.0, 3.3, 8)
    with pytest.raises(ValueError):
        stack_resistance(PITCH, 11.0, 19.0, 5.0, 8)


@pytest.mark.parametrize("sides", [None, 8])
def test_quarter_cell_equals_full_cell(sides):
    full = stack_resistance(PITCH, 11.0, 20.0, 10.0, 16, sides=sides, use_symmetry=False)
    quarter = stack_resistance(PITCH, 11.0, 20.0, 10.0, 16, sides=sides, use_symmetry=True)
    assert quarter.r_resolved == pytest.approx(full.r_resolved, rel=1e-10)
    assert quarter.kz_layer == pytest.approx(full.kz_layer, rel=1e-12)


@pytest.mark.parametrize("k_same", [K_UNDERFILL, 3.0, K_COPPER])
def test_equal_pillar_and_fill_give_series_formula(k_same):
    # A uniform layer between two slabs: three slabs in series, exact.
    t, height = 10.0, 20.0
    res = stack_resistance(
        PITCH, 11.0, height, t, 16, k_pillar=k_same, k_fill=k_same, k_silicon=K_SILICON
    )
    expected = 2 * t / K_SILICON + height / k_same
    assert res.r_resolved == pytest.approx(expected, rel=1e-10)
    assert res.r_homogenized == pytest.approx(expected, rel=1e-12)
    assert res.ratio == pytest.approx(1.0, abs=1e-10)


@pytest.mark.parametrize("sides", [None, 8])
def test_zero_silicon_reduces_to_layer_result(sides):
    height, n = 20.0, 16
    res = stack_resistance(PITCH, 11.0, height, 0.0, n, sides=sides)
    layer = voxelize_bump_layer(PITCH, 11.0, height, 1, 1, n, sides=sides)
    kz = effective_conductivity(layer, {0: K_UNDERFILL, 1: K_COPPER}, 2, PITCH / n)
    assert res.kz_layer == pytest.approx(kz, rel=1e-12)
    assert res.r_resolved == pytest.approx(height / kz, rel=1e-10)
    assert res.k_implied == pytest.approx(kz, rel=1e-10)
    assert res.ratio == pytest.approx(1.0, abs=1e-10)


def test_layer_kz_is_parallel_mean_of_voxel_fraction():
    res = stack_resistance(PITCH, 11.0, 20.0, 10.0, 16)
    f = res.copper_fraction
    assert res.kz_layer == pytest.approx(
        parallel_bound([1 - f, f], [K_UNDERFILL, K_COPPER]), rel=1e-9
    )


def test_derived_quantities_follow_their_definitions():
    t, height = 10.0, 20.0
    res = stack_resistance(PITCH, 11.0, height, t, 16)
    r_si = 2 * t / K_SILICON
    assert res.r_homogenized == pytest.approx(r_si + height / res.kz_layer, rel=1e-14)
    assert res.ratio == pytest.approx(res.r_resolved / res.r_homogenized, rel=1e-14)
    assert res.k_implied == pytest.approx(height / (res.r_resolved - r_si), rel=1e-14)
    assert res.r_excess == pytest.approx(res.r_resolved - res.r_homogenized, rel=1e-12)


def test_large_silicon_conductivity_approaches_homogenized():
    # As k_si grows the silicon faces of the layer become isothermal, which is
    # exactly the homogenized model's assumption, so the excess resistance
    # vanishes. It falls as 1 / k_si (r_excess * k_si is 15.6, 16.4, 16.6, 16.6,
    # 16.6 um at k_si = 1e2 .. 1e6 W/(m K) on this grid), and at k_si = 1e6 the
    # ratio is within 1e-4 of one (measured 1 + 7.9e-5).
    excess = []
    for k_si in (1e2, 1e3, 1e4, 1e5, 1e6):
        res = stack_resistance(PITCH, 11.0, 20.0, 10.0, 16, k_silicon=k_si)
        excess.append(res.r_excess)
    assert all(a > b > 0 for a, b in itertools.pairwise(excess))
    assert res.ratio - 1.0 < 1e-4
    # Roughly 1 / k_si once k_si is well above the copper conductivity.
    assert excess[3] * 1e5 == pytest.approx(excess[4] * 1e6, rel=0.05)


@pytest.mark.parametrize(
    "diameter, height, t, sides, k_pillar",
    [
        (4.0, 20.0, 10.0, None, K_COPPER),
        (11.0, 20.0, 10.0, None, K_COPPER),
        (18.0, 20.0, 10.0, None, K_COPPER),
        (11.0, 5.0, 20.0, None, K_COPPER),
        (11.0, 40.0, 2.5, 8, K_COPPER),
        (16.0, 10.0, 40.0, 8, K_COPPER),
        # A pillar less conductive than the fill: the inequality still holds.
        (11.0, 20.0, 10.0, None, 0.05),
    ],
)
def test_resolved_resistance_is_never_below_homogenized(diameter, height, t, sides, k_pillar):
    # Thomson's (Dirichlet's) principle: the steady field minimises the
    # dissipation sum g (T_i - T_j)^2 at fixed boundary temperatures, and the
    # minimum is the conductance. Forcing each layer/silicon interface plane to
    # one temperature only shrinks the set of admissible fields, so it can only
    # raise the conductance. With the interfaces forced isothermal the three
    # slabs decouple and the conductance is exactly the homogenized series
    # value. Hence r_resolved >= r_homogenized for any positive conductivities,
    # in the continuum and in this finite-volume discretisation (see the
    # docstring of prochw.stack.stack_resistance).
    res = stack_resistance(PITCH, diameter, height, t, 16, sides=sides, k_pillar=k_pillar)
    assert res.r_resolved >= res.r_homogenized * (1 - 1e-12)
    assert res.ratio >= 1 - 1e-12


def test_field_matches_resistance_and_conserves_flux():
    labels, field = stack_field(PITCH, 11.0, 20.0, 10.0, 16)
    h = PITCH / 16
    assert labels.shape == (16, 16, 32)  # 8 + 16 + 8 voxels of 1.25 um
    res = stack_resistance(PITCH, 11.0, 20.0, 10.0, 16)
    length = labels.shape[2] * h
    assert length / field.conductivity == pytest.approx(res.r_resolved, rel=1e-9)
    totals = field.flux[2].sum(axis=(0, 1))
    np.testing.assert_allclose(totals, totals[0], rtol=1e-8)


def test_grid_refinement_of_implied_conductivity():
    # d/p = 0.55, H = p, t = p. The ratio k_implied / kz_layer removes most of
    # the jitter of the voxel copper fraction. Measured: 0.662, 0.679, 0.684 at
    # 20, 40, 80 voxels per pitch; the change shrinks by more than 3x per doubling.
    ratios = []
    for n in (20, 40, 80):
        res = stack_resistance(PITCH, 0.55 * PITCH, PITCH, PITCH, n)
        ratios.append(res.k_implied / res.kz_layer)
    d1, d2 = abs(ratios[1] - ratios[0]), abs(ratios[2] - ratios[1])
    assert d2 < d1 / 2
    assert d2 < 0.01
