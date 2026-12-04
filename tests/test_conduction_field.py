"""Temperature and heat-flux field from the steady conduction solver.

``conduction_field`` solves the same system as ``effective_conductivity`` and
returns the field: T = 1 on the low face of the drive axis, T = 0 on the high
face, the other faces insulated.
"""

import numpy as np
import pytest

from prochw.solver import (
    K_COPPER,
    K_UNDERFILL,
    conduction_field,
    effective_conductivity,
    voxelize_bump_layer,
)

K = {0: K_UNDERFILL, 1: K_COPPER}


def _along(axis, values, shape):
    """Broadcast a 1D profile along ``axis`` to ``shape``."""
    view = [1, 1, 1]
    view[axis] = -1
    return np.broadcast_to(np.asarray(values).reshape(view), shape)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_uniform_block_is_linear_between_boundary_temperatures(axis):
    shape = (6, 5, 4)
    h, k = 0.5, 3.7
    field = conduction_field(np.zeros(shape, dtype=int), {0: k}, axis, voxel_size=h)
    n = shape[axis]
    centres = (np.arange(n) + 0.5) * h
    expected = 1.0 - centres / (n * h)
    assert field.temperature.shape == shape
    np.testing.assert_allclose(field.temperature, _along(axis, expected, shape), atol=1e-12)
    # Uniform flux k * dT / L along the axis, none across it.
    for d in range(3):
        face_shape = list(shape)
        face_shape[d] += 1
        assert field.flux[d].shape == tuple(face_shape)
        want = k / (n * h) if d == axis else 0.0
        np.testing.assert_allclose(field.flux[d], want, atol=1e-12)


@pytest.mark.parametrize(
    "thicknesses, ks",
    [((3, 5), (1.0, 20.0)), ((2, 4, 3), (5.0, 0.3, 80.0))],
)
def test_stacked_slabs_match_piecewise_linear_profile(thicknesses, ks):
    # Slabs stacked along z, driven along z: the flux q = dT / sum(t_i / k_i) is
    # the same in every slab and T falls by q t_i / k_i across slab i, linearly.
    h = 0.25
    nz = sum(thicknesses)
    labels = np.zeros((3, 4, nz), dtype=int)
    k_of_z = np.empty(nz)
    z = 0
    for i, (t, kv) in enumerate(zip(thicknesses, ks)):
        labels[:, :, z : z + t] = i
        k_of_z[z : z + t] = kv
        z += t
    field = conduction_field(labels, dict(enumerate(ks)), axis=2, voxel_size=h)
    q = 1.0 / sum(t * h / kv for t, kv in zip(thicknesses, ks))
    # T at voxel centre j: 1 minus the resistance from z = 0 to the centre, times q.
    face_resistance = np.concatenate([[0.0], np.cumsum(h / k_of_z)])
    centre_resistance = face_resistance[:-1] + 0.5 * h / k_of_z
    expected = 1.0 - q * centre_resistance
    np.testing.assert_allclose(
        field.temperature, _along(2, expected, labels.shape), rtol=1e-10, atol=1e-12
    )
    np.testing.assert_allclose(field.flux[2], q, rtol=1e-10)
    np.testing.assert_allclose(field.flux[0], 0.0, atol=1e-12)
    np.testing.assert_allclose(field.flux[1], 0.0, atol=1e-12)


def _octagon_layer():
    return voxelize_bump_layer(20.0, 12.0, 10.0, 2, 3, 12, sides=8)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_conductivity_from_flux_equals_effective_conductivity(axis):
    labels = _octagon_layer()
    h = 20.0 / 12
    field = conduction_field(labels, K, axis, voxel_size=h)
    length = labels.shape[axis] * h
    # Mean flux density through the hot face, times length over the unit drop.
    k_from_flux = float(np.take(field.flux[axis], 0, axis=axis).mean()) * length
    expected = effective_conductivity(labels, K, axis, voxel_size=h)
    assert k_from_flux == pytest.approx(expected, rel=1e-9)
    assert field.conductivity == expected


@pytest.mark.parametrize("axis", [0, 2])
def test_flux_is_conserved_through_every_cross_section(axis):
    labels = _octagon_layer()
    field = conduction_field(labels, K, axis, voxel_size=1.0)
    totals = field.flux[axis].sum(axis=tuple(d for d in range(3) if d != axis))
    np.testing.assert_allclose(totals, totals[0], rtol=1e-8)
    # No heat leaves through the insulated faces.
    for d in range(3):
        if d != axis:
            np.testing.assert_allclose(np.take(field.flux[d], [0, -1], axis=d), 0.0, atol=0)
