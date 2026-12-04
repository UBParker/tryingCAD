"""Corner coordinates of a pillar cross-section and the size for a target fraction."""

import math

import numpy as np
import pytest

from prochw.bumps import (
    BumpLayerParams,
    bump_volume_fraction,
    cross_section_vertices,
    diameter_for_fraction,
    in_cross_section,
)


@pytest.mark.parametrize("sides", [3, 4, 6, 8])
def test_vertices_are_corners_of_the_voxelizer_polygon(sides):
    d = 12.0
    v = cross_section_vertices(d, sides)
    assert v.shape == (sides, 2)
    angles = np.arctan2(v[:, 1], v[:, 0]) % (2 * math.pi)
    expected = (2 * np.arange(sides) + 1) * math.pi / sides
    np.testing.assert_allclose(np.sort(angles), expected, atol=1e-12)
    np.testing.assert_allclose(np.hypot(v[:, 0], v[:, 1]), d / 2, rtol=1e-12)
    # Just inside each corner is in the cross-section, just outside is not.
    assert in_cross_section(0.999 * v[:, 0], 0.999 * v[:, 1], d, sides).all()
    assert not in_cross_section(1.001 * v[:, 0], 1.001 * v[:, 1], d, sides).any()


def test_octagon_vertices_have_flats_along_x_and_y():
    v = cross_section_vertices(10.0, 8)
    flat = 10.0 * math.cos(math.pi / 8)
    assert v[:, 0].max() == pytest.approx(flat / 2)
    assert v[:, 1].max() == pytest.approx(flat / 2)


def test_circle_vertices_trace_the_circle():
    v = cross_section_vertices(8.0, None, n_circle=90)
    assert v.shape == (90, 2)
    np.testing.assert_allclose(np.hypot(v[:, 0], v[:, 1]), 4.0, rtol=1e-12)


@pytest.mark.parametrize("sides", [None, 4, 6, 8])
@pytest.mark.parametrize("fraction", [0.05, 0.25, 0.45])
def test_diameter_for_fraction_inverts_bump_volume_fraction(fraction, sides):
    pitch = 20.0
    d = diameter_for_fraction(fraction, pitch, sides)
    params = BumpLayerParams(pitch, d, pitch, 1, 1, sides=sides)
    assert bump_volume_fraction(params) == pytest.approx(fraction, rel=1e-12)
