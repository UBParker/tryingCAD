"""2D drawing helpers in prochw.render: pillar chords and outlines."""

import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from prochw.bumps import BumpLayerParams, in_cross_section  # noqa: E402
from prochw.render import chord_half_width, draw_outlines  # noqa: E402


def test_octagon_chord_through_centre_is_half_the_flat_to_flat_width():
    assert chord_half_width(12.0, 8, 0.0) == pytest.approx(6.0 * math.cos(math.pi / 8))


def test_circle_chord():
    assert chord_half_width(10.0, None, 3.0) == pytest.approx(4.0)


@pytest.mark.parametrize("sides", [None, 6, 8])
def test_chord_misses_outside_and_matches_point_test(sides):
    d = 12.0
    assert chord_half_width(d, sides, 6.5) == 0.0
    for dy in np.linspace(-5.0, 5.0, 11):
        w = chord_half_width(d, sides, dy)
        assert in_cross_section(np.array(0.999 * w), np.array(dy), d, sides)
        assert not in_cross_section(np.array(1.001 * w + 1e-9), np.array(dy), d, sides)


def test_draw_outlines_one_patch_per_pillar():
    params = BumpLayerParams(20.0, 12.0, 20.0, rows=2, cols=3, sides=8)
    fig, ax = plt.subplots()
    patches = draw_outlines(ax, params)
    assert len(patches) == 6
    corners = patches[0].get_xy()[:-1]  # closed polygon repeats the first corner
    assert corners.shape == (8, 2)
    np.testing.assert_allclose(corners.mean(axis=0), (10.0, 10.0), atol=1e-12)
    plt.close(fig)
