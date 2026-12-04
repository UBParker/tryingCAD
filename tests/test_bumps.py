import math

import numpy as np
import pytest

from prochw.bumps import (
    DIAMETER_TO_PITCH_RANGE,
    HEIGHT_TO_PITCH_RANGE,
    PITCH_RANGE_UM,
    BumpLayerParams,
    bump_centres,
    bump_volume_fraction,
    generate_bump_layer,
    sample_params,
)


def _params(**overrides):
    base = dict(pitch_um=20.0, diameter_um=11.0, height_um=21.0, rows=4, cols=6)
    base.update(overrides)
    return BumpLayerParams(**base)


def test_bump_count_is_rows_times_cols():
    p = _params(rows=3, cols=5)
    layer = generate_bump_layer(p)
    assert len(layer.bumps.solids()) == 15


def test_closed_form_volume_fraction():
    p = _params()
    assert bump_volume_fraction(p) == pytest.approx(math.pi * 11.0**2 / 4 / 20.0**2)


def test_cad_volumes_match_closed_form():
    p = _params()
    layer = generate_bump_layer(p)
    patch = p.rows * p.cols * p.pitch_um**2 * p.height_um
    assert layer.bumps.volume == pytest.approx(bump_volume_fraction(p) * patch, rel=5e-3)
    assert layer.bumps.volume + layer.underfill.volume == pytest.approx(patch, rel=1e-6)


@pytest.mark.parametrize("seed", [0, 7])
def test_sampled_layer_volume_matches_closed_form(seed):
    p = sample_params(seed)
    layer = generate_bump_layer(p)
    patch = p.rows * p.cols * p.pitch_um**2 * p.height_um
    assert layer.bumps.volume / patch == pytest.approx(bump_volume_fraction(p), rel=5e-3)


def test_same_seed_same_part():
    a, b = sample_params(3), sample_params(3)
    assert a == b
    la, lb = generate_bump_layer(a), generate_bump_layer(b)
    assert la.bumps.volume == lb.bumps.volume
    assert la.underfill.volume == lb.underfill.volume


def test_different_seeds_differ():
    assert sample_params(1) != sample_params(2)


@pytest.mark.parametrize(
    "overrides",
    [
        dict(pitch_um=0.0),
        dict(pitch_um=-5.0),
        dict(diameter_um=0.0),
        dict(height_um=0.0),
        dict(height_um=-1.0),
        dict(diameter_um=20.0),
        dict(diameter_um=25.0),
        dict(rows=0),
        dict(cols=0),
        dict(rows=4.0),
        dict(cols=6.0),
        dict(rows=True),
        dict(cols=2.5),
        dict(pitch_um=math.inf),
        dict(pitch_um=math.inf, diameter_um=math.inf),
        dict(pitch_um=math.nan),
        dict(diameter_um=math.nan),
        dict(height_um=math.inf),
        dict(height_um=math.nan),
    ],
)
def test_invalid_params_raise(overrides):
    with pytest.raises(ValueError):
        _params(**overrides)


def test_numpy_integer_rows_and_cols_accepted():
    p = _params(rows=np.int64(3), cols=np.int32(2))
    assert len(bump_centres(p)) == 6


@pytest.mark.parametrize("seed", [547, 1445, 1846, 1892, *range(12)])
def test_sampled_values_stay_inside_cited_ranges(seed):
    # Rounding to 0.01 um alone put 181 of the first 100000 seeds just outside
    # the cited ranges (diameter / pitch 0.49967 to 0.60039, height / pitch up
    # to 1.10050): seed 547 by height, 1445, 1846 and 1892 by diameter. Seeds 0
    # to 11, used for the images, were inside and are unchanged.
    p = sample_params(seed)
    assert PITCH_RANGE_UM[0] <= p.pitch_um <= PITCH_RANGE_UM[1]
    lo, hi = DIAMETER_TO_PITCH_RANGE
    assert lo <= p.diameter_um / p.pitch_um <= hi
    lo, hi = HEIGHT_TO_PITCH_RANGE
    assert lo <= p.height_um / p.pitch_um <= hi
