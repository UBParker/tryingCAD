"""Tests that join the CAD generator and the voxel solver."""

import pytest

from prochw.bumps import bump_volume_fraction, generate_bump_layer, sample_params
from prochw.solver import (
    effective_tensor_for,
    parallel_bound,
    series_bound,
    voxelize_bump_layer,
)

K_BUMP, K_FILL = 400.0, 0.5


def test_effective_tensor_for_sampled_layer():
    p = sample_params(0)
    n = 8
    kx, ky, kz = effective_tensor_for(p, n, K_BUMP, K_FILL)
    labels = voxelize_bump_layer(p.pitch_um, p.diameter_um, p.height_um, p.rows, p.cols, n)
    f = float(labels.mean())
    fractions, ks = [1 - f, f], [K_FILL, K_BUMP]
    lo, hi = series_bound(fractions, ks), parallel_bound(fractions, ks)
    assert kz == pytest.approx(hi, rel=1e-6)
    assert kx == pytest.approx(ky, rel=1e-6)
    for k in (kx, ky):
        assert lo < k < hi


def test_voxel_fraction_matches_cad():
    p = sample_params(0)
    layer = generate_bump_layer(p)
    patch = p.rows * p.cols * p.pitch_um**2 * p.height_um
    cad_fraction = layer.bumps.volume / patch
    assert cad_fraction == pytest.approx(bump_volume_fraction(p), rel=5e-3)
    # The voxel grid is z-invariant, so one voxel layer has the same bump
    # fraction as the full height and keeps the test fast.
    n = 256
    labels = voxelize_bump_layer(p.pitch_um, p.diameter_um, p.pitch_um / n, p.rows, p.cols, n)
    assert float(labels.mean()) == pytest.approx(cad_fraction, rel=0.01)
