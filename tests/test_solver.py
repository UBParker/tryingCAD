import math

import numpy as np
import pytest

from prochw.solver import (
    effective_conductivity,
    effective_tensor,
    parallel_bound,
    series_bound,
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
