"""Bumps as stacks of coaxial segments along z: pads, copper pillar, solder cap.

The two analytic estimates for heat along z used below, for any voxel labels:

insulated columns: every vertical voxel column conducts on its own, its voxels
in series; the columns add in parallel. Restricting the heat flow to vertical,
column-wise uniform currents is an admissible trial flow in Thomson's principle
(the true flow minimises dissipation for a fixed total current), so this is a
LOWER bound on kz. It is exact for the voxel network, not only for the
continuum: each column's series conductance equals the chain of harmonic-mean
face conductances the solver uses.

isothermal planes: every horizontal voxel layer is replaced by its in-plane
arithmetic mean and the layers add in series. A temperature that depends on z
only is an admissible trial field in Dirichlet's principle (the true field
minimises dissipation for fixed end temperatures), which gives an UPPER bound on
the voxel network with face conductance sum_columns 2 ka kb / (ka + kb) between
layers. That sum is at most the series combination of the two layer sums (a sum
of series combinations never exceeds the series combination of the sums), so
the planes estimate computed from layer means is larger still and is also an
upper bound.

So insulated_columns <= kz <= isothermal_planes, for any labels.
"""

import dataclasses
import math

import numpy as np
import pytest
from build123d import Vector

from prochw.bumps import (
    COPPER,
    MATERIAL_NAMES,
    SOLDER,
    UNDERFILL,
    BumpLayerParams,
    Segment,
    bump_segments,
    generate_bump_layer,
    sample_capped_params,
    sample_params,
)
from prochw.solver import (
    DEFAULT_K_BY_LABEL,
    K_COPPER,
    K_SOLDER,
    K_UNDERFILL,
    effective_conductivity,
    effective_tensor_for,
    insulated_columns_estimate,
    isothermal_planes_estimate,
    voxelize_bump_layer,
    voxelize_layer,
)


def _params(**overrides):
    base = dict(pitch_um=20.0, diameter_um=11.0, height_um=20.0, rows=1, cols=1)
    base.update(overrides)
    return BumpLayerParams(**base)


# Data model.


def test_labels_keep_their_meaning():
    assert (UNDERFILL, COPPER, SOLDER) == (0, 1, 2)
    assert MATERIAL_NAMES == {0: "underfill", 1: "copper", 2: "solder"}
    assert DEFAULT_K_BY_LABEL == {0: K_UNDERFILL, 1: K_COPPER, 2: K_SOLDER}


def test_default_is_one_full_height_copper_segment():
    p = _params(height_um=21.0)
    assert bump_segments(p) == (Segment(COPPER, 11.0, 0.0, 21.0),)


def test_full_stack_order_and_extent():
    p = _params(height_um=21.0, cap_height_um=4.0, pad_diameter_um=14.0, pad_thickness_um=2.0)
    assert bump_segments(p) == (
        Segment(COPPER, 14.0, 0.0, 2.0),
        Segment(COPPER, 11.0, 2.0, 15.0),
        Segment(SOLDER, 11.0, 15.0, 19.0),
        Segment(COPPER, 14.0, 19.0, 21.0),
    )


def test_pad_diameter_defaults_to_pillar_diameter():
    p = _params(pad_thickness_um=1.0)
    segs = bump_segments(p)
    assert [s.diameter_um for s in segs] == [11.0, 11.0, 11.0]


@pytest.mark.parametrize(
    "overrides",
    [
        dict(cap_height_um=-1.0),
        dict(pad_thickness_um=-0.5),
        dict(pad_thickness_um=1.0, pad_diameter_um=20.0),
        dict(pad_thickness_um=1.0, pad_diameter_um=0.0),
        dict(pad_diameter_um=14.0),  # a pad diameter with no pad thickness
        dict(cap_height_um=20.0),  # no room left for the pillar
        dict(cap_height_um=16.0, pad_thickness_um=2.0),
        dict(cap_height_um=float("nan")),
    ],
)
def test_invalid_stack_raises(overrides):
    with pytest.raises(ValueError):
        _params(**overrides)


# Sampling.


def test_sample_params_unchanged():
    # Values printed by sample_params at commit 4b080cb, before caps and pads.
    recorded = {
        0: (18.18, 9.58, 18.26, 4, 4),
        1: (17.56, 10.45, 17.81, 8, 8),
        2: (16.31, 8.64, 17.64, 6, 4),
        3: (15.43, 8.08, 16.66, 8, 6),
    }
    for seed, values in recorded.items():
        assert sample_params(seed) == BumpLayerParams(*values)
    for seed in range(20):
        p = sample_params(seed)
        assert (p.cap_height_um, p.pad_thickness_um, p.pad_diameter_um) == (0.0, 0.0, None)


@pytest.mark.parametrize("seed", range(12))
def test_sample_capped_params(seed):
    base, p = sample_params(seed), sample_capped_params(seed)
    assert p == sample_capped_params(seed)
    for name in ("pitch_um", "diameter_um", "height_um", "rows", "cols", "sides"):
        assert getattr(p, name) == getattr(base, name)
    assert 0.1 <= p.cap_height_um / p.height_um <= 0.4
    assert p.pad_diameter_um is not None
    assert p.diameter_um <= p.pad_diameter_um < p.pitch_um
    assert 1.0 <= p.pad_thickness_um <= 2.0


# CAD.

STACK = dict(height_um=21.0, cap_height_um=4.0, pad_diameter_um=14.0, pad_thickness_um=2.0)


@pytest.mark.parametrize("sides", [None, 8])
def test_cad_segments_volumes_and_labels(sides):
    p = _params(rows=2, cols=3, sides=sides, **STACK)
    layer = generate_bump_layer(p)
    n = p.rows * p.cols
    assert len(layer.bumps.solids()) == 4 * n
    assert set(layer.materials) == {"copper", "solder", "underfill"}
    for name, shape in layer.materials.items():
        assert shape.label == name

    def area(d):
        r = d / 2
        if sides is None:
            return math.pi * r**2
        return sides / 2 * r**2 * math.sin(2 * math.pi / sides)

    copper = n * (area(14.0) * 4.0 + area(11.0) * 13.0)
    solder = n * area(11.0) * 4.0
    block = n * p.pitch_um**2 * p.height_um
    assert layer.materials["copper"].volume == pytest.approx(copper, rel=1e-9)
    assert layer.materials["solder"].volume == pytest.approx(solder, rel=1e-9)
    total = sum(s.volume for s in layer.materials.values())
    assert total == pytest.approx(block, rel=1e-9)
    assert layer.underfill.volume == pytest.approx(block - copper - solder, rel=1e-9)


def test_default_cad_unchanged():
    p = _params(rows=2, cols=2, height_um=21.0)
    layer = generate_bump_layer(p)
    assert len(layer.bumps.solids()) == 4
    assert set(layer.materials) == {"copper", "underfill"}
    assert layer.materials["copper"].volume == pytest.approx(layer.bumps.volume, rel=1e-15)


# Voxels.


def test_voxel_labels_vary_along_z():
    p = _params(**STACK)  # 20 voxels per pitch: 1 um voxels, 21 layers
    labels = voxelize_layer(p, 20)
    assert labels.shape == (20, 20, 21)
    centre = labels[10, 10, :]
    assert list(centre) == [1, 1] + [1] * 13 + [2] * 4 + [1, 1]
    # Pad ring: inside the pad, outside the pillar (radius 6.5 um from the centre).
    ring = labels[3, 10, :]
    assert list(ring) == [1, 1] + [0] * 17 + [1, 1]


def test_voxelize_layer_default_equals_old_voxelizer():
    p = sample_params(0)
    for n in (8, 12):
        old = voxelize_bump_layer(p.pitch_um, p.diameter_um, p.height_um, p.rows, p.cols, n)
        new = voxelize_layer(p, n)
        assert new.dtype == old.dtype
        assert np.array_equal(new, old)


def test_segment_thinner_than_a_voxel_raises():
    p = _params(pad_thickness_um=0.3)  # 20 voxels per pitch gives 1 um voxels
    with pytest.raises(ValueError, match="voxel"):
        voxelize_layer(p, 20)
    voxelize_layer(p, 80)  # 0.25 um voxels resolve it


def test_voxel_fractions_match_cad_per_material():
    p = _params(**STACK)
    layer = generate_bump_layer(p)
    block = p.pitch_um**2 * p.height_um
    labels = voxelize_layer(p, 256)
    for lab, name in MATERIAL_NAMES.items():
        cad = layer.materials[name].volume / block
        vox = float(np.mean(labels == lab))
        assert vox == pytest.approx(cad, rel=0.01), name


@pytest.mark.parametrize("sides", [None, 6])
def test_voxel_labels_match_point_in_solid(sides):
    # Every voxel centre on a vertical slice near the bump axis is classified by
    # the voxelizer and by point-in-solid queries on the per-material CAD
    # solids; exactly one material must contain it and it must be the label.
    p = _params(sides=sides, **STACK)
    n = 32
    layer = generate_bump_layer(p)
    labels = voxelize_layer(p, n)
    h = p.pitch_um / n
    nz = labels.shape[2]
    j = n // 2 - 1
    y = (j + 0.5) * h
    solids = {name: shape.solids() for name, shape in layer.materials.items()}
    checked = 0
    for i in range(n):
        x = (i + 0.5) * h
        for k in range(nz):
            z = (k + 0.5) * p.height_um / nz
            inside = [
                name for name, ss in solids.items() if any(s.is_inside(Vector(x, y, z)) for s in ss)
            ]
            assert inside == [MATERIAL_NAMES[int(labels[i, j, k])]], (x, y, z)
            checked += 1
    assert checked == n * nz


# Physics: heat along z through pillar and cap of the same cross-section.


def kz_of(p, n):
    labels = voxelize_layer(p, n)
    return effective_conductivity(labels, DEFAULT_K_BY_LABEL, axis=2, voxel_size=p.pitch_um / n)


def closed_form_estimates(f, a_cu, a_s, k_cu, k_s, k_uf):
    columns = f / (a_cu / k_cu + a_s / k_s) + (1 - f) * k_uf
    planes = 1 / (a_cu / (f * k_cu + (1 - f) * k_uf) + a_s / (f * k_s + (1 - f) * k_uf))
    return columns, planes


@pytest.mark.parametrize("cap", [2.0, 5.0, 10.0])
def test_kz_between_columns_and_planes(cap):
    p = _params(cap_height_um=cap)
    n = 20
    labels = voxelize_layer(p, n)
    kz = kz_of(p, n)
    f = float(np.mean(labels[:, :, 0] == COPPER))
    a_s = float(np.mean(labels[10, 10, :] == SOLDER))
    columns, planes = closed_form_estimates(f, 1 - a_s, a_s, K_COPPER, K_SOLDER, K_UNDERFILL)
    assert insulated_columns_estimate(labels, DEFAULT_K_BY_LABEL) == pytest.approx(columns, rel=1e-12)
    assert isothermal_planes_estimate(labels, DEFAULT_K_BY_LABEL) == pytest.approx(planes, rel=1e-12)
    assert columns < kz < planes


def test_estimates_are_bounds_with_pads_and_contrast():
    # Wider pads make lateral spreading matter; the ordering must still hold.
    p = _params(height_um=21.0, cap_height_um=4.0, pad_diameter_um=17.0, pad_thickness_um=3.0)
    labels = voxelize_layer(p, 20)
    for k in (DEFAULT_K_BY_LABEL, {0: 1.0, 1: 100.0, 2: 3.0}):
        kz = effective_conductivity(labels, k, axis=2, voxel_size=1.0)
        lo = insulated_columns_estimate(labels, k)
        hi = isothermal_planes_estimate(labels, k)
        assert lo < kz < hi


def test_estimates_reduce_to_parallel_for_full_height_pillars():
    p = _params()
    labels = voxelize_layer(p, 20)
    kz = kz_of(p, 20)
    assert insulated_columns_estimate(labels, DEFAULT_K_BY_LABEL) == pytest.approx(kz, rel=1e-9)
    assert isothermal_planes_estimate(labels, DEFAULT_K_BY_LABEL) == pytest.approx(kz, rel=1e-9)


# Limits that must give today's result exactly.


def test_cap_zero_is_todays_result():
    p = sample_params(0)
    n = 8
    today = effective_tensor_for(p, n, K_COPPER, K_UNDERFILL)
    assert effective_tensor_for(dataclasses.replace(p, cap_height_um=0.0), n) == today


def test_cap_with_copper_conductivity_is_todays_result():
    p = _params(rows=2, cols=2, height_um=21.0)
    n = 10
    today = effective_tensor_for(p, n, K_COPPER, K_UNDERFILL)
    capped = dataclasses.replace(p, cap_height_um=5.0)
    k = {**DEFAULT_K_BY_LABEL, SOLDER: K_COPPER}
    assert effective_tensor_for(capped, n, k_by_label=k) == today


def test_copper_pads_of_pillar_diameter_are_todays_result():
    p = _params(rows=2, cols=2, height_um=21.0)
    n = 10
    today = effective_tensor_for(p, n, K_COPPER, K_UNDERFILL)
    padded = dataclasses.replace(p, pad_diameter_um=p.diameter_um, pad_thickness_um=2.0)
    assert np.array_equal(voxelize_layer(padded, n), voxelize_layer(p, n))
    assert effective_tensor_for(padded, n) == today


# Height now matters.


def test_kz_rises_with_height_at_fixed_cap_thickness():
    # Fixed diameter / pitch and a fixed 4 um solder cap: a taller layer is a
    # longer copper pillar on the same cap, so the copper share of the series
    # path grows and kz rises toward the full-height copper value.
    n = 20
    kz = [kz_of(_params(height_um=h, cap_height_um=4.0), n) for h in (12.0, 20.0, 30.0)]
    full = kz_of(_params(height_um=30.0), n)
    assert kz[0] < kz[1] < kz[2] < full
    assert kz[2] / kz[0] > 1.2


def test_kz_without_cap_does_not_depend_on_height():
    n = 20
    kz = [kz_of(_params(height_um=h), n) for h in (12.0, 20.0, 30.0)]
    assert kz[0] == pytest.approx(kz[1], rel=1e-9)
    assert kz[1] == pytest.approx(kz[2], rel=1e-9)


# In-plane.


@pytest.mark.parametrize("cap", [3.0, 10.0])
def test_kx_between_solder_and_copper_pillars(cap):
    # The effective conductivity is non-decreasing in every local conductivity
    # (Rayleigh monotonicity of the resistor network), and the capped pillar is
    # pointwise between an all-solder and an all-copper pillar of the same shape.
    p = _params(rows=2, cols=2, cap_height_um=cap)
    n = 10
    kx_cap, ky_cap, _ = effective_tensor_for(p, n)
    plain = dataclasses.replace(p, cap_height_um=0.0)
    kx_cu = effective_tensor_for(plain, n)[0]
    kx_sn = effective_tensor_for(plain, n, k_by_label={0: K_UNDERFILL, 1: K_SOLDER})[0]
    assert kx_sn < kx_cap < kx_cu
    assert kx_cap == pytest.approx(ky_cap, rel=1e-6)


def test_effective_tensor_for_default_mapping_handles_solder():
    p = sample_capped_params(0)
    kx, ky, kz = effective_tensor_for(p, 8)
    assert kx == pytest.approx(ky, rel=1e-6)
    assert K_UNDERFILL < kx < kz < K_COPPER
