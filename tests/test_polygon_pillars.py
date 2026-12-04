"""Pillars with a regular-polygon cross-section (``sides``), octagon first.

Geometry derived here, not taken from a source: a regular n-gon with
circumradius R splits into n isosceles triangles with apex angle 2 pi / n at the
centre, each of area (1/2) R^2 sin(2 pi / n), so the polygon has area
(n / 2) R^2 sin(2 pi / n). Its apothem (centre to the middle of a side) is
R cos(pi / n). For n = 8 the area is 2 sqrt(2) R^2 and the flat-to-flat width is
2 R cos(pi / 8) = D cos(pi / 8) with D = 2 R.
"""

import dataclasses
import math

import numpy as np
import pytest
from build123d import Cylinder, Pos, Vector

from prochw.bumps import (
    BumpLayerParams,
    bump_centres,
    bump_volume_fraction,
    generate_bump_layer,
    sample_params,
)
from prochw.solver import (
    K_COPPER,
    K_UNDERFILL,
    effective_conductivity,
    effective_tensor_for,
    hashin_shtrikman_2d,
    parallel_bound,
    voxelize_bump_layer,
)


def _params(**overrides):
    base = dict(pitch_um=20.0, diameter_um=11.0, height_um=21.0, rows=2, cols=3, sides=8)
    base.update(overrides)
    return BumpLayerParams(**base)


def polygon_area(diameter, sides):
    r = diameter / 2
    return sides / 2 * r**2 * math.sin(2 * math.pi / sides)


# Validation and the unchanged circular default.


@pytest.mark.parametrize("sides", [2, 0, -8, 2.5, 8.0, True])
def test_invalid_sides_raise(sides):
    with pytest.raises(ValueError):
        _params(sides=sides)


@pytest.mark.parametrize("sides", [3, 4, 8, 12, np.int64(8)])
def test_valid_sides_accepted(sides):
    assert _params(sides=sides).sides == sides


def test_default_is_circle():
    p = BumpLayerParams(20.0, 11.0, 21.0, 2, 3)
    assert p.sides is None
    for seed in range(5):
        assert sample_params(seed).sides is None


def test_circle_results_unchanged():
    p = _params(sides=None)
    assert bump_volume_fraction(p) == math.pi * 11.0**2 / 4 / 20.0**2
    layer = generate_bump_layer(p)
    h = p.height_um
    cylinders = [Pos(x, y, h / 2) * Cylinder(p.diameter_um / 2, h) for x, y in bump_centres(p)]
    assert layer.bumps.volume == pytest.approx(sum(c.volume for c in cylinders), rel=1e-12)
    # The circle mask written out independently of the package code.
    n = 8
    vox = p.pitch_um / n
    c = (np.arange(n) + 0.5) * vox - p.pitch_um / 2
    cell = c[:, None] ** 2 + c[None, :] ** 2 <= (p.diameter_um / 2) ** 2
    nz = int(round(p.height_um / vox))
    expected = np.repeat(np.tile(cell, (p.cols, p.rows))[:, :, None], nz, axis=2)
    a = voxelize_bump_layer(p.pitch_um, p.diameter_um, p.height_um, p.rows, p.cols, n)
    b = voxelize_bump_layer(p.pitch_um, p.diameter_um, p.height_um, p.rows, p.cols, n, sides=None)
    assert np.array_equal(a, expected)
    assert np.array_equal(b, expected)
    k = {0: K_UNDERFILL, 1: K_COPPER}
    assert effective_tensor_for(p, n, K_COPPER, K_UNDERFILL) == tuple(
        effective_conductivity(expected.astype(np.int8), k, ax, vox) for ax in range(3)
    )


# Closed form and CAD.


def test_closed_form_fraction_octagon():
    p = _params()
    expected = 2 * math.sqrt(2) * (11.0 / 2) ** 2 / 20.0**2
    assert bump_volume_fraction(p) == pytest.approx(expected, rel=1e-14)


@pytest.mark.parametrize("sides", [3, 4, 6, 8])
def test_cad_volume_matches_closed_form(sides):
    p = _params(sides=sides)
    layer = generate_bump_layer(p)
    patch = p.rows * p.cols * p.pitch_um**2 * p.height_um
    assert len(layer.bumps.solids()) == p.rows * p.cols
    assert layer.bumps.volume == pytest.approx(
        p.rows * p.cols * polygon_area(p.diameter_um, sides) * p.height_um, rel=1e-9
    )
    assert layer.bumps.volume / patch == pytest.approx(bump_volume_fraction(p), rel=1e-9)
    assert layer.bumps.volume + layer.underfill.volume == pytest.approx(patch, rel=1e-9)


def test_octagon_bounding_box_and_orientation():
    # Flats parallel to x and y: the solid's extent along both axes is the
    # flat-to-flat width D cos(pi / 8), not the corner-to-corner D.
    p = _params()
    layer = generate_bump_layer(p)
    width = p.diameter_um * math.cos(math.pi / 8)
    for solid, (cx, cy) in zip(
        sorted(layer.bumps.solids(), key=lambda s: (round(s.center().Y, 6), s.center().X)),
        bump_centres(p),
    ):
        bb = solid.bounding_box()
        assert bb.min.X == pytest.approx(cx - width / 2, abs=1e-9)
        assert bb.max.X == pytest.approx(cx + width / 2, abs=1e-9)
        assert bb.min.Y == pytest.approx(cy - width / 2, abs=1e-9)
        assert bb.max.Y == pytest.approx(cy + width / 2, abs=1e-9)
        assert bb.min.Z == pytest.approx(0, abs=1e-9)
        assert bb.max.Z == pytest.approx(p.height_um, abs=1e-9)


@pytest.mark.parametrize("sides", [3, 4, 5, 6, 8])
def test_general_orientation_rule(sides):
    # Rule for every n: one side faces +x, so the solid reaches x = centre + R cos(pi/n)
    # and the vertices sit at angles (2k + 1) pi / n from the +x axis.
    p = _params(sides=sides, rows=1, cols=1)
    solid = generate_bump_layer(p).bumps.solids()[0]
    c = p.pitch_um / 2
    r = p.diameter_um / 2
    assert solid.bounding_box().max.X == pytest.approx(c + r * math.cos(math.pi / sides), abs=1e-9)
    angles = sorted(
        math.atan2(v.Y - c, v.X - c) % (2 * math.pi) for v in solid.vertices() if v.Z < 1e-9
    )
    expected = [(2 * k + 1) * math.pi / sides for k in range(sides)]
    assert angles == pytest.approx(expected, abs=1e-9)
    radii = [math.hypot(v.X - c, v.Y - c) for v in solid.vertices()]
    assert radii == pytest.approx([r] * len(radii), abs=1e-9)


# CAD joined to the voxel grid.


def test_voxel_fraction_matches_cad_octagon():
    p = dataclasses.replace(sample_params(0), sides=8)
    layer = generate_bump_layer(p)
    patch = p.rows * p.cols * p.pitch_um**2 * p.height_um
    cad_fraction = layer.bumps.volume / patch
    n = 256
    labels = voxelize_bump_layer(
        p.pitch_um, p.diameter_um, p.pitch_um / n, p.rows, p.cols, n, sides=8
    )
    assert float(labels.mean()) == pytest.approx(cad_fraction, rel=0.01)


@pytest.mark.parametrize("sides", [3, 6, 8])
def test_voxel_mask_matches_solid_near_boundary(sides):
    # Every voxel centre in the band between the inscribed and circumscribed
    # circles, where a rotated polygon would disagree, is classified by the
    # voxelizer and by a point-in-solid query on the build123d prism.
    p = _params(sides=sides, rows=1, cols=1)
    n = 64
    solid = generate_bump_layer(p).bumps.solids()[0]
    labels = voxelize_bump_layer(p.pitch_um, p.diameter_um, p.height_um, 1, 1, n, sides=sides)
    h = p.pitch_um / n
    c = (np.arange(n) + 0.5) * h
    r_out = p.diameter_um / 2
    r_in = r_out * math.cos(math.pi / sides)
    z = labels.shape[2] // 2
    zc = (z + 0.5) * p.height_um / labels.shape[2]
    checked = disagree = 0
    for i, x in enumerate(c):
        for j, y in enumerate(c):
            rad = math.hypot(x - p.pitch_um / 2, y - p.pitch_um / 2)
            if not r_in - h < rad < r_out + h:
                continue
            checked += 1
            if bool(labels[i, j, z]) != solid.is_inside(Vector(x, y, zc)):
                disagree += 1
    assert checked > 100
    assert disagree == 0


def test_voxel_extent_matches_bounding_box():
    p = _params(rows=1, cols=1)
    n = 200
    labels = voxelize_bump_layer(p.pitch_um, p.diameter_um, p.pitch_um / n, 1, 1, n, sides=8)
    h = p.pitch_um / n
    bb = generate_bump_layer(p).bumps.solids()[0].bounding_box()
    for axis, (lo, hi) in enumerate([(bb.min.X, bb.max.X), (bb.min.Y, bb.max.Y)]):
        filled = np.nonzero(labels[:, :, 0].any(axis=1 - axis))[0]
        extent = (filled[-1] + 1 - filled[0]) * h
        assert extent == pytest.approx(hi - lo, abs=h)


# Physics.

N_PER_PITCH = 40


def in_plane_octagon(d_over_p, n=N_PER_PITCH):
    p = 20.0
    labels = voxelize_bump_layer(p, d_over_p * p, 2 * p / n, 2, 2, n, sides=8)
    kx = effective_conductivity(labels, {0: K_UNDERFILL, 1: K_COPPER}, axis=0)
    ky = effective_conductivity(labels, {0: K_UNDERFILL, 1: K_COPPER}, axis=1)
    return kx, ky, float(labels.mean())


def test_octagon_kz_is_parallel_and_kx_equals_ky():
    p = _params(rows=2, cols=2, height_um=10.0)
    n = 12
    kx, ky, kz = effective_tensor_for(p, n, K_COPPER, K_UNDERFILL)
    labels = voxelize_bump_layer(p.pitch_um, p.diameter_um, p.height_um, 2, 2, n, sides=8)
    f = float(labels.mean())
    assert kz == pytest.approx(parallel_bound([1 - f, f], [K_UNDERFILL, K_COPPER]), rel=1e-6)
    assert kx == pytest.approx(ky, rel=1e-6)


@pytest.mark.parametrize("d_over_p", [0.25, 0.4, 0.55, 0.7, 0.85, 0.95])
def test_octagon_in_plane_symmetric_and_within_hs_2d(d_over_p):
    # The octagon with flats along x and y has the symmetry of the square
    # lattice, so the in-plane tensor is isotropic and the 2D bounds apply.
    kx, ky, f = in_plane_octagon(d_over_p)
    assert kx == pytest.approx(ky, rel=1e-6)
    lo, hi = hashin_shtrikman_2d(f, K_UNDERFILL, K_COPPER)
    assert lo <= kx <= hi


# Which polygons give a layer property. The patch has insulated side walls and
# fixed-temperature ends, which stand in for an infinite periodic array only
# when the pillar is mirror-symmetric about both cell axes (n even here), and
# kx = ky needs the full symmetry of the square cell (n divisible by 4). This
# pins the measured behaviour so the limitation stays recorded.


def kx_ky_over_patches(sides, d_over_p=0.8, n=N_PER_PITCH):
    p = 20.0
    out = []
    for rows, cols in [(1, 1), (2, 5)]:
        labels = voxelize_bump_layer(p, d_over_p * p, p / n, rows, cols, n, sides=sides)
        k = {0: K_UNDERFILL, 1: K_COPPER}
        out.append(
            (effective_conductivity(labels, k, axis=0), effective_conductivity(labels, k, axis=1))
        )
    return out


def test_triangle_depends_on_patch_and_is_anisotropic():
    # Odd n: not mirror-symmetric about the y axis, so kx changes with the patch
    # (measured 0.85354 for 1x1 and 0.84590 for 2x5 at d/p = 0.8, 40 voxels per
    # pitch) and kx != ky (kx / ky = 0.970 for 1x1). Neither is a property of
    # the periodic layer.
    (kx11, ky11), (kx25, _) = kx_ky_over_patches(3)
    assert kx11 == pytest.approx(0.85354, rel=1e-4)
    assert kx25 == pytest.approx(0.84590, rel=1e-4)
    assert kx11 / ky11 == pytest.approx(0.9703, abs=1e-3)


def test_hexagon_is_patch_independent_but_anisotropic():
    # n = 6: mirror-symmetric about both axes, so the patch does not matter, but
    # without 90 degree symmetry kx != ky (kx / ky = 0.984 at d/p = 0.8).
    (kx11, ky11), (kx25, ky25) = kx_ky_over_patches(6)
    assert kx25 == pytest.approx(kx11, rel=1e-8)
    assert ky25 == pytest.approx(ky11, rel=1e-8)
    assert kx11 / ky11 == pytest.approx(0.9842, abs=1e-3)


@pytest.mark.parametrize("sides", [4, 8, 12])
def test_sides_divisible_by_4_patch_independent_and_isotropic(sides):
    (kx11, ky11), (kx25, ky25) = kx_ky_over_patches(sides)
    assert kx25 == pytest.approx(kx11, rel=1e-8)
    assert ky25 == pytest.approx(ky11, rel=1e-8)
    assert kx11 == pytest.approx(ky11, rel=1e-8)
