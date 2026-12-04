"""Dataset generator and its checks, at very low resolution to stay fast."""

import json
import math
from dataclasses import replace

import pytest

from prochw.bumps import sample_params
from prochw.dataset import (
    TIMING_FIELDS,
    build_manifest,
    dead_input_change,
    make_records,
    read_csv,
    sample_capped_aligned_params,
    solve_cell,
    write_csv,
    z_aligned,
)
from prochw.dataset_checks import distinct_geometries, find_duplicates, validity_violations

N = 6  # voxels per pitch: enough for a plain layer, far too coarse for numbers


def _strip_timings(record):
    return {k: v for k, v in record.items() if k not in TIMING_FIELDS}


def _same(a, b):
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def test_records_are_deterministic():
    first = make_records([0, 3], N, "plain")
    second = make_records([0, 3], N, "plain")
    assert [_strip_timings(r) for r in first] == [_strip_timings(r) for r in second]
    assert all(r["status"] == "ok" for r in first)
    assert {"t_generate_s", "t_solve_s"} <= set(TIMING_FIELDS)


def test_record_holds_inputs_outputs_and_references():
    (r,) = make_records([0], N, "plain")
    p = sample_params(0)
    assert r["seed"] == 0 and r["pitch_um"] == p.pitch_um and r["rows"] == p.rows
    assert r["d_over_p"] == pytest.approx(p.diameter_um / p.pitch_um)
    assert r["nx"] == N and r["ny"] == N  # one pitch cell
    assert r["k_harmonic"] < r["kx"] < r["k_parallel"]
    assert r["kz"] == pytest.approx(r["k_parallel"], rel=1e-9)
    assert r["kx"] == pytest.approx(r["ky"], rel=1e-9)
    assert r["hs_lower"] is not None and r["hs_upper"] is not None
    assert r["package_version"]


def test_forced_failure_is_recorded_and_batch_continues():
    def sampler(seed):
        if seed == 1:
            raise RuntimeError("forced failure")
        return sample_params(seed)

    records = make_records([0, 1, 2], N, sampler)
    assert [r["status"] for r in records] == ["ok", "error", "ok"]
    assert records[1]["error_class"] == "RuntimeError"
    assert "forced failure" in records[1]["error_message"]
    assert math.isnan(records[1]["kx"])


def test_unresolvable_pad_fails_per_sample():
    # Seeds 0 and 1 draw pads of 1.80 and 1.51 um. At 4 voxels per pitch the
    # first voxel centre sits about 2.2 um up, so no voxel centre lies in either
    # pad and voxelize_layer raises.
    records = make_records([0, 1], 4, "capped_unaligned")
    assert [r["status"] for r in records] == ["error", "error"]
    assert records[0]["error_class"] == "ValueError"


def test_table_round_trips(tmp_path):
    records = make_records([0, 1], N, "plain")
    records[1]["kx"] = float("nan")
    path = tmp_path / "t.csv"
    write_csv(records, path)
    back = read_csv(path)
    assert len(back) == len(records)
    for a, b in zip(records, back):
        assert a.keys() == b.keys()
        for key in a:
            assert _same(a[key], b[key]), key


def test_manifest_counts_match_table(tmp_path):
    def sampler(seed):
        if seed == 2:
            raise ValueError("bad")
        return sample_params(seed)

    records = make_records([0, 1, 2], N, sampler)
    m = build_manifest(records, sampler_name="test", voxels_per_pitch=N, wall_time_s=1.0)
    json.dumps(m)  # serialisable
    assert m["counts"] == {"total": 3, "ok": 2, "failed": 1}
    assert m["failures_by_class"] == {"ValueError": 1}
    assert m["seeds"] == [0, 1, 2]


def test_aligned_sampler_puts_every_boundary_on_a_voxel_face():
    odd = 0
    for seed in range(5):
        p = sample_capped_aligned_params(seed)
        v = p.pitch_um / 40
        for length in (p.height_um, p.cap_height_um, p.pad_thickness_um):
            assert length / v == pytest.approx(round(length / v), abs=1e-9)
            odd += round(length / v) % 2
        assert 0.1 <= p.cap_height_um / p.height_um <= 0.4
        assert 1.0 <= p.height_um / p.pitch_um <= 1.1
        assert z_aligned(p, 40) and z_aligned(p, 80)
    assert odd > 0  # the grid is pitch / 40, not a coarser one


def test_one_cell_equals_full_patch():
    p = sample_params(0)
    n = 4
    cell = solve_cell(replace(p, rows=1, cols=1), n)
    patch = solve_cell(replace(p, rows=3, cols=2), n)
    for key in ("kx", "ky", "kz"):
        assert patch[key] == pytest.approx(cell[key], rel=1e-8)


def test_dead_input_detects_scale_and_diameter():
    p = sample_params(0)
    dead = dead_input_change(p, "scale", [0.75, 1.3], 8)
    live = dead_input_change(p, "d_over_p", [0.5, 0.6], 8)
    assert max(dead.values()) < 1e-8
    assert live["kz"] > 0.05 and live["kx"] > 0.05


def test_checker_flags_corrupted_rows():
    # 10 voxels per pitch: the coarsest grid with a measured HS allowance.
    records = make_records([0, 1, 2], 10, "plain")
    assert validity_violations(records) == []
    assert find_duplicates(records) == {"parameter_duplicates": [], "reused_seeds": []}
    bad = [dict(r) for r in records]
    bad[0]["kx"] = 0.5 * bad[0]["k_harmonic"]
    bad[1]["kz"] = float("nan")
    copy = dict(bad[2])
    copy["seed"] = 99
    bad.append(copy)
    bad.append(dict(bad[2]))
    found = validity_violations(bad)
    assert any(v["seed"] == records[0]["seed"] and v["output"] == "kx" for v in found)
    assert any(v["seed"] == records[1]["seed"] and v["output"] == "kz" for v in found)
    dup = find_duplicates(bad)
    assert [records[2]["seed"], 99] in dup["parameter_duplicates"]
    assert records[2]["seed"] in dup["reused_seeds"]


def test_distinct_geometries_groups_identical_voxel_masks():
    # At 6 voxels per pitch every diameter/pitch in 0.50 to 0.60 gives the same
    # circle mask, so the plain samples collapse onto one solved geometry.
    records = make_records([0, 1, 2, 3], N, "plain")
    geo = distinct_geometries(records)
    assert geo["count"] < len(records)
    assert max(geo["max_within_spread"].values()) < 1e-9
