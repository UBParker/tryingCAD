"""Generate a dataset of bump layers and their effective conductivity tensors.

    uv run python scripts/make_dataset.py --n 300 --out out/plain --plain
    uv run python scripts/make_dataset.py --n 300 --out out/capped --capped --step

Writes DIR/dataset.csv (one row per seed, columns in prochw.dataset.COLUMNS),
DIR/manifest.json, and with --step DIR/step/seed_NNNNN.step for each successful
sample. Seeds are --first-seed .. --first-seed + n - 1. Parquet is not written:
it would need pyarrow or fastparquet, and the CSV holds every value exactly
(floats are written as Python repr).

--plain uses sample_params (full-height copper pillars). --capped uses
sample_capped_aligned_params (solder cap and copper pads, with height, cap and
pad thickness on a pitch / 40 grid; see prochw.dataset). --sampler
capped_unaligned uses sample_capped_params as drawn.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

from prochw.dataset import (
    DEFAULT_VOXELS_PER_PITCH,
    SAMPLERS,
    build_manifest,
    make_records,
    write_csv,
)


def export_steps(records: list[dict], sampler: str, out: Path) -> dict:
    """One STEP file per successful sample: the full rows x cols patch, one named
    and coloured child per material. Returns size and time statistics."""
    from build123d import Color, Compound, Unit, export_step

    from prochw.bumps import generate_bump_layer
    from prochw.render import MATERIAL_COLOURS, UNDERFILL

    colours = {**{k: tuple(v) for k, v in MATERIAL_COLOURS.items()}, "underfill": tuple(UNDERFILL)}
    step_dir = out / "step"
    step_dir.mkdir(parents=True, exist_ok=True)
    sizes, t_cad, t_step, failures = [], [], [], []
    for r in records:
        if r["status"] != "ok":
            continue
        try:
            t0 = time.perf_counter()
            layer = generate_bump_layer(SAMPLERS[sampler](r["seed"]))
            t1 = time.perf_counter()
            children = []
            for name, solid in layer.materials.items():
                solid.color = Color(*colours[name])
                children.append(solid)
            part = Compound(children=children, label=f"bump_layer_{sampler}_seed_{r['seed']}")
            path = step_dir / f"seed_{r['seed']:05d}.step"
            # The model is in micrometres; Unit.MC makes the writer convert to the
            # file's millimetres. The default, Unit.MM, would make every length
            # 1000 times too large. A fixed timestamp keeps files reproducible.
            export_step(part, path, unit=Unit.MC, timestamp="2000-01-01T00:00:00")
            t2 = time.perf_counter()
        except Exception as exc:  # recorded, the batch continues
            failures.append({"seed": r["seed"], "error": f"{type(exc).__name__}: {exc}"})
            continue
        sizes.append(path.stat().st_size)
        t_cad.append(t1 - t0)
        t_step.append(t2 - t1)

    def stats(v):
        return {"mean": sum(v) / len(v), "min": min(v), "max": max(v)} if v else None

    return {"files": len(sizes), "bytes": stats(sizes), "cad_build_s": stats(t_cad),
            "step_write_s": stats(t_step), "failures": failures,
            "content": "full rows x cols patch; children named copper, solder (when "
            "capped), underfill, each with a colour; lengths in mm in the file"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--n", type=int, required=True, help="number of samples")
    ap.add_argument("--voxels-per-pitch", type=int, default=DEFAULT_VOXELS_PER_PITCH)
    ap.add_argument("--out", required=True, help="output directory (keep it under out/)")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--plain", dest="sampler", action="store_const", const="plain")
    group.add_argument("--capped", dest="sampler", action="store_const", const="capped")
    group.add_argument("--sampler", choices=sorted(SAMPLERS))
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--step", action="store_true", help="also write one STEP file per sample")
    args = ap.parse_args()
    sampler = args.sampler or "plain"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = list(range(args.first_seed, args.first_seed + args.n))

    t0 = time.perf_counter()
    records = make_records(seeds, args.voxels_per_pitch, sampler, workers=args.workers)
    wall = time.perf_counter() - t0
    write_csv(records, out / "dataset.csv")
    extra = {"command": {"n": args.n, "voxels_per_pitch": args.voxels_per_pitch,
                         "sampler": sampler, "first_seed": args.first_seed,
                         "workers": args.workers, "step": args.step}}
    if args.step:
        extra["step"] = export_steps(records, sampler, out)
    manifest = build_manifest(records, sampler, args.voxels_per_pitch, wall,
                              workers=args.workers, extra=extra)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, allow_nan=True) + "\n")
    c = manifest["counts"]
    tm = manifest["timing"]
    print(f"{sampler}: {c['total']} samples at {args.voxels_per_pitch} voxels per pitch, "
          f"{c['ok']} ok, {c['failed']} failed, {wall:.1f} s wall with {args.workers} workers, "
          f"{tm['samples_per_minute']:.1f} samples per minute, "
          f"{tm['per_sample_s_median']:.2f} s per sample (median, one worker)")
    if args.step:
        s = extra["step"]
        if s["files"]:
            print(f"STEP: {s['files']} files, {s['bytes']['mean'] / 1e6:.2f} MB mean, "
                  f"CAD {s['cad_build_s']['mean']:.2f} s and write {s['step_write_s']['mean']:.2f} s "
                  f"per sample (mean), {len(s['failures'])} failures")
    if any(math.isnan(r["kx"]) for r in records if r["status"] == "ok"):
        print("warning: NaN outputs in ok samples")


if __name__ == "__main__":
    main()
