"""Grid refinement of sampled layers, to choose the dataset resolution.

Solves kx and kz (ky equals kx by symmetry for circles) on one pitch cell of
five sampled layers from each of three samplers, at several voxels per pitch,
and prints the relative change of each output between successive resolutions:

- plain: sample_params, full-height copper pillars;
- capped_unaligned: sample_capped_params, solder cap and pads as drawn;
- capped: sample_capped_aligned_params, the same with height, cap and pad
  thickness moved to whole fortieths of the pitch, so every segment boundary
  is a voxel face at 40 and 80 voxels per pitch (the dataset's sampler);
- capped_grid20: the same moved to whole twentieths instead, solved at 20, 40
  and 80, to see whether aligned thicknesses converge where unaligned ones
  jump.

Run: uv run python scripts/dataset_resolution.py [--out out/resolution.json]
     [--workers 6]   (several minutes; the 80-per-pitch solves dominate)
Writes the JSON results and docs/img/dataset_resolution.png.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from prochw.bumps import sample_capped_params  # noqa: E402
from prochw.dataset import SAMPLERS, align_to_grid  # noqa: E402
from prochw.solver import DEFAULT_K_BY_LABEL, effective_conductivity, voxelize_layer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [0, 1, 2, 3, 4]
LEVELS = {
    "plain": [10, 20, 40, 80],
    "capped_unaligned": [20, 30, 40, 60, 80],
    "capped": [40, 80],
    "capped_grid20": [20, 40, 80],
}
FLOOR = 0.01  # percent
COLOURS = {"plain": "#2471a3", "capped_unaligned": "0.45", "capped": "#c0392b",
           "capped_grid20": "#b9770e"}
MARKERS = {"plain": "o", "capped_unaligned": "s", "capped": "D", "capped_grid20": "^"}
LINESTYLES = {"plain": "-", "capped_unaligned": "--", "capped": "-", "capped_grid20": "-"}


def capped_grid20(seed: int):
    return align_to_grid(sample_capped_params(seed), 20)


SAMPLER_FNS = {**SAMPLERS, "capped_grid20": capped_grid20}


def solve(job: tuple[str, int, int]) -> dict:
    sampler, seed, n = job
    p = replace(SAMPLER_FNS[sampler](seed), rows=1, cols=1)
    t0 = time.perf_counter()
    out = {"sampler": sampler, "seed": seed, "n": n}
    try:
        labels = voxelize_layer(p, n)
        h = p.pitch_um / n
        out["kx"] = effective_conductivity(labels, DEFAULT_K_BY_LABEL, 0, h)
        out["kz"] = effective_conductivity(labels, DEFAULT_K_BY_LABEL, 2, h)
    except Exception as exc:  # a pad thinner than a voxel at this resolution
        out["error"] = f"{type(exc).__name__}: {exc}"
    out["t_s"] = time.perf_counter() - t0
    return out


def changes(results: list[dict]) -> dict:
    """{sampler: {output: {(n1, n2): [relative change per seed]}}}."""
    table: dict = {}
    for sampler, levels in LEVELS.items():
        table[sampler] = {}
        for key in ("kx", "kz"):
            per_pair = {}
            for a, b in zip(levels, levels[1:]):
                vals = []
                for seed in SEEDS:
                    ra = next(r for r in results if r["sampler"] == sampler
                              and r["seed"] == seed and r["n"] == a)
                    rb = next(r for r in results if r["sampler"] == sampler
                              and r["seed"] == seed and r["n"] == b)
                    if key in ra and key in rb:
                        vals.append((rb[key] - ra[key]) / rb[key])
                    else:
                        vals.append(float("nan"))
                per_pair[f"{a}->{b}"] = vals
            table[sampler][key] = per_pair
    return table


def figure(table: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), dpi=150, facecolor="white", sharey=True)
    labels = {"plain": "Plain (full-height copper)",
              "capped_unaligned": "Capped, thicknesses as drawn",
              "capped": "Capped, thicknesses on pitch/40 grid (dataset)",
              "capped_grid20": "Capped, thicknesses on pitch/20 grid"}
    for ax, key in zip(axes, ("kx", "kz")):
        for sampler, levels in LEVELS.items():
            x = levels[1:]
            vals = np.array([table[sampler][key][f"{a}->{b}"]
                             for a, b in zip(levels, levels[1:])]) * 100
            vals = np.clip(np.abs(vals), FLOOR, None)
            for j in range(vals.shape[1]):
                ax.plot(x, vals[:, j], LINESTYLES[sampler], color=COLOURS[sampler], lw=0.8,
                        alpha=0.45)
            ax.plot(x, np.nanmax(vals, axis=1), LINESTYLES[sampler], marker=MARKERS[sampler],
                    color=COLOURS[sampler], lw=2, ms=6, label=labels[sampler])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(FLOOR * 0.8, 30)
        ax.set_xticks([20, 30, 40, 60, 80])
        ax.set_xticklabels(["20", "30", "40", "60", "80"])
        ax.minorticks_off()
        ax.set_xlabel("Finer resolution of the pair, voxels per pitch")
        ax.set_title(f"{key}: change from the previous resolution", fontsize=10)
        ax.grid(True, color="0.9", lw=0.6)
    axes[0].set_ylabel("|relative change|, %")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.text(0.5, 0.005, "Thin lines: five sampled layers each; thick: their maximum. "
             "Changes below 0.01 % are drawn at 0.01 %.",
             ha="center", fontsize=8, color="0.3")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, facecolor="white")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "out" / "resolution.json"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--figure", default=str(ROOT / "docs" / "img" / "dataset_resolution.png"))
    ap.add_argument("--replot", action="store_true", help="redraw the figure from --out")
    args = ap.parse_args()
    if args.replot:
        figure(json.loads(Path(args.out).read_text())["changes"], Path(args.figure))
        return
    jobs = [(s, seed, n) for s, levels in LEVELS.items() for seed in SEEDS for n in levels]
    jobs.sort(key=lambda j: -j[2])  # largest first
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(solve, jobs))
    wall = time.perf_counter() - t0
    table = changes(results)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"results": results, "changes": table, "wall_s": wall}, indent=1))
    for sampler, levels in LEVELS.items():
        print(f"\n{sampler}: relative change (finer - coarser) / finer, %, seeds {SEEDS}")
        for key in ("kx", "kz"):
            for pair, vals in table[sampler][key].items():
                cells = " ".join(f"{100 * v:7.2f}" for v in vals)
                print(f"  {key} {pair:>7}: {cells}   max |.| {100 * np.nanmax(np.abs(vals)):.2f}")
        for seed in SEEDS:
            row = [r for r in results if r["sampler"] == sampler and r["seed"] == seed]
            row.sort(key=lambda r: r["n"])
            vals = " ".join(f"{r['n']}: kx {r.get('kx', float('nan')):.4f} "
                            f"kz {r.get('kz', float('nan')):.3f}" for r in row)
            print(f"  seed {seed}: {vals}")
    print(f"\nwall time {wall:.0f} s with {args.workers} workers")
    print("time per solve pair by resolution, s (median):")
    for n in sorted({r['n'] for r in results}):
        print(f"  {n}: {np.median([r['t_s'] for r in results if r['n'] == n]):.1f}")
    figure(table, Path(args.figure))
    print(f"saved {args.figure}")


if __name__ == "__main__":
    main()
