"""Checks on one or more datasets written by scripts/make_dataset.py.

    uv run python scripts/check_dataset.py out/plain out/capped --fig-dir out/figures

Prints a report and writes three figures (input coverage, which inputs matter,
output distributions with outliers). The dead-input test re-solves the first
--dead-subset successful samples with one sampled input moved to each end of
its range and everything else held, at the dataset's resolution; rows and
cols are re-solved as full patches at --patch-voxels voxels per pitch.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from prochw.bumps import BumpLayerParams  # noqa: E402
from prochw.dataset import (  # noqa: E402
    ALIGN_VOXELS_PER_PITCH,
    INPUT_RANGES,
    SAMPLER_INPUTS,
    dead_input_change,
    read_csv,
)
from prochw.dataset_checks import (  # noqa: E402
    coverage,
    distinct_geometries,
    find_duplicates,
    outliers,
    rank_correlations,
    validity_violations,
)

COLOURS = {"plain": "#2471a3", "capped": "#c0392b", "capped_unaligned": "0.45"}
COVERAGE_INPUTS = [
    "pitch_um", "d_over_p", "h_over_p", "rows", "cols", "cap_over_h",
    "pad_d_over_d", "pad_thickness_um", "pad_t_over_h", "f_cu_voxel", "f_sn_voxel",
    "f_cu_exact",
]
ALL_INPUTS = [
    "pitch_um", "diameter_um", "height_um", "rows", "cols", "sides", "cap_height_um",
    "pad_diameter_um", "pad_thickness_um", "d_over_p", "h_over_p", "cap_over_h",
    "pad_d_over_d", "pad_d_over_p", "pad_t_over_h", "pad_t_over_p", "f_cu_exact",
    "f_sn_exact", "f_cu_voxel", "f_sn_voxel",
]
RANK_INPUTS = [
    "pitch_um", "d_over_p", "h_over_p", "rows", "cols", "cap_over_h", "pad_d_over_d",
    "pad_thickness_um", "pad_t_over_h", "f_cu_voxel", "f_sn_voxel",
]
RANK_OUTPUTS = ["kx", "kz", "anisotropy"]
LABELS = {
    "pitch_um": "pitch, um", "d_over_p": "diameter / pitch", "h_over_p": "height / pitch",
    "rows": "rows", "cols": "cols", "cap_over_h": "cap / height",
    "pad_d_over_d": "pad diam. / diameter", "pad_thickness_um": "pad thickness, um",
    "pad_t_um": "pad thickness, um", "pad_t_over_h": "pad thickness / height",
    "f_cu_voxel": "copper fraction (voxels)", "f_sn_voxel": "solder fraction (voxels)",
    "f_cu_exact": "copper fraction (exact)", "scale": "all lengths x 0.75 or 1.3",
}
DEAD_THRESHOLD = 1e-6


def params_of(r: dict) -> BumpLayerParams:
    pad_d = None if math.isnan(r["pad_diameter_um"]) else r["pad_diameter_um"]
    return BumpLayerParams(
        r["pitch_um"], r["diameter_um"], r["height_um"], r["rows"], r["cols"], r["sides"],
        r["cap_height_um"], pad_d, r["pad_thickness_um"],
    )


def dead_input_table(records, sampler, n, subset, patch_voxels):
    ok = [r for r in records if r["status"] == "ok"][:subset]
    table = {}
    for name in SAMPLER_INPUTS[sampler]:
        values = INPUT_RANGES[name]
        full = name in ("rows", "cols")
        res = patch_voxels if full else n
        align = None
        if sampler == "capped":
            align = patch_voxels if full else ALIGN_VOXELS_PER_PITCH
        worst = {"kx": 0.0, "ky": 0.0, "kz": 0.0}
        for r in ok:
            c = dead_input_change(params_of(r), name, values, res, align)
            for k in worst:
                worst[k] = max(worst[k], c[k])
        table[name] = {"values": list(values), "voxels_per_pitch": res, "samples": len(ok),
                       **worst}
    return table


def fmt(x, spec=".3g"):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    return format(x, spec)


def report_one(d: Path, args) -> dict:
    records = read_csv(d / "dataset.csv")
    manifest = json.loads((d / "manifest.json").read_text())
    sampler = manifest["sampler"]
    n = manifest["resolution"]["voxels_per_pitch"]
    ok = [r for r in records if r["status"] == "ok"]
    lines = [f"## {sampler}: {d.name}", ""]
    c, tm = manifest["counts"], manifest["timing"]
    lines.append(
        f"{c['total']} samples at {n} voxels per pitch: {c['ok']} ok, {c['failed']} failed. "
        f"Wall time {tm['wall_time_s']:.0f} s with {tm['workers']} workers, "
        f"{tm['samples_per_minute']:.1f} samples per minute."
    )
    lines += ["", "### Input coverage", "", "| input | min | max | distinct | flag |",
              "|---|---|---|---|---|"]
    cov = coverage(records, ALL_INPUTS)
    for row in cov:
        lines.append(f"| {row['name']} | {fmt(row.get('min'), '.4g')} | "
                     f"{fmt(row.get('max'), '.4g')} | {row['unique']} | {row['flag']} |")

    geo = distinct_geometries(records)
    sp = geo["max_within_spread"]
    eps = [r["f_cu_voxel"] / r["f_cu_exact"] - 1 for r in ok]
    lines += ["", f"Distinct solved voxel geometries: {geo['count']} among {len(ok)} samples. "
              f"Within one geometry the outputs differ by at most {sp['kx']:.1e} (kx), "
              f"{sp['ky']:.1e} (ky), {sp['kz']:.1e} (kz) relative. Copper fraction in the "
              f"voxels against the closed form: {100 * min(eps):+.1f} % to "
              f"{100 * max(eps):+.1f} %, median |.| {100 * float(np.median(np.abs(eps))):.1f} %."]
    lines += ["", "### Rank correlation (Spearman) of each output with each input", "",
              "| input | " + " | ".join(RANK_OUTPUTS) + " |",
              "|---|" + "---|" * len(RANK_OUTPUTS)]
    rc = rank_correlations(records, RANK_INPUTS, RANK_OUTPUTS)
    for i in RANK_INPUTS:
        lines.append(f"| {i} | " + " | ".join(fmt(rc[(i, o)], "+.2f") for o in RANK_OUTPUTS) + " |")

    dead = dead_input_table(records, sampler, n, args.dead_subset, args.patch_voxels)
    lines += ["", f"### Direct test: one input moved to each end of its range, all else held "
              f"({args.dead_subset} samples)", "",
              "| input | values | voxels per pitch | max rel. change kx | ky | kz | verdict |",
              "|---|---|---|---|---|---|---|"]
    for name, t in dead.items():
        live = [k for k in ("kx", "ky", "kz") if t[k] > DEAD_THRESHOLD]
        verdict = "dead" if not live else "live: " + ", ".join(live)
        lines.append(f"| {name} | {t['values'][0]:g}, {t['values'][1]:g} | "
                     f"{t['voxels_per_pitch']} | {t['kx']:.2e} | {t['ky']:.2e} | "
                     f"{t['kz']:.2e} | {verdict} |")

    viol = validity_violations(records)
    lines += ["", "### Output validity", ""]
    nan_or_neg = [v for v in viol if v["check"] == "finite and positive"]
    lines.append(f"{len(viol)} violations ({len(nan_or_neg)} NaN or non-positive) over "
                 f"{len(ok)} samples.")
    hs = [r["kx_over_hs_lower"] for r in ok if not math.isnan(r["kx_over_hs_lower"])]
    if hs:
        lines.append(f"kx / HS lower bound: {min(hs):.5f} to {max(hs):.5f} over {len(hs)} samples.")
    pos = [r["kz_position"] for r in ok if not math.isnan(r["kz_position"])]
    if pos:
        lines.append(f"kz position between insulated columns (0) and isothermal planes (1): "
                     f"{min(pos):.3f} to {max(pos):.3f}.")
    kzp = [r["kz_over_parallel"] for r in ok]
    lines.append(f"kz / parallel mean: {min(kzp):.6f} to {max(kzp):.6f}.")
    sym = [abs(r["kx"] - r["ky"]) / r["kx"] for r in ok]
    lines.append(f"|kx - ky| / kx: at most {max(sym):.1e}.")
    imb = [max(r["flux_imbalance_x"], r["flux_imbalance_y"], r["flux_imbalance_z"]) for r in ok]
    lines.append(f"Flux imbalance between the driven faces: at most {max(imb):.1e}.")
    for v in viol[:20]:
        lines.append(f"- seed {v['seed']}: {v['output']} {v['check']}: {v['value']} vs {v['bound']}")

    lines += ["", f"### Outliers: more than {args.sigma:g} robust SD from a quadratic fit "
              "against copper fraction (voxels)", ""]
    outs = {}
    for o in ("kx", "kz"):
        res = outliers(records, o, n_sigma=args.sigma)
        outs[o] = res
        seeds = [f["seed"] for f in res["flagged"]]
        lines.append(f"- {o}: {len(seeds)} flagged{': seeds ' + str(seeds[:15]) if seeds else ''}; "
                     f"robust SD of residuals {res['robust_sd']:.3g} W/(m K), "
                     f"plain SD {res['residual_sd']:.3g}.")

    dup = find_duplicates(records)
    lines += ["", "### Duplicates", "",
              f"{len(dup['parameter_duplicates'])} groups of seeds with identical parameters"
              f"{': ' + str(dup['parameter_duplicates']) if dup['parameter_duplicates'] else ''}; "
              f"{len(dup['reused_seeds'])} reused seeds.", ""]

    t = np.array([r["t_generate_s"] + r["t_solve_s"] for r in ok])
    lines += ["### Failures and timing", "",
              f"Failures by class: {manifest['failures_by_class'] or 'none'}.",
              f"Time per sample (one worker): median {np.median(t):.2f} s, 90th percentile "
              f"{np.percentile(t, 90):.2f} s, max {t.max():.2f} s; generation median "
              f"{np.median([r['t_generate_s'] for r in ok]):.3f} s.",
              f"Throughput {tm['samples_per_minute']:.1f} samples per minute with "
              f"{tm['workers']} workers.", ""]
    return {"dir": d, "sampler": sampler, "records": records, "manifest": manifest,
            "dead": dead, "rank": rc, "outliers": outs, "violations": viol,
            "text": "\n".join(lines)}


def _style(ax):
    ax.grid(True, color="0.9", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def fig_coverage(sets, path):
    fig, axes = plt.subplots(3, 4, figsize=(9, 6.4), dpi=150, facecolor="white")
    for ax, name in zip(axes.flat, COVERAGE_INPUTS):
        allv = [r[name] for s in sets for r in s["records"]
                if r["status"] == "ok" and isinstance(r[name], (int, float))
                and r[name] is not None and math.isfinite(r[name])]
        if not allv:
            ax.set_axis_off()
            continue
        lo, hi = min(allv), max(allv)
        if name in ("rows", "cols"):
            bins = np.arange(lo - 0.5, hi + 1.5)
        else:
            bins = np.linspace(lo, hi if hi > lo else lo + 1e-9, 25)
        for s in sets:
            v = [r[name] for r in s["records"] if r["status"] == "ok"
                 and r[name] is not None and math.isfinite(r[name])]
            if v and (max(v) > min(v) or name != "cap_over_h"):
                if len(set(v)) == 1 and v[0] == 0:
                    continue  # plain set: no cap or pad
                ax.hist(v, bins=bins, weights=np.full(len(v), 1 / len(v)),
                        color=COLOURS[s["sampler"]], alpha=0.55, label=s["sampler"],
                        edgecolor="white", linewidth=0.5)
        ax.set_title(LABELS.get(name, name), fontsize=9)
        ax.tick_params(labelsize=7.5)
        _style(ax)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOURS[s["sampler"]], alpha=0.6) for s in sets]
    fig.legend(handles, [f"{s['sampler']} (n = {len(s['records'])})" for s in sets],
               loc="upper center", ncol=len(sets), frameon=False, fontsize=9)
    fig.supylabel("fraction of samples", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def fig_sensitivity(sets, path):
    names = []
    for s in sets:
        for k in s["dead"]:
            if k not in names:
                names.append(k)
    cols = [(s["sampler"], k) for s in sets for k in ("kx", "kz")]
    m = np.full((len(names), len(cols)), np.nan)
    for j, (sampler, k) in enumerate(cols):
        s = next(x for x in sets if x["sampler"] == sampler)
        for i, nme in enumerate(names):
            if nme in s["dead"]:
                m[i, j] = s["dead"][nme][k]
    fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=150, facecolor="white")
    floor = 1e-12
    shown = np.log10(np.clip(m, floor, None))
    im = ax.imshow(np.ma.masked_invalid(shown), cmap="Blues", vmin=-12, vmax=0, aspect="auto")
    for i in range(len(names)):
        for j in range(len(cols)):
            v = m[i, j]
            if np.isnan(v):
                txt, colour = "not sampled", "0.5"
            else:
                live = v > DEAD_THRESHOLD
                pct = f"{100 * v:.0f}" if v >= 0.1 else f"{100 * v:.2g}"
                txt = f"{pct} %" if live else f"dead\n({v:.0e})" if v > 0 else "dead\n(0)"
                colour = "white" if shown[i, j] > -3 else "black"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8, color=colour)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([f"{s}\n{k}" for s, k in cols], fontsize=9)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([LABELS.get(nm, nm) for nm in names], fontsize=9)
    ax.set_title("Largest relative change in the output when one sampled input moves\n"
                 "to either end of its range, everything else held", fontsize=10)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("log10 relative change", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def fig_outputs(sets, path, sigma):
    fig, axes = plt.subplots(2, 3, figsize=(9, 6.2), dpi=150, facecolor="white")
    for ax, key, label in zip(axes[0], ("kx", "kz", "anisotropy"),
                              ("kx, W/(m K)", "kz, W/(m K)", "kz / kx")):
        allv = [r[key] for s in sets for r in s["records"] if r["status"] == "ok"]
        bins = np.linspace(min(allv), max(allv), 30)
        for s in sets:
            v = [r[key] for r in s["records"] if r["status"] == "ok"]
            ax.hist(v, bins=bins, weights=np.full(len(v), 1 / len(v)), color=COLOURS[s["sampler"]], alpha=0.55, edgecolor="white",
                    linewidth=0.5, label=s["sampler"])
        ax.set_xlabel(label, fontsize=9)
        ax.tick_params(labelsize=8)
        _style(ax)
    axes[0, 0].set_ylabel("fraction of samples", fontsize=9)
    axes[0, 0].legend(frameon=False, fontsize=8)
    for ax, key in zip(axes[1, :2], ("kx", "kz")):
        for s in sets:
            res = s["outliers"][key]
            ax.scatter(res["x"], res["y"], s=9, color=COLOURS[s["sampler"]], alpha=0.6,
                       linewidths=0, label=s["sampler"])
            xs = np.linspace(res["x"].min(), res["x"].max(), 50)
            ax.plot(xs, np.polyval(res["coef"], xs), color=COLOURS[s["sampler"]], lw=1.2)
            flagged = np.abs(res["z"]) > sigma
            if flagged.any():
                ax.scatter(res["x"][flagged], res["y"][flagged], s=60, facecolors="none",
                           edgecolors="black", linewidths=1.0)
        ax.set_xlabel("copper volume fraction (voxels)", fontsize=9)
        ax.set_ylabel(f"{key}, W/(m K)", fontsize=9)
        ax.tick_params(labelsize=8)
        _style(ax)
    axes[1, 0].set_title(f"circled: more than {sigma:g} robust SD from the fit", fontsize=8.5)
    ax = axes[1, 2]
    allt = [r["t_generate_s"] + r["t_solve_s"] for s in sets for r in s["records"]
            if r["status"] == "ok"]
    bins = np.linspace(0, max(allt), 30)
    for s in sets:
        t = [r["t_generate_s"] + r["t_solve_s"] for r in s["records"] if r["status"] == "ok"]
        ax.hist(t, bins=bins, weights=np.full(len(t), 1 / len(t)), color=COLOURS[s["sampler"]], alpha=0.55, edgecolor="white",
                linewidth=0.5)
    ax.set_xlabel("time per sample, one worker, s", fontsize=9)
    ax.tick_params(labelsize=8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--fig-dir", type=Path, default=None, help="default: first DIR/figures")
    ap.add_argument("--dead-subset", type=int, default=4)
    ap.add_argument("--patch-voxels", type=int, default=10)
    ap.add_argument("--sigma", type=float, default=5.0)
    ap.add_argument("--report", type=Path, default=None, help="also write the report here")
    args = ap.parse_args()
    sets = [report_one(d, args) for d in args.dirs]
    text = "\n\n".join(s["text"] for s in sets)
    print(text)
    if args.report:
        args.report.write_text(text + "\n")
    fig_dir = args.fig_dir or args.dirs[0] / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_coverage(sets, fig_dir / "dataset_coverage.png")
    fig_sensitivity(sets, fig_dir / "dataset_sensitivity.png")
    fig_outputs(sets, fig_dir / "dataset_outputs.png", args.sigma)
    print(f"figures in {fig_dir}")


if __name__ == "__main__":
    main()
