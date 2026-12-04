"""Render generated bump-layer patches to PNG, headless.

Writes docs/img/gallery.png (seeds 0 to 11), docs/img/closeup.png (seed 0) and
docs/img/octagon.png (seed 0 with octagonal pillars, sides=8).
Run: uv run python scripts/render_gallery.py

The drawing itself is in prochw.render.
"""

from __future__ import annotations

from pathlib import Path

import dataclasses

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from prochw.bumps import sample_params  # noqa: E402
from prochw.render import draw_patch, label  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "docs" / "img"


def render_gallery(path: Path) -> None:
    fig = plt.figure(figsize=(20, 15), dpi=100, facecolor="white")
    nrows, ncols = 3, 4
    for seed in range(12):
        params = sample_params(seed)
        r, c = divmod(seed, ncols)
        cell_w, cell_h = 1 / ncols, 0.97 / nrows
        left, bottom = c * cell_w, 0.97 - (r + 1) * cell_h
        ax = fig.add_axes((left, bottom, cell_w, cell_h * 0.82), projection="3d",
                          computed_zorder=False, facecolor="white")
        draw_patch(ax, params, elev=30, azim=-60, zoom=1.2)
        fig.text(left + cell_w / 2, bottom + cell_h * 0.93,
                 f"seed {seed}\n{label(params)}", ha="center", va="top", fontsize=12)
    fig.text(0.5, 0.995, "Generated micro-bump layer patches (bumps in copper, "
             "underfill drawn transparent)", ha="center", va="top", fontsize=15)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def render_closeup(path: Path, seed: int = 0, sides: int | None = None) -> None:
    params = dataclasses.replace(sample_params(seed), sides=sides)
    fig = plt.figure(figsize=(20, 12.5), dpi=100, facecolor="white")
    ax = fig.add_axes((0.0, 0.0, 1.0, 0.92), projection="3d",
                      computed_zorder=False, facecolor="white")
    draw_patch(ax, params, elev=16, azim=-52, bar_fontsize=16, zoom=1.6)
    fig.text(0.5, 0.97, f"seed {seed}: {label(params).replace(chr(10), ', ')}",
             ha="center", va="top", fontsize=18)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    render_gallery(OUT / "gallery.png")
    render_closeup(OUT / "closeup.png")
    render_closeup(OUT / "octagon.png", sides=8)
    print(f"wrote {OUT / 'gallery.png'}, {OUT / 'closeup.png'} and {OUT / 'octagon.png'}")


if __name__ == "__main__":
    main()
