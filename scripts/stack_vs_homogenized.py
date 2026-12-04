"""Bump layer between two silicon slabs: resolved stack against the homogenized layer.

One pitch cell (quarter cell by mirror symmetry) of silicon / bump layer /
silicon, isothermal outer silicon faces, insulated sides. For each geometry
the script compares

    r_resolved     the through-stack resistance per unit area from one solve
                   with the pillars resolved, and
    r_homogenized  2 t / k_si + H / kz_layer, with kz_layer the project's
                   isothermal-face conductivity of the layer (the parallel mean),

and prints ratio = r_resolved / r_homogenized, the implied layer conductivity
k_implied = H / (r_resolved - 2 t / k_si) and the excess (constriction)
resistance r_excess = r_resolved - r_homogenized. Definitions in
src/prochw/stack.py. Resistances in mm^2 K / W, conductivities in W/(m K).

Prints four tables (pillar diameter, silicon thickness, layer height, grid
refinement) and writes docs/img/stack_vs_homogenized.png and
docs/img/stack_field.png.
"""

import argparse
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects

from prochw.bumps import diameter_for_fraction
from prochw.render import chord_half_width
from prochw.solver import K_COPPER, K_UNDERFILL
from prochw.stack import K_SILICON, stack_field, stack_resistance

# Material conductivities carry their citations where they are defined:
# K_COPPER and K_UNDERFILL in src/prochw/solver.py, K_SILICON (144 W/(m K),
# natural Si at 300 K, Kremer et al. 2004, Solid State Commun. 131, 499,
# doi:10.1016/j.ssc.2004.06.022) in src/prochw/stack.py.
PITCH = 20.0
HEIGHT = PITCH  # H / p = 1, the project's sweep
SILICON = PITCH  # t / p = 1 on each side, past saturation (see table 2)
D_REF = 0.55  # d / p of the reference geometry, inside the cited 0.50 to 0.60
N = 40  # voxels per pitch; table 4 gives the grid uncertainty at this resolution
N_REFINE = (20, 40, 80)
REFINE_DP = (D_REF,)
# With --full-refinement: d/p = 0.30, 0.55 and 0.80 up to 160 voxels per pitch, about
# 15 minutes (each 160 solve takes 3 to 6 minutes with the solver's
# Jacobi-preconditioned conjugate gradient).
N_REFINE_FULL = (20, 40, 80, 160)
REFINE_DP_FULL = (0.30, 0.55, 0.80)
RATIOS = np.linspace(0.2, 0.9, 15)  # the d/p range of scripts/sweep.py
T_OVER_P = (0.0, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
H_OVER_P = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
IMG = Path(__file__).resolve().parents[1] / "docs" / "img"

# Palette of docs/img/sweep.png.
RED, BLUE, ORANGE, DARK = "#c0392b", "#2471a3", "#e67e22", "#1b2631"


def solve(d_over_p, height=HEIGHT, silicon=SILICON, n=N, sides=None, diameter=None):
    d = d_over_p * PITCH if diameter is None else diameter
    return stack_resistance(PITCH, d, height, silicon, n, sides=sides)


def header(cols):
    print("  ".join(f"{c:>9}" for c in cols))


def row(vals, fmts):
    print("  ".join(format(v, f).rjust(9) for v, f in zip(vals, fmts)), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--full-refinement", action="store_true",
                        help="refine d/p = 0.30, 0.55, 0.80 up to 160 voxels per pitch")
    args = parser.parse_args()
    t0 = time.time()
    print(
        f"pitch {PITCH:.0f} um, k_Cu {K_COPPER:.0f}, k_underfill {K_UNDERFILL}, "
        f"k_Si {K_SILICON:.0f} W/(m K); R in mm^2 K/W, k in W/(m K); circular pillars "
        "unless stated"
    )

    print(f"\n1. Pillar diameter: H/p = {HEIGHT / PITCH:.2f}, t/p = {SILICON / PITCH:.2f} "
          f"each side, {N} voxels per pitch")
    cols = ["d/p", "f_voxel", "kz_layer", "k_implied", "k_imp/kz", "R_hom", "R_res", "ratio",
            "R_excess"]
    fmts = [".2f", ".4f", ".2f", ".2f", ".4f", ".4f", ".4f", ".4f", ".4f"]
    header(cols)
    sweep_d = []
    for r in RATIOS:
        s = solve(r)
        sweep_d.append(s)
        row([r, s.copper_fraction, s.kz_layer, s.k_implied, s.k_implied / s.kz_layer,
             s.r_homogenized, s.r_resolved, s.ratio, s.r_excess], fmts)
    # Octagon with the circle's exact area at d/p = D_REF (corner to corner D).
    f_ref = math.pi * D_REF**2 / 4
    d_oct = diameter_for_fraction(f_ref, PITCH, 8)
    s = solve(None, sides=8, diameter=d_oct)
    print(f"octagon, same exact area as the circle at d/p = {D_REF} (D/p = {d_oct / PITCH:.4f}):")
    row([d_oct / PITCH, s.copper_fraction, s.kz_layer, s.k_implied, s.k_implied / s.kz_layer,
         s.r_homogenized, s.r_resolved, s.ratio, s.r_excess], fmts)
    print(f"[{time.time() - t0:.0f} s]")

    print(f"\n2. Silicon thickness: d/p = {D_REF}, H/p = {HEIGHT / PITCH:.2f}, {N} voxels per pitch")
    header(["t/p", "R_Si", "R_res", "ratio", "k_implied", "R_excess", "Rex/Rex_max"])
    sweep_t = [solve(D_REF, silicon=t * PITCH) for t in T_OVER_P]
    for t, s in zip(T_OVER_P, sweep_t):
        r_si = (s.silicon_bottom_um + s.silicon_top_um) / K_SILICON
        row([t, r_si, s.r_resolved, s.ratio, s.k_implied, s.r_excess,
             s.r_excess / sweep_t[-1].r_excess],
            [".3f", ".4f", ".4f", ".4f", ".2f", ".5f", ".4f"])
    print(f"[{time.time() - t0:.0f} s]")

    print(f"\n3. Layer height: d/p = {D_REF}, t/p = {SILICON / PITCH:.2f}, {N} voxels per pitch")
    header(["H/p", "kz_layer", "k_implied", "k_imp/kz", "R_hom", "R_res", "ratio", "R_excess"])
    sweep_h = [solve(D_REF, height=hp * PITCH) for hp in H_OVER_P]
    for hp, s in zip(H_OVER_P, sweep_h):
        row([hp, s.kz_layer, s.k_implied, s.k_implied / s.kz_layer, s.r_homogenized,
             s.r_resolved, s.ratio, s.r_excess],
            [".2f", ".2f", ".2f", ".4f", ".4f", ".4f", ".4f", ".5f"])
    print(f"[{time.time() - t0:.0f} s]")

    print(f"\n4. Grid refinement: H/p = {HEIGHT / PITCH:.2f}, t/p = {SILICON / PITCH:.2f}")
    header(["d/p", "N", "f_voxel", "kz_layer", "k_implied", "k_imp/kz", "ratio", "R_excess",
            "seconds"])
    full = args.full_refinement
    for r in REFINE_DP_FULL if full else REFINE_DP:
        for n in N_REFINE_FULL if full else N_REFINE:
            ts = time.time()
            s = solve(r, n=n)
            row([r, n, s.copper_fraction, s.kz_layer, s.k_implied, s.k_implied / s.kz_layer,
                 s.ratio, s.r_excess, time.time() - ts],
                [".2f", "d", ".5f", ".2f", ".2f", ".4f", ".4f", ".5f", ".1f"])
    print(f"[{time.time() - t0:.0f} s]")

    plot_summary(sweep_d, sweep_t, sweep_h)
    plot_field()
    print(f"\ntotal {time.time() - t0:.0f} s")


def plot_summary(sweep_d, sweep_t, sweep_h) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9, 7.6), dpi=200, facecolor="white")
    (ax_k, ax_r), (ax_t, ax_h) = axes

    ax_k.plot(RATIOS, [s.kz_layer for s in sweep_d], "o-", color=RED, lw=2, ms=5,
              label="Isothermal-face kz (parallel mean)")
    ax_k.plot(RATIOS, [s.k_implied for s in sweep_d], "s-", color=BLUE, lw=1.4, ms=5,
              mfc="white", mew=1.4, label="Implied by resolved stack")
    ax_k.set_xlabel("Pillar diameter / pitch, d/p")
    ax_k.set_ylabel("Layer conductivity, W/(m K)")
    ax_k.set_title(f"(a) Layer kz, t/p = {SILICON / PITCH:.0f}, H/p = {HEIGHT / PITCH:.0f}",
                   loc="left", fontsize=10)
    ax_k.legend(frameon=False, fontsize=8.5, loc="upper left")

    ax_r.plot(RATIOS, [s.ratio for s in sweep_d], "o-", color=DARK, lw=1.4, ms=5)
    ax_r.axhline(1.0, color="0.5", lw=0.8, ls="--")
    ax_r.set_xlabel("Pillar diameter / pitch, d/p")
    ax_r.set_ylabel("R_resolved / R_homogenized")
    ax_r.set_title("(b) Stack resistance ratio, t/p = 1, H/p = 1", loc="left", fontsize=10)

    tp = np.array(T_OVER_P)
    rex = np.array([s.r_excess for s in sweep_t]) * 1e3
    ax_t.plot(tp, rex, "o-", color=ORANGE, lw=1.6, ms=5)
    ax_t.axhline(rex[-1], color="0.5", lw=0.8, ls="--")
    i_half = T_OVER_P.index(0.5)
    ax_t.annotate(
        f"{100 * rex[i_half] / rex[-1]:.1f} % of the t/p = {T_OVER_P[-1]:.0f} value\n"
        f"at t/p = 0.5",
        (0.5, rex[i_half]), xytext=(0.95, 0.74 * rex[-1]), fontsize=8.5, color="0.25",
        arrowprops={"arrowstyle": "-|>", "color": "0.4", "lw": 0.8},
    )
    ax_t.set_xlabel("Silicon thickness on each side / pitch, t/p")
    ax_t.set_ylabel("R_resolved − R_homogenized,\n10⁻³ mm² K/W (orange)", color=ORANGE)
    ax_t.tick_params(axis="y", colors=ORANGE)
    ax_t.set_title(f"(c) Silicon thickness, d/p = {D_REF}, H/p = 1", loc="left", fontsize=10)
    ax_t.set_ylim(0, 1.12 * rex[-1])
    # The stack ratio is not monotone in t: it rises with the excess resistance,
    # then falls as the silicon's own resistance dilutes it.
    ax_t2 = ax_t.twinx()
    ax_t2.plot(tp, [s.ratio for s in sweep_t], "o-", color=DARK, lw=1.0, ms=4, mfc="white")
    ax_t2.set_ylim(1.0, 1.4)
    ax_t2.set_ylabel("R_resolved / R_homogenized (open)", color=DARK)

    hp = np.array(H_OVER_P)
    ax_h.plot(hp, [s.ratio for s in sweep_h], "o-", color=DARK, lw=1.4, ms=5)
    ax_h2 = ax_h.twinx()
    ax_h2.plot(hp, [s.k_implied / s.kz_layer for s in sweep_h], "s-", color=BLUE, lw=1.4,
               ms=5, mfc="white", mew=1.4)
    ax_h.set_xlabel("Layer height / pitch, H/p")
    ax_h.set_ylabel("R_resolved / R_homogenized (filled)", color=DARK)
    ax_h2.set_ylabel("k_implied / kz_layer (squares)", color=BLUE)
    ax_h2.tick_params(axis="y", colors=BLUE)
    ax_h.set_ylim(1.0, 1.35)
    ax_h2.set_ylim(0.0, 1.0)
    ax_h.set_title(f"(d) Layer height, d/p = {D_REF}, t/p = 1", loc="left", fontsize=10)

    for ax in axes.ravel():
        ax.grid(True, color="0.9", lw=0.6)
    fig.suptitle(
        f"Cu pillars in underfill between Si slabs: pitch {PITCH:.0f} µm, {N} voxels/pitch, "
        f"isothermal outer Si faces",
        fontsize=10.5,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = IMG / "stack_vs_homogenized.png"
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print(f"saved {out}")


def centre_flux(field, d):
    """Mean of the two faces of each voxel normal to d: the flux at the voxel centre."""
    q = field.flux[d]
    m = q.shape[d] - 1
    return 0.5 * (np.take(q, range(m), axis=d) + np.take(q, range(1, m + 1), axis=d))


def plot_field() -> None:
    """Temperature and flux on the vertical slice through the pillar axis, reference geometry.

    The full cell is solved (no symmetry reduction) and drawn twice side by
    side; the second copy is the mirror image, which is the neighbouring cell
    of the periodic array.
    """
    n = N
    h = PITCH / n
    d = D_REF * PITCH
    labels, field = stack_field(PITCH, d, HEIGHT, SILICON, n)
    res = solve(D_REF)
    j = n // 2  # voxel row whose centre is h/2 from the pillar axis
    y_off = (j + 0.5) * h - PITCH / 2
    T = field.temperature[:, j, :]
    qx, qz = centre_flux(field, 0)[:, j, :], centre_flux(field, 2)[:, j, :]
    # Two cells: the cell and its mirror image in x.
    T = np.concatenate([T, T[::-1]], axis=0).T
    qx = np.concatenate([qx, -qx[::-1]], axis=0).T
    qz = np.concatenate([qz, qz[::-1]], axis=0).T
    nz = labels.shape[2]
    W, Ht = 2 * PITCH, nz * h
    xc, zc = (np.arange(2 * n) + 0.5) * h, (np.arange(nz) + 0.5) * h
    z1, z2 = SILICON, SILICON + HEIGHT

    fig = plt.figure(figsize=(9, 7.2), dpi=200, facecolor="white")
    ax = fig.add_axes((0.08, 0.08, 0.40, 0.80))
    cax = fig.add_axes((0.505, 0.08, 0.015, 0.80))
    ax_p = fig.add_axes((0.67, 0.08, 0.30, 0.80))

    im = ax.imshow(T, origin="lower", extent=(0, W, 0, Ht), cmap="inferno", vmin=0, vmax=1,
                   interpolation="nearest")
    ax.contour(xc, zc, T, levels=np.arange(0.05, 1.0, 0.05), colors="white", linewidths=0.6,
               alpha=0.6)
    speed = np.hypot(qx, qz)
    starts = [(x, h) for x in np.linspace(0.6, W - 0.6, 24)]
    ax.streamplot(xc, zc, qx, qz, start_points=np.array(starts), density=30,
                  color="#8be9ff", arrowsize=0.8, linewidth=0.5 + 2.0 * speed / speed.max(),
                  integration_direction="forward", broken_streamlines=False)
    stroke = [patheffects.withStroke(linewidth=2.4, foreground="black")]
    half = chord_half_width(d, None, y_off)
    for cx in (PITCH / 2, 3 * PITCH / 2):
        for xe in (cx - half, cx + half):
            ax.plot([xe, xe], [z1, z2], color="white", lw=1.0, path_effects=stroke)
    for z in (z1, z2):
        ax.axhline(z, color="white", lw=0.8, ls="--", alpha=0.8)
    for zt, txt in ((z1 / 2, "silicon"), ((z1 + z2) / 2, "bump layer"),
                    ((z2 + Ht) / 2, "silicon")):
        ax.text(0.8, zt, txt, color="white", fontsize=8.5, va="center",
                path_effects=[patheffects.withStroke(linewidth=2, foreground="black")])
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("z (µm)")
    ax.set_title("(a) Slice through the pillar axes", loc="left", fontsize=10)
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("(T − T_cold) / (T_hot − T_cold)")

    # (b) Temperature along z on the pillar axis and midway between pillars,
    # against the homogenized model's piecewise-linear profile.
    i_axis, i_gap = n // 2, 0
    Tf = field.temperature
    ax_p.plot(Tf[i_axis, j, :], zc, color=RED, lw=1.8, label="Resolved, on pillar axis")
    ax_p.plot(Tf[i_gap, j, :], zc, color=BLUE, lw=1.8,
              label="Resolved, midway between pillars")
    r_si = SILICON / K_SILICON
    r_lay = HEIGHT / res.kz_layer
    total = 2 * r_si + r_lay
    zz = [0, z1, z2, Ht]
    tt = [1, 1 - r_si / total, 1 - (r_si + r_lay) / total, 0]
    ax_p.plot(tt, zz, color="black", lw=1.2, ls="--", label="Homogenized (series)")
    for z in (z1, z2):
        ax_p.axhline(z, color="0.6", lw=0.8, ls=":")
    ax_p.set_ylim(0, Ht)
    ax_p.set_xlim(0, 1)
    ax_p.set_xlabel("(T − T_cold) / (T_hot − T_cold)")
    ax_p.set_ylabel("z (µm)")
    ax_p.set_title("(b) Temperature profiles", loc="left", fontsize=10)
    ax_p.grid(True, color="0.9", lw=0.6)
    ax_p.legend(frameon=False, fontsize=8, loc="upper right")

    fig.text(
        0.08, 0.955,
        f"Si {SILICON:.0f} µm / Cu pillars d = {d:.0f} µm in underfill, H = {HEIGHT:.0f} µm / "
        f"Si {SILICON:.0f} µm; pitch {PITCH:.0f} µm, {n} voxels/pitch. T = 1 at z = 0, "
        "T = 0 at the top.\nWhite lines: isotherms every 0.05. Blue lines: heat-flux "
        f"streamlines, width proportional to flux. Slice {y_off:.2f} µm from the axes.",
        fontsize=8.5, va="center",
    )
    out = IMG / "stack_field.png"
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
