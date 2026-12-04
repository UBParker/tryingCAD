"""Grid convergence of the in-plane conductivity of one circular pillar cell.

Every number here is for one pitch cell (20 um, the cell faces are symmetry
planes of the square array) one voxel thick in z, since the in-plane problem of
full-height pillars is two-dimensional. Copper 401 and underfill 0.5 W/(m K)
come from prochw.solver. The pillar diameters are the 15 of scripts/sweep.py,
d/p = 0.20 to 0.90.

Two measurements:

1. Refinement. The circle is voxelized afresh at 40, 80, 160, 320 (and, with
   --max-n 640, 640) voxels per pitch. Each grid has its own copper fraction
   f_voxel and is compared with references evaluated at that fraction. The
   error contains both the stair-stepped outline and the solver's field error.
2. Subdivision. The 40-per-pitch voxel mask is kept fixed and every voxel is
   split into 2x2, 4x4 and 8x8 equal sub-voxels (copper fraction unchanged).
   The geometry does not change, so the change in k_xy is the solver's own
   field discretisation error for that staircase geometry.

References for the in-plane conductivity of a square array of circular
cylinders, both evaluated at the grid's own copper fraction:

* series: the square-array series to f^12 of Godin 2012, eq. (76)
  (prochw.solver.square_array_series; citation in its docstring).
* exact: the untruncated Rayleigh multipole system, solved numerically here
  (rayleigh_conductivity below). The system is eq. (2.19) and the conductivity
  formula follows (2.4) of I. Andrianov and V. Mityushev 2017, "Exact and
  'exact' formulae in the theory of composites", arXiv:1708.02137v1
  (https://arxiv.org/abs/1708.02137), section 2.3, PDF pages 10 and 11; they
  credit the system to Rayleigh 1892 and Filshtinsky. Preprint, not
  peer-reviewed in this version. For a unit cell with periods 1 and i, one disk
  of radius r, f = pi r^2 and contrast rho = (k_c - k_m) / (k_c + k_m):

      alpha_l = rho * sum_m (-1)^m (l + m + 1)! / (l! (m + 1)!)
                    * S_(l+m+2) r^(2(m+1)) conj(alpha_m) + delta_l0,

  with lattice sums S_k = sum over P != 0 of P^(-k), S_2 = pi under the
  Eisenstein summation for the square and hexagonal lattices (stated in the
  same paper), and k_eff / k_m = 1 + 2 rho f Re(alpha_0). The factor
  2 rho f Re(alpha_0) is what reproduces the paper's own expansion (2.20),
  1 + 2 rho f + 2 rho^2 f^2 S_2 / pi + ..., at low order; the implementation is
  then checked against two printed results: for the square lattice it agrees
  with Godin's f^12 series to 1e-10 at f = 0.1, and for the hexagonal lattice
  with rho = 1 it reproduces the 27 printed coefficients of eq. (2.23) of the
  same paper (difference 1e-13 at f = 0.3); both checks are in
  tests/test_convergence_script.py. The lattice sums are real here, so the
  solution is real and the conjugate drops out. Truncation: even l, m up to
  RAYLEIGH_MAX_INDEX; the value changes by less than 1e-10 between 100 and 200
  at f = 0.64. The tables of Perrins, McKenzie and McPhedran 1979, "Transport
  properties of regular arrays of cylinders", Proc. R. Soc. Lond. A 369, 207
  to 225, doi:10.1098/rspa.1979.0160 (reference confirmed on Crossref), were
  not opened (the publisher refused the download) and are not used.

Run:
    uv run python scripts/convergence.py                    # up to 320 per pitch, about 15 s
    uv run python scripts/convergence.py --max-n 80 --max-sub 2   # quick, about 5 s
    uv run python scripts/convergence.py --max-n 640 --write
        # full tables, writes docs/convergence.txt and docs/img/convergence.png,
        # about 70 s on an idle laptop, several minutes under load: each of the 15 solves at 640 per pitch (410 000 unknowns,
        # Jacobi-preconditioned CG) takes 15 to 55 s depending on machine load
Timings go to stderr so the printed tables are reproducible.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import gammaln, zeta

from prochw.solver import (
    K_COPPER,
    K_UNDERFILL,
    effective_conductivity,
    square_array_series,
    voxelize_bump_layer,
)

PITCH = 20.0
K = {0: K_UNDERFILL, 1: K_COPPER}
D_OVER_P = tuple(float(x) for x in np.linspace(0.2, 0.9, 15))  # as in scripts/sweep.py
BASE_N = 40
ALL_N = (40, 80, 160, 320, 640)
ALL_SUB = (1, 2, 4, 8)
RAYLEIGH_MAX_INDEX = 200
ROOT = Path(__file__).resolve().parents[1]
TXT = ROOT / "docs" / "convergence.txt"
PNG = ROOT / "docs" / "img" / "convergence.png"
PLOT_D_OVER_P = (0.2, 0.5, 0.7, 0.85)


# Exact reference: Rayleigh's multipole system (see module docstring).


def _row_sum(z: complex, k: int, terms: int = 200) -> complex:
    """Sum over all integers n of (z + n)^(-k) for k >= 2 and Im z != 0.

    Lipschitz form of the k-th derivative of pi cot(pi z): for Im z > 0 the
    sum is (-2 pi i)^k / (k - 1)! * sum_{n >= 1} n^(k-1) q^n with
    q = exp(2 pi i z). Checked against direct summation in the tests.
    """
    if z.imag < 0:
        return (-1) ** k * _row_sum(-z, k, terms)
    q = np.exp(2j * np.pi * z)
    n = np.arange(1, terms + 1)
    return (-2j * np.pi) ** k / math.factorial(k - 1) * complex(np.sum(n ** (k - 1.0) * q**n))


def lattice_sum(k: int, w1: complex, w2: complex) -> complex:
    """S_k = sum over P = m1 w1 + m2 w2 != 0 of P^(-k), for k >= 3.

    Below k = 12 the rows of constant m2 are summed in closed form
    (_row_sum); from k = 12 on the direct sum over |m1|, |m2| <= 40 is
    converged to double precision.
    """
    if k < 3:
        raise ValueError("S_2 is conditionally convergent; use pi (Eisenstein summation)")
    if k >= 12:
        m = np.arange(-40, 41)
        p = (m[:, None] * w1 + m[None, :] * w2).ravel()
        p = p[np.abs(p) > 0].astype(complex)
        return complex(np.sum(p ** (-k)))
    t = w2 / w1
    s = 2 * zeta(k) if k % 2 == 0 else 0.0
    for m2 in range(1, 41):
        s += _row_sum(m2 * t, k) + _row_sum(-m2 * t, k)
    return complex(s / w1**k)


LATTICES = {
    "square": (1.0 + 0j, 1j),
    # Unit cell area 1, so f = pi r^2 as for the square lattice.
    "hexagonal": (
        math.sqrt(2 / math.sqrt(3)) + 0j,
        math.sqrt(2 / math.sqrt(3)) * complex(math.cos(math.pi / 3), math.sin(math.pi / 3)),
    ),
}
_SUMS: dict[tuple[str, int], float] = {}


def _sums(lattice: str, kmax: int) -> dict[int, float]:
    w1, w2 = LATTICES[lattice]
    out = {2: math.pi}
    for k in range(4, kmax + 1, 2):
        if (lattice, k) not in _SUMS:
            _SUMS[(lattice, k)] = lattice_sum(k, w1, w2).real
        out[k] = _SUMS[(lattice, k)]
    return out


def rayleigh_ratio(f: float, rho: float, lattice: str = "square", max_index: int = RAYLEIGH_MAX_INDEX) -> float:
    """k_eff / k_matrix for a lattice of disks at area fraction f, contrast rho."""
    r = math.sqrt(f / math.pi)
    idx = np.arange(0, max_index + 1, 2)  # odd orders decouple and vanish
    s = _sums(lattice, 2 * max_index + 2)
    l, m = np.meshgrid(idx, idx, indexing="ij")
    kk = l + m + 2
    s_kk = np.vectorize(s.__getitem__)(kk)
    log_c = gammaln(l + m + 2) - gammaln(l + 1) - gammaln(m + 2)
    # Scaled unknowns a_l = alpha_l r^l keep every entry bounded; m is even, so
    # (-1)^m = 1.
    a = np.eye(len(idx)) - rho * s_kk * np.exp(log_c + kk * math.log(r))
    b = np.zeros(len(idx))
    b[0] = 1.0
    alpha0 = np.linalg.solve(a, b)[0]
    return 1.0 + 2.0 * rho * f * alpha0


@lru_cache(maxsize=None)
def rayleigh_conductivity(fraction: float, k_matrix: float, k_cylinder: float) -> float:
    """In-plane conductivity of a square array of circular cylinders, untruncated."""
    rho = (k_cylinder - k_matrix) / (k_cylinder + k_matrix)
    return k_matrix * rayleigh_ratio(fraction, rho, "square")


# Solver runs.


def _solve_plane(mask: np.ndarray, n_per_pitch: int) -> float:
    return effective_conductivity(mask[:, :, None], K, axis=0, voxel_size=PITCH / n_per_pitch)


def circle_mask(d_over_p: float, n: int) -> np.ndarray:
    return voxelize_bump_layer(PITCH, d_over_p * PITCH, PITCH / n, 1, 1, n)[:, :, 0]


@dataclass
class Row:
    d_over_p: float
    n: int  # voxels per pitch (for subdivision: 40 * s)
    sub: int  # 1 for the refinement series
    f: float
    k: float

    @property
    def series(self) -> float:
        return square_array_series(self.f, K_UNDERFILL, K_COPPER)

    @property
    def exact(self) -> float:
        return rayleigh_conductivity(self.f, K_UNDERFILL, K_COPPER)


@dataclass
class Results:
    ns: tuple[int, ...]
    subs: tuple[int, ...]
    d_over_p: tuple[float, ...]
    refine: dict[tuple[float, int], Row] = field(default_factory=dict)
    subdiv: dict[tuple[float, int], Row] = field(default_factory=dict)


def compute(ns=ALL_N[:4], subs=ALL_SUB, d_over_p=D_OVER_P, log=None) -> Results:
    """Run both measurements. ``log`` gets one timing line per stage."""
    res = Results(tuple(ns), tuple(subs), tuple(d_over_p))
    for r in d_over_p:
        for n in ns:
            t0 = time.perf_counter()
            mask = circle_mask(r, n)
            res.refine[(r, n)] = Row(r, n, 1, float(mask.mean()), _solve_plane(mask, n))
            if log:
                log(f"refine d/p {r:.2f} n {n}: {time.perf_counter() - t0:.1f} s")
        base = circle_mask(r, BASE_N)
        for s in subs:
            t0 = time.perf_counter()
            mask = np.kron(base, np.ones((s, s), dtype=base.dtype))
            assert mask.mean() == base.mean()
            res.subdiv[(r, s)] = Row(r, BASE_N * s, s, float(mask.mean()), _solve_plane(mask, BASE_N * s))
            if log:
                log(f"subdivide d/p {r:.2f} {s}x{s}: {time.perf_counter() - t0:.1f} s")
    return res


# Derived quantities.


def _order(e1: float, e2: float) -> str:
    """Observed order log2(e1 / e2); '*' marks a sign change."""
    if e1 == 0 or e2 == 0:
        return f"{'-':>6}"
    p = math.log2(abs(e1) / abs(e2))
    return f"{p:5.2f}" + ("*" if e1 * e2 < 0 else " ")


def field_extrapolated(ks: list[float]) -> float:
    """Aitken extrapolation of the last three subdivision values (ratio-free)."""
    k1, k2, k3 = ks[-3:]
    r = (k2 - k1) / (k3 - k2)
    return k3 + (k3 - k2) / (r - 1)


def refinement_row_line(row: Row) -> str:
    return (
        f"{row.d_over_p:5.2f} {row.n:5d} {row.f:8.5f} {row.k:10.6f} {row.series:10.6f} "
        f"{row.exact:10.6f} {100 * (row.k / row.series - 1):+9.3f} {100 * (row.k / row.exact - 1):+9.3f}"
    )


def subdivision_row_line(row: Row) -> str:
    return f"{row.d_over_p:5.2f} {row.sub:3d}x{row.sub:<3d} {row.n:5d} {row.f:8.5f} {row.k:10.6f}"


def report(res: Results) -> str:
    out: list[str] = []
    p = out.append
    ns, subs = res.ns, res.subs
    p("Grid convergence of in-plane k_xy, one circular pillar cell, pitch 20 um, one voxel thick")
    p(f"copper {K_COPPER} W/(m K), underfill {K_UNDERFILL} W/(m K); k in W/(m K)")
    p("series = Godin 2012 eq. (76) to f^12; exact = untruncated Rayleigh system (Andrianov and")
    p("Mityushev 2017, arXiv:1708.02137, eq. (2.19)); both at the grid's own copper fraction f_voxel.")
    p("")
    p("Table 1. Refinement: circle voxelized at n voxels per pitch")
    p(f"{'d/p':>5} {'n':>5} {'f_voxel':>8} {'k_xy':>10} {'series':>10} {'exact':>10} {'vs ser %':>9} {'vs exa %':>9}")
    for r in res.d_over_p:
        for n in ns:
            p(refinement_row_line(res.refine[(r, n)]))
    p("")

    def wide(title: str, fn, fmt="{:+8.3f}"):
        p(title)
        p(f"{'d/p':>5} {'f_40':>7} " + " ".join(f"{n:>8d}" for n in ns))
        for r in res.d_over_p:
            vals = [fn(res.refine[(r, n)]) for n in ns]
            p(f"{r:5.2f} {res.refine[(r, ns[0])].f:7.4f} " + " ".join(fmt.format(v) for v in vals))
        p("")

    wide(
        "Table 2. Net error against the series, percent: 100 (k_xy / series(f_voxel) - 1)",
        lambda w: 100 * (w.k / w.series - 1),
    )
    wide(
        "Table 3. k_xy / series(f_voxel), as quoted in the README and tests",
        lambda w: w.k / w.series,
        "{:8.4f}",
    )
    wide(
        "Table 4. Net error against the exact solution, percent: 100 (k_xy / exact(f_voxel) - 1)",
        lambda w: 100 * (w.k / w.exact - 1),
    )

    nmax = ns[-1]
    p(f"Table 5. Where the series stops being reliable, at the finest grid ({nmax} per pitch)")
    p("series_low % = 100 (series / exact - 1) at f_voxel; the solver columns are percent")
    p(f"{'d/p':>5} {'f_voxel':>8} {'ser/exa %':>10} {'k/ser %':>9} {'k/exa %':>9}")
    for r in res.d_over_p:
        w = res.refine[(r, nmax)]
        p(
            f"{r:5.2f} {w.f:8.4f} {100 * (w.series / w.exact - 1):+10.3f} "
            f"{100 * (w.k / w.series - 1):+9.3f} {100 * (w.k / w.exact - 1):+9.3f}"
        )
    p("")

    p("Table 6. Subdivision: 40-per-pitch mask fixed, each voxel split s x s (n = 40 s)")
    p(f"{'d/p':>5} {'s x s':>7} {'n':>5} {'f_voxel':>8} {'k_xy':>10}")
    for r in res.d_over_p:
        for s in subs:
            p(subdivision_row_line(res.subdiv[(r, s)]))
    p("")

    if len(subs) >= 2:
        smax = subs[-1]
        p(f"Table 7. Field error of the 40-per-pitch geometry, percent")
        cols = [f"40 vs {s}x{s}" for s in subs[1:]]
        extra = len(subs) >= 3
        hdr = f"{'d/p':>5} {'f_voxel':>8} " + " ".join(f"{c:>11}" for c in cols)
        if extra:
            hdr += f" {'40 vs extr':>11}"
        p(f"100 (k_xy(1x1) / k_xy(s x s) - 1); 'extr' is the Aitken extrapolation of the last three")
        p(hdr)
        for r in res.d_over_p:
            ks = [res.subdiv[(r, s)].k for s in subs]
            line = f"{r:5.2f} {res.subdiv[(r, 1)].f:8.4f} " + " ".join(
                f"{100 * (ks[0] / k - 1):+11.3f}" for k in ks[1:]
            )
            if extra:
                line += f" {100 * (ks[0] / field_extrapolated(ks) - 1):+11.3f}"
            p(line)
        p("")

    if len(ns) >= 2:
        p("Table 8. Observed order of convergence, log2(e_n / e_2n); '*' marks a sign change")
        pairs = [f"{a}/{b}" for a, b in zip(ns, ns[1:])]
        p("net error against the series | net error against the exact solution")
        p(f"{'d/p':>5} " + " ".join(f"{c:>7}" for c in pairs) + "  | " + " ".join(f"{c:>7}" for c in pairs))
        for r in res.d_over_p:
            es = [res.refine[(r, n)].k / res.refine[(r, n)].series - 1 for n in ns]
            ex = [res.refine[(r, n)].k / res.refine[(r, n)].exact - 1 for n in ns]
            p(
                f"{r:5.2f} "
                + " ".join(f"{_order(a, b):>7}" for a, b in zip(es, es[1:]))
                + "  | "
                + " ".join(f"{_order(a, b):>7}" for a, b in zip(ex, ex[1:]))
            )
        p("")
    if len(subs) >= 3:
        p("Table 9. Observed order of the field error, log2 of successive k_xy differences")
        pairs = [f"{a}-{b}-{c}" for a, b, c in zip(subs, subs[1:], subs[2:])]
        p(f"{'d/p':>5} " + " ".join(f"{c:>8}" for c in pairs))
        for r in res.d_over_p:
            ks = [res.subdiv[(r, s)].k for s in subs]
            d = np.diff(ks)
            p(f"{r:5.2f} " + " ".join(f"{_order(a, b):>8}" for a, b in zip(d, d[1:])))
        p("")
    return "\n".join(out).rstrip() + "\n"


def plot(res: Results, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#c0392b", "#2471a3", "#1b2631", "#e67e22"]  # as in docs/img/sweep.png
    markers = ["o", "s", "^", "D"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8), dpi=200, facecolor="white", sharey=True)
    ns = np.array(res.ns)
    ns_sub = np.array([BASE_N * s for s in res.subs])
    for r, c, m in zip(PLOT_D_OVER_P, colors, markers):
        if not any(abs(r - x) < 1e-9 for x in res.d_over_p):
            continue
        rr = min(res.d_over_p, key=lambda x: abs(x - r))
        net = [res.refine[(rr, n)].k / res.refine[(rr, n)].exact - 1 for n in res.ns]
        ser = [res.refine[(rr, n)].k / res.refine[(rr, n)].series - 1 for n in res.ns]
        f40 = res.refine[(rr, res.ns[0])].f
        lab = f"d/p = {rr:.2f} (f = {f40:.3f})"
        ax1.plot(ns, np.abs(ser), color=c, lw=1.0, ls=":", zorder=2)
        last = res.refine[(rr, res.ns[-1])]
        gap = last.series / last.exact - 1
        if gap < -1e-3:
            ax1.annotate(f"the f^12 series is {100 * -gap:.1f} % low at f = {last.f:.3f},\n"
                         "so the dotted error stalls", (res.ns[-1], abs(ser[-1])), xytext=(0, 8),
                         textcoords="offset points", color=c, fontsize=8, ha="right", va="bottom")
        ax1.plot(ns, np.abs(net), marker=m, color=c, lw=1.6, ms=6, label=lab, zorder=3)
        ks = [res.subdiv[(rr, s)].k for s in res.subs]
        kx = field_extrapolated(ks)
        # The finest subdivision is used by the extrapolation, so it is not drawn.
        ax2.plot(ns_sub[:-1], np.abs(np.array(ks[:-1]) / kx - 1), marker=m, color=c, lw=1.6,
                 ms=6, label=lab, zorder=3)
    xs_sub = ns_sub[:-1]
    for ax, x, x0, y0, x1 in ((ax1, ns, 160.0, 1.0e-4, 640.0), (ax2, xs_sub, 40.0, 1.2e-3, 160.0)):
        ax.plot([x0, x1], [y0, y0 * x0 / x1], color="0.45", lw=1.2, ls="--", zorder=1)
        xm = math.sqrt(x0 * x1)
        ax.annotate("first order (slope -1)", (xm, y0 * x0 / xm), xytext=(-4, -4),
                    textcoords="offset points", color="0.3", fontsize=8.5, ha="right", va="top")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels([str(int(v)) for v in x])
        ax.minorticks_off()
        ax.grid(True, which="major", color="0.9", lw=0.6)
    ax1.set_ylim(2e-5, 3e-2)
    ax2.set_xlim(32, 200)
    ax1.set_title("Net error: circle voxelized afresh at each grid, k above the limit\n"
                  "solid: against the exact solution; dotted: against the f^12 series", fontsize=9.5)
    ax2.set_title("Field error: 40-per-pitch staircase held fixed, k below the limit\n"
                  "each voxel split s x s; against the value extrapolated from 2x2, 4x4, 8x8",
                  fontsize=9.5)
    ax1.set_xlabel("Voxels per pitch")
    ax2.set_xlabel("Voxels per pitch after subdivision (40 s)")
    ax1.set_ylabel("|relative error| of in-plane k_xy")
    ax1.legend(loc="lower left", frameon=False, fontsize=8.5)
    fig.suptitle("Grid convergence of in-plane conductivity, Cu pillar cell in underfill", fontsize=11)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.83, bottom=0.12, wspace=0.08)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--max-n", type=int, default=320, choices=ALL_N,
                    help="finest voxels per pitch in the refinement series (640 adds about a minute)")
    ap.add_argument("--max-sub", type=int, default=8, choices=ALL_SUB,
                    help="finest subdivision of the 40-per-pitch voxels")
    ap.add_argument("--write", action="store_true",
                    help=f"also write {TXT.relative_to(ROOT)} and {PNG.relative_to(ROOT)}")
    args = ap.parse_args(argv)
    ns = tuple(n for n in ALL_N if n <= args.max_n)
    subs = tuple(s for s in ALL_SUB if s <= args.max_sub)
    t0 = time.perf_counter()
    res = compute(ns, subs, log=lambda s: print(s, file=sys.stderr, flush=True))
    text = report(res)
    print(text, end="")
    print(f"total {time.perf_counter() - t0:.0f} s", file=sys.stderr)
    if args.write:
        TXT.write_text(text)
        plot(res, PNG)
        print(f"wrote {TXT} and {PNG}", file=sys.stderr)


if __name__ == "__main__":
    main()
