"""Synthetic dataset of bump layers and their effective conductivity tensors.

``make_records`` turns a list of seeds into one flat record per sample: the
sampled parameters, dimensionless inputs derived from them, the voxel grid, the
solved kx, ky and kz, the analytic references for that sample, solver
diagnostics, timings and the code version. A failure in one sample is caught
and recorded in its record; the batch continues.

One pitch cell is solved instead of the rows x cols patch. The patch has
insulated side walls and fixed-temperature ends. When the pillar cross-section
is mirror-symmetric about both cell axes (a circle, or a regular polygon with
an even number of sides in this package's orientation), every cell face normal
to the drive is isothermal and every face along it carries no flux, so the
patch is a set of identical cells in series and in parallel and its
conductivity equals one cell's. This holds on the voxel grid as well: across a
cell boundary the two voxels are mirror images, so the harmonic-mean face
conductance equals the two half-cell conductances in series that a Dirichlet
face would give. For odd polygons the full patch is solved. Both samplers in
this module draw circles, so rows and cols are recorded but cannot change the
outputs (``tests/test_dataset.py::test_one_cell_equals_full_patch`` checks it).

Resolution along z: ``voxelize_layer`` represents each segment by the voxel
layers whose centres it contains, so a 1 to 2 um pad or a few-um cap gains or
loses up to one voxel layer, and kz jumps by several percent from one
resolution to the next instead of converging. ``sample_capped_aligned_params``
therefore moves the layer height, cap thickness and pad thickness of
``sample_capped_params`` to whole multiples of pitch / ``ALIGN_VOXELS_PER_PITCH``.
At any resolution that is a multiple of that number, every segment boundary is
a voxel face and the solved geometry along z is exactly the recorded one.
"""

from __future__ import annotations

import csv
import functools
import math
import subprocess
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from importlib import metadata
from pathlib import Path

import numpy as np

from prochw.bumps import (
    CAP_TO_HEIGHT_RANGE,
    COLS_RANGE,
    COPPER,
    DIAMETER_TO_PITCH_RANGE,
    HEIGHT_TO_PITCH_RANGE,
    PAD_MAX_TO_PITCH,
    PAD_THICKNESS_RANGE_UM,
    PAD_TO_DIAMETER_RANGE,
    PITCH_RANGE_UM,
    ROWS_RANGE,
    SOLDER,
    UNDERFILL,
    BumpLayerParams,
    bump_segments,
    sample_capped_params,
    sample_params,
)
from prochw.solver import (
    DEFAULT_K_BY_LABEL,
    DIRECT_MAX_UNKNOWNS,
    conduction_field,
    hashin_shtrikman_2d,
    insulated_columns_estimate,
    isothermal_planes_estimate,
    parallel_bound,
    series_bound,
    voxelize_layer,
)

# Layer height, cap and pad thickness of the aligned sampler are whole multiples
# of pitch / 40, so the dataset must be solved at 40, 80, ... voxels per pitch.
# A pad of 1 to 2 um is then 2 to 5 such units, the height 40 to 44 and the cap
# 4 to 17. A pitch / 20 grid was tried first: it left the height 3 levels and
# the pad 3 levels (1 to 3 units), too coarse to train on.
ALIGN_VOXELS_PER_PITCH = 40

# Default resolution of the dataset. A discretisation choice; the measured
# change from this resolution to twice it is DISCRETISATION_ERROR below.
DEFAULT_VOXELS_PER_PITCH = 40

# Measured by scripts/dataset_resolution.py on seeds 0 to 4 of each sampler:
# the relative change of each output from 40 to 80 voxels per pitch, median and
# largest. The largest (seed 3) comes from the stair-stepped circle: its voxel
# copper fraction differs from the closed form by a few percent, which moves kz
# one for one; against the voxel fractions recorded in each row the error is
# smaller (kz of full-height pillars equals the parallel mean exactly).
DISCRETISATION_ERROR = {
    "plain": {"kx": {"median": 0.0041, "max": 0.0192},
              "kz": {"median": 0.0028, "max": 0.0430}},
    "capped": {"kx": {"median": 0.0017, "max": 0.0160},
               "kz": {"median": 0.0035, "max": 0.0427}},
}

# The 2D Hashin-Shtrikman lower bound may be undercut on coarse grids. The
# largest measured shortfall over every circle mask is 0.65 % at 10 voxels per
# pitch and 0.04 % at 40 (tests/test_solver.py); the coarser figure is used.
HS_LOWER_ALLOWANCE = 0.0065

K = DEFAULT_K_BY_LABEL

SAMPLERS: dict[str, Callable[[int], BumpLayerParams]] = {}


def _count_in_ratio(length: float, unit: float, total: int, lo: float, hi: float) -> int:
    """Nearest whole number of ``unit`` to ``length``, kept within [lo, hi] * total."""
    n = round(length / unit)
    n_lo = math.ceil(lo * total - 1e-9)
    n_hi = math.floor(hi * total + 1e-9)
    return min(max(n, n_lo), n_hi)


def align_to_grid(params: BumpLayerParams, units_per_pitch: int) -> BumpLayerParams:
    """Move height, cap and pad thickness to whole multiples of pitch / ``units_per_pitch``.

    Height stays within ``HEIGHT_TO_PITCH_RANGE`` of the pitch and the cap
    within ``CAP_TO_HEIGHT_RANGE`` of the height; a pad keeps at least one unit.
    The pitch, diameters, rows and columns are unchanged.
    """
    v = params.pitch_um / units_per_pitch
    nz = _count_in_ratio(params.height_um, v, units_per_pitch, *HEIGHT_TO_PITCH_RANGE)
    n_cap = 0
    if params.cap_height_um > 0:
        n_cap = _count_in_ratio(params.cap_height_um, v, nz, *CAP_TO_HEIGHT_RANGE)
    n_pad = max(1, round(params.pad_thickness_um / v)) if params.pad_thickness_um > 0 else 0
    return replace(
        params, height_um=nz * v, cap_height_um=n_cap * v, pad_thickness_um=n_pad * v
    )


def sample_capped_aligned_params(seed: int) -> BumpLayerParams:
    """``sample_capped_params(seed)`` with z lengths on the pitch / 40 grid (``align_to_grid``).

    The move is at most half a unit, 0.19 to 0.25 um, so a pad can land up to
    that far outside the illustrative 1 to 2 um range. The recorded parameters
    are the moved ones, which are what is solved.
    """
    return align_to_grid(sample_capped_params(seed), ALIGN_VOXELS_PER_PITCH)


SAMPLERS.update(
    plain=sample_params,
    capped=sample_capped_aligned_params,
    capped_unaligned=sample_capped_params,
)

# Ranges and their sources, as recorded in prochw.bumps (see docs/sources.md).
PARAMETER_SOURCES = {
    "pitch_um": {
        "range": PITCH_RANGE_UM,
        "unit": "um",
        "source": "Vinci research page on thermal and warpage analysis of 2.5D HBM "
        "packages, 'micro-bump arrays (~15-20 um pitch)'",
        "url": "https://www.getvinci.ai/research/deterministic-solver-accurate-thermal-"
        "and-warpage-analysis-at-manufacturing-resolution-for-advanced-2-5d-hbm-packages/",
        "source_type": "vendor page, not peer-reviewed",
    },
    "diameter_over_pitch": {
        "range": DIAMETER_TO_PITCH_RANGE,
        "unit": "1",
        "source": "lower end De Vos et al. 2011, IEEE 61st ECTC, 10 um bumps at 20 um "
        "pitch; upper end LaPedus 2019, Semiconductor Engineering, 11 to 12 um pillar "
        "at 20 um pitch",
        "url": "https://doi.org/10.1109/ECTC.2011.5898486 ; "
        "https://semiengineering.com/the-race-to-next-gen",
        "source_type": "conference paper; trade press",
    },
    "height_over_pitch": {
        "range": HEIGHT_TO_PITCH_RANGE,
        "unit": "1",
        "source": "LaPedus 2021, Semiconductor Engineering, quoting Onto Innovation; "
        "as-plated pillar heights, not the bonded gap",
        "url": "https://semiengineering.com/scaling-bump-pitches-in-advanced-packaging",
        "source_type": "trade press",
    },
    "rows": {"range": ROWS_RANGE, "unit": "1", "source": "illustrative, no source",
             "url": "", "source_type": "illustrative"},
    "cols": {"range": COLS_RANGE, "unit": "1", "source": "illustrative, no source",
             "url": "", "source_type": "illustrative"},
    "cap_over_height": {
        "range": CAP_TO_HEIGHT_RANGE,
        "unit": "1",
        "source": "upper end Hsiao, Trigg and Chai 2015, IEEE TCPMT 5(3) 314, 12 um Sn "
        "on a 20 um Cu pillar (0.375); lower end illustrative",
        "url": "https://doi.org/10.1109/TCPMT.2015.2398416",
        "source_type": "journal paper (author manuscript); lower end illustrative",
    },
    "pad_diameter_over_diameter": {
        "range": PAD_TO_DIAMETER_RANGE,
        "unit": "1",
        "source": f"illustrative, no source; capped at {PAD_MAX_TO_PITCH} of the pitch",
        "url": "",
        "source_type": "illustrative",
    },
    "pad_thickness_um": {
        "range": PAD_THICKNESS_RANGE_UM,
        "unit": "um",
        "source": "illustrative, no source",
        "url": "",
        "source_type": "illustrative",
    },
}
SAMPLER_PARAMETERS = {
    "plain": ["pitch_um", "diameter_over_pitch", "height_over_pitch", "rows", "cols"],
}
SAMPLER_PARAMETERS["capped"] = SAMPLER_PARAMETERS["plain"] + [
    "cap_over_height", "pad_diameter_over_diameter", "pad_thickness_um",
]
SAMPLER_PARAMETERS["capped_unaligned"] = SAMPLER_PARAMETERS["capped"]

# Inputs the dead-input test can change, in the sampler's own coordinates
# (what the sampler draws), plus "scale", which multiplies every length.
INPUT_RANGES = {
    "pitch_um": PITCH_RANGE_UM,
    "d_over_p": DIAMETER_TO_PITCH_RANGE,
    "h_over_p": HEIGHT_TO_PITCH_RANGE,
    "rows": ROWS_RANGE,
    "cols": COLS_RANGE,
    "cap_over_h": CAP_TO_HEIGHT_RANGE,
    "pad_d_over_d": PAD_TO_DIAMETER_RANGE,
    "pad_t_um": PAD_THICKNESS_RANGE_UM,
    "scale": (0.75, 1.3),
}
SAMPLER_INPUTS = {
    "plain": ["pitch_um", "d_over_p", "h_over_p", "rows", "cols", "scale"],
}
SAMPLER_INPUTS["capped"] = SAMPLER_INPUTS["plain"][:-1] + [
    "cap_over_h", "pad_d_over_d", "pad_t_um", "scale",
]
SAMPLER_INPUTS["capped_unaligned"] = SAMPLER_INPUTS["capped"]

# Schema: name, type, description. Every record has exactly these keys.
COLUMNS: list[tuple[str, str, str]] = [
    ("seed", "int", "seed passed to the sampler"),
    ("sampler", "str", "sampler name"),
    ("status", "str", "ok, or error when the sample failed"),
    ("error_class", "str", "exception class of a failed sample"),
    ("error_message", "str", "exception message of a failed sample"),
    ("pitch_um", "float", "sampled pitch, um"),
    ("diameter_um", "float", "sampled pillar diameter, um"),
    ("height_um", "float", "sampled layer height, um"),
    ("rows", "int", "sampled rows (recorded; one cell is solved)"),
    ("cols", "int", "sampled columns (recorded; one cell is solved)"),
    ("sides", "int", "polygon sides, empty for a circle"),
    ("cap_height_um", "float", "solder cap thickness, um"),
    ("pad_diameter_um", "float", "pad diameter, um; nan when there is no pad"),
    ("pad_thickness_um", "float", "pad thickness (each of two pads), um"),
    ("d_over_p", "float", "diameter / pitch"),
    ("h_over_p", "float", "height / pitch"),
    ("cap_over_h", "float", "cap thickness / height"),
    ("pad_d_over_d", "float", "pad diameter / pillar diameter; nan without pads"),
    ("pad_d_over_p", "float", "pad diameter / pitch; nan without pads"),
    ("pad_t_over_h", "float", "pad thickness / height"),
    ("pad_t_over_p", "float", "pad thickness / pitch"),
    ("f_cu_exact", "float", "copper volume fraction, closed form"),
    ("f_sn_exact", "float", "solder volume fraction, closed form"),
    ("f_cu_voxel", "float", "copper volume fraction in the voxel grid"),
    ("f_sn_voxel", "float", "solder volume fraction in the voxel grid"),
    ("voxels_per_pitch", "int", "cubic voxels per pitch"),
    ("voxel_um", "float", "voxel edge, um"),
    ("nx", "int", "grid size along x"),
    ("ny", "int", "grid size along y"),
    ("nz", "int", "grid size along z"),
    ("cells_solved", "str", "1x1 when one pitch cell stands for the patch, else rows x cols"),
    ("z_aligned", "bool", "every segment boundary lies on a voxel face"),
    ("cap_voxels", "int", "voxel layers in the solder cap"),
    ("pad_voxels", "int", "voxel layers in each pad"),
    ("kx", "float", "effective conductivity along x, W/(m K)"),
    ("ky", "float", "effective conductivity along y, W/(m K)"),
    ("kz", "float", "effective conductivity along z (through the layer), W/(m K)"),
    ("k_parallel", "float", "parallel (arithmetic) mean at voxel fractions, upper Wiener bound"),
    ("k_harmonic", "float", "harmonic mean at voxel fractions, lower Wiener bound"),
    ("kx_columns", "float", "insulated-lines estimate along x, a lower bound on the grid"),
    ("kx_planes", "float", "isothermal-planes estimate along x, an upper bound on the grid"),
    ("ky_columns", "float", "insulated-lines estimate along y, a lower bound on the grid"),
    ("ky_planes", "float", "isothermal-planes estimate along y, an upper bound on the grid"),
    ("kz_columns", "float", "insulated-columns estimate along z, a lower bound on the grid"),
    ("kz_planes", "float", "isothermal-planes estimate along z, an upper bound on the grid"),
    ("hs_lower", "float", "2D Hashin-Shtrikman lower bound on kx; nan where it does not apply"),
    ("hs_upper", "float", "2D Hashin-Shtrikman upper bound on kx; nan where it does not apply"),
    ("kx_over_hs_lower", "float", "kx / hs_lower"),
    ("kx_position", "float", "(kx - kx_columns) / (kx_planes - kx_columns)"),
    ("kz_position", "float", "(kz - kz_columns) / (kz_planes - kz_columns); nan when equal"),
    ("kz_over_parallel", "float", "kz / k_parallel"),
    ("anisotropy", "float", "kz / kx"),
    ("solver_method", "str", "direct (sparse LU) or cg (Jacobi preconditioned, rtol 1e-11)"),
    ("unknowns", "int", "unknowns per solve"),
    ("flux_imbalance_x", "float", "|q_in - q_out| / q_in through the driven faces, x solve"),
    ("flux_imbalance_y", "float", "same, y solve"),
    ("flux_imbalance_z", "float", "same, z solve"),
    ("t_generate_s", "float", "wall time to sample and voxelize and evaluate references, s"),
    ("t_solve_s", "float", "wall time of the three solves, s"),
    ("package_version", "str", "prochw version"),
    ("git_commit", "str", "git commit of the code, empty outside a checkout"),
]
COLUMN_NAMES = [c[0] for c in COLUMNS]
COLUMN_TYPES = {c[0]: c[1] for c in COLUMNS}
TIMING_FIELDS = ("t_generate_s", "t_solve_s")
OUTPUTS = ("kx", "ky", "kz")


@functools.lru_cache(maxsize=1)
def code_version() -> dict:
    """Package version and, when the package sits in a git checkout, its commit."""
    try:
        version = metadata.version("prochw")
    except metadata.PackageNotFoundError:
        version = ""
    commit, dirty = "", None
    here = Path(__file__).resolve().parent
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True, timeout=10
        )
        if out.returncode == 0:
            commit = out.stdout.strip()
            st = subprocess.run(
                ["git", "status", "--porcelain", "--untracked-files=no"],
                cwd=here, capture_output=True, text=True, timeout=10,
            )
            dirty = bool(st.stdout.strip()) if st.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        pass
    return {"package_version": version, "git_commit": commit, "git_dirty": dirty}


def one_cell_is_exact(params: BumpLayerParams) -> bool:
    """True when one pitch cell gives the patch's conductivity (see module docstring)."""
    return params.sides is None or params.sides % 2 == 0


def _area(diameter: float, sides: int | None) -> float:
    if sides is None:
        return math.pi * diameter**2 / 4
    r = diameter / 2
    return sides / 2 * r**2 * math.sin(2 * math.pi / sides)


def exact_fractions(params: BumpLayerParams) -> tuple[float, float]:
    """Copper and solder volume fractions of the layer, closed form, from ``bump_segments``."""
    cell = params.pitch_um**2 * params.height_um
    vol = {COPPER: 0.0, SOLDER: 0.0}
    for s in bump_segments(params):
        vol[s.material] += _area(s.diameter_um, params.sides) * (s.z1_um - s.z0_um)
    return vol[COPPER] / cell, vol[SOLDER] / cell


def z_aligned(params: BumpLayerParams, n_per_pitch: int) -> bool:
    """True when every segment boundary falls on a voxel face of ``voxelize_layer``."""
    nz = max(1, int(round(params.height_um / (params.pitch_um / n_per_pitch))))
    for s in bump_segments(params):
        for z in (s.z0_um, s.z1_um):
            k = z * nz / params.height_um
            if abs(k - round(k)) > 1e-6:
                return False
    return True


def solve_cell(
    params: BumpLayerParams, n_per_pitch: int, labels: np.ndarray | None = None
) -> dict:
    """kx, ky, kz of ``params`` as given (its rows x cols) with flux-balance diagnostics.

    Uses ``conduction_field``, which solves exactly as ``effective_conductivity``
    and also returns the boundary fluxes. The solver does not expose CG
    iterations or residuals; the relative difference between heat in and heat
    out through the two driven faces is recorded instead.
    """
    if labels is None:
        labels = voxelize_layer(params, n_per_pitch)
    h = params.pitch_um / n_per_pitch
    out = {}
    for axis, name in enumerate("xyz"):
        f = conduction_field(labels, K, axis, h)
        q = f.flux[axis]
        q_in = float(np.take(q, 0, axis=axis).sum())
        q_out = float(np.take(q, -1, axis=axis).sum())
        out[f"k{name}"] = f.conductivity
        out[f"flux_imbalance_{name}"] = abs(q_in - q_out) / abs(q_in)
    return out


def _empty_record() -> dict:
    defaults = {"int": None, "float": math.nan, "str": "", "bool": None}
    return {name: defaults[t] for name, t, _ in COLUMNS}


def _input_fields(params: BumpLayerParams) -> dict:
    p, d, h = params.pitch_um, params.diameter_um, params.height_um
    t = params.pad_thickness_um
    has_pad = t > 0
    pad_d = (d if params.pad_diameter_um is None else params.pad_diameter_um) if has_pad else None
    f_cu, f_sn = exact_fractions(params)
    return {
        "pitch_um": p,
        "diameter_um": d,
        "height_um": h,
        "rows": params.rows,
        "cols": params.cols,
        "sides": params.sides,
        "cap_height_um": float(params.cap_height_um),
        "pad_diameter_um": math.nan if pad_d is None else float(pad_d),
        "pad_thickness_um": float(t),
        "d_over_p": d / p,
        "h_over_p": h / p,
        "cap_over_h": params.cap_height_um / h,
        "pad_d_over_d": math.nan if pad_d is None else pad_d / d,
        "pad_d_over_p": math.nan if pad_d is None else pad_d / p,
        "pad_t_over_h": t / h,
        "pad_t_over_p": t / p,
        "f_cu_exact": f_cu,
        "f_sn_exact": f_sn,
    }


def _two_phase_z_invariant(params: BumpLayerParams) -> bool:
    segs = bump_segments(params)
    return all(s.material == COPPER and s.diameter_um == segs[0].diameter_um for s in segs)


def _reference_fields(params: BumpLayerParams, labels: np.ndarray) -> dict:
    fr = {lab: float(np.mean(labels == lab)) for lab in (UNDERFILL, COPPER, SOLDER)}
    fractions = [fr[UNDERFILL], fr[COPPER], fr[SOLDER]]
    ks = [K[UNDERFILL], K[COPPER], K[SOLDER]]
    rec = {
        "f_cu_voxel": fr[COPPER],
        "f_sn_voxel": fr[SOLDER],
        "k_parallel": parallel_bound(fractions, ks),
        "k_harmonic": series_bound(fractions, ks),
    }
    for axis, name in enumerate("xyz"):
        rec[f"k{name}_columns"] = insulated_columns_estimate(labels, K, axis)
        rec[f"k{name}_planes"] = isothermal_planes_estimate(labels, K, axis)
    isotropic = params.sides is None or params.sides % 4 == 0
    if _two_phase_z_invariant(params) and isotropic:
        rec["hs_lower"], rec["hs_upper"] = hashin_shtrikman_2d(fr[COPPER], K[UNDERFILL], K[COPPER])
    return rec


def _grid_fields(params: BumpLayerParams, solved: BumpLayerParams, labels, n: int) -> dict:
    centre = labels[labels.shape[0] // 2, labels.shape[1] // 2, :]
    t = params.pad_thickness_um
    nz = labels.shape[2]
    zc = (np.arange(nz) + 0.5) * params.height_um / nz  # as in voxelize_layer
    pad_voxels = int(np.sum(zc < t)) if t > 0 else 0
    unknowns = int(labels.size)
    return {
        "voxels_per_pitch": n,
        "voxel_um": params.pitch_um / n,
        "nx": int(labels.shape[0]),
        "ny": int(labels.shape[1]),
        "nz": int(labels.shape[2]),
        "cells_solved": f"{solved.rows}x{solved.cols}",
        "z_aligned": z_aligned(params, n),
        "cap_voxels": int(np.sum(centre == SOLDER)),
        "pad_voxels": pad_voxels,
        "unknowns": unknowns,
        "solver_method": "direct" if unknowns <= DIRECT_MAX_UNKNOWNS else "cg",
    }


def _ratio(a: float, b: float) -> float:
    return a / b if b != 0 and math.isfinite(b) else math.nan


def make_record(seed: int, n_per_pitch: int, sampler: str | Callable = "plain") -> dict:
    """One record for ``seed``. Never raises for a failure inside the sample."""
    fn, name = _resolve_sampler(sampler)
    rec = _empty_record()
    rec.update(seed=int(seed), sampler=name, **_version_fields())
    t0 = time.perf_counter()
    stage = "generate"
    try:
        params = fn(seed)
        rec.update(_input_fields(params))
        solved = replace(params, rows=1, cols=1) if one_cell_is_exact(params) else params
        labels = voxelize_layer(solved, n_per_pitch)
        rec.update(_grid_fields(params, solved, labels, n_per_pitch))
        rec.update(_reference_fields(params, labels))
        t1 = time.perf_counter()
        rec["t_generate_s"] = t1 - t0
        stage = "solve"
        rec.update(solve_cell(solved, n_per_pitch, labels))
        rec["t_solve_s"] = time.perf_counter() - t1
        rec["kx_over_hs_lower"] = _ratio(rec["kx"], rec["hs_lower"])
        rec["kx_position"] = _ratio(rec["kx"] - rec["kx_columns"], rec["kx_planes"] - rec["kx_columns"])
        gap = rec["kz_planes"] - rec["kz_columns"]
        rec["kz_position"] = (rec["kz"] - rec["kz_columns"]) / gap if gap > 1e-12 * rec["kz_planes"] else math.nan
        rec["kz_over_parallel"] = _ratio(rec["kz"], rec["k_parallel"])
        rec["anisotropy"] = _ratio(rec["kz"], rec["kx"])
        rec["status"] = "ok"
    except Exception as exc:  # recorded per sample; the batch continues
        elapsed = time.perf_counter() - t0
        if stage == "generate":
            rec["t_generate_s"] = elapsed
        else:
            rec["t_solve_s"] = elapsed - rec["t_generate_s"]
        for key in OUTPUTS:
            rec[key] = math.nan
        rec.update(status="error", error_class=type(exc).__name__, error_message=str(exc))
    return rec


def _version_fields() -> dict:
    v = code_version()
    return {"package_version": v["package_version"], "git_commit": v["git_commit"]}


def _resolve_sampler(sampler: str | Callable) -> tuple[Callable, str]:
    if isinstance(sampler, str):
        return SAMPLERS[sampler], sampler
    return sampler, getattr(sampler, "__name__", "custom")


def _record_job(args: tuple) -> dict:
    return make_record(*args)


def make_records(
    seeds: Iterable[int],
    n_per_pitch: int = DEFAULT_VOXELS_PER_PITCH,
    sampler: str | Callable = "plain",
    workers: int = 1,
) -> list[dict]:
    """One record per seed, in seed order. ``workers`` > 1 needs a sampler name.

    Same seeds, resolution and sampler give the same records apart from the
    fields in ``TIMING_FIELDS``, whatever ``workers`` is.
    """
    seeds = [int(s) for s in seeds]
    if workers > 1 and isinstance(sampler, str):
        with ProcessPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(_record_job, [(s, n_per_pitch, sampler) for s in seeds],
                                 chunksize=1))
    return [make_record(s, n_per_pitch, sampler) for s in seeds]


# Dead-input test.


def coordinates(params: BumpLayerParams) -> dict:
    """The sampler's own coordinates of ``params`` (see ``INPUT_RANGES``)."""
    p, d, h = params.pitch_um, params.diameter_um, params.height_um
    pad_d = params.pad_diameter_um
    return {
        "pitch_um": p,
        "d_over_p": d / p,
        "h_over_p": h / p,
        "rows": params.rows,
        "cols": params.cols,
        "cap_over_h": params.cap_height_um / h,
        "pad_d_over_d": None if pad_d is None else pad_d / d,
        "pad_t_um": params.pad_thickness_um,
        "sides": params.sides,
    }


def from_coordinates(c: Mapping) -> BumpLayerParams:
    p = c["pitch_um"]
    d = c["d_over_p"] * p
    h = c["h_over_p"] * p
    pad_d = None if c["pad_d_over_d"] is None else c["pad_d_over_d"] * d
    return BumpLayerParams(
        pitch_um=p, diameter_um=d, height_um=h, rows=int(c["rows"]), cols=int(c["cols"]),
        sides=c["sides"], cap_height_um=c["cap_over_h"] * h,
        pad_diameter_um=pad_d, pad_thickness_um=c["pad_t_um"],
    )


def with_input(
    params: BumpLayerParams, name: str, value: float, align: int | None = None
) -> BumpLayerParams:
    """``params`` with one sampler coordinate set to ``value``, all others held.

    ``name="scale"`` multiplies every length (pitch and pad thickness; the
    ratios are held) by ``value``. With ``align``, z lengths are then moved to
    the pitch / ``align`` grid as the aligned sampler does.
    """
    c = coordinates(params)
    if name == "scale":
        c["pitch_um"] *= value
        c["pad_t_um"] *= value
    else:
        if name not in c:
            raise KeyError(name)
        c[name] = value
    out = from_coordinates(c)
    return align_to_grid(out, align) if align else out


def dead_input_change(
    params: BumpLayerParams,
    name: str,
    values: Sequence[float],
    n_per_pitch: int,
    align: int | None = None,
) -> dict:
    """Largest relative change of kx, ky, kz when input ``name`` takes each of ``values``.

    Everything else is held at ``params`` (in the sampler's coordinates). For
    rows and cols the full patch is solved, both for ``params`` and for each
    changed value, so that the test does not assume what it tests; for every
    other input one pitch cell is solved.
    """
    full = name in ("rows", "cols")

    def solve(pp: BumpLayerParams) -> dict:
        target = pp if full else replace(pp, rows=1, cols=1)
        return solve_cell(target, n_per_pitch)

    base_params = align_to_grid(params, align) if align else params
    base = solve(base_params)
    change = {k: 0.0 for k in OUTPUTS}
    for v in values:
        r = solve(with_input(base_params, name, v, align))
        for k in OUTPUTS:
            change[k] = max(change[k], abs(r[k] - base[k]) / abs(base[k]))
    return change


# Table and manifest.


def _format(value, kind: str) -> str:
    if value is None:
        return ""
    if kind == "float":
        return repr(float(value))
    if kind == "bool":
        return "true" if value else "false"
    return str(value)


def _parse(text: str, kind: str):
    if kind == "str":
        return text
    if text == "":
        return math.nan if kind == "float" else None
    if kind == "float":
        return float(text)
    if kind == "int":
        return int(text)
    if kind == "bool":
        return text == "true"
    raise ValueError(kind)


def write_csv(records: Sequence[Mapping], path: str | Path) -> None:
    """Write records with the columns of ``COLUMNS``; floats as Python repr, so exact."""
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(COLUMN_NAMES)
        for r in records:
            w.writerow([_format(r[name], COLUMN_TYPES[name]) for name in COLUMN_NAMES])


def read_csv(path: str | Path) -> list[dict]:
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    header = rows[0]
    return [{h: _parse(v, COLUMN_TYPES[h]) for h, v in zip(header, row)} for row in rows[1:]]


def build_manifest(
    records: Sequence[Mapping],
    sampler_name: str,
    voxels_per_pitch: int,
    wall_time_s: float,
    workers: int = 1,
    extra: Mapping | None = None,
) -> dict:
    ok = [r for r in records if r["status"] == "ok"]
    failed = [r for r in records if r["status"] != "ok"]
    per_sample = [r["t_generate_s"] + (0.0 if math.isnan(r["t_solve_s"]) else r["t_solve_s"])
                  for r in records]
    version = code_version()
    params = SAMPLER_PARAMETERS.get(sampler_name)
    if voxels_per_pitch == DEFAULT_VOXELS_PER_PITCH and sampler_name in DISCRETISATION_ERROR:
        err = DISCRETISATION_ERROR[sampler_name]
    else:
        err = "not measured at this resolution; see scripts/dataset_resolution.py"
    manifest = {
        "sampler": sampler_name,
        "parameters": {k: PARAMETER_SOURCES[k] for k in params} if params else {},
        "seeds": [r["seed"] for r in records],
        "resolution": {
            "voxels_per_pitch": voxels_per_pitch,
            "kind": "discretisation choice",
            "expected_relative_error": err,
            "aligned_z_grid_units_per_pitch": ALIGN_VOXELS_PER_PITCH
            if sampler_name == "capped" else None,
        },
        "solved_domain": "one pitch cell, exact for circular and even-sided pillars "
        "(see prochw.dataset)",
        "materials_W_per_mK": {"underfill": K[UNDERFILL], "copper": K[COPPER],
                               "solder": K[SOLDER]},
        "code": {**version, "parquet": "not written: needs pyarrow or fastparquet"},
        "counts": {"total": len(records), "ok": len(ok), "failed": len(failed)},
        "failures_by_class": dict(Counter(r["error_class"] for r in failed)),
        "timing": {
            "wall_time_s": wall_time_s,
            "workers": workers,
            "per_sample_s_mean": float(np.mean(per_sample)) if per_sample else math.nan,
            "per_sample_s_median": float(np.median(per_sample)) if per_sample else math.nan,
            "samples_per_minute": len(records) / wall_time_s * 60 if wall_time_s > 0 else math.nan,
        },
        "schema": [{"name": n, "type": t, "description": d} for n, t, d in COLUMNS],
    }
    if extra:
        manifest.update(extra)
    return manifest
