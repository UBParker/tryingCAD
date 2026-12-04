"""Checks on a dataset of records from ``prochw.dataset``.

Each function takes the records (dicts with the columns of
``prochw.dataset.COLUMNS``) and returns plain data, so the checker script and
the tests share them.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence

import numpy as np
from scipy.stats import spearmanr

from prochw.dataset import HS_LOWER_ALLOWANCE, OUTPUTS

PARAMETER_KEY = (
    "pitch_um", "diameter_um", "height_um", "rows", "cols", "sides",
    "cap_height_um", "pad_diameter_um", "pad_thickness_um",
)


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)


def validity_violations(
    records: Sequence[Mapping],
    hs_allowance: float = HS_LOWER_ALLOWANCE,
    rel_tol: float = 1e-6,
    symmetry_tol: float = 1e-6,
) -> list[dict]:
    """Every failed validity check on the successful records.

    Checks, each output: finite and positive; within the Wiener bounds
    (k_harmonic, k_parallel); within its insulated-lines and isothermal-planes
    estimates, which bound the discrete solution with no allowance (``rel_tol``
    covers the CG tolerance). kx within the 2D Hashin-Shtrikman bounds where
    they apply, allowing ``hs_allowance`` below the lower one. kx equal to ky
    for circles and polygons with a multiple of 4 sides.
    """
    found = []

    def flag(r, output, check, value, bound):
        found.append({"seed": r["seed"], "sampler": r["sampler"], "output": output,
                      "check": check, "value": value, "bound": bound})

    for r in records:
        if r["status"] != "ok":
            continue
        for k in OUTPUTS:
            v = r[k]
            if not _finite(v) or v <= 0:
                flag(r, k, "finite and positive", v, None)
                continue
            if v < r["k_harmonic"] * (1 - rel_tol):
                flag(r, k, "above harmonic mean", v, r["k_harmonic"])
            if v > r["k_parallel"] * (1 + rel_tol):
                flag(r, k, "below parallel mean", v, r["k_parallel"])
            lo, hi = r[f"{k}_columns"], r[f"{k}_planes"]
            if _finite(lo) and v < lo * (1 - rel_tol):
                flag(r, k, "above insulated-lines estimate", v, lo)
            if _finite(hi) and v > hi * (1 + rel_tol):
                flag(r, k, "below isothermal-planes estimate", v, hi)
        kx, ky = r["kx"], r["ky"]
        if _finite(r["hs_lower"]) and _finite(kx):
            if kx < r["hs_lower"] * (1 - hs_allowance):
                flag(r, "kx", "above HS lower bound less allowance", kx, r["hs_lower"])
            if kx > r["hs_upper"] * (1 + rel_tol):
                flag(r, "kx", "below HS upper bound", kx, r["hs_upper"])
        symmetric = r["sides"] is None or r["sides"] % 4 == 0
        if symmetric and _finite(kx) and _finite(ky) and abs(kx - ky) > symmetry_tol * abs(kx):
            flag(r, "ky", "equal to kx by symmetry", ky, kx)
    return found


def find_duplicates(records: Sequence[Mapping]) -> dict:
    """Seed groups with identical sampled parameters, and seeds that occur more than once."""
    groups = defaultdict(set)
    seen = defaultdict(int)
    for r in records:
        seen[r["seed"]] += 1
        if r["status"] != "ok":
            continue
        key = tuple("nan" if isinstance(r[k], float) and math.isnan(r[k]) else r[k]
                    for k in PARAMETER_KEY)
        groups[key].add(r["seed"])
    return {
        "parameter_duplicates": sorted(sorted(g) for g in groups.values() if len(g) > 1),
        "reused_seeds": sorted(s for s, n in seen.items() if n > 1),
    }


def coverage(records: Sequence[Mapping], names: Sequence[str], rel_spread: float = 1e-3) -> list[dict]:
    """Range of each input over the successful records; flags constant or nearly constant ones."""
    ok = [r for r in records if r["status"] == "ok"]
    out = []
    for name in names:
        vals = np.array([r[name] for r in ok if _finite(r[name])], dtype=float)
        if vals.size == 0:
            out.append({"name": name, "n": 0, "unique": 0, "flag": "absent"})
            continue
        lo, hi, mean = float(vals.min()), float(vals.max()), float(vals.mean())
        unique = int(np.unique(vals).size)
        flag = ""
        if unique == 1:
            flag = "constant"
        elif hi - lo <= rel_spread * max(abs(mean), 1e-300):
            flag = "nearly constant"
        out.append({"name": name, "n": int(vals.size), "unique": unique, "min": lo,
                    "max": hi, "mean": mean, "std": float(vals.std()), "flag": flag})
    return out


def rank_correlations(
    records: Sequence[Mapping], inputs: Sequence[str], outputs: Sequence[str]
) -> dict:
    """Spearman rank correlation of each output with each input; nan for a constant input."""
    ok = [r for r in records if r["status"] == "ok"]
    table = {}
    for i in inputs:
        x = np.array([r[i] if _finite(r[i]) else math.nan for r in ok], dtype=float)
        for o in outputs:
            y = np.array([r[o] for r in ok], dtype=float)
            m = np.isfinite(x) & np.isfinite(y)
            if m.sum() < 3 or np.unique(x[m]).size < 2 or np.unique(y[m]).size < 2:
                table[(i, o)] = math.nan
            else:
                table[(i, o)] = float(spearmanr(x[m], y[m]).statistic)
    return table


def outliers(
    records: Sequence[Mapping],
    output: str,
    against: str = "f_cu_voxel",
    n_sigma: float = 5.0,
    degree: int = 2,
) -> dict:
    """Samples whose ``output`` is more than ``n_sigma`` robust SDs from a fit against ``against``.

    The fit is a polynomial of ``degree`` in ``against``; the robust SD is
    1.4826 times the median absolute deviation of the residuals, floored at
    1e-6 of the median output so that an exact relation (kz of full-height
    pillars is linear in the copper fraction) does not flag rounding noise.
    """
    ok = [r for r in records if r["status"] == "ok" and _finite(r[output]) and _finite(r[against])]
    x = np.array([r[against] for r in ok])
    y = np.array([r[output] for r in ok])
    if len(ok) <= degree + 1:
        return {"output": output, "flagged": [], "robust_sd": math.nan, "coef": []}
    coef = np.polyfit(x, y, degree)
    res = y - np.polyval(coef, x)
    med = float(np.median(res))
    sd = max(1.4826 * float(np.median(np.abs(res - med))), 1e-6 * float(np.median(np.abs(y))))
    z = (res - med) / sd
    flagged = [{"seed": r["seed"], against: r[against], output: r[output], "z": float(zi)}
               for r, zi in zip(ok, z) if abs(zi) > n_sigma]
    return {"output": output, "flagged": flagged, "robust_sd": sd, "coef": coef.tolist(),
            "residual_sd": float(np.std(res)), "x": x, "y": y, "z": z}


def distinct_geometries(records: Sequence[Mapping]) -> dict:
    """Distinct solved voxel geometries, and the spread of each output within one.

    Two samples count as the same geometry when their voxel copper and solder
    fractions (to 1e-12) and their voxel counts along z (total, cap, pad) agree.
    Within such a group the outputs should agree to solver round-off; the
    largest relative spread is returned so that this can be checked.
    """
    groups = defaultdict(list)
    for r in records:
        if r["status"] != "ok":
            continue
        key = (round(r["f_cu_voxel"], 12), round(r["f_sn_voxel"], 12), r["nz"],
               r["cap_voxels"], r["pad_voxels"])
        groups[key].append(r)
    spread = {k: 0.0 for k in OUTPUTS}
    for g in groups.values():
        for k in OUTPUTS:
            v = [r[k] for r in g]
            spread[k] = max(spread[k], (max(v) - min(v)) / abs(min(v)))
    return {"count": len(groups), "max_within_spread": spread}
