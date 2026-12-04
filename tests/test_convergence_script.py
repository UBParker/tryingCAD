"""scripts/convergence.py: its core function must still reproduce docs/convergence.txt.

Only the cheap rows are recomputed (40 and 80 voxels per pitch, 1x1 and 2x2
subdivision, four diameters), so the committed text cannot drift from the code.
The exact reference (Rayleigh's system) is checked against two printed results.
"""

import importlib.util
import math
import re
import sys
from pathlib import Path

import pytest

from prochw.solver import K_COPPER, K_UNDERFILL, square_array_series

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "convergence.py"
TXT = ROOT / "docs" / "convergence.txt"


def load():
    spec = importlib.util.spec_from_file_location("convergence_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look the module up by name
    spec.loader.exec_module(module)  # defines functions only; main() is not run
    return module


conv = load()


def _tokens(line):
    return line.split()


def _close(new, old):
    """Token-wise match, each number to within 1.5 units of its last printed digit."""
    a, b = _tokens(new), _tokens(old)
    assert len(a) == len(b), (new, old)
    for x, y in zip(a, b):
        if x == y:
            continue
        decimals = len(y.split(".")[1]) if "." in y else 0
        assert abs(float(x) - float(y)) <= 1.5 * 10.0**-decimals, (new, old)


def _committed_rows():
    """Committed Table 1 rows keyed by (d/p, n) and Table 6 rows by (d/p, s)."""
    refine, subdiv = {}, {}
    for line in TXT.read_text().splitlines():
        t = _tokens(line)
        if len(t) == 8 and re.fullmatch(r"\d\.\d\d", t[0]) and t[1].isdigit():
            refine[(t[0], int(t[1]))] = line
        elif len(t) == 5 and re.fullmatch(r"\d+x\d+", t[1]):
            subdiv[(t[0], int(t[1].split("x")[0]))] = line
    return refine, subdiv


def test_committed_file_has_full_tables():
    refine, subdiv = _committed_rows()
    assert len(refine) == 15 * 5  # 40 to 640 voxels per pitch
    assert len(subdiv) == 15 * 4  # 1x1 to 8x8


def test_low_resolution_rows_match_committed_file():
    d_over_p = [conv.D_OVER_P[i] for i in (0, 6, 10, 14)]  # 0.2, 0.5, 0.7, 0.9
    res = conv.compute(ns=(40, 80), subs=(1, 2), d_over_p=d_over_p)
    refine, subdiv = _committed_rows()
    for (r, n), row in res.refine.items():
        _close(conv.refinement_row_line(row), refine[(f"{r:.2f}", n)])
    for (r, s), row in res.subdiv.items():
        _close(conv.subdivision_row_line(row), subdiv[(f"{r:.2f}", s)])


def test_square_lattice_sums_match_godin():
    # Godin 2012, below eq. (76): sum' 1/(m + i n)^4 = 3.15121, sum' 1/(m + i n)^8
    # = 4.25577, "correct to five decimal places".
    assert conv.lattice_sum(4, 1, 1j).real == pytest.approx(3.15121, abs=6e-6)
    assert conv.lattice_sum(8, 1, 1j).real == pytest.approx(4.25577, abs=6e-6)


def test_row_sum_matches_direct_sum():
    z = 0.3 + 0.7j
    direct = sum((z + n) ** -6 for n in range(-20000, 20001))
    assert abs(conv._row_sum(z, 6) - direct) < 1e-12


def test_rayleigh_matches_godin_series_at_low_fraction():
    # The omitted terms of the f^12 series are O(f^13).
    for f in (0.05, 0.1):
        exact = conv.rayleigh_conductivity(f, K_UNDERFILL, K_COPPER)
        assert exact == pytest.approx(square_array_series(f, K_UNDERFILL, K_COPPER), rel=1e-10)


def test_rayleigh_hexagonal_reproduces_printed_expansion():
    # Andrianov and Mityushev 2017, arXiv:1708.02137v1, eq. (2.23): hexagonal
    # array of perfectly conducting disks (rho = 1), coefficients of f^0 to f^26.
    c = [1, 2, 2, 2, 2, 2, 2, 2.1508443464271876, 2.301688692854377, 2.452533039281566,
         2.6033773857087543, 2.754221732135944, 2.9050660785631326, 3.0674404324522926,
         3.2411917947659736, 3.426320165504177, 3.6228255446669055, 3.8307079322541555,
         4.049967328265928, 4.441422739726373, 4.845994396051242, 5.264540375940583,
         5.69791875809444, 6.146987621212864, 6.6126050439959, 7.135044602470776,
         7.700073986554016]
    for f in (0.2, 0.3):
        printed = sum(ci * f**i for i, ci in enumerate(c))
        assert conv.rayleigh_ratio(f, 1.0, "hexagonal") == pytest.approx(printed, rel=1e-11)


def test_rayleigh_truncation_converged_at_high_fraction():
    rho = (K_COPPER - K_UNDERFILL) / (K_COPPER + K_UNDERFILL)
    a = conv.rayleigh_ratio(0.6375, rho, max_index=100)
    b = conv.rayleigh_ratio(0.6375, rho, max_index=200)
    assert abs(a / b - 1) < 1e-10
    assert b > square_array_series(0.6375, K_UNDERFILL, K_COPPER) / K_UNDERFILL
    assert math.isfinite(b)
