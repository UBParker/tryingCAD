"""The sweep script must use the package's material constants, not its own copies."""

import importlib.util
from pathlib import Path

import prochw.solver as solver

SWEEP = Path(__file__).resolve().parents[1] / "scripts" / "sweep.py"


def load_sweep():
    spec = importlib.util.spec_from_file_location("sweep_script", SWEEP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # defines constants only; main() is not run
    return module


def test_sweep_uses_package_material_constants():
    sweep = load_sweep()
    assert sweep.K_COPPER is solver.K_COPPER
    assert sweep.K_UNDERFILL is solver.K_UNDERFILL
    assert sweep.K == {0: solver.K_UNDERFILL, 1: solver.K_COPPER}
