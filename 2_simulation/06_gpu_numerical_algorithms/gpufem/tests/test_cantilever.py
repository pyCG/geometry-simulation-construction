"""Bending convergence: locking Hex8 approaches Timoshenko from below under refinement."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "cantilever", Path(__file__).resolve().parents[1] / "examples" / "cantilever.py")
cantilever = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cantilever)


def test_tip_deflection_converges_monotonically_from_below():
    ref = cantilever.timoshenko_tip_deflection()
    ratios = [cantilever.tip_deflection(*m)[0] / ref for m in [(10, 1, 1), (20, 2, 2), (40, 4, 4)]]
    # measured 2026-11-08: 0.643, 0.869, 0.957 (shear locking of fully integrated Hex8)
    assert ratios[0] < ratios[1] < ratios[2] < 1.0
    assert ratios[2] > 0.95
