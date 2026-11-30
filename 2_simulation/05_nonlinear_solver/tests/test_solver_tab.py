"""The Solver tab of the setup page (fesolver.nlrun.load_schedule, solver_options): load steps with their substeps become the
load factors of nonlinear.solve, the options its arguments; without them a run is the one before (n_steps equal steps, full
Newton-Raphson on the secant, line search, implicit history)."""
import numpy as np
import pytest

from fesolver.nlrun import load_schedule, solver_options


def test_no_load_steps_is_the_run_before():
    assert load_schedule({"n_steps": 30}) is None
    o = solver_options({})
    assert o == dict(update_tangent=True, tangent="secant", ls="crisfield", implicit=True, criteria=None, substep=0, accel=None, implicit_rupture=True, stop_factor=10.0)   # the options of 25 Nov 2026


def test_one_load_step_equals_equal_steps():
    s = load_schedule({"load_steps": [{"end": 1, "substeps": 20}]})
    assert np.allclose(s, np.arange(1, 21) / 20)


def test_load_steps_and_their_substeps():
    s = load_schedule({"load_steps": [{"end": 0.5, "substeps": 5}, {"end": 1.0, "substeps": 2}]})
    assert np.allclose(s, [0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0]) and s[-1] == 1.0


def test_bad_load_steps_are_refused():
    with pytest.raises(ValueError):
        load_schedule({"load_steps": [{"end": 0.6, "substeps": 2}, {"end": 0.4, "substeps": 2}]})
    with pytest.raises(ValueError):
        load_schedule({"load_steps": [{"end": 0.8, "substeps": 2}]})


def test_solver_options():
    o = solver_options({"solver": dict(method="modified", tangent="consistent", line_search=False, history="implex", criteria="atena", bisections=3)})
    assert o == dict(update_tangent="step", tangent="consistent", ls=None, implicit=False, criteria="atena", substep=3, accel=None, implicit_rupture=True, stop_factor=10.0)   # the options of 25 Nov 2026
    with pytest.raises(ValueError):
        solver_options({"solver": dict(method="arc")})
