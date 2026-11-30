from pathlib import Path

import pytest
from pydantic import ValidationError

from wbpipe.config import PipelineConfig, load_config

_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = sorted((_ROOT / "config").glob("*.yaml")) + sorted((_ROOT.parents[1] / "config").glob("*.yaml"))   # the stage's and config/ of the repository


@pytest.mark.parametrize("path", CONFIGS, ids=[p.stem for p in CONFIGS])
def test_shipped_configs_are_valid(path):
    assert load_config(path).name


def test_bounds_in_wrong_order_are_refused():
    with pytest.raises(ValidationError, match="must be below"):
        PipelineConfig.model_validate(dict(name="x", design=dict(a=dict(lo=200, hi=100))))


def test_unknown_key_is_refused():
    """A typo (here 'n_design') must stop the run, not be ignored."""
    with pytest.raises(ValidationError):
        PipelineConfig.model_validate(dict(name="x", design=dict(n_design=10)))


def test_unknown_law_is_refused():
    with pytest.raises(ValidationError):
        PipelineConfig.model_validate(dict(name="x", solver=dict(law="atena")))


def test_sensitivity_off_keeps_the_keys_and_stamps():
    """solver.sensitivity (29 Nov 2026) is a late field: at its default (off) the result key, the stage stamp and the design stamp
    are those of before (the field is absent from them); "off" with other keys is the same identity; on, all three change."""
    import json
    from wbpipe.config import Solver
    from wbpipe.design import Design
    from wbpipe.solver import design_stamps, result_key
    d = Design(a=120.0, b=330.0, gamma=0.524, e_x=40.0, e_y=20.0, h=15.0)
    s0, s_off, s_on = Solver(), Solver(sensitivity=dict(method="off", delta=0.02)), Solver(sensitivity=dict(method="ddm"))
    assert s_off.sensitivity == s0.sensitivity
    st0 = design_stamps(d, s0, "code", rule="r")
    assert "sensitivity" not in st0["solver"]["settings"]
    assert result_key(d, s0, "code") == result_key(d, s_off, "code") != result_key(d, s_on, "code")
    assert json.dumps(st0) == json.dumps(design_stamps(d, s_off, "code", rule="r")) != json.dumps(design_stamps(d, s_on, "code", rule="r"))
    c0, c1 = PipelineConfig(name="x"), PipelineConfig(name="x", solver=dict(sensitivity=dict(method="fd")))
    assert c0.section_hash("solver") == PipelineConfig(name="x", solver=dict(sensitivity=dict(method="off"))).section_hash("solver") != c1.section_hash("solver")
    with pytest.raises(ValidationError):
        Solver(sensitivity=dict(method="ddm", params=["c"]))                 # c alone tilts the end walls: not a parameter
