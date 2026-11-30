"""The input record of the symmetric case (pytest)."""
import warnings

import numpy as np
import pytest

from waterbomb import WaterbombModule, load_inputs, module_inputs, build_module, design_point, INPUTS_PATH


def test_record_exists_and_names_every_constructor_argument():
    rec = load_inputs()
    assert INPUTS_PATH.exists() and rec["active"] in rec["design_points"]
    import inspect
    params = [p for p in inspect.signature(WaterbombModule.__init__).parameters if p not in ("self", "s_x", "s_y")]
    for name, dp in rec["design_points"].items():
        assert set(dp["module"]) == set(params), (name, set(params) ^ set(dp["module"]))


def test_module_inputs_and_overrides_build():
    kw = module_inputs()
    assert kw == design_point()["module"]
    wb = build_module(gamma=0.7)
    assert abs(wb.gamma - 0.7) < 1e-12 and np.isfinite(wb.y_folded)
    for name in load_inputs()["design_points"]:
        wb = build_module(name)
        wb.compute.all()
        assert np.isfinite(np.asarray(wb.X_ur_TMSEB, dtype=float)).all()


def test_legacy_slit_names_still_work_with_a_warning():
    with pytest.warns(DeprecationWarning):
        wb = WaterbombModule(s_x=10.0, s_y=20.0)
    assert wb.s_width == 10.0 and wb.s_depth == 20.0
    with pytest.warns(DeprecationWarning):
        assert wb.s_x == 10.0
