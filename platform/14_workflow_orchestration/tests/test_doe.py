"""The DoE of the module surrogate: even levels, the thickenings at or above the casting rule, no holes in the 2-D projections,
and the fill block extending the screening block of the same sequence."""
import numpy as np
import pytest

from wbpipe import doe


def test_halton_projections_have_no_holes():
    u = doe._sequence(1).random(128)
    assert doe.worst_gap(u) <= 16                    # Sobol: 32 of 64 cells empty in dims 8-12; random about 9 on average, 15 worst


def test_levels_map_evenly():
    v = next(x for x in doe.VARIABLES if x.name == "n_E")
    lv = v.from_unit(np.linspace(0, 1, 700, endpoint=False))
    assert set(lv) == set(range(7)) and np.ptp(np.bincount(lv.astype(int))) == 0


@pytest.mark.slow
def test_doe_rows():
    df = doe.build(seed=1, sets=dict(screening=8, fill=8, validation=4, test=4, noise=2), log=lambda *_: None)
    s = df[df["set"] != "reference"]                               # WB2.0 as built lies outside the casting rule
    assert (s["h_e"] >= s["h_e_min"] - 1e-9).all() and (s["h_t"] >= s["h_t_min"] - 1e-9).all()
    assert (df["h_e"] <= doe.H_E_MAX).all()
    scr, fill = df[df["set"] == "screening"], df[df["set"] == "fill"]
    assert fill["seq"].min() > scr["seq"].max()                    # the fill continues the same sequence
    assert df["uid"].is_unique                                     # noise rows differ by their mesh
