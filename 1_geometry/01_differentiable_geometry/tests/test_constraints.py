"""Constraints of the module (TMS.check_slit, TMSEB.check_bolts, the pocket) and
the valid ranges of its inputs (constraints.py), and the check of the sandwich (pytest)."""
import numpy as np
import pytest

from waterbomb.symmetric import constraints as cs
from waterbomb.symmetric.sandwich_figures import default_x_w
from waterbomb.symmetric.web_checks import DESIGNS, design, design_inputs


@pytest.mark.parametrize("name", list(DESIGNS))
def test_presets_satisfy_every_constraint(name):
    wb = design(name)[0]
    lam = wb.slit_lambdas()
    assert len(wb.X_slit_points) == 8 and lam.min() >= 0 and lam.max() <= 1 + 1e-9
    for e in wb.bolt_entries:
        for key in ("c_outer", "c_outer_proj", "c_inner", "c_inner_proj"):
            assert wb.bolt_clearance(e[key])[1] >= wb.d_head / 2
    assert wb.a - wb.c * wb.sg > 0


def test_a_bolt_across_a_fold_raises():
    """The flat slab with the bolt offsets of the active design point puts the
    head of bolt 0 across the fold of its facet."""
    with pytest.raises(ValueError, match="leaves the facet"):
        design("flat", d1=31.0, d2=14.0)


def test_an_invalid_slit_raises():
    p, _ = design_inputs("vault")
    with pytest.raises(ValueError, match="TMS slit not valid"):
        cs.build({**p, "gamma": np.radians(88.0)})


def test_corner_edge_distance_raises():
    p, _ = design_inputs("vault")
    lo, _ = cs.valid_range(p, "d2")
    with pytest.raises(ValueError):
        cs.build({**p, "d2": lo - 1.0})


@pytest.mark.parametrize("name", ["flat", "vault"])
def test_range_ends_are_valid_and_beyond_them_not(name):
    p, _ = design_inputs(name)
    flat = DESIGNS[name][2]
    for n, (lo, hi) in cs.valid_ranges(p, ["a", "c", "gamma", "h", "e_b", "d1", "d2"], flat=flat).items():
        span = cs.SEARCH[n][1] - cs.SEARCH[n][0]
        assert lo <= p[n] <= hi
        for v, out in ((lo, lo - 0.01 * span), (hi, hi + 0.01 * span)):
            assert cs.is_valid(cs._with(p, n, v, flat))
            if cs.SEARCH[n][0] < out < cs.SEARCH[n][1]:
                assert not cs.is_valid(cs._with(p, n, out, flat))


def test_sandwich_check():
    wb = design("vault")[0]
    t, t_web = wb.h, wb.layer_bolt_size()[1]
    x_w = default_x_w(wb, t)
    wb.check_sandwich(t, t, t_web, t_web, x_w, t)                       # the washer inside the webs
    with pytest.raises(ValueError, match="conflict with an upper web"):
        wb.check_sandwich(t, t, t_web / 2, t_web / 2, x_w, t)           # half of the washer under the webs
    with pytest.raises(ValueError, match="meets a bolt"):
        a, b = wb.lower_web_free(t)[0]
        wb.check_sandwich(t, t, t_web, t_web, a - 2.0, t)
    with pytest.raises(ValueError, match="reach a TMSEB bolt"):
        wb.check_sandwich(t, t, t_web, wb.upper_web_t_bolts()[1] + 5.0, x_w, t)
