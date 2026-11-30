"""Golden tests of the case rule: it must give the test of the WB2.0 module (fesolver.presets.wb20_module, the ATENA deck
of WCCM run 000) and the span of 12_MDO."""
import numpy as np
import pytest

from wbpipe.config import DesignSpace, Solver
from wbpipe.design import REFERENCE, Design, sample
from wbpipe.geometry import InvalidDesign, case_of, describe, flat_area_volume_span

WB20 = Design(**REFERENCE, e_x=40.0, e_y=20.0, h=15.0)


@pytest.fixture(scope="module")
def preset():
    from fesolver.presets import wb20_module
    return wb20_module("m7")


def test_supports_are_those_of_the_deck(preset):
    case = case_of(WB20, Solver(law="m7"), "wb20")
    assert len(case["supports"]) == len(preset["supports"])
    for s, p in zip(case["supports"], preset["supports"]):
        assert (s["module"], s["facet"], s["directions"]) == (p["module"], p["facet"], p["directions"])
        assert np.allclose(s["line"], p["line"], atol=1e-3)     # c 79.98 (rule) vs 80 (rounded in the package)


def test_load_band_is_that_of_the_deck(preset):
    case = case_of(WB20, Solver(law="m7"), "wb20")
    assert case["loads"][0]["facets"] == preset["loads"][0]["facets"]
    assert case["analysis"]["law"] == "m7" and case["analysis"]["light"] is False          # fields on: every step saved for the web page
    assert case_of(WB20, Solver(law="m7", fields=False), "x")["analysis"]["light"] is True


def test_span_is_twice_y_H_and_the_12_MDO_span():
    row = describe(WB20)
    assert np.isclose(row["span_m"] * 1000.0, 2 * row["y_H"], atol=1e-3)
    assert abs(row["span_m"] - 0.68530) < 1e-4                # 2 x 342.652 mm, the support lines of the deck


def test_module_that_does_not_close_is_invalid():
    with pytest.raises(InvalidDesign):
        flat_area_volume_span(Design(a=400.0, b=60.0, gamma=0.2, e_x=40, e_y=20, h=15))


def test_every_design_of_the_shipped_space_builds():
    for d in sample(DesignSpace(a=dict(lo=100, hi=160), b=dict(lo=280, hi=380), gamma=dict(lo=0.48, hi=0.60), n_designs=8)):
        case = case_of(d, Solver(law="linear"), d.uid)
        assert len(case["supports"]) >= 2 and len(case["loads"][0]["facets"]) == 4
