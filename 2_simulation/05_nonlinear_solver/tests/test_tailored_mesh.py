"""The tailored mesh profile (fesolver/tailored_mesh.py): settings from the design, quality on WB1.0 and WB2.0, default unchanged."""
import json
from pathlib import Path

import numpy as np
import pytest

from fesolver.mesh_study import case_solids
from fesolver.run import case_element, mesh_case
from fesolver.swept_mesh import quality
from fesolver.tailored_mesh import settings

CASES = Path(__file__).resolve().parents[1] / "cases" / "predefined"


def _case(name):
    return json.loads((CASES / f"{name}.json").read_text())


def test_default_profile_keeps_the_case_keys():
    c = _case("wb20_module")
    s = settings(c, 22.5)
    assert s["profile"] == "default" and s["planes"] == () and s["l_e"] == 22.5 and s["tips"] == "split"
    assert case_element(c) == "TET10"


def test_tailored_settings_snap_to_the_roving_spacing():
    c = dict(_case("wb20_module"), mesh_profile="tailored")
    for l_e, k in ((20.0, 2), (22.5, 2), (40.0, 3), (5.0, 1)):
        s = settings(c, l_e)
        assert s["l_e"] == pytest.approx(k * 12.7) and s["element"] == "HEX27" and s["tips"] == "wedge"
    assert settings(c, 20.0)["planes"] == ()                              # element layers independent of the textile (29 Nov 2026)
    assert settings(dict(c, textile_planes=True), 20.0)["planes"] == pytest.approx((0.5,))   # the option: the layer at 7.5 of 15 mm
    assert case_element(c) == "HEX27"
    assert settings(dict(c, tips="split"), 20.0)["tips"] == "split"      # a key of the case wins over the profile


def test_unknown_profile_is_refused():
    with pytest.raises(ValueError):
        settings(dict(_case("wb20_module"), mesh_profile="octree"), 20.0)


@pytest.mark.parametrize("name", ["wb20_module_tailored", "wb10_module_quarter_tailored"])
def test_tailored_mesh_quality(name):
    c = _case(name)
    _, solids = case_solids(c)
    m = mesh_case(c, solids, float(c["mesh_size"]))
    q = quality(np.asarray(m.nodes), np.asarray(m.hexes))
    assert m.element == "HEX27" and m.profile["l_e"] == pytest.approx(25.4)
    assert q["refused"] == 0 and q["sj_min"] > 0.4 and np.all(q["per_element"] >= 0.3)
    # the element layers do not follow the textile layers (user, 29 Nov 2026: "the number of element across-thickness need to stay
    # independend of the number of reinforcement layers"; "i want one element along the thickness"): one Hex27 layer for WB1.0
    # (two textile layers) and WB2.0 (one)
    s = settings(c, float(c["mesh_size"]))
    assert s["planes"] == () and m.n_layers == 1


def test_layers_given_through_the_thickness():
    """Several textile layers at given heights (user, 28 Nov 2026: "define more than one layer along the thickness"): the element
    layers stay the case's (user, 29 Nov 2026: "independend of the number of reinforcement layers"); with the option
    "textile_planes" a node plane at every height, the heights winning over the material's n_layers."""
    c = dict(_case("wb20_module"), mesh_profile="tailored")
    c["parameters"] = dict(c["parameters"], layers=[4.0, 9.0, 12.0])
    s = settings(c, 40.0)
    assert s["planes"] == () and s["n_layers"] == 1 and s["l_e"] == pytest.approx(38.1)
    s = settings(dict(c, textile_planes=True), 40.0)
    assert s["planes"] == pytest.approx((4 / 15, 9 / 15, 12 / 15)) and s["n_layers"] == 4


def test_mid_band_square_to_mid_span():
    """The mid-span band (user, 29 Nov 2026: "the tailored mesh should be symmetric and a bit more structured in the middle",
    answered "square to mid-span" and "band of l_e rows"): with "mid_band": 1, the web tied and the load lines as bands, a row line
    at y = l_e crosses the module quarter, no element row thinner than 0.3 l_e touches the mid-span plane y = 0, and every element
    edge that leaves y = 0 into the band is vertical except within l_e of a crease foot (the trapezoid beside the crease); without the key the mesh is unchanged."""
    c = _case("wb10_module_quarter_tailored")
    _, solids = case_solids(c)
    m0 = mesh_case(c, solids, float(c["mesh_size"]))
    cb = dict(c, mid_band=1, web_mesh="tied", loads=[dict(L, band=20.0) if L.get("lines") else L for L in c["loads"]])
    _, solids = case_solids(cb)
    m = mesh_case(cb, solids, float(cb["mesh_size"]))
    l_e = m.profile["l_e"]
    X, H = np.asarray(m.nodes), np.asarray(m.hexes)[np.asarray(m.hex_module) == 0]
    q = quality(X, H)
    assert q["refused"] == 0 and q["sj_min"] > 0.4
    feet = [p for p in np.asarray(solids[0]["X"])[:, :2] if abs(p[1]) < 1e-6 and 1e-6 < p[0] < X[:, 0].max() - 1e-6]
    edges = {tuple(sorted((int(e[a]), int(e[b])))) for e in H for a, b in ((0, 1), (1, 2), (2, 3), (3, 0))}
    up = []
    for i, j in edges:
        P, Q = X[i], X[j]
        if abs(P[1]) < 1e-6 and Q[1] > 1e-6 or abs(Q[1]) < 1e-6 and P[1] > 1e-6:
            lo, hi = (P, Q) if abs(P[1]) < 1e-6 else (Q, P)
            assert hi[1] > 0.3 * l_e                                      # no thin row at the mid-span plane
            if min(abs(lo[0] - f[0]) for f in feet) > l_e:                # outside the trapezoid next to a crease foot
                up.append(abs(hi[0] - lo[0]))
    assert up and max(up) < 1e-6                                          # columns at right angles to y = 0
    assert any(abs(p[1] - l_e) < 1e-6 for p in X[:, :2])                  # the row line y = l_e
    assert len(m0.hexes) != len(m.hexes)                                  # the switch changes the mesh, the default path stays
