"""3D viewer of the webs and the sandwich (view3d.py): the page draws the computed solids (pytest)."""
import base64
from collections import Counter

import numpy as np
import pytest

from waterbomb.symmetric import sandwich as sw
from waterbomb.symmetric import view3d as v3
from waterbomb.symmetric.mapping import solid_volume

from test_sandwich import KINDS, module


@pytest.fixture(scope="module", params=list(KINDS))
def wb(request):
    return module(request.param)


def params(wb):
    """A valid sandwich: upper webs as wide as the washer of the centre bolt."""
    free = wb.lower_web_free(wb.h)
    a, b = max(free, key=lambda ab: ab[1] - ab[0])
    t_web = wb.layer_bolt_size()[1]
    return dict(t_xz=t_web, t_yz=t_web, x_w=0.5 * (a + b), t_lw=wb.h, t_lo=wb.h, t_up=wb.h)


def decode(mesh):
    """(X, T) of a scene mesh, float32 points and triangles as stored in the page."""
    X = np.frombuffer(base64.b64decode(mesh["p"]), np.float32).reshape(-1, 3).astype(float)
    T = np.frombuffer(base64.b64decode(mesh["i"]), np.uint32).reshape(-1, 3)
    return X, T


@pytest.mark.parametrize("scope", ["module", "patch"])
def test_scene_is_consistent(wb, scope):
    data = v3.build_scene(wb, scope, **params(wb)).data()
    groups = {g["name"] for g in data["groups"]}
    expected = {"module", "upper_web", "lower_web", "pad", "rib", "lower_layer", "upper_layer", "layer_bolts",
                "tmseb_bolts"}
    assert groups == expected | ({"modules"} if scope == "patch" else set())
    count = Counter(inst["g"] for inst in data["instances"])
    assert count["module"] == 1
    assert count["modules"] == (0 if scope == "module" else len(sw.PATCH))     # module O and its 8 neighbours
    for inst in data["instances"]:
        assert inst["m"] in data["meshes"]
        assert np.all(np.isfinite(inst["M"])) and inst["s"] in (-1, 0, 1)
    for mesh in data["meshes"].values():
        X, T = decode(mesh)
        assert len(T) > 0 and T.max() < len(X) and np.all(np.isfinite(X))


def test_meshes_have_the_volumes_of_the_solids(wb):
    """The triangulated meshes of the page enclose the module, the upper webs up
    to the upper layer and the lower webs (float32 points, hence rel 1e-5)."""
    p = params(wb)
    meshes = v3.build_scene(wb, "module", **p).data()["meshes"]
    vol = lambda key: solid_volume(*decode(meshes[key]))
    assert vol("TMSE:E") == pytest.approx(solid_volume(*wb.catalogue_surfaces("TMSE", "E")), rel=1e-5)
    assert vol("web:E") == pytest.approx(wb.upper_web_volume(p["t_xz"], p["t_yz"]), rel=1e-5)
    assert vol("lweb:E") == pytest.approx(wb.lower_web_volume(p["x_w"], p["t_lw"]), rel=1e-5)


def test_zero_thickness_drops_the_part(wb):
    p = dict(params(wb), t_xz=0.0, t_yz=0.0, t_lw=0.0)
    groups = {g["name"] for g in v3.build_scene(wb, "module", **p).data()["groups"]}
    assert not groups & {"upper_web", "lower_web"}


def test_page_and_script(tmp_path):
    wb = module("flat")
    page = v3.viewer_page(wb, "module", info="flat, module", **params(wb))
    assert page.lstrip().lower().startswith("<!doctype html>")
    assert '"instances"' in page and "THREE" in page
    v3.main(["--design", "active", "--out", str(tmp_path)])
    assert sorted(f.name for f in tmp_path.iterdir()) == ["viewer_assembly.html", "viewer_module.html",
                                                          "viewer_patch.html"]


def test_panel_rebuilds_the_module():
    """Sliders rebuild the module and the page within the valid ranges of the
    inputs, a state the ranges cannot exclude is reported and keeps the last
    view, the preset button restores the start values."""
    pytest.importorskip("ipywidgets")
    from waterbomb.symmetric import constraints as cs
    from waterbomb.symmetric.web_checks import design_inputs
    P = v3.viewer_controls(start="flat", show=False)
    C = P.controls
    a0, page0 = C["a"].value, P.view.value
    assert C["flat"].value and C["c"].disabled and "θ = " in P.note.value
    C["a"].value = 200.0
    assert C["c"].value == pytest.approx(200.0 / (1 + np.sin(np.radians(C["gamma"].value))))
    assert P.view.value != page0
    C["flat"].value = False
    C["c"].value = 160.0
    assert "θ = -" in P.note.value                       # c above a/(1 + sin gamma): theta < 0
    # every slider of the module stays inside its valid range: both ends build
    params, _ = design_inputs("flat")
    params.update({k: C[k].value for k in ("a", "b", "c", "e_x", "e_y", "h", "e_b", "d1", "d2", "d_b")},
                  gamma=np.radians(C["gamma"].value))
    for k in ("c", "h", "e_b", "d2"):
        for v in (C[k].min, C[k].max):
            assert cs.is_valid({**params, k: float(v)})
    C["c"].value = 400.0                                  # beyond the range, the slider stops at its end
    assert C["c"].value <= C["c"].max and "ValueError" not in P.note.value
    C["t_xz"].value = 10.0                               # the yz web still holds the whole centre washer
    page1 = P.view.value
    C["t_yz"].value = 10.0                               # half of the washer under the webs
    assert "conflict with an upper web" in P.note.value and P.view.value == page1
    C["design"].value = "vault"
    C["design"].value = "flat"
    assert C["a"].value == pytest.approx(a0) and C["flat"].value
    assert (C["n_x"].value, C["n_y"].value) == (4, 3)              # the units of the flat finder export
    C["scope"].value = "assembly"
    assert "4 x 3 units, 32 pieces" in P.note.value
    C["n_x"].value, C["n_y"].value = 2, 1
    assert "2 x 1 units, 8 pieces" in P.note.value
    C["n_up"].value = 3                                            # three bolts on the centre line of each rib
    assert "1 lower and 6 upper per module" in P.note.value
    C["lower_on"].value = False
    assert "0 lower and 6 upper per module" in P.note.value
    e_b = C["e_b"].min + 1.0                                       # TMSEB inputs rebuild the module
    C["e_b"].value = e_b
    assert f"TMSEB e_b {e_b:.1f}" in P.note.value
