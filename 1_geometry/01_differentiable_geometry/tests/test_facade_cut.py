"""Façade cut along x through the slit start (notebooks/WB_façade.ipynb)."""
import numpy as np
import pytest

from waterbomb.symmetric import facade_cut as fc


@pytest.fixture(scope="module", params=["DP-SERIES", "WB_FIGURES", "WB_FASSADE"])
def wb(request):
    return fc.design(request.param)


def test_closed_forms_match_package(wb):
    f, k = fc.closed_forms(wb), fc.code_values(wb)
    for key in ("S_x", "S_y", "y_P", "x_r", "e_r"):
        assert f[key] == pytest.approx(k[key], abs=1e-9)
    for key in ("P", "d", "n_IV", "n_V", "n_VI"):
        assert np.allclose(f[key], k[key], atol=1e-12)
    assert np.allclose(k["A"], fc.S_Z, atol=1e-12)


def test_slit_start_is_the_half_turn_centre(wb):
    f = fc.closed_forms(wb)
    assert f["y_P"] == pytest.approx(f["S_y"] / 2)
    assert float(fc.midline_x(wb, f["y_P"])) == pytest.approx(f["S_x"] / 2)
    assert f["e_r"] == pytest.approx(wb.h * np.tan(wb.gamma))


def test_crossing_volume_and_slits(wb):
    f = fc.closed_forms(wb)
    V_R = f["e_r"] * wb.h / 2 * (2 * (f["w"] + wb.e_y) - f["S_y"])
    assert fc.pair_overlap(wb, "TM")[0] == pytest.approx(V_R, rel=5e-3)
    assert fc.pair_overlap(wb, "TMSE")[0] < 1.0
    assert fc.pair_overlap(wb, "TMSE", cut=True)[0] < 1.0


def test_separation_directions(wb):
    psi = fc.separation_fan(wb)
    phi = [0.0, psi / 2, psi, psi + 0.02, -0.02, np.pi / 2]
    _, V0 = fc.direction_sweep(wb, cut=False, phi=phi)
    _, V1 = fc.direction_sweep(wb, cut=True, phi=phi)
    free0 = dict(zip(np.round(np.sort(phi), 6), V0 < 1.0))
    free1 = dict(zip(np.round(np.sort(phi), 6), V1 < 1.0))
    r = lambda a: round(a, 6)
    assert free0[r(psi)] and not free0[r(0.0)] and not free0[r(psi / 2)]
    assert free1[r(0.0)] and free1[r(psi / 2)] and free1[r(psi)]
    assert not free1[r(psi + 0.02)] and not free1[r(-0.02)] and not free1[r(np.pi / 2)]


def test_cut_height_is_unique(wb):
    f = fc.closed_forms(wb)
    rows = {r["offset"]: r for r in fc.cut_study(wb, offsets=(-10.0, 0.0, 10.0), step=1.0)}
    assert rows[0.0]["V_moved"] < 1.0 and rows[0.0]["notch"] < 1.0
    assert rows[10.0]["V_moved"] > 100.0
    assert rows[-10.0]["notch"] == pytest.approx(10.0 * f["e_r"], rel=0.05)


def test_horizontal_insertion_path(wb):
    f = fc.closed_forms(wb)
    ts = np.array([0.0, 2.0, 30.0, 0.5 * f["S_x"]])
    _, V_cut = fc.insertion_path(wb, cut=True, ts=ts)
    _, V_slit = fc.insertion_path(wb, cut=False, ts=ts[1:])
    assert np.all(V_cut < 1.0)
    assert np.all(V_slit > 1000.0)


def test_cut_mesh_matches_column_model(wb):
    from waterbomb.symmetric import facade_view as fv
    f = fc.closed_forms(wb)
    pts, dA = fc.plan_grid(-f["S_x"], f["S_x"], -f["S_y"], f["S_y"], 2.0)
    ref = fc.Columns(wb, "TMSE").crossings(pts, cut=True)
    got = fc.Columns(wb, mesh=fv.cut_module_mesh(wb)).crossings(pts)
    pieces = fc.Columns(wb, mesh=fv.cut_module_mesh(wb, pieces=True)).crossings(pts)
    full = fc.Columns(wb, "TMSE").crossings(pts)
    assert np.abs(fc.interval_length(got) - fc.interval_length(ref)).max() < 1e-6
    assert np.abs(fc.interval_length(pieces) + fc.interval_length(ref) - fc.interval_length(full)).max() < 1e-6


def test_viewer_page_and_scene_query():
    from waterbomb.symmetric import facade_view as fv
    text = fv.page()
    assert "THREE" in text and '"mods"' in text
    d = fv.scene_query({"a": ["150"], "h": ["20"], "n_x": ["2"], "n_y": ["1"]})
    assert "error" not in d and len(d["mods"]) == 8 and {"cut_E", "pieces_E", "bolt"} <= set(d["meshes"])
    assert "error" in fv.scene_query({"a": ["60"], "b": ["150"], "gamma": ["60"], "h": ["30"]})


def test_facade_dimensions(wb):
    from waterbomb.symmetric import facade_view as fv
    W, H, D = fc.facade_size(wb, 2, 2)
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for q in fv.facade_pieces(wb, 2, 2):
        X, _ = fv.cut_module_mesh(wb, part=q["type"])
        lo, hi = np.minimum(lo, X.min(axis=0) + q["b"]), np.maximum(hi, X.max(axis=0) + q["b"])
    assert np.allclose(hi - lo, [W, H, D], atol=1e-6)
    assert np.allclose(lo, 0.0, atol=1e-6)
    f = fc.closed_forms(wb)
    assert D == pytest.approx(f["z"] + 2 * wb.h)


def test_bolts_on_the_half_of_facet_vii(wb):
    from waterbomb.symmetric import facade_view as fv
    f = fc.closed_forms(wb)
    fc.set_facade_bolt(wb, vertical=False)                  # the TMSEB placement: d2 = 0 is kept
    B = fc.bolt_ur(wb)
    # reference node V, the ridge node of facet VII, e_b 40 mm by default (user, 2026-10-28)
    assert np.allclose(B["X"], [f["x_V"], wb.e_y, f["z"]]) and B["e_b"] == fc.FACADE_BOLT["e_b"] == 40.0
    assert abs(B["v1"] @ B["n"]) < 1e-12 and abs(B["v2"] @ B["n"]) < 1e-12
    # distance e_b from both edges at V, the ridge V-M and the edge to facet VI, in the plane of facet VII
    for v in (B["v1"], B["v2"]):
        r = B["c"] - B["X"]
        assert np.linalg.norm(r - (r @ v) * v) == pytest.approx(B["e_b"])
    assert B["c"][1] < f["y_P"] and B["L"] == pytest.approx(wb.h * f["w"] / wb.b)
    assert min(fc.bolt_check(wb)) > 0
    pieces = fv.facade_pieces(wb, 2, 2)
    bolts = fv.facade_bolts(wb, pieces)
    order = {(q["i"], q["j"]): q["n"] for q in pieces}
    assert all(o["n"] == order[o["site"]] for o in bolts)          # installed with their own piece
    assert len(bolts) == sum(len(wb.CATALOGUE_QUARTERS[q["type"]]) for q in pieces)
    assert fv.bolt_interference(wb, 2, 2) == dict(other=0, own_out=0, nut_in=0)
    fc.set_facade_bolt(wb)


def test_screws_on_vertical_lines(wb):
    """Default (user, 2026-11-10): every screw of the façade on a line x = (m + 1/2) S_x, d2 derived,
    the distance e_b to the ridge V-M kept."""
    from waterbomb.symmetric import facade_view as fv
    fc.set_facade_bolt(wb)
    assert fc.FACADE_BOLT["vertical"] and fc.bolt_params(wb)["vertical"]
    f = fc.closed_forms(wb)
    B = fc.bolt_ur(wb)
    assert B["c"][0] == pytest.approx(f["S_x"] / 2)
    r = B["c"] - B["X"]
    assert np.linalg.norm(r - (r @ B["v2"]) * B["v2"]) == pytest.approx(B["e_b"])
    fc.set_facade_bolt(wb, d2=123.0)                         # a stored d2 is not used
    assert fc.bolt_ur(wb)["c"] == pytest.approx(B["c"])
    for n_x, n_y in ((2, 2), (3, 2)):
        x = np.array([o["c"][0] for o in fv.facade_bolts(wb, fv.facade_pieces(wb, n_x, n_y))])
        k = x / f["S_x"] - 0.5
        assert np.allclose(k, np.round(k), atol=1e-9)
        assert len(np.unique(np.round(x, 6))) == 2 * n_x
    v = fv.start_values()
    assert fv.build(dict(v, vertical=1.0)).facade_bolt["vertical"] and not fv.build(dict(v, vertical=0.0)).facade_bolt["vertical"]
    fc.set_facade_bolt(wb)


def test_bolt_parameters_as_tmseb(wb):
    from waterbomb.symmetric import facade_view as fv
    fc.set_facade_bolt(wb, e_b=30.0, d1=12.0, d2=-6.0, vertical=False)
    B = fc.bolt_ur(wb)
    assert np.allclose(B["c"], B["X"] + 30.0 / np.sin(B["phi"] / 2) * B["bis"] + 12.0 * B["v1"] - 6.0 * B["v2"])
    # the two edges at V as the TMSEB takes them: v1 to the node before V in facet VII, v2 to the node after it
    face = wb.I_ur_SURFACES_TMSE[6]
    X = np.asarray(wb.X_ur_TMSE, float)
    i = [k for k, n in enumerate(face) if np.linalg.norm(X[n] - B["X"]) < 1e-9][0]
    unit = lambda v: v / np.linalg.norm(v)
    assert np.allclose(B["v1"], unit(X[face[i - 1]] - B["X"])) and np.allclose(B["v2"], unit(X[face[i + 1]] - B["X"]))
    assert min(fc.bolt_check(wb)) > 0
    fc.set_facade_bolt(wb, e_b=30.0, d1=0.0, d2=400.0, vertical=False)  # beyond the end of the module
    with pytest.raises(ValueError):
        fc.bolt_check(wb)
    fc.set_facade_bolt(wb)                                   # back to FACADE_BOLT
    v = fv.start_values()
    v.update(d_b=12.0, d1=10.0, d2=5.0, e_b=30.0, vertical=0.0)
    w2 = fv.build(v)
    assert w2.d_b == 12.0 and w2.d_head == 24.0 and w2.h_head == pytest.approx(7.2)
    assert fv.bolt_interference(w2, 1, 1) == dict(other=0, own_out=0, nut_in=0)
    with pytest.raises(ValueError):                           # countersink deeper than the plate of facet VII
        fv.build(dict(v, d_b=24.0, h=8.0))


def test_fixing_closed_forms(wb):
    """First bracket bolted to the second bracket, the second bracket bolted on the bar."""
    from shapely.geometry import Polygon
    f = fc.closed_forms(wb)
    fc.set_facade_bolt(wb)
    fc.set_fixing(wb)
    F = fc.fixing(wb)
    B = fc.bolt_ur(wb)
    assert F["x_s"] == pytest.approx(B["c"][0])                                        # brackets on the line of the screws
    y_vi = wb.e_y + (F["x_s"] - F["w_m"] / 2 - f["x_V"]) * f["w"] / wb.a
    assert F["y_m"] + F["t_m"] + F["h_n"] == pytest.approx(min(f["y_P"], y_vi) - F["g"])   # nut g inside y_P and facet VII
    assert F["z_0"] + F["t_m"] == pytest.approx(-F["g"])                        # web g under the central zone
    assert F["z_f"] == pytest.approx(F["z_0"] + F["t_m"] + F["g"])
    assert F["z_c"] == pytest.approx((F["z_f"] + F["z_l"]) / 2)
    assert float(fc.z_vii(wb, f["y_P"])) == pytest.approx((f["z"] - wb.h) / 2)
    R = Polygon(fc.bar_profile(wb))
    for sides in ((1, -1), (1,), (-1,)):
        U, B1 = Polygon(fc.second_bracket_profile(wb, sides)), Polygon(fc.bracket_profile(wb, sides))
        assert U.is_valid and B1.is_valid
        assert B1.intersection(U).area == pytest.approx(0.0, abs=1e-9)
        assert B1.distance(U) == pytest.approx(0.0, abs=1e-9)                    # flange on the leg, bolted
        assert U.intersection(R).area == pytest.approx(0.0, abs=1e-9)
        assert U.distance(R) == pytest.approx(0.0, abs=1e-9)                      # web on the bar, bolted
        assert B1.distance(R) > F["g"]                                             # only the second bracket meets the bar
        for s_ in sides:                                                           # bolt heads and nuts touch the plates
            for Q in fc.bracket_bolt_boxes(wb, s_):
                Pq = Polygon(Q)
                assert Pq.intersection(B1).area + Pq.intersection(U).area == pytest.approx(0.0, abs=1e-9)
    assert min(fc.fixing_check(wb).values()) >= -1e-9
    assert F["l_iso"] >= F["l_min"] and F["l_c"] >= F["l_c_min"]
    fc.set_fixing(wb, w_m=2 * (f["S_x"] - F["x_s"]) + 2.0)                              # bracket beyond the end of the module
    with pytest.raises(ValueError):
        fc.fixing_check(wb)
    fc.set_fixing(wb, d_c=8.0)                                                         # countersink of 4 mm in a 3 mm web
    with pytest.raises(ValueError):
        fc.fixing_check(wb)
    fc.set_fixing(wb)
    fc.set_facade_bolt(wb)


def test_facade_is_the_modules_and_their_screws():
    """No brackets and no bars by default (user, 2026-10-28); the fixing is built only when asked for."""
    from waterbomb.symmetric import facade_view as fv
    d = fv.scene_query({})
    assert "error" not in d and d["fix"] == [] and d["rails"] == [] and len(d["bolts"]) == 32
    assert not {"bracket_2", "second_2", "bar"} & set(d["meshes"])
    assert ".fixrow{display:none}" in fv.page() and "t_m" not in [p[0] for p in fv._params(False)]
    wb = fv.build(fv.start_values(), fixing=True)
    d = fv.scene_data(wb, 2, 2, fixing=True)
    kinds = [o["kind"] for o in d["fix"]]
    assert kinds.count("bracket") == kinds.count("second") == kinds.count("bolts") == 20 and len(d["rails"]) == 5
    assert "error" not in fv.scene_query({"a": ["300"], "b": ["330"], "gamma": ["30"]})   # slit flatter than 45 degrees


def test_thickened_facets_v_and_vi_stay_compatible(wb):
    """The option of the façade: facets V and VI as thick as VII where they have no contact.  Off by default; on,
    the moved parts add dz (t_VII - t_V) / t_V * h vertically, the column model gains their volume, and the module
    meets none of its neighbours, neither in the façade nor on the way in along -e_x, nor any screw."""
    from waterbomb.symmetric import facade_view as fv
    f = fc.closed_forms(wb)
    X0, F0 = fv.cut_module_mesh(wb)
    assert not fc.facade_thick(wb) and np.allclose(X0, fv.cut_module_mesh(wb, thick=False)[0])
    plans, dz = fv.thick_plan(wb)
    t_V, t_VII = wb.h * np.sin(wb.gamma) * f["w"] / wb.b, wb.h * f["w"] / wb.b
    assert dz * t_V / wb.h == pytest.approx(t_VII - t_V)
    assert {s for s, _ in plans.values()} == {1, -1}
    fc.set_facade_thick(wb, True)
    try:
        thick, base = fc.Columns(wb, mesh=fv.cut_module_mesh(wb)), fc.Columns(wb, mesh=(X0, F0))
        pts, dA = fc.plan_grid(-f["S_x"], f["S_x"], -f["S_y"], f["S_y"], 2.0)
        added = (fc.interval_length(thick.crossings(pts)) - fc.interval_length(base.crossings(pts))).sum() * dA
        assert added == pytest.approx(fv.thick_volume(wb), rel=0.01) and added > 0
        for i, j in ((-1, -1), (-1, 1), (0, -2), (-2, 0)):           # placed before the module, which then slides in
            b = np.array([i * f["S_x"], j * f["S_y"], 0.0])
            pts, dA = fc.plan_grid(b[0] - f["S_x"], 2.3 * f["S_x"], b[1] - f["S_y"], f["S_y"] + max(b[1], 0.0), 2.0)
            zb = fc.place_columns(thick, pts, b=b)
            for t in np.linspace(0.0, 1.25 * f["S_x"], 6):
                assert fc.common_length(zb, fc.place_columns(thick, pts, u=(t, 0.0, 0.0))).sum() * dA < 1.0, (i, j, t)
        assert fv.bolt_interference(wb, 2, 2) == dict(other=0, own_out=0, nut_in=0)
    finally:
        fc.set_facade_thick(wb, False)


def test_viewer_page_switches_to_thickened_pieces():
    """The 3D page holds every piece cut and with V and VI thickened, and a checkbox that starts at the option of
    the module; a page that asks again (both=False) holds the pieces as the option has them."""
    from waterbomb.symmetric import facade_view as fv
    wb = fc.design("WB_FASSADE")
    d = fv.scene_data(wb, 2, 2)
    assert not d["thick"] and all(m["tmesh"] in d["meshes"] and m["mesh"] in d["meshes"] for m in d["mods"])
    assert "as thick as VII where free" in d["info"]
    text = fv.page(wb)
    assert 'id="thick"' in text and '"thick_E"' in text and ".row.fixrow{display:none}" in text
    fc.set_facade_thick(wb, True)
    try:
        one = fv.scene_data(wb, 2, 2, both=False)
        assert one["thick"] and not any(k.startswith("thick_") for k in one["meshes"])
        assert one["meshes"]["cut_E"] == fv.scene_data(wb, 2, 2)["meshes"]["thick_E"]
    finally:
        fc.set_facade_thick(wb, False)


def test_screw_hole_iso273(wb):
    """Clearance hole of the screw (ISO 273 medium) and the 90 degree countersink that meets it inside facet VII,
    the hole the GH-Fassade cuts in every piece."""
    from waterbomb.symmetric import facade_view as fv
    assert fc.hole_diameter(10) == 11.0 and fc.hole_diameter(12) == 13.5 and fc.hole_diameter(10.5) == pytest.approx(11.55)
    fc.set_facade_bolt(wb)
    D = fv.bolt_dims(wb)
    assert D["r"] < D["r_h"] < D["R"] and 0.0 < D["s_h"] < D["t"]
    assert D["R"] - D["r_h"] == pytest.approx(D["t"] - D["s_h"])            # 90 degree cone, flush with the upper face
