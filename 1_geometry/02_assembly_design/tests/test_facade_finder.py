"""Façade finder against the façade code of the waterbomb package (pytest)."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import facade_finder as ff                         # noqa: E402  (adds the package path)
from waterbomb.symmetric import facade_cut as fc   # noqa: E402
from waterbomb.symmetric import facade_view as fv  # noqa: E402

L0, H0, MOULD = (3000.0, 2400.0, 100.0), 15.0, (750.0, 1000.0)


@pytest.mark.parametrize("n_x,n_y", [(1, 1), (2, 2), (3, 4)])
def test_round_trip_of_the_facade_module(n_x, n_y):
    """The size of a façade of the façade module gives the façade module back."""
    wb = fc.design(ff.DESIGN)
    d = ff.solve(fc.facade_size(wb, n_x, n_y), n_x, n_y, wb.e_x, wb.e_y, wb.h)
    for k in ("a", "b", "c", "gamma"):
        assert abs(getattr(d, k) - float(getattr(wb, k))) < 1e-9, k


@pytest.mark.parametrize("n_x,n_y,e_x,e_y", [(4, 3, 0.0, 0.0), (8, 3, 0.0, 0.0), (5, 4, 20.0, 15.0)])
def test_found_facade_measures_the_target(n_x, n_y, e_x, e_y):
    d = ff.solve(L0, n_x, n_y, e_x, e_y, H0)
    wb = ff.module(d)
    assert np.allclose(fc.facade_size(wb, n_x, n_y), L0, atol=1e-9)
    assert np.allclose(ff.facade_dimensions(d), L0, atol=1e-9)
    v = ff.verify(d, wb)
    assert v["ok"] and np.allclose(v["measured"], L0, atol=1e-6)


def test_closed_form_of_the_fold_angle():
    """gamma = arccos((L_z - h)/hypot(S_x - 2e_x, 2L_z - 3h)) - arctan2(2L_z - 3h, S_x - 2e_x)."""
    L_x, L_y, L_z = L0
    for n_x, e_x in [(4, 0.0), (6, 10.0), (9, 5.0)]:
        S = L_x / (2 * n_x) - 2 * e_x
        g = math.acos((L_z - H0) / math.hypot(S, 2 * L_z - 3 * H0)) - math.atan2(2 * L_z - 3 * H0, S)
        d = ff.solve(L0, n_x, 3, e_x, 0.0, H0)
        assert abs(d.gamma - g) < 1e-12
        assert abs(d.z_corner - (L_z - 2 * H0)) < 1e-12 and abs(d.c - d.z_corner / math.cos(g)) < 1e-9


@pytest.mark.parametrize("n_x,n_y,e_x,e_y", [(4, 3, 0.0, 0.0), (6, 4, 20.0, 15.0)])
def test_piece_box_is_the_cut_module(n_x, n_y, e_x, e_y):
    d = ff.solve(L0, n_x, n_y, e_x, e_y, H0)
    X, _ = fv.cut_module_mesh(ff.module(d))
    assert np.allclose(X.max(0) - X.min(0), ff.piece_box(d), atol=1e-9)
    assert np.allclose(ff.piece_box(d), (L0[0] / n_x, L0[1] / n_y - 2 * e_y, L0[2]), atol=1e-9)


def test_mould_bounds_the_counts():
    df = ff.enumerate_counts(L0, H0, range(1, 10), range(1, 8), box_max=MOULD)
    ok = df[df["admissible"]]
    assert ok["n_x"].min() == math.ceil(L0[0] / MOULD[0]) and ok["n_y"].min() == math.ceil(L0[1] / MOULD[1])
    assert set(df.loc[df["n_x"] < 4, "limit"]) == {"mould L^M_x"}


def test_suggestions_fewest_pieces_first_and_buildable():
    sug = ff.suggest_counts(L0, H0, range(1, 9), range(1, 7), box_max=MOULD)
    assert len(sug) and list(sug["rank"]) == list(range(1, len(sug) + 1))
    assert sug["n_pieces"].is_monotonic_increasing
    for _, r in sug.head(4).iterrows():
        d = ff.design_of(r, L0, H0)
        assert ff.module(d) is not None and abs(ff.facade_dimensions(d)[0] - L0[0]) < 1e-9


def test_failed_checks_are_named():
    df = ff.enumerate_counts(L0, H0, [4, 18], [3, 16], box_max=MOULD,
                             gamma_bounds=(math.radians(15), math.radians(60)))
    lab = {(r.n_x, r.n_y): r.limit for r in df.itertuples()}
    assert lab[(4, 3)] == ""
    assert lab[(4, 16)] == "screw on facet VII, clearance"
    assert lab[(18, 3)].startswith("no module")
    with pytest.raises(ValueError, match="2h"):
        ff.solve((3000.0, 2400.0, 30.0), 4, 3, h=H0)


def test_page_shows_the_module_found():
    d = ff.solve(L0, 5, 3, 0.0, 0.0, H0)
    wb = ff.module(d)
    v = ff.page_values(d, wb)
    again = fv.build(v)
    for k in ("a", "b", "c", "gamma", "e_x", "e_y", "h"):
        assert abs(float(getattr(again, k)) - float(getattr(wb, k))) < 1e-9, k
    assert (v["n_x"], v["n_y"]) == (5, 3)



def test_page_requests():
    import facade_page as fp
    c = fp.counts(dict(L_x=L0[0], L_y=L0[1], L_z=L0[2], h=H0, M_x=MOULD[0], M_y=MOULD[1], n_x=8, n_y=6))
    ref = ff.suggest_counts(L0, H0, range(1, 9), range(1, 7), box_max=MOULD)
    assert [(r["n_x"], r["n_y"]) for r in c["rows"]] == list(zip(ref["n_x"], ref["n_y"]))
    assert c["n"] == 48 and c["rejected"][0]["limit"] == "mould L^M_x"
    r = c["rows"][0]
    s = fp.scene(dict(a=r["a"], b=r["b"], gamma=r["gamma_deg"], e_x=r["e_x"], e_y=r["e_y"], h=H0, n_x=r["n_x"], n_y=r["n_y"]))
    assert "error" not in s and np.allclose(s["numbers"]["LA"], L0, atol=1e-6)
    assert s["numbers"]["n_pieces"] == len(s["mods"]) and "plan" not in s
    assert "error" in fp.scene(dict(a=r["a"], b=r["b"], gamma=r["gamma_deg"], n_x=2, n_y=2, e_b=200.0))
    assert "fix" in s and s["fix"] == [] and s["rails"] == []                  # the modules and the screws only


def test_page_and_app():
    import facade_page as fp
    from fastapi.testclient import TestClient
    page = fp.build_page("", L=(4500.0, 2400.0, 100.0), n_max=(9, 5))
    assert '"L_x": 4500.0' in page and '"n_x": 9' in page and "__CONFIG__" not in page and "<script>__THREE__</script>" not in page
    cl = TestClient(fp.create_app())
    assert cl.get("/").status_code == 200
    assert len(cl.post("/counts", json=dict(n_x=6, n_y=4)).json()["rows"]) > 0


def test_slit_facet_thickness_in_the_table():
    """t_VI, the facet through which the slit was cut, as read from the face normals of the package."""
    df = ff.suggest_counts(L0, H0, range(1, 9), range(1, 7), box_max=MOULD)
    for _, r in df.head(3).iterrows():
        d = ff.design_of(r, L0, H0)
        assert abs(r["t_VI"] - ff.af.facet_thickness_from_package(d)["VI"]) < 1e-9
    assert "VI" in ff.count_table(df, top=1).splitlines()[0]


def test_module_tab_classes_and_screws():
    """The single module of the page: every face of the cut module in exactly one class, the facet classes
    only where the face lies in a facet plane, four screws."""
    import facade_page as fp
    d = ff.solve(L0, 8, 3, 0.0, 0.0, H0)
    wb = ff.module(d)
    M = fp.module_view(wb)
    assert {"class2", "class3", "class4"} <= set(M["meshes"]) and len(M["bolts"]) == 4
    assert np.allclose(M["t"], [d.t["I"], d.t["II"], d.t["IV"], d.t["VI"]])
    open_ = fp.module_view(ff.module(ff.solve(L0, 4, 3, 20.0, 15.0, H0)))
    assert {f"class{k}" for k in range(5)} == set(open_["meshes"])


def test_assembly_gif_from_the_frames_of_the_page(tmp_path):
    """The page sends the frames of its 3D façade in parts; the GIF has every frame, the frame time of the page
    (its speed) kept in hundredths of a second, and the last frame held, under the name of the export."""
    import base64
    import io
    import facade_page as fp
    from PIL import Image, ImageSequence

    def url(k):
        b = io.BytesIO()
        Image.new("RGB", (64, 40), (255, 255 - 40 * k, 40 * k)).save(b, "PNG")
        return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()

    assert fp.gif(dict(reset=True, frames=[url(0), url(1)]))["frames"] == 2
    assert fp.gif(dict(frames=[url(2), url(3)]))["frames"] == 4
    d = fp.gif(dict(write=dict(LA=[2999.9999, 2400.0, 100.0], n_x=4, n_y=3, ms=127)), out=tmp_path)
    assert Path(d["gif"]).name == ff.file_stem((3000, 2400, 100), 4, 3) + "_assembly.gif" == "facade_3000x2400x100_4x3_assembly.gif"
    im = Image.open(d["gif"])
    assert [f.info["duration"] for f in ImageSequence.Iterator(im)] == [130, 120, 130, 2000] and d["seconds"] == 2.38
    assert sum(fp._durations(161, 1000 / 24)) == 6670                # 160 steps of 41.67 ms: 6.67 s, not 160 x 40 ms
    assert fp.gif(dict(write=dict(LA=L0, n_x=4, n_y=3, ms=125)), out=tmp_path) == dict(error="no frames")


def test_page_thickens_v_and_vi_on_request():
    """The checkbox of the page: the module of the scene gains the volume of the moved parts, the export keeps it."""
    import facade_page as fp
    from waterbomb.symmetric import facade_view as fv
    r = fp.counts(dict(fp.DEFAULTS))["rows"][0]
    body = dict(a=r["a"], b=r["b"], gamma=r["gamma_deg"], e_x=r["e_x"], e_y=r["e_y"], h=H0, n_x=r["n_x"], n_y=r["n_y"])
    plain, thick = fp.scene(body), fp.scene(dict(body, thick=1))
    assert not plain["numbers"]["thick"] and thick["numbers"]["thick"]
    wb = fv.build(fp.values_of(dict(body, thick=1)))
    assert (thick["numbers"]["V_mod"] - plain["numbers"]["V_mod"]) * 1e6 == pytest.approx(fv.thick_volume(wb), rel=1e-9)
    assert ff.page_values(ff.design_of(ff.ranked(ff.enumerate_counts(L0, H0, [r["n_x"]], [r["n_y"]]))
                                       .iloc[0], L0, H0), wb)["thick"] == 1
