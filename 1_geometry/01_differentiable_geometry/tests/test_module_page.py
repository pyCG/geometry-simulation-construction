"""The module page: the scene of the module and of the assembly, the exports and the page (pytest)."""
import base64
import csv
import json

import numpy as np
import pytest

from waterbomb.symmetric import module_page as mp


def _names(res, key):
    return [m["name"] for m in res[key]]


def test_the_presets_folder_is_seeded_with_wb20_first(tmp_path):
    P = mp.presets(tmp_path / "presets")
    assert list(P) == ["WB2.0", "WB1.0"]
    assert sorted(f.name for f in (tmp_path / "presets").glob("*.json")) == ["WB1.0.json", "WB2.0.json"]
    assert P["WB1.0"]["stage"] == "TMSB" and (P["WB1.0"]["n_x"], P["WB1.0"]["n_y"]) == (2, 2)
    assert len(json.loads(P["WB1.0"]["bolt_config"])) == 2 and P["WB1.0"]["bolt"] == "M10"
    cfg = json.loads(P["WB2.0"]["bolt_config"])
    assert len(cfg) == 2 and all(len(e) == 6 for e in cfg) and P["WB2.0"]["bolt"] == "M10"


def test_a_saved_preset_reads_back_and_a_seed_never_overwrites_it(tmp_path):
    folder = tmp_path / "presets"
    path = mp.save_preset("my test/1", dict(a=130.0, stage="TMSE", bolt="M12"), folder)
    assert path.name == "my_test_1.json"
    P = mp.presets(folder)
    assert P["my_test_1"]["a"] == 130.0 and P["my_test_1"]["stage"] == "TMSE" and P["my_test_1"]["name"] == "my_test_1"
    (folder / "WB2.0.json").write_text(json.dumps(dict(P["my_test_1"], a=99.0)))
    mp.seed_presets(folder)
    assert mp.presets(folder)["WB2.0"]["a"] == 99.0


def test_the_app_saves_a_preset(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    monkeypatch.setattr(mp, "PRESETS_DIR", tmp_path / "presets")
    r = TestClient(mp.create_app()).post("/preset", json=dict(name="from page", values=dict(mp.defaults(), b=300.0)))
    assert r.status_code == 200 and r.json()["name"] == "from_page" and r.json()["presets"]["from_page"]["b"] == 300.0


def test_the_module_scene_has_the_module_its_flat_state_and_the_centroids():
    res = mp.solve({})
    assert _names(res, "meshes") == ["module", "flat"] and {"C", "C'", "M", "projection"} == set(_names(res, "points"))
    C = np.frombuffer(base64.b64decode(res["points"][0]["pos"]), np.float32).reshape(-1, 3)
    assert C.shape == (28, 3) and np.abs(C[:, 2]).max() < 1e-4                     # C lies on the table
    flat = np.frombuffer(base64.b64decode(res["meshes"][1]["pos"]), np.float32).reshape(-1, 3)
    assert abs(flat[:, 2].min()) < 1e-3 and abs(flat[:, 2].max() - 15.0) < 1e-3       # the flat slab of thickness h
    assert "M10" in res["design"] and "TMSEB" in res["design"]


def test_the_assembly_scene_places_every_piece_and_the_bolts():
    res = mp.solve(dict(scope="assembly", bolts=True))
    n = sum(len(m["instances"] or []) for m in res["meshes"] if m["name"] != "bolts")
    assert n == 18 and "bolts" in _names(res, "meshes")


def test_an_invalid_module_is_not_shown_and_says_why():
    """A module that breaks a constraint is not drawn (user, 19 Nov 2026: "non valid geometries in the forward case should not be
    shown"): no meshes, and the reason for the note in the view."""
    res = mp.solve(dict(a=60.0, b=100.0, bolt_config=""))
    assert not res["meshes"] and res["invalid"] and ("not valid" in res["checks"] or "no module" in res["checks"] or "not built" in res["checks"])
    ok = mp.solve(dict(mp.presets()["WB2.0"]))
    assert ok["meshes"] and not ok.get("invalid")


def test_the_export_writes_the_drawings_the_stl_and_the_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(mp, "OUT", tmp_path)
    out = mp.export(dict(what="all", name="test run"))
    names = sorted(f.split("/")[-1] for f in out["files"])
    assert names == ["assembly_2x3_TMSEB.stl", "folding_table.csv", "folding_table.pdf", "inputs.json",
                     "module_E_TMSEB.stl", "module_E_TMSEB_flat.stl"]
    stl = (tmp_path / "test_run" / "module_E_TMSEB.stl").read_bytes()
    n = int.from_bytes(stl[80:84], "little")
    assert len(stl) == 84 + 50 * n and n > 100
    assert json.loads((tmp_path / "test_run" / "inputs.json").read_text())["bolt"] == "M10"


def test_the_page_holds_three_and_the_controls():
    html = mp.build_page("")
    assert "THREE.WebGLRenderer" in html and '"WB2.0"' in html and "__module_comm" in html and "__PARAMS__" not in html
    assert 'id="export_top"' in html and 'id="add_preset"' in html


def test_the_wb10_preset_builds_its_module_and_assembly():
    for scope in ("module", "assembly"):
        res = mp.solve(dict(mp.WB10, scope=scope))
        assert res["meshes"] and "TMS" in res["design"] and "not built" not in res["checks"]


def test_the_default_doe_is_the_wcsmo_campaign():
    doe = mp.wcsmo_doe()
    assert doe["method"] == "full factorial" and doe["levels"]["stage"] == "TMSE" and doe["levels"]["c"] == "flat"
    pts = mp.doe_points(doe)
    assert len(pts) == 90 and pts[0][1] == "P001_a150_b200_g0.5"
    v = pts[-1][2]
    assert (v["a"], v["b"], v["gamma"], v["e_x"], v["e_y"], v["h"], v["flat_rule"]) == (600, 600, 0.7, 40, 20, 15, True)
    assert "c" not in v and "n_x" not in v                       # c by the flat rule, n_x only for the assembly


def test_the_doe_levels_read_lists_ranges_and_the_flat_rule():
    assert mp.doe_levels("a", "150:600:150") == [150.0, 300.0, 450.0, 600.0]
    assert mp.doe_levels("c", "flat, 80 80") == ["flat", 80.0] and mp.doe_levels("h", "") == []
    assert mp.doe_levels("stage", "tms TMSE") == ["TMS", "TMSE"] and mp.doe_levels("n_x", "1, 2.0") == [1, 2]
    for name, text in (("a", "1:x:2"), ("stage", "TMZ"), ("n_y", "0")):
        with pytest.raises(ValueError):
            mp.doe_levels(name, text)
    pts = mp.doe_points(dict(levels=dict(a="300", b="400", c="flat, 90", n_x="1, 2")), scope="assembly")
    assert [p[1] for p in pts] == ["P001_cflat_nx1", "P002_cflat_nx2", "P003_c90_nx1", "P004_c90_nx2"]
    assert pts[2][2]["flat_rule"] is False and pts[2][2]["c"] == 90.0


def test_the_rovings_are_closed_prisms_of_the_roving_area():
    X, T = mp.tubes([[0, 0, 0], [0, 0, 10], [0, 0, 0], [10, 0, 0]], 1.85)
    E = np.sort(T[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    _, k = np.unique(E, axis=0, return_counts=True)
    assert (k == 2).all()                                       # every edge between two triangles: closed
    V = X[T]
    vol = np.einsum("ij,ij->i", V[:, 0], np.cross(V[:, 1], V[:, 2])).sum() / 6.0
    assert abs(vol - 2 * 1.85 * 10) < 1e-9                       # outward faces, area x length


def test_the_doe_writes_one_folder_per_valid_module_and_keeps_it(tmp_path, monkeypatch):
    monkeypatch.setattr(mp, "DOE_ROOT", tmp_path)
    monkeypatch.setattr(mp, "CAMPAIGN", tmp_path / "no campaign")
    doe = dict(mp.wcsmo_doe(), name="t", levels=dict(mp.wcsmo_doe()["levels"], a="150, 600", b="200", gamma="0.5"))
    out = mp.doe_export(dict(doe=doe))
    assert (out["points"], out["valid"], out["written"], out["not_valid"]) == (2, 1, 1, 1)
    root = tmp_path / "DoE_modules" / "t"
    assert sorted(f.name for f in root.iterdir()) == ["P001_a150", "doe.csv"]            # the invalid P002 has none
    assert sorted(f.name for f in (root / "P001_a150").iterdir()) == ["inputs.json", "module.stl", "warp.stl",
                                                                      "weft.stl"]
    rows = list(csv.DictReader(open(root / "doe.csv")))
    assert len(rows) == 1 and rows[0]["folder"] == "P001_a150" and rows[0]["stage"] == "TMSE"
    assert json.loads((root / "P001_a150" / "inputs.json").read_text())["roving_area"] == {"warp": 1.85, "weft": 0.67}
    assert mp.doe_export(dict(doe=doe))["kept"] == 1 and mp.doe_export(dict(doe=doe), recalculate=True)["written"] == 1
    mp.doe_export(dict(doe=dict(doe, levels=dict(doe["levels"], a="600"))))
    assert [f.name for f in root.iterdir()] == ["doe.csv"]                              # the folders that are gone


def test_a_violated_bolt_constraint_is_not_valid(tmp_path, monkeypatch):
    monkeypatch.setattr(mp, "DOE_ROOT", tmp_path)
    doe = dict(name="b", levels=dict(stage="TMSEB", a="120", b="330"))
    out = mp.doe_export(dict(mp.presets()["WB2.0"], d1=-60.0, d2=-60.0, bolt_config="", doe=doe))
    assert (out["valid"], out["not_valid"]) == (0, 1) and not list((tmp_path / "DoE_modules" / "b").glob("P*"))


def test_the_app_runs_the_doe_in_a_thread(tmp_path, monkeypatch):
    import time
    from fastapi.testclient import TestClient
    monkeypatch.setattr(mp, "DOE_ROOT", tmp_path)
    client = TestClient(mp.create_app())
    doe = dict(mp.wcsmo_doe(), levels=dict(mp.wcsmo_doe()["levels"], a="300", b="400", gamma="0.6", n_x="1, 2", n_y="1"))
    assert len(client.post("/doe", json=dict(doe=doe, scope="assembly")).json()["points"]) == 2
    assert client.post("/doe", json=dict(doe=dict(levels=dict(a="x")))).json()["error"]
    assert client.post("/doe_stl", json=dict(scope="assembly", doe=doe)).json()["state"] == "running"
    for _ in range(200):
        s = client.post("/doe_status", json={}).json()
        if s["state"] != "running":
            break
        time.sleep(0.05)
    assert s["state"] == "done" and s["result"]["written"] == 2
    assert (tmp_path / "DoE_assemblies" / "WCSMO2027" / "P002_nx2" / "assembly.stl").exists()


def test_a_campaign_module_gets_the_monitor_of_its_first_run(tmp_path, monkeypatch):
    camp = tmp_path / "runs"
    (camp / "ATENA_input_files").mkdir(parents=True)
    (camp / "ATENA_monitors").mkdir()
    for run in (6, 7):                                          # two runs of one geometry, the first one counts
        (camp / "ATENA_input_files" / ("FLAT_MODULE_run_%03d_a150_b200_c101.391_ex40_ey20_sx12.7_sy12.7_g0.5_t15"
                                       "_cov5_nl1.txt" % run)).write_text("deck")
        (camp / "ATENA_monitors" / ("FLAT_MODULE_%03d.csv" % run)).write_text("run %d" % run)
    monkeypatch.setattr(mp, "CAMPAIGN", camp)
    monkeypatch.setattr(mp, "DOE_ROOT", tmp_path / "out")
    p = mp.inputs(dict(mp.presets()["WB2.0"], a=150, b=200, gamma=0.5, stage="TMSE", flat_rule=True))
    assert mp.campaign_monitor(p).name == "FLAT_MODULE_006.csv"
    assert mp.campaign_monitor(dict(p, stage="TMSEB")) is None and mp.campaign_monitor(dict(p, b=300.0)) is None
    doe = dict(name="m", levels=dict(mp.wcsmo_doe()["levels"], a="150", b="200, 300", gamma="0.5"))
    assert mp.doe_export(dict(mp.presets()["WB2.0"], doe=doe))["fe_monitors"] == 1
    root = tmp_path / "out" / "DoE_modules" / "m"
    assert (root / "P001_b200" / "FLAT_MODULE_006.csv").read_text() == "run 6" and not list((root / "P002_b300").glob("*.csv"))
    assert [r["fe_monitor"] for r in csv.DictReader(open(root / "doe.csv"))] == ["FLAT_MODULE_006.csv", ""]


def test_the_wb10_preset_has_its_bolt_openings():
    """WB1.0 is the slit module with bolts (TMSB): 2 bolts a quarter, each an opening at its own hole and one at its
    partner, through both faces of the plate; the two holes of the top trapezoid are the measured A and B."""
    import numpy as np
    p = mp.inputs(mp.seeds()["WB1.0"]); m = mp.model(p)
    got, shown, msgs = mp.pieces(m, p["stage"])
    assert shown == "TMSB" and not msgs
    faces = got["E"][1]
    assert sum(len(f) - 1 for f in faces if len(f) and isinstance(f[0], (list, tuple))) == 2 * 2 * 2 * 4
    A = [[102.35, 108.8, 38.49], [180.96, 333.51, 117.95]]                 # WB1.0/wb10_parameters.json, holes A and B
    for e, t in zip(m["wb"].bolt_entries_TMSB, A):
        assert np.linalg.norm(np.asarray(e["c_outer"]) - t) < 0.1
