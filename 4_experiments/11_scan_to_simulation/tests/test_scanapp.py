"""Checks of the scan app: file names to scan ids, the wall measurement, the stored cuts, the page without a server, and
the widget answering the page's requests, directly and through a real kernel. Everything runs in a temporary campaign
folder, the campaigns in data/ are not touched."""
import atexit
import base64
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest

SCANS = Path(__file__).resolve().parents[1]
ROOT = Path(tempfile.mkdtemp(prefix="scanapp_test_"))
atexit.register(shutil.rmtree, ROOT, ignore_errors=True)
(ROOT / "A" / "raw").mkdir(parents=True)
os.environ["SCAN_APP_ROOT"] = str(ROOT)
sys.path.insert(0, str(SCANS))

from scanapp import campaign as cp                                # noqa: E402

sp = cp.activate("A")

from scanapp import views as vw                                   # noqa: E402
from scanapp.app import build_page                                # noqa: E402


def test_the_campaign_is_the_temporary_one():
    assert Path(sp.DATA_DIR) == ROOT / "A" and Path(sp.OUT) == ROOT / "A" / "output"


@pytest.mark.parametrize("name, sid, specimen, group, demoulded", [
    ("E04_20261006.stl", "E04_20261006", "E04", "E", None),
    ("E04-ausschalen-20261006.stl", "E04_20261006", "E04", "E", "2026-10-06"),
    ("E04-8Tage-20261014.stl", "E04_20261014", "E04", "E", "2026-10-06"),
    ("E06-K-20261002.stl", "EK06_20261002", "EK06", "EK", None),
    ("E03-ausschalen - 25092026.stl", "E03_20260925", "E03", "E", "2026-09-25"),
    ("WB2-LC3-M5.stl", "M5", "M5", "M", None),
    ("scan new.stl", "scan_new", "scan_new", "new", None),
    ("E04_3d-scan_20261014.stl", "E04_20261014", "E04", "E", None),                 # a number that is no age
    ("E04-ausschalen-2Tage-20261014.stl", "E04_20261014", "E04", "E", "2026-10-12"),  # a stated age wins
    ("E04-8-Tage-20261014.stl", "E04_20261014", "E04", "E", "2026-10-06"),
    ("E04-v2-20261014.stl", "E04_20261014", "E04", "E", None),                        # a version is no specimen
    ("E04-d7-20261014.stl", "E04_20261014", "E04", "E", None),
    ("M6-LC3.stl", "M6", "M6", "M", None),
])
def test_scan_ids_from_file_names(name, sid, specimen, group, demoulded):
    got, entry = cp.derive(name, "WB2-LC3")
    assert (got, entry["specimen"], entry["group"], entry["demoulded"]) == (sid, specimen, group, demoulded)


def test_a_project_in_front_of_a_file_name_is_no_specimen():
    assert cp.derive("WB2-LC3-M5.stl", "Demo")[0] == "M5" and cp.derive("WB2-LC3-M6.stl", "Demo")[0] == "M6"
    assert cp.derive("WB2-M7_20261101.stl", "Assembly")[1]["specimen"] == "M7"


def test_an_added_scan_gets_no_group_of_the_notebook(tmp_path):
    """In WB2-LC3 the paper set and the groups stay the lines of the code, in another campaign those lines do not count."""
    import subprocess
    c = tmp_path / "WB2-LC3"
    (c / "raw").mkdir(parents=True)
    (c / "scan_registry.json").write_text(json.dumps({"M5": dict(specimen="M5", file="M5.stl", group="M", date=None, demoulded=None),
                                                      "E09_20261101": dict(specimen="E09", file="E09.stl", group="E", date="2026-11-01", demoulded=None)}))
    code = ("import sys; sys.path.insert(0, %r); import scan_pipeline as sp; "
            "print(sp.PAPER_MODULES, sp.GROUPS['M'], 'E09_20261101' in sp.GROUPS['E'], sp.label('E09_20261101'))" % str(cp.PIPELINE))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         env=dict(os.environ, SCAN_DATA_DIR=str(c), SCAN_OUT_DIR=str(tmp_path / "o"))).stdout
    assert out.strip() == "['M1', 'M2', 'M3', 'M4'] ['M1', 'M2', 'M3', 'M4'] False E09"
    assert sp.PAPER_MODULES == [] and sp.GROUPS == {} and sp.SCAN_REGISTRY.get("M1") is None      # the temporary campaign


def test_only_a_scan_that_exists_counts_as_the_earlier_one(tmp_path):
    keep, paths = dict(sp.SCAN_REGISTRY), dict(sp.SCAN_PATHS)
    try:
        sp.SCAN_REGISTRY.update(E1=dict(specimen="E1", file="a.stl", group="E", date="2026-01-01"),
                                E2=dict(specimen="E1", file="b.stl", group="E", date="2026-01-08"),
                                E3=dict(specimen="E1", file="c.stl", group="E", date="2026-01-15"))
        (tmp_path / "a.stl").touch()
        sp.SCAN_PATHS.update(E1=str(tmp_path / "a.stl"), E2=str(tmp_path / "gone.stl"), E3=str(tmp_path / "c.stl"))
        assert sp._earlier_scan("E3") == "E1" and sp._earlier_scan("E1") is None
    finally:
        sp.SCAN_REGISTRY.clear(); sp.SCAN_REGISTRY.update(keep)
        sp.SCAN_PATHS.clear(); sp.SCAN_PATHS.update(paths)


def test_each_module_has_its_own_files_the_campaign_keeps_the_plain_names():
    cp.configure(cp.clean_module(dict(kind="TMSEB")))
    plain = [os.path.basename(f) for f in sp.cache_files("X")]
    m = sp.method_tag()                  # "_jp" for the method of the paper, "" for the former one
    names = [f"X_seed0{m}.pkl", f"X_aligned_decimated{m}.stl", f"X_positioning{m}.pkl", f"X_hz_raw_points{m}.npy",
             f"X_hz_raw_values{m}.npy", f"X_h_analytical{m}.npy"]
    if sp.FLOOR_METHOD == "hull":
        names.append(f"X_clean_hull_dF{sp.D_F:g}.npz")   # the cleaned mesh, the same for every design
    assert plain == names
    try:
        cp.configure(cp.clean_module(dict(kind="TMSEB", h=16)))
        tag = sp.CACHE_TAG
        assert tag and all(tag in os.path.basename(f) for f in sp.cache_files("X") if "_clean_" not in f)
    finally:
        cp.configure(cp.clean_module(dict(kind="TMSEB")))


def test_the_slit_values_are_no_input_of_the_page():
    """They change nothing in the geometry, only the cache tag: slit width and depth come from the facets."""
    assert not [k for k, _ in cp.PARAMS if k.startswith("s_")]
    assert "s_width" not in cp.clean_module(dict(kind="TMSEB", s_width=30))
    cp.configure(cp.clean_module(dict(kind="TMSEB", s_width=30)))
    assert sp.CACHE_TAG == sp.method_tag()          # the default design: only the tag of the method switches


def test_a_thin_module_builds():
    try:
        cp.configure(cp.clean_module(dict(kind="TMSEB", h=7)))
        assert sp.BASE_KWARGS["layers"] == [3.5] and sp.CACHE_TAG
    finally:
        cp.configure(cp.clean_module(dict(kind="TMSEB")))
    assert sp.BASE_KWARGS["layers"] == [7.5]


def test_a_cache_written_in_one_step_leaves_nothing_when_killed_half_way(tmp_path):
    f = tmp_path / "x.pkl"
    with pytest.raises(RuntimeError):
        with sp._atomic(f) as fh:
            fh.write(b"half")
            raise RuntimeError("killed")
    assert list(tmp_path.iterdir()) == []
    with sp._atomic(f) as fh:
        fh.write(b"all")
    assert f.read_bytes() == b"all" and [p.name for p in tmp_path.iterdir()] == ["x.pkl"]


def test_a_module_with_a_zero_parameter_can_be_fitted():
    """Method 1's box is relative to the start value: WB1.0 has e_y = 0."""
    try:
        cp.configure(cp.clean_module(dict(a=250, b=403.75, c=161.25, gamma=0.583, e_x=71.5, e_y=0, h=15, kind="TMS")))
        assert "e_y" not in sp.free_parameters() and len(sp.free_parameters()) == 6
        pts = np.asarray(sp.nominal_mesh.sample(1500, seed=0))
        fit = sp.fit_parameters(pts, sp.BASE_KWARGS, free_params=sp.free_parameters(), kind=sp.KIND, n_sub=300, bounds_rel=sp.M1_BOUNDS_REL)
        assert fit["fitted_kwargs"]["e_y"] == 0 and abs(fit["fitted_kwargs"]["a"] - 250) < 2
    finally:
        cp.configure(cp.clean_module(dict(kind="TMSEB")))
    assert sp.free_parameters() == sp.PARAM_NAMES


def test_the_fast_wall_measurement_gives_the_numbers_of_the_notebook():
    import trimesh
    import scan_explorer as se
    n = 0
    for axis in (0, 1):
        marks = vw.design_marks(axis)
        for st in np.arange(-380.0, 380.0, 41.0):
            seg = trimesh.intersections.mesh_plane(sp.nominal_mesh, plane_normal=np.eye(3)[axis], plane_origin=np.eye(3)[axis] * st)
            if len(seg) == 0:
                continue
            segs = np.stack([seg[:, :, 1 - axis], seg[:, :, 2]], axis=-1)
            for m in marks:
                assert vw.wall_at(segs, m) == se._wall_at(segs, m)
                n += 1
    assert n > 100


def test_the_stored_cuts_lie_on_one_grid_and_are_read_back():
    p = vw.ladder(None, 1, "A")
    L = json.loads(p.read_text())
    assert len(L["stations"]) == len(L["lines"]) == len(L["wall"]) > 100
    assert all(abs(s / L["step"] - round(s / L["step"])) < 1e-9 for s in L["stations"])
    assert L["stations"][0] == L["k0"] * L["step"] and L["marks"] == vw.design_marks(1)
    t = p.stat().st_mtime_ns
    assert vw.ladder(None, 1, "A") == p and p.stat().st_mtime_ns == t


def test_the_page_needs_no_server_and_nothing_a_webview_blocks():
    html = build_page()
    assert 'src="/vendor' not in html and "REVISION" in html              # three.js inlined
    assert "fonts.g" not in html                                          # no render-blocking web font
    assert "window.parent" not in html[html.rindex("<script>"):]          # the channel is on the frame: outputs share a window
    js = html[html.rindex("<script>"):]
    for word in ("localStorage", "XMLHttpRequest", "confirm(", "prompt(", "alert(", "window.open"):
        assert word not in js, word
    assert not re.search(r'href="/', html)
    assert len(re.findall(r"\bfetch\(", js)) == 1                         # the browser branch of api() alone


def test_the_notebook_is_the_setup_cell_and_the_page():
    nb = json.loads((SCANS / "notebooks" / "scan_app.ipynb").read_text(encoding="utf-8"))
    cells = [c for c in nb["cells"] if "".join(c["source"]).strip()]
    assert [c["cell_type"] for c in cells] == ["code", "code"]
    assert "from scanapp.widget import ScanPage" in "".join(cells[0]["source"])
    assert "".join(cells[1]["source"]).strip() == "ScanPage()"


@pytest.fixture(scope="module")
def page():
    from scanapp.widget import ScanPage
    w = ScanPage(campaign="A")
    w.out = []
    w.send = lambda msg, buffers=None: w.out.append(msg)
    yield w
    w._stop()


def call(w, method, path, **kw):
    w._answer(dict(id=len(w.out), method=method, path=path, **kw))
    msg = w.out[-1]
    return msg["status"], (json.loads(msg["text"]) if "json" in msg.get("type", "") else msg)


def test_requests_reach_the_app_of_the_campaign(page):
    status, st = call(page, "GET", "/api/state")
    assert status == 200 and st["campaign"] == "A" and st["raw"] == str(ROOT / "A" / "raw") and st["tag"] == sp.method_tag()
    assert call(page, "GET", "/api/status")[1]["state"] == "idle"
    status, err = call(page, "GET", "/api/view/none/heat")
    assert status == 404 and "not computed" in err["error"]


def test_a_file_comes_in_pieces_and_is_never_replaced(page):
    url = "/api/scans/upload?filename=E09_20261101.stl&total=10"
    piece = lambda b: base64.b64encode(b).decode()
    assert call(page, "POST", url + "&offset=0", b64=piece(b"01234"))[1]["done"] is False
    assert "E09_20261101" not in [s["id"] for s in call(page, "GET", "/api/scans")[1]["scans"]]      # hidden until complete
    assert call(page, "POST", url + "&offset=9", b64=piece(b"x"))[0] == 409                           # out of order
    assert call(page, "POST", url + "&offset=5", b64=piece(b"56789"))[1]["done"] is True
    assert (ROOT / "A" / "raw" / "E09_20261101.stl").read_bytes() == b"0123456789"
    assert call(page, "POST", url + "&offset=0", b64=piece(b"zzz"))[0] == 409                         # already there
    assert (ROOT / "A" / "raw" / "E09_20261101.stl").read_bytes() == b"0123456789"
    assert call(page, "POST", "/api/scans/upload?filename=notes.txt", b64=piece(b"x"))[0] == 400
    assert call(page, "POST", "/api/scans/upload?filename=empty.stl&total=0&offset=0", b64="")[0] == 400
    assert not (ROOT / "A" / "raw" / "empty.stl").exists()
    assert call(page, "POST", "/api/scans/upload?filename=../../evil.stl", b64=piece(b"x"))[1]["file"] == "evil.stl"
    assert (ROOT / "A" / "raw" / "evil.stl").exists()
    row = {s["id"]: s for s in call(page, "GET", "/api/scans")[1]["scans"]}["E09_20261101"]
    assert row["state"] == "new" and row["group"] == "E" and row["date"] == "2026-11-01"
    assert json.loads((ROOT / "A" / "scan_registry.json").read_text())["E09_20261101"]["specimen"] == "E09"


def test_a_file_that_cannot_be_a_scan_is_told_apart(tmp_path):
    def stl(name, data):
        f = tmp_path / name
        f.write_bytes(data)
        return f
    tri = b"\0" * 50
    assert cp.stl_problem(stl("ok.stl", b"\0" * 80 + (2).to_bytes(4, "little") + tri * 2)) is None
    assert cp.stl_problem(stl("ascii.stl", b"solid x\n facet normal 0 0 1\n endfacet\nendsolid x\n")) is None
    for name, data in (("short.stl", b"\0" * 80 + (2).to_bytes(4, "little") + tri), ("none.stl", b"solid broken\nendsolid broken\n"),
                       ("zero.stl", b"\0" * 80 + (0).to_bytes(4, "little")), ("empty.stl", b""), ("text.stl", b"not a mesh at all")):
        assert "does not read as an STL" in cp.stl_problem(stl(name, data)), name


def test_stored_results_stay_when_the_new_file_is_no_scan(page):
    """The engine looks at the file before it deletes anything, and says so in the status."""
    from scanapp import engine as en
    sid = "J01_20261101"
    raw = ROOT / "A" / "raw" / (sid + ".stl")
    raw.write_text("solid broken\nendsolid broken\n")
    call(page, "GET", "/api/scans")
    for f in sp.cache_files(sid):
        Path(f).write_text("stored")
    en.run("A", [sid], recompute=[sid])
    assert all(Path(f).read_text() == "stored" for f in sp.cache_files(sid))
    st = json.loads((ROOT / "A" / "app" / "status.json").read_text())
    assert st["state"] == "failed" and "does not read as an STL" in st["scans"][sid]["error"] and st["set"] == cp.set_name() == f"TMSEB{sp.method_tag()}_cast"
    for f in sp.cache_files(sid):
        os.remove(f)
    # the failure shows on this module, not on another one
    row = lambda: {s["id"]: s for s in call(page, "GET", "/api/scans")[1]["scans"]}[sid]
    assert row()["state"] == "failed"
    assert call(page, "PUT", "/api/module", json=dict(kind="TMSEB", h=16))[0] == 200
    assert row()["state"] == "new"
    assert call(page, "PUT", "/api/module", json=dict(kind="TMSEB", preset="WB2.0"))[0] == 200
    raw.unlink()
    (ROOT / "A" / "app" / "status.json").unlink()


def test_the_poll_sees_results_another_process_computes_or_deletes():
    sig = lambda: cp.signature("A")[0]
    first = sig()
    f = Path(sp.cache_files("Z9")[0])
    f.write_text("from the notebook")
    second = sig()
    assert second != first
    time.sleep(0.01)
    f.unlink()
    assert sig() != second
    a = Path(sp.cache_files("Z9")[3])
    a.write_text("h")
    assert sig() != second
    a.unlink()


def test_a_typing_error_in_the_registry_costs_at_most_its_entry(tmp_path):
    import subprocess
    c = tmp_path / "WB2-LC3"
    (c / "raw").mkdir(parents=True)
    code = "import sys; sys.path.insert(0, %r); import scan_pipeline as sp; print(sorted(set(sp.SCAN_REGISTRY) - sp.CODE_SCANS), sp.PAPER_MODULES)" % str(cp.PIPELINE)
    run = lambda: subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                                 env=dict(os.environ, SCAN_DATA_DIR=str(c), SCAN_OUT_DIR=str(tmp_path / "o"))).stdout
    (c / "scan_registry.json").write_text('{"A1": {"specimen": "A1",}}')
    out = run()
    assert "UNREADABLE scan_registry.json" in out and "[] ['M1', 'M2', 'M3', 'M4']" in out
    (c / "scan_registry.json").write_text(json.dumps({"E9_1": dict(specimen="E9", file="e.stl", group="E", date="2026-11-01", demoulded="06.10.2026"),
                                                      "E9_2": dict(specimen="E9", file="f.stl", group="E", date="2026-11-01", demoulded="2026-10-06"),
                                                      "E9_3": "not an entry"}))
    out = run()
    assert "E9_1 left out" in out and "E9_3 left out" in out and "['E9_2'] ['M1', 'M2', 'M3', 'M4']" in out


def test_the_page_lives_with_a_registry_being_edited_and_reads_the_correction(page):
    reg, raw = ROOT / "A" / "scan_registry.json", ROOT / "A" / "raw" / "E77_20261101.stl"
    raw.write_bytes(b"x")
    rows = lambda: {s["id"]: s for s in call(page, "GET", "/api/scans")[1]["scans"]}
    assert rows()["E77_20261101"]["label"] == "E77"
    good = json.loads(reg.read_text())
    good["E77_20261101"]["demoulded"] = "2026-10-25"                       # a correction by hand reaches the open page
    reg.write_text(json.dumps(good))
    assert rows()["E77_20261101"]["label"] == "E77 d7"
    broken = reg.read_text()[:-5]
    reg.write_text(broken)                                                 # half way through the edit
    (ROOT / "A" / "raw" / "E78_20261101.stl").write_bytes(b"x")
    status, r = call(page, "GET", "/api/scans")
    assert status == 200 and "E78_20261101" in [s["id"] for s in r["scans"]] and r["problems"][0].startswith("UNREADABLE")
    assert reg.read_text() == broken                                       # the file is left to the hand that edits it
    reg.write_text(json.dumps(good))
    assert "E78_20261101" in json.loads(reg.read_text()) or rows()["E78_20261101"]
    assert "E78_20261101" in json.loads(reg.read_text())
    raw.unlink(); (ROOT / "A" / "raw" / "E78_20261101.stl").unlink()
    call(page, "GET", "/api/scans")


def test_one_preset_that_does_not_read_costs_only_itself(page, monkeypatch, tmp_path):
    monkeypatch.setattr(cp, "PRESETS", tmp_path)
    (tmp_path / "WB2.0.json").write_text(json.dumps(dict(a=120, stage="TMSEB")))
    (tmp_path / "none.json").write_text(json.dumps(dict(a=None)))
    (tmp_path / "list.json").write_text("[1, 2]")
    (tmp_path / "text.json").write_text("not json")
    status, st = call(page, "GET", "/api/state")
    assert status == 200 and list(st["presets"]) == ["WB2.0"] and sorted(st["bad_presets"]) == ["list.json", "none.json", "text.json"]


def test_a_plain_page_comes_back_to_the_campaign_of_the_last_session():
    assert cp.last_campaign() == "A"
    cp.remember_campaign("gone")
    assert cp.last_campaign() == cp.DEFAULT
    cp.remember_campaign("A")


def test_a_worker_failure_is_read_from_the_part_of_its_own_scan(tmp_path):
    import subprocess
    from scanapp import engine as en
    log = tmp_path / "log"
    log.write_text("=== E01  (a.stl)\nValueError: alignment of E01 failed\n\n=== E02  (b.stl)\nsomething else\n")
    e = subprocess.CalledProcessError(-9, "x")
    assert "the worker stopped" in en.reason(e, log, "E02")
    assert en.reason(e, log, "E01") == "in the worker: ValueError: alignment of E01 failed"


def test_binary_data_comes_back_as_base64(page):
    sid = "E09_20261101"
    call(page, "GET", "/api/scans")
    for f in sp.cache_files(sid):
        Path(f).parent.mkdir(parents=True, exist_ok=True)
        Path(f).touch()
    time.sleep(0.05)
    d = vw.view_dir(sid, "A")
    blob = bytes(range(256)) * 5000
    (d / "heat.json").write_text('{"hz": 1}')
    (d / "mesh.bin").write_bytes(blob)
    status, msg = call(page, "GET", "/api/view/%s/mesh" % sid)
    assert status == 200 and msg["type"].startswith("application/octet-stream") and base64.b64decode(msg["b64"]) == blob
    assert call(page, "GET", "/api/view/%s/heat" % sid)[1] == {"hz": 1}
    status, st = call(page, "GET", "/api/scans")
    assert status == 200                                                  # the empty caches of this scan do not stop the list
    for f in sp.cache_files(sid):
        os.remove(f)


def test_a_recalculated_scan_is_cut_from_its_new_mesh():
    sid = "S1"
    f = Path(sp.cache_files(sid)[1])
    sec = vw.Sections()
    sp.nominal_mesh.export(f)
    a = sec._cut(sid, 1, 0.0, [])
    moved = sp.nominal_mesh.copy(); moved.apply_translation([0, 0, 50.0])
    moved.export(f)
    os.utime(f, (time.time() + 5, time.time() + 5))
    b = sec._cut(sid, 1, 0.0, [])
    assert a["lines"] != b["lines"] and abs(b["lines"][0][1] - a["lines"][0][1] - 50.0) < 1.0
    f.unlink()


def test_a_replaced_file_reads_as_changed_even_with_an_older_date(page):
    raw = ROOT / "A" / "raw" / "R01_20261101.stl"
    raw.write_bytes(b"first file")
    call(page, "GET", "/api/scans")
    sid = "R01_20261101"
    for f in sp.cache_files(sid):
        Path(f).touch()
    time.sleep(0.01)
    (vw.view_dir(sid, "A") / "summary.json").write_text("{}")             # a stored result, the caches here are empty
    rows = {s["id"]: s for s in call(page, "GET", "/api/scans")[1]["scans"]}
    assert rows[sid]["state"] == "computed" and rows[sid]["stamp"] > 0
    raw.write_bytes(b"another, longer file")
    os.utime(raw, (time.time() - 86400, time.time() - 86400))
    assert {s["id"]: s for s in call(page, "GET", "/api/scans")[1]["scans"]}[sid]["state"] == "stale"
    for f in sp.cache_files(sid):
        os.remove(f)
    raw.unlink()


def test_two_scans_with_one_label_are_told_apart(page):
    for n in ("L07_20261101.stl", "L07_20261102.stl"):
        (ROOT / "A" / "raw" / n).write_bytes(b"x")
    rows = {s["id"]: s for s in call(page, "GET", "/api/scans")[1]["scans"]}
    assert rows["L07_20261101"]["label"] == "L07_20261101" and rows["L07_20261102"]["label"] == "L07_20261102"
    for n in ("L07_20261101.stl", "L07_20261102.stl"):
        (ROOT / "A" / "raw" / n).unlink()


def test_a_preset_is_replaced_only_when_asked(page, monkeypatch, tmp_path):
    monkeypatch.setattr(cp, "PRESETS", tmp_path)
    (tmp_path / "WB2.0.json").write_text(json.dumps(dict(a=1, stage="TMSEB", bolt="M10")))
    assert call(page, "POST", "/api/presets", json=dict(name="P1"))[0] == 200
    saved = json.loads((tmp_path / "P1.json").read_text())
    assert saved["a"] == 120 and saved["name"] == "P1" and saved["bolt"] == "M10"
    (tmp_path / "P1.json").write_text("{}")
    assert call(page, "POST", "/api/presets", json=dict(name="P1"))[0] == 409 and (tmp_path / "P1.json").read_text() == "{}"
    assert call(page, "POST", "/api/presets", json=dict(name="P1", overwrite=True))[0] == 200 and (tmp_path / "P1.json").read_text() != "{}"
    assert call(page, "PUT", "/api/module", json=dict(kind="TMSEB", preset="WB2.0"))[0] == 200


def test_the_choices_of_the_page_are_kept(page):
    assert call(page, "GET", "/api/ui")[1] == {}
    assert call(page, "PUT", "/api/ui", json=dict(tab="sections", cmp=["M1", None, None], zex=1))[0] == 200
    assert call(page, "GET", "/api/ui")[1]["cmp"][0] == "M1"


def test_the_module_changes_the_stored_set_and_comes_back(page):
    wb1 = dict(a=250, b=403.75, c=161.25, gamma=0.583, e_x=71.5, e_y=0, h=15, kind="TMS", preset="WB1.0")
    status, st = call(page, "PUT", "/api/module", json=wb1)
    assert status == 200 and st["set"].startswith("TMS_") and st["tag"]
    assert call(page, "GET", "/api/nominal")[1]["kind"] == "TMS"
    wb2 = dict(a=120, b=330, c=80, gamma=0.524, e_x=40, e_y=20, h=15, kind="TMSEB", preset="WB2.0")
    status, st = call(page, "PUT", "/api/module", json=wb2)
    assert status == 200 and st["set"] == f"TMSEB{sp.method_tag()}_cast" and st["tag"] == sp.method_tag()


def test_the_results_table_goes_to_the_results_folder(page):
    status, r = call(page, "POST", "/api/results/export")
    assert status == 200 and Path(r["file"]).parent == Path(sp.OUT) and Path(r["file"]).read_text().startswith("scan,file,")


def test_another_campaign_opens_in_the_same_process(page):
    first = page.app
    status, r = call(page, "POST", "/api/campaign", json=dict(name="B new", create=True))
    assert status == 200 and r == dict(ok=True, campaign="B_new", switched=True)
    assert page.app is not first and first.state.stop.is_set() and not first.state.warm.is_alive()
    st = call(page, "GET", "/api/state")[1]
    assert st["campaign"] == "B_new" and Path(sp.DATA_DIR) == ROOT / "B_new" and Path(sp.OUT) == ROOT / "B_new" / "output"
    assert st["raw"] == str(ROOT / "B_new" / "raw")
    assert call(page, "GET", "/api/scans")[1]["scans"] == []
    assert call(page, "POST", "/api/campaign", json=dict(name="nowhere"))[0] == 404
    status, r = call(page, "POST", "/api/campaign", json=dict(name="A"))
    assert status == 200 and Path(sp.DATA_DIR) == ROOT / "A"
    assert "E09_20261101" in [s["id"] for s in call(page, "GET", "/api/scans")[1]["scans"]]


def test_requests_finishing_together_open_a_campaign_once(page):
    import threading
    opened = []
    real = page._open
    page._open = lambda name: (opened.append(name), real(name))
    try:
        page.app.state.switch_to = "B_new"
        ts = [threading.Thread(target=page._switch_if_asked) for _ in range(6)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        assert opened == ["B_new"] and call(page, "GET", "/api/state")[1]["campaign"] == "B_new"
        page.app.state.switch_to = "A"
        page._switch_if_asked()
        assert opened == ["B_new", "A"] and Path(sp.DATA_DIR) == ROOT / "A"
    finally:
        del page._open


def test_a_campaign_that_cannot_open_leaves_the_page_where_it_was(page, monkeypatch):
    (ROOT / "Bad" / "raw").mkdir(parents=True)
    (ROOT / "Bad" / "app").mkdir()
    (ROOT / "Bad" / "app" / "module.json").write_text(json.dumps(dict(kind="TMSEB", h=500)))
    status, r = call(page, "POST", "/api/campaign", json=dict(name="Bad"))
    assert status == 500 and "error" in r
    assert page.app.state.switch_to is None
    status, st = call(page, "GET", "/api/state")
    assert status == 200 and st["campaign"] == "A" and Path(sp.DATA_DIR) == ROOT / "A" and call(page, "GET", "/api/status")[0] == 200
    assert page.app.state.warm.is_alive()
    shutil.rmtree(ROOT / "Bad")


def test_a_new_page_closes_the_one_before():
    from scanapp.widget import ScanPage
    first = ScanPage._live
    second = ScanPage(campaign="A")
    try:
        assert first is not second and first is not None and ScanPage._live is second
        assert first.comm is None and not first.app.state.warm.is_alive() and second.app.state.warm.is_alive()
    finally:
        second.out = []
        second.send = lambda msg, buffers=None: second.out.append(msg)
        globals()["_second"] = second


def test_the_calculation_is_detached_from_this_process(tmp_path):
    """Its parent is the init process: VS Code signals every descendant of a kernel on Restart and Interrupt. A stand-in
    takes the place of the engine, the launcher is the one of the app."""
    import subprocess
    from scanapp.app import _LAUNCH, _engine_alive, _read_pid
    stand_in = tmp_path / "scanapp.engine.py"
    stand_in.write_text("import time; time.sleep(30)")
    subprocess.run([sys.executable, "-c", _LAUNCH, str(tmp_path / "log"), str(tmp_path / "pid"), sys.executable, str(stand_in)], check=True)
    pid = _read_pid(tmp_path / "pid")
    try:
        assert pid and _engine_alive(pid)
        info = subprocess.run(["ps", "-o", "ppid=", "-o", "pgid=", "-p", str(pid)], capture_output=True, text=True).stdout.split()
        assert info[0] == "1" and info[1] == str(pid)
    finally:
        os.kill(pid, 15)
    for _ in range(100):
        if not _engine_alive(pid):
            break
        time.sleep(0.05)
    assert not _engine_alive(pid)
    assert not _engine_alive(os.getpid())                                  # a live process that is no engine does not count


def test_a_real_kernel_answers_through_the_comm_channel():
    """The page's requests as comm messages to a real kernel, the answers from its worker threads over IOPub, and not a
    line of text in the output of the cell."""
    from jupyter_client.manager import start_new_kernel
    km, kc = start_new_kernel(kernel_name="python3", extra_arguments=[],
                              env=dict(os.environ, SCAN_APP_ROOT=str(ROOT), PYTHONPATH=str(SCANS)), stderr=None)
    try:
        code = "from scanapp.widget import ScanPage\nw = ScanPage(campaign='A')\nw"
        run = kc.execute(code)
        comm, noise, done, t0 = None, [], False, time.time()
        while not done and time.time() - t0 < 180:
            m = kc.get_iopub_msg(timeout=180)
            kind, c = m["msg_type"], m["content"]
            if kind == "comm_open" and c["data"].get("state", {}).get("_model_name") == "AnyModel":
                comm = c["comm_id"]
                assert "export default" in c["data"]["state"]["_esm"] and "REVISION" in c["data"]["state"]["page"]
            elif kind in ("stream", "error"):
                noise.append(c)
            elif kind == "status" and c["execution_state"] == "idle" and m["parent_header"].get("msg_id") == run:
                done = True
        assert comm and done and not noise, noise

        def send(i, method, path, **kw):
            msg = kc.session.msg("comm_msg", dict(comm_id=comm, data=dict(method="custom", content=dict(id=i, method=method, path=path, **kw))))
            kc.shell_channel.send(msg)

        send("a", "GET", "/api/state")
        send("b", "GET", "/api/status")
        send("c", "POST", "/api/scans/upload?filename=E10_20261101.stl&total=4&offset=0", b64=base64.b64encode(b"abcd").decode())
        send("d", "GET", "/api/view/none/mesh")
        got, t0 = {}, time.time()
        while len(got) < 4 and time.time() - t0 < 60:
            m = kc.get_iopub_msg(timeout=60)
            if m["msg_type"] == "comm_msg" and m["content"]["comm_id"] == comm and m["content"]["data"].get("method") == "custom":
                got[m["content"]["data"]["content"]["id"]] = m["content"]["data"]["content"]
            elif m["msg_type"] in ("stream", "error"):
                noise.append(m["content"])
        assert sorted(got) == ["a", "b", "c", "d"], got.keys()
        assert json.loads(got["a"]["text"])["campaign"] == "A" and got["a"]["status"] == 200
        assert json.loads(got["b"]["text"])["state"] == "idle"
        assert json.loads(got["c"]["text"])["done"] is True and (ROOT / "A" / "raw" / "E10_20261101.stl").read_bytes() == b"abcd"
        assert got["d"]["status"] == 404
        assert not noise, noise
    finally:
        kc.stop_channels()
        km.shutdown_kernel(now=True)
