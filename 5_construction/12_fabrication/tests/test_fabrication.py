"""Checks of the fabrication scripts on the WB 2.0 module: the facet thicknesses the spacers are built from, the
standard spacer set, the STL files of the spacers, the spacer page without a server, and the casting formwork (every
part closed and on the print bed, the demoulding sequence free).  Files go to a temporary folder only."""
import pytest

import formwork as fw
import formwork_steps as steps
import spacer_page as sp
import textile_clip as tc


@pytest.fixture(scope="module")
def wb20():
    return sp.module_of(sp.body_for("VII"))


def test_the_facet_thickness_of_wb20_follows_from_h_and_the_facet_normal(wb20):
    t = {k: round(v, 2) for k, v in tc.facet_thickness(wb20).items()}
    assert (t["IV"], t["VII"], t["V"], t["VI"]) == (14.67, 14.67, 7.34, 7.34)
    assert round(tc.facet_thickness(wb20, dz={"VII": 3})["VII"], 2) == 11.73        # upper formwork 3 mm lower on VII


def test_the_standard_spacers_of_wb20():
    rows, without, _ = sp.spacer_set(sp.body_for("VII"))
    got = [(r["facets"], r["dz"], r["t"], r["count"]) for r in rows]
    assert got == [(["IV", "VII"], 0.0, 14.67, 48), (["V", "VI"], 0.0, 7.34, 16), (["VII"], 3.0, 11.73, 24)]
    assert without == ["I", "II", "III"]


def test_the_derived_lengths_of_the_default_spacer():
    d = sp.derive(sp.body_for("VII"))
    assert (d["t"], d["z_t"], d["w_a"], d["l_s"], d["c_c"]) == (14.67, 7.33, 1.5, 5.1, 0.03)


def test_every_spacer_of_the_set_is_a_closed_pin_and_socket_written_as_stl(tmp_path):
    import trimesh
    rows, _, _ = sp.spacer_set(sp.body_for("VII"))
    for r in rows:
        for piece, m in r["spacer"].meshes().items():
            assert m.is_watertight and m.is_volume and m.body_count == 1, (r["facets"], piece)
    paths = sp.set_stl_files(sp.body_for("VII"), folder=tmp_path)
    assert set(paths) == {"cone_IV_VII", "cone_V_VI", "cone_VII_dz3"}
    for files in paths.values():
        assert len(files) == 2 and all(len(trimesh.load(f).faces) > 0 for f in files)


def test_the_spacer_page_needs_no_server():
    html = sp.build_page()                                  # three.js inlined from the waterbomb package, no CDN
    assert sp.THREE_JS.exists() and "cdnjs" not in html and "__SERVER__" not in html and "WB2.0" in html


@pytest.fixture(scope="module")
def formwork20():
    wb, stage = steps.module("WB2.0")
    return fw.build(wb, fw.FormworkDesign(cast=stage))


def test_every_part_of_the_wb20_formwork_is_closed_and_fits_the_bed(formwork20):
    parts = fw.part_table(formwork20)
    assert len(parts) > 0
    assert parts["watertight"].all() and (parts["pieces"] == 1).all() and parts["fits"].all()


def test_the_wb20_formwork_comes_off_the_cast_module(formwork20):
    steps_ = fw.demould_check(formwork20)
    assert [s["free"] for s in steps_] == [True] * len(steps_) and len(steps_) == 4
