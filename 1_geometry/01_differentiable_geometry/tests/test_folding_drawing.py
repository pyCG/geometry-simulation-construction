"""The technical drawings of the folding table: two A3 sheets as one well-formed PDF, their points as CSV, and the
WB2.0 bolt layout fitted to WB2.0-Reference.3dm (pytest)."""
import csv
import io
import json
import os
import re

import pytest

from waterbomb import WaterbombModule
from waterbomb.symmetric import folding_drawing as fd
from waterbomb.symmetric import folding_table as ft

BASE = dict(a=162.39, b=400.13, c=103.44, e_x=25.0, e_y=20.0, gamma=0.6064, h=15.0, d1=35.0, d2=5.0, d_b=10.0)
WB20 = dict(a=120, b=330, c=80, gamma=0.524, e_x=40, e_y=20, h=15, d_b=10.0, e_b=36, d1=31, d2=14)
WB20_JSON = os.path.join(os.path.dirname(__file__), "..", "WB2.0", "wb20_parameters.json")


@pytest.fixture(scope="module", params=["BASE", "WB20"])
def table(request):
    return ft.folding_table(WaterbombModule(**(BASE if request.param == "BASE" else WB20)), "TMSEB")


def test_the_pdf_has_two_a3_pages_and_a_valid_cross_reference(table):
    pdf = fd.drawing_bytes(table, "2026-10-16")
    assert pdf.startswith(b"%PDF-1.4") and pdf.rstrip().endswith(b"%%EOF")
    assert len(re.findall(rb"/Type /Page ", pdf)) == 2
    assert len(re.findall(rb"/MediaBox \[0 0 1190\.551 841\.890\]", pdf)) == 2
    xref = int(pdf[pdf.rindex(b"startxref") + 9:].split()[0])
    entries = pdf[xref:].split(b"\n")[3:]
    for n, entry in enumerate(entries, 1):
        if not entry.endswith(b" n "):
            break
        offset = int(entry[:10])
        assert pdf[offset:].startswith(b"%d 0 obj" % n)
    assert fd.drawing_bytes(table, "2026-10-16") == pdf            # no time stamp, equal drawings give equal bytes


def test_the_points_are_corners_of_the_lower_face_with_their_folded_position(table):
    q = fd.quarter(table)
    surface = {(round(r["x_flat"], 3), round(r["y_flat"], 3)): r for r in table["rows"]
               if r["kind"] == "surface" and r["quarter"] == "ur"}
    assert len(q["points"]) >= 10
    for p in q["points"]:
        r = surface[(round(p[0], 3), round(p[1], 3))]
        assert abs(r["x_folded"] - p[2]) < 1e-9 and abs(r["y_folded"] - p[3]) < 1e-9 and abs(r["z_folded"] - p[4]) < 1e-9
        assert p[0] >= -1e-9 and p[1] >= -1e-9


def test_the_plates_of_tm_are_the_facets_of_the_crease_pattern():
    table = ft.folding_table(WaterbombModule(**WB20), "TM")
    q = fd.quarter(table)
    corners = {}
    for r in table["rows"]:
        if r["kind"] == "facet" and r["quarter"] == "ur":
            corners.setdefault(r["facet"], set()).add((round(r["x_flat"], 3), round(r["y_flat"], 3)))
    assert set(q["domains"]) == set(corners)
    for k, d in q["domains"].items():
        assert len(d["outline"]) == 1
        assert {(round(p[0], 3), round(p[1], 3)) for p in d["outline"][0]} == corners[k]
    assert q["across"] == {"x": ["I", "IV"], "y": ["I", "II", "III"]}


def test_the_scale_is_a_standard_one_and_the_quarter_fits_the_view(table):
    view = fd.View(fd.quarter(table))
    assert view.scale in fd.SCALES
    x0, y0 = view(view.box[0], view.box[1])
    x1, y1 = view(view.box[2], view.box[3])
    assert fd.VIEW[0] + 14.0 - 1e-6 <= x0 and x1 <= fd.VIEW[2] - fd.BAND + 1e-6
    assert fd.VIEW[1] + 14.0 - 1e-6 <= y0 and y1 <= fd.VIEW[3] - fd.BAND + 1e-6


def test_the_ordinate_texts_keep_their_order_and_spacing():
    desired = [0.0, 1.0, 1.5, 10.0, 10.2, 30.0]
    got = fd._spread(desired, 3.0)
    assert all(b - a >= 3.0 - 1e-9 for a, b in zip(got, got[1:]))
    assert got[-1] == 30.0 and abs(sum(got[:3]) / 3 - sum(desired[:3]) / 3) < 1e-9


def test_the_drawing_of_a_curved_module_and_of_another_fold_angle(tmp_path):
    wb = WaterbombModule(**dict(WB20, c=95.0))
    for gamma in (None, 1.0):
        path = fd.write_drawing(ft.folding_table(wb, "TMSEB", gamma), str(tmp_path / ("d%s.pdf" % gamma)))
        assert open(path, "rb").read(8) == b"%PDF-1.4"


def test_the_csv_has_the_points_of_the_sheets(table):
    q = fd.quarter(table)
    rows = list(csv.DictReader(io.StringIO("\n".join(l for l in fd.points_csv(table).splitlines()
                                                      if not l.startswith("#")))))
    names = [r["name"] for r in rows]
    assert names == (["P%d" % n for n in range(1, len(q["points"]) + 1)] + ["H%d" % n for n in range(1, len(q["holes"]) + 1)]
                     + ["C_%s" % k for k in ("I", "II", "III", "IV", "V", "VI", "VII")])
    for r, p in zip(rows, q["points"]):
        assert abs(float(r["x_flat"]) - p[0]) < 5e-4 and abs(float(r["z_folded"]) - p[4]) < 5e-4
    for r in rows:
        if r["kind"] == "centroid":
            assert abs(float(r["x_mid"]) - 0.5 * (float(r["x_flat"]) + float(r["x_folded"]))) < 1e-3


def test_the_cast_wb20_layout_fits_a_minimum_edge_distance_of_20_mm():
    B = json.load(open(WB20_JSON))
    b = B["bolt"]
    def build(d_min):
        wb = WaterbombModule(**B["module"], d_b=b["d_b"], e_b=b["e_b"], bolt_config=b["bolt_config"], d_min=d_min)
        wb.catalogue_surfaces("TMSEB", "E")
        return wb
    build(None)                                                         # the check is off unless d_min is given
    build(20.0)                                                         # the centre keeps 25.85 mm, minus the hole radius d_b/2 = 5 mm
    with pytest.raises(ValueError, match="d_min"):
        build(21.0)


def test_the_wb20_bolt_layout_gives_the_openings_of_the_reference():
    B = json.load(open(WB20_JSON))
    b = B["bolt"]
    wb = WaterbombModule(**B["module"], d_b=b["d_b"], e_b=b["e_b"], bolt_config=b["bolt_config"])
    wb.catalogue_surfaces("TMSEB", "E")                                 # check_bolts passes
    got = {tuple(round(v, 2) for v in e[k]) for e in wb.bolt_entries for k in ("c_outer", "c_inner")}
    ref = {tuple(round(v, 2) for v in pts[0]) for pts in b["openings_ur"].values()}
    proj = {tuple(round(v, 2) for v in e[k]) for e in wb.bolt_entries for k in ("c_outer_proj", "c_inner_proj")}
    exits = {tuple(round(v, 2) for v in pts[1]) for pts in b["openings_ur"].values()}
    assert max(min(sum(abs(a - c) for a, c in zip(g, r)) for g in got) for r in ref) <= 0.02
    assert max(min(sum(abs(a - c) for a, c in zip(g, r)) for g in proj) for r in exits) <= 0.02
    T = ft.folding_table(wb, "TMSEB", bolt=b["size"])
    assert T["design"]["bolt"] == "M10" and "M10" in fd.points_csv(T)
