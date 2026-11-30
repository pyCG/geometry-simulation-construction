"""Compatible contact surfaces of an instruction assembly and their ATENA export (pytest)."""
import re
from collections import Counter

import numpy as np
import pytest

pytest.importorskip("shapely")

from waterbomb import build_module
from waterbomb.symmetric import holes

UNIT = [[0, 1, 1, "Q_ur"], [0, 2, 2, "Q_ul"], [0, 3, 3, "Q_ll"], [0, 4, 4, "Q_lr"]]
GRID = [[0, 1, 1, "E"], [0, 2, 2, "E"], [0, 3, 3, "E"], [1, 5, 2, "E"], [2, 14, 2, "V_r"], [3, 10, 3, "Q_ur"], [3, 12, 4, "H_u"]]
OVERLAP = [[0, 1, 1, "E"], [0, 2, 2, "E"], [2, 3, 4, "H_u"]]   # module 3 lands on module 0


@pytest.fixture(scope="module")
def wb():
    return build_module()


def _closed(I):
    """Every directed edge of the face loops met once, its reverse once (closed, consistently wound)."""
    edges = Counter((f[k], f[(k + 1) % len(f)]) for f in I for k in range(len(f)))
    return all(n == 1 for n in edges.values()) and all(edges[(b, a)] == 1 for a, b in edges)


def _volume(X, I):
    X, tris = holes.triangles(X, [[list(map(int, f))] for f in I])
    return holes.volume(X, tris)


@pytest.mark.parametrize("instructions", (UNIT, GRID))
def test_tms_contacts_split_into_identical_surfaces_of_closed_solids(wb, instructions):
    original = wb.assemble_instructions("TMS", instructions)
    assembled, contacts = wb.compatible_assembly("TMS", instructions)
    assert contacts
    for m, o in zip(assembled, original):
        assert len(m["I"]) > len(o["I"]) and _closed(m["I"])
        assert abs(_volume(m["X"], m["I"]) - _volume(o["X"], o["I"])) < 1e-6 * _volume(o["X"], o["I"])
    by_index = {m["index"]: m for m in assembled}
    for c in contacts:
        (i, fi), (j, fj) = c["faces"]
        A = by_index[i]["X"][by_index[i]["I"][fi]]
        B = by_index[j]["X"][by_index[j]["I"][fj]][::-1]   # opposite outward normals
        assert len(A) == len(B) and any(np.array_equal(A, np.roll(B, s, axis=0)) for s in range(len(B)))
        assert by_index[i]["contact_faces"][fi] == by_index[j]["contact_faces"][fj] == c["name"]


def test_extended_modules_keep_their_matching_contact_facets(wb):
    original = wb.assemble_instructions("TMSE", UNIT)
    assembled, contacts = wb.compatible_assembly("TMSE", UNIT)
    assert contacts and [len(m["I"]) for m in assembled] == [len(m["I"]) for m in original]


def test_tms_atena_script_names_the_pairs_and_keeps_outward_normals(wb, tmp_path):
    path = tmp_path / "tms.txt"
    wb.create_atena_assembly_file("TMS", UNIT, filepath=str(path), reinforcement=False)
    text = path.read_text()
    _, contacts = wb.compatible_assembly("TMS", UNIT)
    assert text.startswith(f"# TMS assembly, {len(contacts)} contact surface pairs")
    names = Counter(re.findall(r'surfaceByEdges\(edges = \[[^]]*\], name = "([^"]+)"\)', text))
    assert set(names) == {c["name"] for c in contacts} and set(names.values()) == {2}

    # ATENA's surface normal (first line x second line) points out of every module: module k's
    # surfaces are the faces of compatible_assembly in order, wound outward
    assembled, _ = wb.compatible_assembly("TMS", UNIT)
    pts = {k: np.array(v.split(","), float) for k, v in re.findall(r"(\w+) = point\(\[(.*)\]\)", text)}
    lines = {k: (a, b) for k, a, b in re.findall(r"(\w+) = line\(startPoint = (\w+), endPoint = (\w+)\)", text)}
    for m in assembled:
        surfaces = re.findall(rf"m{m['index']}_s_\d+ = surfaceByEdges\(edges = \[([^]]*)\]", text)
        assert len(surfaces) == len(m["I"])
        for face, edges in zip(m["I"], surfaces):
            (a1, b1), (a2, b2) = (lines[e.strip()] for e in edges.split(",")[:2])
            normal = np.cross(pts[b1] - pts[a1], pts[b2] - pts[a2])
            assert normal @ holes.newell(m["X"][face]) > 0
    assert "solidBrep" in text and text.count("solidBrep") == len(UNIT) + 1


def test_overlapping_modules_are_rejected(wb):
    with pytest.raises(ValueError, match="overlap"):
        wb.compatible_assembly("TMS", OVERLAP)


@pytest.mark.parametrize("instructions", (UNIT, GRID))
def test_no_point_is_passed_straight_through(wb, instructions):
    """A point joined to two points only and lying between them is no corner; such points were left where two facet
    outlines run along one line, at ill-conditioned places (one 0.17 mm from a corner)."""
    assembled, _ = wb.compatible_assembly("TMS", instructions)
    for m in assembled:
        X, joined = m["X"], {}
        for f in m["I"]:
            for k in range(len(f)):
                joined.setdefault(f[k], set()).add(f[k - 1])
                joined.setdefault(f[k - 1], set()).add(f[k])
        for p, nb in joined.items():
            if len(nb) == 2:
                a, b = nb
                assert np.linalg.norm(np.cross(X[p] - X[a], X[b] - X[a])) > 1e-6 * np.linalg.norm(X[b] - X[a]), (m["index"], p)


def test_mirrored_quarters_split_alike(wb):
    assembled, _ = wb.compatible_assembly("TMS", UNIT)
    sizes = {(len(m["X"]), len(m["I"])) for m in assembled[1:]}
    assert len(sizes) == 1


def _interface_pairs(text):
    """[(a, b), ...] surface variables of the interfaces3dAuto call."""
    assert 'layer(name = "interface")' in text
    call = re.search(r"^interfaces3dAuto\(surfacePairs = \[(.*)\]\)$", text, flags=re.M).group(1)
    return re.findall(r"\[(\w+), (\w+)\]", call)


@pytest.mark.parametrize("kind", ("TMS", "TMSB"))
def test_every_contact_pair_becomes_an_interface(wb, tmp_path, kind):
    path = tmp_path / f"{kind}.txt"
    wb.create_atena_assembly_file(kind, UNIT, filepath=str(path), reinforcement=False, compatible=True)
    text = path.read_text()
    names = dict(re.findall(r'^(\w+) = surfaceByEdges\(edges = \[[^]]*\], name = "([^"]+)"\)', text, flags=re.M))
    pairs = _interface_pairs(text)
    _, contacts = wb.compatible_assembly(kind, UNIT)
    assert len(pairs) == len(contacts)
    assert all(names[a] == names[b] and a.split("_")[0] < b.split("_")[0] for a, b in pairs)
    assert text.rstrip().endswith("])") and text.index("interfaces3dAuto") > text.rindex("solidBrep")


def test_tmseb_scripts_have_no_interfaces(wb, tmp_path):
    path = tmp_path / "tmseb.txt"
    wb.create_atena_assembly_file("TMSEB", UNIT, filepath=str(path), reinforcement=False)
    assert "interfaces3dAuto" not in path.read_text()


def _skeleton(text):
    """Command sequence of a script with numbers, ids and facet sizes masked, runs of one command collapsed."""
    out = []
    for ln in text.splitlines():
        ln = re.sub(r"-?\d+\.\d+(e-?\d+)?", "N", ln)
        ln = re.sub(r"\d+", "K", ln)
        ln = re.sub(r"edges = \[[^]]*\]", "edges", ln)
        if not out or out[-1] != ln:
            out.append(ln)
    return out


def test_tmsb_is_written_like_tmseb(wb, tmp_path):
    """Default TMSB = the TMSEB build (whole facets, frozen layers, same bolt blocks, layer solids, no interfaces)."""
    for kind in ("TMSB", "TMSEB"):
        wb.create_atena_assembly_file(kind, UNIT, filepath=str(tmp_path / f"{kind}.txt"), reinforcement=False)
    tmsb, tmseb = ((tmp_path / f"{k}.txt").read_text() for k in ("TMSB", "TMSEB"))
    assert not re.search(r"^#|name = \"contact_|interfaces3dAuto", tmsb, flags=re.M)
    assert _skeleton(tmsb) == _skeleton(tmseb)


def test_tmsb_bolts_sit_e_b_inside_both_tms_plates(wb):
    """Every TMSB bolt lies in the overlap of the two TMS plates it joins, at least e_b from its border."""
    from shapely.geometry import Point, Polygon
    wb._catalogue_ensure("TMSB")
    X, F, T = wb.X_ur_TMS, wb.I_ur_SURFACES_TMS, wb._flap_involution
    n = len(X)
    assert np.array_equal(wb.X_ur_TMSB[:n], X) and wb.I_ur_SURFACES_TMSB == F
    keys = ("c_outer", "c_outer_proj", "c_inner", "c_inner_proj")
    assert np.array_equal(wb.X_ur_TMSB[n:], [e[k] for e in wb.bolt_entries_TMSB for k in keys])
    for e in wb.bolt_entries_TMSB:
        assert np.allclose(e["c_inner"], T(e["c_outer"]))
        A, nA = wb._coplanar_face(e["c_outer"], F, X)
        B, _ = wb._coplanar_face(e["c_inner"], F, X)
        e1 = (A[1] - A[0]) / np.linalg.norm(A[1] - A[0])
        to2 = lambda P: (np.atleast_2d(P) - A[0]) @ np.column_stack([e1, np.cross(nA, e1)])
        region = Polygon(to2(A)).intersection(Polygon(to2([T(p) for p in B])))
        c = Point(*to2(e["c_outer"])[0])
        assert region.contains(c) and region.exterior.distance(c) >= e["e_b"] - 1e-6


def test_tmseb_script_ignores_the_tmsb_bolts(tmp_path):
    fresh, after_tmsb = build_module(), build_module()
    after_tmsb._catalogue_ensure("TMSB")
    for m, name in ((fresh, "fresh"), (after_tmsb, "after")):
        m.create_atena_assembly_file("TMSEB", UNIT, filepath=str(tmp_path / f"{name}.txt"), reinforcement=False)
    assert (tmp_path / "fresh.txt").read_text() == (tmp_path / "after.txt").read_text()


def test_tmsb_exports_for_the_wb2_design(tmp_path):
    """In the WB2.0 design (DP-SERIES) the TMSEB bolts lie on the slit extension, the TMSB bolts do not."""
    wb2 = build_module("DP-SERIES")
    wb2.create_atena_assembly_file("TMSB", UNIT, filepath=str(tmp_path / "tmsb.txt"), reinforcement=True)
    assert min(e["shift"] for e in wb2.bolt_entries_TMSB) > 0


def test_tmsb_bolts_cut_the_same_holes_in_both_contact_copies(wb, tmp_path):
    path = tmp_path / "tmsb.txt"
    wb.create_atena_assembly_file("TMSB", UNIT, filepath=str(path), reinforcement=True, compatible=True)
    text = path.read_text()
    assert len(set(re.findall(r'layer\(name = "(bolt_\d+)"\)', text))) == 4 * len(UNIT)
    names = dict(re.findall(r'^(\w+) = surfaceByEdges\(edges = \[[^]]*\], name = "([^"]+)"\)', text, flags=re.M))
    centres = dict(re.findall(r"^(\w+_center_nc) = point\(\[(.*)\]\)", text, flags=re.M))
    per = {}
    for mod, surf, arc in re.findall(r"^(m\d+)_sH_\d+ = surfaceHole\(surface = (\w+), holeCurves = \[(\w+),", text, flags=re.M):
        if surf in names:
            per.setdefault(names[surf], {}).setdefault(mod, set()).add(centres[arc.rsplit("_circ_", 1)[0] + "_center_nc"])
    assert per and all(len(v) == 2 and len({frozenset(c) for c in v.values()}) == 1 for v in per.values())
    wb.catalogue_reinforcement("TMSB", "E")
    assert wb.holes_TMSB_LR and all(len(h) == 2 * len(wb.bolt_entries) for h in wb.holes_TMSB_LR.values())


# WB1.0 (10_Modeling presets.WB10): c = 161.25 lies 0.015 mm above the flat c = a (1 - sin g) / cos^2 g, so the module is
# slightly curved, theta = -6.5e-5 rad, and the placement A = R_x S_z of a neighbour is not the half turn S_z
WB10 = dict(a=250.0, b=403.75, c=161.25, e_x=71.5, e_y=0.0, gamma=0.583, h=15.0)
PIECES = ("Q_ur", "Q_ul", "Q_ll", "Q_lr", "V_r", "V_l", "H_u", "H_l")


@pytest.mark.parametrize("kind", ("TM", "TMS", "TMSE", "TMSB", "TMSEB"))
def test_catalogue_pieces_are_exact_cuts_of_the_module(kind):
    """Every quarter and half is a cut of the full module E: its vertices are vertices of E and E = 4 quarters = 2 halves."""
    from scipy.spatial import cKDTree
    from waterbomb.symmetric.mapping import solid_volume

    wb = build_module(**WB10)
    assert abs(wb.theta) > 1e-5                                          # the curved case, where R_x matters
    X_E, I_E = wb.catalogue_surfaces(kind, "E")
    V_E, tree = solid_volume(X_E, I_E), cKDTree(X_E)
    for part in PIECES:
        X, I = wb.catalogue_surfaces(kind, part)
        assert tree.query(X)[0].max() < 1e-9, part
        assert abs(solid_volume(X, I) * (4 if part[0] == "Q" else 2) - V_E) < 1e-6 * V_E, part


@pytest.mark.parametrize("quadrant", (1, 2, 3, 4))
def test_placement_is_undone_by_its_full_inverse(quadrant):
    """A placed piece X' = X A^T + b returns onto the module by (X' - b) A, the linear part included.  Subtracting b alone
    leaves the rotation R_x(theta): 0.027 mm at the WB1.0 module (10_Modeling real_assembly, unit quarter, 26 Nov 2026)."""
    from scipy.spatial import cKDTree

    wb = build_module(**WB10)
    piece = wb.assemble_instructions("TMSB", [[0, 1, quadrant, "Q_ll"]])[1]
    A, b = (np.asarray(t, float) for t in piece["transform"])
    X_Q, _ = wb.catalogue_surfaces("TMSB", "Q_ll")
    assert np.abs((piece["X"] - b) @ A - X_Q).max() < 1e-9
    X_E, _ = wb.catalogue_surfaces("TMSB", "E")
    assert cKDTree(X_E).query(piece["X"] - b)[0].max() > 1e-2           # the translation alone is not the inverse
