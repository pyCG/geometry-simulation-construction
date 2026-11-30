"""Line topology of the ATENA scripts: no duplicated points or lines, no line crossing another (pytest)."""
import re
from collections import defaultdict

import numpy as np
import pytest

from waterbomb import build_module
from waterbomb.symmetric.line_topology import line_defects, planarize_lines

UNIT = [[0, 1, 1, "Q_ur"], [0, 2, 2, "Q_ul"], [0, 3, 3, "Q_ll"], [0, 4, 4, "Q_lr"]]


@pytest.fixture(scope="module")
def wb():
    return build_module()


def _layers(text):
    """{layer: (points, lines)} parsed from an ATENA script."""
    layers, cur = defaultdict(lambda: ({}, [])), None
    for line in text.splitlines():
        if m := re.match(r'layerEdit\(name = "Layer 1", parameter = "Name", value = "(.*)"\)', line):
            cur = m.group(1)
        elif m := re.match(r'layer\(name = "(.*)"\)', line):
            cur = m.group(1)
        elif m := re.match(r"(\w+) = point\(\[(.*)\]\)\.Id", line):
            layers[cur][0][m.group(1)] = np.array(m.group(2).split(","), float)
        elif m := re.match(r"\w+ = line\(startPoint = (\w+), endPoint = (\w+)\)\.Id", line):
            layers[cur][1].append((m.group(1), m.group(2)))
    out = {}
    for name, (pts, lines) in layers.items():
        keys = list(pts)
        idx = {k: i for i, k in enumerate(keys)}
        out[name] = (np.array([pts[k] for k in keys]).reshape(-1, 3), [(idx[a], idx[b]) for a, b in lines])
    return out


def test_planarize_splits_crossings_t_junctions_and_overlaps():
    X = np.array([[0, 0, 0], [2, 0, 0], [1, -1, 0], [1, 1, 0],      # crossing at (1, 0, 0)
                  [0.5, 0, 0], [0.5, 2, 0],                          # T-junction at (0.5, 0, 0)
                  [1.5, 0, 0], [3, 0, 0],                            # overlap on [1.5, 2]
                  [2, 0, 0]], float)                                 # duplicate of point 1
    lines = [[0, 1], [2, 3], [4, 5], [6, 7], [1, 0], [8, 0]]
    assert line_defects(X, lines, 1e-9)
    P, L = planarize_lines(X, lines, 1e-9)
    assert not line_defects(P, L, 1e-9)
    # the x axis 0 -> 3 is cut at 0.5, 1, 1.5 and 2; the crossing gets the new point (1, 0, 0)
    on_axis = sorted(P[i, 0] for i in range(len(P)) if abs(P[i, 1]) < 1e-12)
    assert np.allclose(on_axis, [0, 0.5, 1, 1.5, 2, 3])
    assert len(L) == 5 + 2 + 1                                       # axis pieces, vertical halves, T stem


def test_writer_repairs_a_rebar_layer(wb, tmp_path):
    X = np.array([[0, 0, 0], [1, 0, 0], [0.5, -0.5, 0], [0.5, 0.5, 0], [1, 0, 0]], float)
    path = tmp_path / "bars.txt"
    wb.create_atena_file([{"points": X, "lines": [[0, 1], [2, 3], [4, 0]], "layer_name": "bars"}], str(path))
    P, L = _layers(path.read_text())["bars"]
    assert len(P) == 5 and len(L) == 4 and not line_defects(P, L, 1e-9)


def _box():
    X = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                  [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float)
    faces = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
    return X, faces


def test_writer_repairs_a_t_junction_and_a_duplicate_point_in_a_solid(wb, tmp_path):
    X, faces = _box()
    X = np.vstack([X, [0.5, 0, 0], [1, 1, 1]])     # 8: mid of edge 0-1 in the bottom face only; 9: copy of 6
    faces[0] = [0, 3, 2, 1, 8]
    faces[1] = [4, 5, 9, 7]
    lines, surfaces = wb.build_atena_connectivity(faces)
    path = tmp_path / "box.txt"
    wb.create_atena_file([{"points": X, "lines": lines, "surfaces": surfaces, "layer_name": "box"}], str(path))
    text = path.read_text()
    P, L = _layers(text)["box"]
    assert len(P) == 9 and not line_defects(P, L, 1e-9)
    assert text.count("surfaceByEdges") == 6 and "solidBrep" in text


def test_writer_refuses_a_solid_whose_edges_cross(wb, tmp_path):
    X, faces = _box()
    # the top face triangulated twice: the diagonals 4-6 and 5-7 cross at its centre
    faces = faces[:1] + faces[2:] + [[4, 5, 6], [4, 6, 7], [5, 6, 7], [5, 7, 4]]
    lines, surfaces = wb.build_atena_connectivity(faces)
    with pytest.raises(ValueError, match="cross"):
        wb.create_atena_file([{"points": X, "lines": lines, "surfaces": surfaces,
                               "layer_name": "bad"}], str(tmp_path / "bad.txt"))


@pytest.mark.parametrize("kind", ("ZTM", "TM", "ZTMSEB"))
def test_only_the_atena_kinds_get_a_file(wb, tmp_path, kind):
    with pytest.raises(ValueError, match="no ATENA file"):
        wb.create_atena_assembly_file(kind, UNIT, filepath=str(tmp_path / "x.txt"))


@pytest.mark.parametrize("kind", ("TMS", "TMSB", "TMSE", "TMSEB"))
def test_every_layer_of_the_assembly_scripts_is_clean(wb, tmp_path, kind):
    path = tmp_path / f"{kind}.txt"
    wb.create_atena_assembly_file(kind, UNIT, filepath=str(path), reinforcement=True)
    layers = _layers(path.read_text())
    assert any(name.endswith("_warp") for name in layers)
    for name, (P, L) in layers.items():
        if L:
            assert not line_defects(P, L, 1e-9), name


GRID = [[0, 1, 1, "E"], [0, 2, 2, "E"], [0, 3, 3, "E"], [1, 5, 2, "E"], [2, 14, 2, "V_r"], [3, 10, 3, "Q_ur"],
        [3, 12, 4, "H_u"]]


@pytest.mark.parametrize("kind, instructions", (("TMS", UNIT), ("TMS", GRID), ("TMSE", UNIT)))
def test_every_surface_starts_at_a_real_corner(wb, tmp_path, kind, instructions):
    """ATENA's surface normal comes from the first two lines; nearly parallel ones (a point inserted on an edge)
    leave it undefined and solidBrep fails."""
    path = tmp_path / f"{kind}.txt"
    wb.create_atena_assembly_file(kind, instructions, filepath=str(path), reinforcement=False)
    text = path.read_text()
    pts = {k: np.array(v.split(","), float) for k, v in re.findall(r"(\w+) = point\(\[(.*)\]\)", text)}
    lines = {k: (a, b) for k, a, b in re.findall(r"(\w+) = line\(startPoint = (\w+), endPoint = (\w+)\)", text)}
    for s, edges in re.findall(r"(\w+) = surfaceByEdges\(edges = \[([^]]*)\]", text):
        (a1, b1), (a2, b2) = (lines[e.strip()] for e in edges.split(",")[:2])
        v1, v2 = pts[b1] - pts[a1], pts[b2] - pts[a2]
        assert np.linalg.norm(np.cross(v1, v2)) >= wb.MIN_CORNER_SIN * np.linalg.norm(v1) * np.linalg.norm(v2), s


def test_solids_list_their_own_surfaces_and_tmseb_bolts_keep_the_layer(wb, tmp_path):
    path = tmp_path / "tms.txt"
    wb.create_atena_assembly_file("TMS", UNIT, filepath=str(path), reinforcement=False)
    text = path.read_text()
    for m in range(len(UNIT) + 1):
        listed = re.search(rf"m{m}_v_\d+ = solidBrep\(surfaces = \[([^]]*)\]\)\.Id", text).group(1)
        made = re.findall(rf"^(m{m}_s_\d+) = surfaceByEdges", text, flags=re.M)
        assert [s.strip() for s in listed.split(",")] == made
    path = tmp_path / "tmseb.txt"
    wb.create_atena_assembly_file("TMSEB", UNIT, filepath=str(path), reinforcement=False)
    text = path.read_text()
    assert re.search(r'm0_v_0 = solidBrep\(surfaces = "module_0"\)\.Id', text)
    assert re.search(r'bolt0_v_0 = solidBrep\(surfaces = "bolt_0"\)\.Id', text)


@pytest.mark.parametrize("kind", ("TMS", "TMSE"))
def test_names_carry_atena_numbers(wb, tmp_path, kind):
    """ATENA counts points, lines, surfaces and solids from 1 over the model: entity n is named *_n."""
    path = tmp_path / f"{kind}.txt"
    wb.create_atena_assembly_file(kind, UNIT, filepath=str(path), reinforcement=True)
    text = path.read_text()
    for k, command in (("p", "point"), ("l", "line"), ("s", "surfaceByEdges"), ("v", "solidBrep")):
        numbers = [int(n) for n in re.findall(rf"^\w+_{k}_(\d+) = {command}\(", text, flags=re.M)]
        assert numbers == list(range(1, len(numbers) + 1)), k
    assert re.search(r"^m0_v_1 = solidBrep\(surfaces = \[m0_s_1, m0_s_2, ", text, flags=re.M)
