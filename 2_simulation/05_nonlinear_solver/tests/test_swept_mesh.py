"""Swept Hex20 mesher (B1-B6 of 15_GPU_FEM/docs/nvidia_workflow.tex) on the WB1.0 module of the package: the solid of
the gmsh TET10 path (mesh.py) reproduced exactly, conforming crease nodes, O-grid holes, layers, quality, export."""
from collections import Counter

import numpy as np
import pytest

from fesolver import hex20 as hx
from fesolver import swept_mesh as sm
from fesolver.geometry import assembly_solids, bolt_records, build_module, resolve_instructions

WB10 = dict(a=250.0, b=403.75, c=161.25, e_x=71.5, e_y=0.0, gamma=0.583, h=15.0)
L_E = 30.0


@pytest.fixture(scope="module")
def mod():
    return build_module(WB10)


@pytest.fixture(scope="module")
def tm(mod):
    s = assembly_solids(mod, "TM", [])[0]
    return s, sm.mesh_solid_swept(s, L_E, n_layers=2)


@pytest.fixture(scope="module")
def tmse(mod):
    s = assembly_solids(mod, "TMSE", [])[0]
    return s, sm.mesh_solid_swept(s, L_E, n_layers=2)


def test_tm_reproduces_the_solid_exactly(tm):
    s, r = tm
    c = sm.check_solid(r)
    assert abs(c["volume_rel"]) < 1e-12
    assert max(abs(v) for v in c["facet_area_rel"].values()) < 1e-10      # every facet covered by its quads, nothing else
    assert c["plane_dev"] < 1e-9 and not r["ties"] and r["n_collapsed"] == 0
    assert r["quality"]["refused"] == 0 and r["quality"]["sj_min"] > 0.05


def test_tmse_reproduces_the_solid(tmse):
    """Volume to 1e-6; facets to 1e-4 (the package's own points agree to 1e-3 mm); the step walls of the slits carried
    by the ties: their exposed area (master minus slave faces) is the area of the untagged wall facets."""
    s, r = tmse
    c = sm.check_solid(r)
    assert abs(c["volume_rel"]) < 1e-6
    off = {f: v for f, v in c["facet_area_rel"].items() if f not in c["untagged"]}
    assert max(abs(v) for v in off.values()) < 1e-4
    assert len(c["untagged"]) == 4 and abs(c["tie_wall_area"] - c["untagged_area"]) < 1e-4 * c["untagged_area"]
    assert c["plane_dev"] < 1e-3
    q = r["quality"]
    assert q["refused"] == 0 and q["sj_gauss_min"] > 0 and q["n_collapsed"] > 0      # knife-edge wedges at the slits


def test_same_solid_as_gmsh_tet10(mod):
    """The TET10 mesh of mesh.py and the swept mesh: same volume (1e-6) and the same area on every facet."""
    pytest.importorskip("gmsh")
    from fesolver import elements as el
    from fesolver.mesh import mesh_solid
    s = assembly_solids(mod, "TMSE", [])[0]
    nodes, tets, ft, _ = mesh_solid(s, L_E)
    _, _, V = el.jacobians(nodes, tets)
    r = sm.mesh_solid_swept(s, L_E, n_layers=2)
    Vh = hx.volumes(r["nodes"], r["hexes"]).sum()
    assert abs(Vh - V.sum()) < 1e-6 * V.sum()
    c = sm.check_solid(r)
    for f, tri in ft.items():
        if f in c["untagged"]:
            continue
        a_tet = el.tri6_areas(nodes, tri).sum()
        a_hex = hx.quad8_areas(r["nodes"], r["facet_quads"][f]).sum()
        assert abs(a_hex - a_tet) < 1e-4 * a_tet, f


def test_conforming_faces_and_shared_crease_nodes(tm):
    """B1: every hex face is shared by two elements or is a tagged boundary quad (no hanging nodes); the nodes of a
    crease belong to both facets that meet there."""
    s, r = tm
    faces = Counter()
    for h in r["hexes"]:
        for F in hx.FACES:
            faces[frozenset(h[F].tolist())] += 1
    assert max(faces.values()) == 2
    single = {k for k, v in faces.items() if v == 1}
    tagged = {frozenset(q.tolist()) for Q in r["facet_quads"].values() for q in Q}
    assert single == tagged
    bottom = [f for f in range(len(s["faces"])) if s["normals"][f][2] < -1e-3]
    shared = 0
    for i in bottom:
        for j in bottom:
            if i < j:
                shared += len(np.intersect1d(np.unique(r["facet_quads"][i]), np.unique(r["facet_quads"][j])))
    assert shared > 0


def test_hex20_node_order_and_positive_jacobian(tmse):
    _, r = tmse
    J = hx.jacobians(r["nodes"], r["hexes"])
    assert (np.linalg.det(J) > 0).all()
    X = r["nodes"][r["hexes"]]
    for k, (a, b) in enumerate(hx.EDGES):                     # straight edges: mid nodes at the midpoints
        assert np.abs(X[:, 8 + k] - 0.5 * (X[:, a] + X[:, b])).max() < 1e-9


def test_layers_with_textile_planes(mod):
    lev = sm.layer_levels(4, planes=[5.0 / 15.0, 10.0 / 15.0])
    assert len(lev) == 5 and np.isclose(lev, 1 / 3).any() and np.isclose(lev, 2 / 3).any()
    s = assembly_solids(mod, "TM", [])[0]
    r = sm.mesh_solid_swept(s, 60.0, n_layers=3, planes=[1 / 3, 2 / 3])
    z0 = r["nodes"][np.unique(r["facet_quads"][0])]                  # a bottom facet: the planes at 5 and 10 mm above it
    n = np.asarray(s["normals"][0])
    c0 = np.asarray(s["X"][s["faces"][0][0]])
    heights = np.round(-((r["nodes"] - c0) @ n) / abs(n[2]), 6)       # vertical height above the bottom plane
    assert {0.0, 5.0, 10.0, 15.0} <= set(heights.tolist()) and len(z0)


def test_prescribed_edge_division(mod):
    """B1 from outside: a facet shared with a neighbour can impose its division on an edge."""
    s = assembly_solids(mod, "TM", [])[0]
    X = np.asarray(s["X"])
    f = next(f for f in range(len(s["faces"])) if s["normals"][f][2] < -0.5)
    a, b = s["faces"][f][0], s["faces"][f][1]
    r = sm.mesh_solid_swept(s, 60.0, n_layers=1, prescribed=[(X[a], X[b], 7)])
    seg = r["edge_segs"][(min(a, b), max(a, b))]
    assert len(seg) == 7


def test_ogrid_bolt_holes(mod):
    ins = resolve_instructions("unit")
    S = assembly_solids(mod, "TMSEB", ins)
    bolt_records(mod, "TMSEB", ins, S)
    s = S[0]
    r = sm.mesh_solid_swept(s, L_E, n_layers=2)
    c = sm.check_solid(r)
    assert r["quality"]["refused"] == 0
    assert abs(c["volume"] - (c["volume_solid"] - c["volume_holes_cyl"])) < 1e-5 * c["volume_solid"]
    n_f = len(s["faces"])
    for k, h in enumerate(s["holes"]):
        L = np.linalg.norm(np.subtract(h["p1"], h["p0"]))
        A = hx.quad8_areas(r["nodes"], r["facet_quads"][n_f + k]).sum()
        assert abs(A - 2 * np.pi * h["r"] * L) < 5e-3 * 2 * np.pi * h["r"] * L       # quadratic wall on the cylinder
    off = {f: v for f, v in c["facet_area_rel"].items() if f not in c["untagged"]}
    assert max(abs(v) for v in off.values()) < 1e-3


def test_assembly_mesh_and_vtk(mod, tmp_path):
    s = assembly_solids(mod, "TMSE", [])[0]
    m = sm.mesh_assembly_swept([s], 60.0, n_layers=1)
    assert m.n_dofs == 3 * len(m.nodes) and m.hexes.shape[1] == 20 and m.quality["refused"] == 0
    assert len(m.facet_nodes(0, 0)) > 0
    p = tmp_path / "m.vtk"
    sm.write_vtk(p, m.nodes, m.hexes, cell_data=dict(module=m.hex_module))
    txt = p.read_text()
    assert f"CELLS {len(m.hexes)} {21 * len(m.hexes)}" in txt and "CELL_TYPES" in txt


def test_ties_close_the_step_walls(tmse):
    """The slave nodes of a step wall interpolate their master face exactly at the nodes they share in position."""
    _, r = tmse
    rows = sm.tie_constraints(r["nodes"], r["ties"])
    assert rows
    for s_, ms, w in rows:
        assert abs(w.sum() - 1) < 1e-9
        assert np.linalg.norm(w @ r["nodes"][ms] - r["nodes"][s_]) < 5e-3
