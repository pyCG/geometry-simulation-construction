"""The triangle plan and the graded bolt holes (user, 29 Nov 2026: "remove the O ring, it is destroying the mesh", "they still have the O
around" (asked: "Keep hole, no ring") and "the parametrized mesh should look like similar the tetmesh from gmesh, it was well organized"):

  triangulate   every line piece an edge, the triangles tile the region, isotropic (smallest angle, radius ratio), graded at a centre
  module plan   the WB1.0 unit quarter's plan in triangles: N = rho(N) on Omega' exactly, no flat triangle
  TET10T unit   conforming joint on the triangle plan with graded holes: every node paired, mismatch at round-off, every tet positive
  Hex27T unit   quad plan with graded holes: no washer ring, wedges at the holes, no refused element
  washer        the head rows of a graded hole carry the washer annulus pi (r_head^2 - r_b^2) (clipped faces)
  module        the single module TET10T on its own triangle plan
"""
import math
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import Point, Polygon

from fesolver import conforming_mesh as cm
from fesolver.plan_tri import quality, size_field, triangulate
from fesolver.run import load_case, mesh_case

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "outputs" / "sensitivity" / "m7cmp" / "cases"


def _edges(T):
    return {(min(int(a), int(b)), max(int(a), int(b))) for t in T for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}


def test_triangulate_constrained_graded_isotropic():
    reg = Polygon([(0, 0), (250, 0), (250, 120), (160, 210), (0, 210)])
    seg = ((0.0, 100.0), (250.0, 100.0))
    h = size_field(38.1, centres=[(60, 60)], h0=3.9, r0=5.0)
    o = triangulate(reg, [seg], h)
    P, T = o["P"], o["T"]
    A = 0.5 * np.abs((P[T[:, 1], 0] - P[T[:, 0], 0]) * (P[T[:, 2], 1] - P[T[:, 0], 1]) - (P[T[:, 1], 1] - P[T[:, 0], 1]) * (P[T[:, 2], 0] - P[T[:, 0], 0]))
    assert abs(A.sum() - reg.area) < 1e-6 * reg.area
    on = [i for i in range(len(P)) if abs(P[i, 1] - 100.0) < 1e-9]
    xs = sorted(on, key=lambda i: P[i, 0])
    assert all((min(a, b), max(a, b)) in _edges(T) for a, b in zip(xs[:-1], xs[1:]))      # the line is a chain of edges
    q = quality(P, T)
    assert q["angle_min_deg"] > 25 and q["q_mean"] > 0.85
    near = np.array([np.linalg.norm(P[t].mean(0) - [60, 60]) < 15 for t in T])
    far = np.array([np.linalg.norm(P[t].mean(0) - [60, 60]) > 120 for t in T])
    assert A[near].mean() < 0.1 * A[far].mean()                                            # graded at the centre


def test_triangulate_fixed_edges_kept():
    B = np.array([[30, 0], [20, 25], [-10, 30], [-30, 5], [-25, -25], [5, -30]], float)
    C = 5 * np.column_stack([np.cos(2 * np.pi * np.arange(8) / 8), np.sin(2 * np.pi * np.arange(8) / 8)])
    fixed = [(B[i], B[(i + 1) % 6]) for i in range(6)] + [(C[j], C[(j + 1) % 8]) for j in range(8)]
    o = triangulate(Polygon(B, [C[::-1]]), (), size_field(38.1, [(0, 0)], h0=3.9, r0=5.0), fixed=fixed)
    P, E = o["P"], _edges(o["T"])
    idx = lambda p: int(np.argmin(np.linalg.norm(P - p, axis=1)))          # noqa: E731
    assert all((min(idx(a), idx(b)), max(idx(a), idx(b))) in E for a, b in fixed)
    assert len(P) > 6 + 8                                                  # nodes inside


@pytest.fixture(scope="module")
def tet_unit():
    f = CASES / "m7cmp_wb10u_TET10T_conf_secant_noedge.json"
    case = load_case(str(f))
    case.pop("hole_mesh", None)
    S, c, mod = cm.reference_solids(f, case)
    return case, S, mesh_case(case, S, float(case["mesh_size"]))


def test_module_plan_tri_symmetric(tet_unit):
    case, S, m = tet_unit
    plan = m.module_plan
    assert m.plan_mesh == "tri" and plan["topology"]["kind"] == "tri"
    assert plan["check"]["node_dist"] < 1e-9 and plan["check"]["unpaired_quads"] == 0
    tq = plan["quality_plan"]["triangles"]
    assert tq["angle_min_deg"] > 1.0 and tq["q_mean"] > 0.85


def test_tet10t_unit_conforming_graded(tet_unit):
    case, S, m = tet_unit
    size = float(np.linalg.norm(np.ptp(np.asarray(m.nodes), axis=0)))
    assert m.hole_mesh == "graded" and m.joint["unmatched"] == 0 and m.joint["mismatch"] < 1e-9 * size
    assert m.quality["tet_vol_min"] > 0
    assert len(m.conforming_info["tri_patches"]) == 4                     # one graded patch per bolt of the quarter


def test_hex27t_unit_graded_holes_no_ring():
    f = CASES / "m7cmp_wb10u_secant_noedge.json"
    case = load_case(str(f))
    case.pop("hole_mesh", None)
    S, c, mod = cm.reference_solids(f, case)
    m = mesh_case(case, S, float(case["mesh_size"]))
    assert m.plan_mesh == "quad" and m.hole_mesh == "graded"
    assert m.quality["refused"] == 0 and m.quality["sj_min"] > 0.3 and m.joint["unmatched"] == 0
    # no washer circle: no node of a plate at the washer radius 15 mm all round the axis (the ring of before had 8 there)
    from fesolver.real_assembly import case_bolts
    from fesolver.nlrun import bolt_config
    bolts = case_bolts(case, S)
    bolt_config(case, bolts, S)
    b = bolts[0]
    u = np.asarray(b["u"], float) / np.linalg.norm(b["u"])
    X = np.asarray(m.nodes) - np.asarray(b["exit_ref"])
    rr = np.linalg.norm(X - np.outer(X @ u, u), axis=1)
    on_face = np.abs(X @ u) < 1e-6
    assert np.sum(on_face & (np.abs(rr - 15.0) < 1e-6)) < 4


def test_washer_area_clipped(tet_unit):
    """The head rows of the graded holes: the clipped areas sum to the washer annulus pi (15^2 - 5^2) (to the 64-gon circles)."""
    from fesolver.material import bolt_material
    from fesolver.nlrun import bolt_config, discrete_shanks
    from fesolver.real_assembly import case_bolts
    from fesolver.run import prepare_bolts
    case, S, m = tet_unit
    bolts = case_bolts(case, S)
    bolt_config(case, bolts, S)
    mat = bolt_material(case.get("material") or {})
    prepare_bolts(m, bolts, mat)
    discrete_shanks(bolts, mat, m)
    exact = math.pi * (15.0 ** 2 - 5.0 ** 2)
    for b in bolts:
        for k in (b["ref"], b["new"]):
            A = float(np.sum(b["sets"][k]["annulus_area"]))
            assert abs(A - exact) < 2e-3 * exact, (b["index"], k, A, exact)


def test_module_tet10t_own_triangle_plan():
    f = CASES / "m7cmp_wb10q_TET10T_secant_noedge.json"
    case = load_case(str(f))
    S, c, mod = cm.reference_solids(f, case)
    m = mesh_case(case, S, float(case["mesh_size"]))
    assert m.plan_mesh == "tri" and m.quality["refused"] == 0 and m.quality["tet_vol_min"] > 0
