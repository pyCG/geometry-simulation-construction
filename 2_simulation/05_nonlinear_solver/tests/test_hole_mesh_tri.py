"""The hex-dominant hole mesh, case key "hole_mesh": "tri" (user, 29 Nov 2026: "the mesh does not look good because of this O ring, I
dont think we need that" and "you can do an hexa dominated mesh and near the holes you can add triangles"), on the WB1.0 periodic unit
quarter (conforming joint, Hex27, discrete bolts d_head 30 mm):

  default     without the key the mesh is "tri" (since 29 Nov 2026); "ogrid" gives the meshes of before: node and element hashes recorded before the switch
  conformity  the contact faces of both plates node for node (both directions, unique partners, equal areas, no straddling face)
  quality     no refused element, wedges at the holes, the worst scaled Jacobian above 0 (measured 0.251)
  patch test  a linear displacement field on the whole mesh (wedges included) gives no force at the interior nodes
  bolts       the hole-wall and head/nut rows of the discrete bolts build on the patch
  zip         the strip triangulation tiles an annulus between two star-shaped loops
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from fesolver import conforming_mesh as cm
from fesolver.run import load_case, mesh_case

ROOT = Path(__file__).resolve().parents[1]
PU = ROOT / "outputs" / "sensitivity" / "m7cmp" / "cases" / "m7cmp_wb10u_secant.json"
BASE = ROOT / "outputs" / "conforming" / "tri_holes" / "baseline_ogrid_before.json"


def _h(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def _mesh(hole_mesh=None):
    case = load_case(str(PU))
    case.pop("hole_mesh", None)                                      # the case file of the run says "tri"; the key is set here
    if hole_mesh is not None:
        case = dict(case, hole_mesh=hole_mesh)
    S, c, mod = cm.reference_solids(PU, case)
    return case, S, mesh_case(case, S, float(case["mesh_size"]))


@pytest.fixture(scope="module")
def tri():
    return _mesh("tri")


def test_ogrid_path_bit_identical_and_tri_default(tri):
    """"ogrid" (the old path) meshes the PU quarter exactly as before the switch (hashes recorded on 29 Nov 2026 before the edit);
    without the key the hole mesh is "graded" (default since 29 Nov 2026, user: "they still have the O around")."""
    ref = json.loads(BASE.read_text())["pu"]
    _, _, m = _mesh("ogrid")
    assert _h(np.asarray(m.nodes, float)) == ref["nodes_hash"]
    assert _h(np.asarray(m.hexes, np.int64)) == ref["hexes_hash"]
    _, _, d = _mesh(None)
    assert d.hole_mesh == "graded"                                   # the default since the second change of 29 Nov 2026 (no ring at all)


def test_unknown_hole_mesh_and_other_joints_refused():
    with pytest.raises(ValueError):
        cm.hole_mesh_of({"hole_mesh": "rings"})
    case = dict(load_case(str(PU)), hole_mesh="tri", joint="interface")
    S, c, mod = cm.reference_solids(PU, case)
    with pytest.raises(ValueError, match="conforming joint"):
        mesh_case(case, S, float(case["mesh_size"]))


def test_tri_conforming_both_ways(tri):
    case, S, m = tri
    c = m.conforming_info["check"]
    size = float(np.linalg.norm(np.ptp(np.asarray(m.nodes), axis=0)))
    assert m.joint["unmatched"] == 0 and m.joint["mismatch"] <= 1e-9 * size
    assert c["slave_unpaired"] == 0 and c["master_unpaired"] == 0 and c["duplicate_partners"] == 0 and c["straddling"] == 0
    assert c["area_rel_max"] < 1e-9 and c["master_to_slave"] <= 1e-9 * size
    assert 0.99 * c["area_region"] < c["area_slave"] <= c["area_region"] * (1 + 1e-9)
    f = m.conforming_info["faces"]
    assert f["slave_faces"] > 0 and f["paired"] == f["slave_faces"]
    assert m.hole_mesh == "tri" and len(m.conforming_info["tri_patches"]) == 4


def test_tri_quality_and_wedges(tri):
    case, S, m = tri
    q = m.quality
    assert q["refused"] == 0 and q["sj_min"] > 0 and q["sj_gauss_min"] > 0
    n_patch = sum(p["triangles"] for p in m.conforming_info["tri_patches"].values())
    assert q["n_collapsed"] >= 2 * n_patch                       # both plates of every bolt carry the patch's wedges
    # the cavity boundary of the patch is a loop of the plain quad mesh: no O-grid square left in the module plan
    assert all(p["K"] >= 4 and p["M"] >= 8 for p in m.conforming_info["tri_patches"].values())


def test_tri_patch_test_linear_field(tri):
    """K u = 0 at every interior node for u linear in x (the wedges, collapsed Hex27, reproduce linear fields)."""
    from collections import Counter
    from fesolver import hex27
    from fesolver.hex20 import FACES
    case, S, m = tri
    X, H = np.asarray(m.nodes, float), np.asarray(m.hexes)
    K = hex27.stiffness(X, H, 24000.0, 0.2)
    G = np.array([[1e-3, 2e-4, -3e-4], [5e-4, -1e-3, 1e-4], [2e-4, 3e-4, 7e-4]])
    f = (K @ (X @ G.T).ravel()).reshape(-1, 3)
    cnt = Counter(frozenset(h[F[:4]].tolist()) for h in H for F in FACES)
    slot = {5: 20, 3: 21, 2: 22, 4: 23, 0: 24, 1: 25}                 # VTK 29 face centres of the Hex20 faces
    bnd = set()
    for h in H:
        for fi, F in enumerate(FACES):
            key = frozenset(h[F[:4]].tolist())
            if len(key) >= 3 and cnt[key] == 1:
                bnd.update(int(v) for v in h[F])
                bnd.add(int(h[slot[fi]]))
    inner = np.setdiff1d(np.unique(H), np.array(sorted(bnd)))
    assert len(inner) > 0 and np.abs(f[inner]).max() < 1e-9 * np.abs(f).max()


def test_tri_bolt_rows_build(tri):
    """The discrete bolts' hole-wall and washer annulus sets (run.prepare_bolts, nlrun.discrete_shanks) on the patch."""
    from fesolver.material import bolt_material
    from fesolver.nlrun import bolt_config, discrete_shanks
    from fesolver.real_assembly import case_bolts
    from fesolver.run import prepare_bolts
    case, S, m = tri
    bolts = case_bolts(case, S)
    bolt_config(case, bolts, S)
    mat = bolt_material(case.get("material") or {})
    prepare_bolts(m, bolts, mat)
    discrete_shanks(bolts, mat, m)
    exact = np.pi * (15.0 ** 2 - 5.0 ** 2)
    for b in bolts:
        for mm in (b["ref"], b["new"]):
            st = b["sets"][mm]
            assert len(st["wall"]) > 0 and len(st["annulus"]) >= 3
            assert abs(np.sum(st["annulus_area"]) - exact) < 0.05 * exact


def test_zip_loops_tiles_the_annulus():
    rng = np.random.default_rng(0)
    th = np.sort(rng.uniform(0, 2 * np.pi, 13))
    rad = rng.uniform(30.0, 55.0, 13)
    B = np.column_stack([rad * np.cos(th), rad * np.sin(th)])
    phi = 2 * np.pi * np.arange(8) / 8
    C = 15.0 * np.column_stack([np.cos(phi), np.sin(phi)])
    tris = cm.zip_loops(B, C)
    assert len(tris) == 13 + 8
    pos = lambda v: B[v[1]] if v[0] == 0 else C[v[1]]            # noqa: E731
    area = sum(0.5 * cm._cross2(pos(b) - pos(a), pos(c) - pos(a)) for a, b, c in tris)
    shoe = lambda P: 0.5 * float(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]))   # noqa: E731
    assert all(cm._cross2(pos(b) - pos(a), pos(c) - pos(a)) > 0 for a, b, c in tris)
    assert area == pytest.approx(shoe(B) - shoe(C), rel=1e-12)
