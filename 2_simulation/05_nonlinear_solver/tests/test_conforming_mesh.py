"""The conforming mesh across the symmetric waterbomb (fesolver/conforming_mesh.py, 29 Nov 2026; user: "i want conforming mesh all
across the symmetric waterbomb") on the WB1.0 2 x 2 assembly quarter (package stacking, flat c, 16 bolts):

  pairs       every contact facet of every piece lies on a facet of E (A1), F = T_i^-1 T_j maps region j onto region i exactly,
              all maps of the quadrant are one point reflection rho about the quadrant's centre
  plan        the module plan N is rho-invariant on Omega' (node for node, quad for quad)
  assembly    every contact region meshed node for node alike on both sides (no node without a partner, every Quad9 face paired)
  curved      the recorded WB1.0 (c 0.0149 mm above the flat c) turns the vertical: refused with the reason, the drift measured
  switch      the default and "matched" joints mesh as before (the conforming branch only for "joint": "conforming")
"""
import json
from pathlib import Path

import numpy as np
import pytest

from fesolver import conforming_mesh as cm
from fesolver.geometry import apply_lines, build_module, flat_c, resolve_instructions
from fesolver.real_assembly import case_bolts, case_solids
from fesolver.run import load_case, mesh_case

CASE = Path(__file__).resolve().parents[1] / "outputs" / "tailored_campaign" / "cases" / "tailoredcamp_wb10a_le40_nts.json"


def _solids(case):
    m = case.get("material") or {}
    mod = build_module({**case["parameters"], **{k: m[k] for k in ("l_x", "l_y", "n_layers") if k in m}})
    S = apply_lines(case_solids(case, mod, case.get("kind", "TMSE"), resolve_instructions(case.get("assembly", "unit")))[0], case)
    case_bolts(case, S)
    return S, mod


@pytest.fixture(scope="module")
def wb10():
    case = load_case(str(CASE))
    S, mod = _solids(case)
    return case, S, mod


def test_pairs_one_point_reflection(wb10):
    case, S, mod = wb10
    E = cm.module_solid(mod, case["kind"])
    pairs, walls = cm.module_pairs(S, E)
    assert len(pairs) == 32 and len(walls) == 4
    assert all(p["A1"] for p in pairs)
    assert max(p["match"] for p in pairs) < 1e-9
    inv = cm.plan_involution(pairs)
    assert inv["vertical"] and inv["spread"] < 1e-9 and inv["involution"] < 1e-12
    assert np.allclose(inv["L"], -np.eye(2))
    assert cm.curved_drift(inv, mod.h) == 0.0


@pytest.fixture(scope="module")
def conf_mesh(wb10):
    case, S, mod = wb10
    return mesh_case(dict(case, joint="conforming"), S, float(case["mesh_size"]))


def test_module_plan_rho_invariant(conf_mesh):
    chk = conf_mesh.module_plan["check"]
    assert chk["node_dist"] < 1e-9 and chk["unpaired_quads"] == 0 and chk["quads"] > 0


def test_assembly_node_for_node(conf_mesh):
    J = conf_mesh.joint
    size = float(np.linalg.norm(np.ptp(conf_mesh.nodes, axis=0)))
    assert len(J["regions"]) == 32
    assert J["unmatched"] == 0 and J["mismatch"] <= 1e-9 * size
    f = conf_mesh.conforming_info["faces"]
    assert f["slave_faces"] > 0 and f["paired"] == f["slave_faces"]
    assert conf_mesh.quality["refused"] == 0
    # both directions, unique partners, equal areas on the two sides, no face across a region edge (review I5, 29 Nov 2026)
    c = conf_mesh.conforming_info["check"]
    assert c["slave_unpaired"] == 0 and c["master_unpaired"] == 0 and c["duplicate_partners"] == 0
    assert c["master_to_slave"] <= 1e-9 * size and c["area_rel_max"] < 1e-9 and c["straddling"] == 0
    assert 0.99 * c["area_region"] < c["area_slave"] <= c["area_region"] * (1 + 1e-9)      # the region less its bolt holes
    # the contact rows of the matched joint take the mesh as it is
    from fesolver.joint_matched import matched_rows
    nodes, v, w, ref = matched_rows(conf_mesh)
    assert len(nodes) > 0 and (w > 0).all()


def test_curved_assembly_refused_with_the_drift(wb10):
    case, _, _ = wb10
    rec = dict(case, parameters=dict(case["parameters"], c=161.25))          # WB1.0 as recorded
    S, mod = _solids(rec)
    E = cm.module_solid(mod, rec["kind"])
    pairs, _ = cm.module_pairs(S, E)
    assert max(p["match"] for p in pairs) < 1e-9                             # the closed form still pairs the facets exactly
    inv = cm.plan_involution(pairs)
    assert not inv["vertical"] and inv["spread"] < 1e-9
    assert 1e-4 < cm.curved_drift(inv, mod.h) < 1e-2                         # 9.8e-4 mm (h 15 mm)
    with pytest.raises(ValueError, match="vertical"):
        mesh_case(dict(rec, joint="conforming"), S, float(rec["mesh_size"]))


def test_joint_switch_names():
    from fesolver.joint_matched import joint_of
    assert joint_of({}) == "interface" and joint_of({"joint": "conforming"}) == "conforming"
    with pytest.raises(ValueError):
        joint_of({"joint": "glued"})


# ------------------------------------------------------------------------------------------------ iteration 2 (29 Nov 2026)
PU = Path(__file__).resolve().parents[1] / "outputs" / "tailored_campaign" / "cases" / "tailoredcamp_wb10u_le40_conf_knn.json"


@pytest.fixture(scope="module")
def pu_mesh():
    """The periodic unit quarter of run 2 as run_nl meshes it: the module plan shared with the assembly ("conforming_plan"), the
    discrete bolts (d_head 30), the rho-equivariant plan smoothing."""
    case = load_case(str(PU))
    S, c, mod = cm.reference_solids(PU, case)
    return case, S, mesh_case(case, S, float(case["mesh_size"]))


def test_periodic_unit_conforming_with_the_shared_plan(pu_mesh):
    """Both directions, unique partners, equal areas, no straddling face; the plan rho-invariant after the smoothing; the plan
    source recorded (criterion E: the same module plan as the assembly)."""
    case, S, m = pu_mesh
    c = m.conforming_info["check"]
    assert m.joint["unmatched"] == 0 and m.joint["mismatch"] < 1e-9
    assert c["slave_unpaired"] == 0 and c["master_unpaired"] == 0 and c["duplicate_partners"] == 0 and c["straddling"] == 0
    assert c["area_rel_max"] < 1e-9
    assert m.module_plan["check"]["node_dist"] < 1e-9 and m.module_plan["check"]["unpaired_quads"] == 0
    assert m.conforming_info["plan_source"] == case["conforming_plan"]


def test_equivariant_plan_smoothing_keeps_rho_invariance(pu_mesh):
    """"plan_smooth": "equivariant" raises the smallest plan-corner scaled Jacobian and keeps N = rho(N) exact (measured 29 Nov
    2026: 0.278 -> 0.324 on the WB1.0 plan); it is a guarded discrete search, so X(p) is not differentiable with it (the run cases
    keep "none").  Measured on the O-grid plan (hole_mesh "ogrid", the old path): without the O-grid squares (the default "tri" since
    29 Nov 2026) the worst plan corner is 0.733 already and the search finds no better move."""
    case, S, m = pu_mesh
    m2 = mesh_case(dict(case, plan_smooth="equivariant", hole_mesh="ogrid"), S, float(case["mesh_size"]))
    sm = m2.module_plan["smoothing"]
    assert sm["sj_after"] > sm["sj_before"] and sm["moved"] > 0
    assert m2.module_plan["check"]["node_dist"] < 1e-9 and m2.module_plan["check"]["unpaired_quads"] == 0
    assert m2.joint["unmatched"] == 0 and m2.joint["mismatch"] < 1e-9


def test_recorded_topology_reproduces_the_base(pu_mesh):
    """X(p): the mesh meshed again with its recorded topology (module plan passes and bodies, no integer program) is the base mesh
    node for node; the hole cells keep their imported single intervals (swept_mesh.given_intervals, as assign_intervals)."""
    case, S, m = pu_mesh
    m2 = mesh_case(case, S, float(case["mesh_size"]), counts=m.conforming_topology)
    assert np.array_equal(np.asarray(m2.hexes), np.asarray(m.hexes))
    assert np.abs(np.asarray(m2.nodes) - np.asarray(m.nodes)).max() == 0.0


def test_wb20_unit_conforming_hex27_and_tet10():
    """The WB2.0 periodic unit quarter on the conforming joint (user, 29 Nov 2026: "all meshs of the assemblies should be conforming",
    "use the c_flat"): c = c_flat, the free pockets of the second pass in triangles (swept_mesh.assign_intervals), and the TET10 cut of
    the conforming Hex27 with the paired diagonals alike: every slave node has its master at the same point, and every TRI6 face of a
    contact its twin on the other body."""
    import json
    from pathlib import Path
    import numpy as np
    from fesolver import run
    from fesolver.geometry import apply_lines, build_module, resolve_instructions
    from fesolver.joint_matched import _facet_of, _inside
    from fesolver.real_assembly import case_solids
    f = Path(__file__).resolve().parents[1] / "outputs" / "wb20_paper" / "cases" / "WB2.0_unit_quarter_Hex27_M7_le30_nl_case.json"
    base = json.loads(f.read_text())
    for element in ("HEX27", "TET10"):
        c = dict(base, element=element, mesh_profile="tailored", mesh_size=25.4, layers=1)
        c.pop("n_gauss", None); c.pop("joint", None)
        mod = build_module(c["parameters"])
        solids = apply_lines(case_solids(c, mod, c["kind"], resolve_instructions(c.get("assembly")))[0], c)
        m = run.mesh_case(c, solids, float(c["mesh_size"]))
        assert c["joint"] == "conforming"                                    # the standard for an assembly
        J = m.joint
        assert J["unmatched"] == 0 and J["mismatch"] < 1e-9 and J["n_pairs"] > 900     # 998 with hole_mesh "tri" (default, 29 Nov 2026)
        if element == "TET10":
            X, part = np.asarray(m.nodes), {int(s): int(q) for s, q in J["pairs"]}
            tot = ok = 0
            for r in J["regions"]:
                i, _, j, _ = r["pair"]
                mb, sb = (i, j) if J["colours"][i] == 0 else (j, i)
                Ts, Tm = (np.asarray(m.facet_tris[(b, _facet_of(r, b))]) for b in (sb, mb))
                Ts = Ts[_inside(r, X[Ts[:, :3]].mean(1))]
                twins = {frozenset(t[:3].tolist()) for t in Tm}
                for t in Ts:
                    tot += 1
                    ok += frozenset(part.get(int(q), -1) for q in t[:3]) in twins
            assert tot > 300 and ok == tot                                    # 370 faces with hole_mesh "tri" (29 Nov 2026)
