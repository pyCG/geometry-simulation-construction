"""V1 patch test, V2 cantilever against Timoshenko, V3 bonded blocks, V4 supports: inclined facet, edges, rigid-body check, V8 imposed displacement."""
import numpy as np
import pytest

from boxes import box, facet_with_normal as fwn, two_blocks
from fesolver import elements as el
from fesolver.constraints import build_T, edge_facets, rigid_body_rank, support_rows
from fesolver.geometry import coincident_facets
from fesolver.mesh import mesh_assembly
from fesolver.run import assemble_and_factor, solve_load

E, NU = 30000.0, 0.2
MAT = dict(E=E, nu=NU)
quiet = lambda *a, **k: None


def test_v1_patch_uniaxial():
    s = box(0, 0, 20, 0, 20, 0, 20)
    mesh = mesh_assembly([s], 7.0)
    sup = [dict(module=0, facet=fwn(s, [-1, 0, 0]), directions=["x"]), dict(module=0, facet=fwn(s, [0, -1, 0]), directions=["y"]),
           dict(module=0, facet=fwn(s, [0, 0, -1]), directions=["z"])]
    sysm = assemble_and_factor(mesh, {0: s}, [], sup, MAT, quiet, solver="direct")
    f = el.facet_traction(mesh.nodes, mesh.facet_tris[(0, fwn(s, [1, 0, 0]))], [2.0, 0, 0])
    u, res, R, _ = solve_load(sysm, f)
    S = el.gauss_stresses(mesh.nodes, mesh.tets, u, E, NU)
    assert np.abs(S[:, :, 0] - 2.0).max() < 1e-9 and np.abs(S[:, :, 1:]).max() < 1e-9
    assert abs(R.reshape(-1, 3).sum(axis=0)[0] + 2.0 * 400) < 1e-8


def test_v2_cantilever_timoshenko():
    L, b, h, P = 200.0, 20.0, 20.0, 100.0
    s = box(0, 0, L, 0, b, 0, h)
    mesh = mesh_assembly([s], 10.0)
    sysm = assemble_and_factor(mesh, {0: s}, [], [dict(module=0, facet=fwn(s, [-1, 0, 0]), directions=["x", "y", "z"])], MAT, quiet, solver="direct")
    f = el.facet_traction(mesh.nodes, mesh.facet_tris[(0, fwn(s, [1, 0, 0]))], [0, 0, -P / (b * h)])
    u, res, R, _ = solve_load(sysm, f)
    w = -u.reshape(-1, 3)[mesh.facet_nodes(0, fwn(s, [1, 0, 0])), 2].mean()
    I, G = b * h ** 3 / 12, E / (2 * (1 + NU))
    wT = P * L ** 3 / (3 * E * I) + P * L / (5 / 6 * G * b * h)
    assert abs(w / wT - 1) < 0.01
    assert np.allclose(R.reshape(-1, 3).sum(axis=0), [0, 0, P], atol=1e-6)


@pytest.mark.parametrize("tie", ["nts", "mortar"])
def test_v3_bonded_blocks(tie):
    A, B = box(0, 0, 20, 0, 20, 0, 20), box(1, 20, 40, 0, 20, 0, 20)
    pairs = coincident_facets([A, B])
    assert pairs == [(0, fwn(A, [1, 0, 0]), 1, fwn(B, [-1, 0, 0]))]
    mesh = two_blocks(A, B, 6.0, 4.0)
    sup = [dict(module=0, facet=fwn(A, [-1, 0, 0]), directions=["x"]),
           dict(module=0, facet=fwn(A, [0, -1, 0]), directions=["y"]), dict(module=1, facet=fwn(B, [0, -1, 0]), directions=["y"]),
           dict(module=0, facet=fwn(A, [0, 0, -1]), directions=["z"]), dict(module=1, facet=fwn(B, [0, 0, -1]), directions=["z"])]
    sysm = assemble_and_factor(mesh, {0: A, 1: B}, pairs, sup, MAT, quiet, tie=tie, solver="direct")
    f = el.facet_traction(mesh.nodes, mesh.facet_tris[(1, fwn(B, [1, 0, 0]))], [2.0, 0, 0])
    u, res, R, _ = solve_load(sysm, f)
    ux = u.reshape(-1, 3)[mesh.facet_nodes(1, fwn(B, [1, 0, 0])), 0]
    assert abs(ux.mean() / (2.0 * 40 / E) - 1) < 1e-3                      # the displacement passes through the interface
    assert abs(R.reshape(-1, 3).sum(axis=0)[0] + 800) < 1e-6               # reactions of the tied model
    S = el.gauss_stresses(mesh.nodes, mesh.tets, u, E, NU)
    if tie == "mortar":
        assert np.abs(S[:, :, 0] - 2.0).max() < 1e-8                      # the mortar tie passes the patch test exactly
    else:
        assert np.abs(S[:, :, 0] - 2.0).max() < 0.5                        # node to surface: local disturbance at the interface


def test_v4_inclined_support_rank():
    from fesolver.constraints import direction_rows
    assert direction_rows(["x", "y", "n"], np.array([0.6, 0, 0.8])).shape == (3, 3)      # inclined facet: clamp
    assert direction_rows(["x", "y", "n"], np.array([0.0, 1.0, 0.0])).shape == (2, 3)    # vertical facet: u_z free
    s = box(0, 0, 20, 0, 20, 0, 20)
    mesh = mesh_assembly([s], 10.0)
    rows, nodes = support_rows(mesh, {0: s}, dict(module=0, facet=fwn(s, [0, -1, 0]), directions=["x", "y", "n"]))
    assert len(rows) == 2 * len(nodes) and all(not w for w in rows.values())            # x and y fixed, z free
    T, keep, slaves, Wf, g = build_T(mesh.n_dofs, rows)
    assert T.shape == (mesh.n_dofs, mesh.n_dofs - 2 * len(nodes))


def test_v4b_edge_support_rows():
    """An edge support takes the nodes of the edge segments (mid-edge nodes included)
    with the normal of the facet named with it, which must contain the edge."""
    s = box(0, 0, 20, 0, 20, 0, 20)
    mesh = mesh_assembly([s], 10.0)
    bottom, top = fwn(s, [0, 0, -1]), fwn(s, [0, 0, 1])
    a, b = s["faces"][bottom][0], s["faces"][bottom][1]                                   # one polygon edge of the bottom facet
    assert len(edge_facets(s, a, b)) == 2 and bottom in edge_facets(s, a, b) and top not in edge_facets(s, a, b)
    rows, nodes = support_rows(mesh, {0: s}, dict(module=0, edge=[a, b], directions=["x", "y", "z"]))
    assert len(nodes) == 2 * len(mesh.edge_segs[(0, min(a, b), max(a, b))]) + 1          # three-node segments sharing their ends
    assert len(rows) == 3 * len(nodes) and all(not w for w in rows.values())              # the line is pinned
    rows_n, _ = support_rows(mesh, {0: s}, dict(module=0, edge=[a, b], facet=bottom, directions=["n"]))
    assert len(rows_n) == len(nodes) and all(d % 3 == 2 for d in rows_n)                  # n of the bottom facet is -z
    with pytest.raises(ValueError, match="does not contain the edge"):
        support_rows(mesh, {0: s}, dict(module=0, edge=[a, b], facet=top, directions=["n"]))


def test_v4c_rigid_body_check():
    """One supported line leaves the rotation about itself and a vertical facet alone
    leaves u_z, both reported before the factorisation; two lines carry the load."""
    s = box(0, 0, 40, 0, 20, 0, 10)
    mesh = mesh_assembly([s], 10.0)
    X, f = s["X"], s["faces"][fwn(s, [0, 0, -1])]
    along_x = [(f[k], f[(k + 1) % 4]) for k in range(4) if abs(X[f[k]][1] - X[f[(k + 1) % 4]][1]) < 1e-9]   # the bottom edges y = 0 and y = 20
    assert len(along_x) == 2
    one = [dict(module=0, edge=list(along_x[0]), directions=["x", "y", "z"])]
    rank, free = rigid_body_rank(mesh, {0: s}, one)
    assert rank == 5 and free[0].startswith("rotation")
    with pytest.raises(ValueError, match="rigid-body"):
        assemble_and_factor(mesh, {0: s}, [], one, MAT, quiet, solver="direct")
    rank, free = rigid_body_rank(mesh, {0: s}, [dict(module=0, facet=fwn(s, [0, -1, 0]), directions=["x", "y", "n"])])
    assert rank == 5 and free[0].startswith("translation")
    two = [dict(module=0, edge=list(e), directions=["x", "y", "z"]) for e in along_x]
    assert rigid_body_rank(mesh, {0: s}, two)[0] == 6
    sysm = assemble_and_factor(mesh, {0: s}, [], two, MAT, quiet, solver="direct")
    P = 100.0
    load = el.facet_traction(mesh.nodes, mesh.facet_tris[(0, fwn(s, [0, 0, 1]))], [0, 0, -P / (40 * 20)])
    u, res, R, _ = solve_load(sysm, load)
    assert res < 1e-8 and np.allclose(R.reshape(-1, 3).sum(axis=0), [0, 0, P], atol=1e-6)
    assert -u.reshape(-1, 3)[:, 2].min() > 0                                              # the plate between the two lines deflects downwards


def test_v8_imposed_displacement():
    """An imposed displacement on the top of a block: the particular solution g gives
    u = ubar on the set, the uniaxial stress E ubar/L is exact, the force the
    displacement needs is sigma A and the supports balance it."""
    s = box(0, 0, 20, 0, 20, 0, 20)
    mesh = mesh_assembly([s], 7.0)
    sup = [dict(module=0, facet=fwn(s, [-1, 0, 0]), directions=["x"]), dict(module=0, facet=fwn(s, [0, -1, 0]), directions=["y"]),
           dict(module=0, facet=fwn(s, [0, 0, -1]), directions=["z"])]
    pres = dict(type="displacement", u=[0, 0, 0.01], directions=["z"], facets=[[0, fwn(s, [0, 0, 1])]])
    sysm = assemble_and_factor(mesh, {0: s}, [], sup, MAT, quiet, solver="direct", prescribed=pres)
    from fesolver.run import load_vector
    assert not np.any(load_vector(pres, mesh, {0: s}, 0.0))                                   # no nodal force: it enters through g
    u, res, R, full = solve_load(sysm, np.zeros(mesh.n_dofs))
    imposed = sysm["imposed_nodes"]
    assert len(imposed) == len(mesh.facet_nodes(0, fwn(s, [0, 0, 1]))) and np.allclose(u.reshape(-1, 3)[imposed, 2], 0.01)
    S = el.gauss_stresses(mesh.nodes, mesh.tets, u, E, NU)
    assert np.abs(S[:, :, 2] - E * 0.01 / 20).max() < 1e-8 and np.abs(np.delete(S, 2, axis=2)).max() < 1e-8   # uniaxial, exact
    from fesolver.constraints import node_constraint_force
    Fj = sum((node_constraint_force(sysm["imposed_basis"][int(P)], full.reshape(-1, 3)[P]) for P in imposed), np.zeros(3))
    assert abs(Fj[2] - E * 0.01 / 20 * 400) < 1e-6 and abs(Fj[0]) + abs(Fj[1]) < 1e-6                           # sigma A, pulling up
    Rs = R.reshape(-1, 3).copy()
    Rs[imposed] = 0
    assert np.allclose(Rs.sum(axis=0) + Fj, 0, atol=1e-6)                                                    # the supports balance it
    # the same displacement imposed through the normal of an inclined set keeps the row consistent: the clamped block as a whole
    pres_n = dict(type="displacement", u=[0, 0, 0.01], directions=["n"], facets=[[0, fwn(s, [0, 0, 1])]])
    sysm_n = assemble_and_factor(mesh, {0: s}, [], sup, MAT, quiet, solver="direct", prescribed=pres_n)
    u_n, _, _, full_n = solve_load(sysm_n, np.zeros(mesh.n_dofs))
    assert np.allclose(u_n, u, atol=1e-10)
    Fn = sum((node_constraint_force(sysm_n["imposed_basis"][int(P)], full_n.reshape(-1, 3)[P]) for P in sysm_n["imposed_nodes"]), np.zeros(3))
    assert np.allclose(Fn, Fj, atol=1e-6)                                                                     # the same force through the normal rows


def test_v9_crack_factor():
    """lambda_cr on a combined stress: proportional without a self-weight state, by bisection with one."""
    from fesolver.run import crack_factor
    sig_b = np.zeros((5, 6)); sig_b[:, 0] = [1.0, 0.5, 0.2, 0.0, -1.0]                 # sigma_xx of the unit displacement
    sig_g = np.zeros((5, 6))
    assert abs(crack_factor(sig_g, sig_b, 2.3) - 2.3) < 1e-12                           # proportional: f_ct / sigma_1,max
    sig_g[:, 0] = 0.5                                                                   # self-weight tension 0.5 everywhere
    assert abs(crack_factor(sig_g, sig_b, 2.3) - 1.8) < 1e-9                            # 0.5 + lambda = 2.3
    sig_g[:, 0] = 3.0
    assert crack_factor(sig_g, sig_b, 2.3) == 0.0                                       # cracked under self-weight alone
    sig_b[:] = 0.0; sig_g[:, 0] = 0.5
    assert np.isnan(crack_factor(sig_g, sig_b, 2.3))                                    # the displacement never raises sigma_1


def test_v3b_partial_overlap_interface():
    """Two blocks whose contact facets overlap only in part (the TMS situation): the
    touching-facet detection pairs them, both ties bind the overlap, the displacement
    is continuous there, the load passes through and the mortar system stays regular."""
    from fesolver.geometry import touching_facets
    A, B = box(0, 0, 20, 0, 20, 0, 20), box(1, 20, 40, 8, 28, 0, 20)             # B shifted by 8 mm in y: 60 % overlap
    assert coincident_facets([A, B]) == []                                      # no identical facets
    pairs = touching_facets([A, B])
    assert pairs == [(0, fwn(A, [1, 0, 0]), 1, fwn(B, [-1, 0, 0]))] and abs(touching_facets.overlaps[pairs[0]] - 12 * 20) < 1e-6
    mesh = two_blocks(A, B, 5.0, 4.0)
    sup = [dict(module=0, facet=fwn(A, [-1, 0, 0]), directions=["x", "y", "z"])]
    for tie in ("nts", "mortar"):
        sysm = assemble_and_factor(mesh, {0: A, 1: B}, pairs, sup, MAT, quiet, tie=tie, solver="direct")
        f = el.facet_traction(mesh.nodes, mesh.facet_tris[(1, fwn(B, [1, 0, 0]))], [2.0, 0, 0])
        u, res, R, _ = solve_load(sysm, f)
        assert np.allclose(R.reshape(-1, 3).sum(axis=0), [-800, 0, 0], atol=1e-6)      # the clamp carries the whole load through the overlap
        U = u.reshape(-1, 3)
        # continuity on the overlap: every slave node (block B face) inside the master face moves with the master field
        X = mesh.nodes
        sl = mesh.facet_nodes(1, fwn(B, [-1, 0, 0]))
        inside = sl[(X[sl, 1] >= 8 + 1e-9) & (X[sl, 1] <= 20 - 1e-9)]
        ms = mesh.facet_nodes(0, fwn(A, [1, 0, 0]))
        from scipy.interpolate import LinearNDInterpolator
        interp = LinearNDInterpolator(X[ms][:, 1:], U[ms])
        gap = np.abs(interp(X[inside][:, 1:]) - U[inside]).max()
        assert gap < 0.02 * np.abs(U).max()                                            # continuous within the tie's interpolation (an unbonded face would jump by the whole displacement)
        outside = sl[X[sl, 1] > 20 + 1e-9]
        assert len(outside) > 0 and len(inside) > 0                                    # the facet really overhangs
    assert len(touching_facets([box(0, 0, 20, 0, 20, 0, 20), box(1, 20, 40, 25, 45, 0, 20)])) == 0     # no overlap, no pair


def test_v3c_interfaces_of_the_assemblies():
    """Every touching facet pair of the unit assemblies is found: TMSE 40 identical pairs, TMS 36 pairs of which 32 overlap in part."""
    from fesolver.geometry import assembly_solids, build_module, resolve_instructions, touching_facets
    mod = build_module(None)
    tmse = assembly_solids(mod, "TMSE", resolve_instructions("unit"))
    assert len(touching_facets(tmse)) == 40 == len(coincident_facets(tmse))
    tms = assembly_solids(mod, "TMS", resolve_instructions("unit"))
    assert len(touching_facets(tms)) == 36 and len(coincident_facets(tms)) == 4
    assert all(m in {p[0] for p in touching_facets(tms)} | {p[2] for p in touching_facets(tms)} for m in range(5))


def test_v16_mesh_conforming_inside_modules():
    """Every module mesh is conforming (faces shared by one or two tetrahedra, boundary = facet triangles,
    mid-edge nodes at the midpoints); the interfaces between modules are non-matching by design."""
    from fesolver.geometry import assembly_solids, build_module, resolve_instructions, touching_facets
    from fesolver.mesh import check_conforming
    from fesolver.presets import WB10
    # WB1.0 (flat-foldable, 27 Nov 2026): the default catalogue module (c = 150, curved) has end walls tilted by 9.3 deg, which the
    # vertical columns of the swept mesher (the solver's only mesher since Gmsh was removed) cannot follow
    solids = assembly_solids(build_module(WB10), "TMSE", resolve_instructions("unit"))
    mesh = mesh_assembly(solids, 30.0)
    info = check_conforming(mesh)
    assert info["interior_faces"] > 0 and info["boundary_faces"] > 0 and info["midpoint_deviation"] < 1e-8
    i, fi, j, fj = touching_facets(solids)[0]
    a, b = mesh.facet_nodes(i, fi), mesh.facet_nodes(j, fj)
    shared = len(set(map(tuple, np.round(mesh.nodes[a], 6))) & set(map(tuple, np.round(mesh.nodes[b], 6))))
    assert 0 < shared < min(len(a), len(b))                                    # the two sides share some but not all nodes: tied, not merged


# ─── V17 to V19: one bolt through two plates (contact, bearing, pretension), V20 the bolted unit assemblies ───

def _lap_joint(l_e=6.0):
    """Two plates 15 mm thick, overlapping by 30 mm, one M10 bolt (head 20 mm) through the overlap;
    plate A clamped on its far end face.  Returns (mesh, by_index, pairs, bolts, supports, facets)."""
    from fesolver.geometry import touching_facets
    from fesolver.material import bolt_material
    from fesolver.mesh import mesh_assembly
    from fesolver.run import prepare_bolts
    A, B = box(0, 0, 60, 0, 40, 0, 15), box(1, 30, 90, 0, 40, 15, 30)
    c = np.array([45.0, 20.0, 15.0])
    A["holes"] = [dict(p0=c, p1=np.array([45.0, 20, 0]), r=5.0, bolt=0)]
    B["holes"] = [dict(p0=c, p1=np.array([45.0, 20, 30]), r=5.0, bolt=0)]
    pairs = touching_facets([A, B])
    fa_top, fa_bot, fb_top, fb_bot = fwn(A, [0, 0, 1]), fwn(A, [0, 0, -1]), fwn(B, [0, 0, 1]), fwn(B, [0, 0, -1])
    bolts = [dict(index=0, ref=0, new=1, exit_ref=np.array([45.0, 20, 0]), interface=c, exit_new=np.array([45.0, 20, 30]), u=np.array([0, 0, 1.0]),
                  r_b=5.0, r_head=10.0, h_head=6.0, t_ref=15.0, t_new=15.0, pair=pairs[0], exit_facet={0: fa_bot, 1: fb_top},
                  contact_facet={0: fa_top, 1: fb_bot}, hole={0: 0, 1: 0})]
    mesh = mesh_assembly([A, B], l_e, symmetric=False)
    prepare_bolts(mesh, bolts, bolt_material(MAT))
    sup = [dict(module=0, facet=fwn(A, [-1, 0, 0]), directions=["x", "y", "z"])]
    return mesh, {0: A, 1: B}, pairs, bolts, sup, dict(a_top=fa_top, a_bot=fa_bot, b_top=fb_top, b_bot=fb_bot, b_far=fwn(B, [1, 0, 0]))


def _solve_joint(mesh, by, pairs, bolts, sup, f, tie="contact"):
    from fesolver.material import bolt_material
    from fesolver.run import bolt_results, solve_active
    from fesolver.constraints import contact_state
    shared = {}

    def system(state):
        s = assemble_and_factor(mesh, by, pairs, sup, MAT, quiet, tie=tie, solver="direct", K=shared.get("K"), bolts=bolts, state=state)
        shared["K"] = s["K"]
        return s

    sysm, u, res, R, full, st, it, viol = solve_active(system, f, {}, tie, log=quiet)
    r = sysm["K"] @ u - f
    cs = {p: contact_state(i, u, r) for p, i in sysm["contact_info"].items()}
    rel = st.get("contact", {})
    closed = [d for p, s_ in cs.items() for d in s_ if d["P"] not in rel.get(p, set())]
    opened = [d for p, s_ in cs.items() for d in s_ if d["P"] in rel.get(p, set())]
    return dict(u=u, R=R[:mesh.n_dofs].reshape(-1, 3).sum(axis=0), res=res, passes=it, changes=viol["total"], viol=viol,
                bolt=bolt_results(mesh, bolts, sysm, u, f, bolt_material(MAT))[0], closed=closed, opened=opened)


def test_v17_bolt_shear_through_frictionless_contact():
    """A shear load on the upper plate: the frictionless interface passes no tangential force, so the
    shank carries the whole shear, the bearing is compression-only on the loaded side of the wall,
    the active set settles, equilibrium is exact and the closed nodes are in compression without a gap."""
    from fesolver.run import n_total_dofs
    mesh, by, pairs, bolts, sup, fc = _lap_joint()
    assert list(mesh.holes) == [(0, 0), (1, 0)]
    f = np.zeros(n_total_dofs(mesh, bolts))
    f[:mesh.n_dofs] = el.facet_traction(mesh.nodes, mesh.facet_tris[(1, fc["b_far"])], [2.0, 0, 0])       # 1200 N
    out = _solve_joint(mesh, by, pairs, bolts, sup, f)
    assert out["viol"]["within"] <= 1e-3 and out["passes"] <= 12                                        # settled within the tolerance of the active set
    assert abs(out["bolt"]["V"] - 1200.0) < 1e-6 * 1200                                                 # the shank takes all the shear
    assert np.allclose(out["R"], [-1200, 0, 0], atol=1e-6)
    pl = out["bolt"]["plates"]
    assert all(p["p_bear_max"] > p["p_bear_mean"] > 0 for p in pl.values())                               # peak above the mean V/(d t) = 8 MPa
    assert all(0 < p["wall_active"] < p["wall_active"] + p["wall_released"] for p in pl.values())         # one side of the wall bears
    lam_max = max(abs(d["lam"]) for d in out["closed"])
    assert all(d["lam"] <= 1e-3 * lam_max for d in out["closed"]) and max(abs(d["gap"]) for d in out["closed"]) < 1e-12   # closed: compression (within the tolerance), no gap
    u_max = float(np.abs(out["u"]).max())
    assert all(d["gap"] <= 1e-3 * u_max for d in out["opened"])                                           # open: no penetration beyond the tolerance
    assert out["res"] < 1e-8


def test_v18_bolt_pull_off_opens_the_contact():
    """Pulling the upper plate off: the interface opens except for a fulcrum line, the shank goes into
    tension above the applied force (prying), the head presses the annulus, no node penetrates."""
    from fesolver.run import n_total_dofs
    mesh, by, pairs, bolts, sup, fc = _lap_joint()
    f = np.zeros(n_total_dofs(mesh, bolts))
    f[:mesh.n_dofs] = el.facet_traction(mesh.nodes, mesh.facet_tris[(1, fc["b_top"])], [0, 0, 0.5])
    F = f[:mesh.n_dofs].reshape(-1, 3).sum(axis=0)[2]
    out = _solve_joint(mesh, by, pairs, bolts, sup, f)
    v = out["viol"]
    assert v["rel"]["contact_tension"] <= 1e-3 and v["rel"]["contact_penetration"] <= 1e-3                   # the contact is settled within the tolerance
    assert v["bearing_pulled"] == 0 and v["within"] <= 5e-3                                                 # a few boundary nodes of the bearing cycle; they end open with an overlap of a thousandth of the largest displacement
    assert out["bolt"]["N"] > F and len(out["opened"]) > len(out["closed"]) > 0                            # prying: tension above F, most of the interface open
    assert all(p["p_head_max"] > 0 for p in out["bolt"]["plates"].values())
    assert np.allclose(out["R"], [0, 0, -F], atol=1e-6) and all(d["gap"] <= 1e-3 * float(np.abs(out["u"]).max()) for d in out["opened"])
    # the same pull with the contact bonded and the bearing two-sided is a linear model: the tie carries the pull, the shank much less
    out_b = _solve_joint(mesh, by, pairs, bolts, sup, f, tie="nts")
    assert out_b["bolt"]["N"] < 0.5 * out["bolt"]["N"]


def test_v19_pretension_is_an_initial_force_pair():
    """The pretension pair F_0 on the two fastening points loads the shank in tension and the plates in
    compression under the heads, with no resultant: the reactions vanish and the contact closes
    under the heads.  The shank keeps F_0 / (1 + k_a/k_p) of the pair, which is why run_case calibrates F_0."""
    from fesolver.run import load_vector
    mesh, by, pairs, bolts, sup, fc = _lap_joint()
    f = load_vector(dict(type="pretension", F_p=5000.0), mesh, by, 0.0, bolts)
    out = _solve_joint(mesh, by, pairs, bolts, sup, f)
    assert out["viol"]["within"] <= 1e-3 and np.allclose(out["R"], 0, atol=1e-6)
    assert 0 < out["bolt"]["N"] < 5000 and out["bolt"]["V"] < 1e-6 * 5000
    assert all(p["p_head_max"] > 0 for p in out["bolt"]["plates"].values()) and len(out["closed"]) > len(out["opened"])


def test_v20_bolted_unit_assemblies():
    """TMSEB and TMSB units: 16 bolts, every bolt on a touching pair with its exits on facets, 32 holes
    (16 in the full module, 4 per quarter), the swept TET10 mesh carries the holes with conforming
    straight-sided elements and oriented walls, and every fastening point has wall and annulus nodes.
    WB1.0 since 27 Nov 2026 (the default module is curved, its tilted walls do not sweep; measured then: 46 / 36 touching pairs,
    the hole walls within 0.016 mm of the cylinder, at least 116 wall and annulus nodes per fastening point)."""
    from fesolver.geometry import assembly_solids, bolt_records, build_module, resolve_instructions, touching_facets
    from fesolver.material import bolt_material
    from fesolver.mesh import check_conforming, radial
    from fesolver.run import prepare_bolts
    from fesolver.presets import WB10
    mod = build_module(WB10)
    for kind, n_pairs in (("TMSEB", 46), ("TMSB", 36)):
        solids = assembly_solids(mod, kind, resolve_instructions("unit"))
        pairs = touching_facets(solids)
        bolts = bolt_records(mod, kind, resolve_instructions("unit"), solids, pairs)
        assert len(pairs) == n_pairs and len(bolts) == 16 and all(b["pair"] is not None for b in bolts)
        assert [len(s["holes"]) for s in solids] == [16, 4, 4, 4, 4]
        mesh = mesh_assembly(solids, 30.0)
        assert len(mesh.holes) == 32 and check_conforming(mesh)["midpoint_deviation"] < 1e-8
        for (m, k), h in mesh.holes.items():
            tri = mesh.facet_tris[(m, h["facet"])]
            X = mesh.nodes[tri[:, :3]]
            n = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0])
            e_r, rho = radial(X.mean(axis=1), h)
            assert (np.einsum("ti,ti->t", n, e_r) < 0).all() and abs(rho.max() - h["r"]) < 0.3     # walls wound towards the axis, on the cylinder
        prepare_bolts(mesh, bolts, bolt_material({}))
        assert all(len(b["sets"][m]["wall"]) > 20 and len(b["sets"][m]["annulus"]) >= 3 for b in bolts for m in (b["ref"], b["new"]))
