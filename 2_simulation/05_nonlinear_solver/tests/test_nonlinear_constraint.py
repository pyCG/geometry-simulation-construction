"""The nonlinear driver with the null-space constraint (fesolver.nonlinear.solve, constraint=): the same result as
the free-dof path on one mesh, the elastic stiffness of a tied assembly equal to the linear solver's."""
import numpy as np
import scipy.sparse as sp
import pytest

from fesolver import nonlinear as nl
from fesolver.cementitious2 import Cementitious2
from fesolver.constraints import build_T
from fesolver.meshgen import box_mesh


def _beam():
    return box_mesh(200.0, 40.0, 20.0, 20.0)


def test_constraint_equals_free_dofs():
    X, tets = _beam()
    mat = Cementitious2(E=30000.0, nu=0.2, ft=3.0, fc=-40.0, Gf=0.1, wd=-0.5, fc0=-30.0, eps_cp=-0.002, fc_red=None, crush_kills_tension=False, band="volume")
    left = np.flatnonzero(np.abs(X[:, 0]) < 1e-9); right = np.flatnonzero(np.abs(X[:, 0] - 200.0) < 1e-9)
    fixed = {3 * int(p) + c: 0.0 for p in left for c in range(3)}
    pres = {3 * int(p) + 2: -0.6 for p in right}
    a = nl.solve(X, tets, mat, fixed, prescribed=pres, n_steps=6, max_iter=20, tol=1e-3, implicit=True, update_tangent="step", log=lambda s: None,
                 reaction_dofs=np.array(sorted(pres)))
    n = 3 * len(X)
    rows = {d: {} for d in fixed}
    rows.update({d: {} for d in pres})
    T, keep, slaves, Wf, g = build_T(n, rows, dict(pres))
    rd = np.array(sorted(pres))
    b = nl.solve(X, tets, mat, {}, n_steps=6, max_iter=20, tol=1e-3, implicit=True, update_tangent="step", log=lambda s: None,
                 constraint=dict(T=T, g=g), reaction_fn=lambda f, lam: f[rd].sum())
    assert np.allclose(np.abs(a["hist"]["reaction"]), np.abs(b["hist"]["reaction"]), rtol=1e-6, atol=1e-6)
    assert np.allclose(a["u"], b["u"], rtol=1e-6, atol=1e-8)


def _case(tmp_path, n_x=1):
    import json
    from pathlib import Path
    c = json.load(open(Path(__file__).resolve().parents[1] / "cases" / "TMSE_1x1_displacement.json"))
    d = next(e for e in c["loads"] if e["type"] == "displacement")
    # WB1.0 since 27 Nov 2026 (the default module, c = 150, is curved: its tilted end walls do not sweep), the imposed deflection on
    # the 12 top facets of the centre module (n_z > 0.9), found by their normal (the facet numbers of the case are those of the default)
    import numpy as np
    from fesolver.geometry import assembly_solids, build_module, resolve_instructions
    from fesolver.presets import WB10
    c["parameters"] = dict(WB10)
    s0 = assembly_solids(build_module(WB10), "TMSE", resolve_instructions("unit"))[0]
    d = dict(d, facets=[[0, int(fi)] for fi, n in enumerate(s0["normals"]) if n[2] > 0.9])        # the 12 top facets
    c.update(name="elastic", mesh_size=45.0, self_weight=False, loads=[dict(d, u=[0, 0, -0.2], scale="none", with_self_weight=False)],
             material=dict(E_c=33500.0, nu_c=0.2, rho_c=2.4e-6, f_ct=2.3, include=False, n_layers=1, l_x=12.7, l_y=12.7))
    return c


def test_tied_assembly_elastic_equals_linear_solver(tmp_path, monkeypatch):
    """Five tied modules, no crack, rovings of no area: the nonlinear force equals the linear solver's."""
    import json
    from fesolver import nlrun
    from fesolver.run import run_case
    c = _case(tmp_path)
    r = run_case(c, tmp_path, verbose=False, write_html=False)
    F_lin = next(s["value"] for s in r.cases[-1].scalars if s["name"] == "F")
    elastic = Cementitious2(E=33500.0, nu=0.2, ft=1e4, fc=-1e5, Gf=1e3, wd=-1.0, fc0=-5e4, eps_cp=-0.01, fc_red=None, crush_kills_tension=False, band="volume")
    monkeypatch.setattr(nlrun, "laws_of", lambda an, X, tets, tick=None: (elastic, 0.007))
    c = dict(c, name="elastic_nl", analysis=dict(law="c2", E=33500.0, nu=0.2, f_t=1e4, f_c=1e5, G_F=1e3, E_r=1e5, f_ru=1e6, A_warp=1e-9, A_weft=1e-9, n_steps=2, tol=1e-7))
    nlrun.run_nl(c, tmp_path, verbose=False)
    m = json.loads((tmp_path / "elastic_nl_nl_meta.json").read_text())
    assert F_lin > 1.0 and m["curve"]["F"][-1] / 1e3 == pytest.approx(F_lin, rel=1e-4)        # a load that carries (kN)
    assert m["curve"]["F"][0] == pytest.approx(0.5 * m["curve"]["F"][1], rel=1e-3)
    assert (tmp_path / "elastic_nl_explorer.html").exists()


def test_host_search_with_tree_equals_full_search():
    from scipy.spatial import cKDTree
    X, tets = _beam()
    tree = cKDTree(X[tets[:, :4]].mean(axis=1))
    rng = np.random.default_rng(1)
    for p in rng.random((40, 3)) * np.array([200.0, 40.0, 20.0]):
        a = nl._host(X, tets, p); b = nl._host(X, tets, p, tree=tree)
        assert np.array_equal(a[0], b[0]) and np.allclose(a[1], b[1])


def test_proximity_contact_gap_overlap_and_closing():
    """Two blocks meshed on their own (not conforming): a 2 mm gap gives rows with g0 = 2 mm, both passes, that open under a
    separation and close only after the gap is used up; blocks overlapping by 1.5 mm start closed at g0 = 0 (strain-free)."""
    from boxes import box, two_blocks
    from fesolver.constraints import proximity_contact
    for dz, g_want, n_over in ((2.0, 2.0, 0), (-1.5, 0.0, 1)):
        A, B = box(0, 0, 40, 0, 40, 0, 20), box(1, 5, 35, 5, 35, 20 + dz, 40 + dz)
        mesh = two_blocks(A, B, 10.0, 7.0)
        P = proximity_contact(mesh, {0: A, 1: B}, set(), search=5.0)
        refs = {(a, b) for a, _, b, _ in P["ref"]}
        assert refs == {(0, 1), (1, 0)}                                   # both passes
        X = mesh.nodes
        top = [i for i, (a, _, b, _) in enumerate(P["ref"]) if a == 1 and abs(X[P["nodes"][i, 0], 2] - (20 + dz)) < 1e-9]
        assert top and np.allclose(P["g0"][top], g_want, atol=1e-9)
        assert (P["n_overlap"] > 0) == bool(n_over)
        n = 3 * len(X)
        U = nl.Unilateral(n, P["nodes"], P["v"], np.ones(len(P["nodes"])), g0=P["g0"])
        u = np.zeros(n); u[2::3][mesh.node_module == 1] = -(g_want + 0.3)        # B pushed down 0.3 mm past the gap
        assert U.closed(u)[top].all() and np.allclose(U.overlap(u)[top], 0.3)
        u[2::3][mesh.node_module == 1] = +1.0                                  # B lifted: no row presses (overlap > 0)
        # (27 Nov 2026, swept mesh: in the overlapping case nodes of A's top lie exactly on B's side walls, rows of overlap 0, no force)
        assert not (U.overlap(u) > 1e-12).any() and (U.overlap(u)[top] < 0).all()
