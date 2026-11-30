"""The compiled structural level (fesolver/fe_struct.py) against the sparse matrices of before, the one-sided springs of a
bolted assembly (nonlinear.Unilateral), and the bolted unit in the elastic range against the linear run."""
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import pytest

from fesolver import elements as el
from fesolver import fe_struct as fs
from fesolver import nonlinear as nl
from fesolver.cementitious2 import Cementitious2
from fesolver.constraints import build_T
from fesolver.meshgen import box_mesh

pytestmark = pytest.mark.skipif(not fs.FAST, reason="the reference path is set (FE_STRUCT or FE_KERNELS = reference)")


def _beam():
    return box_mesh(200.0, 40.0, 20.0, 20.0)


def _law():
    return Cementitious2(E=30000.0, nu=0.2, ft=3.0, fc=-40.0, Gf=0.1, wd=-0.5, fc0=-30.0, eps_cp=-0.002, fc_red=None, crush_kills_tension=False, band="volume")


def _rovings(X, tets):
    """Two layers of bars along x, one inclined, cut into 10 mm pieces: some pieces end in two elements."""
    bars = [((5.0, y, 5.0), (195.0, y, 5.0), 1.8, "warp") for y in (8.0, 20.0, 32.0)] + [((5.0, 6.0, 4.0), (195.0, 34.0, 16.0), 0.7, "weft")]
    return nl.Reinforcement(X, tets, bars, E_r=110000.0, f_y=1500.0, eps_y=1500.0 / 110000.0, step=10.0)


def _tied(X, n):
    """Constraints with weights: the left face fixed, the right face imposed in z, and two ties on the top face as a bonded
    interface gives them (a slave on two masters with the weights 0.5, a slave equal to its master)."""
    left = np.flatnonzero(np.abs(X[:, 0]) < 1e-9); right = np.flatnonzero(np.abs(X[:, 0] - 200.0) < 1e-9)
    rows = {3 * int(p) + c: {} for p in left for c in range(3)}
    values = {}
    for p in right:
        rows[3 * int(p) + 2] = {}; values[3 * int(p) + 2] = -0.4
    a, b, c = (int(p) for p in np.flatnonzero((X[:, 2] > 20.0 - 1e-9) & (X[:, 0] > 20.0) & (X[:, 0] < 180.0))[:3])
    rows[3 * a + 2] = {3 * b + 2: 0.5, 3 * c + 2: 0.5}
    rows[3 * a] = {3 * b: 1.0}
    return build_T(n, rows, values)


def test_blocks_equal_sparse_matrices():
    """The blocks, their product with a vector and the factorisation of T^T K T against the matrices summed and reduced by scipy."""
    X, tets = _beam(); n = 3 * len(X)
    mat = _law(); reinf = _rovings(X, tets)
    B, V, W = nl._gp_B(X, tets, 4); Lt = nl.element_bands(X, tets)
    rng = np.random.default_rng(0)
    u = 1e-3 * rng.standard_normal(n)
    _, K, _ = nl.internal_and_tangent(X, tets, u, mat, Lt, B, V, W=W, want_K=True)
    _, Ke, _ = nl.internal_and_tangent(X, tets, u, mat, Lt, B, V, W=W, want_K="elements")
    k = reinf.stiff(u)
    Kc = sp.random(n, n, density=2e-4, random_state=1); Kc = (Kc @ Kc.T).tocsr()            # a constant symmetric member
    Kall = (K + reinf.tangent(u) + Kc).tocsr()
    T, keep, slaves, Wf, g = _tied(X, n)
    assert any(len(T[r].indices) > 1 for r in range(n))                                      # a row with two masters is there
    Ke0 = nl.internal_and_tangent(X, tets, np.zeros(n), mat, Lt, B, V, W=W, want_K="elements")[1]
    K0 = (nl.internal_and_tangent(X, tets, np.zeros(n), mat, Lt, B, V, W=W, want_K=True)[1] + reinf.tangent(u, elastic=True) + Kc).tocsr()
    for kw in (dict(T=T), dict(free=keep)):
        op = fs.Structure(n, tets, rank1=[(reinf.nodes, reinf.v)], const=[Kc], **kw)
        D = op.blocks(Ke, [k]) + op.Dconst                                                   # a cracked state
        x = rng.standard_normal(n)
        assert np.allclose(op.matvec(D, x), Kall @ x, rtol=1e-10, atol=1e-10 * abs(Kall @ x).max())
        assert abs(op.full(D) - Kall).max() < 1e-9 * abs(Kall).max()
        D0 = op.blocks(Ke0, [reinf.stiff(u, True)]) + op.Dconst                              # the elastic state: positive definite
        first = op.analyse(D0)
        Tm = op.T
        b = rng.standard_normal(op.nr)
        ref = spla.spsolve((Tm.T @ K0 @ Tm).tocsc(), b)
        assert np.allclose(first.solve(b), ref, rtol=1e-7, atol=1e-9 * abs(ref).max())
        assert np.allclose(op.factor(D0).solve(b), ref, rtol=1e-7, atol=1e-9 * abs(ref).max())
        red = sp.triu((Tm.T @ Kall @ Tm).tocsc()[op.perm][:, op.perm])
        assert abs(op._reduced(D) - red).max() < 1e-9 * abs(red).max()


@pytest.mark.parametrize("constrained", [False, True])
def test_solve_fast_equals_reference(monkeypatch, constrained):
    """nonlinear.solve through the blocks and through the sparse matrices: the same iterations, the same forces."""
    X, tets = _beam(); n = 3 * len(X)
    out = {}
    for fast in (False, True):
        monkeypatch.setattr(fs, "FAST", fast); monkeypatch.setattr(fs, "MIN_DOFS", 0)
        reinf = _rovings(X, tets)
        kw = dict(reinf=reinf, n_steps=5, max_iter=25, tol=1e-3, implicit=True, update_tangent=True, log=lambda s: None)
        if constrained:
            T, keep, slaves, Wf, g = _tied(X, n)
            rd = np.flatnonzero(np.abs(g) > 0)
            out[fast] = nl.solve(X, tets, _law(), {}, constraint=dict(T=T, g=g), reaction_fn=lambda f, lam: float(f[rd].sum()), **kw)
        else:
            left = np.flatnonzero(np.abs(X[:, 0]) < 1e-9); right = np.flatnonzero(np.abs(X[:, 0] - 200.0) < 1e-9)
            fixed = {3 * int(p) + c: 0.0 for p in left for c in range(3)}; pres = {3 * int(p) + 2: -0.4 for p in right}
            out[fast] = nl.solve(X, tets, _law(), fixed, prescribed=pres, reaction_dofs=np.array(sorted(pres)), **kw)
    a, b = out[False], out[True]
    assert max(a["state"]["kt"].max(), b["state"]["kt"].max()) > 0                           # the beam cracked
    assert a["hist"]["iters"] == b["hist"]["iters"]
    assert np.allclose(a["hist"]["reaction"], b["hist"]["reaction"], rtol=1e-8, atol=1e-8)
    assert np.allclose(a["u"], b["u"], rtol=1e-7, atol=1e-10)


@pytest.mark.parametrize("fast", [False, True])
def test_unilateral_springs_close_and_open(monkeypatch, fast):
    """A cantilever with one-sided springs under its free end: pushed down it rests on them (the overlap is the force over
    the stiffness), pulled up they open and it is the free cantilever."""
    monkeypatch.setattr(fs, "FAST", fast); monkeypatch.setattr(fs, "MIN_DOFS", 0)
    X, tets = _beam(); n = 3 * len(X)
    elastic = Cementitious2(E=30000.0, nu=0.2, ft=1e4, fc=-1e5, Gf=1e3, wd=-1.0, fc0=-5e4, eps_cp=-0.01, fc_red=None, crush_kills_tension=False, band="volume")
    left = np.flatnonzero(np.abs(X[:, 0]) < 1e-9)
    fixed = {3 * int(p) + c: 0.0 for p in left for c in range(3)}
    foot = np.flatnonzero((np.abs(X[:, 0] - 200.0) < 1e-9) & (np.abs(X[:, 2]) < 1e-9))        # the bottom edge of the free end
    v = np.zeros((len(foot), 1, 3)); v[:, 0, 2] = -1.0                                         # overlap = -u_z: the ground under the node
    kappa = 1e6
    top = np.flatnonzero(np.abs(X[:, 2] - 20.0) < 1e-9)

    def run(sign, springs):
        fext = np.zeros(n); fext[3 * top + 2] = sign * 200.0 / len(top)
        sg = nl.Unilateral(n, foot[:, None], v, np.full(len(foot), kappa))
        r = nl.solve(X, tets, elastic, fixed, fext=fext, n_steps=1, max_iter=30, tol=1e-9, implicit=True, update_tangent=True, log=lambda s: None,
                     extra=dict(n=0, K=None, springs=[sg]) if springs else None)
        return r, sg

    down, sg = run(-1.0, True)
    lam = sg.force(down["u"])
    assert lam.sum() > 20.0 and np.all(sg.overlap(down["u"]) < 1e-3)                           # it bears, the overlap is lambda / kappa
    assert np.allclose(lam[lam > 0], kappa * sg.overlap(down["u"])[lam > 0])
    free_down, _ = run(-1.0, False)
    assert abs(down["u"][3 * foot + 2]).max() < 0.05 * abs(free_down["u"][3 * foot + 2]).max()
    up, sg = run(+1.0, True)
    free_up, _ = run(+1.0, False)
    assert sg.force(up["u"]).sum() == 0.0
    assert np.allclose(up["u"], free_up["u"], rtol=1e-6, atol=1e-9)


def test_bolted_unit_elastic_equals_linear_run(tmp_path, monkeypatch):
    """The bolted unit TMSEB with a law that never cracks and rovings of no area: the force of the nonlinear run, with its
    one-sided springs, against the linear run with its active set. The springs leave an overlap, so the unit is softer by
    their compliance, 2.6 % in the force at the stiffness 10 E/h."""
    from fesolver import nlrun
    from fesolver.run import run_case
    root = Path(__file__).resolve().parents[1] / "cases"
    c = json.load(open(root / "TMSE_1x1_displacement.json"))
    d = next(e for e in c["loads"] if e["type"] == "displacement")
    # WB1.0 since 27 Nov 2026 (the default module is curved, its tilted walls do not sweep): the deflection on the 12 top facets
    # of the centre module (n_z > 0.9) found by their normal
    from fesolver.geometry import assembly_solids, build_module, resolve_instructions
    from fesolver.presets import WB10
    c["parameters"] = dict(WB10)
    s0 = assembly_solids(build_module(WB10), "TMSEB", resolve_instructions("unit"))[0]
    d = dict(d, facets=[[0, int(fi)] for fi, n in enumerate(s0["normals"]) if n[2] > 0.9])        # the 12 top facets
    c.update(kind="TMSEB", tie="contact", name="bolted_lin", mesh_size=45.0, self_weight=False, supports=json.load(open(root / "TMSEB_1x1_plan_load.json"))["supports"],
             loads=[dict(d, u=[0, 0, -0.05], scale="none", with_self_weight=False)],
             material=dict(E_c=33500.0, nu_c=0.2, rho_c=2.4e-6, f_ct=2.3, include=False, n_layers=1, l_x=12.7, l_y=12.7, E_b=210000.0, nu_b=0.3, f_yb=640.0))
    r = run_case(c, tmp_path, verbose=False, write_html=False)
    lin = {s["name"]: s["value"] for s in r.cases[-1].scalars}
    elastic = Cementitious2(E=33500.0, nu=0.2, ft=1e4, fc=-1e5, Gf=1e3, wd=-1.0, fc0=-5e4, eps_cp=-0.01, fc_red=None, crush_kills_tension=False, band="volume")
    monkeypatch.setattr(nlrun, "laws_of", lambda an, X, tets, tick=None: (elastic, 0.007))
    c = dict(c, name="bolted_nl", analysis=dict(law="c2", E=33500.0, nu=0.2, f_t=1e4, f_c=1e5, G_F=1e3, E_r=1e5, f_ru=1e6, A_warp=1e-9, A_weft=1e-9, n_steps=1, tol=1e-4, penalty=10.0))
    nlrun.run_nl(c, tmp_path, verbose=False)
    m = json.loads((tmp_path / "bolted_nl_nl_meta.json").read_text())
    cv = m["curve"]
    assert cv["resid"][-1] < 1e-4
    assert 0.95 * lin["F"] < cv["F"][-1] / 1e3 < lin["F"]                                      # softer, by under 5 %
    assert 0.0 < cv["overlap"][-1] < 2e-3                                                      # mm, of 0.05 mm imposed
    assert cv["N_b"][-1] / 1e3 == pytest.approx(lin["N_b,max"], rel=0.1) and cv["V_b"][-1] / 1e3 == pytest.approx(lin["V_b,max"], rel=0.15)
    assert len(m["bolts"]) == 16 and (tmp_path / "bolted_nl_explorer.html").exists()
    J = json.loads((tmp_path / "bolted_nl_nl_joints.json").read_text())
    assert len(J["bolts"][0]) == 16 and J["contact"][0]["closed"] > 0 and J["contact"][0]["open"] > 0


def test_blocks_of_a_large_assembly():
    """Above 46 340 nodes the key of a node pair does not fit 32 bits (the bolted unit at 30 mm has 51 539 with its fastening points)."""
    nn = 60000; n = 3 * nn
    conn = np.array([[0, 1, 2, 3], [nn - 4, nn - 3, nn - 2, nn - 1]])
    i = np.array([n - 1, n - 2, n - 1, 5], dtype=np.int32); j = np.array([n - 1, n - 1, n - 2, 5], dtype=np.int32)
    Kc = sp.coo_matrix((np.array([4.0, 1.5, 1.5, 2.0]), (i, j)), shape=(n, n))
    op = fs.Structure(n, conn, const=[Kc], free=np.arange(n))
    x = np.random.default_rng(3).standard_normal(n)
    assert np.allclose(op.matvec(op.Dconst, x), Kc @ x)
