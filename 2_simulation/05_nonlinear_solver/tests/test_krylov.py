"""FE_LINSOLVE=krylov (fesolver/krylov.py): inexact Newton-Krylov with smoothed-aggregation multigrid, against the direct
factorisation of every tangent (the default, unchanged)."""
import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from fesolver import fe_struct as fs
from fesolver import krylov as kry
from fesolver import nonlinear as nl
from fesolver.cementitious2 import Cementitious2

from test_fe_struct import _beam, _law, _rovings, _tied

pytest.importorskip("pyamg")


def _clean_env(monkeypatch):
    for k in ("FE_LINSOLVE", "FE_LINSOLVE_STATS", "FE_KRYLOV_ETA_MAX", "FE_KRYLOV_ETA0", "FE_KRYLOV_ETA_PRED", "FE_KRYLOV_MAXIT",
              "FE_KRYLOV_REBUILD_IT", "FE_KRYLOV_INTERFACE", "FE_KRYLOV_DIAG", "FE_KRYLOV_THETA", "FE_KRYLOV_REFRESH"):
        monkeypatch.delenv(k, raising=False)


def _elastic():
    return Cementitious2(E=30000.0, nu=0.2, ft=1e4, fc=-1e5, Gf=1e3, wd=-1.0, fc0=-5e4, eps_cp=-0.01, fc_red=None, crush_kills_tension=False, band="volume")


def test_direct_is_the_default(monkeypatch):
    """Without FE_LINSOLVE the mode is direct and the run carries no Krylov counts; an unknown mode is refused."""
    _clean_env(monkeypatch)
    assert kry.mode() == "direct"
    X, tets = _beam(); n = 3 * len(X)
    left = np.flatnonzero(np.abs(X[:, 0]) < 1e-9); right = np.flatnonzero(np.abs(X[:, 0] - 200.0) < 1e-9)
    fixed = {3 * int(p) + c: 0.0 for p in left for c in range(3)}; pres = {3 * int(p) + 2: -0.05 for p in right}
    r = nl.solve(X, tets, _elastic(), fixed, prescribed=pres, n_steps=1, max_iter=5, tol=1e-6, implicit=True, update_tangent=True, log=lambda s: None)
    assert "linsolve" not in r["hist"]
    monkeypatch.setenv("FE_LINSOLVE", "cg")
    with pytest.raises(ValueError):
        kry.mode()


def test_forcing_terms_eisenstat_walker():
    """Choice 2: eta = gamma (|F_k| / |F_k-1|)^alpha, the safeguard gamma eta_k-1^alpha when above 0.1, the cap eta_max, and
    no oversolving below 0.5 tol / |F|."""
    f = kry.Forcing(eta0=0.5, eta_max=0.9, gamma=0.9, alpha=2.0)
    assert f.update(1.0) == 0.5                                            # the first iteration of an increment
    assert np.isclose(f.update(0.1), max(0.9 * 0.1 ** 2, 0.9 * 0.5 ** 2))  # 0.009, the safeguard 0.225 holds it up
    e = f.update(1e-4)                                                      # 0.9 (1e-3)^2, safeguard 0.9 0.225^2 = 0.0456 < 0.1
    assert np.isclose(e, 0.9 * 1e-6)
    f.start(); f.update(1.0); assert f.update(2.0) == 0.9                  # a growing residual: the cap
    f.start(); f.update(1.0); assert np.isclose(f.update(0.01, target=0.008), 0.4)    # 0.5 * 0.008 / 0.01, above the safeguard 0.225


def test_pcg_and_multigrid_solve_the_elastic_beam():
    """The elastic matrix of the beam, fixed at one end: CG with the multigrid of the rigid-body modes to 1e-8 against the
    direct solve, in a few dozen iterations; the bodies of the mesh are one."""
    X, tets = _beam(); n = 3 * len(X)
    B, V, W = nl._gp_B(X, tets, 4); Lt = nl.element_bands(X, tets)
    _, K, _ = nl.internal_and_tangent(X, tets, np.zeros(n), _elastic(), Lt, B, V, W=W, want_K=True)
    left = np.flatnonzero(np.abs(X[:, 0]) < 1e-9)
    free = np.setdiff1d(np.arange(n), (3 * left[:, None] + np.arange(3)).ravel())
    A = sp.csr_matrix(K[free][:, free]); A.sort_indices()
    b = np.random.default_rng(0).standard_normal(len(free))
    Br = kry.rigid_modes(X, n, n)[free]; body = kry.bodies(tets, len(X), n)[free]
    assert set(body.tolist()) == {0}
    P = kry.SAPrecond(A, Br, body)
    assert len(P.levels) >= 2
    x, its, status = kry.pcg(A, b, P, 1e-8, 200)
    ref = spla.spsolve(A.tocsc(), b)
    assert status == "ok" and its < 60
    assert np.linalg.norm(x - ref) < 1e-5 * np.linalg.norm(ref)
    xg, itg, sg = kry.gmres(A, b, P, 1e-8, 200)                            # GMRES on the same system
    assert sg == "ok" and np.linalg.norm(xg - ref) < 1e-5 * np.linalg.norm(ref)


@pytest.mark.parametrize("fast,constrained", [(False, False), (False, True), (True, True)])
def test_krylov_equals_direct_on_the_cracking_beam(monkeypatch, fast, constrained):
    """The reinforced beam that cracks (test_fe_struct): the forces of every step with Krylov within the Newton tolerance of
    the direct run, no fallback, the preconditioner reused (fewer builds than solves)."""
    _clean_env(monkeypatch)
    monkeypatch.setattr(fs, "FAST", fast and fs.FAST); monkeypatch.setattr(fs, "MIN_DOFS", 0)
    X, tets = _beam(); n = 3 * len(X)
    tol = 1e-3
    out = {}
    for mode in ("direct", "krylov"):
        kw = dict(reinf=_rovings(X, tets), n_steps=4, max_iter=40, tol=tol, implicit=True, update_tangent=True, log=lambda s: None, linsolve=mode)
        if constrained:
            T, keep, slaves, Wf, g = _tied(X, n); rd = np.flatnonzero(np.abs(g) > 0)
            out[mode] = nl.solve(X, tets, _law(), {}, constraint=dict(T=T, g=g), reaction_fn=lambda f, lam: float(f[rd].sum()), **kw)
        else:
            left = np.flatnonzero(np.abs(X[:, 0]) < 1e-9); right = np.flatnonzero(np.abs(X[:, 0] - 200.0) < 1e-9)
            fixed = {3 * int(p) + c: 0.0 for p in left for c in range(3)}; pres = {3 * int(p) + 2: -0.3 for p in right}
            out[mode] = nl.solve(X, tets, _law(), fixed, prescribed=pres, reaction_dofs=np.array(sorted(pres)), **kw)
    a, b = out["direct"], out["krylov"]
    assert b["state"]["kt"].max() > 0                                        # it cracked
    Fa, Fb = np.array(a["hist"]["reaction"]), np.array(b["hist"]["reaction"])
    assert np.all(np.abs(Fb - Fa) <= 5 * tol * np.abs(Fa).max())            # within the Newton tolerance of the direct run
    s = b["hist"]["linsolve"]
    assert s["fallbacks"] == 0 and s["solves"] > 3 * s["builds"]
    assert "linsolve" not in a["hist"]


def _cantilever_on_springs(sign, mode, n_steps=2):
    """The elastic cantilever whose free end rests on one-sided rows (interface elements under its bottom edge)."""
    X, tets = _beam(); n = 3 * len(X)
    left = np.flatnonzero(np.abs(X[:, 0]) < 1e-9)
    fixed = {3 * int(p) + c: 0.0 for p in left for c in range(3)}
    foot = np.flatnonzero((np.abs(X[:, 0] - 200.0) < 1e-9) & (np.abs(X[:, 2]) < 1e-9))
    v = np.zeros((len(foot), 1, 3)); v[:, 0, 2] = -1.0
    top = np.flatnonzero(np.abs(X[:, 2] - 20.0) < 1e-9)
    fext = np.zeros(n); fext[3 * top + 2] = sign * 200.0 / len(top)
    sg = nl.Unilateral(n, foot[:, None], v, np.full(len(foot), 1e6))
    r = nl.solve(X, tets, _elastic(), fixed, fext=fext, n_steps=n_steps, max_iter=30, tol=1e-8, implicit=True, update_tangent=True, log=lambda s: None,
                 extra=dict(n=0, K=None, springs=[sg]), linsolve=mode)
    return r, sg


@pytest.mark.parametrize("fast", [False, True])
def test_rebuild_fires_when_the_interface_opens(monkeypatch, fast):
    """Pulled up, the rows of the interface (closed at rest) open in the first iteration: the preconditioner of the closed
    state is rebuilt for the reason "interface", and the result is the direct one."""
    _clean_env(monkeypatch)
    monkeypatch.setattr(fs, "FAST", fast and fs.FAST); monkeypatch.setattr(fs, "MIN_DOFS", 0)
    d, _ = _cantilever_on_springs(+1.0, "direct")
    k, sg = _cantilever_on_springs(+1.0, "krylov")
    s = k["hist"]["linsolve"]
    assert sg.force(k["u"]).sum() == 0.0                                    # all open
    assert s["reasons"].get("interface", 0) >= 1 and s["builds"] >= 2
    assert np.allclose(k["u"], d["u"], rtol=1e-5, atol=1e-6 * np.abs(d["u"]).max())


def test_rebuild_decision_on_the_interface_status():
    """Linear.operator: the same matrix with 10 % of the rows switched is rebuilt ("interface"), with 1 % switched reused."""
    X, tets = _beam(); n = 3 * len(X)
    B, V, W = nl._gp_B(X, tets, 4); Lt = nl.element_bands(X, tets)
    _, K, _ = nl.internal_and_tangent(X, tets, np.zeros(n), _elastic(), Lt, B, V, W=W, want_K=True)
    free = np.setdiff1d(np.arange(n), np.arange(9 * 30))
    A = sp.csr_matrix(K[free][:, free])
    lin = kry.Linear(kry.rigid_modes(X, n, n)[free], kry.bodies(tets, len(X), n)[free])
    closed = np.ones(200, bool)
    lin.operator(A, True, dict(closed=closed))
    c1 = closed.copy(); c1[:2] = False
    lin.operator(A, True, dict(closed=c1))
    assert lin.stats["builds"] == 1
    c2 = closed.copy(); c2[:20] = False
    lin.operator(A, True, dict(closed=c2))
    assert lin.stats["builds"] == 2 and lin.stats["reasons"] == {"first": 1, "interface": 1}


@pytest.mark.parametrize("fast", [False, True])
def test_fallback_to_the_factorisation(monkeypatch, fast):
    """Krylov held to 2 iterations at a tolerance it cannot reach: every solve falls back to the factorisation of its
    tangent, is counted, after two in a row the next tangents are factorised directly, and the run is the direct run."""
    _clean_env(monkeypatch)
    monkeypatch.setattr(fs, "FAST", fast and fs.FAST); monkeypatch.setattr(fs, "MIN_DOFS", 0)
    monkeypatch.setenv("FE_KRYLOV_MAXIT", "2"); monkeypatch.setenv("FE_KRYLOV_ETA_MAX", "1e-12")
    monkeypatch.setenv("FE_KRYLOV_ETA0", "1e-12"); monkeypatch.setenv("FE_KRYLOV_ETA_PRED", "1e-12")
    d, _ = _cantilever_on_springs(-1.0, "direct", n_steps=1)
    k, _ = _cantilever_on_springs(-1.0, "krylov", n_steps=1)
    s = k["hist"]["linsolve"]
    assert s["fallbacks"] >= 1 and s["fallbacks"] == s["failures"]
    assert s["fallbacks"] < 2 or s["direct_skip"] > 0                       # two in a row: the next tangents go to the factorisation
    assert np.allclose(k["u"], d["u"], rtol=1e-6, atol=1e-9 * np.abs(d["u"]).max())
    assert k["hist"]["iters"] == d["hist"]["iters"]


def test_fp32_preconditioner_gives_the_fp64_result(monkeypatch):
    """FE_LINSOLVE_PREC=fp32 (plan item G3): every level of the multigrid in single precision, the CG in double; the cracking
    beam gives the forces of the direct run within the Newton tolerance, as with the fp64 hierarchy."""
    _clean_env(monkeypatch)
    monkeypatch.setattr(fs, "MIN_DOFS", 0)
    X, tets = _beam(); n = 3 * len(X)
    T, keep, slaves, Wf, g = _tied(X, n); rd = np.flatnonzero(np.abs(g) > 0)
    out = {}
    for prec in ("direct", "fp64", "fp32"):
        monkeypatch.setenv("FE_LINSOLVE_PREC", "fp64" if prec == "direct" else prec)
        out[prec] = nl.solve(X, tets, _law(), {}, reinf=_rovings(X, tets), n_steps=4, max_iter=40, tol=1e-3, implicit=True, update_tangent=True,
                             log=lambda s: None, constraint=dict(T=T, g=g), reaction_fn=lambda f, lam: float(f[rd].sum()),
                             linsolve="direct" if prec == "direct" else "krylov")
    Fa = np.array(out["direct"]["hist"]["reaction"])
    for prec in ("fp64", "fp32"):
        s = out[prec]["hist"]["linsolve"]
        assert s["prec"] == prec and s["fallbacks"] == 0
        assert np.all(np.abs(np.array(out[prec]["hist"]["reaction"]) - Fa) <= 5e-3 * np.abs(Fa).max())
    monkeypatch.setenv("FE_LINSOLVE_PREC", "fp16")
    with pytest.raises(ValueError):
        kry.precision()
