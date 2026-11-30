"""FE_LINSOLVE=cudss and the GPU solvers of fesolver/gpu_linsolve.py against the CPU paths (CHOLMOD / SuperLU, krylov.SAPrecond).
Run on a machine with an NVIDIA GPU and cupy + nvmath-python (a CUDA environment on the cluster); skipped elsewhere."""
import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

cp = pytest.importorskip("cupy")
pytest.importorskip("nvmath")
try:
    if cp.cuda.runtime.getDeviceCount() < 1:
        pytest.skip("no CUDA device", allow_module_level=True)
except Exception:                                   # pragma: no cover
    pytest.skip("no CUDA device", allow_module_level=True)

from fesolver import fe_struct as fs
from fesolver import gpu_linsolve as gls
from fesolver import krylov as kry
from fesolver import nonlinear as nl

from test_fe_struct import _beam, _law, _rovings, _tied
from test_krylov import _clean_env, _elastic


def _elastic_system():
    """The elastic matrix of the beam of test_krylov, fixed at one end, and a random load."""
    X, tets = _beam(); n = 3 * len(X)
    B, V, W = nl._gp_B(X, tets, 4); Lt = nl.element_bands(X, tets)
    _, K, _ = nl.internal_and_tangent(X, tets, np.zeros(n), _elastic(), Lt, B, V, W=W, want_K=True)
    left = np.flatnonzero(np.abs(X[:, 0]) < 1e-9)
    free = np.setdiff1d(np.arange(n), (3 * left[:, None] + np.arange(3)).ravel())
    A = sp.csr_matrix(K[free][:, free]); A.sort_indices()
    b = np.random.default_rng(0).standard_normal(len(free))
    return X, tets, n, free, A, b


@pytest.mark.parametrize("prec", ["fp64", "fp32"])
def test_cudss_equals_the_cpu_solve(prec):
    """cuDSS on the lower triangle: the solution of SuperLU to 1e-10 (fp64) and, by refinement around the single factor, to
    1e-10 as well (fp32); a second factorisation with new values on the same pattern solves the new matrix."""
    _, _, _, _, A, b = _elastic_system()
    ref = spla.spsolve(A.tocsc(), b)
    c = gls.Cudss(prec).factor(gls.lower_csr(A), A)
    x = c.solve(b)
    assert np.linalg.norm(x - ref) < 1e-10 * np.linalg.norm(ref)
    if prec == "fp32":
        assert c.refine_steps >= 2                   # the single factor alone is not that accurate
    A2 = A.copy(); A2.setdiag(1.5 * A.diagonal())    # same pattern (stored zeros kept), new values: refactorisation only
    c.factor(gls.lower_csr(A2), A2)
    assert c.times["analysis"] == 0.0
    assert np.linalg.norm(c.solve(b) - spla.spsolve(A2.tocsc(), b)) < 1e-10 * np.linalg.norm(ref)
    c.free()


def test_tangents_reuse_the_analysis_and_handle_stale_factors():
    """CudssTangents: one analysis for the pattern, a stale handle factorises its own values again, a new pattern a new analysis."""
    _, _, _, _, A, b = _elastic_system()
    A2 = A.copy(); A2.setdiag(1.5 * A.diagonal())
    g = gls.CudssTangents("fp64")
    h1 = g.factor_full(A); h2 = g.factor_full(A2)
    assert np.linalg.norm(h2.solve(b) - spla.spsolve(A2.tocsc(), b)) < 1e-9 * np.linalg.norm(b)
    assert np.linalg.norm(h1.solve(b) - spla.spsolve(A.tocsc(), b)) < 1e-9 * np.linalg.norm(spla.spsolve(A.tocsc(), b))
    assert g.stats["refactors_stale"] == 1 and g.stats["new_patterns"] == 0
    A3 = sp.csr_matrix(A[:-3, :-3])
    g.factor_full(A3)
    assert g.stats["new_patterns"] == 1
    g.cur.free()


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_gpu_multigrid_pcg(dtype):
    """The SA hierarchy of krylov.SAPrecond on the GPU with Chebyshev smoothing: CG to 1e-8 gives the direct solution, in a few dozen
    iterations, also with the hierarchy in single precision (G3)."""
    X, tets, n, free, A, b = _elastic_system()
    Br = kry.rigid_modes(X, n, n)[free]; body = kry.bodies(tets, len(X), n)[free]
    P = gls.GpuSA(kry.SAPrecond(A, Br, body).ml, dtype=dtype)
    x, its, rel = gls.pcg(gls._csr_gpu(A), cp.asarray(b), P, 1e-8, 300)
    ref = spla.spsolve(A.tocsc(), b)
    assert rel <= 1e-8 and its < 100
    assert np.linalg.norm(cp.asnumpy(x) - ref) < 1e-5 * np.linalg.norm(ref)


@pytest.mark.parametrize("fast,prec", [(False, "fp64"), (True, "fp64"), (True, "fp32")])
def test_cudss_run_equals_direct_on_the_cracking_beam(monkeypatch, fast, prec):
    """The reinforced beam that cracks: FE_LINSOLVE=cudss gives the forces of every step of the direct run to rounding (fp64) or
    within the Newton tolerance (fp32 + refinement), on the compiled structure and on the sparse matrices."""
    _clean_env(monkeypatch)
    monkeypatch.setenv("FE_LINSOLVE_PREC", prec)
    monkeypatch.setattr(fs, "FAST", fast and fs.FAST); monkeypatch.setattr(fs, "MIN_DOFS", 0)
    X, tets = _beam(); n = 3 * len(X)
    tol = 1e-3
    out = {}
    for mode in ("direct", "cudss"):
        T, keep, slaves, Wf, g = _tied(X, n); rd = np.flatnonzero(np.abs(g) > 0)
        out[mode] = nl.solve(X, tets, _law(), {}, constraint=dict(T=T, g=g), reaction_fn=lambda f, lam: float(f[rd].sum()),
                             reinf=_rovings(X, tets), n_steps=4, max_iter=40, tol=tol, implicit=True, update_tangent=True, log=lambda s: None,
                             linsolve=mode)
    a, b = out["direct"], out["cudss"]
    assert b["state"]["kt"].max() > 0
    Fa, Fb = np.array(a["hist"]["reaction"]), np.array(b["hist"]["reaction"])
    lim = 1e-8 if prec == "fp64" else 5 * tol
    assert np.all(np.abs(Fb - Fa) <= lim * np.abs(Fa).max())
    s = b["hist"]["linsolve"]
    assert s["mode"] == "cudss" and s["factors"] >= 4 and s["solves"] >= s["factors"]
    if prec == "fp32":                                   # every solve either refined to REFINE_TOL or redone in fp64 (counted)
        assert s["refine_failed"] == s["fp64_fallbacks"]
    assert "linsolve" not in a["hist"]


@pytest.mark.parametrize("kind", ["sa", "factor"])
def test_gpu_krylov_run_equals_direct_on_the_cracking_beam(monkeypatch, kind):
    """FE_LINSOLVE=gpu-krylov with the SA hierarchy or a kept cuDSS factor as preconditioner: the forces of every step within the
    Newton tolerance of the direct run, no fallback, the preconditioner reused (fewer builds than solves)."""
    _clean_env(monkeypatch)
    monkeypatch.setenv("FE_KRYLOV_PREC_KIND", kind)
    monkeypatch.setattr(fs, "MIN_DOFS", 0)
    X, tets = _beam(); n = 3 * len(X)
    tol = 1e-3
    out = {}
    for mode in ("direct", "gpu-krylov"):
        T, keep, slaves, Wf, g = _tied(X, n); rd = np.flatnonzero(np.abs(g) > 0)
        out[mode] = nl.solve(X, tets, _law(), {}, constraint=dict(T=T, g=g), reaction_fn=lambda f, lam: float(f[rd].sum()),
                             reinf=_rovings(X, tets), n_steps=4, max_iter=40, tol=tol, implicit=True, update_tangent=True, log=lambda s: None,
                             linsolve=mode)
    a, b = out["direct"], out["gpu-krylov"]
    Fa, Fb = np.array(a["hist"]["reaction"]), np.array(b["hist"]["reaction"])
    assert np.all(np.abs(Fb - Fa) <= 5 * tol * np.abs(Fa).max())
    s = b["hist"]["linsolve"]
    assert s["fallbacks"] == 0 and s["solves"] > s["builds"]
