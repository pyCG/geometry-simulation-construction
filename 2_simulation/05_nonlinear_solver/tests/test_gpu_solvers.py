"""fesolver/gpu_solvers.py on the host (NumPy; CHOLMOD stands in for cuDSS): every solver family against a direct solve on an
elastic block (Hex8, clamped at x = 0, distorted interior), a kept preconditioner on a second, stiffer tangent, the rules of the
combinations that do not exist, and the full upper-triangle -> CSR gather."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "06_gpu_numerical_algorithms" / "gpufem" / "src"))

from fesolver import gpu_solvers as gs  # noqa: E402
from fesolver import krylov as kry  # noqa: E402

gpufem = pytest.importorskip("gpufem")
pytest.importorskip("sksparse")
pytest.importorskip("pyamg")


def _block(n=6, stiff=1.0):
    mesh = gpufem.perturb_interior(gpufem.box_mesh(2.0, 1.0, 1.0, 2 * n, n, n), 0.2)
    K = gpufem.assemble_stiffness(mesh, gpufem.isotropic_elasticity(1000.0 * stiff, 0.3))
    X = mesh.nodes
    fixed = gpufem.node_dofs(np.flatnonzero(X[:, 0] < 1e-9))
    free = np.setdiff1d(np.arange(K.shape[0]), fixed)
    A = sp.csr_matrix(K[free][:, free])
    A = ((A + A.T) * 0.5).tocsr()                               # the tangents of the solver are symmetric to the last bit
    near = kry.rigid_modes(X, K.shape[0], K.shape[0])[free]
    body = np.zeros(len(free), dtype=np.int64)
    b = np.random.default_rng(3).random(len(free)) - 0.5
    return A, near, body, b


def _cfg(solver, prec, op="assembled", precision="fp64", **kw):
    s = dict(solver=solver, prec=prec, op=op, precision=precision, rtol=1e-8, maxiter=2000, refactor_its=40, s=4, restart=50,
             parts=4, cheb_degree=4)
    s.update(kw)
    return s


def _ops(A):
    return (lambda: A), (lambda v: A @ v), A.diagonal()


CASES = [("direct", "none", "mixed")]
for _solver in gs.KRYLOV:
    for _prec in gs.PRECS:
        for _precision in gs.PRECISIONS:
            CASES.append((_solver, _prec, _precision))
CASES += [("dd", "none", "fp64"), ("dd", "none", "mixed")]


@pytest.mark.parametrize("solver,prec,precision", CASES)
def test_every_family_matches_the_direct_solve(solver, prec, precision):
    if (solver, prec, precision) == ("pipelined", "amg", "mixed"):
        pytest.xfail("pipelined CG breaks down with a single-precision V-cycle unless the residual is replaced every 5 iterations")
    A, near, body, b = _block()
    xref = spla.spsolve(A.tocsc(), b)
    ds = gs.DeviceSolvers(_cfg(solver, prec, precision=precision), np, near, body, log=lambda *a: None)
    A_host, A_op, diag = _ops(A)
    x = ds.handle(A_host, A_op, diag).solve(b)
    assert np.abs(x - xref).max() <= 1e-5 * np.abs(xref).max()
    assert ds.stats["solves"] == 1


@pytest.mark.parametrize("solver", gs.KRYLOV)
def test_a_kept_factor_preconditions_a_later_tangent(solver):
    A, near, body, b = _block()
    A2 = (A + sp.diags(0.3 * A.diagonal())).tocsr()            # a later, different tangent of the same pattern
    ds = gs.DeviceSolvers(_cfg(solver, "factor", refactor_its=1000), np, near, body, log=lambda *a: None)
    ds.handle(*_ops(A)).solve(b)
    x2 = ds.handle(*_ops(A2)).solve(b)                          # with the factor of A
    xref = spla.spsolve(A2.tocsc(), b)
    assert np.abs(x2 - xref).max() <= 1e-5 * np.abs(xref).max()
    assert ds.stats["builds"] == 1                              # kept, not built again
    assert ds.history[-1][2] > 1                                 # the stale factor needs iterations now


def test_a_stale_factor_is_built_again_past_the_limit():
    A, near, body, b = _block()
    A2 = (A + sp.diags(3.0 * A.diagonal())).tocsr()
    ds = gs.DeviceSolvers(_cfg("pcg", "factor", refactor_its=2), np, near, body, log=lambda *a: None)
    ds.handle(*_ops(A)).solve(b)
    ds.handle(*_ops(A2)).solve(b)
    assert ds.stats["builds"] == 2


def test_a_solve_that_cannot_converge_raises():
    A, near, body, b = _block()
    ds = gs.DeviceSolvers(_cfg("pcg", "jacobi", maxiter=3), np, near, body, log=lambda *a: None)
    with pytest.raises(gs.LinearSolveFailed):
        ds.handle(*_ops(A)).solve(b)


def test_the_combinations_that_do_not_exist():
    assert gs.not_applicable("direct", "none", "mf", "fp64") is not None
    assert gs.not_applicable("direct", "factor", "assembled", "fp64") is not None
    assert gs.not_applicable("dd", "amg", "assembled", "fp64") is not None
    assert gs.not_applicable("pcg", "amg", "mf", "mixed") is None              # a hybrid: built from the assembled tangent
    assert gs.not_applicable("gmres", "chebyshev", "mf", "fp64") is None
    assert gs.not_applicable("direct", "none", "assembled", "mixed") is None


def test_settings_default_is_the_direct_solve():
    for k in list(os.environ):
        if k.startswith("FE_DEVICE_"):
            os.environ.pop(k)
    s = gs.settings()
    assert s["solver"] == "direct" and s["prec"] == "none" and s["op"] == "assembled" and s["precision"] == "fp64"


def test_the_gather_gives_the_full_symmetric_matrix():
    A, _, _, _ = _block(3)
    U = sp.triu(A, format="csc")
    U.sort_indices()
    rp = gs.ReducedPattern(U.indptr, U.indices, A.shape[0], np)
    F, d = rp.matrix(U.data)
    assert abs(F - A).max() == 0.0
    assert np.array_equal(d, A.diagonal())


def test_pipelined_with_a_single_v_cycle_needs_frequent_replacement():
    A, near, body, b = _block()
    xref = spla.spsolve(A.tocsc(), b)
    M = gs.AMGPrec(A, near, body, np, True)
    x, its, status, _ = gs.pipelined_pcg(lambda v: A @ v, b, M, 1e-8, 2000, np, replace=5)
    assert status == "ok" and np.abs(x - xref).max() <= 1e-7 * np.abs(xref).max()


def test_the_gather_returns_the_natural_order():
    A, _, _, _ = _block(3)
    n = A.shape[0]
    perm = np.random.default_rng(5).permutation(n)
    Ap = A[perm][:, perm]                                   # the matrix in the order of a factorisation
    U = sp.triu(Ap, format="csc")
    U.sort_indices()
    rp = gs.ReducedPattern(U.indptr, U.indices, n, np, perm)
    F, d = rp.matrix(U.data)
    assert abs(F - A).max() == 0.0
    assert np.array_equal(d, A.diagonal())
