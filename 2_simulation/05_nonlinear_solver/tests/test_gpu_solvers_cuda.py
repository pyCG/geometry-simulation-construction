"""The CuPy branch of fesolver/gpu_solvers.py and fesolver/gpu_mf.py on a CUDA device (skipped without one): cuDSS as the kept
factor, the smoothed-aggregation V-cycle of gpu_linsolve.GpuSA, Jacobi and Chebyshev, the upper-triangle gather on the device, and
the matrix-free product with Warp <-> CuPy through DLPack, each against the host result."""
import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

cp = pytest.importorskip("cupy")
try:
    cp.cuda.runtime.getDeviceCount()
except Exception:                                   # pragma: no cover
    pytest.skip("no CUDA device", allow_module_level=True)

from fesolver import gpu_solvers as gs  # noqa: E402
from tests.test_gpu_solvers import _block, _cfg  # noqa: E402


@pytest.mark.parametrize("prec", ["factor", "amg", "jacobi", "chebyshev"])
@pytest.mark.parametrize("precision", ["fp64", "mixed"])
def test_pcg_on_the_device(prec, precision):
    A, near, body, b = _block()
    xref = spla.spsolve(A.tocsc(), b)
    from fesolver import gpu_linsolve as gls
    Ag = gls._csr_gpu(A)
    ds = gs.DeviceSolvers(_cfg("pcg", prec, precision=precision), cp, near, body, log=lambda *a: None)
    x = ds.handle(lambda: A, lambda v: Ag @ v, cp.asarray(A.diagonal())).solve(b)
    assert np.abs(x - xref).max() <= 1e-5 * np.abs(xref).max()


def test_direct_mixed_on_the_device():
    A, near, body, b = _block()
    xref = spla.spsolve(A.tocsc(), b)
    from fesolver import gpu_linsolve as gls
    Ag = gls._csr_gpu(A)
    ds = gs.DeviceSolvers(_cfg("direct", "none", precision="mixed"), cp, near, body, log=lambda *a: None)
    x = ds.handle(lambda: A, lambda v: Ag @ v, None).solve(b)
    assert np.abs(x - xref).max() <= 1e-6 * np.abs(xref).max()


def test_the_gather_on_the_device():
    A, _, _, _ = _block(3)
    U = sp.triu(A, format="csc")
    U.sort_indices()
    rp = gs.ReducedPattern(U.indptr, U.indices, A.shape[0], cp)
    F, d = rp.matrix(cp.asarray(U.data))
    assert abs(F.get() - A).max() == 0.0
    assert np.array_equal(d.get(), A.diagonal())


def test_the_matrix_free_product_on_the_device(monkeypatch):
    wp = pytest.importorskip("warp")
    monkeypatch.setenv("FE_WARP_DEVICE", "cuda")
    from fesolver import gpu_mf as gm
    from fesolver import gpu_newton as gn
    from tests.test_gpu_newton import reference_Ke, small_problem
    p = small_problem(2)
    op = p["op"]
    Dfix = 1e-3 * op.blocks(reference_Ke(p))
    path = gn.DevicePath(op, p["B"], p["V"], p["W"], p["tets"], Dfix, [], None, log=lambda s: None)
    aux = op.blocks(None, [np.ones(5)]) + Dfix
    Ke = np.zeros((len(p["tets"]), 30, 30))
    for g in range(len(p["B"])):
        Bg, w = p["B"][g], p["V"] * p["W"][g]
        Ke += w[:, None, None] * np.transpose(Bg, (0, 2, 1)) @ (p["D"][g] @ Bg)
    A_ref = (op.T.T @ sp.csr_matrix(op.full(op.blocks(Ke) + aux)) @ op.T).tocsr()
    mf = gm.MatrixFree(op, path.B, path.wv, path.dofs, path.ngp, path.T, path.dev, cp)
    mf.bind_blocks(path.bA, path.bB)
    mf.set_tangent(wp.array(np.ascontiguousarray(np.stack(p["D"])), dtype=wp.float64, device=path.dev),
                   wp.array(aux.ravel(), dtype=wp.float64, device=path.dev))
    v = p["rng"].standard_normal(A_ref.shape[0])
    y = mf.apply(cp.asarray(v)).get()
    assert np.allclose(y, A_ref @ v, rtol=1e-11, atol=1e-10 * np.abs(A_ref @ v).max())
