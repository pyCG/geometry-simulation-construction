"""fesolver/gpu_mf.py: the matrix-free reduced product and its diagonal against the assembled reduced tangent T^T K T of
fe_struct, on the synthetic problem of tests/test_gpu_newton.py (non-symmetric point matrices included: the product must use their
symmetric part, as the assembled blocks do). Warp on FE_WARP_DEVICE (the CPU on the Mac)."""
import numpy as np
import pytest
import scipy.sparse as sp

wp = pytest.importorskip("warp")

from fesolver import gpu_mf as gm  # noqa: E402
from fesolver import gpu_newton as gn  # noqa: E402
from tests.test_gpu_newton import reference_Ke, small_problem  # noqa: E402


def _setup(seed, nonsym):
    p = small_problem(seed)
    op = p["op"]
    if nonsym:
        p["D"] = [d + 0.3 * p["rng"].standard_normal(d.shape) for d in p["D"]]
    Dfix = 1e-3 * op.blocks(reference_Ke(p))
    path = gn.DevicePath(op, p["B"], p["V"], p["W"], p["tets"], Dfix, [], None, log=lambda s: None)
    k = p["rng"].uniform(1.0, 2.0, 5)
    aux = op.blocks(None, [k]) + Dfix
    Ke = np.zeros((len(p["tets"]), 30, 30))
    for g in range(len(p["B"])):
        Bg, w = p["B"][g], p["V"] * p["W"][g]
        Ds = 0.5 * (p["D"][g] + np.transpose(p["D"][g], (0, 2, 1)))
        Ke += w[:, None, None] * np.transpose(Bg, (0, 2, 1)) @ (Ds @ Bg)
    K = sp.csr_matrix(op.full(op.blocks(Ke) + aux))
    A_ref = (op.T.T @ K @ op.T).tocsr()
    mf = gm.MatrixFree(op, path.B, path.wv, path.dofs, path.ngp, path.T, path.dev, np)
    mf.bind_blocks(path.bA, path.bB)
    Dpts = wp.array(np.ascontiguousarray(np.stack(p["D"])), dtype=wp.float64, device=path.dev)
    mf.set_tangent(Dpts, wp.array(aux.ravel(), dtype=wp.float64, device=path.dev))
    return p, mf, A_ref


@pytest.mark.parametrize("nonsym", [False, True])
def test_the_matrix_free_product_is_the_assembled_one(nonsym):
    p, mf, A_ref = _setup(2, nonsym)
    v = p["rng"].standard_normal(A_ref.shape[0])
    assert np.allclose(mf.apply(v), A_ref @ v, rtol=1e-11, atol=1e-10 * np.abs(A_ref @ v).max())


def test_the_diagonal_from_the_diagonal_blocks():
    p, mf, A_ref = _setup(3, False)
    assert np.allclose(mf.diagonal(), A_ref.diagonal(), rtol=1e-11, atol=1e-12)
