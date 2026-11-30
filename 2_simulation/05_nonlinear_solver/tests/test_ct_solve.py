"""The fast solves of the consistent tangent (user, 29 Nov 2026: "yes" to the speed-up): the METIS-ordered LU and GMRES on the
secant factor give the solution of the non-symmetric system that SuperLU with its own ordering gives."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from fesolver import hex27
from fesolver import nonlinear as nl


def _system():
    nx = ny = 4
    X = np.linspace(0, 38.1 * nx, 2 * nx + 1); Y = np.linspace(0, 38.1 * ny, 2 * ny + 1); Z = np.linspace(0, 15, 3)
    gx, gy, gz = np.meshgrid(X, Y, Z, indexing="ij"); nodes = np.c_[gx.ravel(), gy.ravel(), gz.ravel()]
    idx = np.arange(len(nodes)).reshape(2 * nx + 1, 2 * ny + 1, 3)
    hexes = np.array([[idx[2 * i + a, 2 * j + b, c] for a, b, c in hex27._NAT_IDX] for i in range(nx) for j in range(ny)])
    K = hex27.stiffness(nodes, hexes, 24000.0, 0.2).tocsc()
    fix = np.r_[3 * idx[0].ravel(), 3 * idx[0].ravel() + 1, 3 * idx[0].ravel() + 2]
    free = np.setdiff1d(np.arange(K.shape[0]), fix); K = K[free][:, free].tocsc()
    rng = np.random.default_rng(1); A = sp.triu(K, 1).tocsc(); A.data = rng.standard_normal(A.nnz) * np.abs(A.data).mean() * 1e-2
    return K, (K + A - A.T).tocsc(), rng.standard_normal(K.shape[0])


def test_metis_lu_equals_superlu():
    _, Kn, b = _system()
    x0 = spla.splu(Kn).solve(b)
    x1 = nl._factor(Kn, sym=False, order="metis").solve(b)
    assert np.linalg.norm(x1 - x0) <= 1e-9 * np.linalg.norm(x0)


def test_gmres_on_the_secant_factor():
    K, Kn, b = _system()
    F = nl._factor(K)                                       # CHOLMOD of the symmetric matrix: the preconditioner
    x, its, ok = nl._ct_gmres(Kn.tocsr(), b, F.solve, 1e-10, 300)
    assert ok and its < 300
    assert np.linalg.norm(Kn @ x - b) <= 1e-9 * np.linalg.norm(b)


def test_default_factor_unchanged():
    _, Kn, b = _system()
    f = nl._factor(Kn, sym=False)
    assert f._p is None and f._kind == "superlu"
