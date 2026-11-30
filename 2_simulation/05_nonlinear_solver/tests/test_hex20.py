"""Hex20 element (C1, C2 of 15_GPU_FEM/docs/nvidia_workflow.tex): shape functions, rigid-body modes, patch test on
distorted meshes, cantilever bending against Timoshenko, comparison with TET10 on a box."""
import numpy as np
import pytest
import scipy.sparse.linalg as spla

from fesolver import hex20 as hx

E, NU = 30000.0, 0.25


def _distorted_element(seed=0, amp=0.15):
    rng = np.random.default_rng(seed)
    X = hx.NAT * np.array([2.0, 1.5, 1.0]) + amp * rng.uniform(-1, 1, (20, 3))
    return X, np.arange(20)[None, :]


def test_shape_functions_partition_of_unity_and_kronecker():
    N, dN = hx.shape(hx.NAT)
    assert np.allclose(N, np.eye(20), atol=1e-14)
    P = np.random.default_rng(1).uniform(-1, 1, (50, 3))
    N, dN = hx.shape(P)
    assert np.allclose(N.sum(axis=1), 1, atol=1e-14) and np.allclose(dN.sum(axis=1), 0, atol=1e-13)
    h = 1e-6                                                       # derivatives against central differences
    for k in range(3):
        d = np.zeros(3); d[k] = h
        fd = (hx.shape(P + d)[0] - hx.shape(P - d)[0]) / (2 * h)
        assert np.abs(fd - dN[:, :, k]).max() < 1e-8
    q = np.random.default_rng(2).uniform(-1, 1, (20, 2))
    Nq, dNq = hx.quad8_shape(q)
    assert np.allclose(hx.quad8_shape(hx.Q8NAT)[0], np.eye(8), atol=1e-14) and np.allclose(Nq.sum(axis=1), 1)


def test_rigid_body_modes_six_zero_eigenvalues():
    X, T = _distorted_element()
    Ke = hx.element_stiffness(X, T, E, NU)[0]
    assert np.allclose(Ke, Ke.T, atol=1e-9 * np.abs(Ke).max())
    w = np.linalg.eigvalsh(Ke)
    rel = w / w.max()
    assert (np.abs(rel[:6]) < 1e-10).all(), rel[:8]
    assert rel[6] > 1e-6                                           # no spurious zero-energy mode with 3 x 3 x 3 Gauss


def test_volume_and_body_force_of_a_distorted_element():
    X, T = _distorted_element(3)
    V = hx.volumes(X, T)[0]
    f = hx.body_force(X, T, [0.0, 0.0, -2.0]).reshape(-1, 3)
    assert abs(f[:, 2].sum() + 2.0 * V) < 1e-10 * V and np.abs(f[:, :2]).max() < 1e-14
    Xb, Tb = hx.box_mesh(2.0, 3.0, 4.0, 1, 1, 1)
    assert abs(hx.volumes(Xb, Tb).sum() - 24.0) < 1e-12


def _distorted_box(n=3, amp=0.12, seed=4):
    """A 1 x 1 x 1 box meshed with n^3 Hex20 whose interior corner nodes are moved at random; mid-edge nodes moved
    too (curved edges), boundary nodes kept on the faces of the box."""
    X, T = hx.box_mesh(1.0, 1.0, 1.0, n, n, n)
    rng = np.random.default_rng(seed)
    h = 1.0 / n
    inner = np.all((X > 1e-9) & (X < 1 - 1e-9), axis=1)
    X = X.copy()
    X[inner] += amp * h * rng.uniform(-1, 1, (inner.sum(), 3))
    return X, T


def test_patch_test_distorted_mesh_linear_field_exact():
    X, T = _distorted_box()
    assert (hx.scaled_jacobian(X, T, "gauss") > 0).all()
    K = hx.stiffness(X, T, E, NU)
    A = np.array([[1e-3, 2e-4, -3e-4], [5e-4, -2e-3, 1e-4], [-1e-4, 3e-4, 1.5e-3]])
    c = np.array([0.1, -0.2, 0.05])
    u_ex = (X @ A.T + c).ravel()
    bnd = np.any((X < 1e-9) | (X > 1 - 1e-9), axis=1)
    fixed = np.flatnonzero(np.repeat(bnd, 3))
    free = np.setdiff1d(np.arange(3 * len(X)), fixed)
    u = u_ex.copy()
    u[free] = spla.spsolve(K[free][:, free].tocsc(), -K[free][:, fixed] @ u_ex[fixed])
    assert np.abs(u - u_ex).max() < 1e-10 * np.abs(u_ex).max()
    s = hx.gauss_stress(X, T, u, E, NU)                           # constant stress everywhere
    assert np.abs(s - s[0, 0]).max() < 1e-8 * np.abs(s).max()


def _cantilever(nx, ny, nz, L=100.0, b=10.0, h=10.0, P=1.0, nu=0.0):
    X, T = hx.box_mesh(L, b, h, nx, ny, nz)
    K = hx.stiffness(X, T, E, nu)
    end = np.flatnonzero(np.abs(X[:, 0] - L) < 1e-9)
    tip = [q for q in _faces_on(X, T, 0, L)]
    f = hx.surface_traction(X, np.array(tip), [0.0, 0.0, -P / (b * h)])
    fixed = np.flatnonzero(np.repeat(np.abs(X[:, 0]) < 1e-9, 3))
    free = np.setdiff1d(np.arange(3 * len(X)), fixed)
    u = np.zeros(3 * len(X))
    u[free] = spla.spsolve(K[free][:, free].tocsc(), f[free])
    return -u.reshape(-1, 3)[end, 2].mean(), len(free)


def _faces_on(X, T, axis, value):
    for e in T:
        for F in hx.FACES:
            q = e[F]
            if np.all(np.abs(X[q, axis] - value) < 1e-9):
                yield q


def test_cantilever_bending_converges_to_timoshenko():
    L, b, h, P = 100.0, 10.0, 10.0, 1.0
    I, A, G = b * h ** 3 / 12, b * h, E / 2.0
    w_ex = P * L ** 3 / (3 * E * I) + P * L / (5 / 6 * G * A)        # Timoshenko, kappa = 5/6, nu = 0
    errs = []
    for n in (1, 2, 4):
        w, _ = _cantilever(5 * n, n, n, L, b, h, P)
        errs.append(abs(w - w_ex) / w_ex)
    assert errs[-1] < 0.01 and errs[0] < 0.05, errs
    assert errs[1] < errs[0] or errs[1] < 2e-3, errs


def test_hex20_against_tet10_on_a_box():
    """Same cantilever box, same clamp and tip traction: Hex20 (structured) and TET10 (gmsh, mesh.py) agree."""
    pytest.importorskip("gmsh")
    from boxes import box, facet_with_normal
    from fesolver import elements as el
    from fesolver.mesh import mesh_solid
    L, b, h, P = 100.0, 10.0, 10.0, 1.0
    w_hex, _ = _cantilever(20, 4, 4, L, b, h, P, nu=0.2)
    s = box(0, 0.0, L, 0.0, b, 0.0, h)
    nodes, tets, ft, _ = mesh_solid(s, 2.5)
    K = el.stiffness(nodes, tets, E, 0.2)
    f = el.facet_traction(nodes, ft[facet_with_normal(s, [1, 0, 0])], [0.0, 0.0, -P / (b * h)])
    clamp = np.unique(ft[facet_with_normal(s, [-1, 0, 0])])
    fixed = (3 * clamp[:, None] + np.arange(3)).ravel()
    free = np.setdiff1d(np.arange(3 * len(nodes)), fixed)
    u = np.zeros(3 * len(nodes))
    u[free] = spla.spsolve(K[free][:, free].tocsc(), f[free])
    end = np.unique(ft[facet_with_normal(s, [1, 0, 0])])
    w_tet = -u.reshape(-1, 3)[end, 2].mean()
    assert abs(w_hex - w_tet) / w_tet < 0.01, (w_hex, w_tet)


def test_reduced_integration_hex20r():
    """2 x 2 x 2 Gauss (as C3D20R): a single element has 6 spurious zero-energy modes besides the 6 rigid-body modes,
    a clamped mesh of several elements has none; the patch test on distorted straight-edged bricks passes."""
    X, T = _distorted_element()
    w = np.linalg.eigvalsh(hx.element_stiffness(X, T, E, NU, n_gauss=2)[0])
    assert (np.abs(w / w.max()) < 1e-10).sum() == 12
    Xp, Tp = _distorted_box()                                     # straight edges: the mid nodes back on the midpoints
    for k, (a, b) in enumerate(hx.EDGES):                         # (2 x 2 x 2 is exact for the patch test only then; the
        Xp[Tp[:, 8 + k]] = 0.5 * (Xp[Tp[:, a]] + Xp[Tp[:, b]])    # swept elements are straight except at the hole walls)
    K = hx.stiffness(Xp, Tp, E, NU, n_gauss=2)
    A = np.array([[1e-3, 2e-4, -3e-4], [5e-4, -2e-3, 1e-4], [-1e-4, 3e-4, 1.5e-3]])
    u_ex = (Xp @ A.T).ravel()
    bnd = np.any((Xp < 1e-9) | (Xp > 1 - 1e-9), axis=1)
    fixed = np.flatnonzero(np.repeat(bnd, 3))
    free = np.setdiff1d(np.arange(3 * len(Xp)), fixed)
    u = u_ex.copy()
    u[free] = spla.spsolve(K[free][:, free].tocsc(), -K[free][:, fixed] @ u_ex[fixed])
    assert np.abs(u - u_ex).max() < 1e-9 * np.abs(u_ex).max()
    Xc, Tc = hx.box_mesh(100.0, 10.0, 10.0, 10, 2, 2)
    Kc = hx.stiffness(Xc, Tc, E, 0.0, n_gauss=2)
    fixed = np.flatnonzero(np.repeat(np.abs(Xc[:, 0]) < 1e-9, 3))
    free = np.setdiff1d(np.arange(3 * len(Xc)), fixed)
    assert np.linalg.matrix_rank(Kc[free][:, free].toarray()) == len(free)          # no mechanism once assembled and clamped
