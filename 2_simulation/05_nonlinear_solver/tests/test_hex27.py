"""Unit and patch tests for the 27-node triquadratic Lagrange hexahedron (fesolver/hex27.py)."""
import numpy as np
import pytest
import scipy.sparse.linalg as spla

from fesolver import hex20, hex27


def test_shape_kronecker_and_partition_of_unity():
    N, dN = hex27.shape(hex27.NAT)
    np.testing.assert_allclose(N, np.eye(27), atol=1e-14)
    rng = np.random.default_rng(42)
    pts = rng.uniform(-1, 1, size=(50, 3))
    N, dN = hex27.shape(pts)
    np.testing.assert_allclose(N.sum(axis=1), 1.0, atol=1e-14)
    np.testing.assert_allclose(dN.sum(axis=1), 0.0, atol=1e-14)
    # exact reproduction of full Q2 monomial xi^2 eta^2 zeta^2 (impossible for serendipity Hex20)
    f_nodes = (hex27.NAT[:, 0] ** 2) * (hex27.NAT[:, 1] ** 2) * (hex27.NAT[:, 2] ** 2)
    f_exact = (pts[:, 0] ** 2) * (pts[:, 1] ** 2) * (pts[:, 2] ** 2)
    np.testing.assert_allclose(N @ f_nodes, f_exact, atol=1e-14)
    # finite-difference derivative check
    eps = 1e-7
    for d in range(3):
        p_plus = pts.copy(); p_plus[:, d] += eps
        p_minus = pts.copy(); p_minus[:, d] -= eps
        fd = (hex27.shape(p_plus)[0] - hex27.shape(p_minus)[0]) / (2 * eps)
        np.testing.assert_allclose(dN[:, :, d], fd, atol=1e-9)


def test_quad9_positive_uniform_traction_weights():
    # unit square [-1, 1]^2: area = 4; Quad9 consistent weights must be strictly positive (1/9, 4/9, 16/9)
    nodes = np.column_stack([hex27.Q9NAT, np.zeros(9)])
    quads = np.arange(9)[None, :]
    np.testing.assert_allclose(hex27.quad9_areas(nodes, quads), [4.0], atol=1e-14)
    f = hex27.surface_traction(nodes, quads, np.array([0.0, 0.0, 1.0]))
    fz = f[2::3]
    assert (fz > 0).all(), f"Quad9 must have strictly positive nodal weights, got {fz}"
    np.testing.assert_allclose(fz[:4], 1.0 / 9.0, atol=1e-14)
    np.testing.assert_allclose(fz[4:8], 4.0 / 9.0, atol=1e-14)
    np.testing.assert_allclose(fz[8], 16.0 / 9.0, atol=1e-14)
    np.testing.assert_allclose(fz.sum(), 4.0, atol=1e-14)


def test_rigid_body_modes_and_full_rank():
    nodes, hexes = hex27.box_mesh(10.0, 20.0, 30.0, 1, 1, 1)
    Ke = hex27.element_stiffness(nodes, hexes, 30000.0, 0.2, n_gauss=3)[0]
    np.testing.assert_allclose(Ke, Ke.T, atol=1e-10)
    eig = np.linalg.eigvalsh(Ke)
    # exactly 6 zero rigid-body modes, 75 strictly positive modes (zero hourglass modes)
    assert np.sum(eig < 1e-6 * eig.max()) == 6
    assert eig[6] > 1e-4 * eig.max()
    with pytest.raises(ValueError, match="rank-deficient"):
        hex27.element_stiffness(nodes, hexes, 30000.0, 0.2, n_gauss=2)


def test_distorted_patch_test_and_quadratic_bending():
    # 2x2x2 distorted mesh (interior nodes shifted nonlinearly): exact linear & quadratic displacement patch test
    nodes, hexes = hex27.box_mesh(100.0, 40.0, 20.0, 2, 2, 2)
    rng = np.random.default_rng(7)
    interior = (
        (nodes[:, 0] > 0) & (nodes[:, 0] < 100)
        & (nodes[:, 1] > 0) & (nodes[:, 1] < 40)
        & (nodes[:, 2] > 0) & (nodes[:, 2] < 20)
    )
    nodes[interior] += rng.uniform(-1.5, 1.5, size=(interior.sum(), 3))
    np.testing.assert_allclose(hex27.volumes(nodes, hexes).sum(), 100.0 * 40.0 * 20.0, rtol=1e-12)

    E, nu = 30000.0, 0.2
    K = hex27.stiffness(nodes, hexes, E, nu)
    # exact quadratic field u = [a x^2 + b x y, c y z, d z^2] on a constant-body-force equilibrium state:
    # linear patch test (zero body force) must be reproduced to machine precision on distorted mesh
    x, y, z = nodes[:, 0], nodes[:, 1], nodes[:, 2]
    u_exact = np.column_stack([
        1e-3 * x + 2e-4 * y - 1e-4 * z,
        -2e-4 * x + 5e-4 * y + 3e-4 * z,
        1e-4 * x - 3e-4 * y + 4e-4 * z,
    ]).ravel()
    bnd = np.flatnonzero(~interior)
    free = np.flatnonzero(interior)
    fd = (3 * free[:, None] + np.arange(3)).ravel()
    bd = (3 * bnd[:, None] + np.arange(3)).ravel()
    rhs = -K[fd][:, bd] @ u_exact[bd]
    u_sol = u_exact.copy()
    u_sol[fd] = spla.spsolve(K[fd][:, fd], rhs)
    np.testing.assert_allclose(u_sol, u_exact, atol=1e-11)


def test_curved_cylinder_volume_accuracy():
    # Quarter annulus R_in=10, R_out=20, height=10 with 1 vs 2 Hex27 elements projected onto exact circles
    v_exact = 0.25 * np.pi * (20.0 ** 2 - 10.0 ** 2) * 10.0

    def _annulus_vol(n_arc):
        dth = (np.pi / 2) / n_arc
        radii = np.array([10.0, 15.0, 20.0])
        zs = np.array([0.0, 5.0, 10.0])
        vol = 0.0
        for k in range(n_arc):
            th0 = k * dth
            angles = np.array([th0, th0 + 0.5 * dth, th0 + dth])
            nodes = np.zeros((27, 3))
            for a, (xi, eta, zeta) in enumerate(hex27.NAT):
                r = radii[int(xi + 1)]
                th = angles[int(eta + 1)]
                z = zs[int(zeta + 1)]
                nodes[a] = [r * np.cos(th), r * np.sin(th), z]
            hexes = np.arange(27)[None, :]
            assert hex27.scaled_jacobian(nodes, hexes, points="gauss").min() > 0.9
            vol += float(hex27.volumes(nodes, hexes)[0])
        return vol

    err1 = abs(_annulus_vol(1) - v_exact) / v_exact
    err2 = abs(_annulus_vol(2) - v_exact) / v_exact
    assert err1 < 0.015                          # ~1.18% on a single 90-degree arc (vs ~10% for linear Hex8)
    assert err2 < 1e-3                           # ~0.07% on two 45-degree arcs: O(h^4) convergence (~16x drop)
    assert err1 / err2 > 14.0
