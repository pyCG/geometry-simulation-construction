"""M4: the matrix-free Q1/Q2 operator equals the assembled operator; its diagonal equals diag(K)."""
import numpy as np
import pytest

from gpufem import (apply_dirichlet, assemble_stiffness, box_mesh, face_traction, isotropic_elasticity,
                    node_dofs, pcg, perturb_interior)
from gpufem import core
from gpufem.matrixfree import (MatrixFreeElasticity, assemble_q, element_stiffness_q, lagrange_1d, q_mesh,
                               ref_element)

D = isotropic_elasticity(E=30e3, nu=0.2)
BACKENDS = ["numpy"] + (["cpp"] if core.HAVE_CORE else [])


@pytest.fixture(scope="module")
def distorted():
    return perturb_interior(box_mesh(1.0, 2.0, 1.5, 3, 4, 2), amplitude=0.25, seed=1)


def test_lagrange_basis_is_a_partition_of_unity():
    x = np.linspace(-1, 1, 7)
    for p in (1, 2, 3):
        V, dV = lagrange_1d(p, x)
        assert np.allclose(V.sum(axis=1), 1.0) and np.allclose(dV.sum(axis=1), 0.0)
        assert np.allclose(lagrange_1d(p, np.linspace(-1, 1, p + 1))[0], np.eye(p + 1))


def test_q1_assembled_equals_m1(distorted):
    K1 = assemble_stiffness(distorted, D)
    Kq = assemble_q(q_mesh(distorted, 1), D, backend_="numpy")
    assert abs(K1 - Kq).max() < 1e-12 * abs(K1).max()


def test_q2_element_has_six_rigid_modes(distorted):
    qm = q_mesh(distorted, 2)
    Ke = element_stiffness_q(qm, D)[0]
    eig = np.linalg.eigvalsh(Ke)
    assert (np.abs(eig) < 1e-10 * eig.max()).sum() == 6


@pytest.mark.parametrize("p", [1, 2])
@pytest.mark.parametrize("backend", BACKENDS)
def test_matrix_free_equals_assembled(distorted, p, backend):
    qm = q_mesh(distorted, p)
    K = assemble_q(qm, D, backend_="numpy")
    op = MatrixFreeElasticity(qm, D, backend_=backend)
    rng = np.random.default_rng(p)
    for _ in range(3):
        v = rng.standard_normal(qm.n_dofs)
        y = K @ v
        assert np.abs(op @ v - y).max() < 1e-12 * np.abs(y).max()
    assert np.abs(op.diagonal() - K.diagonal()).max() < 1e-12 * K.diagonal().max()


@pytest.mark.parametrize("backend", BACKENDS)
def test_matrix_free_q1_equals_m1_with_dirichlet(distorted, backend):
    fixed = node_dofs(distorted.face_nodes(2, 0))
    K_ff, _, _, _ = apply_dirichlet(assemble_stiffness(distorted, D), np.zeros(distorted.n_dofs), fixed)
    op = MatrixFreeElasticity(q_mesh(distorted, 1), D, fixed_dofs=fixed, backend_=backend)
    assert op.shape == K_ff.shape
    v = np.random.default_rng(7).standard_normal(K_ff.shape[0])
    assert np.abs(op @ v - K_ff @ v).max() < 1e-12 * np.abs(K_ff @ v).max()
    assert np.abs(op.diagonal() - K_ff.diagonal()).max() < 1e-12 * K_ff.diagonal().max()


@pytest.mark.skipif(not core.HAVE_CORE, reason="C++ extension not built")
@pytest.mark.parametrize("p", [1, 2])
def test_cpp_q2_assembly_equals_numpy(distorted, p):
    qm = q_mesh(distorted, p)
    K1, K2 = assemble_q(qm, D, backend_="numpy"), assemble_q(qm, D, backend_="cpp")
    assert np.array_equal(K1.indices, K2.indices)
    assert abs(K1 - K2).max() < 1e-12 * abs(K1).max()


@pytest.mark.parametrize("backend", BACKENDS)
def test_float32_operator_within_single_precision(distorted, backend):
    qm = q_mesh(distorted, 2)
    K = assemble_q(qm, D, backend_="numpy")
    v = np.random.default_rng(3).standard_normal(qm.n_dofs)
    y32 = MatrixFreeElasticity(qm, D, backend_=backend, dtype=np.float32) @ v
    assert y32.dtype == np.float32
    assert np.abs(y32 - K @ v).max() < 1e-5 * np.abs(K @ v).max()


def test_jacobi_pcg_matrix_free_same_iterations_as_assembled():
    mesh = perturb_interior(box_mesh(1.0, 1.0, 1.0, 6, 6, 6), amplitude=0.2, seed=3)
    f = face_traction(mesh, 2, 1, (1.0, -0.5, -2.0))
    fixed = node_dofs(mesh.face_nodes(2, 0))
    K_ff, rhs, _, _ = apply_dirichlet(assemble_stiffness(mesh, D), f, fixed)
    x1, i1 = pcg(K_ff, rhs, tol=1e-10)
    for backend in BACKENDS:
        x2, i2 = pcg(MatrixFreeElasticity(q_mesh(mesh, 1), D, fixed, backend_=backend), rhs, tol=1e-10)
        assert i2.iterations == i1.iterations
        assert np.linalg.norm(x2 - x1) < 1e-9 * np.linalg.norm(x1)


def test_q2_displacement_patch_test_matrix_free():
    """Distorted Q2 mesh, all boundary DOFs prescribed from u = A x: PCG on the matrix-free operator
    must reproduce the linear field at every interior node (edge, face and centre nodes included)."""
    mesh = perturb_interior(box_mesh(2.0, 1.0, 1.5, 2, 2, 2), amplitude=0.2, seed=4)
    qm = q_mesh(mesh, 2)
    A = np.array([[1e-3, 2e-4, -3e-4], [5e-4, -2e-3, 1e-4], [-1e-4, 3e-4, 1.5e-3]])
    exact = (qm.nodes @ A.T).ravel()
    bnodes = np.unique(np.concatenate([qm.face_nodes(a, s) for a in range(3) for s in range(2)]))
    fixed = node_dofs(bnodes)
    op_full = MatrixFreeElasticity(qm, D)
    u_c = np.zeros(qm.n_dofs)
    u_c[fixed] = exact[fixed]
    op = MatrixFreeElasticity(qm, D, fixed_dofs=fixed)
    rhs = -(op_full @ u_c)[op.free]
    u_f, info = pcg(op, rhs, tol=1e-14)
    assert info.converged
    assert np.allclose(u_f, exact[op.free], rtol=0, atol=1e-12)


def test_ref_element_integrates_volume():
    ref = ref_element(2)
    assert ref.w.sum() == pytest.approx(8.0)
