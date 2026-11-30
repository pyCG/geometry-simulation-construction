"""Solver checks: own PCG against SuperLU, Dirichlet handling, assembly properties."""
import numpy as np
import pytest

from gpufem import (apply_dirichlet, assemble_stiffness, box_mesh, face_traction,
                    isotropic_elasticity, node_dofs, pcg, perturb_interior, solve)

D = isotropic_elasticity(E=30e3, nu=0.2)


@pytest.fixture(scope="module")
def clamped_block():
    """4x4x4 block clamped at z=0, loaded by an oblique traction on z=top."""
    mesh = perturb_interior(box_mesh(1.0, 1.0, 1.0, 4, 4, 4), amplitude=0.2, seed=3)
    K = assemble_stiffness(mesh, D)
    f = face_traction(mesh, axis=2, side=1, traction=(1.0, -0.5, -2.0))
    fixed = node_dofs(mesh.face_nodes(2, 0))
    return mesh, K, f, fixed


def test_assembled_matrix_is_symmetric(clamped_block):
    _, K, _, _ = clamped_block
    assert abs(K - K.T).max() < 1e-10 * abs(K).max()


def test_free_stiffness_has_rigid_body_nullspace(clamped_block):
    mesh, K, _, _ = clamped_block
    translation = np.tile([1.0, 0.0, 0.0], mesh.n_nodes)
    assert np.linalg.norm(K @ translation) < 1e-9 * abs(K).max()


def test_pcg_matches_direct_solver(clamped_block):
    _, K, f, fixed = clamped_block
    u_direct, _ = solve(K, f, fixed, method="direct")
    u_cg, info = solve(K, f, fixed, method="cg", tol=1e-12)
    assert info.converged
    assert info.residual_history[-1] < 1e-12
    assert np.linalg.norm(u_cg - u_direct) < 1e-9 * np.linalg.norm(u_direct)


def test_pcg_converges_within_n_iterations_without_preconditioner(clamped_block):
    _, K, f, fixed = clamped_block
    K_ff, rhs, _, _ = apply_dirichlet(K, f, fixed)
    _, info = pcg(K_ff, rhs, tol=1e-10, preconditioner="none")
    assert info.converged
    assert info.iterations <= rhs.size


def test_conflicting_dirichlet_values_raise(clamped_block):
    _, K, f, _ = clamped_block
    with pytest.raises(ValueError, match="twice"):
        apply_dirichlet(K, f, [0, 0], [0.0, 1.0])
