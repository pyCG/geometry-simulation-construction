"""Patch tests on distorted meshes: Hex8 must reproduce linear displacement fields exactly."""
import numpy as np
import pytest

from gpufem import (assemble_stiffness, box_mesh, element_center_strains, face_traction,
                    isotropic_elasticity, node_dofs, perturb_interior, solve, stresses, von_mises)

E, NU = 210e3, 0.3
D = isotropic_elasticity(E, NU)

# Arbitrary linear field u = A x + c (includes shear and rotation parts).
A = np.array([[1.0e-3, 2.0e-4, -3.0e-4],
              [5.0e-4, -2.0e-3, 1.0e-4],
              [-1.0e-4, 3.0e-4, 1.5e-3]])
C = np.array([1.0e-3, -2.0e-3, 5.0e-4])


@pytest.fixture(scope="module")
def distorted_mesh():
    return perturb_interior(box_mesh(2.0, 1.0, 1.5, 3, 3, 3), amplitude=0.25, seed=1)


@pytest.mark.parametrize("method", ["direct", "cg"])
def test_displacement_patch_test(distorted_mesh, method):
    mesh = distorted_mesh
    exact = mesh.nodes @ A.T + C
    K = assemble_stiffness(mesh, D)
    boundary = mesh.boundary_nodes()
    u, info = solve(K, np.zeros(mesh.n_dofs), node_dofs(boundary), exact[boundary].ravel(),
                    method=method, tol=1e-14)
    assert info.converged
    assert np.allclose(u, exact.ravel(), rtol=0, atol=1e-12)

    strain_exact = np.array([A[0, 0], A[1, 1], A[2, 2],
                             A[1, 2] + A[2, 1], A[0, 2] + A[2, 0], A[0, 1] + A[1, 0]])
    eps = element_center_strains(mesh, u)
    assert np.allclose(eps, strain_exact, rtol=0, atol=1e-12)


def test_uniaxial_tension_force_patch_test():
    """Symmetry planes + traction on x = L: exact solution is linear, so it must be recovered."""
    sigma = 100.0
    mesh = perturb_interior(box_mesh(2.0, 1.0, 1.0, 4, 2, 2), amplitude=0.25, seed=2)
    K = assemble_stiffness(mesh, D)
    f = face_traction(mesh, axis=0, side=1, traction=(sigma, 0.0, 0.0))
    assert f.sum() == pytest.approx(sigma * 1.0 * 1.0)      # total force = traction * area

    fixed = np.concatenate([node_dofs(mesh.face_nodes(0, 0), [0]),
                            node_dofs(mesh.face_nodes(1, 0), [1]),
                            node_dofs(mesh.face_nodes(2, 0), [2])])
    u, info = solve(K, f, fixed, 0.0, method="cg", tol=1e-13)
    assert info.converged

    x, y, z = mesh.nodes.T
    exact = np.stack([sigma / E * x, -NU * sigma / E * y, -NU * sigma / E * z], axis=1)
    assert np.allclose(u, exact.ravel(), rtol=0, atol=1e-11)
    assert np.allclose(von_mises(stresses(element_center_strains(mesh, u), D)), sigma, rtol=1e-9)
