"""Single-element checks: symmetry, rigid-body modes, rank, volume, hourglass modes."""
import numpy as np
import pytest

from gpufem import element_stiffness, element_volumes, isotropic_elasticity
from gpufem.mesh import NODE_OFFSETS

D = isotropic_elasticity(E=210e3, nu=0.3)


def box_element(lengths=(2.0, 1.0, 1.5)):
    return (NODE_OFFSETS * np.asarray(lengths, dtype=float))[None]


def distorted_element(seed=0):
    rng = np.random.default_rng(seed)
    return box_element() + rng.uniform(-0.15, 0.15, (1, 8, 3))


def rigid_body_modes(X):
    """6 rigid-body displacement fields (24,) of an element with node coordinates X (8, 3)."""
    modes = []
    for c in range(3):                       # translations
        u = np.zeros((8, 3))
        u[:, c] = 1.0
        modes.append(u.ravel())
    for axis in np.eye(3):                   # infinitesimal rotations u = w x X
        modes.append(np.cross(axis, X).ravel())
    return np.array(modes)


def test_stiffness_is_symmetric():
    Ke = element_stiffness(distorted_element(), D)[0]
    assert np.allclose(Ke, Ke.T, rtol=0, atol=1e-9 * np.abs(Ke).max())


def test_rigid_body_modes_carry_no_energy():
    X = distorted_element()
    Ke = element_stiffness(X, D)[0]
    for u in rigid_body_modes(X[0]):
        assert np.linalg.norm(Ke @ u) < 1e-10 * np.abs(Ke).max() * np.linalg.norm(u)


def test_full_integration_has_exactly_six_zero_eigenvalues():
    eig = np.linalg.eigvalsh(element_stiffness(distorted_element(), D)[0])
    zero = np.abs(eig) < 1e-10 * eig.max()
    assert zero.sum() == 6
    assert eig[~zero].min() > 0.0


def test_one_point_integration_shows_twelve_hourglass_modes():
    # Rank of one B^T D B is at most 6 -> 24 - 6 = 18 zero modes = 6 rigid + 12 hourglass.
    eig = np.linalg.eigvalsh(element_stiffness(distorted_element(), D, order=1)[0])
    assert (np.abs(eig) < 1e-10 * eig.max()).sum() == 18


def test_volume_of_box_element():
    assert element_volumes(box_element((2.0, 1.0, 1.5)))[0] == pytest.approx(3.0)


def test_stiffness_scales_linearly_with_size():
    # Ke ~ E * L for a 3D element: doubling all lengths doubles the stiffness.
    K1 = element_stiffness(box_element((1.0, 1.0, 1.0)), D)[0]
    K2 = element_stiffness(box_element((2.0, 2.0, 2.0)), D)[0]
    assert np.allclose(K2, 2.0 * K1)


def test_inverted_element_raises():
    X = box_element()
    X[0, [0, 1]] = X[0, [1, 0]]              # swap two nodes -> negative Jacobian
    with pytest.raises(ValueError, match="inverted"):
        element_stiffness(X, D)
