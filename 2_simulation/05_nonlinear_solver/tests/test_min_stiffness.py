"""The minimal stiffness of the open rows (user, 29 Nov 2026: "you need to regularize, like in atena"): force and tangent stay
consistent (finite differences), ratio 0 gives the rows of before, and the 3-D interface keeps K_nn,min on an open broken pair."""
import numpy as np
import pytest

from fesolver import nonlinear as nl
from fesolver.interface3d import Interface3D


def _rows(cls, **kw):
    rng = np.random.default_rng(3)
    n, R = 30, 6
    nodes = np.array([[i, i + 1] for i in range(R)])
    v = rng.standard_normal((R, 2, 3))
    if cls is nl.Unilateral:
        return cls(n, nodes, v, **kw), n, rng
    return cls(n, nodes, v, np.full(R, 10.0), **kw), n, rng


def _fd(member, u, h=1e-7):
    f0 = np.zeros(len(u)); member.add(u, f0)
    K = member.tangent(u).toarray(); Kfd = np.zeros_like(K)
    for j in range(len(u)):
        du = np.zeros(len(u)); du[j] = h
        f1 = np.zeros(len(u)); member.add(u + du, f1)
        fm = np.zeros(len(u)); member.add(u - du, fm)
        Kfd[:, j] = (f1 - fm) / (2 * h)
    return K, Kfd


@pytest.mark.parametrize("ratio", [0.0, 1e-3])
def test_unilateral_tangent_consistent(ratio):
    m, n, rng = _rows(nl.Unilateral, kappa=np.full(6, 50.0))
    nl.set_min_stiffness([m], ratio)
    u = rng.standard_normal(n)
    p = m.overlap(u)
    assert (p > 0).any() and (p < 0).any()                  # open and closed rows both present
    K, Kfd = _fd(m, u)
    assert np.abs(K - Kfd).max() <= 1e-6 * np.abs(K).max()
    f = m.force(u)
    assert np.all(f[p < 0] == (0.0 if ratio == 0 else f[p < 0])) and np.all(f[p < 0] <= 0.0)


def test_ratio_zero_is_unchanged():
    m, n, rng = _rows(nl.Unilateral, kappa=np.full(6, 50.0))
    u = rng.standard_normal(n)
    f_before, k_before = m.force(u).copy(), m.stiff(u).copy()
    nl.set_min_stiffness([m], 0.0)
    assert np.array_equal(m.force(u), f_before) and np.array_equal(m.stiff(u), k_before)


def test_interface_open_pair_keeps_k_min():
    m, n, rng = _rows(Interface3D, K_nn=1000.0, f_t=0.0)
    nl.set_min_stiffness([m], 1e-3)
    u = rng.standard_normal(n)
    p = m.overlap(u)
    k = m.stiff(u)
    assert np.allclose(k[p <= 0], 1e-3 * m.kappa[p <= 0]) and np.allclose(k[p > 0], m.kappa[p > 0])
    K, Kfd = _fd(m, u)
    assert np.abs(K - Kfd).max() <= 1e-6 * np.abs(K).max()


def test_ratio_out_of_range():
    m, _, _ = _rows(nl.Unilateral, kappa=np.full(6, 50.0))
    with pytest.raises(ValueError):
        nl.set_min_stiffness([m], 1.5)
