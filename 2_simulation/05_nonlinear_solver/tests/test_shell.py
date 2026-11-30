"""The wedges of fesolver/shell.py: shape functions, rules, rigid-body modes, the patch test, the elastic stiffness independent of the rule through the depth, the bending of a plate."""
import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from fesolver import elements as el, nonlinear as nl, shell
from fesolver.cementitious2 import Cementitious2


def wedge(levels=2):
    m = shell.plate([0.0, 30.0], [0.0, 25.0], 15.0, levels)
    return m.nodes, m.tets[:1]


def Ke(X, E, rule, D=None):
    B, V, W = nl._gp_B(X, E, rule)
    D = el.D_iso(33500.0, 0.2) if D is None else D
    return sum((V * w)[0] * Bg[0].T @ D @ Bg[0] for Bg, w in zip(B, W))


@pytest.mark.parametrize("levels", [2, 3])
def test_partition_of_unity_and_derivatives(levels):
    p = np.array([0.2, 0.3, 0.4]); h = 1e-6
    assert shell.N(*p, levels).sum() == pytest.approx(1.0)
    d = shell.dN(*p, levels)
    for k in range(3):
        e = np.eye(3)[k] * h
        assert np.allclose((shell.N(*(p + e), levels) - shell.N(*(p - e), levels)) / (2 * h), d[:, k], atol=1e-8)


def test_rules():
    t, w = shell.through("s", 9)
    assert w.sum() == pytest.approx(2.0) and t[0] == -1.0 and t[-1] == 1.0            # Simpson has points on the faces
    assert (w * t ** 2).sum() == pytest.approx(2 / 3)
    for r in ("3x3s", "3x9s", "3x9l", "6x5s", "3x2g"):
        assert shell.points(r)[1].sum() == pytest.approx(1.0)                         # the parent volume
    with pytest.raises(ValueError):
        shell.through("s", 4)


@pytest.mark.parametrize("levels,rule", [(2, "3x3s"), (2, "3x9s"), (2, "3x2g"), (3, "3x3s"), (3, "3x9s")])
def test_rigid_body_and_no_spurious_modes(levels, rule):
    X, E = wedge(levels)
    ev = np.linalg.eigvalsh(Ke(X, E, rule)); zero = int((np.abs(ev) < 1e-8 * ev.max()).sum())
    assert zero == 6


@pytest.mark.parametrize("levels", [2, 3])
def test_patch_constant_strain(levels):
    m = shell.plate([0.0, 20.0, 45.0], [-12.0, 3.0, 30.0], 15.0, levels); X, E = m.nodes, m.tets
    G = np.array([[1e-3, 2e-4, -3e-4], [5e-4, -2e-3, 1e-4], [-1e-4, 3e-4, 7e-4]])
    u = (X @ G.T).ravel(); ue = u[el.element_dofs(E)]
    want = np.array([G[0, 0], G[1, 1], G[2, 2], G[0, 1] + G[1, 0], G[1, 2] + G[2, 1], G[0, 2] + G[2, 0]])
    for Bg in nl._gp_B(X, E, "3x3s")[0]:
        assert np.allclose(np.einsum("tij,tj->ti", Bg, ue), want, atol=1e-14)


def test_volume_and_band():
    m = shell.plate(np.linspace(-50, 50, 5), np.linspace(-30, 30, 3), 15.0); B, V, W = nl._gp_B(m.nodes, m.tets, "3x5s")
    assert sum((V * w).sum() for w in W) == pytest.approx(100 * 60 * 15.0)
    assert np.allclose(nl.element_bands(m.nodes, m.tets), np.sqrt(25.0 * 30.0))       # the quad edge


@pytest.mark.parametrize("levels", [2, 3])
def test_elastic_stiffness_independent_of_the_rule_through_the_depth(levels):
    """Linear through the depth, the elastic integrand is quadratic in t: Simpson with 3 points is exact and 9 adds nothing."""
    X, E = wedge(levels)
    if levels == 3:                       # 4th degree in t with the quadratic element: Simpson needs more points to settle
        assert np.allclose(Ke(X, E, "3x5g"), Ke(X, E, "3x3g"), atol=1e-6 * 33500)
        return
    K3, K9 = Ke(X, E, "3x3s"), Ke(X, E, "3x9s")
    assert np.allclose(K3, K9, atol=1e-8 * np.abs(K3).max())


def solve_beam(levels, rule, nu=0.2, l_e=30.0):
    """Three-point bending of the coupon, u_z imposed at midspan: the stiffness F/w."""
    xs = shell.stations([-270.0, -250.0, 0.0, 250.0, 270.0], l_e); ys = shell.stations([-50.0, 50.0], l_e)
    m = shell.plate(xs, ys, 15.0, levels); X, E = m.nodes, m.tets; n = 3 * len(X)
    B, V, W = nl._gp_B(X, E, rule); D = el.D_iso(33500.0, nu); dofs = el.element_dofs(E)
    Kel = sum((V * w)[:, None, None] * (np.transpose(Bg, (0, 2, 1)) @ (D @ Bg)) for Bg, w in zip(B, W))
    K = sp.coo_matrix((Kel.ravel(), (np.repeat(dofs, dofs.shape[1], 1).ravel(), np.tile(dofs, (1, dofs.shape[1])).ravel())), shape=(n, n)).tocsc()
    on = lambda x, z: np.flatnonzero((np.abs(X[:, 0] - x) < 1e-6) & (np.abs(X[:, 2] - z) < 1e-6))   # noqa: E731
    sl, sr, ld = on(-250, 0), on(250, 0), on(0, 15)
    fix = sorted({3 * int(p) + 2 for p in np.r_[sl, sr]} | {3 * int(p) for p in sl} | {3 * int(sl[np.argmin(np.abs(X[sl, 1]))]) + 1})
    pre = [3 * int(p) + 2 for p in ld]; u = np.zeros(n); u[pre] = -1.0
    con = np.array(fix + pre); free = np.setdiff1d(np.arange(n), con)
    u[free] = spla.spsolve(K[free][:, free], -(K[free][:, con] @ u[con]))
    return abs((K @ u)[pre].sum()), X, E, u, B


def test_plate_bends_as_a_beam():
    """Euler-Bernoulli with the shear of Timoshenko, 48 E I / L^3 / (1 + 12 E I / (k G A L^2)). With nu = 0 the plate is a beam; the elements
    are compared without the local indentation under the lines by the stiffness of the 18-node form."""
    E, h, b, L = 33500.0, 15.0, 100.0, 500.0; I = b * h ** 3 / 12; G = E / 2
    k0 = 48 * E * I / L ** 3 / (1 + 12 * E * I / (5 / 6 * G * b * h * L ** 2))
    k18 = solve_beam(3, "3x3g", 0.0)[0]
    assert k18 == pytest.approx(k0, rel=0.03)
    k12 = solve_beam(2, "3x3s", 0.0)[0]
    assert k12 == pytest.approx(k0, rel=0.03)


def test_enhanced_rule_keeps_the_rigid_body_and_opens_no_mode():
    X, E = wedge(2); D = el.D_iso(33500.0, 0.2)
    B, V, W = nl._gp_B(X, E, "3x9se"); assert B.fibres == (3, 9)
    f, K, _ = nl.internal_and_tangent(X, E, np.zeros(3 * len(X)), SimpleNamespaceMat(), np.array([25.0]), B, V, W=W, want_K=True)
    d = el.element_dofs(E)[0]; ev = np.linalg.eigvalsh(K.toarray()[np.ix_(d, d)]); assert int((np.abs(ev) < 1e-8 * ev.max()).sum()) == 6   # the nodes of this element only


class SimpleNamespaceMat(Cementitious2):
    def __init__(self):
        super().__init__(E=33500.0, nu=0.2, ft=3.45, fc=-89.5, Gf=1.06, fc0=-70.0, eps_cp=-0.002, wd=-0.5, band="volume")
