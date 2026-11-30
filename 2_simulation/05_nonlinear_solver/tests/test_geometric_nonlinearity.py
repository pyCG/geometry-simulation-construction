"""Geometric nonlinearity of the nonlinear driver (nonlinear.solve(geometry="nonlinear"), the Total Lagrangian formulation).

1. A rigid rotation strains nothing: the internal force of a rotated block is zero with the Green-Lagrange strain, not with the
   small strain.
2. The tangent is the derivative of the internal force: B_NL^T D B_NL + K_sigma against central differences on a deformed state.
3. A cantilever under a dead tip load P with P L^2 / (E I) = 2: the tip deflection of the elastica (Bisshopp & Drucker 1945,
   Mattiasson 1981) is 0.4935 L, the small-displacement one 2/3 L; the ratio of the two runs on the same mesh is checked.
4. geometry="linear" is the run of before: the same answer as without the keyword, to the last digit.
5. The rovings: a rotated piece has no strain with the Green strain; follow() writes the same array the fast structure reads.
"""
import numpy as np
import pytest

from fesolver import nonlinear as nl
from fesolver.cementitious2 import Cementitious2
from fesolver.meshgen import box_mesh


def _elastic():
    return nl.Elastic(30000.0, 0.2)


def _rot(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ np.array([[1.0, 0, 0], [0, np.cos(0.4), -np.sin(0.4)], [0, np.sin(0.4), np.cos(0.4)]])


def test_rigid_rotation_is_strain_free():
    X, tets = box_mesh(20.0, 10.0, 10.0, 10.0)
    mat = _elastic(); Lt = nl.element_bands(X, tets)
    u = ((X - X.mean(0)) @ _rot(0.5).T + X.mean(0) - X).ravel()
    f_lin = nl.internal_and_tangent(X, tets, u, mat, Lt, want_K=False)[0]
    f_gnl = nl.internal_and_tangent(X, tets, u, mat, Lt, want_K=False, gnl=True)[0]
    ref = np.abs(nl.internal_and_tangent(X, tets, 1e-3 * X.ravel(), mat, Lt, want_K=False)[0]).max()      # a uniform strain of 1e-3
    assert np.abs(f_lin).max() > 10 * ref                       # the small strain of the rotation is large
    assert np.abs(f_gnl).max() < 1e-9 * ref
    E = nl.green_strains(X, tets, u)
    assert np.abs(E).max() < 1e-12


def test_tangent_is_the_derivative_of_the_force():
    X, tets = box_mesh(20.0, 10.0, 10.0, 10.0)
    mat = _elastic(); Lt = nl.element_bands(X, tets)
    rng = np.random.default_rng(1)
    u = ((X - X.mean(0)) @ _rot(0.3).T + X.mean(0) - X).ravel() + 0.05 * rng.standard_normal(3 * len(X))
    f, K, _ = nl.internal_and_tangent(X, tets, u, mat, Lt, want_K=True, gnl=True)
    K = K.toarray()
    h = 1e-6
    for j in rng.choice(3 * len(X), 12, replace=False):
        e = np.zeros_like(u); e[j] = h
        fd = (nl.internal_and_tangent(X, tets, u + e, mat, Lt, want_K=False, gnl=True)[0] - nl.internal_and_tangent(X, tets, u - e, mat, Lt, want_K=False, gnl=True)[0]) / (2 * h)
        assert np.allclose(K[:, j], fd, rtol=1e-5, atol=1e-6 * np.abs(K).max())


def _cantilever(geometry, **kw):
    L, b = 200.0, 8.0
    X, tets = box_mesh(L, b, b, 4.0)
    mat = _elastic(); I = b ** 4 / 12.0
    P = 2.0 * mat.E * I / L ** 2                                  # P L^2 / (E I) = 2
    root = np.flatnonzero(X[:, 0] < 1e-9); tip = np.flatnonzero(X[:, 0] > L - 1e-9)
    fixed = {3 * int(p) + c: 0.0 for p in root for c in range(3)}
    fext = np.zeros(3 * len(X)); fext[3 * tip + 2] = -P / len(tip)
    r = nl.solve(X, tets, mat, fixed, fext=fext, n_steps=12, max_iter=30, tol=1e-8, update_tangent=True, implicit=True, log=lambda s: None, geometry=geometry, **kw)
    return -r["u"][3 * tip + 2].mean() / L, r


def test_cantilever_follows_the_elastica():
    lin, _ = _cantilever("linear")
    gnl, r = _cantilever("nonlinear")
    assert abs(lin / (2.0 / 3.0) - 1) < 0.04                     # the mesh: the small-displacement answer P L^3 / (3 E I)
    assert abs((gnl / lin) / (0.49346 / (2.0 / 3.0)) - 1) < 0.03   # the elastica, on the same mesh
    assert max(r["hist"]["resid"]) < 1e-6                        # every step in equilibrium


def test_linear_geometry_is_the_run_of_before():
    X, tets = box_mesh(100.0, 20.0, 10.0, 10.0)
    mat = Cementitious2(E=30000.0, nu=0.2, ft=3.0, fc=-40.0, Gf=0.1, wd=-0.5, fc0=-30.0, eps_cp=-0.002, fc_red=None, crush_kills_tension=False, band="volume")
    left = np.flatnonzero(X[:, 0] < 1e-9); right = np.flatnonzero(X[:, 0] > 100.0 - 1e-9)
    fixed = {3 * int(p) + c: 0.0 for p in left for c in range(3)}
    pres = {3 * int(p) + 2: -0.5 for p in right}
    kw = dict(prescribed=pres, n_steps=5, max_iter=20, tol=1e-3, implicit=True, update_tangent=True, log=lambda s: None)
    a = nl.solve(X, tets, mat, fixed, **kw)
    b = nl.solve(X, tets, mat, fixed, geometry="linear", **kw)
    assert np.array_equal(a["u"], b["u"]) and a["hist"]["reaction"] == b["hist"]["reaction"]
    c = nl.solve(X, tets, mat, fixed, geometry="nonlinear", **kw)       # a small deflection: nearly the same
    assert np.allclose(c["hist"]["reaction"], a["hist"]["reaction"], rtol=0.02)
    with pytest.raises(ValueError):
        nl.solve(X, tets, mat, fixed, geometry="large", **kw)


def test_rovings_follow_the_rotation():
    X, tets = box_mesh(40.0, 10.0, 10.0, 10.0)
    bars = [((2.0, 5.0, 5.0), (38.0, 5.0, 5.0), 1.0, "warp")]
    rf = nl.Reinforcement(X, tets, bars, E_r=110000.0, f_y=1500.0, eps_y=1500.0 / 110000.0, step=6.0)
    u = ((X - X.mean(0)) @ _rot(0.6).T + X.mean(0) - X).ravel()
    assert np.abs(rf.strain(u)).max() > 0.05                      # the small strain of a rotated bar
    rf.gnl = True
    assert np.abs(rf.strain(u)).max() < 1e-12
    v = rf.v
    rf.follow(u)
    assert np.shares_memory(v, rf.fw) and not np.allclose(rf.v, 0)
    stretch = ((X - X.mean(0)) * np.array([1.001, 1, 1]) + X.mean(0) - X).ravel()        # 1e-3 along the bar
    e = rf.strain(((X + stretch.reshape(-1, 3) - X.mean(0)) @ _rot(0.6).T + X.mean(0) - X).ravel())
    assert np.allclose(e, 0.5 * (1.001 ** 2 - 1), rtol=1e-6)    # the Green strain of the stretch, whatever the rotation
