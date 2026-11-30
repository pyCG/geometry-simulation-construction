"""The design-sensitivity layer (fesolver/sensitivity.py, param_rovings.py, param_run.py; user, 29 Nov 2026: "use it") on a small
Hex27 block: a cantilever whose length and depth follow the parameter p through a curved map X(p) (so that X(p0 + d) is not
X0 + d dX/dp), clamped at x = 0, the tip face pushed down by w, under its self-weight.

Checks: the directional derivative of K along dX/dp (element routine) equals the central difference of K(X(p)); the DDM
derivatives of the tip reaction F_1, the stiffness k and the first-cracking force F_cr equal central differences of full solves
to 1e-6; the frozen roving pieces keep count and hosts and follow the mesh; parametric() puts the replaced functions back."""
import numpy as np
import pytest
import scipy.sparse as sp

from fesolver import hex27 as hx
from fesolver import sensitivity as sn

E, NU, F_T, RHO = 24000.0, 0.2, 2.03, 2.4e-6
L0, H0 = 200.0, 20.0
X0, HEX = hx.box_mesh(L0, 30.0, H0, 6, 1, 2)


def X_of(p):
    """The block at p: x stretched by (p / p0)^2 near the tip (a curved map), z by p / p0."""
    s = p / L0
    X = X0.copy()
    X[:, 0] = X0[:, 0] * (1 + (s ** 2 - 1) * X0[:, 0] / L0)
    X[:, 2] = X0[:, 2] * (0.5 + 0.5 * s)
    return X


def V_of(p, d=1e-6):
    return (X_of(p * (1 + d)) - X_of(p * (1 - d))) / (2 * p * d)


def model(X, w=-1.0, lam1=0.05, reinf=None):
    n = 3 * len(X)
    clamp = np.flatnonzero(X0[:, 0] < 1e-9)
    tip = np.flatnonzero(X0[:, 0] > L0 - 1e-9)
    fixed = np.concatenate([3 * clamp + i for i in range(3)])
    pres = 3 * tip + 2
    free = np.setdiff1d(np.arange(n), np.concatenate([fixed, pres]))
    T = sp.csr_matrix((np.ones(len(free)), (free, np.arange(len(free)))), shape=(n, len(free)))
    g = np.zeros(n)
    g[pres] = w
    K = hx.stiffness(X, HEX, E, NU)
    f0 = hx.body_force(X, HEX, (0.0, 0.0, -9.81 * RHO))
    f0_ = f0.copy()

    def reaction(f_int, lam):
        return float(-(f_int - f0_)[pres].sum())
    return sn.Model.from_parts(X, HEX, K, T, g, f0, reaction, lam1, E, NU, F_T, reinf=reinf)


P0 = L0


def test_dK_along_dX_equals_fd_of_K():
    V = V_of(P0)
    e = 1e-6 * P0
    dK_dir = (hx.stiffness(X0 + e * V, HEX, E, NU) - hx.stiffness(X0 - e * V, HEX, E, NU)) / (2 * e)
    d = 1e-4 * P0
    dK_fd = (hx.stiffness(X_of(P0 + d), HEX, E, NU) - hx.stiffness(X_of(P0 - d), HEX, E, NU)) / (2 * d)
    assert abs(dK_dir - dK_fd).max() / abs(dK_fd).max() < 1e-6


def test_ddm_equals_fd_of_solves():
    m0 = model(X_of(P0))
    q0 = sn.qois(m0)
    assert q0["F_1"] > 0 and q0["k"] > 0 and 0 < q0["lam_cr"] < 50
    e = 1e-5 * P0                                                  # the operator step: rounding / e against e^2 (1e-6 .. 1e-4 scanned)
    d = sn.ddm(m0, model(X_of(P0 + e)), model(X_of(P0 - e)), e, crit=q0["crit"], lam_cr=q0["lam_cr"], masks=q0["masks"])
    h = 1e-4 * P0
    qp, qm = sn.qois(model(X_of(P0 + h))), sn.qois(model(X_of(P0 - h)))
    assert qp["crit"] == q0["crit"] == qm["crit"]                  # the same critical Gauss point on both sides
    fd = sn.fd_linear(qp, qm, h)
    for k in ("F_1", "k", "F_cr", "w_cr"):
        assert abs(d[k] - fd[k]) <= 1e-6 * abs(fd[k]), (k, d[k], fd[k])
    S = sn.normalised(P0, q0, d)
    assert S["k"] < 0                                              # a longer cantilever is softer


def test_frozen_rovings_follow_the_mesh():
    from fesolver.param_rovings import freeze
    bars = [((5.0, 15.0, 5.0), (195.0, 15.0, 5.0), 1.85, "warp"), ((100.0, 2.0, 15.0), (100.0, 28.0, 15.0), 0.67, "weft")]
    fr = freeze(X0, HEX, bars, 10.0, quadratic=True)
    out0 = fr.pieces_at(X0.copy(), HEX, 10.0, True)
    assert all(np.array_equal(a, b) for a, b in zip(out0[:5], fr.out0))
    X1 = X_of(1.01 * P0)
    t, L, A, S, D, info = fr.pieces_at(X1, HEX, 10.0, True)
    assert len(L) == fr.n_pieces and np.array_equal(D, fr.D) and np.array_equal(S, fr.S)
    # a warp roving along x: its pieces stretch as the map stretches x at their ends
    x0, x1 = fr.ends_at(X1)
    s = 1.01
    fx = lambda x: x * (1 + (s ** 2 - 1) * x / L0)                 # noqa: E731
    assert np.allclose(x0[:, 0], fx(fr.x0[:, 0]), atol=1e-9) and np.allclose(x1[:, 0], fx(fr.x1[:, 0]), atol=1e-9)
    with pytest.raises(ValueError):
        fr.pieces_at(X1, HEX[:, ::-1], 10.0, True)


def test_parametric_puts_the_functions_back():
    from fesolver import hex_embed, param_run, run
    import json
    from pathlib import Path
    case = json.loads(Path(param_run.BASE_CASE).read_text())
    case["parametric"] = dict(p0=dict(case["parameters"]), coupling="none")
    m0, h0 = run.mesh_case, hex_embed.host_pieces
    with param_run.parametric(case) as ctx:
        assert run.mesh_case is not m0 and hex_embed.host_pieces is not h0 and param_run.ACTIVE[0] == 1
        assert ctx["frozen"].n_pieces > 0
    assert run.mesh_case is m0 and hex_embed.host_pieces is h0 and param_run.ACTIVE[0] == 0


BARS = [((2.0, 15.0, 3.0), (198.0, 15.0, 3.0), 1.85, "warp"), ((2.0, 15.0, 17.0), (198.0, 15.0, 17.0), 1.85, "warp")]


def _reinf(X, fr):
    """The rovings of the block on the mesh X: the frozen pieces moved with it (as param_run puts them in)."""
    from fesolver import hex_embed
    from fesolver.nonlinear import Reinforcement
    orig = hex_embed.host_pieces
    hex_embed.host_pieces = lambda nodes, hexes, bars, step, quadratic=True, **kw: fr.pieces_at(nodes, hexes, step, quadratic)
    try:
        return Reinforcement(X, HEX, BARS, E_r=123880.0, f_y=1150.0, eps_y=1150.0 / 123880.0, step=10.0, element="HEX27", pieces="host")
    finally:
        hex_embed.host_pieces = orig


def test_rovings_in_compression_carry_nothing_and_ddm_holds():
    """A cantilever pushed down at its tip: the roving at the top is stretched, the one at the bottom shortened. The settled
    model is in equilibrium with the law of the rovings (a shortened piece carries nothing, Reinforcement.sigma), and its DDM
    equals the FD of full settled solves."""
    from fesolver.param_rovings import freeze
    fr = freeze(X0, HEX, BARS, 10.0, quadratic=True)
    mk = lambda p: model(X_of(p), reinf=_reinf(X_of(p), fr))                    # noqa: E731
    m0 = mk(P0)
    q0 = sn.qois(m0)
    mask1 = q0["masks"][0]
    top = fr.x0[:, 2] > 10.0
    assert mask1[top].all() and not mask1[~top].any()                           # top in tension, bottom shortened
    m0.set_mask(mask1)
    q, u = m0.solve(m0.lam1)
    f = m0.Kc @ u
    m0.reinf.add(u, f)                                                          # the internal force with the law of the rovings
    r = m0.T.T @ (f - m0.f0)
    assert np.linalg.norm(r) <= 1e-9 * np.linalg.norm(m0.T.T @ (m0.Kc @ u))
    e = 1e-5 * P0
    d = sn.ddm(m0, mk(P0 + e), mk(P0 - e), e, crit=q0["crit"], lam_cr=q0["lam_cr"], masks=q0["masks"])
    h = 1e-4 * P0
    fd = sn.fd_linear(sn.qois(mk(P0 + h)), sn.qois(mk(P0 - h)), h)
    for k in ("F_1", "k", "F_cr", "w_cr"):
        assert abs(d[k] - fd[k]) <= 1e-6 * abs(fd[k]), (k, d[k], fd[k])
