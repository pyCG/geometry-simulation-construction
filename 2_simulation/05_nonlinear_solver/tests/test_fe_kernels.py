"""The compiled path of the point laws (fesolver/fe_kernels.py) against the code of before (FE_KERNELS=reference): the same stresses, matrices
and histories to round-off on random strain paths that crack, crush and unload, with and without the crack spacing."""
import numpy as np
import pytest

from fesolver import fe_kernels as fk, microplane as mpl
from fesolver.cementitious2 import Cementitious2, crack_strain, response_crack

TOL = 1e-11                     # relative to the largest entry of each quantity: stresses and histories
TOL_D = 1e-9                    # the matrices: the consistent tangent of the spacing law is a central difference over 2e-5 mm of the crack strain, whose bisection ends within 1e-16


def both(f):
    """f() on the reference path and on the compiled path."""
    old = fk.FAST
    try:
        fk.FAST = False; a = f()
        fk.FAST = True; b = f()
    finally:
        fk.FAST = old
    return a, b


def close(a, b, tol=TOL):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape
    return np.abs(a - b).max() <= tol * max(np.abs(a).max(), 1e-300)


def paths(n, steps, scale, seed):
    """Random strain paths (steps, n, 6): a ramp with a random direction, then partial unloading."""
    rng = np.random.default_rng(seed); d = rng.normal(size=(n, 6)); d[:, :3] += rng.normal(0.3, 0.5, size=(n, 3))
    t = np.r_[np.linspace(0, 1, steps - 3), [0.7, 0.4, 0.9]]
    return t[:, None, None] * scale * d[None]


def c2(spaced):
    m = Cementitious2(E=33500.0, fc=-89.5, ft=4.45, Gf=0.95, form="compliance")
    if spaced:
        m.Gf_crack = 0.156
    return m


@pytest.mark.parametrize("spaced", [False, True])
def test_crack_strain(spaced):
    rng = np.random.default_rng(1); n = 20000; m = c2(spaced)
    eps = rng.uniform(-1e-3, 2e-2, n); ft = rng.uniform(3.0, 5.0, n); Lt = rng.uniform(5.0, 40.0, n); sr = rng.uniform(0.3, 1.0, n) if spaced else None
    a, b = both(lambda: crack_strain(eps, m, Lt, ft=ft, sr=sr))
    assert close(a, b) and (a > 0).sum() > n // 2


@pytest.mark.parametrize("spaced", [False, True])
@pytest.mark.parametrize("consistent", [False, True])
def test_cementitious2(spaced, consistent):
    n = 400; m = c2(spaced); rng = np.random.default_rng(2)
    Lt = rng.uniform(10.0, 30.0, n); sr = rng.uniform(0.3, 1.0, n) if spaced else None; ft = rng.uniform(3.5, 5.0, n)
    frame = np.broadcast_to(np.eye(3), (n, 3, 3)).copy(); has = np.zeros(n, bool); kt = np.zeros((n, 3)); kc = np.zeros((n, 3))
    for eps in paths(n, 12, 4e-3, 3):
        (s0, D0, *h0), (s1, D1, *h1) = both(lambda: response_crack(eps, m, Lt, Lt, frame, has, kt, kc, ft=ft, consistent=consistent, sr=sr))
        assert close(s0, s1) and close(D0, D1, TOL_D)
        for x, y in zip(h0, h1):
            assert close(x, y)
        kt, kc, frame, has = h0
    assert has.sum() > n // 4 and (kc.min(1) < -2.6e-3).any()           # cracked and crushed points on the path


def m7(n, cap=True, spaced=False, scatter=False, seed=7):
    """M7 of the jobs: the band scaling, the compression envelope, the spacing law of the tension coupons, a scattered strength."""
    m = mpl.M7(E=33500.0, k1=2.4e-4, c17=0.9, h0=22.5, fc=89.5); rng = np.random.default_rng(seed)
    if cap:
        m.cap_fc, m.cap_ecp, m.cap_wd, m.cap_red = 89.5, -0.002, -0.5, 0.2           # as run_bending.py flag envelope
    if spaced:
        m.ts_ft, m.ts_wc, m.ts_wcf = 4.45, 5.14 * 0.95 / 4.45, 5.14 * 0.156 / 4.45; m.sr_elem = rng.uniform(0.3, 1.0, n)
    if scatter:                                    # and k1, c17, h0 per element, as module_calibration.m7_field gives them
        m.ft_factor = rng.uniform(0.8, 1.2, n); m.k1 = 2.4e-4 * rng.uniform(0.95, 1.05, n); m.c17 = 0.9 * rng.uniform(0.95, 1.05, n); m.h0 = rng.uniform(20.0, 25.0, n)
    return m


@pytest.mark.parametrize("cap,spaced,scatter", [(False, False, False), (True, False, False), (True, True, False), (True, True, True)])
def test_m7(cap, spaced, scatter):
    n = 300; m = m7(n, cap, spaced, scatter)
    Lt = np.random.default_rng(4).uniform(10.0, 30.0, n); st = mpl.new_state_m7(n)
    for eps in paths(n, 12, 3e-3, 5):
        (s0, D0, u0), (s1, D1, u1) = both(lambda: mpl.response_m7(eps, st, m, h=Lt))
        assert close(s0, s1) and close(D0, D1, TOL_D)
        for k in u0:
            assert close(u0[k], u1[k])
        st = dict(st, **u0)
    assert (st["eN_pos"] > 1e-3).any()


@pytest.mark.parametrize("law", ["c2", "c2_spaced", "m7", "m7_spaced"])
def test_internal_and_tangent(law):
    """The forces, the matrix and the trial history of a wedge plate with the enhanced 3 x 9 rule: every point of a fibre in one call of
    the law against one call per point, on a bending field that cracks the bottom and a second, larger one from the history of the first."""
    from fesolver import nonlinear as nl, shell
    P = shell.plate(np.linspace(0.0, 120.0, 7), np.linspace(0.0, 40.0, 3), 15.0); X, E = P.nodes, P.tets
    m = c2(law == "c2_spaced") if law.startswith("c2") else m7(len(E), spaced=law == "m7_spaced", scatter=law == "m7_spaced")
    if law == "c2_spaced":
        m.sr_elem = np.random.default_rng(6).uniform(0.4, 1.0, len(E))
    B, V, W = shell.gp_B(X, E, "3x9se"); st = nl.new_state(len(E), len(B), m); Lt = np.full(len(E), 20.0)
    x, z = X[:, 0], X[:, 2] - 7.5; u = np.zeros(3 * len(X))
    run = lambda uu: nl.internal_and_tangent(X, E, uu, m, Lt, B, V, W=W, want_K=True, state=st, tangent="consistent" if law.startswith("c2") else "secant")
    for amp in (1e-4, 2e-4):                       # past 4e-4 the face crushes in one jump and the reference itself moves by 1e3 N for u (1 + 1e-14)
        u[0::3] = -amp * x * z; u[2::3] = 0.5 * amp * x * x                  # pure bending, curvature amp: tension at the bottom face
        r0, r1 = both(lambda: run(u))
        old = fk.FAST; fk.FAST = False; r2 = run(u * (1.0 + 1e-14)); fk.FAST = old     # the reference against itself: where a switch of the law sits on its threshold
        def ok(a, b, c, tol=TOL):                  # within round-off, or within the change of the reference itself
            a, b, c = (np.asarray(q, float) for q in (a, b, c))
            return np.abs(a - b).max() <= max(tol * max(np.abs(a).max(), 1e-300), 2.0 * np.abs(a - c).max())
        assert ok(r0[0], r1[0], r2[0]) and ok(r0[2], r1[2], r2[2]) and ok(r0[1].toarray(), r1[1].toarray(), r2[1].toarray(), TOL_D)
        for k, v in r0[3].items():
            if k == "frame":                       # an eigenvector comes back as v or -v, and the transverse pair of pure bending is degenerate: the crack normal n n^T of the cracked points
                h = r0[3]["has"]; nn = [q[h][:, :, 2] for q in (v, r1[3][k], r2[3][k])]
                assert h.any() and ok(*[q[:, :, None] * q[:, None, :] for q in nn]), k
            elif isinstance(v, np.ndarray):
                assert ok(v, r1[3][k], r2[3][k]), k
        st = r0[3]
    assert (st["kt"] > 0).any()
