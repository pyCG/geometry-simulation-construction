"""The Warp kernels of the point laws (fesolver/warp_kernels.py, FE_KERNELS=warp) against the numba kernels (fesolver/fe_kernels.py, the
default): the same crack strains, stresses, histories and secant ratios to 1e-11 on the random states of tests/test_fe_kernels.py, and the
same forces, matrix and history of internal_and_tangent within the tolerances of that test."""
import numpy as np
import pytest

pytest.importorskip("warp")

from fesolver import fe_kernels as fk, microplane as mpl
from fesolver.cementitious2 import crack_strain, response_crack
from test_fe_kernels import TOL, TOL_D, close, paths, c2, m7


def both(f):
    """f() on the numba kernels and on the Warp kernels (the compiled path in both)."""
    old_fast, old_backend = fk.FAST, fk.BACKEND
    try:
        fk.FAST = True
        fk.use("numba"); a = f()
        fk.use("warp"); b = f()
    finally:
        fk.FAST = old_fast; fk.use(old_backend)
    return a, b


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
    assert has.sum() > n // 4 and (kc.min(1) < -2.6e-3).any()


@pytest.mark.parametrize("cap,spaced,scatter", [(False, False, False), (True, False, False), (True, True, False), (True, True, True)])
def test_m7_core(cap, spaced, scatter):
    """The kernel itself, all ten outputs, then the law with the envelopes around it."""
    n = 300; m = m7(n, cap, spaced, scatter)
    Lt = np.random.default_rng(4).uniform(10.0, 30.0, n); st = mpl.new_state_m7(n)
    for eps in paths(n, 12, 3e-3, 5):
        (s0, D0, u0), (s1, D1, u1) = both(lambda: mpl.response_m7(eps, st, m, h=Lt))
        assert close(s0, s1) and close(D0, D1, TOL_D)
        for k in u0:
            assert close(u0[k], u1[k]), k
        st = dict(st, **u0)
    assert (st["eN_pos"] > 1e-3).any()


def test_m7_core_raw():
    """Every output of m7_core, the secant ratios rN, rT included, on a cracked history: Warp against numba to 1e-11."""
    from fesolver import warp_kernels as wk
    n = 500; m = m7(n, False, False, True); Lt = np.random.default_rng(8).uniform(10.0, 30.0, n); st = mpl.new_state_m7(n)
    for eps in paths(n, 10, 3e-3, 9)[:-1]:
        st = dict(st, **mpl.response_m7(eps, st, m, h=Lt)[2])
    eps = paths(n, 10, 3e-3, 9)[-1]
    consts = [0.0 if a == "c17" else getattr(m, a) for a in mpl._M7_C]
    cc = np.array([m.E, m.EN, m.ET] + consts, float)
    args = (eps, st["eps0"], st["sN"], st["sL"], st["sM"], st["eN_pos"], st["eN_neg"], st["sV"], st["zeta"], np.broadcast_to(m.k1, (n,)).copy(),
            np.broadcast_to(m.c17, (n,)).copy(), Lt / m.h0, m.ft_factor, mpl.PN, mpl.PL, mpl.PM, mpl.WEIGHTS, cc, True)
    a = fk.m7_core_numba(*args); b = wk.m7_core(*args)
    for x, y in zip(a, b):
        assert close(x, y)


@pytest.mark.parametrize("law", ["c2", "c2_spaced", "m7", "m7_spaced"])
def test_internal_and_tangent(law):
    """The forces, the matrix and the trial history of a wedge plate (the case of test_fe_kernels.test_internal_and_tangent): Warp
    against numba, within round-off or within the change of the numba path itself for u (1 + 1e-14)."""
    from fesolver import nonlinear as nl, shell
    P = shell.plate(np.linspace(0.0, 120.0, 7), np.linspace(0.0, 40.0, 3), 15.0); X, E = P.nodes, P.tets
    m = c2(law == "c2_spaced") if law.startswith("c2") else m7(len(E), spaced=law == "m7_spaced", scatter=law == "m7_spaced")
    if law == "c2_spaced":
        m.sr_elem = np.random.default_rng(6).uniform(0.4, 1.0, len(E))
    B, V, W = shell.gp_B(X, E, "3x9se"); st = nl.new_state(len(E), len(B), m); Lt = np.full(len(E), 20.0)
    x, z = X[:, 0], X[:, 2] - 7.5; u = np.zeros(3 * len(X))
    run = lambda uu: nl.internal_and_tangent(X, E, uu, m, Lt, B, V, W=W, want_K=True, state=st, tangent="consistent" if law.startswith("c2") else "secant")
    for amp in (1e-4, 2e-4):
        u[0::3] = -amp * x * z; u[2::3] = 0.5 * amp * x * x
        r0, r1 = both(lambda: run(u))
        r2 = both(lambda: run(u * (1.0 + 1e-14)))[0]                    # numba against itself: where a switch of the law sits on its threshold
        def ok(a, b, c, tol=TOL):
            a, b, c = (np.asarray(q, float) for q in (a, b, c))
            return np.abs(a - b).max() <= max(tol * max(np.abs(a).max(), 1e-300), 2.0 * np.abs(a - c).max())
        assert ok(r0[0], r1[0], r2[0]) and ok(r0[2], r1[2], r2[2]) and ok(r0[1].toarray(), r1[1].toarray(), r2[1].toarray(), TOL_D)
        for k, v in r0[3].items():
            if k == "frame":
                h = r0[3]["has"]; nn = [q[h][:, :, 2] for q in (v, r1[3][k], r2[3][k])]
                assert h.any() and ok(*[q[:, :, None] * q[:, None, :] for q in nn]), k
            elif isinstance(v, np.ndarray):
                assert ok(v, r1[3][k], r2[3][k]), k
        st = r0[3]
    assert (st["kt"] > 0).any()
