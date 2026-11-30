"""fesolver/gpu_m7.py (FE_DEVICE=gpu, stage 3) against microplane.response_m7 on its compiled path: the same stress, secant matrix and
history on random strain paths that load, crack, crush and unload (the generator of tests/test_fe_kernels.py), with and without the band
scaling, and with k1, c17, h0 and the strength factor per point. Warp runs on the device of FE_WARP_DEVICE (the CPU on the Mac)."""
import numpy as np
import pytest

warp = pytest.importorskip("warp")

from fesolver import fe_kernels as fk
from fesolver import gpu_m7
from fesolver import microplane as mpl
from fesolver import warp_kernels as wk

TOL = 1e-12                     # relative to the largest entry of each quantity


def paths(n, steps, scale, seed):
    """Random strain paths (steps, n, 6): a ramp with a random direction, then partial unloading (tests/test_fe_kernels.py)."""
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(n, 6))
    d[:, :3] += rng.normal(0.3, 0.5, size=(n, 3))
    t = np.r_[np.linspace(0, 1, steps - 3), [0.7, 0.4, 0.9]]
    return t[:, None, None] * scale * d[None]


def material(n, scaled, scatter, seed=7):
    """M7 as nlrun builds it (k1, c17, h0 per element from module_calibration.m7_field), without the compression envelope."""
    m = mpl.M7(E=24000.0, nu=0.2, k1=2.4e-4, c17=0.9, h0=22.5 if scaled else None, fc=68.2)
    if scatter:
        rng = np.random.default_rng(seed)
        m.k1 = 2.4e-4 * rng.uniform(0.95, 1.05, n)
        m.c17 = 0.9 * rng.uniform(0.95, 1.05, n)
        m.ft_factor = rng.uniform(0.8, 1.2, n)
        if scaled:
            m.h0 = rng.uniform(20.0, 25.0, n)
    return m


def close(a, b, tol=TOL):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    assert a.shape == b.shape
    return np.abs(a - b).max() <= tol * max(np.abs(a).max(), 1e-300)


@pytest.mark.parametrize("scaled,scatter", [(False, False), (True, False), (True, True)])
def test_m7_path(scaled, scatter):
    assert fk.FAST, "the reference of the device law is the compiled path of response_m7"
    n = 600
    m = material(n, scaled, scatter)
    assert gpu_m7.supported(m)
    rng = np.random.default_rng(11)
    h = rng.uniform(10.0, 30.0, n)
    dev = gpu_m7.DeviceM7(wk.device())
    st_cpu = mpl.new_state_m7(n)
    st_dev = mpl.new_state_m7(n)
    softened = 0
    for eps in paths(n, 14, 3e-3, 5):
        s0, D0, n0 = mpl.response_m7(eps, st_cpu, m, h=h, want_D=True)
        s1, D1, n1 = dev.response_m7(eps, st_dev, m, h=h, want_D=True)
        assert close(s0, s1), np.abs(s0 - s1).max()
        assert close(D0, D1), np.abs(D0 - D1).max()
        for q in ("eps0", "sN", "sL", "sM", "eN_pos", "eN_neg", "sV", "zeta", "e3", "e1"):
            assert close(n0[q], n1[q]), q
        st_cpu = n0
        st_dev = n1
        E_el = mpl.elastic_matrix(m)[0, 0]
        softened = max(softened, int((D0[:, 0, 0] < 0.5 * E_el).sum()))
    assert softened > n // 10                               # the path softens a good part of the points
    assert (st_cpu["eN_pos"] > 0).any() and (st_cpu["eN_neg"] < 0).any()


def test_m7_without_matrix():
    n = 200
    m = material(n, True, False)
    eps = paths(n, 6, 2e-3, 3)[-1]
    st = mpl.new_state_m7(n)
    s0, D0, n0 = mpl.response_m7(eps, st, m, h=np.full(n, 15.0), want_D=False)
    s1, D1, n1 = gpu_m7.DeviceM7(wk.device()).response_m7(eps, st, m, h=np.full(n, 15.0), want_D=False)
    assert D0 is None and D1 is None
    assert close(s0, s1)


def test_supported():
    m = material(10, True, False)
    assert gpu_m7.supported(m)
    m.cap_fc = 68.2                                         # the compression envelope stays on the CPU
    assert not gpu_m7.supported(m)
    m = material(10, True, False)
    m.ts_ft, m.sr_elem = 2.0, np.ones(10)                   # the spacing law too
    assert not gpu_m7.supported(m)
    m = material(10, True, False)
    m.k2 = np.full(10, 110.0)                               # a constant per point: the uncompiled path
    assert not gpu_m7.supported(m)
