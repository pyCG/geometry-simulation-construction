"""fesolver/gpu_c2.py (FE_DEVICE=gpu, stage 2) against cementitious2.response_crack: the same stress, matrix and histories for random
points, uncracked and cracked, with and without the element nodes (projected crack band), the per-element strength and spacing ratio,
both secant forms, frozen and not, and crushed points. Warp runs on the device of FE_WARP_DEVICE (the CPU on the Mac)."""
import numpy as np
import pytest

warp = pytest.importorskip("warp")

from fesolver import cementitious2 as c2
from fesolver import gpu_c2
from fesolver import warp_kernels as wk


def random_points(rng, T, k):
    """k points of T elements, stacked point by point: strains from small to cracking and crushing, half of them with a fixed frame."""
    n = k * T
    scale = rng.choice([1e-5, 1e-4, 1e-3, 5e-3], size=(n, 1))
    eps = rng.standard_normal((n, 6)) * scale
    Q, _ = np.linalg.qr(rng.standard_normal((n, 3, 3)))
    has = rng.random(n) < 0.5
    kt = np.where(rng.random((n, 3)) < 0.4, rng.uniform(0.0, 2e-3, (n, 3)), 0.0)
    kt[~has, 2] = 0.0                                # a point without a frame has not cracked in its largest direction
    kc = np.where(rng.random((n, 3)) < 0.4, -rng.uniform(0.0, 6e-3, (n, 3)), 0.0)
    Lt = rng.uniform(5.0, 15.0, T)
    Xe = rng.uniform(0.0, 12.0, (T, 10, 3))
    return eps, Q, has, kt, kc, Lt, Xe


def compare(mat, eps, Q, has, kt, kc, Lt, Xe, T, k, freeze, ft=None, sr=None):
    ref = c2.response_crack(eps, mat, np.concatenate([Lt] * k), np.concatenate([Lt] * k), Q, has, kt, kc, freeze=freeze,
                            ft=None if ft is None else np.concatenate([ft] * k),
                            Xe=None if Xe is None else np.concatenate([Xe] * k), consistent=False,
                            sr=None if sr is None else np.concatenate([sr] * k))
    dev = gpu_c2.DeviceC2(wk.device(), T, Xe)
    out = dev.response_crack(eps, mat, Lt, Q, has, kt, kc, freeze=freeze, ft=ft, sr=sr, want=True)
    sig_s = np.abs(ref[0]).max()
    assert np.allclose(out[0], ref[0], rtol=1e-8, atol=1e-9 * sig_s), np.abs(out[0] - ref[0]).max()
    D_s = np.abs(ref[1]).max()
    assert np.allclose(out[1], ref[1], rtol=1e-8, atol=1e-9 * D_s), np.abs(out[1] - ref[1]).max()
    assert np.allclose(out[2], ref[2], rtol=1e-8, atol=1e-14)
    assert np.allclose(out[3], ref[3], rtol=1e-8, atol=1e-14)
    assert np.array_equal(out[5], ref[5])
    # the frames: the same axes, each up to its sign
    dots = np.abs(np.einsum("nri,nri->ni", out[4], ref[4]))
    assert np.allclose(dots, 1.0, atol=1e-8)


@pytest.mark.parametrize("form", ["sqrt", "compliance"])
@pytest.mark.parametrize("freeze", [False, True])
@pytest.mark.parametrize("nodes", [False, True])
def test_c2_device_matches_cpu(form, freeze, nodes):
    rng = np.random.default_rng(3)
    T, k = 50, 4
    eps, Q, has, kt, kc, Lt, Xe = random_points(rng, T, k)
    mat = c2.Cementitious2(form=form)
    compare(mat, eps, Q, has, kt, kc, Lt, Xe if nodes else None, T, k, freeze)


def test_c2_device_strength_spacing_and_crushing():
    rng = np.random.default_rng(4)
    T, k = 60, 4
    eps, Q, has, kt, kc, Lt, Xe = random_points(rng, T, k)
    kc[: T] = -1e-2                                   # crushed points: past the rule in every direction
    ft = rng.uniform(1.5, 3.0, T)
    sr = rng.uniform(0.3, 1.0, T)
    for crush_at in ("elastic", "peak"):
        mat = c2.Cementitious2(Gf_crack=8e-5, crush_at=crush_at, c_ts=0.05)
        compare(mat, eps, Q, has, kt, kc, Lt, Xe, T, k, False, ft=ft, sr=sr)
        compare(mat, eps, Q, has, kt, kc, Lt, None, T, k, False, ft=ft, sr=None)
