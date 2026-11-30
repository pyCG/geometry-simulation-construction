"""fesolver/gpu_rovings.py against nonlinear.Reinforcement on random pieces whose strains cross every branch of the law
(compression, elastic, plateau, rupture now, broken before; perfect bond and the band chord with tp). Warp on FE_WARP_DEVICE (the
CPU on the Mac)."""
import numpy as np
import pytest

wp = pytest.importorskip("warp")

from fesolver import nonlinear as nl  # noqa: E402
from fesolver import gpu_rovings as gr  # noqa: E402
from fesolver import warp_kernels as wk  # noqa: E402


def _pieces(tp, seed=0, P=400, m=60, n=900):
    rng = np.random.default_rng(seed)
    r = object.__new__(nl.Reinforcement)
    r.n_pieces = P
    r.n = n
    r.fi = rng.integers(0, n, size=(P, m))
    r.fw = rng.standard_normal((P, m)) * 0.1
    r.L = rng.uniform(5.0, 10.0, P)
    r.A = rng.uniform(0.6, 1.9, P)
    r.E_r, r.f_y, r.eps_y = 123880.0, 1150.0, 1150.0 / 123880.0
    r.eps_u = r.eps_y * 1.01
    r.residual = 0.01
    r.tp = tp
    r.implicit_rupture = True
    r.rupture_w = 0.0                                  # the drop of before (no gradual rupture), the only one on the device
    r.gnl = False
    r.bond_member = None                               # the bond of nonlinear.Reinforcement (bond="slip", 28 Nov 2026) off: perfect bond
    r.compression = "soft"                             # the matrix of a compressed piece as before (1e-3 E_r; "elastic" since 28 Nov 2026)
    r.broken = rng.random(P) < 0.1
    # displacements that put the piece strains from -2 eps_y to 3 eps_y
    target = rng.uniform(-2.0, 3.0, P) * r.eps_y
    u = rng.standard_normal(n) * 1e-3
    e0 = (u[r.fi] * r.fw).sum(1) / r.L
    scale = np.where(np.abs(e0) > 0, target / np.where(e0 == 0, 1, e0), 0.0)
    u = u * np.median(np.abs(scale))
    return r, u


@pytest.mark.parametrize("tp", [None, 4.0])
def test_force_and_stiffness_match_the_host(tp):
    r, u = _pieces(tp)
    dev = wk.device()
    d = gr.DeviceRovings(r, dev)
    ud = wp.array(u, dtype=wp.float64, device=dev)
    f_ref = np.zeros(r.n)
    r.add(u, f_ref)
    f = wp.zeros(r.n, dtype=wp.float64, device=dev)
    d.add(ud, f)
    assert np.allclose(f.numpy(), f_ref, rtol=1e-12, atol=1e-9 * np.abs(f_ref).max())
    k = d.stiff(ud).numpy()
    assert np.allclose(k, r.stiff(u), rtol=1e-12, atol=0.0)
    e = r.strain(u)
    assert (e < 0).any() and ((e > 0) & (r.eps_max(e) < r.eps_y)).any() and r.broken.any()
    if tp is None:                                  # with the bond the chord caps the strain below eps_u at these displacements
        assert (r.eps_max(e) > r.eps_u).any()
