"""The device path of nonlinear.solve (FE_DEVICE=gpu) for the features of 28 Nov 2026 (user, 28 Nov 2026: "the whole simulation need
to run on two versions, complete on CPU or complete on GPU"): against the CPU path of the same structure (the compiled blocks of
fe_struct, FE_STRUCT_MIN_DOFS=0 as the job scripts set it), Warp on FE_WARP_DEVICE (the CPU on the Mac), the factorisation on the CPU
(FE_LINSOLVE=direct; cuDSS on the cluster).

  band="point"     the crack band per Gauss point in the device laws (gpu_c2 Lt_pt / sc_pt, gpu_m7 h per point): the cracking Hex27
                   beam of test_gpu_newton_hex27, C2 with the projected and the volume band, M7
  bond="slip"      the bond springs on the device (gpu_members.DeviceBond), the slip dofs in the roving pieces (gpu_rovings): the
                   pull-out of test_bond_slip, the Hex27 beam with bond-slip rovings and compression="elastic"
  control          "indirect" and "arclength" on the snap-back bar of test_path_following: the same curve as the CPU path up to the
                   increment where a perturbation of 1e-15 of the geometry already moves the CPU path itself (the path past the
                   snap-back is that sensitive), and the device run follows the closed form of the snap-back
  joint matched    MatchedContact (augmented Lagrangian, the augment hook) and Unilateral rows with a linear member Kx on the two
                   blocks of test_joint_matched under an eccentric load (rows open and closed): the rows evaluated on the host with
                   their matrix scattered on the device (the default placement until the H100 profile decides), and with
                   FE_DEVICE_PLACE=springs:gpu the rows, Kx and the augment step in the kernels of gpu_members

and the kernels one by one against the host classes (BondMember with the elastic unloading, Unilateral / MatchedContact rows, Kx,
the C2 law with a band per point, the rovings with compression="elastic").

On CUDA the atomic sums have no fixed order: the curves agree to 1e-7 of the peak there (as test_gpu_newton_hex27), 1e-9 and the same
iteration counts on the Warp CPU device."""
import numpy as np
import pytest
import scipy.sparse as sp

wp = pytest.importorskip("warp")

from fesolver import cementitious2 as c2m  # noqa: E402
from fesolver import fe_struct as fs  # noqa: E402
from fesolver import gpu_c2  # noqa: E402
from fesolver import gpu_members as gmb  # noqa: E402
from fesolver import gpu_rovings as gr  # noqa: E402
from fesolver import hex27 as h27  # noqa: E402
from fesolver import microplane as mpl  # noqa: E402
from fesolver import nonlinear as nl  # noqa: E402
from fesolver import warp_kernels as wk  # noqa: E402
from fesolver.cementitious2 import Cementitious2  # noqa: E402

import test_gpu_newton_hex27 as B27  # noqa: E402
import test_joint_matched as JM  # noqa: E402
import test_path_following as PF  # noqa: E402

pytestmark = pytest.mark.skipif(not fs.FAST, reason="the reference path is set (FE_STRUCT or FE_KERNELS = reference)")
CUDA = wk.device().is_cuda
TOL = 1e-7 if CUDA else 1e-9


def _env(monkeypatch, device):
    for k in B27.KEYS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(fs, "MIN_DOFS", 0)
    monkeypatch.setenv("FE_DEVICE", device)
    monkeypatch.setenv("FE_LINSOLVE", "direct")


def _same(a, b, n=None, iters=True):
    """The reactions of the two runs to TOL of the peak (the first n entries), the device run on the device path."""
    assert "device" not in a["hist"] and "device" in b["hist"]
    Fa, Fb = np.array(a["hist"]["reaction"]), np.array(b["hist"]["reaction"])
    n = len(Fa) if n is None else n
    assert len(Fa) >= n and len(Fb) >= n
    d = np.abs(Fb[:n] - Fa[:n]).max() / np.abs(Fa).max()
    assert d <= TOL, d
    if iters and not CUDA:
        assert a["hist"]["iters"][:n] == b["hist"]["iters"][:n]
    return d


def _c2(band="volume"):
    return Cementitious2(E=30000.0, nu=0.2, ft=3.0, fc=-40.0, Gf=0.1, wd=-0.5, fc0=-30.0, eps_cp=-0.002, fc_red=None,
                         crush_kills_tension=False, band=band)


# ------------------------------------------------------------------------------------------------ band="point"
def _beam(monkeypatch, device, law, band, reinf=None):
    _env(monkeypatch, device)
    X, H = B27._beam27()
    T, keep, slaves, Wf, g = B27._tied(X, len(X) * 3)
    rd = np.flatnonzero(np.abs(g) > 0)
    rf = B27._rovings(X, H) if reinf is None else reinf(X, H)
    return nl.solve(X, H, law, {}, constraint=dict(T=T, g=g), reaction_fn=lambda f, lam: float(f[rd].sum()), reinf=rf, n_steps=4,
                    max_iter=40, tol=1e-4, implicit=True, update_tangent=True, ngp=27, element="HEX27", log=lambda s: None, band=band)


@pytest.mark.parametrize("law", ["projected", "volume", "m7"])
def test_point_band_on_the_device(monkeypatch, law):
    mk = (lambda: mpl.M7(E=24000.0, nu=0.2, k1=2.4e-4, c17=0.9, h0=22.5, fc=68.2)) if law == "m7" else (lambda: _c2(law))
    a = _beam(monkeypatch, "cpu", mk(), "point")
    b = _beam(monkeypatch, "gpu", mk(), "point")
    e = _beam(monkeypatch, "cpu", mk(), "element")
    assert b["hist"]["device"]["calls_law_device"] > 0                       # the law ran on the device
    _same(a, b)
    Fa, Fe = np.array(a["hist"]["reaction"]), np.array(e["hist"]["reaction"])
    assert np.abs(Fa - Fe).max() > 1e-4 * np.abs(Fe).max()                    # the band per point is not the band per element


def test_c2_kernel_with_a_band_per_point():
    """gpu_c2 with Lt_pt / sc_pt against response_crack with the band of every point and the corners scaled as
    nonlinear.internal_and_tangent scales them (band="point")."""
    import test_gpu_c2 as TC
    rng = np.random.default_rng(5)
    T, k = 40, 3
    eps, Q, has, kt, kc, Lt, Xe = TC.random_points(rng, T, k)
    Lp = rng.uniform(2.0, 9.0, k * T)
    sc = rng.uniform(0.3, 0.6, k * T)
    for nodes in (False, True):
        mat = c2m.Cementitious2()
        Xs = np.concatenate([Xe] * k) * sc[:, None, None] if nodes else None
        ref = c2m.response_crack(eps, mat, Lp, Lp, Q, has, kt, kc, Xe=Xs, consistent=False)
        out = gpu_c2.DeviceC2(wk.device(), T, Xe if nodes else None).response_crack(eps, mat, Lt, Q, has, kt, kc, Lt_pt=Lp,
                                                                                     sc_pt=sc if nodes else None)
        assert np.allclose(out[0], ref[0], rtol=1e-8, atol=1e-9 * np.abs(ref[0]).max())
        assert np.allclose(out[1], ref[1], rtol=1e-8, atol=1e-9 * np.abs(ref[1]).max())
        assert np.allclose(out[2], ref[2], rtol=1e-8, atol=1e-14)


# ------------------------------------------------------------------------------------------------ bond="slip"
AR, ER = 1.85, 105000.0


def _pullout(monkeypatch, device):
    _env(monkeypatch, device)
    Lb, H = 40.0, 20.0
    law = nl.BondLaw(T_max=20.0, s_1=0.05, s_2=0.1, s_3=1.0, T_f=0.3)
    X, Hx = h27.box_mesh(Lb, H, H, 4, 1, 1)
    bars = [(np.array([0.0, H / 2, H / 2]), np.array([Lb, H / 2, H / 2]), AR, "warp")]
    rf = nl.Reinforcement(X, Hx, bars, E_r=ER, f_y=1e6, eps_y=1e6 / ER, step=2.0, element="HEX27", pieces="host", bond="slip", bond_law=law)
    rf.attach(3 * len(X))
    d0 = int(rf.slip_dofs[np.argmin(rf.xyz[:, 0])])
    return nl.solve(X, Hx, _c2(), {d: 0.0 for d in range(3 * len(X))}, {d0: -1.2}, reinf=rf, n_steps=60, ngp=27, element="HEX27",
                    implicit=True, update_tangent=True, tol=1e-6, max_iter=100, log=lambda s: None)


def test_pull_out_on_the_device(monkeypatch):
    calls = []
    orig = gmb.DeviceBond.add
    monkeypatch.setattr(gmb.DeviceBond, "add", lambda self, u, f: (calls.append(1), orig(self, u, f))[1])
    a = _pullout(monkeypatch, "cpu")
    assert not calls
    b = _pullout(monkeypatch, "gpu")
    assert len(calls) > 100                                                   # the bond forces came from the device
    _same(a, b)
    P = -np.array(b["hist"]["reaction"])
    assert abs(P[-1] - 0.3 * 20.0 * 40.0) < 1e-3 * P.max()                   # fully debonded: the friction over the embedment


def _slip_rovings(X, H):
    bars = [((5.0, y, 4.0), (195.0, y, 4.0), 1.8, "warp") for y in (8.0, 20.0, 32.0)] + [((5.0, 6.0, 3.0), (195.0, 34.0, 15.0), 0.7, "weft")]
    rf = nl.Reinforcement(X, H, bars, E_r=110000.0, f_y=1500.0, eps_y=1500.0 / 110000.0, step=10.0, element="HEX27", pieces="host",
                          bond="slip", bond_law=nl.BondLaw(T_max=5.0, s_1=0.02, s_2=0.05, s_3=0.5, T_f=0.3), compression="elastic")
    rf.fix_slip(0, 5.0)
    return rf


def test_bond_slip_beam_on_the_device(monkeypatch):
    a = _beam(monkeypatch, "cpu", _c2("projected"), "element", _slip_rovings)
    b = _beam(monkeypatch, "gpu", _c2("projected"), "element", _slip_rovings)
    _same(a, b)
    assert b["state"]["kt"].max() > 0


def test_bond_kernels_match_the_host_with_unloading():
    """DeviceBond against BondMember on slips over every branch (elastic, plateau, softening, friction, both signs) from committed
    states with a plastic slip and a largest slip (the elastic unloading of BondLaw)."""
    rng = np.random.default_rng(1)
    R = 500
    law = nl.BondLaw(T_max=12.0, s_1=0.04, s_2=0.1, s_3=0.8, T_f=0.25, A_ref=1.0)
    m = nl.BondMember(law, 3 * np.arange(R), rng.uniform(1.0, 6.0, R), 3 * R)
    m.s_hist = np.where(rng.random(R) < 0.6, rng.uniform(0.0, 1.2, R), 0.0)
    m.s_p = np.where(m.s_hist > law.s_1, rng.uniform(-0.5, 0.5, R) * m.s_hist, 0.0)
    u = np.zeros(3 * R)
    u[m.dofs] = rng.uniform(-1.3, 1.3, R) * np.where(rng.random(R) < 0.3, 0.05, 1.0)
    dev = wk.device()
    d = gmb.DeviceBond(m, dev)
    ud = wp.array(u, dtype=wp.float64, device=dev)
    f = wp.zeros(3 * R, dtype=wp.float64, device=dev)
    d.add(ud, f)
    f_ref = np.zeros(3 * R)
    m.add(u, f_ref)
    assert np.allclose(f.numpy(), f_ref, rtol=1e-13, atol=1e-12)
    assert np.allclose(d.stiff(ud).numpy(), m.stiff(u), rtol=1e-13, atol=0.0)
    s = u[m.dofs]
    el = np.abs(law.k0 * (s - m.s_p)) < law._yield(np.maximum(np.abs(s), m.s_hist))
    assert el.any() and (~el).any() and (np.abs(s) > law.s_3).any()
    m.commit(u)                                                                # a new committed state: copied at the next call
    f.zero_()
    d.add(ud, f)
    f_ref[:] = 0
    m.add(u, f_ref)
    assert np.allclose(f.numpy(), f_ref, rtol=1e-13, atol=1e-12)


def test_roving_compression_elastic_kernel():
    import test_gpu_rovings as TR
    r, u = TR._pieces(None)
    r.compression = "elastic"
    dev = wk.device()
    k = gr.DeviceRovings(r, dev).stiff(wp.array(u, dtype=wp.float64, device=dev)).numpy()
    assert np.allclose(k, r.stiff(u), rtol=1e-12, atol=0.0)
    assert (r.strain(u) < 0).any()


# ------------------------------------------------------------------------------------------------ path following
def _bar(monkeypatch, device, control, max_inc):
    _env(monkeypatch, device)
    X, Hx, m, fixed, pres = PF._bar()
    return nl.solve(X, Hx, m, fixed, pres, n_steps=30, control=control, arc=dict(max_inc=max_inc), **PF.KW)


@pytest.mark.parametrize("control,n_same", [("indirect", 30), ("arclength", 48)])
def test_path_following_on_the_device(monkeypatch, control, n_same):
    """The first n_same increments as on the CPU path. Beyond them a perturbation of the geometry by 1e-15 moves the CPU path itself
    by more than 1e-9 (measured 28 Nov 2026: indirect 2e-9 at increment 33, then 2e-2; arclength 9e-10 at 53, then 1e-5), so the
    two paths are compared up to there; the device run then follows the snap-back (the assertions of test_path_following)."""
    a = _bar(monkeypatch, "cpu", control, n_same)
    b = _bar(monkeypatch, "gpu", control, n_same if control == "arclength" else 60)
    _same(a, b, n=n_same)
    assert b["hist"]["device"]["solves"] >= 2 * b["hist"]["device"]["factors"] - 2     # two right-hand sides per factor
    if control == "indirect":
        h = b["hist"]
        F = np.array(h["reaction"]); U = np.array(h["lam"]) * PF.U_END; ok = np.array(h["arc_converged"])
        pk = int(np.argmax(F))
        assert abs(F.max() - PF.FTW * PF.A * PF.A) < 0.01 * PF.FTW * PF.A * PF.A
        assert (np.diff(U[pk:pk + 20]) < 0).sum() >= 15                       # the snap-back
        assert ok[pk + 1:][:20].all()


# ------------------------------------------------------------------------------------------------ joints and springs
def _blocks(monkeypatch, device, kind, place=None):
    _env(monkeypatch, device)
    if place:
        monkeypatch.setenv("FE_DEVICE_PLACE", place)
    E, b, N = 30000.0, 120.0, 6000.0
    X, H, H1, H2, pairs, Q_up, n1 = JM._two_blocks(b=b, d=20.0, t_lo=20.0, t_up=20.0, nx=12, ny=1, nz=1)
    n = 3 * len(X)
    ztop = X[:, 2].max()
    line = np.where(np.isclose(X[:, 2], ztop) & np.isclose(X[:, 0], b / 2 + b / 3, atol=1e-9))[0]
    f = np.zeros(n)
    f[3 * line + 2] = -N / len(line)
    bottom = np.where(np.isclose(X[:, 2], 0.0))[0]
    fixed = {int(d): 0.0 for d in np.unique(np.concatenate([3 * bottom, 3 * bottom + 2, 3 * np.arange(len(X)) + 1, [3 * int(line[0])]]))}
    rho = 10.0 * E / (b / 12)
    if kind == "matched":
        con = JM._contact(X, pairs, Q_up, n, rho, tol_p=1e-6)
    else:
        w = JM.lobatto_weights(X, Q_up)
        nrm = np.array([0.0, 0.0, -1.0])
        v = np.stack([np.tile(nrm, (len(pairs), 1)), np.tile(-nrm, (len(pairs), 1))], axis=1)
        con = nl.Unilateral(n, pairs, v, rho * np.array([w[int(s)] for s in pairs[:, 0]]))
    top = np.where(np.isclose(X[:, 2], ztop))[0]
    Kx = sp.csr_matrix((np.full(len(top), 50.0), (3 * top, 3 * top)), shape=(n, n))     # a linear member: soft springs on the top
    r = nl.solve(X, H, _c2("projected"), fixed, fext=f, extra=dict(n=0, K=Kx, springs=[con]), n_steps=4, ngp=27, element="HEX27",
                 implicit=True, update_tangent=True, tol=1e-6, max_iter=60, log=lambda s: None, reaction_dofs=3 * bottom + 2)
    return r, con


@pytest.mark.parametrize("place", [None, "springs:gpu"])
@pytest.mark.parametrize("kind", ["matched", "unilateral"])
def test_contact_rows_on_the_device(monkeypatch, kind, place):
    calls = []
    orig = gmb.DeviceRows.add
    monkeypatch.setattr(gmb.DeviceRows, "add", lambda self, u, f: (calls.append(1), orig(self, u, f))[1])
    a, ca = _blocks(monkeypatch, "cpu", kind)
    assert not calls
    b, cb = _blocks(monkeypatch, "gpu", kind, place)
    assert bool(calls) == (place is not None)                                 # the rows on the device only when placed there
    _same(a, b)
    fa, fb = ca.force(a["u"]), cb.force(b["u"])
    assert (fa == 0).sum() == (fb == 0).sum() > 0 and (fa > 0).sum() > 0      # the same rows open and closed
    assert np.abs(fa - fb).max() <= TOL * fa.max()
    if kind == "matched":
        assert len(cb.log) == len(ca.log) > 0                                  # the same augmentations
        assert np.allclose(cb.lam, ca.lam, rtol=0, atol=TOL * ca.lam.max())


def test_row_and_linear_kernels_match_the_host():
    rng = np.random.default_rng(2)
    n, R, m = 600, 300, 4
    nodes = rng.integers(-1, n // 3, size=(R, m))
    v = rng.standard_normal((R, m, 3))
    u = rng.standard_normal(n) * 1e-2
    dev = wk.device()
    ud = wp.array(u, dtype=wp.float64, device=dev)
    rows = [nl.Unilateral(n, nodes, v, rng.uniform(1.0, 9.0, R), g0=np.where(rng.random(R) < 0.3, 0.01, 0.0))]
    mc = JM.MatchedContact(n, nodes, v, rng.uniform(1.0, 5.0, R), 400.0, g0=np.zeros(R))
    mc.lam = np.where(rng.random(R) < 0.5, rng.uniform(0.0, 3.0, R), 0.0)
    rows.append(mc)
    for mem in rows:
        d = gmb.DeviceRows(mem, dev)
        f = wp.zeros(n, dtype=wp.float64, device=dev)
        d.add(ud, f)
        f_ref = np.zeros(n)
        mem.add(u, f_ref)
        assert np.allclose(f.numpy(), f_ref, rtol=1e-12, atol=1e-12 * np.abs(f_ref).max())
        assert np.array_equal(d.stiff(ud).numpy(), mem.stiff(u))
        cl = mem.closed(u)
        assert cl.any() and (~cl).any()
    p, lam_new = gmb.DeviceRows(mc, dev).trial(ud)
    assert np.allclose(p, mc.overlap(u), rtol=1e-12, atol=1e-15)
    assert np.allclose(lam_new, np.maximum(mc.trial(u), 0.0), rtol=1e-12, atol=1e-12)
    K = sp.random(n, n, density=0.01, random_state=3, format="csr")
    f = wp.zeros(n, dtype=wp.float64, device=dev)
    gmb.DeviceLinear(K, dev).add(ud, f)
    assert np.allclose(f.numpy(), K @ u, rtol=1e-12, atol=1e-15)


# ------------------------------------------------------------------------------------------------ no silent CPU fallback
def test_device_runs_that_cannot_be_on_the_device_are_refused(monkeypatch):
    """FE_DEVICE=gpu runs on the device or raises, naming the reason (coordinator, 28 Nov 2026): the consistent tangent, a law without
    a device kernel, the gradual rupture of the rovings (the dofs below MIN_DOFS: test_gpu_newton_hex27; the geometric nonlinearity
    is refused on the Hex27 mesh before, Hex20NotSupported)."""
    X, H = B27._beam27()
    T, keep, slaves, Wf, g = B27._tied(X, len(X) * 3)
    kw = dict(constraint=dict(T=T, g=g), n_steps=1, max_iter=5, tol=1e-3, implicit=True, update_tangent=True, ngp=27, element="HEX27",
              log=lambda s: None)
    _env(monkeypatch, "gpu")
    with pytest.raises(ValueError, match="tangent='consistent'"):
        nl.solve(X, H, _c2(), {}, tangent="consistent", **kw)
    with pytest.raises(ValueError, match="no device kernel"):
        nl.solve(X, H, nl.Elastic(30000.0, 0.2), {}, **kw)
    rf = B27._rovings(X, H)
    rf.rupture_w = 0.5
    with pytest.raises(ValueError, match="rupture_w"):
        nl.solve(X, H, _c2(), {}, reinf=rf, **kw)
    _env(monkeypatch, "cpu")                                                   # the CPU path runs all of them as before
    r = nl.solve(X, H, nl.Elastic(30000.0, 0.2), {}, **kw)
    assert "device" not in r["hist"]
