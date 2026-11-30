"""The spacing of the cracks from the N-M interaction and the softening it gives: at a ratio of 1 both laws stay as the tension coupons fitted them."""
import numpy as np

from fesolver import microplane as mpl, recovery as rc, spacing as sp
from fesolver.cementitious2 import Cementitious2, response_crack

H, FT, GF, GC, ST = 15.0, 4.45, 0.95, 0.156, 40.7


def _c2(**kw):
    return Cementitious2(E=33500.0, nu=0.2, ft=FT, fc=-89.5, Gf=GF, fc0=-70.0, eps_cp=-0.002, wd=-0.5, Gf_crack=GC, **kw)


def _uniaxial(mat, sr, e=0.003, Lt=26.4):
    n = 1; eps = np.zeros((n, 6)); eps[:, 0] = e; frame = np.broadcast_to(np.eye(3), (n, 3, 3)).copy(); z = np.zeros((n, 3))
    return response_crack(eps, mat, np.full(n, Lt), np.full(n, Lt), frame, np.zeros(n, bool), z, z, sr=sr)[0][0, 0]


def test_envelope_is_the_law_of_the_tension_coupons_at_ratio_one():
    w = np.linspace(0.0, 1.2, 200); wc, wcf = 5.14 * GF / FT, 5.14 * GC / FT
    assert np.allclose(sp.envelope(w, wc, wcf, 1.0), sp.hordijk(w / wc))
    e = sp.envelope(w, wc, wcf, 0.37); assert e[0] == 1.0 and np.all(np.diff(e) <= 1e-12) and e[-1] > 0.05


def test_ratio_is_eq18_within_its_bounds():
    a = sp.lever(H, 7.5, 12.95, 100.0, 33500.0, 110000.0); W = H * H / 6.0
    assert sp.ratio(0.0, FT, H, 0.0, a, ST) == 1.0
    m = 0.2 * FT * W; assert abs(sp.ratio(m, FT, H, 0.0, a, ST) - (1.0 - m * (1.0 / W - 1.0 / (a * H)) / FT)) < 1e-12
    assert abs(sp.ratio(10.0 * FT * W, FT, H, 0.0, a, ST) - H / ST) < 1e-12
    assert sp.ratio(10.0 * FT * W, FT, H, -6.5, 0.8, ST) == 0.0, "rovings in the compression zone keep no stiffening"


def test_elements_take_the_moment_of_a_linear_stress_and_keep_the_lowest_ratio():
    X = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, H]]); z = (np.arange(9) + 0.5) / 9 * H; dV = np.full((1, 9), H / 9); sig = np.zeros((1, 9, 6))
    e = sp.Elements(X, np.zeros((1, 6), int), z[None, :], dV, FT, H, 7.5, 6.8, ST); sig[0, :, 0] = (H / 2 - z) / (H / 2) * 2.0
    exact = 2.0 * H * H / 6.0
    assert abs(e.moment(sig)[0] - exact) < 0.02 * exact
    r1 = e.update(sig)[0]; r2 = e.update(0.0 * sig)[0]; assert r1 < 1.0 and r2 == r1


def test_cementitious2_stays_at_ratio_one_and_falls_below_it():
    m = _c2(); e_ = 0.003
    plain = response_crack(np.array([[e_, 0, 0, 0, 0, 0.0]]), Cementitious2(E=33500.0, nu=0.2, ft=FT, fc=-89.5, Gf=GF, fc0=-70.0, eps_cp=-0.002, wd=-0.5), np.full(1, 26.4), np.full(1, 26.4), np.broadcast_to(np.eye(3), (1, 3, 3)).copy(), np.zeros(1, bool), np.zeros((1, 3)), np.zeros((1, 3)))[0][0, 0]
    assert abs(_uniaxial(m, np.ones(1)) - plain) < 1e-6 and _uniaxial(m, np.full(1, 0.37)) < 0.75 * plain


def test_m7_is_capped_only_below_ratio_one_with_a_spd_secant():
    m = mpl.M7(E=33500.0, nu=0.2, fc=89.5, k1=2.73e-4, c17=0.543, h0=99.0, cap_fc=89.5, ts_ft=FT, ts_wc=5.14 * GF / FT, ts_wcf=5.14 * GC / FT)
    eps = np.array([[0.002, -0.0004, -0.0004, 0.0, 0.0, 0.0]]); st = mpl.new_state_m7(1)
    h = np.full(1, 26.4); s0, _, _ = mpl.response_m7(eps, st, m, h=h); m.sr_elem = np.ones(1); s1, _, _ = mpl.response_m7(eps, st, m, h=h)
    assert np.allclose(s0, s1)
    m.sr_elem = np.full(1, 0.2); s2, D, new = mpl.response_m7(eps, st, m, h=h)
    w = (new["e1"][0] - FT / 33500.0) * 26.4; lim = FT * sp.envelope(w, m.ts_wc, m.ts_wcf, 0.2)
    if s0[0, 0] > lim:
        assert abs(s2[0, 0] - lim) < 1e-6
    assert np.linalg.eigvalsh(0.5 * (D[0] + D[0].T)).min() > 0.0


def test_recovery_takes_the_ratio():
    args = dict(E=33500.0, nu=0.2, ft=FT, fc=-89.5, Gf=GF, fc0=-70.0, eps_cp=-0.002, wd=-0.5, Gf_crack=GC)
    eps = np.array([[0.003, 0, 0, 0, 0, 0.0]]); a = rc.LawPoints("Cementitious2", args, np.full(1, 26.4)).step(eps)[0, 0]; b = rc.LawPoints("Cementitious2", args, np.full(1, 26.4)).step(eps, np.full(1, 0.37))[0, 0]
    assert b < 0.75 * a
