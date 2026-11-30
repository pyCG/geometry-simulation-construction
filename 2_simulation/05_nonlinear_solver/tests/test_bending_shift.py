"""The section behind the shift of the bending curve: the cracked section of Eq. (5), the straight line of Eq. (7) against the integrated curve, and the height of the textile."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "03_material_calibration" / "outputs"))   # the calibration scripts of stage 03
import bending_shift as bs  # noqa: E402


def test_cracked_section_is_in_equilibrium():
    for z in bs.Z_R:
        c = bs.cracked(z); assert abs(bs.B * bs.E_C * c["c"] ** 2 / 2 - bs.A_F * 110000.0 * (c["d"] - c["c"])) < 1e-6 * bs.A_F * 110000.0
    assert abs(bs.cracked(7.5)["s"] - 19.9) < 0.1 and bs.cracked(1.0)["s"] > 3.5 * bs.cracked(7.5)["s"] > 300 * bs.cracked(14.0)["s"]


def test_line_with_a_constant_moment_has_the_slope_and_intercept_of_eq7():
    EI, M0, L = 5e7, 2e4, bs.L; u = np.linspace(0.0, L / 2, 200001)
    for F in (800.0, 1600.0):
        w = np.trapezoid((F * u / 2 - M0) / EI * u, u)
        assert abs(F - (6 * M0 / L + 48 * EI / L ** 3 * w)) < 1e-3 * F


def test_height_moves_the_slope_and_not_the_intercept():
    F0 = {}
    for z in (6.5, 7.5, 8.5):
        w, F = bs.curve(z_r=z); k = (w >= 4) & (w <= 10); F0[z] = np.polyfit(w[k], F[k], 1)[1]
    assert max(F0.values()) / min(F0.values()) < 1.1


def test_shorter_spacing_lowers_the_curve():
    w1, F1 = bs.curve(); w2, F2 = bs.curve(beta=15.0 / bs.S_T)
    assert np.interp(10.0, w2, F2) < 0.8 * np.interp(10.0, w1, F1)


def test_spacing_ratio_holds_neither_bond_nor_strength():
    for f_t in (3.0, 4.45, 6.0):
        t = bs.transfer(dict(bs.COMMON, f_t=f_t)); assert abs(1.0 - t["M_ct"] / t["M_x"] - bs.H / (6.0 * t["a_r"])) < 1e-12
    assert abs(bs.transfer()["s_B"] - 15.0) < 0.1


def test_failure_closed_form_against_layers():
    t = bs.transfer(); y = (np.arange(20000) + 0.5) / 20000 * t["c"]; e = np.minimum(bs.EPS_C2 * y / t["c"] / bs.EPS_C2, 1.0); sg = bs.F_C * (2 * e - e * e)
    C = bs.B * sg.sum() * t["c"] / 20000; lever = (sg * (t["c"] - y)).sum() / sg.sum()
    assert abs(C - t["T"]) < 1e-3 * t["T"] and abs(lever - 3.0 * t["c"] / 8.0) < 1e-3 and abs(t["T"] - bs.A_F * bs.COMMON["E_r"] * bs.EPS_C2 * (7.5 - t["c"]) / t["c"]) < 1e-6 * t["T"]


def test_blind_curve_ends_at_the_crushing_of_the_closed_form():
    w, F = bs.blind(bs.COMMON); t = bs.transfer(); assert t["mode"] == "crushing" and abs(F[-1] - t["F_u"]) < 0.05 * t["F_u"] and 30.0 < w[-1] < 45.0


def test_tangent_of_the_section_at_n0_is_eq14b():
    p = bs.COMMON; S = bs.path(p, 7.5, 1.0, bs.L_T); k, M = S["k"], S["M"]
    for kk in (4e-4, 8e-4):
        i = int(np.argmin(abs(k - kk))); e = S["e0"][i] + k[i] * bs.Y; d = 1e-7; ds = (bs.sigma_c(e + d, p["f_t"], p["G_F"], 1.0, bs.L_T) - bs.sigma_c(e - d, p["f_t"], p["G_F"], 1.0, bs.L_T)) / (2 * d)
        Af = bs.A_F * p["E_r"]; yb = bs.B * bs.DY * (ds * bs.Y).sum() / (bs.B * bs.DY * ds.sum() + Af)
        assert abs((bs.B * bs.DY * (ds * (bs.Y - yb) ** 2).sum() + Af * yb ** 2) / ((M[i + 1] - M[i - 1]) / (k[i + 1] - k[i - 1])) - 1.0) < 0.02


def test_the_gradient_lifts_the_first_peak_above_the_elastic_force():
    w, F = bs.blind(bs.COMMON); i = int(np.argmax(np.diff(F) < 0)); assert 1.4 < F[i] / bs.transfer()["F_ct"] < 1.8

