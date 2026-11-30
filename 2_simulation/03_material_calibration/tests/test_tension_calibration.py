"""The calibration on the tension coupons (outputs/tension_calibration.py): the point law, the rule that keeps the force from
falling after the cracking, the trust-region search on a coupon of known parameters, and, with the laboratory data, the
sets of record of the PhD (3 Nov 2026), read from WB_LAB_DATA: no test values in this repository."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

import tension_calibration as tc
from conftest import needs_lab

#: the tension coupon of the LC3 campaign: 100 x 15 mm, 7 rovings of 1.85 mm^2; E and f_c as measured (project.json)
COUPON = SimpleNamespace(E=33500.0, f_c=89.5, nu=0.2, A_c=1500.0, A_f=7 * 1.85)


def test_hordijk_starts_at_one_and_closes_at_w_c():
    assert tc.hordijk(0.0) == pytest.approx(1.0) and abs(tc.hordijk(1.0)) < 1e-14
    x = np.linspace(0.0, 1.0, 201); assert np.all(np.diff(tc.hordijk(x)) <= 1e-15)


def test_cementitious2_point_law_is_elastic_to_f_t_then_softens():
    f_t, G_F = 4.45, 0.95; e_cr = f_t / COUPON.E; w_c = 5.14 * G_F / f_t
    eps = np.linspace(0.0, 1.05 * w_c / tc.BAND, 4001); s = tc.sigma_c2(COUPON, f_t, G_F, eps)
    el = eps <= e_cr
    assert np.allclose(s[el], COUPON.E * eps[el]) and s.max() <= f_t + 1e-9 and np.all(np.diff(s[~el]) <= 1e-12) and s[-1] < 0.01 * f_t


def test_no_fall_of_the_force_above_the_bound_on_G_F():
    """G_F >= 1.354 A_c f_t^2 l_b / (A_f E_r): above it the rovings take the softening of the concrete, well below it the force falls."""
    f_t, E_r = 4.45, 110000.0; bound = 1.354 * COUPON.A_c * f_t ** 2 * tc.BAND / (COUPON.A_f * E_r)
    eps = np.r_[np.linspace(0, 2e-3, 201)[1:], np.linspace(2e-3, 1.4e-2, 200)]
    assert tc.fall(tc.force(COUPON, "c2", f_t, 1.05 * bound, E_r, eps)) < 1e-6 * COUPON.A_f * E_r * 1e-2
    assert tc.fall(tc.force(COUPON, "c2", f_t, 0.5 * bound, E_r, eps)) > 100.0          # N


def test_search_finds_the_parameters_of_a_known_coupon():
    """The mean of the tests replaced by the point law of a set on the lattice: the search from START comes back to it."""
    true = dict(f_t=4.0, G_F=1.0, E_r=120000.0)
    g = np.linspace(1e-5, 1.2e-2, 400); Fm = tc.force(COUPON, "c2", true["f_t"], true["G_F"], true["E_r"], g)
    t = SimpleNamespace(**vars(COUPON), mean=lambda E_r: (g, Fm), eps_u=lambda E_r: (1.449e-2, [1.449e-2]))
    R = tc.search(t, ("c2",), dict(tc.START), log=lambda m: None)
    assert R["misfit"]["c2:T"] < 5e-3 and R["misfit"]["c2:fall"] == 0.0
    assert abs(R["f_t"] - true["f_t"]) <= 0.1 and abs(R["G_F"] - true["G_F"]) <= 0.05 and abs(R["E_r"] - true["E_r"]) <= 3000.0


def _record():
    """The sets of the PhD run of 3 Nov 2026 (calibration/WB2.0-LC3/tension_only/result.json in WB_LAB_DATA)."""
    return json.loads((tc.FOLDER / "tension_only" / "result.json").read_text())


@needs_lab
def test_cementitious2_set_of_record_from_the_tests():
    R, rec = tc.search(tc.Tests(), ("c2",), dict(tc.START), log=lambda m: None), _record()["c2"]
    assert all(R[k] == rec[k] for k in ("f_t", "G_F", "E_r", "f_ru", "eps_u"))
    assert R["misfit"]["c2:T"] == pytest.approx(rec["misfit"]["c2:T"], rel=1e-9) and R["misfit"]["c2:fall"] == 0.0


@needs_lab
def test_common_set_misfit_of_record():
    t, rec = tc.Tests(), _record()["common"]
    r = tc.residuals(t, ("c2",), {k: rec[k] for k in ("f_t", "G_F", "E_r")})
    assert float(np.linalg.norm(r["c2:T"])) == pytest.approx(rec["misfit"]["c2:T"], rel=1e-9)
    assert round(rec["E_r"] * t.eps_u(rec["E_r"])[0] / 1.01, 1) == rec["f_ru"]
