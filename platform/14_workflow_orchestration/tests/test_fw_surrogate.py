"""wbpipe.fw_surrogate (24 Nov 2026): the F-w files of the elastic DoE and the expected improvement of the Bayesian optimisation."""
import math

import numpy as np

from wbpipe import fw_surrogate as fs


def test_expected_improvement_matches_the_closed_form():
    from scipy.stats import norm
    mu, sd, best, xi = np.array([1.2, 0.8, 1.0]), np.array([0.1, 0.3, 0.0]), 1.0, 0.01
    ei = fs.expected_improvement(mu, sd, best, xi)
    z = (1.2 - best - xi) / 0.1
    assert math.isclose(ei[0], (1.2 - best - xi) * norm.cdf(z) + 0.1 * norm.pdf(z), rel_tol=1e-12)
    assert ei[1] > 0.0                       # below the best, but uncertain: some improvement is possible
    assert ei[2] == 0.0                      # no uncertainty: nothing to gain


def test_failed_design_gets_a_file_without_curve():
    row = dict(set="fill", uid="abc", seq=3, a=120.0, b=330.0, gamma=0.52, h=20.0, e_x=10.0, e_y=10.0, n_L=1, n_E=0, A_f=1.0,
               s_W=12.0, s_F=12.0, h_e=0.0, h_t=0.0, volume_l=20.0)
    rec = fs.fw_record(row, dict(uid="abc", ok=False, error="ValueError: module 8: 5 boundary faces lie on no facet"))
    assert rec["ok"] is False and "boundary faces" in rec["error"] and "curve" not in rec


def test_ok_design_curve_starts_at_zero_and_keeps_both_parts():
    row = dict(set="screening", uid="u1", seq=1, a=120.0, b=330.0, gamma=0.52, h=20.0, e_x=10.0, e_y=10.0, n_L=1, n_E=0, A_f=1.0,
               s_W=12.0, s_F=12.0, h_e=0.0, h_t=0.0, volume_l=20.0)
    r = dict(uid="u1", ok=True, k_kN_mm=10.0, F_cr_kN=1.0, w_cr_mm=0.1, F_ru_kN=200.0, w_ru_mm=20.0, broken_end=3, seconds=60.0,
             linear_steps=dict(w=[1.0, 2.0], F_kN=[10.0, 20.0]), curve=dict(w=[19.0, 30.0], F_kN=[190.0, 250.0], broken=[0, 3]))
    rec = fs.fw_record(row, r)
    assert rec["curve"]["w_mm"] == [0.0, 1.0, 2.0, 19.0, 30.0]
    assert rec["curve"]["part"] == ["origin", "linear", "linear", "past rupture", "past rupture"]
    assert rec["scalars"]["F_end_kN"] == 250.0 and rec["scalars"]["F_end_is_peak"] is False
