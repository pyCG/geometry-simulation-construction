"""The law "elastic" of the linear DoE (wbpipe.elastic): the first-cracking load from two linear steps."""
import numpy as np

from wbpipe.elastic import first_cracking, principal_max


def test_principal_max_of_pure_shear():
    # engineering shear gamma_xy = 2e-4 alone: principal strains +1e-4 and -1e-4
    e = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 2e-4]])
    assert np.isclose(principal_max(e)[0], 1e-4)


def test_first_cracking_on_a_linear_bar():
    # one point, strain eps_xx = 1e-4 * w (no self-weight); f_t / E = 1e-4 * 0.25, so w_cr = 0.25 mm and F_cr = k w_cr
    E, f_t = 30000.0, 0.75
    w, k = [1.0, 2.0], 4.0
    F = [k * wi for wi in w]
    strains = [np.array([[1e-4 * wi, 0, 0, 0, 0, 0]]) for wi in w]
    r = first_cracking(w, F, strains, f_t, E)
    assert np.isclose(r["k_kN_mm"], 4.0)
    assert np.isclose(r["w_cr_mm"], f_t / E / 1e-4, rtol=1e-9)
    assert np.isclose(r["F_cr_kN"], k * r["w_cr_mm"], rtol=1e-9)


def test_first_cracking_under_self_weight_alone():
    # the strain at w = 0 already past f_t / E: no first-cracking load, said so
    E, f_t = 30000.0, 0.75
    w = [1.0, 2.0]
    strains = [np.array([[1e-3 + 1e-4 * wi, 0, 0, 0, 0, 0]]) for wi in w]
    r = first_cracking(w, [4.0, 8.0], strains, f_t, E)
    assert np.isnan(r["F_cr_kN"]) and "self-weight" in r["note"]
