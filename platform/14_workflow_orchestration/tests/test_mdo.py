import math
import runpy

import numpy as np
import pytest

from wbpipe.mdo import COST_CARBON_PER_M2, COST_CONCRETE_PER_L, GWP_CARBON_PER_M2, GWP_CONCRETE_PER_L, Surrogate, conformal_q
from wbpipe.paths import mdo_scripts


@pytest.mark.skipif(mdo_scripts() is None or not (mdo_scripts() / "0000_MAIN_CONTROL.py").exists(),
                    reason="needs the MDO scripts of the thesis (12_MDO, stage 08), not in this repository yet")
def test_coefficients_are_those_of_12_MDO():
    C = runpy.run_path(str(mdo_scripts() / "0000_MAIN_CONTROL.py"))
    assert (C["GWP_CONCRETE_PER_L"], C["GWP_CARBON_PER_M2"], C["COST_CONCRETE_PER_L"], C["COST_CARBON_PER_M2"]) == \
        (GWP_CONCRETE_PER_L, GWP_CARBON_PER_M2, COST_CONCRETE_PER_L, COST_CARBON_PER_M2)


def test_conformal_index():
    r = np.arange(1, 20, dtype=float)                 # n = 19, alpha 0.1: k = ceil(20 * 0.9) = 18
    q, capped = conformal_q(r, 0.1)
    assert q == 18.0 and not capped
    q, capped = conformal_q(r[:5], 0.1)               # n = 5: k = ceil(5.4) = 6 > n, the largest residual
    assert q == 5.0 and capped


def test_interval_covers_new_designs():
    """On a smooth function, the CV+ interval built on 30 designs covers at least about 1 - alpha of 400 new ones."""
    rng = np.random.default_rng(0)
    lo, hi = np.array([100.0, 280.0, 0.48]), np.array([160.0, 380.0, 0.60])
    f = lambda X: np.exp(0.01 * X[:, 0] + 0.004 * X[:, 1] - 2 * X[:, 2]) * (1 + 0.02 * rng.standard_normal(len(X)))
    X = lo + (hi - lo) * rng.random((30, 3)); y = f(X)
    oof = np.zeros(30)
    for k in range(5):
        te = np.arange(30) % 5 == k
        oof[te] = Surrogate(lo, hi, 0.1, {}).fit(X[~te], y[~te]).mean(X[te])
    s = Surrogate(lo, hi, 0.1, {}).fit(X, y)
    s.q, _ = conformal_q(np.abs(np.log(y) - np.log(oof)), 0.1)
    Xn = lo + (hi - lo) * rng.random((400, 3)); yn = f(Xn)
    p = s.predict(Xn)
    cover = np.mean((yn >= p["lower"]) & (yn <= p["upper"]))
    assert cover >= 0.85 and p["in_range"].all()
    assert not s.predict(np.array([[300.0, 300.0, 0.5]]))["in_range"][0]
