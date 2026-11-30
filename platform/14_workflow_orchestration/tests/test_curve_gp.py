"""The curve GP on synthetic FE results whose truth is known: smooth peak, shape and end in three inputs, the failure type
switching at a plane. The surrogate must recover the peak to a few per cent from 60 runs and the type on most of the hold-out."""
import math

import numpy as np
import pandas as pd
import pytest

from wbpipe import curve_gp as cg


def _result(uid, x):
    """A wbpipe solver result: curve in equilibrium steps of 0.6 mm and the limits failure.classify reads."""
    a, b, h = x
    F_max = 8.0 + 6.0 * a + 3.0 * b * b + 2.0 * h                       # kN
    w_peak = 10.0 + 15.0 * b - 4.0 * a                                  # mm
    p = 2.0 + 2.0 * h                                                    # shape exponent
    rupture = a + 0.5 * b > 0.8
    w = np.arange(0.6, w_peak * (1.25 if rupture else 1.6), 0.6)
    x_ = w / w_peak
    F = np.where(x_ <= 1, F_max * (1 - (1 - np.minimum(x_, 1)) ** p),
                 F_max * (1 - (0.6 if rupture else 0.3) * (x_ - 1) / (w[-1] / w_peak - 1)))
    k = int(np.argmax(F)); n = len(w)
    broken = [0] * n; eta = [0.5] * n
    if rupture:
        broken = [0] * (k + 1) + [5] * (n - k - 1)
    else:
        eta = [0.5] * k + [1.2] * (n - k)
    return dict(uid=uid, ok=True, law="m7", curve=dict(w=w.tolist(), F_kN=F.tolist(), resid=[0.0] * n),
                limits=dict(eta_c=eta, u_r=[0.5] * n, broken=broken)), F_max, w_peak, rupture


def _data(n, seed):
    rng = np.random.default_rng(seed)
    X = rng.random((n, 3))
    rows, res = [], []
    for i, x in enumerate(X):
        r, *_ = _result(f"d{seed}_{i}", x)
        res.append(r)
        rows.append(dict(uid=r["uid"], a=100 + 60 * x[0], b=280 + 100 * x[1], h=15 + 35 * x[2]))
    return pd.DataFrame(rows), res


def test_curve_numbers_line_up_the_peak():
    r, F_max, w_peak, _ = _result("x", (0.3, 0.4, 0.5))
    q = cg.curve_numbers(r)
    assert q["F_max"] == pytest.approx(F_max, rel=0.02)
    assert q["shape"][0] == 0.0 and q["shape"][-1] == pytest.approx(1.0)
    assert len(q["shape"]) == cg.N_GRID


def test_gp_recovers_peak_shape_and_type():
    d_tr, r_tr = _data(60, 1)
    d_va, r_va = _data(15, 2); d_va["set"] = "validation"
    d_te, r_te = _data(15, 3); d_te["set"] = "test"
    d_tr["set"] = "fill"
    df = pd.concat([cg.dataset(d_tr, r_tr), cg.dataset(d_va, r_va), cg.dataset(d_te, r_te)], ignore_index=True)
    model, cv, s = cg.fit_all(df, folds=5, log=lambda *_: None)
    assert model.features == ["a", "b", "h"]                          # only the inputs that vary
    assert s["n"] == 60 and s["test"].get("F_max_mape") is None        # validation and test never train; test only on request
    assert s["F_max_mape"] < 0.03 and s["validation"]["F_max_mape"] < 0.03
    assert s["curve_err_mean"] < 0.04 and s["validation"]["curve_err"] < 0.04
    assert s["validation"]["type_accuracy"] >= 0.8
    _, _, s2 = cg.fit_all(df, folds=5, test=True, log=lambda *_: None)
    assert s2["test"]["F_max_mape"] < 0.03
    t = cg.compare(df, [dict(nu=1.5), dict(nu=2.5)])
    assert list(t["nu"]) == [1.5, 2.5] and (t["n"] == 15).all()
    p = model.curve(dict(a=130.0, b=330.0, h=30.0))
    ok = np.isfinite(p["F"])
    assert np.all(np.diff(p["F"][ok][p["w"][ok] <= p["w_peak"]]) >= -1e-9)   # rising up to the peak
    band = np.isfinite(p["F_lo"]) & np.isfinite(p["F_hi"])
    assert np.all(p["F_lo"][band] <= p["F_hi"][band] + 1e-9)          # the 5-95 % band is ordered
    k = np.flatnonzero(ok & band & (p["w"] < 0.9 * p["w_peak"]))
    assert np.mean((p["F_lo"][k] <= p["F"][k] + 1e-6) & (p["F"][k] <= p["F_hi"][k] + 1e-6)) > 0.9   # the mean curve inside its band before the peak
    assert p["F_max_lo"] < p["F_max"] < p["F_max_hi"]
    assert abs(sum(p["types"].values()) - 1.0) < 1e-9
