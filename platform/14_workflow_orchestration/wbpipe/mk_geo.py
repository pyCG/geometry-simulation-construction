"""The surrogate benchmark on M-k data: only the geometry varies, one textile layer.

User, 24 Nov 2026: "try to use only a, b, gamma, h, e_x, e_y, 1 layer reinf, fixed", then "no, do it with m-K". So the data are not FE runs
but the M-k section tool (wbpipe.mk_features) on the one-layer geometry DoE (wbpipe.doe_geo, CSV_1L): 6 sampled inputs a, b, gamma, h,
e_x, e_y; n_L = 1, n_E = 0, A_f = 1, s_W = s_F = 12.7 mm, h_e = h_t = 0 fixed (WB2.0); no self-weight, as the geometry DoE.
Sets: reference 1 + screening 20 + fill 100 = 121 training, validation 25, test 25 (the noise rows repeat screening designs on other
meshes; the M-k tool has no mesh, so they are left out).

The benchmark is that of the cracking surrogate (wbpipe.cr_surrogate), on the M-k outputs k, F_cr, w_cr:
1. one GP per output on log scale, the four settings (Matern nu 3/2, 5/2; noise fitted or nearly none, 1e-6, since M-k has no scatter),
   chosen on validation; the variant F_cr = k w_cr (GP on w_cr) against a GP on F_cr, chosen the same way; test shown;
2. other methods (cr_surrogate.METHODS) on log F_cr: 5-fold CV, validation, test;
3. learning curve: 20 ... 121 training runs, five subsets each, scored on validation + test.

    python -m wbpipe.mk_geo
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import cr_surrogate as cs
from . import fw_surrogate as fs
from . import mk_features as mf
from .paths import PROD
from .timing import hms

OUT = PROD / "runs" / "surrogate" / "mk_geo_1L"
FEATURES = ["a", "b", "gamma", "h", "e_x", "e_y"]
OUTPUTS = ("k_MK_kN_mm", "F_cr_MK_kN", "w_cr_MK_mm")
SETTINGS = [dict(nu=1.5, noise="fitted"), dict(nu=2.5, noise="fitted"), dict(nu=1.5, noise="none"), dict(nu=2.5, noise="none")]
NO_NOISE = 1e-3                                  # sd of log y for "none": 0.1 %, a jitter only
SIZES = (20, 40, 60, 80, 100, 121)
Z90 = cs.Z90


def data(recalculate: bool = False, processes: int = 8, log=print) -> pd.DataFrame:
    """The one-layer geometry DoE without the noise rows, with the M-k values (no self-weight). Saved: OUT/mk_designs.csv."""
    path = OUT / "mk_designs.csv"
    if path.exists() and not recalculate:
        return pd.read_csv(path)
    from .doe_geo import load_or_build
    t0 = time.time()
    doe = load_or_build(one_layer=True)
    doe = doe[doe["set"] != "noise"].reset_index(drop=True)
    designs = []
    for _, r in doe.iterrows():
        x = {name: float(r[name]) for name in mf.INPUTS}
        x["volume_l"] = float(r["volume_l"])
        designs.append(x)
    mk = mf.run_many(designs, processes, log, self_weight=False)
    out = pd.concat([doe, mk.drop(columns=["key"])], axis=1)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    log(f"M-k of {len(out)} one-layer designs: {hms(time.time() - t0)}")
    return out


def split(df: pd.DataFrame):
    ok = df[df["F_cr_MK_kN"].notna() & df["k_MK_kN_mm"].notna()]
    return ok[ok["set"].isin(("reference", "screening", "fill"))], ok[ok["set"] == "validation"], ok[ok["set"] == "test"]


def X(df: pd.DataFrame) -> np.ndarray:
    from .curve_gp import scale
    return scale(df, FEATURES)


def fit_gp(df: pd.DataFrame, name: str, s: dict):
    y = np.log(df[name].to_numpy(float))
    return cs._fit_gp(X(df), y, s["nu"], NO_NOISE if s["noise"] == "none" else None)


def score(gp, df: pd.DataFrame, name: str) -> dict:
    mu, sd = gp.predict(X(df), return_std=True)
    return cs._score(df[name].to_numpy(float), mu, sd)


def settings_study(log=print) -> pd.DataFrame:
    """Every output x setting: fitted on training, scored on validation and test. Saved: OUT/settings.csv."""
    df = data(log=log)
    train, val, tst = split(df)
    rows = []
    for name in OUTPUTS:
        for s in SETTINGS:
            gp = fit_gp(train, name, s)
            v = score(gp, val, name)
            t = score(gp, tst, name)
            rows.append(dict(output=name, nu=s["nu"], noise=s["noise"], val_R2=v["R2"], val_MAPE=v["MAPE"], val_coverage=v["coverage"],
                             test_R2=t["R2"], test_MAPE=t["MAPE"], test_coverage=t["coverage"]))
    # F_cr = k w_cr from the chosen k and w_cr GPs
    table = pd.DataFrame(rows)
    best = {}
    for name in OUTPUTS:
        sub = table[table["output"] == name].sort_values("val_R2", ascending=False).iloc[0]
        best[name] = dict(nu=float(sub["nu"]), noise=sub["noise"])
    gk = fit_gp(train, "k_MK_kN_mm", best["k_MK_kN_mm"])
    gw = fit_gp(train, "w_cr_MK_mm", best["w_cr_MK_mm"])
    for label, sub in (("val", val), ("test", tst)):
        mk, sk = gk.predict(X(sub), return_std=True)
        mw, sw = gw.predict(X(sub), return_std=True)
        sc = cs._score(sub["F_cr_MK_kN"].to_numpy(float), mk + mw, np.sqrt(sk ** 2 + sw ** 2))
        best[f"F_cr = k w_cr, {label}"] = sc
    table.to_csv(OUT / "settings.csv", index=False)
    (OUT / "chosen.json").write_text(json.dumps(best, indent=1, default=float))
    return table


def method_study(folds: int = 5, seed: int = 1, log=print) -> pd.DataFrame:
    """cr_surrogate.METHODS on log F_cr^MK (standardised), 6 inputs: CV, validation, test. Saved: OUT/methods.csv."""
    from sklearn.model_selection import KFold
    df = data(log=log)
    train, val, tst = split(df)
    best = json.loads((OUT / "chosen.json").read_text())["F_cr_MK_kN"]
    y = np.log(train["F_cr_MK_kN"].to_numpy(float))
    mean, std = float(y.mean()), float(y.std())
    z = (y - mean) / std
    scatter = (NO_NOISE if best["noise"] == "none" else 0.0) / std
    setting = dict(nu=best["nu"], noise="FE scatter" if best["noise"] == "none" else "fitted")
    Xt = X(train)
    rows = []
    for name in cs.METHODS:
        z_cv = np.zeros(len(train))
        for a, b in KFold(folds, shuffle=True, random_state=seed).split(Xt):
            z_cv[b] = cs._fit_predict(name, Xt[a], z[a], Xt[b], setting, scatter)
        out = dict(method=name)
        for label, sub, zp in (("cv", train, z_cv), ("val", val, cs._fit_predict(name, Xt, z, X(val), setting, scatter)),
                               ("test", tst, cs._fit_predict(name, Xt, z, X(tst), setting, scatter))):
            sc = fs._scores(sub["F_cr_MK_kN"].to_numpy(float), np.exp(zp * std + mean))
            out[f"{label}_R2"] = sc["R2"]
            out[f"{label}_MAPE"] = sc["MAPE"]
        out["S"] = 0.5 * (out["cv_R2"] + out["val_R2"])
        rows.append(out)
        log(f"methods: {name} done")
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "methods.csv", index=False)
    return table


def learning_curve(repeats: int = 5, seed: int = 11, log=print) -> pd.DataFrame:
    """The chosen GP of every output on random subsets of n training runs, scored on validation + test. Saved: OUT/learning_curve.csv."""
    df = data(log=log)
    train, val, tst = split(df)
    held = pd.concat([val, tst])
    best = json.loads((OUT / "chosen.json").read_text())
    rng = np.random.default_rng(seed)
    rows = []
    for n in SIZES:
        reps = 1 if n >= len(train) else repeats
        for rep in range(reps):
            sub = train.iloc[np.sort(rng.choice(len(train), size=min(n, len(train)), replace=False))]
            for name in OUTPUTS:
                gp = fit_gp(sub, name, best[name])
                sc = score(gp, held, name)
                rows.append(dict(n=len(sub), repeat=rep, output=name, R2=sc["R2"], MAPE=sc["MAPE"], coverage=sc["coverage"]))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "learning_curve.csv", index=False)
    return table


def main() -> int:
    from .paths import add_thesis_packages
    add_thesis_packages()
    import wbpipe.mk_geo as mg
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mg.data()
        mg.settings_study()
        mg.method_study()
        mg.learning_curve()
    print(f"benchmark on M-k data: {hms(time.time() - t0)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# --------------------------------------------------------------------------------------------------------- same designs, M-k or FE data
def same_designs_study(repeats: int = 5, seed: int = 11, recalculate: bool = False, log=print) -> pd.DataFrame:
    """The 13-input linear DoE (cr_surrogate's sets), the same GP (Matern, nu chosen on validation, noise fitted) on log F_cr and log k,
    once with the M-k values as the data and once with the FE values: learning curve over cr_surrogate.SIZES (five subsets below 152),
    scored on validation + test; the full size also on validation and test apart. Saved: OUT/same_designs.csv."""
    path = OUT / "same_designs.csv"
    if path.exists() and not recalculate:
        return pd.read_csv(path)
    from .curve_gp import scale
    from . import mk_surrogate as ms
    df = ms.load()
    df = df[df["set"] != "noise"]
    train, val, tst = cs.split(df)
    held = pd.concat([val, tst])
    F = ["a", "b", "gamma", "h", "e_x", "e_y", "n_L", "n_E", "A_f", "s_W", "s_F", "h_e", "h_t"]
    targets = (("M-k", "F_cr_MK_kN", "F_cr"), ("FE", "F_cr_kN", "F_cr"), ("M-k", "k_MK_kN_mm", "k"), ("FE", "k_kN_mm", "k"))
    nus = {}
    for source, col, out in targets:                              # nu chosen on validation with all training runs
        best = None
        for nu in (1.5, 2.5):
            gp = cs._fit_gp(scale(train, F), np.log(train[col].to_numpy(float)), nu, None)
            v = cs._score(val[col].to_numpy(float), *gp.predict(scale(val, F), return_std=True))
            if best is None or v["R2"] > best[1]:
                best = (nu, v["R2"])
        nus[col] = best[0]
    rng = np.random.default_rng(seed)
    rows = []
    for n in cs.SIZES:
        reps = 1 if n >= len(train) else repeats
        for rep in range(reps):
            sub = train.iloc[np.sort(rng.choice(len(train), size=min(n, len(train)), replace=False))]
            for source, col, out in targets:
                gp = cs._fit_gp(scale(sub, F), np.log(sub[col].to_numpy(float)), nus[col], None)
                for part, rows_ in (("validation + test", held), ("validation", val), ("test", tst)):
                    if part != "validation + test" and n < len(train):
                        continue
                    sc = cs._score(rows_[col].to_numpy(float), *gp.predict(scale(rows_, F), return_std=True))
                    rows.append(dict(source=source, output=out, nu=nus[col], n=len(sub), repeat=rep, part=part, R2=sc["R2"], MAPE=sc["MAPE"],
                                     coverage=sc["coverage"]))
        log(f"same designs: n = {n} done")
    table = pd.DataFrame(rows)
    table.to_csv(path, index=False)
    return table
