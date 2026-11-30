"""Surrogate of the module response up to first cracking: the F-w curve stops at F_cr, because the module fails there.

User, 23 Nov 2026: "the curve should stop at Fcr, after that the module fails, cut all curves. in the analysis and retrain the gp".
The rupture-based surrogate (wbpipe.fw_surrogate: k, F_cr, F_ru, F_end and the shape past the rupture) stays as it is; this module
reads the same FE files (runs/surrogate/fe_elastic/fw/) and keeps its own results in runs/surrogate/fe_elastic/cracking/.

1. Data (load). Every FE curve is cut at the first cracking. Up to there the model is linear. The self-weight offset of the line is
   removed (user, 23 Nov 2026: "you can remove the selfweight"): the cut curve is F = k w from the origin to the cracking point
   (w_cr, F_cr) with w_cr = F_cr / k. F_cr is the FE value, so the stresses of the self-weight still count in when the concrete
   cracks. A design whose self-weight alone reaches f_t / E has no F_cr and is left out.

2. Surrogate (fit). One GP per output on log scale: log k and log w_cr (GP_OUTPUTS), with w_cr = F_cr / k from the data. F_cr = k w_cr
   follows from them; on the log scale log F_cr = log k + log w_cr, with the mean mu_k + mu_w and, the two GPs being independent, the
   variance s_k^2 + s_w^2. The GP on w_cr fits better than a GP on F_cr (tuning_study, chosen on cross-validation and validation;
   user, 23 Nov 2026: "can the model be tuned to fit the Fcr and wcr better?"). The settings of each GP are chosen
   on the validation set among four: Matern nu 3/2 or 5/2, the noise fitted or fixed to the FE scatter measured on the noise runs
   (the same design on three meshes). The test set gives the reported error once.

3. Bayesian optimisation (optimise). Objective F_cr / V [kN per litre]: the largest load before the concrete cracks, for the concrete
   used. A GP on y = log F_cr - log V (settings of the F_cr GP) over every non-noise run, expected improvement over the candidates of
   wbpipe.fw_surrogate.candidates.

    python -m wbpipe.cr_surrogate fit
    python -m wbpipe.cr_surrogate optimise
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import fw_surrogate as fs
from .timing import hms

CR = fs.STAGE / "cracking"
CHECK = CR / "check"
GP_OUTPUTS = ("k_kN_mm", "w_cr_mm")             # one GP each
OUTPUTS = ("k_kN_mm", "F_cr_kN", "w_cr_mm")      # reported; F_cr = k w_cr follows from the two GPs
TRAIN_SETS = fs.TRAIN_SETS
Z90 = 1.6449                            # the 5 % and 95 % quantiles of a normal distribution lie at mean -+ 1.6449 sd


# --------------------------------------------------------------------------------------------------------- 1 data
def load(folder: Path = fs.FW) -> pd.DataFrame:
    """One row per FE run with a cracking point: set, uid, the 13 GP inputs, k, F_cr, w_cr, V, and the cut curve (w, F)."""
    from .curve_gp import FEATURES
    rows = []
    for f in sorted(folder.glob("*_*.json")):                      # <set>_<uid>.json; metrics.json and bo.json are not designs
        q = json.loads(f.read_text())
        if not q["ok"]:
            continue
        s = q["scalars"]
        F_cr = s["F_cr_kN"]
        if F_cr is None or not np.isfinite(F_cr) or F_cr <= 0:      # the self-weight alone reaches f_t / E: no cracking point
            continue
        d = q["design"]
        x = {}
        for name in FEATURES:
            if name == "h_e":
                x[name] = d["h_e_fe"]
            elif name == "h_t":
                x[name] = d["h_t_fe"]
            else:
                x[name] = d[name]
        k = s["k_kN_mm"]
        w_cr = F_cr / k                                            # the self-weight offset removed: the line starts at the origin
        rows.append(dict(set=q["set"], uid=q["uid"], seq=q["seq"], mesh_factor=d.get("mesh_factor", 1.0), **x,
                         k_kN_mm=k, F_cr_kN=F_cr, w_cr_mm=w_cr, volume_l=d["volume_l"],
                         w=np.array([0.0, w_cr]), F=np.array([0.0, F_cr])))
    return pd.DataFrame(rows)


def split(df: pd.DataFrame):
    return df[df["set"].isin(TRAIN_SETS)], df[df["set"] == "validation"], df[df["set"] == "test"]


def noise_floor(df: pd.DataFrame) -> dict:
    """The FE scatter of log k, log F_cr and log w_cr: the standard deviation over the meshes of each noise design (the screening run on l_e
    and the noise runs on 0.95 and 1.05 l_e), averaged over the designs."""
    q = df[df["set"].isin(("screening", "noise"))]
    groups = []
    for _, g in q.groupby("seq"):
        if len(g) > 1 and (g["set"] == "noise").any():
            groups.append(g)
    out = dict(designs=len(groups))
    for name in OUTPUTS:
        sds = []
        for g in groups:
            sds.append(float(np.std(np.log(g[name].to_numpy(float)), ddof=1)))
        out[f"sd_log_{name}"] = float(np.mean(sds)) if sds else float("nan")
    return out


# --------------------------------------------------------------------------------------------------------- 2 surrogate
def _fit_gp(X: np.ndarray, y: np.ndarray, nu: float, noise_sd_log: float | None, seed: int = 1):
    """One GP on the log values y. noise_sd_log None: the noise is fitted; a number: the noise is fixed to that standard deviation of
    log y (the GP works on y standardised by its training standard deviation, so the variance is divided by var(y))."""
    from .curve_gp import _gp, _quiet
    noise = None
    if noise_sd_log is not None:
        noise = noise_sd_log ** 2 / float(np.var(y))
    gp = _gp(X.shape[1], noise, seed, nu=nu)
    with warnings.catch_warnings():
        _quiet()
        gp.fit(X, y)
    return gp


class CrSurrogate:
    """One GP per output of GP_OUTPUTS (log k, log w_cr) on the 13 inputs scaled to [0, 1] by the DoE ranges; F_cr = k w_cr."""

    def __init__(self, features: list[str], settings: dict, scatter: dict, seed: int = 1):
        self.features = features
        self.settings = settings            # {output: dict(nu=..., noise="fitted" or "FE scatter")}
        self.scatter = scatter              # {output: sd of log over the meshes}
        self.seed = seed
        self.gps = {}

    def X(self, df: pd.DataFrame) -> np.ndarray:
        from .curve_gp import scale
        return scale(df, self.features)

    def fit(self, df: pd.DataFrame) -> "CrSurrogate":
        X = self.X(df)
        for name in GP_OUTPUTS:
            y = np.log(df[name].to_numpy(float))
            s = self.settings[name]
            noise = self.scatter[name] if s["noise"] == "FE scatter" else None
            self.gps[name] = _fit_gp(X, y, s["nu"], noise, self.seed)
        return self

    def mean_sd(self, df: pd.DataFrame, name: str) -> tuple[np.ndarray, np.ndarray]:
        """Mean and standard deviation of log(output) at the rows. F_cr = k w_cr: log F_cr = log k + log w_cr, the variances of
        the two independent GPs add."""
        if name == "F_cr_kN":
            mu_w, sd_w = self.gps["w_cr_mm"].predict(self.X(df), return_std=True)
            mu_k, sd_k = self.gps["k_kN_mm"].predict(self.X(df), return_std=True)
            return mu_w + mu_k, np.sqrt(sd_w ** 2 + sd_k ** 2)
        return self.gps[name].predict(self.X(df), return_std=True)

    def predict(self, df: pd.DataFrame) -> dict:
        """The GP value e^mu of every output at the rows (the median of the predicted distribution)."""
        out = {}
        for name in OUTPUTS:
            mu, _ = self.mean_sd(df, name)
            out[name] = np.exp(mu)
        return out


def evaluate(model: CrSurrogate, sub: pd.DataFrame) -> dict:
    """R^2, RMSE, mean relative error and the share of FE values inside the 5-95 % band, per output."""
    out = dict(n=int(len(sub)))
    for name in OUTPUTS:
        y = sub[name].to_numpy(float)
        mu, sd = model.mean_sd(sub, name)
        s = fs._scores(y, np.exp(mu))
        inside = (y >= np.exp(mu - Z90 * sd)) & (y <= np.exp(mu + Z90 * sd))
        s["coverage"] = float(np.mean(inside))
        out[name] = s
    return out


SETTINGS = [dict(nu=1.5, noise="fitted"), dict(nu=2.5, noise="fitted"), dict(nu=1.5, noise="FE scatter"), dict(nu=2.5, noise="FE scatter")]


def fit(folder: Path = fs.FW, out: Path = CR, log=print) -> tuple[CrSurrogate, dict]:
    """The four settings of every output tried on the validation set (largest R^2 wins), the surrogate refitted with the chosen ones,
    its error on validation and test. Saved: out/metrics.json and out/surrogate.pkl."""
    from .curve_gp import used_features
    t0 = time.time()
    df = load(folder)
    train, val, tst = split(df)
    features = used_features(train)
    scatter = {}
    nf = noise_floor(df)
    for name in OUTPUTS:
        scatter[name] = nf[f"sd_log_{name}"]
    trials = []
    for s in SETTINGS:
        settings = {name: s for name in OUTPUTS}
        m = CrSurrogate(features, settings, scatter).fit(train)
        trials.append((s, evaluate(m, val)))
    chosen = {}
    for name in GP_OUTPUTS:
        best = None
        for s, ev in trials:
            if best is None or ev[name]["R2"] > best[1][name]["R2"]:
                best = (s, ev)
        chosen[name] = best[0]
    model = CrSurrogate(features, chosen, scatter).fit(train)
    n_all = sum(1 for f in folder.glob("*_*.json") if json.loads(f.read_text())["ok"])
    metrics = dict(n_ok_runs=n_all, n_with_cracking=int(len(df)), n_train=int(len(train)), n_validation=int(len(val)),
                   n_test=int(len(tst)), features=features, settings=chosen, noise_floor=nf,
                   trials=[dict(setting=s, validation={n: ev[n] for n in OUTPUTS}) for s, ev in trials],
                   validation=evaluate(model, val), test=evaluate(model, tst), seconds=time.time() - t0)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float))
    with open(out / "surrogate.pkl", "wb") as f:
        pickle.dump(model, f)
    v, t = metrics["validation"], metrics["test"]
    log(f"cracking surrogate: {len(train)} training runs, settings {chosen}; validation R2 k {v['k_kN_mm']['R2']:.3f}, "
        f"F_cr {v['F_cr_kN']['R2']:.3f}; test R2 k {t['k_kN_mm']['R2']:.3f}, F_cr {t['F_cr_kN']['R2']:.3f}; {hms(metrics['seconds'])}")
    return model, metrics


# --------------------------------------------------------------------------------------------------------- prediction
def predict_design(model: CrSurrogate, design: dict, samples: int = 1000, seed: int = 1) -> dict:
    """k, w_cr and F_cr = k w_cr of ONE design from its 13 inputs: the GP value e^mu and the 5 % and 95 % quantiles of ``samples``
    independent draws mu + sd N(0, 1) of the k and w_cr GPs (F_cr of each draw = k w_cr of that draw). The curve is the line
    F = k w from the origin to the cracking point (w_cr, F_cr), where the module fails. k is known to about 1 %, so the 5-95 % range
    of the cracking point lies along that line: end_band. outside lists the inputs outside the DoE ranges."""
    from .curve_gp import FEATURES
    for name in model.features:
        if name not in design:
            raise KeyError(f"input {name} missing; the surrogate needs {model.features}")
    outside = []
    for name in model.features:
        lo, hi = FEATURES[name]
        if design[name] < lo or design[name] > hi:
            outside.append(f"{name} = {design[name]} outside {lo}-{hi}")
    row = pd.DataFrame([{name: float(design[name]) for name in model.features}])
    rng = np.random.default_rng(seed)
    out = dict(inputs={name: float(design[name]) for name in model.features}, outside=outside)
    draws = {}
    for name in GP_OUTPUTS:
        mu, sd = model.mean_sd(row, name)
        draws[name] = np.exp(mu[0] + sd[0] * rng.standard_normal(samples))
        out[name] = dict(mean=float(np.exp(mu[0])), p05=float(np.quantile(draws[name], 0.05)),
                         p95=float(np.quantile(draws[name], 0.95)), sd_log=float(sd[0]))
    F_cr_draws = draws["k_kN_mm"] * draws["w_cr_mm"]
    k = out["k_kN_mm"]["mean"]
    w_cr = out["w_cr_mm"]["mean"]
    out["F_cr_kN"] = dict(mean=k * w_cr, p05=float(np.quantile(F_cr_draws, 0.05)), p95=float(np.quantile(F_cr_draws, 0.95)))
    out["curve"] = dict(w_mm=np.array([0.0, w_cr]), F_kN=np.array([0.0, k * w_cr]))
    out["end_band"] = dict(w_mm=(out["w_cr_mm"]["p05"], out["w_cr_mm"]["p95"]), F_kN=(out["F_cr_kN"]["p05"], out["F_cr_kN"]["p95"]))
    return out


def save_check_designs(df: pd.DataFrame, out: Path = CHECK, n: int = 5) -> dict:
    """n validation and n test designs spread over F_cr, inputs and FE values: out/<set>_designs.csv (editable)."""
    out.mkdir(parents=True, exist_ok=True)
    columns = ("a", "b", "gamma", "h", "e_x", "e_y", "n_L", "n_E", "A_f", "s_W", "s_F", "h_e", "h_t")
    paths = {}
    for part in ("validation", "test"):
        sub = df[df["set"] == part].sort_values("F_cr_kN").reset_index(drop=True)
        picks = np.linspace(0, len(sub) - 1, n).round().astype(int)
        rows = []
        for i in picks:
            r = sub.loc[i]
            row = dict(uid=r["uid"])
            for name in columns:
                row[name] = float(r[name])
            row["FE_k_kN_mm"] = float(r["k_kN_mm"])
            row["FE_F_cr_kN"] = float(r["F_cr_kN"])
            row["FE_w_cr_mm"] = float(r["w_cr_mm"])
            rows.append(row)
        paths[part] = out / f"{part}_designs.csv"
        pd.DataFrame(rows).to_csv(paths[part], index=False)
    return paths


def predict_table(model: CrSurrogate, designs: pd.DataFrame) -> pd.DataFrame:
    """One row per design: GP value and 5-95 % band of k, F_cr and w_cr; FE value, error of the GP value and in-band flag where known."""
    rows = []
    for _, d in designs.iterrows():
        p = predict_design(model, {name: float(d[name]) for name in model.features})
        row = dict(uid=d.get("uid", ""))
        for name in ("k_kN_mm", "F_cr_kN", "w_cr_mm"):
            row[name] = p[name]["mean"]
            row[f"{name}_p05"] = p[name]["p05"]
            row[f"{name}_p95"] = p[name]["p95"]
            fe = d.get(f"FE_{name}", np.nan)
            if pd.notna(fe):
                row[f"FE_{name}"] = float(fe)
                row[f"err_{name}_%"] = 100.0 * (p[name]["mean"] / float(fe) - 1.0)
                row[f"{name}_in_band"] = bool(p[name]["p05"] <= float(fe) <= p[name]["p95"])
        row["outside"] = "; ".join(p["outside"])
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------------------- 3 Bayesian optimisation
def optimise(out: Path = CR, n_candidates: int = 3000, n_next: int = 5, log=print) -> dict:
    """GP on y = log(F_cr / V) over every non-noise run with a cracking point (settings of the F_cr GP), expected improvement on the
    candidates; the design with the best predicted y and the n_next designs of largest EI. Saved: out/bo.json."""
    from .curve_gp import FEATURES, scale, used_features
    t0 = time.time()
    df = load()
    data = df[df["set"] != "noise"].reset_index(drop=True)
    features = used_features(data)
    X = scale(data, features)
    y = np.log(data["F_cr_kN"].to_numpy(float)) - np.log(data["volume_l"].to_numpy(float))
    metrics = json.loads((out / "metrics.json").read_text())
    s = metrics["settings"]["w_cr_mm"]                 # the settings of the cracking GP
    noise = metrics["noise_floor"]["sd_log_F_cr_kN"] if s["noise"] == "FE scatter" else None   # V is exact: the scatter is that of F_cr
    gp = _fit_gp(X, y, s["nu"], noise)
    i_best = int(np.argmax(y))
    y_best = float(y[i_best])
    C = fs.candidates(n_candidates)
    Cx = C.copy()
    Cx["h_e"] = Cx["h_e_fe"]
    Cx["h_t"] = Cx["h_t_fe"]
    for f in FEATURES:
        if f not in Cx:
            raise KeyError(f)
    mu, sd = gp.predict(scale(Cx, features), return_std=True)
    C["pred_F_cr_per_litre"] = np.exp(mu)
    C["sd_log"] = sd
    C["EI"] = fs.expected_improvement(mu, sd, y_best)
    best_pred = C.iloc[int(np.argmax(mu))]
    nxt = C.sort_values("EI", ascending=False).head(n_next)
    keep = ("a", "b", "gamma", "h", "e_x", "e_y", "n_L", "n_E", "A_f", "s_W", "s_F", "h_e", "h_t", "volume_l",
            "pred_F_cr_per_litre", "sd_log", "EI")
    result = dict(objective="F_cr / V [kN per litre of concrete], maximised", n_data=int(len(data)), setting=s, features=features,
                  best_seen=dict(set=data.loc[i_best, "set"], uid=data.loc[i_best, "uid"], F_cr_per_litre=float(math.exp(y_best)),
                                 F_cr_kN=float(data.loc[i_best, "F_cr_kN"]), volume_l=float(data.loc[i_best, "volume_l"]),
                                 design={f: float(data.loc[i_best, f]) for f in features}),
                  best_predicted={k: float(best_pred[k]) for k in keep},
                  next_to_run=[{k: float(r[k]) for k in keep} for _, r in nxt.iterrows()],
                  n_candidates=int(len(C)), seconds=time.time() - t0)
    (out / "bo.json").write_text(json.dumps(result, indent=1))
    log(f"BO (F_cr / V): best seen {result['best_seen']['F_cr_per_litre']:.3f} kN/L, best predicted "
        f"{result['best_predicted']['pred_F_cr_per_litre']:.3f} kN/L, {len(C)} candidates, {hms(result['seconds'])}")
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wbpipe.cr_surrogate")
    ap.add_argument("step", choices=["fit", "optimise"])
    ap.add_argument("--candidates", type=int, default=3000)
    a = ap.parse_args(argv)
    import wbpipe.cr_surrogate as cs                  # the module under its own name, so the pickle names wbpipe.cr_surrogate
    if a.step == "fit":
        cs.fit()
    else:
        cs.optimise(n_candidates=a.candidates)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# --------------------------------------------------------------------------------------------------------- learning curve
SIZES = (20, 40, 60, 80, 100, 120, 152)


def learning_curve(sizes=SIZES, repeats: int = 5, seed: int = 11, out: Path = CR, recalculate: bool = False, log=print) -> pd.DataFrame:
    """Do more training runs help? For every size n, ``repeats`` random subsets of n training runs (all of them once for the full
    size), the GPs refitted with the chosen settings and scored on the 50 validation and test designs together. Saved and reloaded:
    out/learning_curve.csv (recalculate=True runs it again)."""
    path = out / "learning_curve.csv"
    if path.exists() and not recalculate:
        return pd.read_csv(path)
    from .curve_gp import used_features
    t0 = time.time()
    metrics = json.loads((out / "metrics.json").read_text())
    df = load()
    train, val, tst = split(df)
    held = pd.concat([val, tst])
    features = metrics["features"]
    scatter = {}
    for name in OUTPUTS:
        scatter[name] = metrics["noise_floor"][f"sd_log_{name}"]
    rng = np.random.default_rng(seed)
    rows = []
    for n in sizes:
        n_repeats = 1 if n >= len(train) else repeats
        for rep in range(n_repeats):
            pick = rng.choice(len(train), size=min(n, len(train)), replace=False)
            sub = train.iloc[np.sort(pick)]
            model = CrSurrogate(features, metrics["settings"], scatter).fit(sub)
            ev = evaluate(model, held)
            for name in OUTPUTS:
                rows.append(dict(n=len(sub), repeat=rep, output=name, MAPE=ev[name]["MAPE"], R2=ev[name]["R2"],
                                 coverage=ev[name]["coverage"]))
        log(f"learning curve: n = {n} done, {hms(time.time() - t0)}")
    table = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return table


# --------------------------------------------------------------------------------------------------------- tuning study
#: the variants of the F_cr GP tried in tuning_study (user, 23 Nov 2026: "can the model be tuned to fit the Fcr and wcr better?")
VARIANTS = {
    "baseline": dict(step=False, trend=False, target="F_cr", log_inputs=False),
    "h_t on/off input": dict(step=True, trend=False, target="F_cr", log_inputs=False),
    "linear trend": dict(step=False, trend=True, target="F_cr", log_inputs=False),
    "GP on w_cr = F_cr / k": dict(step=False, trend=False, target="w_cr", log_inputs=False),
    "log inputs h, a, b": dict(step=False, trend=False, target="F_cr", log_inputs=True),
    "all four": dict(step=True, trend=True, target="w_cr", log_inputs=True),
}


def variant_inputs(df: pd.DataFrame, features: list, v: dict) -> np.ndarray:
    """The GP inputs of a variant: the 13 inputs scaled to [0, 1]; log_inputs: h, a, b scaled on the log of their range;
    step: one more input, 1 where a facet thickening is built (h_t > 0) and 0 where there is none."""
    from .curve_gp import FEATURES, scale
    X = scale(df, features)
    if v["log_inputs"]:
        for name in ("h", "a", "b"):
            j = features.index(name)
            lo, hi = FEATURES[name]
            X[:, j] = (np.log(df[name].to_numpy(float)) - math.log(lo)) / (math.log(hi) - math.log(lo))
    if v["step"]:
        on = (df["h_t"].to_numpy(float) > 0.0).astype(float)
        X = np.column_stack([X, on])
    return X


class VariantGP:
    """The F_cr model of one variant: optional linear trend of the log target (least squares on the inputs plus a constant), a
    GP on what the trend leaves; target F_cr or w_cr = F_cr / k (then F_cr = k w_cr with k from the k GP)."""

    def __init__(self, features: list, v: dict, nu: float, noise_sd_log: float | None):
        self.features = features
        self.v = v
        self.nu = nu
        self.noise_sd_log = noise_sd_log
        self.beta = None
        self.gp = None

    def _target(self, df: pd.DataFrame) -> np.ndarray:
        if self.v["target"] == "w_cr":
            return np.log(df["F_cr_kN"].to_numpy(float) / df["k_kN_mm"].to_numpy(float))
        return np.log(df["F_cr_kN"].to_numpy(float))

    def fit(self, df: pd.DataFrame) -> "VariantGP":
        X = variant_inputs(df, self.features, self.v)
        y = self._target(df)
        if self.v["trend"]:
            A = np.column_stack([np.ones(len(X)), X])
            self.beta = np.linalg.lstsq(A, y, rcond=None)[0]
            y = y - A @ self.beta
        self.gp = _fit_gp(X, y, self.nu, self.noise_sd_log)
        return self

    def log_F_cr(self, df: pd.DataFrame, k_model) -> tuple[np.ndarray, np.ndarray]:
        """Mean and standard deviation of log F_cr at the rows."""
        X = variant_inputs(df, self.features, self.v)
        mu, sd = self.gp.predict(X, return_std=True)
        if self.v["trend"]:
            mu = mu + np.column_stack([np.ones(len(X)), X]) @ self.beta
        if self.v["target"] == "w_cr":
            mu_k, sd_k = k_model.mean_sd(df, "k_kN_mm")
            mu = mu + mu_k
            sd = np.sqrt(sd ** 2 + sd_k ** 2)
        return mu, sd


def _score(y_fe: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> dict:
    pred = np.exp(mu)
    s = fs._scores(y_fe, pred)
    s["coverage"] = float(np.mean((y_fe >= np.exp(mu - Z90 * sd)) & (y_fe <= np.exp(mu + Z90 * sd))))
    return s


def tuning_study(folds: int = 5, out: Path = CR, recalculate: bool = False, seed: int = 1, log=print) -> pd.DataFrame:
    """Every variant x nu (3/2, 5/2) x noise (fitted, FE scatter) of the F_cr model: k-fold cross-validation on the training runs
    and the score on the validation set; the test set is scored too but is not used to choose. Saved: out/tuning.csv."""
    from sklearn.model_selection import KFold
    path = out / "tuning.csv"
    if path.exists() and not recalculate:
        return pd.read_csv(path)
    t0 = time.time()
    metrics = json.loads((out / "metrics.json").read_text())
    with open(out / "surrogate.pkl", "rb") as f:
        k_model = pickle.load(f)                      # its k GP gives k for the w_cr variants (k is known to about 0.5 %)
    df = load()
    train, val, tst = split(df)
    features = metrics["features"]
    scatter = metrics["noise_floor"]["sd_log_F_cr_kN"]
    rows = []
    for name, v in VARIANTS.items():
        for nu in (1.5, 2.5):
            for noise in ("fitted", "FE scatter"):
                noise_sd = scatter if noise == "FE scatter" else None
                # cross-validation inside the training runs: every run predicted by a model that has not seen it
                mu_cv = np.zeros(len(train))
                sd_cv = np.zeros(len(train))
                for fit_idx, out_idx in KFold(folds, shuffle=True, random_state=seed).split(train):
                    m = VariantGP(features, v, nu, noise_sd).fit(train.iloc[fit_idx])
                    mu, sd = m.log_F_cr(train.iloc[out_idx], k_model)
                    mu_cv[out_idx] = mu
                    sd_cv[out_idx] = sd
                cv = _score(train["F_cr_kN"].to_numpy(float), mu_cv, sd_cv)
                m = VariantGP(features, v, nu, noise_sd).fit(train)
                ev = _score(val["F_cr_kN"].to_numpy(float), *m.log_F_cr(val, k_model))
                te = _score(tst["F_cr_kN"].to_numpy(float), *m.log_F_cr(tst, k_model))
                rows.append(dict(variant=name, nu=nu, noise=noise, cv_MAPE=cv["MAPE"], cv_R2=cv["R2"], cv_coverage=cv["coverage"],
                                 val_MAPE=ev["MAPE"], val_R2=ev["R2"], val_coverage=ev["coverage"],
                                 test_MAPE=te["MAPE"], test_R2=te["R2"], test_coverage=te["coverage"]))
        log(f"tuning: {name} done, {hms(time.time() - t0)}")
    table = pd.DataFrame(rows)
    table.to_csv(path, index=False)
    return table


# --------------------------------------------------------------------------------------------------------- other methods
def _method(name: str, seed: int = 1):
    """A regression model of the standardised log w_cr on the 13 scaled inputs (scikit-learn), by name."""
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import LassoCV, RidgeCV
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler
    from sklearn.svm import SVR
    alphas = np.logspace(-4, 3, 30)
    if name == "linear (ridge)":
        return RidgeCV(alphas=alphas)
    if name == "quadratic (ridge)":
        return make_pipeline(PolynomialFeatures(2), StandardScaler(), RidgeCV(alphas=alphas))
    if name == "cubic, sparse (lasso)":
        return make_pipeline(PolynomialFeatures(3), StandardScaler(), LassoCV(cv=5, max_iter=50000, random_state=seed))
    if name == "SVR (RBF kernel)":
        return SVR(kernel="rbf", C=3.0, epsilon=0.05, gamma="scale")
    if name == "k nearest neighbours":
        return KNeighborsRegressor(n_neighbors=5, weights="distance")
    if name == "neural network (5 MLPs)":
        return [MLPRegressor(hidden_layer_sizes=(32, 32), activation="tanh", alpha=1e-2, max_iter=5000, random_state=seed + i)
                for i in range(5)]
    if name == "random forest":
        return RandomForestRegressor(n_estimators=500, min_samples_leaf=2, random_state=seed)
    if name == "gradient boosting":
        return GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=seed)
    raise ValueError(name)


METHODS = ("Gaussian process (chosen)", "linear (ridge)", "quadratic (ridge)", "cubic, sparse (lasso)", "SVR (RBF kernel)",
           "neural network (5 MLPs)", "k nearest neighbours", "random forest", "gradient boosting")


def _fit_predict(name: str, X_fit: np.ndarray, z_fit: np.ndarray, X_new: np.ndarray, gp_setting: dict, scatter: float) -> np.ndarray:
    """Fit one method on (X_fit, z_fit) and predict z at X_new; z is the standardised log w_cr."""
    if name.startswith("Gaussian process"):
        noise = scatter if gp_setting["noise"] == "FE scatter" else None
        gp = _fit_gp(X_fit, z_fit, gp_setting["nu"], noise)
        return gp.predict(X_new)
    model = _method(name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if isinstance(model, list):                    # an ensemble of networks: the mean of their predictions
            preds = []
            for net in model:
                net.fit(X_fit, z_fit)
                preds.append(net.predict(X_new))
            return np.mean(preds, axis=0)
        model.fit(X_fit, z_fit)
        return model.predict(X_new)


def method_study(folds: int = 5, out: Path = CR, recalculate: bool = False, seed: int = 1, log=print) -> pd.DataFrame:
    """Other regression methods in place of the w_cr GP, on the same data: 5-fold cross-validation inside the training runs, the
    validation set and, shown only, the test set; R^2 and mean error of F_cr = k w_cr with k from the k GP. Saved: out/methods.csv."""
    from sklearn.model_selection import KFold
    path = out / "methods.csv"
    if path.exists() and not recalculate:
        return pd.read_csv(path)
    t0 = time.time()
    metrics = json.loads((out / "metrics.json").read_text())
    with open(out / "surrogate.pkl", "rb") as f:
        model = pickle.load(f)
    df = load()
    train, val, tst = split(df)
    X_tr, X_va, X_te = model.X(train), model.X(val), model.X(tst)
    y_tr = np.log(train["w_cr_mm"].to_numpy(float))
    mean, std = float(y_tr.mean()), float(y_tr.std())
    z_tr = (y_tr - mean) / std
    setting = metrics["settings"]["w_cr_mm"]
    scatter = metrics["noise_floor"]["sd_log_w_cr_mm"] / std              # the FE scatter in units of the standardised target
    log_k = {}
    for label, sub in (("train", train), ("val", val), ("test", tst)):
        log_k[label] = model.mean_sd(sub, "k_kN_mm")[0]

    def score(sub, label, z_pred):
        F_pred = np.exp(z_pred * std + mean + log_k[label])
        return fs._scores(sub["F_cr_kN"].to_numpy(float), F_pred)

    rows = []
    for name in METHODS:
        t1 = time.time()
        z_cv = np.zeros(len(train))
        for fit_idx, out_idx in KFold(folds, shuffle=True, random_state=seed).split(X_tr):
            z_cv[out_idx] = _fit_predict(name, X_tr[fit_idx], z_tr[fit_idx], X_tr[out_idx], setting, scatter)
        cv = score(train, "train", z_cv)
        z_va = _fit_predict(name, X_tr, z_tr, X_va, setting, scatter)
        z_te = _fit_predict(name, X_tr, z_tr, X_te, setting, scatter)
        va = score(val, "val", z_va)
        te = score(tst, "test", z_te)
        rows.append(dict(method=name, cv_R2=cv["R2"], cv_MAPE=cv["MAPE"], val_R2=va["R2"], val_MAPE=va["MAPE"],
                         test_R2=te["R2"], test_MAPE=te["MAPE"], seconds=time.time() - t1))
        log(f"methods: {name} done, {hms(time.time() - t0)}")
    table = pd.DataFrame(rows)
    table.to_csv(path, index=False)
    return table
