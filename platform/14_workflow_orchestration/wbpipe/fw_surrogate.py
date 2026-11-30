"""F-w files of the linear elastic DoE, a Gaussian-process surrogate on them, and Bayesian optimisation on the surrogate.

User, 24 Nov 2026: "create a folder and save one file for each design and then train the bayesian optimization on it as surrogate";
"i just want f-w, not a full field".

1. Files (write_fw_files). One JSON per DoE row in runs/surrogate/fe_elastic/fw/<set>_<uid>.json: the design (the 13 variables of
   wbpipe.doe and the thickenings as the FE model built them), the scalars of the run and its force-deflection curve:
       k      stiffness [kN/mm], slope between the two linear steps
       F_cr   first cracking of the linear concrete (largest principal strain = f_t / E) [kN], w_cr its deflection [mm]
       F_ru   first roving rupture (a roving piece at f_ru) [kN], w_ru its deflection [mm]
       F_end  the force at the last step, w_end = 1.5 w_ru; the force still rises there in every run, so it is NOT a peak
   curve: (0, 0), the two linear steps (1 and 2 mm), then the run past the rupture (0.95 w_ru, then 10 steps to 1.5 w_ru).
   A design the FE model could not build (geometry failure) gets a file too, ok = false with its error; it is not trained on.

2. Surrogate (fit). One GP per scalar on log scale (log k, log F_cr, log F_ru, log F_end), and the curve past the rupture on the
   lined-up axes w / w_ru and F / F_ru: every run has its steps at the same w / w_ru (0.95, 1.005, ..., 1.5), so the shape is a
   vector of 11 numbers; its principal shapes (PCA) and one GP per weight rebuild it (the method of wbpipe.curve_gp, lined up on the
   first rupture instead of the peak, because no run has a peak). Up to w_ru the linear model gives F = k w exactly.
   The GPs are those of wbpipe.curve_gp: Matern (nu chosen on the validation set) with one length per input, noise fitted.
   Sets (wbpipe.doe): fitted on reference, screening, fill; nu chosen on validation; the error reported on test; the noise runs
   (designs repeated on other meshes) give the FE scatter and are not trained on.

3. Bayesian optimisation (optimise). Objective OBJECTIVE: the first-rupture force per litre of concrete, F_ru / V [kN/L]: the
   largest load the linear model carries before a roving breaks, for the concrete it uses (in 12_MDO the GWP and the cost of a
   module are proportional to V). V is exact (wbpipe.mdo.area_volume_span, the 12_MDO closed form), so the GP learns
   y = log F_ru - log V. Acquisition: expected improvement over the best y seen,
       EI(x) = (mu - y_best - xi) Phi(z) + sigma phi(z),   z = (mu - y_best - xi) / sigma,
   on candidates drawn inside the DoE bounds (wbpipe.doe.VARIABLES: integers and levels as the DoE has them; h_e, h_t from the
   12_MDO rule minima plus the excess, as in the DoE). The result: the design with the best predicted y, and the next designs to
   run in the FE (largest EI). They are proposals: the surrogate has not seen them, the FE has to confirm them.

    python -m wbpipe.fw_surrogate files       # 1
    python -m wbpipe.fw_surrogate fit         # 2: metrics.json beside the files
    python -m wbpipe.fw_surrogate optimise    # 3: bo.json
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import PROD
from .timing import hms

STAGE = PROD / "runs" / "surrogate" / "fe_elastic"
FW = STAGE / "fw"
DOE_CSV = PROD / "runs" / "surrogate" / "doe.csv"
TRAIN_SETS = ("reference", "screening", "fill")
SCALARS = ("k_kN_mm", "F_cr_kN", "F_ru_kN", "F_end_kN")
OBJECTIVE = "F_ru_per_litre"
N_SHAPE = 11                         # the steps past the rupture, at the same w / w_ru in every run
VAR_SHARE = 0.995
K_MAX = 4


# --------------------------------------------------------------------------------------------------------- 1 files
def _latest_by_uid(stage: Path) -> dict:
    """The result of every uid on disk; when a uid has two (an earlier key), the ok one, else the newer file."""
    by = {}
    for f in sorted((stage / "results").glob("*.json")):
        r = json.loads(f.read_text())
        old = by.get(r["uid"])
        if old is None:
            by[r["uid"]] = (r, f.stat().st_mtime)
            continue
        if r.get("ok") and not old[0].get("ok"):
            by[r["uid"]] = (r, f.stat().st_mtime)
        elif r.get("ok") == old[0].get("ok") and f.stat().st_mtime > old[1]:
            by[r["uid"]] = (r, f.stat().st_mtime)
    return {u: v[0] for u, v in by.items()}


def fw_record(row: dict, r: dict) -> dict:
    """The file of one DoE row: the design, ok or the error, the scalars and the curve."""
    design = {}
    for k in ("a", "b", "gamma", "h", "e_x", "e_y", "n_L", "n_E", "A_f", "s_W", "s_F", "dh_e", "dh_t", "h_e", "h_t", "h_e_min", "h_t_min",
              "mesh_factor", "area_m2", "volume_l", "span_m", "L_x", "L_y", "L_z"):
        if k in row and pd.notna(row[k]):
            design[k] = float(row[k])
    built = r.get("design") or {}
    design["h_e_fe"] = float(built.get("h_e_fe", design.get("h_e", 0.0)))      # what the FE model holds (thickenings < 2 mm left out)
    design["h_t_fe"] = float(built.get("h_t_fe", design.get("h_t", 0.0)))
    out = dict(set=row["set"], uid=row["uid"], seq=int(row["seq"]), ok=bool(r.get("ok")), law="elastic", design=design)
    if not r.get("ok"):
        out["error"] = r.get("error", "")
        return out
    c = r["curve"]
    lin = r["linear_steps"]
    w = [0.0] + list(lin["w"]) + list(c["w"])
    F = [0.0] + list(lin["F_kN"]) + list(c["F_kN"])
    out["scalars"] = dict(k_kN_mm=r["k_kN_mm"], F_cr_kN=r["F_cr_kN"], w_cr_mm=r["w_cr_mm"], F_ru_kN=r["F_ru_kN"], w_ru_mm=r["w_ru_mm"],
                          F_end_kN=c["F_kN"][-1], w_end_mm=c["w"][-1], broken_end=r["broken_end"], F_end_is_peak=False,
                          seconds=r.get("seconds"))
    out["curve"] = dict(w_mm=w, F_kN=F, part=["origin", "linear", "linear"] + ["past rupture"] * len(c["w"]),
                        broken=[0, 0, 0] + list(c["broken"]))
    return out


def write_fw_files(stage: Path = STAGE, folder: Path = FW, log=print) -> pd.DataFrame:
    """One file per DoE row with a result: <set>_<uid>.json in ``folder``; returns the table of what was written."""
    folder.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(DOE_CSV).to_dict("records")
    results = _latest_by_uid(stage)
    written = []
    for row in rows:
        r = results.get(row["uid"])
        if r is None:
            continue
        rec = fw_record(row, r)
        path = folder / f"{row['set']}_{row['uid']}.json"
        path.write_text(json.dumps(rec, indent=1))
        written.append(dict(set=row["set"], uid=row["uid"], ok=rec["ok"], file=path.name))
    t = pd.DataFrame(written)
    log(f"fw files: {len(t)} in {folder} ({int(t['ok'].sum())} ok, {int((~t['ok']).sum())} failed)")
    return t


# --------------------------------------------------------------------------------------------------------- 2 surrogate
def load_fw(folder: Path = FW) -> pd.DataFrame:
    """The ok files as a table: set, uid, the GP inputs (wbpipe.curve_gp.FEATURES, h_e and h_t as built), the scalars, V, the shape."""
    from .curve_gp import FEATURES
    rows = []
    for f in sorted(folder.glob("*_*.json")):                          # <set>_<uid>.json; metrics.json and bo.json are not designs
        q = json.loads(f.read_text())
        if not q["ok"]:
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
        s = q["scalars"]
        w = np.asarray(q["curve"]["w_mm"])
        F = np.asarray(q["curve"]["F_kN"])
        past = [i for i, p in enumerate(q["curve"]["part"]) if p == "past rupture"]
        shape = F[past] / s["F_ru_kN"]
        rows.append(dict(set=q["set"], uid=q["uid"], seq=q["seq"], mesh_factor=d.get("mesh_factor", 1.0), **x,
                         **{k: s[k] for k in SCALARS}, w_ru_mm=s["w_ru_mm"], volume_l=d["volume_l"],
                         shape=shape, w_rel=w[past] / s["w_ru_mm"], w=w, F=F))
    return pd.DataFrame(rows)


def split(df: pd.DataFrame):
    return df[df["set"].isin(TRAIN_SETS)], df[df["set"] == "validation"], df[df["set"] == "test"]


def _fit_gp(X: np.ndarray, y: np.ndarray, nu: float, seed: int = 1):
    from .curve_gp import _gp, _quiet
    gp = _gp(X.shape[1], None, seed, nu=nu)
    import warnings
    with warnings.catch_warnings():
        _quiet()
        gp.fit(X, y)
    return gp


def _scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """R^2, RMSE and the mean relative error, in the units of y."""
    res = y_true - y_pred
    ss_res = float(np.sum(res ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return dict(n=int(len(y_true)), R2=1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"), RMSE=float(np.sqrt(np.mean(res ** 2))),
                MAPE=float(np.mean(np.abs(res / y_true))))


class FwSurrogate:
    """One GP per scalar (log scale) and the post-rupture shape (PCA weights, one GP each); inputs scaled to [0, 1] by the DoE ranges."""

    def __init__(self, features: list[str], nu: dict | None = None, seed: int = 1):
        self.features = features
        self.nu = nu or {}
        self.seed = seed
        self.gps = {}
        self.mean_shape = None
        self.modes = None

    def X(self, df: pd.DataFrame) -> np.ndarray:
        from .curve_gp import scale
        return scale(df, self.features)

    def fit(self, df: pd.DataFrame) -> "FwSurrogate":
        X = self.X(df)
        for name in SCALARS:
            values = df[name].to_numpy(float)
            usable = np.isfinite(values) & (values > 0)                  # F_cr is undefined where the self-weight alone cracks the concrete
            y = np.log(values[usable])
            self.gps[name] = _fit_gp(X[usable], y, self.nu.get(name, 2.5), self.seed)
        S = np.stack(df["shape"].to_list())                              # n x 11, F / F_ru past the rupture
        self.mean_shape = S.mean(axis=0)
        U, sv, Vt = np.linalg.svd(S - self.mean_shape, full_matrices=False)
        share = np.cumsum(sv ** 2) / np.sum(sv ** 2)
        K = min(K_MAX, int(np.searchsorted(share, VAR_SHARE) + 1))
        self.modes = Vt[:K]
        Z = (S - self.mean_shape) @ self.modes.T
        for k in range(K):
            self.gps[f"z{k}"] = _fit_gp(X, Z[:, k], self.nu.get("shape", 2.5), self.seed)
        return self

    def predict(self, df: pd.DataFrame) -> dict:
        """Mean predictions in the units of the data: the scalars, and the shape past the rupture."""
        X = self.X(df)
        out = {}
        for name in SCALARS:
            out[name] = np.exp(self.gps[name].predict(X))
        Z = np.stack([self.gps[f"z{k}"].predict(X) for k in range(len(self.modes))], axis=1)
        out["shape"] = self.mean_shape + Z @ self.modes
        return out


def predict_design(model: FwSurrogate, design: dict, samples: int = 1000, seed: int = 1) -> dict:
    """The outputs of ONE design from its 13 inputs (wbpipe.curve_gp.FEATURES, h_e and h_t as built, in mm).

    Every GP gives a mean mu and a standard deviation sd at the design. The band is the 5 % and 95 % quantile of ``samples``
    draws mu + sd * N(0, 1) of each GP (log scale for the scalars). The curve of each draw:
        0 <= w <= w_ru:   F = k w,  w_ru = F_ru / k   (linear up to the first rupture)
        past w_ru:        F = F_ru (s_mean + sum_k z_k phi_k)  at the 11 steps w / w_ru = 0.95 ... 1.5
    Returns the scalars (mean, 5 %, 95 %), w_cr, w_ru, w_end, the curve (mean, 5 %, 95 % on a common w grid) and the inputs that
    lie outside the DoE ranges (there the GP extrapolates and its band is not to be trusted)."""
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
    X = model.X(row)
    rng = np.random.default_rng(seed)

    # the scalars: mean on log scale, draws for the band
    draws = {}
    out = dict(inputs={name: float(design[name]) for name in model.features}, outside=outside)
    for name in SCALARS:
        mu, sd = model.gps[name].predict(X, return_std=True)
        log_draws = mu[0] + sd[0] * rng.standard_normal(samples)
        draws[name] = np.exp(log_draws)
        out[name] = dict(mean=float(np.exp(mu[0])), p05=float(np.quantile(draws[name], 0.05)),
                         p95=float(np.quantile(draws[name], 0.95)), sd_log=float(sd[0]))

    # the deflections that follow from the linear part
    k_mean = out["k_kN_mm"]["mean"]
    out["w_cr_mm"] = out["F_cr_kN"]["mean"] / k_mean
    out["w_ru_mm"] = out["F_ru_kN"]["mean"] / k_mean
    out["w_end_mm"] = 1.5 * out["w_ru_mm"]

    # the shape past the rupture: one GP per PCA weight
    n_modes = len(model.modes)
    Z_mean = np.zeros(n_modes)
    Z_draws = np.zeros((samples, n_modes))
    for k in range(n_modes):
        mu, sd = model.gps[f"z{k}"].predict(X, return_std=True)
        Z_mean[k] = mu[0]
        Z_draws[:, k] = mu[0] + sd[0] * rng.standard_normal(samples)
    w_rel = np.r_[0.95, np.linspace(1.005, 1.5, N_SHAPE - 1)]                 # the steps of the data past the rupture
    shape_mean = model.mean_shape + Z_mean @ model.modes
    shape_draws = model.mean_shape + Z_draws @ model.modes

    # the curve at its points: the origin, 0.95 w_ru (linear), w_ru (first rupture), then the 10 steps to 1.5 w_ru.
    # The band is that of F at each point (draw i: F_ru,i times its shape), drawn at the w of the mean curve.
    w_points = np.r_[0.0, w_rel[0], 1.0, w_rel[1:]] * out["w_ru_mm"]
    F_mean = np.r_[0.0, w_rel[0], 1.0, shape_mean[1:]] * out["F_ru_kN"]["mean"]
    F_points = np.zeros((samples, len(w_points)))
    for i in range(samples):
        F_ru_i = draws["F_ru_kN"][i]
        F_points[i] = np.r_[0.0, w_rel[0], 1.0, shape_draws[i, 1:]] * F_ru_i
    out["curve"] = dict(w_mm=w_points, F_kN=F_mean,
                        F_p05=np.quantile(F_points, 0.05, axis=0), F_p95=np.quantile(F_points, 0.95, axis=0))
    # where the first rupture lies: w_ru,i = F_ru,i / k_i of every draw; up to there F = k w is nearly certain (k is known to ~1 %)
    w_ru_draws = draws["F_ru_kN"] / draws["k_kN_mm"]
    out["rupture_band"] = dict(w_mm=(float(np.quantile(w_ru_draws, 0.05)), float(np.quantile(w_ru_draws, 0.95))),
                               F_kN=(out["F_ru_kN"]["p05"], out["F_ru_kN"]["p95"]))
    return out


CHECK = STAGE / "check"
CHECK_COLUMNS = ("a", "b", "gamma", "h", "e_x", "e_y", "n_L", "n_E", "A_f", "s_W", "s_F", "h_e", "h_t")


def save_check_designs(folder: Path = FW, out: Path = CHECK, n: int = 5) -> dict:
    """n designs of the validation set and n of the test set, as input tables you can edit or extend: out/<set>_designs.csv.
    The designs are spread over F_ru (the FE runs sorted by F_ru, then n evenly spaced ones), with the FE results beside the
    inputs so a prediction can be checked. A row you add without FE columns only gets the prediction."""
    df = load_fw(folder)
    out.mkdir(parents=True, exist_ok=True)
    paths = {}
    for part in ("validation", "test"):
        sub = df[df["set"] == part].sort_values("F_ru_kN").reset_index(drop=True)
        picks = np.linspace(0, len(sub) - 1, n).round().astype(int)
        rows = []
        for i in picks:
            r = sub.loc[i]
            row = dict(uid=r["uid"])
            for name in CHECK_COLUMNS:
                row[name] = float(r[name])
            for name in SCALARS:
                row[f"FE_{name}"] = float(r[name])
            row["FE_w_ru_mm"] = float(r["w_ru_mm"])
            rows.append(row)
        paths[part] = out / f"{part}_designs.csv"
        pd.DataFrame(rows).to_csv(paths[part], index=False)
    return paths


def predict_table(model: FwSurrogate, designs: pd.DataFrame) -> pd.DataFrame:
    """One row per design of ``designs`` (the 13 inputs as columns): the prediction (mean, 5 %, 95 %) of every scalar, w_ru,
    the inputs outside the DoE ranges, and, where the table has FE columns, the FE value and the error of the mean."""
    rows = []
    for _, d in designs.iterrows():
        p = predict_design(model, {name: float(d[name]) for name in model.features})
        row = dict(uid=d.get("uid", ""))
        for name in SCALARS:
            row[name] = p[name]["mean"]
            row[f"{name}_p05"] = p[name]["p05"]
            row[f"{name}_p95"] = p[name]["p95"]
            fe = d.get(f"FE_{name}", np.nan)
            if pd.notna(fe):
                row[f"FE_{name}"] = float(fe)
                row[f"err_{name}_%"] = 100.0 * (p[name]["mean"] / float(fe) - 1.0)
                row[f"{name}_in_band"] = bool(p[name]["p05"] <= float(fe) <= p[name]["p95"])
        row["w_ru_mm"] = p["w_ru_mm"]
        row["outside"] = "; ".join(p["outside"])
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate(model: FwSurrogate, sub: pd.DataFrame) -> dict:
    """R^2, RMSE and MAPE of every scalar, and the curve error past the rupture: mean |F_pred - F| / F_end over the steps."""
    if not len(sub):
        return dict(n=0)
    p = model.predict(sub)
    out = dict(n=int(len(sub)))
    for name in SCALARS:
        values = sub[name].to_numpy(float)
        usable = np.isfinite(values) & (values > 0)
        out[name] = _scores(values[usable], p[name][usable])
        out[name]["left_out"] = int((~usable).sum())
    errs = []
    for j, (_, row) in enumerate(sub.iterrows()):
        F_pred = p["shape"][j] * p["F_ru_kN"][j]                          # the predicted curve past the rupture, at the same w / w_ru
        F_true = row["shape"] * row["F_ru_kN"]
        errs.append(float(np.mean(np.abs(F_pred - F_true)) / row["F_end_kN"]))
    out["curve_err"] = float(np.mean(errs))
    return out


def noise_floor(df: pd.DataFrame) -> dict:
    """The FE scatter of every scalar from the noise runs (the same design on meshes 0.95 and 1.05 times l_e, and the screening
    run on l_e): the standard deviation of the log value per design, averaged over the designs."""
    q = df[df["set"].isin(("screening", "noise"))]
    out = {}
    groups = [g for _, g in q.groupby("seq") if len(g) > 1 and (g["set"] == "noise").any()]
    out["designs"] = len(groups)
    for name in SCALARS:
        sds = []
        for g in groups:
            values = g[name].to_numpy(float)
            values = values[np.isfinite(values) & (values > 0)]
            if len(values) > 1:
                sds.append(float(np.std(np.log(values), ddof=1)))
        out[f"sd_log_{name}"] = float(np.mean(sds)) if sds else float("nan")
    return out


def fit(folder: Path = FW, test: bool = True, log=print) -> tuple[FwSurrogate, dict]:
    """nu (1.5 or 2.5) chosen per target on the validation set, the surrogate refitted on the training sets with it, its error on
    validation and on test, the noise floor. Saved: metrics.json and surrogate.pkl in the folder."""
    import pickle
    from .curve_gp import used_features
    t0 = time.time()
    df = load_fw(folder)
    train, val, tst = split(df)
    features = used_features(train)
    chosen = {}
    trials = {}
    for nu in (1.5, 2.5):
        m = FwSurrogate(features, {n: nu for n in list(SCALARS) + ["shape"]}).fit(train)
        trials[nu] = evaluate(m, val)
    for name in SCALARS:
        best = max(trials, key=lambda nu: trials[nu][name]["R2"])
        chosen[name] = best
    chosen["shape"] = min(trials, key=lambda nu: trials[nu]["curve_err"])
    model = FwSurrogate(features, chosen).fit(train)
    undefined = df[~np.isfinite(df["F_cr_kN"].to_numpy(float))]
    metrics = dict(F_cr_undefined=[f"{r.set}_{r.uid}: the self-weight alone reaches f_t / E" for r in undefined.itertuples()],
                   n_train=int(len(train)), n_validation=int(len(val)), n_test=int(len(tst)), features=features, nu=chosen,
                   shapes=int(len(model.modes)), validation=evaluate(model, val), test=evaluate(model, tst) if test else None,
                   noise_floor=noise_floor(df), seconds=time.time() - t0)
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float))
    with open(folder / "surrogate.pkl", "wb") as f:
        pickle.dump(model, f)
    v = metrics["validation"]
    log(f"fw surrogate: {len(train)} training runs, {len(features)} inputs, {len(model.modes)} shapes, nu {chosen}; validation R2 "
        + ", ".join(f"{n} {v[n]['R2']:.3f}" for n in SCALARS) + f"; curve {100 * v['curve_err']:.1f} % of F_end; {hms(metrics['seconds'])}")
    return model, metrics


# --------------------------------------------------------------------------------------------------------- 3 Bayesian optimisation
def objective_of(df: pd.DataFrame) -> np.ndarray:
    """log of the objective of the data: F_ru / V [kN per litre of concrete]."""
    if OBJECTIVE != "F_ru_per_litre":
        raise ValueError(f"objective {OBJECTIVE!r} not defined")
    return np.log(df["F_ru_kN"].to_numpy(float)) - np.log(df["volume_l"].to_numpy(float))


def expected_improvement(mu: np.ndarray, sigma: np.ndarray, y_best: float, xi: float = 0.01) -> np.ndarray:
    """EI for maximising: the mean gain over y_best that a run at x would bring, under the GP's normal prediction."""
    from scipy.stats import norm
    ei = np.zeros_like(mu)
    for i in range(len(mu)):
        if sigma[i] <= 0.0:
            continue
        gain = mu[i] - y_best - xi
        z = gain / sigma[i]
        ei[i] = gain * norm.cdf(z) + sigma[i] * norm.pdf(z)
    return ei


def _candidate_row(u: np.ndarray) -> dict | None:
    """One candidate of the DoE from a point of the unit cube: the variables as wbpipe.doe makes them, its thickenings by the rule
    (needs the module's height L_z, so the module is built), V and the thickenings the FE model would hold; None if it cannot be built."""
    from .design import Design
    from .doe import VARIABLES, thickenings
    from .doe_fe import T_MIN_FE
    from .geometry import describe
    from .mdo import area_volume_span
    row = {}
    for v, ui in zip(VARIABLES, u):
        row[v.name] = float(v.from_unit(np.array([ui]))[0])
    try:
        g = describe(Design(a=row["a"], b=row["b"], gamma=row["gamma"], e_x=row["e_x"], e_y=row["e_y"], h=row["h"]))
        th = thickenings(row, g["L_z"])
    except Exception:
        return None
    row.update(th)
    row["h_e_fe"] = th["h_e"] if th["h_e"] >= T_MIN_FE else 0.0
    row["h_t_fe"] = th["h_t"] if th["h_t"] >= T_MIN_FE else 0.0
    row["volume_l"] = float(area_volume_span(row["a"], row["b"], row["gamma"], row["e_x"], row["e_y"], row["h"])[1])
    return row


def candidates(n: int, seed: int = 7, processes: int = 8) -> pd.DataFrame:
    """n candidates inside the DoE bounds from a scrambled Halton sequence (13 dimensions), built in parallel."""
    from concurrent.futures import ProcessPoolExecutor
    from scipy.stats import qmc
    from .doe import VARIABLES
    U = qmc.Halton(d=len(VARIABLES), scramble=True, seed=seed).random(n)
    with ProcessPoolExecutor(max_workers=processes) as pool:
        rows = list(pool.map(_candidate_row, U, chunksize=16))
    return pd.DataFrame([r for r in rows if r is not None])


def optimise(folder: Path = FW, n_candidates: int = 4000, n_next: int = 5, log=print) -> dict:
    """GP on y = log(F_ru / V) over every ok non-noise run (train, validation, test: the optimisation uses all the data), EI on the
    candidates; the design with the best predicted y and the n_next designs of largest EI. Saved: bo.json."""
    from .curve_gp import FEATURES, scale, used_features
    t0 = time.time()
    df = load_fw(folder)
    data = df[df["set"] != "noise"].reset_index(drop=True)
    features = used_features(data)
    X = scale(data, features)
    y = objective_of(data)
    metrics = json.loads((folder / "metrics.json").read_text()) if (folder / "metrics.json").exists() else {}
    nu = (metrics.get("nu") or {}).get("F_ru_kN", 2.5)
    gp = _fit_gp(X, y, nu)
    i_best = int(np.argmax(y))
    y_best = float(y[i_best])
    C = candidates(n_candidates)
    Cx = C.copy()
    Cx["h_e"] = Cx["h_e_fe"]
    Cx["h_t"] = Cx["h_t_fe"]
    for f in FEATURES:
        if f not in Cx:
            raise KeyError(f)
    mu, sd = gp.predict(scale(Cx, features), return_std=True)
    ei = expected_improvement(mu, sd, y_best)
    C["pred_F_ru_per_litre"] = np.exp(mu)
    C["sd_log"] = sd
    C["EI"] = ei
    best_pred = C.iloc[int(np.argmax(mu))]
    nxt = C.sort_values("EI", ascending=False).head(n_next)
    keep = [v for v in ("a", "b", "gamma", "h", "e_x", "e_y", "n_L", "n_E", "A_f", "s_W", "s_F", "h_e", "h_t", "volume_l",
                        "pred_F_ru_per_litre", "sd_log", "EI")]
    out = dict(objective="F_ru / V [kN per litre of concrete], maximised", n_data=int(len(data)), nu=nu, features=features,
               best_seen=dict(set=data.loc[i_best, "set"], uid=data.loc[i_best, "uid"], F_ru_per_litre=float(math.exp(y_best)),
                              F_ru_kN=float(data.loc[i_best, "F_ru_kN"]), volume_l=float(data.loc[i_best, "volume_l"]),
                              design={f: float(data.loc[i_best, f]) for f in features}),
               best_predicted={k: float(best_pred[k]) for k in keep},
               next_to_run=[{k: float(r[k]) for k in keep} for _, r in nxt.iterrows()],
               n_candidates=int(len(C)), seconds=time.time() - t0)
    (folder / "bo.json").write_text(json.dumps(out, indent=1))
    log(f"BO: best seen {out['best_seen']['F_ru_per_litre']:.2f} kN/L ({out['best_seen']['uid']}); best predicted "
        f"{out['best_predicted']['pred_F_ru_per_litre']:.2f} kN/L; largest EI {nxt['EI'].iloc[0]:.4f}; {len(C)} candidates; {hms(out['seconds'])}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wbpipe.fw_surrogate")
    ap.add_argument("step", choices=["files", "fit", "optimise"])
    ap.add_argument("--candidates", type=int, default=4000)
    a = ap.parse_args(argv)
    import wbpipe.fw_surrogate as fs                  # the module under its own name: the pickle names FwSurrogate wbpipe.fw_surrogate, not __main__
    if a.step == "files":
        fs.write_fw_files()
    elif a.step == "fit":
        fs.fit()
    else:
        fs.optimise(n_candidates=a.candidates)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
