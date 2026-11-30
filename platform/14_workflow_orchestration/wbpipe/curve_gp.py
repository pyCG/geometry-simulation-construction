"""Gaussian-process surrogate of the force-deflection curve of a module, its failure type, and their uncertainty.

From each FE run (wbpipe solver result, only the steps in equilibrium) the curve F(w) is reduced to a few numbers:

1. Peak: F_max and w_peak, the largest force in equilibrium and its deflection.
2. Shape up to the peak, on the lined-up axes w~ = w / w_peak and F~ = F / F_max, so every curve passes through (0, 0) and (1, 1):
       F~_i(w~) = Fbar(w~) + sum_k z_ik phi_k(w~),      k = 1..K
   Fbar the mean shape, phi_k the principal shapes (PCA of the lined-up curves on a grid of w~), z_ik the weights of run i.
   Lining the peaks up keeps the peak sharp: curves whose peaks lie at 11 and 33 mm would otherwise be averaged into a plateau.
3. After the peak: the curve to its last step in equilibrium, as two numbers, r_end = F_end / F_max and s_end = w_end / w_peak - 1
   (straight line from the peak to the end).
4. Failure type: rupture, crushing or none (wbpipe.failure.classify).

Each number y gets a Gaussian process on the design variables x (scaled to [0, 1] over the ranges of the DoE):
       y(x) ~ GP(m, k),   k(x, x') = s^2 Matern_5/2(r) + s_n^2 delta,   r^2 = sum_j (x_j - x'_j)^2 / l_j^2
   one length l_j per variable (its size ranks the variable: a long l_j means y hardly changes along x_j), the noise s_n^2 either
   fixed to the measured FE scatter or fitted. Targets on log scale where they are positive (F_max, w_peak, s_end).
The failure type gets a Gaussian-process classifier, P(type | x).

A prediction draws S samples of every GP (mean + std * N(0, 1)) and rebuilds S curves; their 5 % and 95 % quantiles at each w are
the band. Runs whose force still rises at the last step (type "none") carry only a lower bound of F_max: they are left out of the
peak GPs and checked afterwards (prediction >= the lower bound).

Data split (wbpipe.doe): the GPs fit the TRAIN sets (reference, screening, fill); the VALIDATION set chooses the settings (Matern
nu, the share of the shapes kept, the inputs; compare()); the TEST set gives the reported error, computed only on request (test=True),
once, at the end. The NOISE runs (designs repeated on other meshes) are not trained on: noise_floor() measures the FE scatter from them.
Within the training runs, k-fold cross-validation (every run predicted by GPs that have not seen it) gives the split-conformal
interval [F e^-q, F e^q] from the out-of-fold log F_max residuals.
"""
from __future__ import annotations

import json
import math
import pickle
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.model_selection import KFold

from .timing import hms

N_GRID = 41                              # points of the lined-up shape on 0 <= w~ <= 1
VAR_SHARE = 0.995                        # the principal shapes kept explain this share of the variance (at most K_MAX)
K_MAX = 4
TYPES = ("rupture", "crushing", "none")

# the inputs of the GPs and their scaling ranges; h_e and h_t enter as their built values (the rule minimum + the sampled excess)
FEATURES = dict(a=(100.0, 160.0), b=(280.0, 380.0), gamma=(0.48, 0.60), h=(15.0, 50.0), e_x=(0.0, 50.0), e_y=(5.0, 50.0),
                n_L=(1.0, 2.0), n_E=(0.0, 6.0), A_f=(1.0, 3.5), s_W=(10.0, 20.0), s_F=(10.0, 20.0), h_e=(0.0, 60.0), h_t=(0.0, 20.0))
DEFAULTS = dict(a=120.0, b=330.0, gamma=0.524, e_x=40.0, e_y=20.0, h=15.0, n_L=1, n_E=0, A_f=1.0, s_W=12.7, s_F=12.7, h_e=0.0, h_t=0.0)   # WB2.0 for runs without a column


# ------------------------------------------------------------------------------------------------------------- data
def curve_numbers(r: dict) -> dict | None:
    """The numbers of one FE result: peak, lined-up shape on the grid, after-peak end, failure type, and the curve itself."""
    from .failure import classify, converged
    rc, _ = converged(r)
    c = rc.get("curve") or {}
    if not c or not c.get("F_kN"):
        return None
    w = np.r_[0.0, np.asarray(c["w"], float)]
    F = np.r_[0.0, np.asarray(c["F_kN"], float)]
    k = int(np.argmax(F))
    if k == 0 or F[k] <= 0:
        return None
    F_max, w_peak = float(F[k]), float(w[k])
    g = np.linspace(0.0, 1.0, N_GRID)
    shape = np.interp(g, w[: k + 1] / w_peak, F[: k + 1] / F_max)
    mode = classify(r).get("mode", "n/a")
    return dict(F_max=F_max, w_peak=w_peak, shape=shape, r_end=float(F[-1] / F_max), s_end=float(w[-1] / w_peak - 1.0),
                after=bool(k < len(F) - 1), mode=mode, censored=(mode == "none" and k == len(F) - 1), w=w, F=F)


def dataset(designs: pd.DataFrame, results: list[dict]) -> pd.DataFrame:
    """One row per design with a usable FE curve: the design variables (missing columns at the WB2.0 values) and the curve numbers."""
    by = {r["uid"]: r for r in results if r.get("ok")}
    rows = []
    for d in designs.to_dict("records"):
        r = by.get(d["uid"])
        q = curve_numbers(r) if r else None
        if q is None:
            continue
        x = {f: float(d[f]) if f in d and pd.notna(d[f]) else float(DEFAULTS[f]) for f in FEATURES}
        rows.append(dict(uid=d["uid"], set=d.get("set", "train"), seq=d.get("seq", -1), mesh_factor=d.get("mesh_factor", 1.0), **x, **q))
    return pd.DataFrame(rows)


def scale(df: pd.DataFrame, features: list[str]) -> np.ndarray:
    lo = np.array([FEATURES[f][0] for f in features]); hi = np.array([FEATURES[f][1] for f in features])
    return (df[features].to_numpy(float) - lo) / (hi - lo)


# ------------------------------------------------------------------------------------------------------------- the GPs
def _gp(n_features: int, noise: float | None, seed: int, nu: float = 2.5) -> GaussianProcessRegressor:
    """Matern (5/2 by default) with one length per input; the noise fixed (measured FE scatter, as a variance of the normalised
    target) or fitted."""
    white = WhiteKernel(noise, "fixed") if noise is not None else WhiteKernel(1e-4, (1e-8, 1e-1))
    k = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(length_scale=np.full(n_features, 0.5), length_scale_bounds=(0.05, 50.0), nu=nu) + white
    return GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=4, random_state=seed)


def _quiet():
    warnings.simplefilter("ignore", category=ConvergenceWarning)
    warnings.simplefilter("ignore", category=UserWarning)


@dataclass
class CurveGP:
    """The fitted surrogate: the inputs it uses, the PCA of the shapes and one GP per number, the type classifier."""
    features: list[str]
    noise: dict = field(default_factory=dict)          # measured FE scatter per target (variance of the normalised target); empty = fitted
    seed: int = 1
    nu: float = 2.5                                    # Matern smoothness (chosen on the validation set)
    var_share: float = VAR_SHARE                       # share of the shape variance the kept shapes explain
    mean_shape: np.ndarray | None = None
    modes: np.ndarray | None = None                    # K x N_GRID
    gps: dict = field(default_factory=dict)
    clf: object = None
    const_type: str | None = None
    n: int = 0
    q_log: float = float("nan")                        # conformal half-width of log F_max
    seconds: float = 0.0

    # targets ------------------------------------------------------------------------------------------------------
    def _targets(self, df: pd.DataFrame) -> dict:
        Z = (np.stack(df["shape"].to_numpy()) - self.mean_shape) @ self.modes.T if self.modes is not None and len(self.modes) else np.zeros((len(df), 0))
        t = dict(logF=np.log(df["F_max"].to_numpy(float)), logw=np.log(df["w_peak"].to_numpy(float)))
        t.update({f"z{k + 1}": Z[:, k] for k in range(Z.shape[1])})
        t["r_end"] = df["r_end"].to_numpy(float)
        t["log_s_end"] = np.log(np.maximum(df["s_end"].to_numpy(float), 1e-3))
        return t

    def fit(self, df: pd.DataFrame) -> "CurveGP":
        t0 = time.time()
        peak = df[~df["censored"]]                       # a lower bound of F_max is no peak
        S = np.stack(peak["shape"].to_numpy())
        self.mean_shape = S.mean(axis=0)
        if len(S) > 2:
            U, s, Vt = np.linalg.svd(S - self.mean_shape, full_matrices=False)
            share = np.cumsum(s ** 2) / max(np.sum(s ** 2), 1e-30)
            K = int(min(K_MAX, np.searchsorted(share, self.var_share) + 1, len(S) - 1))
            self.modes = Vt[:K]
        else:
            self.modes = np.zeros((0, N_GRID))
        X = scale(peak, self.features)
        tg = self._targets(peak)
        aft = peak["after"].to_numpy(bool)
        with warnings.catch_warnings():
            _quiet()
            for name, y in tg.items():
                rows = aft if name in ("r_end", "log_s_end") else np.ones(len(y), bool)
                if rows.sum() < 3:
                    continue
                self.gps[name] = _gp(len(self.features), self.noise.get(name), self.seed, self.nu).fit(X[rows], y[rows])
            Xa, ya = scale(df, self.features), df["mode"].to_numpy()
            if len(set(ya)) > 1:
                self.clf = GaussianProcessClassifier(ConstantKernel(1.0) * Matern(np.full(len(self.features), 0.5), (0.05, 50.0), nu=self.nu),
                                                     random_state=self.seed, n_restarts_optimizer=2).fit(Xa, ya)
            else:
                self.const_type = str(ya[0])
        self.n, self.seconds = len(df), time.time() - t0
        return self

    # prediction ---------------------------------------------------------------------------------------------------
    def numbers(self, df: pd.DataFrame) -> dict:
        """Mean and standard deviation of every number at the designs of df."""
        X = scale(df, self.features)
        out = {}
        for name, gp in self.gps.items():
            m, s = gp.predict(X, return_std=True)
            out[name] = (m, s)
        return out

    def types(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.clf is None:
            return pd.DataFrame({self.const_type: np.ones(len(df))})
        return pd.DataFrame(self.clf.predict_proba(scale(df, self.features)), columns=self.clf.classes_)

    def _rebuild(self, logF, logw, z, r_end, log_s, w_axis):
        """One curve on w_axis from its numbers: shape up to the peak (kept rising), straight line to the end, nothing after."""
        F_max, w_peak = np.exp(logF), np.exp(logw)
        shape = self.mean_shape + (z @ self.modes if len(z) else 0.0)
        shape = np.clip(np.maximum.accumulate(np.clip(shape, 0.0, None)), 0.0, 1.0)
        shape[-1] = 1.0
        wt = w_axis / w_peak
        F = np.interp(wt, np.linspace(0, 1, N_GRID), shape) * F_max
        w_end = w_peak * (1.0 + np.exp(log_s)) if log_s is not None else w_peak
        r = float(np.clip(r_end, 0.0, 1.0)) if r_end is not None else 1.0
        post = (w_axis > w_peak) & (w_axis <= w_end)
        F[post] = F_max * (1.0 + (r - 1.0) * (w_axis[post] - w_peak) / max(w_end - w_peak, 1e-9))
        F[w_axis > w_end] = np.nan
        return F

    def curve(self, design: dict, w_axis: np.ndarray | None = None, n_samples: int = 300, seed: int = 0) -> dict:
        """The predicted curve of one design: mean curve (from the mean numbers), the 5-95 % band from S samples, the peak and
        its interval, the failure type probabilities."""
        row = pd.DataFrame([{f: design.get(f, DEFAULTS.get(f)) for f in self.features}])
        nb = self.numbers(row)
        get = lambda k: (float(nb[k][0][0]), float(nb[k][1][0])) if k in nb else (None, 0.0)   # noqa: E731
        (mF, sF), (mw, sw) = get("logF"), get("logw")
        zs = [get(f"z{k + 1}") for k in range(len(self.modes))]
        (mr, sr), (ms, ss) = get("r_end"), get("log_s_end")
        if w_axis is None:
            w_axis = np.linspace(0.0, 2.2 * math.exp(mw + 2 * sw), 300)
        mean = self._rebuild(mF, mw, np.array([m for m, _ in zs]), mr, ms, w_axis)
        rng = np.random.default_rng(seed)
        draws = []
        for _ in range(n_samples):
            e = lambda m, s: None if m is None else m + s * rng.standard_normal()   # noqa: E731
            draws.append(self._rebuild(e(mF, sF), e(mw, sw), np.array([e(m, s) for m, s in zs]), e(mr, sr), e(ms, ss), w_axis))
        D = np.array(draws)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            lo, hi = np.nanquantile(D, 0.05, axis=0), np.nanquantile(D, 0.95, axis=0)
        p = self.types(row).iloc[0].to_dict()
        q = self.q_log if np.isfinite(self.q_log) else 1.96 * sF
        return dict(w=w_axis, F=mean, F_lo=lo, F_hi=hi, F_max=math.exp(mF), F_max_lo=math.exp(mF - q), F_max_hi=math.exp(mF + q),
                    w_peak=math.exp(mw), types=p)

    def lengths(self) -> pd.DataFrame:
        """The fitted length of every input in every GP (scaled inputs: 1 = the whole range); short = the input matters."""
        rows = {}
        for name, gp in self.gps.items():
            k = gp.kernel_.k1.k2 if hasattr(gp.kernel_, "k1") else gp.kernel_
            rows[name] = np.atleast_1d(k.length_scale)
        return pd.DataFrame(rows, index=self.features).T

    def save(self, path: Path):
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: Path) -> "CurveGP":
        with open(path, "rb") as f:
            return pickle.load(f)


# ------------------------------------------------------------------------------------------------------------- error
def used_features(df: pd.DataFrame) -> list[str]:
    """The inputs that vary in the data; a constant one carries no information (its length would run to the bound)."""
    return [f for f in FEATURES if df[f].nunique() > 1]


def curve_error(model: CurveGP, row: pd.Series) -> float:
    """Mean |F_pred - F_FE| / F_max,FE over the FE steps up to the peak: the error of the curve where it carries the design."""
    k = int(np.argmax(row["F"]))
    w, F = row["w"][1: k + 1], row["F"][1: k + 1]
    p = model.curve(row.to_dict(), w_axis=np.asarray(w), n_samples=1)
    return float(np.nanmean(np.abs(p["F"] - F)) / row["F_max"])


def cross_validate(df: pd.DataFrame, features: list[str] | None = None, folds: int = 5, alpha: float = 0.10, seed: int = 1,
                   noise: dict | None = None, **settings) -> tuple[pd.DataFrame, dict]:
    """k-fold: every run predicted by a surrogate fitted without it. Per run: F_max, w_peak, the curve error up to the peak and
    the predicted type; summary: errors, type accuracy, the conformal half-width q of log F_max."""
    features = features or used_features(df)
    out = []
    kf = KFold(n_splits=min(folds, len(df)), shuffle=True, random_state=seed)
    for tr, te in kf.split(df):
        m = CurveGP(features, noise=noise or {}, seed=seed, **settings).fit(df.iloc[tr])
        nb, pt = m.numbers(df.iloc[te]), m.types(df.iloc[te])
        for j, (i, row) in enumerate(df.iloc[te].iterrows()):
            Fp, wp = math.exp(nb["logF"][0][j]), math.exp(nb["logw"][0][j])
            out.append(dict(uid=row["uid"], F_max=row["F_max"], F_max_cv=Fp, w_peak=row["w_peak"], w_peak_cv=wp, censored=row["censored"],
                            mode=row["mode"], mode_cv=pt.columns[int(np.argmax(pt.iloc[j].to_numpy()))], curve_err=curve_error(m, row)))
    cv = pd.DataFrame(out)
    pk = cv[~cv["censored"]]
    res = np.abs(np.log(pk["F_max"] / pk["F_max_cv"]))
    n = len(res); kq = math.ceil((n + 1) * (1 - alpha))
    q = float(np.sort(res)[min(kq, n) - 1]) if n else float("nan")
    s = dict(n=len(cv), n_censored=int(cv["censored"].sum()), features=features,
             F_max_mape=float(np.mean(np.abs(pk["F_max_cv"] / pk["F_max"] - 1))), F_max_maxerr=float(np.max(np.abs(pk["F_max_cv"] / pk["F_max"] - 1))) if n else float("nan"),
             w_peak_mape=float(np.mean(np.abs(pk["w_peak_cv"] / pk["w_peak"] - 1))),
             curve_err_mean=float(cv["curve_err"].mean()), type_accuracy=float((cv["mode"] == cv["mode_cv"]).mean()),
             q_log=q, interval_factor=float(math.exp(q)), q_is_max=bool(kq > n),
             censored_below=int(((cv["censored"]) & (cv["F_max_cv"] < cv["F_max"])).sum()))
    return cv, s


TRAIN_SETS = ("reference", "screening", "fill", "train")


def evaluate(model: CurveGP, sub: pd.DataFrame) -> dict:
    """The error of a fitted surrogate on runs it has not seen: F_max and w_peak (mean relative), the curve up to the peak, the type."""
    if not len(sub):
        return dict(n=0)
    nb, pt = model.numbers(sub), model.types(sub)
    pk = ~sub["censored"].to_numpy(bool)
    Fp, wp = np.exp(nb["logF"][0]), np.exp(nb["logw"][0])
    F, w = sub["F_max"].to_numpy(float), sub["w_peak"].to_numpy(float)
    return dict(n=len(sub), F_max_mape=float(np.mean(np.abs(Fp[pk] / F[pk] - 1))), F_max_maxerr=float(np.max(np.abs(Fp[pk] / F[pk] - 1))),
                w_peak_mape=float(np.mean(np.abs(wp[pk] / w[pk] - 1))),
                curve_err=float(np.mean([curve_error(model, r) for _, r in sub.iterrows()])),
                type_accuracy=float(np.mean(pt.columns[np.argmax(pt.to_numpy(), axis=1)] == sub["mode"].to_numpy())),
                inside_interval=float(np.mean((F[pk] >= Fp[pk] * math.exp(-model.q_log)) & (F[pk] <= Fp[pk] * math.exp(model.q_log)))) if np.isfinite(model.q_log) else float("nan"))


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Train, validation and test runs of a dataset (a run without a set trains)."""
    if "set" not in df:
        return df, df.iloc[:0], df.iloc[:0]
    return df[df["set"].isin(TRAIN_SETS)], df[df["set"] == "validation"], df[df["set"].isin(("test", "holdout"))]


def noise_floor(df: pd.DataFrame) -> dict:
    """The FE scatter from the noise runs: per design (the screening run and its two other meshes, same sequence index) the
    standard deviation of log F_max and log w_peak, averaged over the designs; as variances of the targets it can fix the GP noise."""
    q = df[df["set"].isin(("screening", "noise"))]
    g = q.groupby("seq").filter(lambda x: len(x) > 1 and (x["set"] == "noise").any()).groupby("seq")
    if not len(g):
        return {}
    sF = g["F_max"].apply(lambda v: np.std(np.log(v), ddof=1)).mean(); sw = g["w_peak"].apply(lambda v: np.std(np.log(v), ddof=1)).mean()
    return dict(designs=int(g.ngroups), sd_log_F_max=float(sF), sd_log_w_peak=float(sw))


def fit_all(df: pd.DataFrame, out_dir: Path | None = None, folds: int = 5, alpha: float = 0.10, seed: int = 1, noise: dict | None = None,
            test: bool = False, log=print, **settings) -> tuple[CurveGP, pd.DataFrame, dict]:
    """Cross-validation on the training runs, the surrogate on all of them, its error on the validation set, and on the test set
    only when test=True (the reported error, looked at once). Saved with its metrics."""
    t0 = time.time()
    train, val, tst = split(df)
    features = used_features(train)
    cv, s = cross_validate(train, features, folds, alpha, seed, noise, **settings)
    model = CurveGP(features, noise=noise or {}, seed=seed, **settings).fit(train)
    model.q_log = s["q_log"]
    s["settings"] = dict(nu=model.nu, var_share=model.var_share)
    s["validation"] = evaluate(model, val)
    s["test"] = evaluate(model, tst) if test else dict(n=int(len(tst)), note="not computed: fit_all(..., test=True) once, at the end")
    s["noise_floor"] = noise_floor(df)
    s["seconds"] = time.time() - t0
    v = s["validation"]
    vtxt = (f"; validation ({v['n']}): F_max {100 * v['F_max_mape']:.1f} %, curve {100 * v['curve_err']:.1f} %, type {100 * v['type_accuracy']:.0f} %"
            if v.get("n") else "")
    log(f"curve GP: {len(train)} training runs, {len(features)} inputs, {len(model.modes)} shapes; CV F_max error {100 * s['F_max_mape']:.1f} % "
        f"(largest {100 * s['F_max_maxerr']:.1f} %), w_peak {100 * s['w_peak_mape']:.1f} %, curve {100 * s['curve_err_mean']:.1f} % of F_max, "
        f"type {100 * s['type_accuracy']:.0f} %; interval x/÷ {s['interval_factor']:.3f}{vtxt}; {hms(s['seconds'])}")
    if out_dir:
        out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
        model.save(out_dir / "curve_gp.pkl")
        cv.to_csv(out_dir / "cv.csv", index=False)
        (out_dir / "metrics.json").write_text(json.dumps(s, indent=1, default=float))
    return model, cv, s


def compare(df: pd.DataFrame, candidates: list[dict], seed: int = 1) -> pd.DataFrame:
    """Settings chosen on the VALIDATION set: each candidate (e.g. dict(nu=1.5), dict(var_share=0.99)) fitted on the training runs
    and scored on the validation runs; the test set is not touched."""
    train, val, _ = split(df)
    features = used_features(train)
    rows = []
    for c in candidates:
        t0 = time.time()
        m = CurveGP(features, seed=seed, **c).fit(train)
        rows.append(dict(**c, **{k: v for k, v in evaluate(m, val).items() if k != "inside_interval"}, seconds=time.time() - t0))
    return pd.DataFrame(rows)


def load_run(run_dir: Path, designs_csv: Path | None = None) -> pd.DataFrame:
    """The dataset of a wbpipe run: its designs (geometry/designs.csv, or a DoE table) joined with its solver results."""
    run_dir = Path(run_dir)
    designs = pd.read_csv(designs_csv or run_dir / "geometry" / "designs.csv")
    results = json.loads((run_dir / "solver" / "results.json").read_text())
    return dataset(designs, results)
