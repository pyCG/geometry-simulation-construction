"""The cracking surrogate with the M-k section tool added, and the benchmark of wbpipe.cr_surrogate repeated on it.

User, 24 Nov 2026: "can you run the linear doe in the M-K tool and add it to the bayesian optimnization and do the same benchmark as you
did for the linear?". The M-k values of every design (wbpipe.mk_features: k^MK, F_cr^MK, w_cr^MK of the module as a beam) enter the GP in
two ways, alone or together:
    M-k inputs   log k^MK and log F_cr^MK, scaled to [0, 1] on the range of the DoE and the candidates, are two more GP inputs (15)
    M-k mean     the GP learns only the correction log(FE / M-k) of its target; the prediction is log M-k + GP
The FE data, the sets (train 152, validation 26, test 24), the noise runs and the outputs are those of wbpipe.cr_surrogate, whose results
(runs/surrogate/fe_elastic/cracking/) stay as they are. Results here: runs/surrogate/fe_elastic/mk/.

Benchmark, the same steps as for the surrogate without M-k:
1. variants (variant_study): every variant x nu (3/2, 5/2) x noise (fitted, FE scatter) of the F_cr model, 5-fold CV in the training
   runs and the validation set; chosen by S = (R2_CV + R2_val) / 2 of F_cr; the test set is shown, never used to choose. The same for k.
2. fit: the chosen k and F_cr models on the training runs, scored on validation and test (R^2, mean error, 5-95 % coverage).
3. other methods (method_study): the regressors of cr_surrogate.METHODS on the chosen target and inputs.
4. learning curve: the same random subsets for the surrogate with and without M-k.
5. Bayesian optimisation of F_cr / V on the candidates of wbpipe.fw_surrogate.candidates (M-k values in mk_features.CANDIDATES_CSV).
6. check designs: the 5 validation and 5 test designs of cr_surrogate.save_check_designs, predicted with and without M-k.

    python -m wbpipe.mk_surrogate all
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

from . import cr_surrogate as cs
from . import fw_surrogate as fs
from . import mk_features as mf
from .timing import hms

OUT = mf.MK
Z90 = cs.Z90
MK_INPUTS = ("k_MK_kN_mm", "F_cr_MK_kN")
#: the M-k quantity that is the prior mean of each target
MK_OF = {"k": "k_MK_kN_mm", "w_cr": "w_cr_MK_mm", "F_cr": "F_cr_MK_kN"}
FE_OF = {"k": "k_kN_mm", "w_cr": "w_cr_mm", "F_cr": "F_cr_kN"}

#: the variants of the F_cr model; target w_cr means F_cr = k w_cr with k from the k model
VARIANTS = {
    "no M-k (as before)": dict(target="w_cr", inputs="13", mean=False),
    "M-k inputs": dict(target="w_cr", inputs="13+MK", mean=False),
    "M-k mean": dict(target="w_cr", inputs="13", mean=True),
    "M-k inputs + mean": dict(target="w_cr", inputs="13+MK", mean=True),
    "M-k alone (2 inputs)": dict(target="w_cr", inputs="MK", mean=False),
    "F_cr: M-k inputs": dict(target="F_cr", inputs="13+MK", mean=False),
    "F_cr: M-k inputs + mean": dict(target="F_cr", inputs="13+MK", mean=True),
}
K_VARIANTS = {
    "no M-k (as before)": dict(target="k", inputs="13", mean=False),
    "M-k inputs": dict(target="k", inputs="13+MK", mean=False),
    "M-k mean": dict(target="k", inputs="13", mean=True),
    "M-k inputs + mean": dict(target="k", inputs="13+MK", mean=True),
}
SETTINGS = cs.SETTINGS


# --------------------------------------------------------------------------------------------------------- data
def load() -> pd.DataFrame:
    """cr_surrogate.load with the M-k values of every run."""
    return mf.attach(cs.load())


def mk_ranges() -> dict:
    """The range of log k^MK and log F_cr^MK over the DoE designs and the candidates: the [0, 1] scale of the M-k inputs."""
    a = pd.read_csv(mf.DESIGNS_CSV)
    c = pd.read_csv(mf.CANDIDATES_CSV)
    out = {}
    for name in MK_INPUTS:
        v = np.log(np.concatenate([a[name].dropna().to_numpy(float), c[name].dropna().to_numpy(float)]))
        out[name] = (float(v.min()), float(v.max()))
    return out


def inputs(df: pd.DataFrame, features: list, kind: str, ranges: dict) -> np.ndarray:
    """The GP inputs: "13" the 13 design inputs scaled by the DoE ranges, "MK" the two M-k inputs, "13+MK" both."""
    from .curve_gp import scale
    cols = []
    if kind in ("13", "13+MK"):
        cols.append(scale(df, features))
    if kind in ("MK", "13+MK"):
        for name in MK_INPUTS:
            lo, hi = ranges[name]
            cols.append(((np.log(df[name].to_numpy(float)) - lo) / (hi - lo))[:, None])
    return np.column_stack(cols)


class Model:
    """One GP of one target (k, w_cr or F_cr) on log scale, with or without the M-k inputs and the M-k prior mean."""

    def __init__(self, v: dict, features: list, ranges: dict, nu: float, noise_sd_log: float | None, seed: int = 1):
        self.v = v
        self.features = features
        self.ranges = ranges
        self.nu = nu
        self.noise_sd_log = noise_sd_log
        self.seed = seed
        self.gp = None

    def _prior(self, df: pd.DataFrame) -> np.ndarray:
        if self.v["mean"]:
            return np.log(df[MK_OF[self.v["target"]]].to_numpy(float))
        return np.zeros(len(df))

    def fit(self, df: pd.DataFrame) -> "Model":
        X = inputs(df, self.features, self.v["inputs"], self.ranges)
        y = np.log(df[FE_OF[self.v["target"]]].to_numpy(float)) - self._prior(df)
        self.gp = cs._fit_gp(X, y, self.nu, self.noise_sd_log, self.seed)
        return self

    def mean_sd(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Mean and standard deviation of log(target) at the rows."""
        X = inputs(df, self.features, self.v["inputs"], self.ranges)
        mu, sd = self.gp.predict(X, return_std=True)
        return mu + self._prior(df), sd


class MkSurrogate:
    """k model and F_cr model (on w_cr, F_cr = k w_cr, or on F_cr, w_cr = F_cr / k); the interface of cr_surrogate.CrSurrogate."""

    def __init__(self, k_model: Model, f_model: Model):
        self.k_model = k_model
        self.f_model = f_model
        self.features = k_model.features

    def mean_sd(self, df: pd.DataFrame, name: str) -> tuple[np.ndarray, np.ndarray]:
        mu_k, sd_k = self.k_model.mean_sd(df)
        if name == "k_kN_mm":
            return mu_k, sd_k
        mu_f, sd_f = self.f_model.mean_sd(df)
        sd = np.sqrt(sd_f ** 2 + sd_k ** 2)
        if self.f_model.v["target"] == "w_cr":
            if name == "w_cr_mm":
                return mu_f, sd_f
            return mu_f + mu_k, sd                     # F_cr = k w_cr
        if name == "F_cr_kN":
            return mu_f, sd_f
        return mu_f - mu_k, sd                         # w_cr = F_cr / k

    def predict(self, df: pd.DataFrame) -> dict:
        out = {}
        for name in cs.OUTPUTS:
            out[name] = np.exp(self.mean_sd(df, name)[0])
        return out


def evaluate(model, sub: pd.DataFrame) -> dict:
    return cs.evaluate(model, sub)


def _context():
    """Data, sets, features, M-k ranges and the FE scatter of every output."""
    from .curve_gp import used_features
    df = load()
    train, val, tst = cs.split(df)
    features = used_features(train)
    nf = cs.noise_floor(df)
    scatter = {"k": nf["sd_log_k_kN_mm"], "w_cr": nf["sd_log_w_cr_mm"], "F_cr": nf["sd_log_F_cr_kN"]}
    return dict(df=df, train=train, val=val, test=tst, features=features, ranges=mk_ranges(), scatter=scatter, noise_floor=nf)


# --------------------------------------------------------------------------------------------------------- 1 variants
def _log_F_cr(f_model: Model, k_model: Model, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    mu, sd = f_model.mean_sd(df)
    if f_model.v["target"] == "w_cr":
        mu_k, sd_k = k_model.mean_sd(df)
        return mu + mu_k, np.sqrt(sd ** 2 + sd_k ** 2)
    return mu, sd


def _cv(make, train: pd.DataFrame, folds: int, seed: int, predict) -> tuple[np.ndarray, np.ndarray]:
    """k-fold cross-validation inside the training runs: every run predicted by a model that has not seen it."""
    from sklearn.model_selection import KFold
    mu_cv = np.zeros(len(train))
    sd_cv = np.zeros(len(train))
    for fit_idx, out_idx in KFold(folds, shuffle=True, random_state=seed).split(train):
        m = make().fit(train.iloc[fit_idx])
        mu, sd = predict(m, train.iloc[out_idx])
        mu_cv[out_idx] = mu
        sd_cv[out_idx] = sd
    return mu_cv, sd_cv


def variant_study(folds: int = 5, recalculate: bool = False, seed: int = 1, log=print) -> pd.DataFrame:
    """Every variant of K_VARIANTS (scored on k) and VARIANTS (scored on F_cr) x nu x noise: CV, validation, test (shown only).
    The F_cr variants on w_cr take k from the k model without M-k (that of cr_surrogate, settings of its metrics). Saved: OUT/variants.csv."""
    path = OUT / "variants.csv"
    if path.exists() and not recalculate:
        return pd.read_csv(path)
    t0 = time.time()
    c = _context()
    train, val, tst = c["train"], c["val"], c["test"]
    base = json.loads((cs.CR / "metrics.json").read_text())["settings"]["k_kN_mm"]
    k_base = Model(K_VARIANTS["no M-k (as before)"], c["features"], c["ranges"], base["nu"],
                   c["scatter"]["k"] if base["noise"] == "FE scatter" else None).fit(train)
    rows = []
    for group, variants, output in (("k", K_VARIANTS, "k_kN_mm"), ("F_cr", VARIANTS, "F_cr_kN")):
        for name, v in variants.items():
            for s in SETTINGS:
                noise = c["scatter"][v["target"]] if s["noise"] == "FE scatter" else None

                def make():
                    return Model(v, c["features"], c["ranges"], s["nu"], noise)

                if group == "k":
                    predict = lambda m, d: m.mean_sd(d)                     # noqa: E731
                else:
                    predict = lambda m, d: _log_F_cr(m, k_base, d)          # noqa: E731
                mu_cv, sd_cv = _cv(make, train, folds, seed, predict)
                cv = cs._score(train[output].to_numpy(float), mu_cv, sd_cv)
                m = make().fit(train)
                va = cs._score(val[output].to_numpy(float), *predict(m, val))
                te = cs._score(tst[output].to_numpy(float), *predict(m, tst))
                rows.append(dict(output=group, variant=name, nu=s["nu"], noise=s["noise"],
                                 cv_R2=cv["R2"], cv_MAPE=cv["MAPE"], cv_coverage=cv["coverage"],
                                 val_R2=va["R2"], val_MAPE=va["MAPE"], val_coverage=va["coverage"],
                                 test_R2=te["R2"], test_MAPE=te["MAPE"], test_coverage=te["coverage"],
                                 S=0.5 * (cv["R2"] + va["R2"])))
            log(f"variants: {group} {name} done, {hms(time.time() - t0)}")
    table = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return table


def chosen(table: pd.DataFrame, output: str, among: list | None = None) -> dict:
    """The row of the largest S = (R2_CV + R2_val) / 2 of one output (k or F_cr), among the named variants if given."""
    sub = table[table["output"] == output]
    if among is not None:
        sub = sub[sub["variant"].isin(among)]
    return sub.sort_values("S", ascending=False).iloc[0].to_dict()


# --------------------------------------------------------------------------------------------------------- 2 fit
def build(c: dict, k_row: dict, f_row: dict, data: pd.DataFrame) -> MkSurrogate:
    """The surrogate of the chosen rows, fitted on data."""
    kv = K_VARIANTS[k_row["variant"]]
    fv = VARIANTS[f_row["variant"]]
    k_noise = c["scatter"]["k"] if k_row["noise"] == "FE scatter" else None
    f_noise = c["scatter"][fv["target"]] if f_row["noise"] == "FE scatter" else None
    k_model = Model(kv, c["features"], c["ranges"], float(k_row["nu"]), k_noise).fit(data)
    f_model = Model(fv, c["features"], c["ranges"], float(f_row["nu"]), f_noise).fit(data)
    return MkSurrogate(k_model, f_model)


def fit(log=print) -> tuple[MkSurrogate, dict]:
    """The chosen k and F_cr models (variant_study) fitted on the training runs; validation and test. Saved: OUT/metrics.json, OUT/surrogate.pkl.
    The surrogate without M-k (the best row among "no M-k (as before)") is scored the same way, beside it."""
    t0 = time.time()
    c = _context()
    table = variant_study(log=log)
    k_row = chosen(table, "k")
    f_row = chosen(table, "F_cr")
    model = build(c, k_row, f_row, c["train"])
    k0 = chosen(table, "k", ["no M-k (as before)"])
    f0 = chosen(table, "F_cr", ["no M-k (as before)"])
    base = build(c, k0, f0, c["train"])
    metrics = dict(n_train=int(len(c["train"])), n_validation=int(len(c["val"])), n_test=int(len(c["test"])), features=c["features"],
                   mk_inputs=list(MK_INPUTS), mk_ranges=c["ranges"], noise_floor=c["noise_floor"],
                   chosen=dict(k=k_row, F_cr=f_row), without_mk=dict(k=k0, F_cr=f0),
                   validation=evaluate(model, c["val"]), test=evaluate(model, c["test"]),
                   validation_without_mk=evaluate(base, c["val"]), test_without_mk=evaluate(base, c["test"]),
                   mk_alone=_mk_alone_scores(c), seconds=time.time() - t0)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float))
    with open(OUT / "surrogate.pkl", "wb") as f:
        pickle.dump(dict(with_mk=model, without_mk=base), f)
    v, t = metrics["validation"], metrics["test"]
    log(f"with M-k: k {k_row['variant']}, F_cr {f_row['variant']} (nu {f_row['nu']}, {f_row['noise']}); validation R2 F_cr "
        f"{v['F_cr_kN']['R2']:.3f}, test R2 F_cr {t['F_cr_kN']['R2']:.3f}, MAPE {t['F_cr_kN']['MAPE']:.3f}; {hms(metrics['seconds'])}")
    return model, metrics


def _mk_alone_scores(c: dict) -> dict:
    """The M-k values themselves as the prediction (no GP): R^2 and mean error on validation and test, per output."""
    out = {}
    for label in ("val", "test"):
        sub = c[label]
        out[label] = {}
        for t in ("k", "F_cr", "w_cr"):
            out[label][t] = fs._scores(sub[FE_OF[t]].to_numpy(float), sub[MK_OF[t]].to_numpy(float))
    return out


# --------------------------------------------------------------------------------------------------------- 3 other methods
def method_study(folds: int = 5, recalculate: bool = False, seed: int = 1, log=print) -> pd.DataFrame:
    """The regressors of cr_surrogate.METHODS in place of the chosen F_cr GP, on its target (minus the M-k mean if it has one) and its
    inputs; k from the chosen k model. 5-fold CV, validation, test (shown only). Saved: OUT/methods.csv."""
    from sklearn.model_selection import KFold
    path = OUT / "methods.csv"
    if path.exists() and not recalculate:
        return pd.read_csv(path)
    t0 = time.time()
    c = _context()
    metrics = json.loads((OUT / "metrics.json").read_text())
    with open(OUT / "surrogate.pkl", "rb") as f:
        model = pickle.load(f)["with_mk"]
    fm = model.f_model
    train, val, tst = c["train"], c["val"], c["test"]

    def X(d):
        return inputs(d, c["features"], fm.v["inputs"], c["ranges"])

    def y(d):
        return np.log(d[FE_OF[fm.v["target"]]].to_numpy(float)) - fm._prior(d)

    y_tr = y(train)
    mean, std = float(y_tr.mean()), float(y_tr.std())
    z_tr = (y_tr - mean) / std
    row = metrics["chosen"]["F_cr"]
    scatter = c["scatter"][fm.v["target"]] / std
    setting = dict(nu=float(row["nu"]), noise=row["noise"])

    def log_F(d, z):
        log_t = z * std + mean + fm._prior(d)
        if fm.v["target"] == "w_cr":
            log_t = log_t + model.k_model.mean_sd(d)[0]
        return log_t

    def score(d, z):
        return fs._scores(d["F_cr_kN"].to_numpy(float), np.exp(log_F(d, z)))

    rows = []
    X_tr = X(train)
    for name in cs.METHODS:
        t1 = time.time()
        z_cv = np.zeros(len(train))
        for fit_idx, out_idx in KFold(folds, shuffle=True, random_state=seed).split(X_tr):
            z_cv[out_idx] = cs._fit_predict(name, X_tr[fit_idx], z_tr[fit_idx], X_tr[out_idx], setting, scatter)
        cv = score(train, z_cv)
        va = score(val, cs._fit_predict(name, X_tr, z_tr, X(val), setting, scatter))
        te = score(tst, cs._fit_predict(name, X_tr, z_tr, X(tst), setting, scatter))
        rows.append(dict(method=name, cv_R2=cv["R2"], cv_MAPE=cv["MAPE"], val_R2=va["R2"], val_MAPE=va["MAPE"],
                         test_R2=te["R2"], test_MAPE=te["MAPE"], S=0.5 * (cv["R2"] + va["R2"]), seconds=time.time() - t1))
        log(f"methods: {name} done, {hms(time.time() - t0)}")
    table = pd.DataFrame(rows)
    table.to_csv(path, index=False)
    return table


# --------------------------------------------------------------------------------------------------------- 4 learning curve
def learning_curve(sizes=cs.SIZES, repeats: int = 5, seed: int = 11, recalculate: bool = False, log=print) -> pd.DataFrame:
    """The surrogates with and without M-k on the same random subsets of n training runs (cr_surrogate.learning_curve's seed and draws),
    scored on the 50 validation and test designs together. Saved: OUT/learning_curve.csv."""
    path = OUT / "learning_curve.csv"
    if path.exists() and not recalculate:
        return pd.read_csv(path)
    t0 = time.time()
    c = _context()
    metrics = json.loads((OUT / "metrics.json").read_text())
    train = c["train"]
    held = pd.concat([c["val"], c["test"]])
    rng = np.random.default_rng(seed)
    rows = []
    for n in sizes:
        n_repeats = 1 if n >= len(train) else repeats
        for rep in range(n_repeats):
            pick = rng.choice(len(train), size=min(n, len(train)), replace=False)
            sub = train.iloc[np.sort(pick)]
            for label, key in (("with M-k", "chosen"), ("without M-k", "without_mk")):
                m = build(c, metrics[key]["k"], metrics[key]["F_cr"], sub)
                ev = evaluate(m, held)
                for name in cs.OUTPUTS:
                    rows.append(dict(model=label, n=len(sub), repeat=rep, output=name, MAPE=ev[name]["MAPE"], R2=ev[name]["R2"],
                                     coverage=ev[name]["coverage"]))
        log(f"learning curve: n = {n} done, {hms(time.time() - t0)}")
    table = pd.DataFrame(rows)
    table.to_csv(path, index=False)
    return table


# --------------------------------------------------------------------------------------------------------- 5 Bayesian optimisation
def optimise(n_next: int = 5, log=print) -> dict:
    """GP on y = log(F_cr / V) over every non-noise run with the inputs and the prior mean of the chosen F_cr variant (prior mean
    log(F_cr^MK / V), so the GP learns log(F_cr / F_cr^MK)); settings of the chosen F_cr model; EI on the candidates of
    mk_features.CANDIDATES_CSV (those of cr_surrogate.optimise, with their M-k values). The same without M-k beside it. Saved: OUT/bo.json."""
    from .curve_gp import used_features
    t0 = time.time()
    c = _context()
    metrics = json.loads((OUT / "metrics.json").read_text())
    data = c["df"][c["df"]["set"] != "noise"].reset_index(drop=True)
    features = used_features(data)
    C = pd.read_csv(mf.CANDIDATES_CSV)
    C = C[C["F_cr_MK_kN"].notna() & C["k_MK_kN_mm"].notna()].reset_index(drop=True)
    y = np.log(data["F_cr_kN"].to_numpy(float)) - np.log(data["volume_l"].to_numpy(float))
    i_best = int(np.argmax(y))
    y_best = float(y[i_best])
    result = dict(objective="F_cr / V [kN per litre of concrete], maximised", n_data=int(len(data)), n_candidates=int(len(C)),
                  best_seen=dict(set=data.loc[i_best, "set"], uid=data.loc[i_best, "uid"], F_cr_per_litre=float(math.exp(y_best)),
                                 F_cr_kN=float(data.loc[i_best, "F_cr_kN"]), volume_l=float(data.loc[i_best, "volume_l"]),
                                 design={f: float(data.loc[i_best, f]) for f in features}))
    keep = ("a", "b", "gamma", "h", "e_x", "e_y", "n_L", "n_E", "A_f", "s_W", "s_F", "h_e", "h_t", "volume_l", "F_cr_MK_kN",
            "pred_F_cr_per_litre", "sd_log", "EI")
    for label, key in (("with_mk", "chosen"), ("without_mk", "without_mk")):
        row = metrics[key]["F_cr"]
        v = VARIANTS[row["variant"]]
        noise = c["noise_floor"]["sd_log_F_cr_kN"] if row["noise"] == "FE scatter" else None
        prior = np.zeros(len(data))
        prior_c = np.zeros(len(C))
        if v["mean"]:
            prior = np.log(data["F_cr_MK_kN"].to_numpy(float)) - np.log(data["volume_l"].to_numpy(float))
            prior_c = np.log(C["F_cr_MK_kN"].to_numpy(float)) - np.log(C["volume_l"].to_numpy(float))
        gp = cs._fit_gp(inputs(data, features, v["inputs"], c["ranges"]), y - prior, float(row["nu"]), noise)
        mu, sd = gp.predict(inputs(C, features, v["inputs"], c["ranges"]), return_std=True)
        mu = mu + prior_c
        Ck = C.copy()
        Ck["pred_F_cr_per_litre"] = np.exp(mu)
        Ck["sd_log"] = sd
        Ck["EI"] = fs.expected_improvement(mu, sd, y_best)
        best = Ck.iloc[int(np.argmax(mu))]
        nxt = Ck.sort_values("EI", ascending=False).head(n_next)
        top = set(Ck.sort_values("pred_F_cr_per_litre", ascending=False).head(50).index)
        result[label] = dict(variant=row["variant"], nu=float(row["nu"]), noise=row["noise"],
                             best_predicted={k: float(best[k]) for k in keep},
                             next_to_run=[{k: float(r[k]) for k in keep} for _, r in nxt.iterrows()],
                             top50=sorted(int(i) for i in top))
        result[label + "_pred"] = Ck["pred_F_cr_per_litre"].to_numpy().tolist()
    a = set(result["with_mk"]["top50"])
    b = set(result["without_mk"]["top50"])
    result["top50_shared"] = len(a & b)
    result["rank_correlation"] = float(pd.Series(result["with_mk_pred"]).corr(pd.Series(result["without_mk_pred"]), method="spearman"))
    result["seconds"] = time.time() - t0
    (OUT / "bo.json").write_text(json.dumps(result, indent=1))
    log(f"BO (F_cr / V): best seen {result['best_seen']['F_cr_per_litre']:.3f} kN/L; best predicted with M-k "
        f"{result['with_mk']['best_predicted']['pred_F_cr_per_litre']:.3f}, without {result['without_mk']['best_predicted']['pred_F_cr_per_litre']:.3f} kN/L; "
        f"top 50 shared {result['top50_shared']}; rank corr {result['rank_correlation']:.2f}; {hms(result['seconds'])}")
    return result


# --------------------------------------------------------------------------------------------------------- 6 check designs
def check_table() -> pd.DataFrame:
    """The 5 validation and 5 test check designs of cr_surrogate (cracking/check/), predicted with and without M-k beside the FE."""
    models = pickle.load(open(OUT / "surrogate.pkl", "rb"))
    df = load()
    rows = []
    for part in ("validation", "test"):
        d = pd.read_csv(cs.CHECK / f"{part}_designs.csv")
        for _, r in d.iterrows():
            hit = df[df["uid"] == r["uid"]].head(1)
            row = dict(set=part, uid=r["uid"], FE_F_cr_kN=float(r["FE_F_cr_kN"]), MK_F_cr_kN=float(hit["F_cr_MK_kN"].iloc[0]))
            for label in ("with_mk", "without_mk"):
                mu, sd = models[label].mean_sd(hit, "F_cr_kN")
                row[f"{label}_F_cr_kN"] = float(np.exp(mu[0]))
                row[f"{label}_err_%"] = 100.0 * (math.exp(mu[0]) / row["FE_F_cr_kN"] - 1.0)
                row[f"{label}_in_band"] = bool(math.exp(mu[0] - Z90 * sd[0]) <= row["FE_F_cr_kN"] <= math.exp(mu[0] + Z90 * sd[0]))
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "check_designs.csv", index=False)
    return out


# --------------------------------------------------------------------------------------------------------- 7 BO designs in the FE
BO_FE = OUT / "bo_fe"


def bo_designs() -> pd.DataFrame:
    """The five next runs (largest EI) of the optimisation with and without M-k as DoE rows (c, L_z from the module), set "test" so that
    wbpipe.doe_fe runs them, in their own folder BO_FE. Saved: BO_FE/doe.csv."""
    from .design import Design
    from .doe import uid
    from .geometry import describe
    bo = json.loads((OUT / "bo.json").read_text())
    rows = []
    for label in ("with_mk", "without_mk"):
        for rank, r in enumerate(bo[label]["next_to_run"]):
            row = {k: float(r[k]) for k in ("a", "b", "gamma", "h", "e_x", "e_y", "n_L", "n_E", "A_f", "s_W", "s_F", "h_e", "h_t")}
            g = describe(Design(a=row["a"], b=row["b"], gamma=row["gamma"], e_x=row["e_x"], e_y=row["e_y"], h=row["h"]))
            row.update(c=g["c"], L_z=g["L_z"], volume_l=float(r["volume_l"]), mesh_factor=1.0, set="test", seq=len(rows),
                       bo=label, rank=rank, pred_F_cr_per_litre=float(r["pred_F_cr_per_litre"]), sd_log=float(r["sd_log"]),
                       F_cr_MK_kN=float(r["F_cr_MK_kN"]))
            row["uid"] = uid(row)
            rows.append(row)
    BO_FE.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(BO_FE / "doe.csv", index=False)
    return df


def bo_check(processes: int = 2, recalculate: bool = False, log=print) -> pd.DataFrame:
    """The proposals of bo_designs solved with the linear elastic FE (the model of the DoE): FE F_cr / V against the predicted value and
    its 5-95 % band. Results on disk are reused (doe_fe skips them). Saved: BO_FE/check.csv."""
    from .doe_fe import run_doe
    path = BO_FE / "check.csv"
    if path.exists() and not recalculate:
        return pd.read_csv(path)
    rows = bo_designs()
    run_doe(sets=["test"], processes=processes, stage_dir=BO_FE, doe_csv=BO_FE / "doe.csv", law="elastic", log=log)
    out = []
    for _, r in rows.iterrows():
        res = list((BO_FE / "results").glob(f"{r['uid']}_*.json"))
        q = json.loads(res[0].read_text()) if res else {}
        F = q.get("F_cr_kN") if q.get("ok") else None
        fe = float(F) / r["volume_l"] if F else math.nan
        lo = r["pred_F_cr_per_litre"] * math.exp(-Z90 * r["sd_log"])
        hi = r["pred_F_cr_per_litre"] * math.exp(Z90 * r["sd_log"])
        out.append(dict(bo=r["bo"], rank=int(r["rank"]), uid=r["uid"], h=r["h"], n_E=r["n_E"], h_e=r["h_e"], h_t=r["h_t"], volume_l=r["volume_l"],
                        pred_F_cr_per_litre=r["pred_F_cr_per_litre"], p05=lo, p95=hi, FE_F_cr_kN=F if F else math.nan, FE_F_cr_per_litre=fe,
                        in_band=bool(lo <= fe <= hi) if F else False, ok=bool(q.get("ok")), error=q.get("error", "")[:80]))
    table = pd.DataFrame(out)
    table.to_csv(path, index=False)
    return table


def run_all(recalculate: bool = False, log=print) -> None:
    variant_study(recalculate=recalculate, log=log)
    fit(log=log)
    method_study(recalculate=recalculate, log=log)
    learning_curve(recalculate=recalculate, log=log)
    optimise(log=log)
    check_table()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wbpipe.mk_surrogate")
    ap.add_argument("step", choices=["variants", "fit", "methods", "learning", "optimise", "check", "bo_fe", "all"])
    ap.add_argument("--recalculate", action="store_true")
    a = ap.parse_args(argv)
    from .paths import add_thesis_packages
    add_thesis_packages()
    import wbpipe.mk_surrogate as ms                  # the module under its own name, so the pickle names wbpipe.mk_surrogate
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if a.step == "variants":
            ms.variant_study(recalculate=a.recalculate)
        elif a.step == "fit":
            ms.fit()
        elif a.step == "methods":
            ms.method_study(recalculate=a.recalculate)
        elif a.step == "learning":
            ms.learning_curve(recalculate=a.recalculate)
        elif a.step == "optimise":
            ms.optimise()
        elif a.step == "check":
            print(ms.check_table().to_string())
        elif a.step == "bo_fe":
            print(ms.bo_check(recalculate=a.recalculate).to_string())
        else:
            ms.run_all(a.recalculate)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
