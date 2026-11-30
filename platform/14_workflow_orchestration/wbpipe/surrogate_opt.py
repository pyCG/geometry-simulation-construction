"""Surrogate optimisation as in Ha and Carstensen (2024): the surrogate models the objective, and it decides where the next simulation runs.

User, 24 Nov 2026: "there is a Ha-Carstensen Paper on my downloads, they use the surrogate for the objective function not for the
simulations, so we need to find out in which points to run the simulation".

Ha, D., Carstensen, J. V. (2024). Automatic hyperparameter tuning of topology optimization algorithms using surrogate optimization.
Struct. Multidisc. Optim. 67:157. They solve min f(y) with Matlab's surrogateopt: a few seed points (symmetric Latin hypercube), a cubic
radial basis function (RBF) with a linear tail through the evaluated values (Gutmann 2001), and new points one at a time where a merit
function of the surrogate value and the distance to the evaluated points is lowest (Regis and Shoemaker 2007); every new point is one full
simulation; failed runs are penalised in the objective. Budgets 15 seeds + 45 points (12 parameters) work best for them (their Fig. 11).

Here (the one-layer module of wbpipe.doe_geo: inputs a, b, gamma, h, e_x, e_y, WB2.0 reinforcement with one layer, no thickenings, no
self-weight):
    objective   f(x) = -log(F_cr / V)        F_cr the cracking force [kN], V = h x flat area [l] (no thickenings, so V is the concrete)
    simulation  "mk": the M-k tool (0.3 s; the test bench), "fe": the linear elastic FE of the DoE (wbpipe.doe_fe, about 40 s)
    failure     a design the module package cannot build or whose supports or load band are not found: f = the largest f seen so far

The loop (one trial):
1. seeds: n_seed points of a Latin hypercube in [0, 1]^6, simulated;
2. surrogate: s(u) = sum_i lambda_i |u - u_i|^3 + c_0 + c^T u through all (u_i, f_i);
3. candidates: 1000 points, half the best point so far plus N(0, sigma^2) on every coordinate (clipped to [0, 1]), half uniform;
4. merit m(u) = w s~(u) + (1 - w) (1 - d~(u)), s~ the surrogate and d~ the distance to the nearest evaluated point, both scaled to
   [0, 1] over the candidates; w cycles through 0.3, 0.5, 0.8, 0.95 (from searching far to searching near the best point);
5. the candidate of the smallest merit is simulated; sigma halves after 3 points without improvement and doubles after 3 with
   improvement (0.2 at the start, back to 0.2 below 0.005);
6. repeat 2-5 until n_total simulations.

    python -m wbpipe.surrogate_opt bench          # M-k test bench: settings, trials, against a fixed DoE + GP
    python -m wbpipe.surrogate_opt fe             # one run with the FE as the simulation
"""
from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import PROD
from .timing import hms

OUT = PROD / "runs" / "surrogate" / "surrogate_opt"
WEIGHTS = (0.3, 0.5, 0.8, 0.95)
N_CAND = 1000
SIGMA0 = 0.2
SIGMA_MIN = 0.005


# --------------------------------------------------------------------------------------------------------- design and simulations
def design_of(u: np.ndarray) -> dict | None:
    """The one-layer design of a point u of [0, 1]^6 with its measures (c, L_z, V, ...); None if it cannot be built."""
    from . import doe
    from .doe_geo import FIXED_1L, VARIABLES_1L, _row
    from .geometry import InvalidDesign
    row = _row(np.asarray(u, float), VARIABLES_1L, FIXED_1L)
    try:
        return doe.check(row)
    except InvalidDesign:
        return None
    except Exception:
        return None


def simulate_mk(row: dict) -> float | None:
    """F_cr [kN] of the M-k tool without self-weight; None if it gives none."""
    from . import mk_features as mf
    x = {name: float(row[name]) for name in mf.INPUTS}
    x["volume_l"] = float(row["volume_l"])
    r = mf.mk_design(x, self_weight=False)
    F = r.get("F_cr_MK_kN")
    if F is None or not np.isfinite(F) or F <= 0:
        return None
    return float(F)


CURVE = ("F_cr_kN", "w_cr_mm", "F_max_kN", "w_max_mm")


def simulate_mk_curve(row: dict) -> dict | None:
    """The M-k force-deflection curve of a design without self-weight (mk_features.mk_curve): its F_cr, w_cr, F_max, w_max; None if the
    M-k tool gives no cracking point."""
    from . import mk_features as mf
    x = {name: float(row[name]) for name in mf.INPUTS}
    x["volume_l"] = float(row["volume_l"])
    r = mf.mk_curve(x)
    vals = {k: float(r[k]) for k in CURVE}
    if not all(np.isfinite(v) and v > 0 for v in vals.values()):
        return None
    return vals


FE_STAGE = OUT / "fe"


def simulate_fe(row: dict, threads: int = 8) -> float | None:
    """F_cr [kN] of the linear elastic FE (the model of the DoE, no self-weight); results kept in FE_STAGE, a design on disk is not run again."""
    from . import doe
    from .doe_fe import run_doe
    FE_STAGE.mkdir(parents=True, exist_ok=True)
    csv = FE_STAGE / "doe.csv"
    r = dict(row, set="test", seq=0, mesh_factor=1.0)
    r["uid"] = doe.uid(r)
    rows = pd.read_csv(csv) if csv.exists() else pd.DataFrame()
    if rows.empty or r["uid"] not in set(rows["uid"]):
        r["seq"] = len(rows)
        rows = pd.concat([rows, pd.DataFrame([r])], ignore_index=True)
        rows.to_csv(csv, index=False)
    run_doe(sets=["test"], processes=1, threads=threads, stage_dir=FE_STAGE, doe_csv=csv, law="elastic", self_weight=False,
            log=lambda *a, **k: None)
    res = list((FE_STAGE / "results").glob(f"{r['uid']}_*.json"))
    if not res:
        return None
    q = json.loads(res[0].read_text())
    F = q.get("F_cr_kN") if q.get("ok") else None
    if F is None or not np.isfinite(F) or F <= 0:
        return None
    return float(F)


SIMULATIONS = {"mk": simulate_mk, "fe": simulate_fe, "mk_curve": simulate_mk_curve}


# --------------------------------------------------------------------------------------------------------- cubic RBF
class CubicRBF:
    """s(u) = sum_i lambda_i r_i^3 + c_0 + c^T u, r_i = |u - u_i|; interpolates the data (Gutmann 2001)."""

    def fit(self, U: np.ndarray, f: np.ndarray) -> "CubicRBF":
        n, d = U.shape
        R = np.sqrt(((U[:, None, :] - U[None, :, :]) ** 2).sum(axis=2))
        Phi = R ** 3
        P = np.column_stack([np.ones(n), U])
        A = np.zeros((n + d + 1, n + d + 1))
        A[:n, :n] = Phi
        A[:n, n:] = P
        A[n:, :n] = P.T
        rhs = np.concatenate([f, np.zeros(d + 1)])
        sol = np.linalg.lstsq(A, rhs, rcond=None)[0]
        self.U = U
        self.lam = sol[:n]
        self.c = sol[n:]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        R = np.sqrt(((X[:, None, :] - self.U[None, :, :]) ** 2).sum(axis=2))
        return (R ** 3) @ self.lam + self.c[0] + X @ self.c[1:]


# --------------------------------------------------------------------------------------------------------- one trial
def run_trial(n_seed: int, n_total: int, simulation: str = "mk", seed: int = 0, log=None) -> pd.DataFrame:
    """One surrogate optimisation: n_seed Latin hypercube points, then one point at a time to n_total simulations. Returns one row per
    point: step, phase (seed or search), u, the design inputs, ok, F_cr, V, objective F_cr / V, best so far, sigma, w."""
    from scipy.stats import qmc
    from .doe_geo import VARIABLES_1L
    sim = SIMULATIONS[simulation]
    names = [v.name for v in VARIABLES_1L]
    d = len(names)
    rng = np.random.default_rng(seed)
    U, f, rows = [], [], []
    t0 = time.time()

    def evaluate(u, phase, sigma=np.nan, w=np.nan):
        row = design_of(u)
        res = sim(row) if row is not None else None
        extra = {}
        if isinstance(res, dict):                      # the curve simulation: F_cr drives the objective, the rest is recorded
            extra = res
            res = res["F_cr_kN"]
        F = res
        ok = F is not None
        value = -math.log(F / row["volume_l"]) if ok else np.nan
        U.append(np.asarray(u, float))
        f.append(value)
        rec = dict(step=len(rows), phase=phase, ok=ok, F_cr_kN=F if ok else np.nan,
                   V_l=row["volume_l"] if row is not None else np.nan, F_per_V=(F / row["volume_l"]) if ok else np.nan,
                   sigma=sigma, w=w, seconds=time.time() - t0)
        for j, name in enumerate(names):
            rec[name] = float(row[name]) if row is not None else np.nan
            rec[f"u_{name}"] = float(u[j])
        for k in CURVE:
            if k != "F_cr_kN" and simulation == "mk_curve":
                rec[k] = extra.get(k, np.nan)
        rows.append(rec)
        if log:
            log(f"  [{hms(time.time() - t0)}] {phase} {len(rows)}/{n_total}: " +
                (f"F_cr {F:.3f} kN, F/V {F / row['volume_l']:.4f} kN/l" if ok else "failed"))

    for u in qmc.LatinHypercube(d=d, seed=seed).random(n_seed):
        evaluate(u, "seed")
    sigma = SIGMA0
    k_w = 0
    success = 0
    failure = 0
    while len(rows) < n_total:
        Ua = np.array(U)
        fa = np.array(f)
        good = np.isfinite(fa)
        if good.sum() < d + 2:                         # too few successful points for the RBF: one more random point
            evaluate(rng.random(d), "seed")
            continue
        fill = np.where(good, fa, np.nanmax(fa))       # a failed design gets the worst value seen (penalty)
        rbf = CubicRBF().fit(Ua, fill)
        best = Ua[int(np.nanargmin(fa))]
        near = np.clip(best + sigma * rng.standard_normal((N_CAND // 2, d)), 0.0, 1.0)
        far = rng.random((N_CAND - N_CAND // 2, d))
        C = np.vstack([near, far])
        s = rbf.predict(C)
        dist = np.sqrt(((C[:, None, :] - Ua[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
        keep = dist > 1e-3
        C, s, dist = C[keep], s[keep], dist[keep]
        s_t = (s - s.min()) / (s.max() - s.min() + 1e-12)
        d_t = (dist - dist.min()) / (dist.max() - dist.min() + 1e-12)
        w = WEIGHTS[k_w % len(WEIGHTS)]
        merit = w * s_t + (1.0 - w) * (1.0 - d_t)
        u_new = C[int(np.argmin(merit))]
        f_best = np.nanmin(fa)
        evaluate(u_new, "search", sigma, w)
        k_w += 1
        if np.isfinite(f[-1]) and f[-1] < f_best - 1e-3 * abs(f_best):
            success += 1
            failure = 0
        else:
            failure += 1
            success = 0
        if success >= 3:
            sigma = min(2.0 * sigma, 0.5)
            success = 0
        if failure >= 3:
            sigma = sigma / 2.0
            failure = 0
        if sigma < SIGMA_MIN:
            sigma = SIGMA0
    table = pd.DataFrame(rows)
    table["best_F_per_V"] = table["F_per_V"].cummax()
    return table


# --------------------------------------------------------------------------------------------------------- the fixed-DoE baseline
def run_doe_gp(n_total: int, seed: int = 0, n_cand: int = 3000) -> pd.DataFrame:
    """What the earlier surrogates do, with the same budget: n_total - 1 Halton points simulated, a GP (Matern 5/2) on log(F_cr / V),
    the last simulation at the GP's best candidate. M-k only."""
    from scipy.stats import qmc
    from .curve_gp import _gp, _quiet
    from .doe_geo import VARIABLES_1L
    names = [v.name for v in VARIABLES_1L]
    U = qmc.Halton(d=len(names), scramble=True, seed=seed).random(n_total - 1)
    rows = []
    for u in U:
        row = design_of(u)
        F = simulate_mk(row) if row is not None else None
        rows.append(dict(step=len(rows), phase="doe", ok=F is not None, F_per_V=(F / row["volume_l"]) if F else np.nan, u=u))
    ok = [r for r in rows if r["ok"]]
    X = np.array([r["u"] for r in ok])
    y = np.log([r["F_per_V"] for r in ok])
    gp = _gp(X.shape[1], None, seed, nu=2.5)
    with warnings.catch_warnings():
        _quiet()
        gp.fit(X, y)
    C = qmc.Halton(d=len(names), scramble=True, seed=seed + 99).random(n_cand)
    u = C[int(np.argmax(gp.predict(C)))]
    row = design_of(u)
    F = simulate_mk(row) if row is not None else None
    rows.append(dict(step=len(rows), phase="gp best", ok=F is not None, F_per_V=(F / row["volume_l"]) if F else np.nan, u=u))
    table = pd.DataFrame(rows).drop(columns=["u"])
    table["best_F_per_V"] = table["F_per_V"].cummax()
    return table


# --------------------------------------------------------------------------------------------------------- reference optimum (M-k)
def mk_optimum(n: int = 4000, starts: int = 4, processes: int = 8, recalculate: bool = False, log=print) -> dict:
    """The best F_cr / V of the M-k tool: n Halton points (in parallel), then Nelder-Mead from the best ``starts`` of them on the M-k
    tool itself. Saved: OUT/mk_optimum.json."""
    path = OUT / "mk_optimum.json"
    if path.exists() and not recalculate:
        return json.loads(path.read_text())
    from concurrent.futures import ProcessPoolExecutor
    from scipy.optimize import minimize
    from scipy.stats import qmc
    t0 = time.time()
    U = qmc.Halton(d=6, scramble=True, seed=123).random(n)
    with ProcessPoolExecutor(max_workers=processes) as pool:
        vals = list(pool.map(_mk_value, U, chunksize=16))
    vals = np.array(vals)
    order = np.argsort(-np.nan_to_num(vals, nan=-1.0))
    log(f"M-k optimum: {n} points, best {np.nanmax(vals):.4f} kN/l, {hms(time.time() - t0)}")

    def neg(u):
        v = _mk_value(np.clip(u, 0.0, 1.0))
        return -v if np.isfinite(v) else 0.0

    best_u, best_v = U[order[0]], vals[order[0]]
    for i in order[:starts]:
        res = minimize(neg, U[i], method="Nelder-Mead", options=dict(maxfev=300, xatol=1e-3, fatol=1e-6))
        if -res.fun > best_v:
            best_u, best_v = np.clip(res.x, 0.0, 1.0), -res.fun
    row = design_of(best_u)
    out = dict(F_per_V=float(best_v), u=best_u.tolist(), design={k: float(row[k]) for k in ("a", "b", "gamma", "h", "e_x", "e_y")},
               n_points=n, halton_best=float(np.nanmax(vals)), share_valid=float(np.isfinite(vals).mean()), seconds=time.time() - t0)
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    log(f"M-k optimum after Nelder-Mead: {best_v:.4f} kN/l at {out['design']}, {hms(out['seconds'])}")
    return out


def _mk_value(u) -> float:
    from .paths import add_thesis_packages
    add_thesis_packages()
    row = design_of(u)
    if row is None:
        return np.nan
    F = simulate_mk(row)
    return F / row["volume_l"] if F else np.nan


# --------------------------------------------------------------------------------------------------------- full M-k optimisation
def _mk_objective(u) -> float:
    """f(u) = -ln(F_cr / V) of the M-k tool; a design that cannot be built gets 10 (far above every real value, about -0.6 to 3.3)."""
    v = _mk_value(np.clip(np.asarray(u, float), 0.0, 1.0))
    return -math.log(v) if np.isfinite(v) and v > 0 else 10.0


def mk_full(seeds=(0, 1, 2, 3, 4), popsize: int = 15, maxiter: int = 40, processes: int = 8, recalculate: bool = False,
            log=print) -> pd.DataFrame:
    """The full optimisation on the M-k tool, without a surrogate: differential evolution (scipy, best1bin, population popsize x 6,
    every member one M-k evaluation, no polishing) from several seeds. One row per generation and seed: M-k evaluations so far, best
    F_cr / V so far, the best design, the time. Saved: OUT/mk_full.csv."""
    path = OUT / "mk_full.csv"
    if path.exists() and not recalculate:
        return pd.read_csv(path)
    from scipy.optimize import differential_evolution
    from .doe_geo import VARIABLES_1L
    names = [v.name for v in VARIABLES_1L]
    rows = []
    for seed in seeds:
        t0 = time.time()
        history = []

        def record(intermediate_result):
            history.append(dict(nfev=int(intermediate_result.nfev), f=float(intermediate_result.fun), u=np.array(intermediate_result.x),
                                seconds=time.time() - t0))

        res = differential_evolution(_mk_objective, [(0.0, 1.0)] * len(names), popsize=popsize, maxiter=maxiter, seed=seed, polish=False,
                                     tol=1e-8, updating="deferred", workers=processes, callback=record)
        for k, h in enumerate(history):
            row = so_design_row(h["u"], names)
            rows.append(dict(seed=seed, generation=k + 1, evaluations=h["nfev"], best_F_per_V=math.exp(-h["f"]), seconds=h["seconds"],
                             **row))
        log(f"full M-k optimisation, seed {seed}: best {math.exp(-res.fun):.4f} kN/l after {res.nfev} M-k evaluations, "
            f"{hms(time.time() - t0)}")
    table = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return table


def so_design_row(u, names) -> dict:
    """The scaled point u and the design variables it stands for."""
    from .doe_geo import VARIABLES_1L
    out = {}
    for j, v in enumerate(VARIABLES_1L):
        out[f"u_{v.name}"] = float(u[j])
        out[v.name] = float(v.from_unit(np.array([u[j]]))[0])
    return out


# --------------------------------------------------------------------------------------------------------- predicting the curve
TEST_SETS_CSV = OUT / "curve_test_sets.csv"


def curve_test_sets(n_global: int = 200, n_near: int = 100, radius: float = 0.1, recalculate: bool = False, processes: int = 8) -> pd.DataFrame:
    """The designs on which the predicted curve is checked, with their M-k curve values: "global" n_global Halton points over the box,
    "near" n_near points uniform within +-radius (scaled) of the M-k optimum, "optimum" the optimum itself, "WB2.0" the reference."""
    if TEST_SETS_CSV.exists() and not recalculate:
        return pd.read_csv(TEST_SETS_CSV)
    from concurrent.futures import ProcessPoolExecutor
    from scipy.stats import qmc
    from . import doe
    from .doe_geo import VARIABLES_1L
    opt = np.array(json.loads((OUT / "mk_optimum.json").read_text())["u"])
    U = [("global", u) for u in qmc.Halton(d=6, scramble=True, seed=321).random(n_global)]
    rng = np.random.default_rng(5)
    U += [("near", np.clip(opt + rng.uniform(-radius, radius, 6), 0.0, 1.0)) for _ in range(n_near)]
    U += [("optimum", opt)]
    ref = []
    for v in VARIABLES_1L:
        ref.append((doe.REFERENCE[v.name] - v.lo) / (v.hi - v.lo))
    U += [("WB2.0", np.array(ref))]
    with ProcessPoolExecutor(max_workers=processes) as pool:
        vals = list(pool.map(_curve_at, [u for _, u in U], chunksize=8))
    rows = []
    for (label, u), v in zip(U, vals):
        if v is None:
            continue
        rows.append(dict(set=label, **{f"u_{n}": float(x) for n, x in zip(("a", "b", "gamma", "h", "e_x", "e_y"), u)}, **v))
    t = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(TEST_SETS_CSV, index=False)
    return t


def _curve_at(u):
    from .paths import add_thesis_packages
    add_thesis_packages()
    row = design_of(np.asarray(u, float))
    return simulate_mk_curve(row) if row is not None else None


def _rbf_predict(U: np.ndarray, Y: dict, V: np.ndarray) -> dict:
    """One cubic RBF per curve value on ln y, fitted on (U, Y), evaluated at V; returns the predicted values."""
    out = {}
    for k in CURVE:
        rbf = CubicRBF().fit(U, np.log(Y[k]))
        out[k] = np.exp(rbf.predict(V))
    return out


def _curve_trial(args):
    """One trial of the curve study: the loop (objective F_cr / V) or the fixed Halton DoE, n_total M-k curve simulations, then one RBF per
    curve value; the relative error on every test design."""
    from .paths import add_thesis_packages
    add_thesis_packages()
    method, n_seed, n_total, seed = args
    from scipy.stats import qmc
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if method == "surrogate loop":
            t = run_trial(n_seed, n_total, "mk_curve", seed)
            t = t[t["ok"]]
            U = t[[f"u_{n}" for n in ("a", "b", "gamma", "h", "e_x", "e_y")]].to_numpy()
            Y = {k: t[k].to_numpy(float) for k in CURVE}
        else:
            Us, Ys = [], {k: [] for k in CURVE}
            for u in qmc.Halton(d=6, scramble=True, seed=seed).random(n_total):
                v = _curve_at(u)
                if v is None:
                    continue
                Us.append(u)
                for k in CURVE:
                    Ys[k].append(v[k])
            U = np.array(Us)
            Y = {k: np.array(v) for k, v in Ys.items()}
    test = pd.read_csv(TEST_SETS_CSV)
    V = test[[f"u_{n}" for n in ("a", "b", "gamma", "h", "e_x", "e_y")]].to_numpy()
    pred = _rbf_predict(U, Y, V)
    rows = []
    for i in range(len(test)):
        for k in CURVE:
            rows.append(dict(method=method, trial=seed, n_total=n_total, test=test["set"].iloc[i], design=i, output=k,
                             true=float(test[k].iloc[i]), pred=float(pred[k][i]), rel_err=float(pred[k][i] / test[k].iloc[i] - 1.0)))
    return pd.DataFrame(rows)


def curve_study(trials: int = 20, n_seed: int = 10, n_total: int = 30, processes: int = 8, recalculate: bool = False, log=print) -> pd.DataFrame:
    """The surrogate loop and the fixed DoE, ``trials`` each with n_total M-k curve simulations, one RBF per curve value; the error of the
    predicted F_cr, w_cr, F_max, w_max on the test sets. Saved: OUT/curve_study.csv (one row per trial, test design and value)."""
    path = OUT / "curve_study.csv"
    if path.exists() and not recalculate:
        return pd.read_csv(path)
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time()
    curve_test_sets()
    jobs = [("surrogate loop", n_seed, n_total, k) for k in range(trials)] + [("fixed DoE", 0, n_total, k) for k in range(trials)]
    out = []
    with ProcessPoolExecutor(max_workers=processes) as pool:
        for i, t in enumerate(pool.map(_curve_trial, jobs)):
            out.append(t)
            if (i + 1) % 10 == 0:
                log(f"curve study: {i + 1}/{len(jobs)} trials, {hms(time.time() - t0)}")
    table = pd.concat(out, ignore_index=True)
    table.to_csv(path, index=False)
    log(f"curve study: {len(jobs)} trials, {hms(time.time() - t0)}")
    return table


# --------------------------------------------------------------------------------------------------------- the MDO objective
# User, 24 Nov 2026: the objective is that of the MDO of the WB-Workflow (wbpipe.mdo: maximise M_R = F_max L / 4, minimise GWP and cost),
# handled as Ha and Carstensen handle several goals (their Eq. 9): one scalar objective, the performance plus zeta times the squared
# deviation from a prescribed material use, zeta calibrated on an initial run.
#     f(u) = -ln M_R(u) + zeta (GWP(u) / GWP_0 - 1)^2,   GWP_0 = GWP of WB2.0,   M_R = F_max L / 4 (F_max from the M-k curve)
MDO_JSON = OUT / "mdo_setup.json"


def mdo_terms(row: dict) -> dict | None:
    """M_R [kNm], GWP [kg CO2-eq], cost [EUR] and the M-k curve values of one design; None if the M-k tool gives no curve."""
    from .mdo import gwp_cost
    curve = simulate_mk_curve(row)
    if curve is None:
        return None
    M_R = curve["F_max_kN"] * float(row["span_m"]) / 4.0
    gwp, cost = gwp_cost(float(row["area_m2"]), float(row["volume_l"]))
    return dict(curve, M_R_kNm=M_R, gwp=float(gwp), cost=float(cost), V_l=float(row["volume_l"]), area_m2=float(row["area_m2"]))


def mdo_setup(n: int = 10, seed: int = 999, recalculate: bool = False) -> dict:
    """GWP_0 (WB2.0) and zeta, calibrated on n Latin hypercube designs so that the two terms of f span the same range:
    zeta = (max - min of ln M_R) / (max - min of (GWP / GWP_0 - 1)^2). Saved: MDO_JSON."""
    if MDO_JSON.exists() and not recalculate:
        return json.loads(MDO_JSON.read_text())
    from scipy.stats import qmc
    from . import doe
    from .doe_geo import FIXED_1L
    ref = doe.check(dict({k: doe.REFERENCE[k] for k in ("a", "b", "gamma", "h", "e_x", "e_y")}, **FIXED_1L))
    t_ref = mdo_terms(ref)
    gwp0 = t_ref["gwp"]
    lnM, pen = [], []
    for u in qmc.LatinHypercube(d=6, seed=seed).random(n):
        row = design_of(u)
        t = mdo_terms(row) if row is not None else None
        if t is None:
            continue
        lnM.append(math.log(t["M_R_kNm"]))
        pen.append((t["gwp"] / gwp0 - 1.0) ** 2)
    zeta = (max(lnM) - min(lnM)) / (max(pen) - min(pen))
    out = dict(gwp0=gwp0, cost0=t_ref["cost"], M_R0=t_ref["M_R_kNm"], zeta=zeta, calibration=dict(n=len(lnM), seed=seed,
               lnM_range=[min(lnM), max(lnM)], penalty_range=[min(pen), max(pen)]), WB20=t_ref)
    OUT.mkdir(parents=True, exist_ok=True)
    MDO_JSON.write_text(json.dumps(out, indent=1))
    return out


def mdo_evaluate(u, setup: dict) -> dict:
    """One M-k simulation of the point u: the MDO objective f and its terms; f NaN if the design cannot be built or has no curve."""
    row = design_of(np.asarray(u, float))
    rec = dict(ok=False, f=np.nan)
    if row is None:
        return rec
    t = mdo_terms(row)
    for k in ("a", "b", "gamma", "h", "e_x", "e_y"):
        rec[k] = float(row[k])
    if t is None:
        return rec
    pen = (t["gwp"] / setup["gwp0"] - 1.0) ** 2
    rec.update(t, ok=True, penalty=pen, f=-math.log(t["M_R_kNm"]) + setup["zeta"] * pen)
    return rec


def surrogate_loop(evaluate, n_seed: int, n_total: int, seed: int = 0, d: int = 6, log=None) -> pd.DataFrame:
    """The loop of Section 5 for any objective: evaluate(u) -> dict with "ok" and "f" (and anything to record). Seeds from a Latin
    hypercube, cubic RBF on f (failed points at the worst f seen), merit with the weight cycle, adaptive sigma."""
    from scipy.stats import qmc
    rng = np.random.default_rng(seed)
    U, f, rows = [], [], []
    t0 = time.time()

    def run(u, phase, sigma=np.nan, w=np.nan):
        rec = evaluate(u)
        U.append(np.asarray(u, float))
        f.append(rec["f"] if rec["ok"] else np.nan)
        rec = dict(rec, step=len(rows), phase=phase, sigma=sigma, w=w, seconds=time.time() - t0,
                   **{f"u_{n}": float(x) for n, x in zip(("a", "b", "gamma", "h", "e_x", "e_y"), u)})
        rows.append(rec)
        if log:
            log(f"  [{hms(time.time() - t0)}] {phase} {len(rows)}/{n_total}: f {rec['f']:.4f}" if rec["ok"] else f"  {phase}: failed")

    for u in qmc.LatinHypercube(d=d, seed=seed).random(n_seed):
        run(u, "seed")
    sigma, k_w, success, failure = SIGMA0, 0, 0, 0
    while len(rows) < n_total:
        Ua = np.array(U)
        fa = np.array(f)
        if np.isfinite(fa).sum() < d + 2:
            run(rng.random(d), "seed")
            continue
        rbf = CubicRBF().fit(Ua, np.where(np.isfinite(fa), fa, np.nanmax(fa)))
        best = Ua[int(np.nanargmin(fa))]
        C = np.vstack([np.clip(best + sigma * rng.standard_normal((N_CAND // 2, d)), 0.0, 1.0), rng.random((N_CAND - N_CAND // 2, d))])
        dist = np.sqrt(((C[:, None, :] - Ua[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
        keep = dist > 1e-3
        C, dist = C[keep], dist[keep]
        sv = rbf.predict(C)
        s_t = (sv - sv.min()) / (sv.max() - sv.min() + 1e-12)
        d_t = (dist - dist.min()) / (dist.max() - dist.min() + 1e-12)
        w = WEIGHTS[k_w % len(WEIGHTS)]
        f_best = np.nanmin(fa)
        run(C[int(np.argmin(w * s_t + (1.0 - w) * (1.0 - d_t)))], "search", sigma, w)
        k_w += 1
        if np.isfinite(f[-1]) and f[-1] < f_best - 1e-3 * abs(f_best):
            success, failure = success + 1, 0
        else:
            failure, success = failure + 1, 0
        if success >= 3:
            sigma, success = min(2.0 * sigma, 0.5), 0
        if failure >= 3:
            sigma, failure = sigma / 2.0, 0
        if sigma < SIGMA_MIN:
            sigma = SIGMA0
    t = pd.DataFrame(rows)
    t["best_f"] = t["f"].cummin()
    return t


def _mdo_f(u, setup) -> float:
    from .paths import add_thesis_packages
    add_thesis_packages()
    r = mdo_evaluate(np.clip(np.asarray(u, float), 0.0, 1.0), setup)
    return r["f"] if r["ok"] else 10.0


def mdo_full(seeds=(0, 1, 2, 3, 4), popsize: int = 15, maxiter: int = 40, processes: int = 8, recalculate: bool = False,
             log=print) -> pd.DataFrame:
    """The full optimisation of the MDO objective on M-k: differential evolution (as mk_full). One row per generation and seed: M-k
    evaluations so far, best f, the best point. Saved: OUT/mdo_full.csv."""
    path = OUT / "mdo_full.csv"
    if path.exists() and not recalculate:
        return pd.read_csv(path)
    from functools import partial
    from scipy.optimize import differential_evolution
    setup = mdo_setup()
    rows = []
    for seed in seeds:
        t0 = time.time()
        hist = []

        def record(intermediate_result):
            hist.append(dict(nfev=int(intermediate_result.nfev), f=float(intermediate_result.fun), u=np.array(intermediate_result.x),
                             seconds=time.time() - t0))

        res = differential_evolution(partial(_mdo_f, setup=setup), [(0.0, 1.0)] * 6, popsize=popsize, maxiter=maxiter, seed=seed,
                                     polish=False, tol=1e-8, updating="deferred", workers=processes, callback=record)
        for k, h in enumerate(hist):
            rows.append(dict(seed=seed, generation=k + 1, evaluations=h["nfev"], best_f=h["f"], seconds=h["seconds"],
                             **{f"u_{n}": float(x) for n, x in zip(("a", "b", "gamma", "h", "e_x", "e_y"), h["u"])}))
        log(f"MDO full optimisation, seed {seed}: f {res.fun:.4f} after {res.nfev} M-k evaluations, {hms(time.time() - t0)}")
    t = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(path, index=False)
    return t


def _mdo_trial(args):
    from .paths import add_thesis_packages
    add_thesis_packages()
    n_seed, n_total, seed, setup = args
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t = surrogate_loop(lambda u: mdo_evaluate(u, setup), n_seed, n_total, seed)
    t["trial"] = seed
    t["n_seed"] = n_seed
    t["n_total"] = n_total
    return t


def mdo_bench(trials: int = 20, settings=((10, 60), (30, 60)), processes: int = 8, recalculate: bool = False, log=print) -> pd.DataFrame:
    """The surrogate loop on the MDO objective, ``trials`` trials per setting (seeds, simulations). Saved: OUT/mdo_bench.csv."""
    path = OUT / "mdo_bench.csv"
    if path.exists() and not recalculate:
        return pd.read_csv(path)
    from concurrent.futures import ProcessPoolExecutor
    setup = mdo_setup()
    t0 = time.time()
    jobs = [(ns, nt, k, setup) for ns, nt in settings for k in range(trials)]
    with ProcessPoolExecutor(max_workers=processes) as pool:
        out = list(pool.map(_mdo_trial, jobs))
    t = pd.concat(out, ignore_index=True)
    t.to_csv(path, index=False)
    log(f"MDO surrogate loop: {len(jobs)} trials, {hms(time.time() - t0)}")
    return t


# --------------------------------------------------------------------------------------------------------- the test bench
SETTINGS = ((10, 30), (10, 60), (30, 60))       # (seeds, total simulations)


def _bench_one(args):
    from .paths import add_thesis_packages
    add_thesis_packages()
    kind, n_seed, n_total, seed = args
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if kind == "surrogate opt.":
            t = run_trial(n_seed, n_total, "mk", seed)
        else:
            t = run_doe_gp(n_total, seed)
    t["method"] = kind
    t["n_seed"] = n_seed
    t["n_total"] = n_total
    t["trial"] = seed
    return t


def bench(trials: int = 20, processes: int = 8, recalculate: bool = False, log=print) -> pd.DataFrame:
    """Every setting of SETTINGS with ``trials`` trials of the surrogate optimisation, and the fixed DoE + GP with the same budgets (30, 60),
    on the M-k tool. Saved: OUT/bench.csv (one row per simulation)."""
    path = OUT / "bench.csv"
    if path.exists() and not recalculate:
        return pd.read_csv(path)
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time()
    jobs = []
    for n_seed, n_total in SETTINGS:
        for k in range(trials):
            jobs.append(("surrogate opt.", n_seed, n_total, k))
    for n_total in sorted({s[1] for s in SETTINGS}):
        for k in range(trials):
            jobs.append(("fixed DoE + GP", n_total - 1, n_total, k))
    out = []
    with ProcessPoolExecutor(max_workers=processes) as pool:
        for i, t in enumerate(pool.map(_bench_one, jobs)):
            out.append(t)
            if (i + 1) % 10 == 0:
                log(f"bench: {i + 1}/{len(jobs)} trials, {hms(time.time() - t0)}")
    table = pd.concat(out, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    log(f"bench: {len(jobs)} trials, {hms(time.time() - t0)}")
    return table


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wbpipe.surrogate_opt")
    ap.add_argument("step", choices=["optimum", "bench", "full", "curve", "mdo", "fe"])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--total", type=int, default=40)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--recalculate", action="store_true")
    a = ap.parse_args(argv)
    from .paths import add_thesis_packages
    add_thesis_packages()
    import wbpipe.surrogate_opt as so
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if a.step == "optimum":
            so.mk_optimum(recalculate=a.recalculate)
        elif a.step == "mdo":
            print(so.mdo_setup(recalculate=a.recalculate))
            so.mdo_bench(recalculate=a.recalculate)
            so.mdo_full(recalculate=a.recalculate)
        elif a.step == "curve":
            so.curve_study(recalculate=a.recalculate)
        elif a.step == "full":
            so.mk_full(recalculate=a.recalculate)
        elif a.step == "bench":
            so.mk_optimum()
            so.bench(a.trials, recalculate=a.recalculate)
        else:
            t = so.run_trial(a.seeds, a.total, "fe", seed=0, log=print)
            OUT.mkdir(parents=True, exist_ok=True)
            t.to_csv(OUT / f"fe_trial_{a.seeds}_{a.total}.csv", index=False)
            print(f"FE surrogate optimisation: best F_cr / V {t['F_per_V'].max():.4f} kN/l after {len(t)} simulations")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
