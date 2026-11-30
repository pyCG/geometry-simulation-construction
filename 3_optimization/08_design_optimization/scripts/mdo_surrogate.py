"""The MDO of the waterbomb slab (12_MDO) in the workflow, one objective: minimise GWP, the capacity m_Ed <= M_R <= 1.05 m_Ed a constraint.
Its own optimiser run on the M-k tool against constrained Bayesian optimisation with Gaussian processes.

User, 24 Nov 2026: "We can try a single objective, we minimize CO2, cost is a consequence of the minimized CO2 and the load capacity is a
constraint that needs to be in a range 1x 1,05 MEd", "then we can use the gaussian process", "we have an MEd from the MDO given the size of
the slab, from the static system this is the MEd. And then you can bring the layers and the whole idea from the MDO with he and so on to the
workflow".

The problem is that of 12_MDO, unchanged (slab_capacity, slab_pareto): a one-way floor L_x x L_y on two walls with the imposed load q,
    m_Ed = 1.5 q L_y^2 / 8 [kNm/m] (the own weight is on the side of the capacity: M_R holds it)
the design vector x of slab_capacity.SEARCH_VARIABLES on integer steps (L_z, h, e_h, e_x, n_x, n_y, n_E, A_f, s_W; the fold angle and a, b
from the assembly finder, so that the modules fill the floor), the eleven manufacturing rules in closed form (slab_pareto.closed_rules), and
one evaluation slab_capacity.evaluate: the M-k of the cut at mid-span of every module along the span, the grid s_F of each module tuned
so that it carries m_Ed, giving M_R [kNm/m], GWP [kg CO2-eq/m^2], cost [EUR/m^2] and the capacity rule (slab_pareto.capacity_rule).

    min_x  GWP(x)   subject to   closed rules(x) <= 0,   m_Ed <= M_R(x) <= 1.05 m_Ed

1. Full (the MDO's optimiser on M-k): the genetic algorithm of slab_pareto (pymoo, population 150, SBX eta 15 p 0.9, polynomial mutation eta 20,
   rounding to the integer steps, duplicates removed, buildable start, seed 1) with the one objective GWP and the constraints above; every
   new design that meets the closed rules is one evaluation. Also 12_MDO's own guided search (slab_guided), as a second reference.
2. Constrained Bayesian optimisation (Gardner et al. 2014; Schonlau et al. 1998): a pool of designs that meet the closed rules; n0 of them
   evaluated at random; then, every step, three Gaussian processes on the evaluated designs (inputs x scaled to [0, 1] by its steps):
       a GP classifier of "the module can be built" (the M-k geometry; many designs that meet the closed rules fail there),
       a GP on ln GWP and a GP on ln(M_R / m_Ed) of the built designs,
   and the next evaluation is the pool design of largest
       a(x) = EI(x) P_build(x) P(0 <= ln(M_R / m_Ed) <= ln 1.05),
   EI the expected improvement of ln GWP over the best feasible design so far (before the first feasible one: a = the probability alone).

    python scripts/mdo_surrogate.py           (from 08_design_optimization, the 12_MDO of the thesis)

Moved from 14_Production/wbpipe/mdo_slab.py on 27 Nov 2026 (user: "Merge all notebooks that have to do with the surrogate of the mdo and
mdo. bring them together in 12"); the code is unchanged apart from its paths, the results and the pool were moved with it.
Notebook: notebooks/mdo_surrogate.ipynb (builder scripts/build_mdo_surrogate_notebook.py).
"""
from __future__ import annotations

import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

OUT = Path(__file__).resolve().parents[1] / "output" / "MDO_Surrogate"


def hms(sec: float) -> str:
    """Computing time as 0h00m00s."""
    sec = int(round(sec))
    return "%dh%02dm%02ds" % (sec // 3600, sec % 3600 // 60, sec % 60)


def _gp(n_features: int, noise: float | None, seed: int, nu: float = 2.5) -> GaussianProcessRegressor:
    """Matern (5/2 by default) with one length per input; the noise fixed or fitted (as wbpipe.curve_gp._gp, where it came from)."""
    white = WhiteKernel(noise, "fixed") if noise is not None else WhiteKernel(1e-4, (1e-8, 1e-1))
    k = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(length_scale=np.full(n_features, 0.5), length_scale_bounds=(0.05, 50.0), nu=nu) + white
    return GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=4, random_state=seed)


def _quiet():
    warnings.simplefilter("ignore", category=ConvergenceWarning)
    warnings.simplefilter("ignore", category=UserWarning)
BAND = 1.05


def mdo():
    """12_MDO's modules: slab_capacity (sc) and slab_pareto (sp), those of the MDO tab of the WB-Workflow (slab_app)."""
    import slab_capacity as sc
    import slab_pareto as sp
    return sc, sp


# --------------------------------------------------------------------------------------------------------- one evaluation
def evaluate_x(x) -> dict:
    """One design x (integer vector): the closed rules; if they hold, the 12_MDO evaluation (M-k). Returns the record of the design."""
    sc, sp = mdo()
    x = np.asarray(np.round(x), int)
    rec = dict(x=",".join(str(int(v)) for v in x), closed_ok=False, built=False, feasible=False, gwp=np.nan, cost=np.nan, M_R=np.nan,
               m_Ed=np.nan, util=np.nan, capacity_rule=np.nan, mk=False)
    r = sp.decode(x)
    if r is None:
        return rec
    c = sp.closed_form(r)
    if max(sp.closed_rules(r, c)) > 0.0:
        return rec
    rec["closed_ok"] = True
    rec["mk"] = True                                       # the M-k evaluation runs
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        row = sc.evaluate(dict(r))
    rec["seconds_mk"] = time.time() - t0
    for k in ("L_z", "h", "e_h", "e_x", "e_y", "gamma", "a", "b", "n_x", "n_y", "n_E", "A_f", "s_W"):
        rec[k] = float(row[k]) if k in row and row[k] is not None else np.nan
    if row.get("status") != "ok":
        rec["status"] = str(row.get("status"))[:80]
        return rec
    rec["built"] = True
    rec["status"] = "ok"
    m_ed = sc.m_required(sc.span(row)[1])
    rule = sp.capacity_rule(row)
    rec.update(gwp=float(row["gwp"]), cost=float(row["cost"]), M_R=float(row["M_R"]), m_Ed=float(m_ed), util=float(row["M_R"]) / m_ed,
               capacity_rule=float(rule), feasible=bool(rule <= 0.0), n_E_eff=float(row.get("n_E_eff", np.nan)), s_eff=float(row.get("s_eff", np.nan)),
               t_eq=float(row.get("t_eq", np.nan)), h_t=float(row.get("h_t", np.nan)), w=float(row.get("w", np.nan)))
    if not (np.isfinite(rec["gwp"]) and np.isfinite(rec["util"]) and rec["util"] > 0.0):     # an evaluation without a finite GWP or M_R
        rec.update(built=False, feasible=False, status="ok, but no finite GWP or M_R")
    return rec


def _evaluate_worker(x):
    return evaluate_x(x)


# --------------------------------------------------------------------------------------------------------- 1 full: the MDO's optimiser on M-k
def ga_full(seed: int = 1, pop: int = 150, generations: int = 120, processes: int = 8, log=print) -> pd.DataFrame:
    """The GA of slab_pareto with one objective (GWP) and the capacity band as a constraint; every evaluation is recorded in the order it ran
    (a design met before is not evaluated again). One row per evaluated design."""
    import multiprocessing as mp
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.problem import Problem
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM
    from pymoo.operators.repair.rounding import RoundingRepair
    from pymoo.optimize import minimize
    sc, sp = mdo()
    nv = len(sc.SEARCH_VARIABLES)
    hi = np.array([v[3] for v in sc.SEARCH_VARIABLES], float)
    seen = {}
    order = []
    t0 = time.time()
    pool = mp.get_context("spawn").Pool(processes)

    class P(Problem):
        def __init__(self):
            super().__init__(n_var=nv, n_obj=1, n_ieq_constr=sp.N_RULES + 1, xl=np.zeros(nv), xu=hi, vtype=int)

        def _evaluate(self, X, out, *a, **k):
            keys = [",".join(str(int(v)) for v in np.round(x)) for x in X]
            new = [x for x, key in zip(X, keys) if key not in seen]
            new_keys = []
            uniq = []
            for x, key in zip(new, [",".join(str(int(v)) for v in np.round(x)) for x in new]):
                if key not in new_keys:
                    new_keys.append(key)
                    uniq.append(x)
            for rec in pool.map(_evaluate_worker, uniq, chunksize=2):
                rec["seconds"] = time.time() - t0
                seen[rec["x"]] = rec
                if rec["mk"]:
                    order.append(rec)
            F = np.full((len(X), 1), 1e4)
            G = np.full((len(X), sp.N_RULES + 1), 10.0)
            for i, key in enumerate(keys):
                rec = seen[key]
                if not rec["closed_ok"]:
                    continue
                G[i, :sp.N_RULES] = 0.0
                if rec["built"]:
                    F[i, 0] = rec["gwp"]
                    G[i, sp.N_RULES] = rec["capacity_rule"]
            out["F"], out["G"] = F, G

    try:
        algorithm = NSGA2(pop_size=pop, sampling=sp.buildable_start(pop, seed), eliminate_duplicates=True,
                          crossover=SBX(prob=0.9, eta=15, vtype=float, repair=RoundingRepair()),
                          mutation=PM(eta=20, vtype=float, repair=RoundingRepair()))
        minimize(P(), algorithm, ("n_gen", generations), seed=seed, verbose=False)
    finally:
        pool.close()
    t = pd.DataFrame(order)
    t["evaluation"] = np.arange(1, len(t) + 1)
    t["method"] = "MDO optimiser on M-k"
    t["trial"] = seed
    log(f"GA on M-k, seed {seed}: {len(t)} M-k evaluations, best feasible GWP {t.loc[t['feasible'], 'gwp'].min():.2f} kg/m2, {hms(time.time() - t0)}")
    return t


def guided_full(log=print) -> dict:
    """12_MDO's guided search on this floor, its archive in OUT (not in 12_MDO): the best feasible GWP and the number of M-k designs."""
    sc, sp = mdo()
    import slab_guided as sg
    path = str(OUT / "guided_family.csv")
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sg.run(path=path, fresh=True)
    fam = pd.read_csv(path)
    feas = []
    for r in fam.to_dict("records"):
        feas.append(r.get("status") == "ok" and sp.capacity_rule(r) <= 0.0)
    fam["feasible"] = feas
    best = fam[fam["feasible"]].sort_values("gwp").iloc[0]
    out = dict(n_mk=int(len(fam)), best_gwp=float(best["gwp"]), best_cost=float(best["cost"]), seconds=time.time() - t0,
               best={k: (float(best[k]) if isinstance(best[k], (int, float, np.floating, np.integer)) else str(best[k]))
                     for k in ("L_z", "h", "e_h", "e_x", "e_y", "gamma", "n_x", "n_y", "n_E", "A_f", "s_W", "M_R", "gwp", "cost")})
    (OUT / "guided.json").write_text(json.dumps(out, indent=1))
    log(f"guided search: {out['n_mk']} M-k designs, best feasible GWP {out['best_gwp']:.2f} kg/m2, {hms(out['seconds'])}")
    return out


# --------------------------------------------------------------------------------------------------------- 2 constrained Bayesian optimisation
def candidate_pool(n: int = 20000, seed: int = 7, recalculate: bool = False) -> np.ndarray:
    """n distinct designs that meet the closed rules (decode + closed_rules), drawn at random on the integer steps. Saved: OUT/pool.npy."""
    path = OUT / "pool.npy"
    if path.exists() and not recalculate:
        return np.load(path)
    sc, sp = mdo()
    rng = np.random.default_rng(seed)
    high = np.array([v[3] for v in sc.SEARCH_VARIABLES]) + 1
    keys = set()
    out = []
    while len(out) < n:
        for x in rng.integers(0, high, size=(20000, len(high))):
            key = tuple(int(v) for v in x)
            if key in keys:
                continue
            r = sp.decode(x)
            if r is None or max(sp.closed_rules(r, sp.closed_form(r))) > 0.0:
                continue
            keys.add(key)
            out.append(x)
            if len(out) == n:
                break
    P = np.array(out)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(path, P)
    return P


def _scale(X: np.ndarray) -> np.ndarray:
    sc, _ = mdo()
    hi = np.array([v[3] for v in sc.SEARCH_VARIABLES], float)
    return np.asarray(X, float) / hi


def bo_trial(seed: int = 0, n_init: int = 20, n_total: int = 150, log=None) -> pd.DataFrame:
    """One run of the constrained Bayesian optimisation (see the module text); one row per evaluated design, in order."""
    from scipy.stats import norm
    from sklearn.gaussian_process import GaussianProcessClassifier
    from sklearn.gaussian_process.kernels import Matern as MaternK
    P = candidate_pool()
    rng = np.random.default_rng(seed)
    used = np.zeros(len(P), bool)
    recs = []
    t0 = time.time()
    first = rng.choice(len(P), n_init, replace=False)
    for i in first:
        used[i] = True
        rec = evaluate_x(P[i])
        rec.update(evaluation=len(recs) + 1, phase="initial", seconds=time.time() - t0, a=np.nan)
        recs.append(rec)
    Xs = _scale(P)
    lo_band, hi_band = 0.0, math.log(BAND)
    while len(recs) < n_total:
        X = np.array([[int(v) for v in r["x"].split(",")] for r in recs])
        Xu = _scale(X)
        built = np.array([r["built"] for r in recs])
        feasible = np.array([r["feasible"] for r in recs])
        cand = np.flatnonzero(~used)
        C = Xs[cand]
        with warnings.catch_warnings():
            _quiet()
            warnings.simplefilter("ignore")
            if built.all() or not built.any():
                p_build = np.full(len(C), 1.0 if built.all() else 0.5)
            else:
                clf = GaussianProcessClassifier(1.0 * MaternK(length_scale=np.ones(Xu.shape[1]), nu=2.5), random_state=seed)
                clf.fit(Xu, built.astype(int))
                p_build = clf.predict_proba(C)[:, 1]
            if built.sum() >= 3:
                Xb = Xu[built]
                g_gwp = _gp(Xb.shape[1], None, seed, nu=2.5)
                g_gwp.fit(Xb, np.log([r["gwp"] for r in recs if r["built"]]))
                g_u = _gp(Xb.shape[1], None, seed + 1, nu=2.5)
                g_u.fit(Xb, np.log([r["util"] for r in recs if r["built"]]))
                mu_g, sd_g = g_gwp.predict(C, return_std=True)
                mu_u, sd_u = g_u.predict(C, return_std=True)
                sd_u = np.maximum(sd_u, 1e-9)
                p_band = norm.cdf((hi_band - mu_u) / sd_u) - norm.cdf((lo_band - mu_u) / sd_u)
            else:
                mu_g, sd_g = np.zeros(len(C)), np.ones(len(C))
                p_band = np.full(len(C), 0.5)
        p_feas = p_build * p_band
        if feasible.any():
            best = math.log(min(r["gwp"] for r in recs if r["feasible"]))
            sd = np.maximum(sd_g, 1e-9)
            z = (best - mu_g) / sd
            ei = (best - mu_g) * norm.cdf(z) + sd * norm.pdf(z)
            a = ei * p_feas
        else:
            a = p_feas
        j = cand[int(np.argmax(a))]
        used[j] = True
        rec = evaluate_x(P[j])
        rec.update(evaluation=len(recs) + 1, phase="search", seconds=time.time() - t0, a=float(np.max(a)),
                   p_feasible=float(p_feas[int(np.argmax(a))]))
        recs.append(rec)
        if log and len(recs) % 10 == 0:
            fb = [r["gwp"] for r in recs if r["feasible"]]
            log(f"  BO seed {seed}: {len(recs)}/{n_total}, best feasible GWP {min(fb) if fb else float('nan'):.2f}, {hms(time.time() - t0)}")
    t = pd.DataFrame(recs)
    t["method"] = "Bayesian optimisation (GP)"
    t["trial"] = seed
    return t


def _bo_job(seed):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bo_trial(seed)


def run_all(bo_trials: int = 8, ga_seeds=(1,), processes: int = 8, recalculate: bool = False, log=print) -> pd.DataFrame:
    """The pool, the BO trials, the MDO's GA on M-k and the guided search. Saved: OUT/runs.csv, OUT/guided.json."""
    path = OUT / "runs.csv"
    if path.exists() and not recalculate:
        return pd.read_csv(path)
    from concurrent.futures import ProcessPoolExecutor
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    candidate_pool()
    log(f"pool of designs that meet the closed rules: {len(candidate_pool())}, {hms(time.time() - t0)}")
    t1 = time.time()
    with ProcessPoolExecutor(max_workers=processes) as pool:
        bo = list(pool.map(_bo_job, range(bo_trials)))
    log(f"BO: {bo_trials} trials, {hms(time.time() - t1)}")
    ga = [ga_full(s, processes=processes, log=log) for s in ga_seeds]
    t = pd.concat(bo + ga, ignore_index=True)
    t.to_csv(path, index=False)
    guided_full(log)
    return t


def main() -> int:
    runs = run_all()
    for (m, tr), g in runs.groupby(["method", "trial"]):
        f = g[g["feasible"]]
        print(m, tr, len(g), "evaluations; best feasible GWP", round(f["gwp"].min(), 2) if len(f) else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# --------------------------------------------------------------------------------------------------------- the counts of the full cycle
def ga_counts(seed: int = 1, pop: int = 150, generations: int = 120, recalculate: bool = False) -> dict:
    """The genetic algorithm of ga_full replayed without M-k: the same seed and operators, every design that went through M-k read from
    runs.csv, the closed rules checked for the others. Counts per generation the designs proposed, the distinct new ones, those that break
    the closed rules, and the new M-k evaluations; checks that the M-k designs come in the stored order. Saved: OUT/ga_counts.json.
    User, 27 Nov 2026: "the iterations and generations should be shown separately, i want to know how many different designs were
    calculated and use"."""
    path = OUT / "ga_counts.json"
    if path.exists() and not recalculate:
        return json.loads(path.read_text())
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.callback import Callback
    from pymoo.core.problem import Problem
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM
    from pymoo.operators.repair.rounding import RoundingRepair
    from pymoo.optimize import minimize
    sc, sp = mdo()
    runs = pd.read_csv(OUT / "runs.csv")
    ga = runs[(runs["method"] == "MDO optimiser on M-k") & (runs["trial"] == seed)].sort_values("evaluation")
    table = {r["x"]: r for r in ga.to_dict("records")}
    nv = len(sc.SEARCH_VARIABLES)
    hi = np.array([v[3] for v in sc.SEARCH_VARIABLES], float)
    seen, order, gens = {}, [], []

    class P(Problem):
        def __init__(self):
            super().__init__(n_var=nv, n_obj=1, n_ieq_constr=sp.N_RULES + 1, xl=np.zeros(nv), xu=hi, vtype=int)

        def _evaluate(self, X, out, *a, **k):
            keys = [",".join(str(int(v)) for v in np.round(x)) for x in X]
            g = dict(proposed=len(keys), new=0, broken=0, mk=0)
            for x, key in zip(X, keys):
                if key in seen:
                    continue
                g["new"] += 1
                if key in table:
                    seen[key] = table[key]
                    order.append(key)
                    g["mk"] += 1
                    continue
                r = sp.decode(np.asarray(np.round(x), int))
                ok = r is not None and max(sp.closed_rules(r, sp.closed_form(r))) <= 0.0
                if ok:
                    raise RuntimeError(f"design {key} meets the closed rules but is not in runs.csv: the replay left the stored run")
                seen[key] = dict(closed_ok=False)
                g["broken"] += 1
            gens.append(g)
            F = np.full((len(X), 1), 1e4)
            G = np.full((len(X), sp.N_RULES + 1), 10.0)
            for i, key in enumerate(keys):
                rec = seen[key]
                if not rec.get("closed_ok"):
                    continue
                G[i, :sp.N_RULES] = 0.0
                if rec["built"]:
                    F[i, 0] = rec["gwp"]
                    G[i, sp.N_RULES] = rec["capacity_rule"]
            out["F"], out["G"] = F, G

    algorithm = NSGA2(pop_size=pop, sampling=sp.buildable_start(pop, seed), eliminate_duplicates=True,
                      crossover=SBX(prob=0.9, eta=15, vtype=float, repair=RoundingRepair()),
                      mutation=PM(eta=20, vtype=float, repair=RoundingRepair()))
    minimize(P(), algorithm, ("n_gen", generations), seed=seed, verbose=False)
    same = order == list(ga["x"])
    res = dict(generations=len(gens), per_generation=gens, proposed=sum(g["proposed"] for g in gens), distinct=len(seen),
               broken=sum(g["broken"] for g in gens), mk=len(order), same_order_as_stored=bool(same))
    path.write_text(json.dumps(res, indent=1))
    return res


# --------------------------------------------------------------------------------------------------------- M_Rd computations per design
# User, 27 Nov 2026: "I want it in terms of design, how many MRd were calculated in each one of them". One design (one M-k evaluation)
# computes the M-k curve, and so M_Rd, of a module cut several times: the two kinds of module (full, half) are tuned to their m_Ed over the
# extra layers k and the grid s, then the common reinforcement is checked (slab_capacity.uniform_modules / tune_module). The calls of
# Section.moment_curvature are counted here; they are not stored by the runs.
def _count_worker(x):
    """One design evaluated again with every Section.moment_curvature call recorded: the kind of module of the section (full module in the
    middle of a unit, or the half modules on a unit boundary; module_section is wrapped to tag it, with_spacing's copy keeps the tag) and a key
    of the section as analysed (its rovings and their areas, i.e. the extra layers k and the grid s). The centre module, at mid-span
    (i = n_y), is a full module when n_y is odd and the half modules when n_y is even (module_positions)."""
    sc, _ = mdo()                                      # puts fesolver (stage 05) on the path
    from fesolver.moment_curvature import Section
    calls = []
    orig_mc, orig_ms = Section.moment_curvature, sc.module_section

    def counted(self, *a, **k):
        key = hash((getattr(self, "_kind", None), np.round(self.x_r, 6).tobytes(), np.round(self.z_r, 6).tobytes(),
                    np.round(self.a_r, 9).tobytes()))
        calls.append((getattr(self, "_kind", None), key))
        return orig_mc(self, *a, **k)

    def tagged(r, full, k, solids=None):
        out = orig_ms(r, full, k, solids)
        out[0]._kind = "full" if full else "half"
        return out

    Section.moment_curvature, sc.module_section = counted, tagged
    try:
        rec = evaluate_x(x)
    finally:
        Section.moment_curvature, sc.module_section = orig_mc, orig_ms
    n_y = int(np.round(rec.get("n_y"))) if np.isfinite(rec.get("n_y", np.nan)) else None
    centre = None if n_y is None else ("full" if n_y % 2 == 1 else "half")
    c_calls = [c for c in calls if c[0] == centre]
    return dict(x=rec["x"], mrd=len(calls), mrd_distinct=len({c[1] for c in calls}), centre=centre, centre_mrd=len(c_calls),
                centre_distinct=len({c[1] for c in c_calls}), gwp=rec["gwp"], built=rec["built"], n_y=rec.get("n_y", np.nan))


def mrd_counts(processes: int = 8, recalculate: bool = False) -> pd.DataFrame:
    """The number of M-k curves (M_Rd) of every design of runs.csv, by evaluating each distinct design again with a counter (about 0h06m
    on 8 processes); the GWP must come out as stored. Saved: OUT/mrd_counts.csv (one row per distinct design)."""
    path = OUT / "mrd_counts.csv"
    if path.exists() and not recalculate:
        return pd.read_csv(path)
    import multiprocessing as mp
    runs = pd.read_csv(OUT / "runs.csv")
    keys = list(dict.fromkeys(runs["x"]))
    X = [np.array([int(v) for v in k.split(",")]) for k in keys]
    t0 = time.time()
    with mp.get_context("spawn").Pool(processes) as pool:
        recs = pool.map(_count_worker, X, chunksize=8)
    t = pd.DataFrame(recs)
    stored = runs.drop_duplicates("x").set_index("x")["gwp"]
    t["gwp_stored"] = t["x"].map(stored)
    t["same_gwp"] = (~t["built"]) | np.isclose(t["gwp"], t["gwp_stored"], rtol=1e-9, atol=1e-9)
    t["seconds_total"] = time.time() - t0
    t.to_csv(path, index=False)
    return t


# --------------------------------------------------------------------------------------------------------- how many slabs pass
# User, 27 Nov 2026: "And how many differnt slabs satisfy the conditions?"
SLAB_KEYS = ("L_z", "h", "e_x", "n_x", "n_y", "A_f", "s_W", "n_E_eff", "s_eff")   # the slab as built: designs that differ only in the limits n_E,
                                                                                # h_e and give the same reinforcement and GWP are the same slab


def slab_ids(t: pd.DataFrame) -> pd.Series:
    return t[list(SLAB_KEYS)].round(4).astype(str).agg("|".join, axis=1) + "|" + t["gwp"].round(6).astype(str)


def grid_estimate(n: int = 200_000, seed: int = 11, recalculate: bool = False) -> dict:
    """The passing designs of the whole grid, estimated: the share of uniformly random designs that meet the closed rules (n draws, no M-k),
    times the share of the random start designs of the BO runs (random pool designs) that pass M-k; 95 % Jeffreys intervals. Saved:
    OUT/grid_estimate.json."""
    path = OUT / "grid_estimate.json"
    if path.exists() and not recalculate:
        return json.loads(path.read_text())
    from scipy.stats import beta
    sc, sp = mdo()
    hi = np.array([v[3] for v in sc.SEARCH_VARIABLES]) + 1
    ok = 0
    for x in np.random.default_rng(seed).integers(0, hi, size=(n, len(hi))):
        d = sp.decode(x)
        ok += d is not None and max(sp.closed_rules(d, sp.closed_form(d))) <= 0.0
    runs = pd.read_csv(OUT / "runs.csv")
    init = runs[(runs["method"] == "Bayesian optimisation (GP)") & (runs["phase"] == "initial")]
    k2, n2 = int(init["feasible"].sum()), len(init)
    q = lambda k, m: [float(v) for v in beta.ppf([0.025, 0.975], k + 0.5, m - k + 0.5)]  # noqa: E731
    res = dict(grid=float(np.prod(hi)), draws=n, rules_ok=int(ok), p_rules=ok / n, p_rules_ci=q(ok, n), start=n2, start_pass=k2, p_pass=k2 / n2,
               p_pass_ci=q(k2, n2))
    res["passing"] = res["grid"] * res["p_rules"] * res["p_pass"]
    res["passing_ci"] = [res["grid"] * res["p_rules_ci"][0] * res["p_pass_ci"][0], res["grid"] * res["p_rules_ci"][1] * res["p_pass_ci"][1]]
    path.write_text(json.dumps(res, indent=1))
    return res
