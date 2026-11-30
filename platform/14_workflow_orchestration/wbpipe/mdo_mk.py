"""The MDO of the WB-Workflow on the M-k tool: its NSGA-II run directly on M-k, against ParEGO, a surrogate of the objective that
chooses the next M-k run.

User, 24 Nov 2026: "forget the FE, focus only on the M-K", "I want to surrogate the optimizer and the objective function", "we need to
consider the optimizer of mdo, not a generic objective function", and chose ParEGO.

The MDO (wbpipe.mdo, stage 3 of the WB-Workflow) minimises three objectives with NSGA-II (pymoo, population 60, 60 generations, seed 1):
    F(x) = ( -M_R(x),  GWP(x),  cost(x) )
    M_R  = F_max L / 4 [kNm]     F_max the peak of the force-deflection curve, L the span (geometry.describe: span_m)
    GWP  = 0.6 V + 8.34 A        [kg CO2-eq]   V concrete [l], A textile = flat area [m^2] (one layer)
    cost = 5.7 V + 30 A          [EUR]
In the WB-Workflow, M_R comes from a GP fitted to a fixed DoE; here every M_R is one run of the M-k tool (mk_features.mk_curve, no
self-weight), on the six inputs a, b, gamma, h, e_x, e_y of the one-layer module (wbpipe.doe_geo, reinforcement of WB2.0).

1. Full: the MDO's NSGA-II with every evaluation an M-k run (60 x 60 = 3600 runs); the reference front.
2. ParEGO (Knowles 2006, IEEE Trans. Evol. Comput. 10:50-66): 11 d - 1 = 65 Latin hypercube runs; then, each step:
   - objectives normalised to [0, 1] by the smallest and largest value seen, f~_j;
   - a weight vector lambda from the simplex lattice {l / s : l = 0..s}, sum 1 (s = 4: 15 vectors for 3 objectives), in turn;
   - scalarisation (augmented Tchebycheff) g_lambda = max_j lambda_j f~_j + rho sum_j lambda_j f~_j, rho = 0.05;
   - a GP (Matern 5/2, one length per input, fitted noise) on g_lambda of all runs;
   - the next M-k run where the expected improvement over the smallest g_lambda is largest (among 5000 candidates: 2500 uniform,
     2500 around the runs of smallest g_lambda; candidates closer than 1e-3 to a simulated point are dropped, so that no design is
     simulated twice);
   until the budget.
3. Comparison: hypervolume of the non-dominated runs after n M-k runs, in the objective space normalised by the bounds of all runs of all
   methods, reference point 1.1 in every objective (pymoo HV).

    python -m wbpipe.mdo_mk
"""
from __future__ import annotations

import json
import math
import time
import warnings

import numpy as np
import pandas as pd

from . import surrogate_opt as so
from .timing import hms

OUT = so.OUT / "mdo"
NAMES = ("a", "b", "gamma", "h", "e_x", "e_y")
OBJ = ("neg_M_R", "gwp", "cost")
POP, NGEN, SEED = 60, 60, 1              # the MDO's NSGA-II (wbpipe.config.MDO)
RHO = 0.05
LATTICE_S = 4
FAIL = (0.0, 1e3, 1e4)                   # objectives of a design that cannot be built or has no curve: dominated by every real one


def evaluate(u) -> dict:
    """One M-k run of the point u in [0, 1]^6: the MDO objectives and the curve values."""
    row = so.design_of(np.asarray(u, float))
    rec = dict(ok=False, **{f"u_{n}": float(x) for n, x in zip(NAMES, u)})
    if row is None:
        rec.update(neg_M_R=FAIL[0], gwp=FAIL[1], cost=FAIL[2])
        return rec
    for n in NAMES:
        rec[n] = float(row[n])
    t = so.mdo_terms(row)
    if t is None:
        rec.update(neg_M_R=FAIL[0], gwp=FAIL[1], cost=FAIL[2])
        return rec
    rec.update(t, ok=True, neg_M_R=-t["M_R_kNm"])
    return rec


def _eval_worker(u):
    from .paths import add_thesis_packages
    add_thesis_packages()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return evaluate(u)


# --------------------------------------------------------------------------------------------------------- 1 the MDO's NSGA-II on M-k
def nsga2_full(seed: int = SEED, processes: int = 8, log=print) -> pd.DataFrame:
    """The MDO's NSGA-II (population 60, 60 generations) with every evaluation one M-k run, the 60 runs of a generation in parallel.
    One row per M-k run, in the order of the runs."""
    from concurrent.futures import ProcessPoolExecutor
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.problem import Problem
    from pymoo.optimize import minimize
    runs = []
    t0 = time.time()
    pool = ProcessPoolExecutor(max_workers=processes)

    class P(Problem):
        def __init__(self):
            super().__init__(n_var=6, n_obj=3, xl=np.zeros(6), xu=np.ones(6))

        def _evaluate(self, X, out, *a, **k):
            recs = list(pool.map(_eval_worker, list(X), chunksize=4))
            for r in recs:
                r["run"] = len(runs)
                r["generation"] = len(runs) // POP
                r["seconds"] = time.time() - t0
                runs.append(r)
            out["F"] = np.array([[r[o] for o in OBJ] for r in recs])

    try:
        minimize(P(), NSGA2(pop_size=POP), ("n_gen", NGEN), seed=seed, verbose=False, save_history=False)
    finally:
        pool.shutdown()
    t = pd.DataFrame(runs)
    t["method"] = "NSGA-II on M-k"
    t["trial"] = seed
    log(f"NSGA-II on M-k, seed {seed}: {len(t)} M-k runs, {hms(time.time() - t0)}")
    return t


# --------------------------------------------------------------------------------------------------------- 2 ParEGO
def lattice(k: int = 3, s: int = LATTICE_S) -> np.ndarray:
    """All weight vectors (l_1, ..., l_k) / s with integer l_j >= 0 and sum l_j = s."""
    out = []
    for l1 in range(s + 1):
        for l2 in range(s + 1 - l1):
            out.append((l1, l2, s - l1 - l2))
    return np.array(out, float) / s


def expected_improvement_min(mu: np.ndarray, sd: np.ndarray, best: float) -> np.ndarray:
    """EI for minimisation: E[max(best - Y, 0)], Y ~ N(mu, sd^2)."""
    from scipy.stats import norm
    sd = np.maximum(sd, 1e-12)
    z = (best - mu) / sd
    return (best - mu) * norm.cdf(z) + sd * norm.pdf(z)


def parego(seed: int = 0, n_total: int = 200, n_init: int | None = None, log=None) -> pd.DataFrame:
    """ParEGO on the MDO objectives with M-k runs; one row per M-k run, in order."""
    from scipy.stats import qmc
    from .curve_gp import _gp, _quiet
    d = 6
    n_init = n_init or 11 * d - 1
    rng = np.random.default_rng(seed)
    W = lattice()
    rng.shuffle(W)
    runs = []
    t0 = time.time()
    for u in qmc.LatinHypercube(d=d, seed=seed).random(n_init):
        r = evaluate(u)
        r.update(run=len(runs), phase="initial", seconds=time.time() - t0)
        runs.append(r)
    k = 0
    while len(runs) < n_total:
        U = np.array([[r[f"u_{n}"] for n in NAMES] for r in runs])
        F = np.array([[r[o] for o in OBJ] for r in runs])
        ok = np.array([r["ok"] for r in runs])
        lo = F[ok].min(axis=0)
        hi = F[ok].max(axis=0)
        Fn = (F - lo) / np.where(hi > lo, hi - lo, 1.0)
        lam = W[k % len(W)]
        g = np.max(lam * Fn, axis=1) + RHO * np.sum(lam * Fn, axis=1)
        g = np.where(ok, g, np.max(g[ok]))                  # a failed run: the worst scalarised value
        gp = _gp(d, None, seed + k, nu=2.5)
        with warnings.catch_warnings():
            _quiet()
            gp.fit(U, g)
        order = np.argsort(g)[:5]
        near = np.clip(U[rng.choice(order, 2500)] + 0.05 * rng.standard_normal((2500, d)), 0.0, 1.0)
        C = np.vstack([rng.random((2500, d)), near])
        dist = np.sqrt(((C[:, None, :] - U[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
        C = C[dist > 1e-3]                                  # no design is simulated twice (clipped candidates pile up on the bounds)
        mu, sd = gp.predict(C, return_std=True)
        ei = expected_improvement_min(mu, sd, float(g.min()))
        u_new = C[int(np.argmax(ei))]
        r = evaluate(u_new)
        r.update(run=len(runs), phase="search", seconds=time.time() - t0, lam=",".join(f"{x:g}" for x in lam), ei=float(ei.max()))
        runs.append(r)
        k += 1
        if log and len(runs) % 20 == 0:
            log(f"  ParEGO seed {seed}: {len(runs)}/{n_total} M-k runs, {hms(time.time() - t0)}")
    t = pd.DataFrame(runs)
    t["method"] = "ParEGO"
    t["trial"] = seed
    return t


def _parego_job(seed):
    from .paths import add_thesis_packages
    add_thesis_packages()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return parego(seed)


# --------------------------------------------------------------------------------------------------------- 3 comparison
def nondominated(F: np.ndarray) -> np.ndarray:
    """Mask of the rows of F (minimisation) that no other row dominates."""
    n = len(F)
    keep = np.ones(n, bool)
    for i in range(n):
        if not keep[i]:
            continue
        dom = np.all(F <= F[i], axis=1) & np.any(F < F[i], axis=1)
        if dom.any():
            keep[i] = False
    return keep


def hypervolume_curve(t: pd.DataFrame, lo: np.ndarray, hi: np.ndarray, at) -> list[float]:
    """Hypervolume of the non-dominated successful runs among the first n runs, for every n in ``at``; objectives normalised by lo, hi,
    reference point 1.1."""
    from pymoo.indicators.hv import HV
    ind = HV(ref_point=np.full(3, 1.1))
    t = t.sort_values("run")
    F = (t[list(OBJ)].to_numpy(float) - lo) / (hi - lo)
    ok = t["ok"].to_numpy()
    out = []
    for n in at:
        sub = F[:n][ok[:n]]
        out.append(float(ind(sub[nondominated(sub)])) if len(sub) else 0.0)
    return out


def run_all(nsga_seeds=(1, 2, 3), parego_trials: int = 10, processes: int = 8, recalculate: bool = False, log=print) -> pd.DataFrame:
    """NSGA-II on M-k (the MDO's seed 1 and two more) and ParEGO; every M-k run. Saved: OUT/runs.csv."""
    path = OUT / "runs.csv"
    if path.exists() and not recalculate:
        return pd.read_csv(path)
    from concurrent.futures import ProcessPoolExecutor
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=processes) as pool:
        par = list(pool.map(_parego_job, range(parego_trials)))
    log(f"ParEGO: {parego_trials} trials, {hms(time.time() - t0)}")
    full = [nsga2_full(s, processes, log) for s in nsga_seeds]
    t = pd.concat(par + full, ignore_index=True)
    t.to_csv(path, index=False)
    return t


def rerun_parego(trials: int = 10, processes: int = 8, log=print) -> pd.DataFrame:
    """ParEGO again (after a change of it); the NSGA-II runs in OUT/runs.csv are kept. Saved: OUT/runs.csv."""
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time()
    old = pd.read_csv(OUT / "runs.csv")
    with ProcessPoolExecutor(max_workers=processes) as pool:
        par = list(pool.map(_parego_job, range(trials)))
    log(f"ParEGO: {trials} trials, {hms(time.time() - t0)}")
    t = pd.concat(par + [old[old["method"] != "ParEGO"]], ignore_index=True)
    t.to_csv(OUT / "runs.csv", index=False)
    return t


def hv_table(runs: pd.DataFrame, at=(50, 65, 100, 150, 200, 400, 1000, 2000, 3600)) -> pd.DataFrame:
    """Hypervolume after n M-k runs for every trial; the normalisation over all successful runs. Saved: OUT/hv.csv."""
    ok = runs[runs["ok"]]
    lo = ok[list(OBJ)].min().to_numpy(float)
    hi = ok[list(OBJ)].max().to_numpy(float)
    rows = []
    for (method, trial), g in runs.groupby(["method", "trial"]):
        n_max = len(g)
        pts = [n for n in at if n <= n_max]
        if n_max not in pts:
            pts.append(n_max)
        for n, hv in zip(pts, hypervolume_curve(g, lo, hi, pts)):
            rows.append(dict(method=method, trial=trial, runs=n, hv=hv))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "hv.csv", index=False)
    (OUT / "normalisation.json").write_text(json.dumps(dict(lo=lo.tolist(), hi=hi.tolist(), objectives=list(OBJ)), indent=1))
    return t


def main() -> int:
    from .paths import add_thesis_packages
    add_thesis_packages()
    import wbpipe.mdo_mk as mm
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        runs = mm.run_all()
        hv = mm.hv_table(runs)
    print(hv.groupby(["method", "runs"])["hv"].median().round(4).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
