"""slab_nsga - NSGA-II on the problem of the optimisation report (docs/slab_comparison/optimisation.tex, 2026-11-09): two objectives, the embodied
carbon f [kg CO2-eq/m2] and the quasi-permanent deflection w_qp [mm], subject to g_1 ULS and g_3 to g_5, every design on the real M-k (no surrogate).

Outer vector, integer steps:  x = (n_x, n_y, L_z, e_x, n_E, A_f), n_E the most extra layers a module may take; h is not searched, it is the thinnest
                              castable plate of the geometry (least_h) and the extra layers get their room from e_h (user, 2026-11-09).
Inner level, per design:      slab_capacity.evaluate, the fewest extra layers n_E,i and the widest grid s_F,i of every module i in the ULS band,
                              as in the guided search, so that both searches answer the same problem and their results can be compared.

A design that fails a closed-form rule (g_3 to g_5, the units, the finder) is not given an M-k: its constraint values come from the closed forms.
Every M-k evaluation goes into an archive. A design already in the archive (the same key, slab_capacity._key) is read back, not computed again: the
archive may start as a copy of the guided search, which shortens the run and leaves the path of the algorithm unchanged.

    python scripts/slab_nsga.py [pop] [generations] [seed]
"""
import functools
import json
import math
import multiprocessing as mp
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from pymoo.algorithms.moo.nsga2 import NSGA2  # noqa: E402
from pymoo.core.callback import Callback  # noqa: E402
from pymoo.core.problem import Problem  # noqa: E402
from pymoo.indicators.hv import HV  # noqa: E402
from pymoo.operators.crossover.sbx import SBX  # noqa: E402
from pymoo.operators.mutation.pm import PM  # noqa: E402
from pymoo.operators.repair.rounding import RoundingRepair  # noqa: E402
from pymoo.optimize import minimize  # noqa: E402
import slab_capacity as sc  # noqa: E402
import slab_guided as sg  # noqa: E402
import slab_pareto as sp  # noqa: E402
import slab_report as rep  # noqa: E402

POP, GENERATIONS, SEED = 100, 100, 1
SBX_PROB, SBX_ETA, PM_ETA = 0.9, 15, 20
OUT = os.path.join(sc.OUTPUT_DIR, "nsga")
REF = (30.0, 200.0)           # reference point of the hypervolume, f [kg CO2-eq/m2] and w_qp [mm]: about the RC slab and L_y/30
N_CLOSED = 11                 # sp.closed_rules


def variables():
    """name, first, step, number of steps."""
    return (("n_x", float(sc.MIN_UNITS), 1.0, sc.MAX_UNITS[0] - sc.MIN_UNITS), ("n_y", float(sc.MIN_UNITS), 1.0, sc.MAX_UNITS[1] - sc.MIN_UNITS),
            ("L_z", sc.LZ_MIN, 5.0, int(round((sc.LZ_MAX - sc.LZ_MIN) / 5.0))), ("e_x", sc.EX_MIN, 5.0, int(round((sc.EX_MAX - sc.EX_MIN) / 5.0))),
            ("n_E", 0.0, 1.0, 12), ("A_f", 1.0, 0.5, 6))


VARS = variables()


def values(x):
    return {name: first + step * int(k) for (name, first, step, _), k in zip(VARS, np.asarray(np.round(x), int))}


@functools.lru_cache(maxsize=None)
def least_h(L_z, e_x, n_x, n_y, A_f):
    """The thinnest castable plate h >= h_min of a geometry, without extra layers: h is not searched (user, 2026-11-09, "minimize h as much as
    possible, if you need more space at e_x increase e_h"); the extra layers of the strip get their room from e_h alone. None if no h of the interval casts."""
    return next((float(v) for v in np.arange(sc.H_MIN, sc.H_MAX + 1e-9, sg.H_STEP) if sg.buildable(sg.design(L_z, float(v), e_x, n_x, n_y, 0, A_f))), None)


def design(x):
    """The design of an integer vector, built as the guided search builds it (h the least castable, e_h the least that holds the layers, s_W = s_max),
    None if the finder refuses it or no h casts it."""
    v = values(x)
    n_x, n_y = int(v["n_x"]), int(v["n_y"])
    h = least_h(v["L_z"], v["e_x"], n_x, n_y, v["A_f"])
    return None if h is None else sg.design(v["L_z"], h, v["e_x"], n_x, n_y, int(v["n_E"]), v["A_f"])


def w_qp(row, table):
    """Deflection under the quasi-permanent load g + g_f + psi_2 q_k [mm], read from the w(m) table of the design as slab_report.deflection does."""
    g_self = sc.GAMMA_C * row["t_eq"] * 1e3
    m = (g_self + rep.qp_load()) * (row["L_y"] * 1e-3)**2 / 8.0
    x = m / row["M_tot"] * len(table)
    w = np.r_[0.0, table]
    if not np.isfinite(x) or x > len(table):
        return math.inf
    j = min(int(x), len(table) - 1)
    v = w[j] + (x - j) * (w[j + 1] - w[j])
    return float(v) if np.isfinite(v) else math.inf


def uls_rule(row):
    """g_1: every module in its band, read as M_R of the governing module against m_Ed, and every module below its M-k peak; 0 when met, positive outside."""
    if row.get("status") != "ok":
        return 10.0
    if not math.isfinite(float(row.get("w", math.inf))):
        return 1.0
    m_ed = sc.m_required(row["L_y"])
    return max(0.0, m_ed / row["M_R"] - 1.0, row["M_R"] / ((1.0 + sc.M_OVER) * m_ed) - 1.0)


def front(F):
    """Non-dominated rows of F (n, 2), both minimised."""
    return sp.front(F[:, 0], F[:, 1]) if len(F) else np.zeros(0, bool)


class Slab(Problem):
    def __init__(self, archive, pool):
        super().__init__(n_var=len(VARS), n_obj=2, n_ieq_constr=N_CLOSED + 1, xl=np.zeros(len(VARS)), xu=np.array([v[3] for v in VARS], float), vtype=int)
        self.archive, self.pool = archive, pool
        self.n_new, self.n_cached, self.seen = 0, 0, {}          # seen: key -> [f, w_qp, feasible, first generation, n_x, n_y, L_z, e_x, h, n_E used, A_f]
        self.gen = 0

    def _evaluate(self, X, out, *args, **kwargs):
        F, G = np.full((len(X), 2), [1e3, 1e4]), np.full((len(X), N_CLOSED + 1), 10.0)
        items, wanted = [], {}
        for k, x in enumerate(X):
            r = design(x)
            if r is None:
                continue
            c = sp.closed_form(r)
            g = sp.closed_rules(r, c)
            G[k, :N_CLOSED], G[k, N_CLOSED], F[k, 0] = g, 1.0, c["gwp"]
            if max(g) <= 0.0:
                items.append((k, r))
                key = sc._key(r)
                if key not in self.archive.rows:
                    wanted[key] = r
                elif key not in self.seen:
                    self.n_cached += 1
        for row in self.pool.map(sc.evaluate, list(wanted.values()), chunksize=1):
            self.archive.add(row)
        self.n_new += len(wanted)
        for k, r in items:
            key = sc._key(r)
            row, table = self.archive.rows[key]
            G[k, N_CLOSED] = uls_rule(row)
            if row.get("status") == "ok":
                F[k] = row["gwp"], min(w_qp(row, table), 1e4)
            if key not in self.seen:
                used = max(int(t) for t in str(row.get("n_mods", row.get("n_E", 0))).split(";")) if row.get("status") == "ok" else -1
                self.seen[key] = [F[k, 0], F[k, 1], bool(G[k].max() <= 0.0), self.gen, r["n_x"], r["n_y"], r["L_z"], r["e_x"], r["h"], used, r["A_f"]]
        out["F"], out["G"] = F, G


class History(Callback):
    """Per generation: evaluations, M-k designs (new, read back), feasible share of the population, best feasible f, hypervolume of the population and of all designs so far."""

    def __init__(self, problem, archive, t0):
        super().__init__()
        self.problem, self.archive, self.t0, self.rows, self.pops = problem, archive, t0, [], {}
        self.hv = HV(ref_point=np.array(REF))

    def notify(self, algorithm):
        p = self.problem
        pop = algorithm.pop
        F, CV = pop.get("F"), pop.get("CV")[:, 0]
        ok = CV <= 0.0
        seen = np.array([v[:3] for v in p.seen.values()], float) if p.seen else np.zeros((0, 3))
        feas = seen[seen[:, 2] > 0, :2] if len(seen) else np.zeros((0, 2))
        hv_pop = float(self.hv(F[ok])) if ok.any() else 0.0
        hv_all = float(self.hv(feas[front(feas)])) if len(feas) else 0.0
        self.rows.append(dict(gen=p.gen, n_eval=int(algorithm.evaluator.n_eval), n_mk=len(p.seen), n_new=p.n_new, n_cached=p.n_cached, feasible=float(ok.mean()),
                              f_best=float(F[ok, 0].min()) if ok.any() else math.nan, f_best_all=float(feas[:, 0].min()) if len(feas) else math.nan,
                              hv_pop=hv_pop, hv_all=hv_all, n_front=int(front(F[ok]).sum()) if ok.any() else 0, seconds=round(time.time() - self.t0, 1)))
        self.pops[p.gen] = np.c_[F, CV, pop.get("X")]
        p.gen += 1
        self.archive.store()
        self.save()
        r = self.rows[-1]
        print(f"gen {r['gen']:3d}  eval {r['n_eval']:6d}  M-k {r['n_mk']:5d} (new {r['n_new']})  feasible {r['feasible']:.2f}  f_best {r['f_best']:.2f}  HV {r['hv_all']:.1f}  {sc_hms(r['seconds'])}", flush=True)

    def save(self):
        pd.DataFrame(self.rows).to_csv(os.path.join(OUT, "history.csv"), index=False)
        np.savez_compressed(os.path.join(OUT, "populations.npz"), **{f"g{k:03d}": v for k, v in self.pops.items()})
        cols = ["f", "w_qp", "feasible", "gen", "n_x", "n_y", "L_z", "e_x", "h", "n_E", "A_f"]
        pd.DataFrame(list(self.problem.seen.values()), columns=cols).to_csv(os.path.join(OUT, "evaluated.csv"), index=False)


def sc_hms(s):
    s = int(s)
    return f"{s // 3600}h{s % 3600 // 60:02d}m{s % 60:02d}s"


def start(pop, seed):
    """A first population of vectors that meet the closed-form rules, drawn at random; random vectors meet them about 3 times in 100."""
    rng = np.random.default_rng(seed)
    high = np.array([v[3] for v in VARS]) + 1
    out = []
    while len(out) < pop:
        for x in rng.integers(0, high, size=(2000, len(VARS))):
            r = design(x)
            if r is not None and max(sp.closed_rules(r, sp.closed_form(r))) <= 0.0:
                out.append(x)
                if len(out) == pop:
                    break
    return np.array(out, float)


def run(pop=POP, generations=GENERATIONS, seed=SEED, cache=True):
    """cache=True starts the archive as a copy of the guided search of the floor: designs both searches meet are read back."""
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "family_nsga.csv")
    if cache and not os.path.exists(path):
        shutil.copy(sc.family_path(), path)
        shutil.copy(sc.family_path()[:-4] + "_w.npy", path[:-4] + "_w.npy")
    t0 = time.time()
    archive = sp.Archive(path, fresh=False)
    sampling = start(pop, seed)
    with mp.Pool(max(1, os.cpu_count() - 1)) as pool:
        problem = Slab(archive, pool)
        algorithm = NSGA2(pop_size=pop, sampling=sampling, crossover=SBX(prob=SBX_PROB, eta=SBX_ETA, vtype=float, repair=RoundingRepair()),
                          mutation=PM(eta=PM_ETA, vtype=float, repair=RoundingRepair()), eliminate_duplicates=True)
        hist = History(problem, archive, t0)
        res = minimize(problem, algorithm, ("n_gen", generations), seed=seed, callback=hist, verbose=False)
    archive.store()
    s = int(time.time() - t0)
    info = dict(pop=pop, generations=generations, seed=seed, sbx=[SBX_PROB, SBX_ETA], pm_eta=PM_ETA, ref=REF, n_vars=len(VARS), variables=[list(v) for v in VARS],
                n_eval=int(res.algorithm.evaluator.n_eval), n_mk=len(problem.seen), n_new=problem.n_new, n_cached=problem.n_cached, seconds=s,
                front=[] if res.F is None else np.atleast_2d(res.F).tolist(), material=sc.wb_material())
    with open(os.path.join(OUT, "search.json"), "w") as fh:
        json.dump(info, fh)
    print(f"NSGA-II {generations} x {pop}, seed {seed}: {info['n_eval']} evaluations, {info['n_mk']} M-k designs ({problem.n_new} new), time {sc_hms(s)}", flush=True)
    return info


if __name__ == "__main__":
    a = [int(v) for v in sys.argv[1:]]
    run(*a)
