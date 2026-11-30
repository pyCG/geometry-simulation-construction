"""slab_single - two single-objective searches beside NSGA-II on the same slab problem: a simple genetic algorithm (GA) and simulated annealing (SA).

The design vector, the closed forms, the manufacturing rules, the capacity band and the archive are those of slab_pareto, so the three searches
answer the same problem and their designs can be compared on the page. NSGA-II looks for the front of carbon against deflection; GA and SA look
for one design, the least embodied carbon f [kg CO2-eq/m2] that meets every rule (deflection=False of the page: w <= w_RC is left to the page).

Both minimise the penalised carbon
    E(x) = f(x) + P * sum_j max(0, g_j(x)),
g_j the relative violation of a rule (slab_pareto.closed_rules and capacity_rule, 0 when met), P = PENALTY kg CO2-eq/m2 per unit of violation,
so that 1 % over a limit costs 1 kg CO2-eq/m2. A vector the finder refuses gets E = E_REFUSED. The M-k runs only for a design that meets
the closed-form rules; every M-k goes into the archive and is read back, never computed twice.

GA (generational, elitist):  binary tournament on E, uniform crossover (P_CROSS), creep mutation of each variable with probability 1/n by
                             +-1 to +-MAX_CREEP steps, the ELITE best kept unchanged; POP_GA x GEN_GA evaluations.
SA (parallel chains):        CHAINS independent chains, each step one neighbour per chain (one variable moved by +-1 to +-MAX_CREEP steps),
                             accepted with the Metropolis rule min(1, exp(-(E_new - E) / T)); T falls geometrically from T0 to T_END over
                             STEPS_SA steps. The chains of one step are evaluated together, one M-k per core.

    python scripts/slab_single.py ga|sa     with the inputs of input/slab_inputs.yaml, or of SLAB_FLOOR in a search from the page
"""
import json
import math
import multiprocessing as mp
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import slab_capacity as sc  # noqa: E402
import slab_pareto as sp  # noqa: E402
import slab_rc_mk as mk  # noqa: E402

PENALTY = 100.0                # kg CO2-eq/m2 per unit of relative violation
E_REFUSED = 1e4                # a vector the finder or the shape rules refuse
MAX_CREEP = 2                  # a mutation or a neighbour moves a variable by 1 to MAX_CREEP steps
POP_GA, GEN_GA, P_CROSS, ELITE = 100, 120, 0.9, 2
CHAINS, STEPS_SA = max(1, (os.cpu_count() or 4) - 2), 1000
T0, T_END = 5.0, 0.02          # kg CO2-eq/m2: at T0 a step 5 kg up is taken about 1 time in 3, at T_END practically never
NAMES = dict(ga="GA", sa="SA")
HIGH = np.array([v[3] for v in sc.SEARCH_VARIABLES])


class Energy:
    """E(x) of a batch of integer vectors, the M-k of new designs on the pool, every design kept in the archive."""

    def __init__(self, archive, pool, rc):
        self.archive, self.pool, self.rc, self.n_mk, self.n_eval = archive, pool, rc, 0, 0
        self.best = {}             # (n_x, n_y) -> the least-carbon feasible design of that grid met by the search

    def f_best(self):
        return min((b["gwp"] for b in self.best.values()), default=math.nan)

    def __call__(self, X):
        E, items, wanted = np.full(len(X), E_REFUSED), [], {}
        self.ok = np.zeros(len(X), bool)          # every rule met, the capacity band included
        self.n_eval += len(X)
        for k, x in enumerate(X):
            r = sp.decode(np.asarray(x, int))
            if r is None:
                continue
            c = sp.closed_form(r)
            g = sp.closed_rules(r, c)
            v = sum(max(0.0, t) for t in g)
            if v > 0.0:
                E[k] = c["gwp"] + PENALTY * (v + 1.0)      # + 1: the capacity is not known without the M-k, counted as failed
                continue
            items.append((k, r))
            if sc._key(r) not in self.archive.rows:
                wanted[sc._key(r)] = r
        for row in self.pool.map(sc.evaluate, list(wanted.values()), chunksize=1):
            self.archive.add(row)
        self.n_mk += len(wanted)
        for k, r in items:
            row, _ = self.archive.rows[sc._key(r)]
            v = sp.capacity_rule(row, self.rc)
            f = row["gwp"] if row.get("status") == "ok" else sp.closed_form(r)["gwp"]
            E[k] = f + PENALTY * v
            if v <= 0.0:
                self.ok[k] = True
                key = (int(r["n_x"]), int(r["n_y"]))
                if key not in self.best or f < self.best[key]["gwp"]:
                    self.best[key] = dict(n_x=key[0], n_y=key[1], gwp=float(f), L_z=float(r["L_z"]), h=float(r["h"]), e_y=float(r["e_y"]), e_x=round(float(r["e_x"]), 1),
                                          n_E=int(r["n_E"]), A_f=float(sc.area_factor(r)))
        return E


def creep(x, rng, j=None):
    """x with one variable (j, or one at random) moved by 1 to MAX_CREEP steps up or down, kept on its interval."""
    y = np.array(x)
    j = rng.integers(len(y)) if j is None else j
    y[j] = np.clip(y[j] + rng.choice([-1, 1]) * rng.integers(1, MAX_CREEP + 1), 0, HIGH[j])
    return y


def ga(energy, rng, start, generations, progress):
    """Generational GA with elitism; returns the history per generation."""
    P = np.array(start, int)
    E = energy(P)
    ok = energy.ok.copy()
    hist = []
    for gen in range(generations):
        order = np.argsort(E)
        kids = [P[i].copy() for i in order[:ELITE]]
        while len(kids) < len(P):
            a, b = (min(rng.integers(len(P), size=2), key=lambda i: E[i]) for _ in range(2))      # binary tournaments
            child = np.where(rng.random(P.shape[1]) < 0.5, P[a], P[b]) if rng.random() < P_CROSS else P[a].copy()
            for j in range(P.shape[1]):
                if rng.random() < 1.0 / P.shape[1]:
                    child = creep(child, rng, j)
            kids.append(child)
        P = np.array(kids)
        E_kids = energy(P[ELITE:])
        E, ok = np.r_[E[order[:ELITE]], E_kids], np.r_[ok[order[:ELITE]], energy.ok]
        hist.append(dict(step=gen + 1, n_eval=energy.n_eval, n_mk=energy.n_mk, f_best=energy.f_best(), E_best=float(E.min()), feasible=float(ok.mean())))
        progress(gen + 1, generations)
    return hist


def sa(energy, rng, start, steps, progress):
    """CHAINS chains of simulated annealing with geometric cooling; returns the history per step."""
    X = np.array(start, int)
    E = energy(X)
    ok = energy.ok.copy()
    best = float(E.min())
    alpha = (T_END / T0) ** (1.0 / max(1, steps - 1))
    hist, T = [], T0
    for step in range(steps):
        Y = np.array([creep(x, rng) for x in X])
        F = energy(Y)
        take = (F <= E) | (rng.random(len(X)) < np.exp(-np.clip(F - E, 0.0, None) / T))
        X[take], E[take], ok[take] = Y[take], F[take], energy.ok[take]
        best = min(best, float(E.min()))
        hist.append(dict(step=step + 1, n_eval=energy.n_eval, n_mk=energy.n_mk, f_best=energy.f_best(), E_best=best, feasible=float(ok.mean()), accepted=float(take.mean()), T=T))
        T *= alpha
        if (step + 1) % 10 == 0 or step + 1 == steps:
            progress(step + 1, steps)
    return hist


def run(method="ga", seed=1, path=None, fresh=True):
    t0 = time.time()
    path = path or sc.family_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    archive = sp.Archive(path, fresh)
    rc_case = mk.case(sc.INPUTS)
    rng = np.random.default_rng(seed)
    n = POP_GA if method == "ga" else CHAINS
    budget = GEN_GA if method == "ga" else STEPS_SA

    def progress(k, total):
        archive.store()
        with open(path + ".progress", "w") as fh:
            fh.write(f"{k} {total}")

    with mp.Pool(max(1, os.cpu_count() - 2)) as pool:
        energy = Energy(archive, pool, rc_case)
        start = sp.buildable_start(n, seed)
        hist = (ga if method == "ga" else sa)(energy, rng, start, budget, progress)
    archive.store()
    if os.path.exists(path + ".progress"):
        os.remove(path + ".progress")
    pd.DataFrame(hist).to_csv(path[:-4] + "_history.csv", index=False)
    s = int(time.time() - t0)
    best = sorted(energy.best.values(), key=lambda b: b["gwp"])
    info = dict(method=method, seed=seed, penalty=PENALTY, material=sc.wb_material(), n_eval=energy.n_eval, n_mk=energy.n_mk, seconds=s, best=best,
                M_R_rc=rc_case["M_R"], q=rc_case["q"])
    info.update(dict(pop=POP_GA, generations=GEN_GA, p_cross=P_CROSS, elite=ELITE) if method == "ga" else dict(chains=CHAINS, steps=STEPS_SA, T0=T0, T_end=T_END))
    with open(path[:-4] + "_search.json", "w") as fh:
        json.dump(info, fh)
    f = f"{best[0]['gwp']:.2f} kg CO2-eq/m2" if best else "no feasible design"
    print(f"{NAMES[method]}, seed {seed}: {energy.n_eval} evaluations, {energy.n_mk} M-k, best {f}, time {s // 3600}h{s % 3600 // 60:02d}m{s % 60:02d}s", flush=True)
    return info


if __name__ == "__main__":
    m = sys.argv[1] if len(sys.argv) > 1 else "ga"
    if m not in NAMES:
        sys.exit(f"method {m!r}: ga or sa")
    run(m, int(sys.argv[2]) if len(sys.argv) > 2 else 1)
