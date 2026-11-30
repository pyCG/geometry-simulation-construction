"""slab_pareto - the Pareto front of the waterbomb designs against the RC slab, least kg CO2-eq/m2 against the least w/L_y, with NSGA-II on the real M-k (no surrogate).

kg CO2-eq/m2 and EUR/m2 both grow with the material, so together they give one point, not a front; EUR/m2 is kept for each design.
The constraints are the manufacturing rules and the capacity band m_Ed <= M_R <= (1 + m_over) m_Ed, m_Ed the own design moment at the own span; with deflection=True also w <= w_RC at the same L/w.

The variables are on steps, so that an evaluated design is never computed twice. The closed forms give kg CO2-eq/m2 and all manufacturing rules, so that the
M-k only runs for a design that meets them. Every evaluation is kept in the family of this floor, which the page reads.

    python scripts/slab_pareto.py     with the inputs of input/slab_inputs.yaml, or of SLAB_FLOOR in a search from the page
"""
import json
import math
import multiprocessing as mp
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "09_life_cycle_assessment", "scripts"))            # slab_lca, stage 09
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from pymoo.algorithms.moo.nsga2 import NSGA2  # noqa: E402
from pymoo.core.callback import Callback  # noqa: E402
from pymoo.core.problem import Problem  # noqa: E402
from pymoo.operators.crossover.sbx import SBX  # noqa: E402
from pymoo.operators.mutation.pm import PM  # noqa: E402
from pymoo.operators.repair.rounding import RoundingRepair  # noqa: E402
from pymoo.optimize import minimize  # noqa: E402
import slab_capacity as sc  # noqa: E402
import slab_lca  # noqa: E402
import slab_rc_mk as mk  # noqa: E402

POP, GENERATIONS = 150, 120
N_RULES = 11
GAMMA_MIN = 0.1                # smallest fold angle, below it the module is nearly flat


def decode(x, e_y=None):
    """The design of an integer vector, None if the finder or the shape rules refuse it. e_x gives the fold angle in closed form, one full layer and the extra layers in the strip.
    e_y is at least max(20, 2h); the guided search widens it, not h, when the shape rule b/a <= 5 needs it (slab_guided.least_ey)."""
    v = {name: round(first + step * int(k), 6) for (name, first, step, _), k in zip(sc.SEARCH_VARIABLES, x)}
    v["L_x"], v["L_y"] = sc.LX, sc.L                   # the floor, not searched
    v["n_x"], v["n_y"], v["n_L"], v["n_E"] = int(v["n_x"]), int(v["n_y"]), 1, int(v["n_E"])       # one full layer, more only in the strip
    if not v["n_E"]:
        v["e_h"] = sc.E_H_MIN          # the strip is thickened beyond e_h,min only to hold extra layers
    v["tuned"] = 1                     # s_F follows from the tuning per row in slab_capacity.evaluate
    v["e_y"] = max(20.0, 2.0 * v["h"], float(e_y or 0.0))
    try:
        v["gamma"] = round(sc.af.gamma_from_ex((v["L_x"], v["L_y"], v["L_z"]), v["e_x"], v["h"], v["n_x"]), 6)
        d = sc.af.solve_closed_form((v["L_x"], v["L_y"], v["L_z"]), v["gamma"], v["e_y"], v["h"], v["n_x"], v["n_y"])
    except ValueError:
        return None
    if v["gamma"] < GAMMA_MIN or d.violations(e_min=20.0) or not 0.5 <= d.b / d.a <= 5.0:
        return None
    return dict(v, a=d.a, b=d.b, e_x=d.e_x, c=float(sc.af.c_flat(d.a, d.gamma)))


def encode(r):
    """The integer vector of a stored design, every variable on its steps."""
    r = dict(r, A_f=sc.area_factor(r), s_W=sc.web_spacing(r), e_h=sc.strip_thickening(r), L_x=sc.span(r)[0], L_y=sc.span(r)[1])
    return [int(np.clip(round((float(r[name]) - first) / step), 0, n)) for name, first, step, n in sc.SEARCH_VARIABLES]


def closed_form(r):
    """What needs no curve: t_eq, the textile, the weight, kg CO2-eq/m2 and EUR/m2, here with the full layer on the grid of the built modules; the shares of bottom flange (s_F, tuned) and webs (s_W)
    need the section, so a design that meets the rules takes kg CO2-eq/m2 from its M-k row."""
    c = sc.quantities(r)
    q = slab_lca.wb_per_m2(c["t_eq"], c["area_l"], 1, c["bolts_m2"], warp=sc.area_factor(r), spacing=sc.flange_spacing(r), strip_area=c["area_e"], strip_spacing=sc.strip_spacing(r))
    return dict(t_eq=c["t_eq"], module_kg=c["module_kg"], gwp=q["gwp"], cost=q["cost"])


def closed_rules(r, c):
    """Positive where a rule of size, thickness, casting, weight or units fails, relative to its limit."""
    m = sc.manufacture(r)
    return [0.0 if sc.in_bounds(r["L_z"], r["h"], sc.strip_thickening(r), r.get("e_x")) else 1.0, 1.0 - m["t_V"] / m["t_cast"], 1.0 - m["h_e"] / m["t_cast_e"], m["LM_x"] / sc.LM_MAX[0] - 1.0, m["LM_y"] / sc.LM_MAX[1] - 1.0, m["LM_z"] / sc.LM_MAX[2] - 1.0,
            c["module_kg"] / sc.MODULE_KG_MAX - 1.0, (sc.MIN_UNITS - r["n_x"]) / sc.MIN_UNITS, (sc.MIN_UNITS - r["n_y"]) / sc.MIN_UNITS,
            (r["n_x"] - sc.MAX_UNITS[0]) / sc.MAX_UNITS[0], (r["n_y"] - sc.MAX_UNITS[1]) / sc.MAX_UNITS[1]]


def load_ratio(row):
    """Moment of own weight + q over M_R, at the span of the design."""
    return (sc.GAMMA_C * row["t_eq"] + sc.Q) * sc.span(row)[1]**2 / 8.0 * 1e-3 / row.get("M_tot", row["M_R"])


def capacity_rule(row, rc=None):
    """M_R, own weight included, in the band m_Ed to (1 + m_over) m_Ed, m_Ed of the applied loads at the own span; positive outside."""
    if row.get("status") != "ok":
        return 10.0
    if not math.isfinite(float(row.get("w", 0.0))):    # a module above its M-k peak under g + q
        return 1.0
    m_req = sc.m_required(sc.span(row)[1])
    return max(0.0, m_req / row["M_R"] - 1.0, row["M_R"] / ((1.0 + sc.M_OVER) * m_req) - 1.0)


def deflection_rule(row, table, w_rc):
    """w / w_RC - 1 at the same slenderness, w_RC scaled by the span of the design; above the curve the moment over M_R, always positive."""
    if row.get("status") != "ok":
        return 10.0
    frac = load_ratio(row)
    if frac > 1.0:
        return float(frac)
    return float(np.interp(frac, np.linspace(0.0, 1.0, len(table) + 1), np.r_[0.0, table])) / (w_rc * sc.span(row)[1] / sc.L) - 1.0


def buildable_start(pop, seed):
    """Integer vectors that meet the closed-form rules, about 3 in 1000 do: a start at random spends its first generations on finding them. Filled up at random if they are rarer."""
    rng = np.random.default_rng(seed)
    high = np.array([v[3] for v in sc.SEARCH_VARIABLES]) + 1
    out = []
    for _ in range(100):
        for x in rng.integers(0, high, size=(5000, len(sc.SEARCH_VARIABLES))):
            r = decode(x)
            if r is not None and max(closed_rules(r, closed_form(r))) <= 0.0:
                out.append(x)
                if len(out) == pop:
                    return np.array(out)
    return np.vstack([np.array(out).reshape(-1, len(sc.SEARCH_VARIABLES)), rng.integers(0, high, size=(pop - len(out), len(sc.SEARCH_VARIABLES)))])


def front(x, y):
    """Mask of the points that no other point beats in both x and y, both minimised."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    keep, best = np.zeros(len(x), bool), np.inf
    for i in np.lexsort((y, x)):
        if y[i] < best:
            keep[i], best = True, y[i]
    return keep


class Archive:
    """The evaluated designs of a floor, in the csv and the table of w(m) that the page reads."""

    def __init__(self, path, fresh=False):
        self.path, self.new = path, []
        self.rows = {}
        self.df, self.table = None, None
        if fresh and os.path.exists(path):              # a fresh search starts a new archive, the old one is kept beside it with its date
            import shutil
            stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(os.path.getmtime(path)))
            shutil.copy(path, path[:-4] + f"_{stamp}.csv")
            if os.path.exists(path[:-4] + "_w.npy"):
                shutil.copy(path[:-4] + "_w.npy", path[:-4] + f"_{stamp}_w.npy")
        if not fresh and os.path.exists(path):
            self.df = pd.read_csv(path)
            self.table = np.load(path[:-4] + "_w.npy")
            self.rows = {sc._key(r): (r, self.table[i]) for i, r in enumerate(self.df.to_dict("records"))}

    def add(self, r):
        table = np.array(r.pop("w_table", [np.nan] * sc.W_LEVELS), float)
        self.rows[sc._key(r)] = (r, table)
        self.new.append((r, table))

    def store(self):
        if not self.new and self.df is not None:
            return
        df = pd.DataFrame([r for r, _ in self.new], columns=None if self.new else ["status", *sc.COLUMNS])
        table = np.array([t for _, t in self.new]) if self.new else np.zeros((0, sc.W_LEVELS))
        self.df = df if self.df is None else pd.concat([self.df, df], ignore_index=True)
        self.table = table if self.table is None else np.vstack([self.table, table])
        self.new = []
        np.save(self.path[:-4] + "_w.tmp.npy", self.table)
        self.df.to_csv(self.path + ".tmp", index=False)
        os.replace(self.path[:-4] + "_w.tmp.npy", self.path[:-4] + "_w.npy")
        os.replace(self.path + ".tmp", self.path)


class Slab(Problem):
    def __init__(self, archive, pool, w_rc, deflection=True, rc=None):
        super().__init__(n_var=len(sc.SEARCH_VARIABLES), n_obj=2, n_ieq_constr=N_RULES + 1, xl=np.zeros(len(sc.SEARCH_VARIABLES)), xu=np.array([v[3] for v in sc.SEARCH_VARIABLES], float), vtype=int)
        self.archive, self.pool, self.w_rc, self.n_mk, self.deflection, self.rc = archive, pool, w_rc, 0, deflection, rc

    def _evaluate(self, X, out, *args, **kwargs):
        F, G, wanted = np.full((len(X), 2), 1e4), np.full((len(X), N_RULES + 1), 10.0), {}
        items = []
        for k, x in enumerate(X):
            r = decode(np.asarray(np.round(x), int))
            if r is None:
                continue
            c = closed_form(r)
            g = closed_rules(r, c)
            F[k, 0] = c["gwp"]
            G[k, :N_RULES] = g
            G[k, N_RULES] = 1.0                # no curve yet
            if max(g) <= 0.0:
                items.append((k, r))
                if sc._key(r) not in self.archive.rows:
                    wanted[sc._key(r)] = r
        for row in self.pool.map(sc.evaluate, list(wanted.values()), chunksize=2):
            self.archive.add(row)
        self.n_mk += len(wanted)
        for k, r in items:
            row, table = self.archive.rows[sc._key(r)]
            G[k, N_RULES] = max(deflection_rule(row, table, self.w_rc), capacity_rule(row, self.rc)) if self.deflection else capacity_rule(row, self.rc)
            if row.get("status") == "ok":
                F[k, 0] = row["gwp"]
                if np.isfinite(row["w"]):
                    F[k, 1] = row["w"] / sc.span(row)[1]
        out["F"], out["G"] = F, G


class Progress(Callback):
    def __init__(self, archive, path, n):
        super().__init__()
        self.archive, self.path, self.n, self.k = archive, path, n, 0

    def notify(self, algorithm):
        self.k += 1
        with open(self.path + ".progress", "w") as fh:
            fh.write(f"{self.k} {self.n}")
        self.archive.store()


def run(pop=POP, generations=GENERATIONS, seed=1, path=None, fresh=False, seed_from_archive=True, deflection=True):
    """deflection=False searches the capacity band alone, w <= w_RC is then left to the page."""
    t0 = time.time()
    path = path or sc.family_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    archive = Archive(path, fresh)
    rc_case = mk.case(sc.INPUTS)
    w_rc = rc_case["w"]
    sampling = buildable_start(pop, seed)
    if seed_from_archive and archive.rows and not fresh:      # what the earlier searches found on this floor, the rest at random
        good = [r for r, t in archive.rows.values() if r.get("status") == "ok" and max(closed_rules(r, r)) <= 0.0 and max(deflection_rule(r, t, w_rc) if deflection else 0.0, capacity_rule(r, rc_case)) <= 0.0]
        if good:
            on = front([r["gwp"] for r in good], [r["w"] / sc.span(r)[1] if np.isfinite(r["w"]) else 1e4 for r in good])
            chosen = [encode(r) for r, k in zip(good, on) if k][:pop // 2]
            sampling = np.vstack([np.array(chosen), sampling[:pop - len(chosen)]])
    with mp.Pool(max(1, os.cpu_count() - 2)) as pool:
        problem = Slab(archive, pool, w_rc, deflection, rc_case)
        algorithm = NSGA2(pop_size=pop, sampling=sampling, crossover=SBX(prob=0.9, eta=15, vtype=float, repair=RoundingRepair()), mutation=PM(eta=20, vtype=float, repair=RoundingRepair()), eliminate_duplicates=True)
        result = minimize(problem, algorithm, ("n_gen", generations), seed=seed, callback=Progress(archive, path, generations), verbose=False)
    archive.store()
    if os.path.exists(path + ".progress"):
        os.remove(path + ".progress")
    n_front = 0 if result.F is None else len(np.unique(np.round(np.atleast_2d(result.F), 3), axis=0))
    s = int(time.time() - t0)
    info = dict(method="nsga", pop=pop, generations=generations, seed=seed, deflection=deflection, material=sc.wb_material(), n_mk=problem.n_mk, n_front=n_front, seconds=s, w_rc=w_rc, M_R_rc=rc_case["M_R"], q=rc_case["q"])
    with open(path[:-4] + "_search.json", "w") as fh:
        json.dump(info, fh)
    print(f"{generations} generations of {pop}, seed {seed}, {problem.n_mk} M-k evaluations, {n_front} on the front, time {s // 3600}h{s % 3600 // 60:02d}m{s % 60:02d}s", flush=True)
    return info


if __name__ == "__main__":
    run(fresh=True, deflection=False)          # the search of the page: capacity band, s_F tuned per row, a new archive
