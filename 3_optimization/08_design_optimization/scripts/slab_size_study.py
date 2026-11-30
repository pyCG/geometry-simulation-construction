"""slab_size_study - square floors of 3 x 3 to 6 x 6 m on steps of 0.5 m, each searched twice by the guided search (slab_guided), once with the
tailored reinforcement, n_E,i and s_F,i per module along the moment diagram, and once with one reinforcement for every module of the assembly,
against the RC slab of the same span designed to EN 1992-1-1 (user, 2026-11-13).

The uniform design of every floor is found by its own search, and the tailored optimum is also evaluated with the uniform reinforcement, so that
the difference of the reinforcement alone is seen on one geometry.

    python scripts/slab_size_study.py                 reads the stored runs in output/Slab_Comparison/size_study, computes the missing ones
    python scripts/slab_size_study.py --recalculate   computes every run again, about 0h40m00s on 8 processes

The limits are the defaults of slab_inputs (those of optimisation.tex) with the module of LIMITS, 1200 x 1200 x 250 mm, not the floor of
input/slab_inputs.yaml, which stays the floor of the page. The results go into a folder named after the module limits. The coefficients of embodied carbon and price are those of the yaml. Writes docs/slab_comparison/size_numbers.tex,
size_table.tex and fig_size.pdf.
"""
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import slab_inputs  # noqa: E402

SIZES = tuple(3000 + 500 * k for k in range(7))
MODES = ("tailored", "uniform")
LIMITS = dict(lm_x=1200.0, lm_y=1200.0, lm_z=250.0)    # the largest module at stage TMSEB [mm] (user, 2026-11-13)
OUT = os.path.join(HERE, "..", "output", "Slab_Comparison", "size_study_lm{lm_x:g}x{lm_y:g}x{lm_z:g}".format(**LIMITS))
DOC = os.path.join(HERE, "..", "docs", "slab_comparison")


def hms(s):
    s = int(round(s))
    return f"{s // 3600}h{s % 3600 // 60:02d}m{s % 60:02d}s"


def floor_values(L, mode):
    """The inputs of one run: every default of slab_inputs except the coefficients, the square floor L x L and the reinforcement."""
    v = {k: val for k, val in slab_inputs.DEFAULTS.items() if k != "lca"}
    return dict(v, **LIMITS, L_x=float(L), L_y=float(L), reinforcement=mode)


def path(L, mode):
    return os.path.join(OUT, f"L{L}_{mode}.json")


# ---------------------------------------------------------------- one run, in its own process with SLAB_FLOOR set

def _clean(q):
    return {k: v for k, v in q.items() if k != "w_table" and not hasattr(v, "shape")}


def _summary(q):
    """The quantities of the report from one evaluated design: breakdown of carbon and cost, fibre mass, utilisation along the span."""
    import slab_capacity as sc
    import slab_lca
    u, area_l = q["share_w"], q["ratio"] * q["n_L"]
    area_e = q["ratio_e"] * q["n_E_eff"]
    terms = sc.lca_terms(q, area_l, area_e, u, q["s_eff"], q["s_E_eff"])
    lca = slab_lca.wb_per_m2(q["t_eq"], area_l * (1.0 - u), 1, q["bolts_m2"], "central", **terms)
    mf = lambda s: slab_lca.textile_masses(warp=q["A_f"], spacing=s)[0]  # noqa: E731
    fibre = area_l * (1.0 - u) * mf(q["s_eff"]) + area_e * mf(q["s_E_eff"]) + area_l * u * mf(q["s_W"])
    ly = q["L_y"]
    g = sc.GAMMA_C * q["t_eq"] * 1e3                     # kN/m2
    pos = sc.module_positions(int(q["n_y"]), ly)
    M = [float(v) for v in q["M_mods"].split(";")]
    mo = sc.m_own(g, ly)
    needs = sc.module_needs(int(q["n_y"]), ly, g)
    L = ly * 1e-3
    demand = 1.5 * sc.Q * 1e3 * L**3 / 12.0            # integral of m_Ed(y) = 1.5 q y (L - y) / 2 over the span [kN m]
    supply = sum(p[2] * 1e-3 * (m - mo) for p, m in zip(pos, M))
    p_qp = g + slab_inputs.USES["residential"][0] + 0.3 * slab_inputs.USES["residential"][1]     # EN 1990 6.16b, psi_2 = 0.3 on q_k
    lev = p_qp * L**2 / 8.0 / q["M_tot"] * sc.W_LEVELS - 1.0
    w_qp = float(np.interp(lev, np.arange(sc.W_LEVELS), q["w_table"])) if q.get("w_table") is not None else math.nan
    return dict(w_qp=w_qp, gwp=lca["gwp"], cost=lca["cost"], gwp_concrete=lca["gwp_concrete"], gwp_textile=lca["gwp_textile"], gwp_bolts=lca["gwp_bolts"],
                cost_concrete=lca["cost_concrete"], cost_textile=lca["cost_textile"], cost_bolts=lca["cost_bolts"], fibre=fibre, g=g, eta=demand / supply,
                eta_mods=[(mo + me) / m for m, (_, me) in zip(M, needs)], M_Rd=[m - mo for m in M], y=[p[0] for p in pos], length=[p[2] for p in pos],
                n_mods=[int(v) for v in q["n_mods"].split(";")], s_mods=[float(v) for v in q["s_mods"].split(";")])


def _evaluate(b):
    import slab_capacity as sc
    import slab_guided as sg
    r = sg.design(b["L_z"], b["h"], b["e_x"], b["n_x"], b["n_y"], b["n_E"], b["A_f"], b.get("e_y"))
    q = sc.evaluate(r)
    return dict(design=_clean(q), **_summary(q)) if q.get("status") == "ok" else None


def one(L, mode):
    import slab_capacity as sc
    import slab_guided as sg
    import slab_rc_ec2
    t0 = time.time()
    info = sg.run(path=os.path.join(OUT, f"family_L{L}_{mode}.csv"), fresh=True)
    seconds = time.time() - t0
    out = dict(L=L, mode=mode, seconds=seconds, n_mk=info["n_mk"], grids=info["best"], best=_evaluate(info["best"][0]) if info["best"] else None)
    if mode == "uniform":                               # the tailored optimum with the uniform reinforcement, the same geometry
        with open(path(L, "tailored")) as fh:
            t = json.load(fh)
        out["same"] = _evaluate(t["grids"][0]) if t["grids"] else None
    else:
        c = slab_rc_ec2.case(slab_inputs.load())
        bend = c["checks"]["bending"]
        out["rc"] = dict(h=c["h"], phi=c["phi"], s=c["s"], steel=c["steel_kg_m2"], gwp=c["gwp"], cost=c["cost"], passes=c["passes"],
                         m_Ed=bend["value"], m_Rd=bend["limit"], gwp_concrete=c["lca"].get("gwp_concrete"), gwp_steel=c["lca"].get("gwp_steel"))
    with open(path(L, mode), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print(f"L {L} {mode}: {info['best'][0] if info['best'] else None}, time {hms(seconds)}", flush=True)


def compute(recalculate=False):
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    for L in SIZES:
        for mode in MODES:                              # tailored first, the uniform run evaluates its optimum
            if os.path.exists(path(L, mode)) and not recalculate:
                continue
            env = dict(os.environ, SLAB_FLOOR=json.dumps(floor_values(L, mode)))
            env.pop("SLAB_FAMILY", None)
            subprocess.run([sys.executable, __file__, "--one", str(L), mode], env=env, check=True)
    print(f"size study, time {hms(time.time() - t0)}")


def load():
    res = {}
    for L in SIZES:
        for mode in MODES:
            p = path(L, mode)
            if not os.path.exists(p):
                print(f"WARNING missing {p}, run python scripts/slab_size_study.py")
                continue
            with open(p) as fh:
                res[(L, mode)] = json.load(fh)
    return res


if __name__ == "__main__":
    if "--one" in sys.argv:
        k = sys.argv.index("--one")
        one(int(sys.argv[k + 1]), sys.argv[k + 2])
    else:
        compute("--recalculate" in sys.argv)
        import build_size_report
        build_size_report.build(load())
