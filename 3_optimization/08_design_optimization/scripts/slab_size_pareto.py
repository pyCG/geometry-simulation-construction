"""slab_size_pareto - tailored against uniform reinforcement over the whole Pareto front of every floor (user, 2026-11-14), the square floors
3 x 3 to 6 x 6 m of slab_size_study with the module limits 1200 x 1200 x 250 mm.

    1. front     NSGA-II (slab_nsga) on the tailored problem of each floor, embodied carbon f and quasi-permanent deflection w_qp, the archive
                 started as a copy of the guided search of slab_size_study; the front = the non-dominated designs among every design evaluated
                 that meets the ULS band g_1 and the closed-form rules.
    2. uniform   every front design evaluated again with one reinforcement in every module (slab_capacity, reinforcement = uniform) on the same
                 geometry, so that each pair differs in the reinforcement alone.
    3. summary   per floor the changes from tailored to uniform over the front designs: embodied carbon, material cost, mass, utilisation.

Each step is saved per floor in output/Slab_Comparison/size_pareto_lm1200x1200x250 and read back unless recalculate is True.

    python scripts/slab_size_pareto.py [--recalculate]
"""
import json
import math
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import slab_size_study as st  # noqa: E402

OUT = st.OUT.replace("size_study_", "size_pareto_")
POP, GENERATIONS, SEED = 100, 100, 1


def floor_dir(L):
    return os.path.join(OUT, f"L{L}")


def _env(L, mode):
    env = dict(os.environ, SLAB_FLOOR=json.dumps(st.floor_values(L, mode)))
    env["SLAB_FAMILY"] = os.path.join(st.OUT, f"family_L{L}_tailored.csv")      # the guided archive of the floor, the start of the NSGA-II archive
    return env


# ---------------------------------------------------------------- step 1, in a process of the floor

def _rule_design(ns, sg):
    """The design of an NSGA-II vector under the plate rule of the guided search (user, 2026-11-10): h is the plate of the grid, h_min unless
    no geometry of the grid can be built at h_min, and e_y widens to the least that makes the geometry buildable. slab_nsga.design raises h
    per geometry instead, which buys the module size with a thick plate."""
    import functools

    @functools.lru_cache(maxsize=None)
    def plate(n_x, n_y):
        g = sg.coarse(n_x, n_y)
        return g[0][1] if g else None

    @functools.lru_cache(maxsize=None)
    def ey(L_z, h, e_x, n_x, n_y):
        return sg.least_ey(L_z, h, e_x, n_x, n_y)

    def design(x):
        v = ns.values(x)
        n_x, n_y = int(v["n_x"]), int(v["n_y"])
        h = plate(n_x, n_y)
        if h is None:
            return None
        e_y = ey(float(v["L_z"]), float(h), float(v["e_x"]), n_x, n_y)
        return None if e_y is None else sg.design(v["L_z"], h, v["e_x"], n_x, n_y, int(v["n_E"]), v["A_f"], e_y)
    return design


def _front(L):
    import slab_guided as sg
    import slab_nsga as ns
    import slab_pareto as sp
    ns.design = _rule_design(ns, sg)                    # Slab._evaluate and start() read the module global
    ns.OUT = floor_dir(L)
    info = ns.run(POP, GENERATIONS, SEED, cache=True)
    archive = sp.Archive(os.path.join(ns.OUT, "family_nsga.csv"), fresh=False)
    rows = []
    for key, (row, table) in archive.rows.items():
        if row.get("status") != "ok" or ns.uls_rule(row) > 0.0:
            continue
        w = ns.w_qp(row, table)
        if math.isfinite(w):
            rows.append((row, w))
    F = np.array([[r["gwp"], w] for r, w in rows])
    keep = ns.front(F)
    cols = ("n_x", "n_y", "L_z", "h", "e_x", "e_y", "e_h", "n_E", "A_f", "gwp", "cost", "t_eq", "bolts_m2", "M_mods", "n_mods", "s_mods", "n_E_eff", "s_eff", "s_E_eff",
            "s_W", "ratio", "ratio_e", "share_w", "n_L", "L_y", "M_tot")
    front = [dict({k: rows[i][0].get(k) for k in cols}, w_qp=rows[i][1]) for i in np.flatnonzero(keep)]
    front.sort(key=lambda d: d["gwp"])
    out = dict(L=L, seconds=info["seconds"], n_mk=info["n_mk"], n_feasible=len(rows), front=front)
    with open(os.path.join(floor_dir(L), "front.json"), "w") as fh:
        json.dump(out, fh, default=float)
    print(f"L {L}: {len(rows)} feasible designs, {len(front)} on the front, NSGA-II {st.hms(info['seconds'])}", flush=True)


# ---------------------------------------------------------------- step 2, in a process of the floor with the uniform reinforcement

def _uniform_one(d):
    import slab_capacity as sc
    import slab_guided as sg
    import slab_nsga as ns
    r = sg.design(d["L_z"], d["h"], d["e_x"], int(d["n_x"]), int(d["n_y"]), int(d["n_E"]), d["A_f"], d["e_y"])
    q = sc.evaluate(r) if r is not None else dict(status="refused")
    if q.get("status") != "ok":
        return None
    w = ns.w_qp(q, np.asarray(q["w_table"]))
    keep = {k: q[k] for k in ("gwp", "cost", "t_eq", "bolts_m2", "M_mods", "n_mods", "s_mods", "n_E_eff", "s_eff", "s_E_eff", "s_W", "ratio", "ratio_e", "share_w",
                              "n_L", "L_y", "M_R", "A_f")}
    return dict(keep, w_qp=w, carries=bool(q["M_R"] >= sc.m_required(q["L_y"]) - 1e-9))


def _uniform(L):
    import multiprocessing as mp
    with open(os.path.join(floor_dir(L), "front.json")) as fh:
        f = json.load(fh)
    t0 = time.time()
    with mp.Pool(max(1, os.cpu_count() - 1)) as pool:
        res = pool.map(_uniform_one, f["front"], chunksize=1)
    out = dict(L=L, seconds=time.time() - t0, uniform=res)
    with open(os.path.join(floor_dir(L), "uniform.json"), "w") as fh:
        json.dump(out, fh, default=float)
    print(f"L {L}: {sum(r is not None for r in res)} of {len(res)} front designs evaluated uniform, {st.hms(out['seconds'])}", flush=True)


def _sketch(L):
    """What the figures draw of a floor: every admissible design of the NSGA-II archive (carbon, cost, w_qp) and the mid-span section of the
    least-carbon front design to scale, its concrete outline and its rovings."""
    import slab_capacity as sc
    import slab_guided as sg
    import slab_nsga as ns
    import slab_pareto as sp
    archive = sp.Archive(os.path.join(floor_dir(L), "family_nsga.csv"), fresh=False)
    cloud = []
    for row, table in archive.rows.values():
        if row.get("status") == "ok" and ns.uls_rule(row) <= 0.0:
            w = ns.w_qp(row, table)
            if math.isfinite(w):
                cloud.append((round(row["gwp"], 3), round(row["cost"], 2), round(w, 2)))
    with open(os.path.join(floor_dir(L), "front.json")) as fh:
        d = json.load(fh)["front"][0]
    r = sg.design(d["L_z"], d["h"], d["e_x"], int(d["n_x"]), int(d["n_y"]), int(d["n_E"]), d["A_f"], d["e_y"])
    sec, _ = sc.section(dict(r, n_E=max(int(v) for v in str(d["n_mods"]).split(";"))))     # the module at mid-span with its extra layers
    polys = [np.round(np.asarray(q.exterior.coords), 1).tolist() for q in getattr(sec.shape, "geoms", [sec.shape]) if q.geom_type == "Polygon"]
    kind = np.where(np.asarray(sec.is_strip), 2, np.where(np.asarray(sec.is_flange), 0, 1))
    out = dict(L=L, cloud=cloud, polys=polys, x_r=np.round(sec.x_r, 1).tolist(), z_r=np.round(sec.z_r, 1).tolist(), kind=kind.tolist(),
               design={k: d[k] for k in ("n_x", "n_y", "L_z", "h", "e_x", "e_y", "e_h")})
    with open(os.path.join(floor_dir(L), "sketch.json"), "w") as fh:
        json.dump(out, fh, default=float)
    print(f"L {L}: {len(cloud)} admissible designs, section of the least-carbon front design", flush=True)


def compute(recalculate=False):
    """Steps 1 and 2 for every floor, each in its own process with the floor in SLAB_FLOOR; stored results are read back unless recalculate."""
    t0 = time.time()
    for L in st.SIZES:
        os.makedirs(floor_dir(L), exist_ok=True)
        for step, mode, name in (("--front", "tailored", "front.json"), ("--uniform", "uniform", "uniform.json"), ("--sketch", "tailored", "sketch.json")):
            if recalculate or not os.path.exists(os.path.join(floor_dir(L), name)):
                subprocess.run([sys.executable, __file__, step, str(L)], env=_env(L, mode), check=True)
    print(f"size Pareto study, time {st.hms(time.time() - t0)}")


# ---------------------------------------------------------------- step 3, the summary

def masses(d):
    """Concrete, textile (fibre and resin) and bolt sets per m2 of floor [kg/m2]."""
    import slab_lca
    t, fa = slab_lca.MODEL["textile"], slab_lca.MODEL["fasteners"]
    mf = lambda s: slab_lca.textile_masses(warp=d["A_f"], spacing=s)[0]  # noqa: E731
    area_l, u = d["ratio"] * d["n_L"], d["share_w"]
    fibre = area_l * (1.0 - u) * mf(d["s_eff"]) + d["ratio_e"] * d["n_E_eff"] * mf(d["s_E_eff"]) + area_l * u * mf(d["s_W"])
    resin = fibre / t["rho_fibre_kg_m3"] * (1.0 - t["fibre_volume_fraction"]) / t["fibre_volume_fraction"] * t["rho_resin_kg_m3"]
    concrete = d["t_eq"] * 1e-3 * 2400.0
    bolts = d["bolts_m2"] * (fa["bolt_kg"] + fa["nut_kg"] + fa["washers_kg"] + fa["inlay_kg"])
    return concrete + fibre + resin + bolts


def utilisation(d, L):
    """eta_i = M_Ed,i / M_Rd,i of every module and the mean over the span weighted by the stretches, as in build_size_report."""
    import slab_capacity as sc
    n = int(d["n_y"])
    pos = sc.module_positions(n, float(L))
    M = [float(v) for v in str(d["M_mods"]).split(";")]
    g = sc.GAMMA_C * d["t_eq"] * 1e3
    mo = sc.m_own(g, float(L))
    Lm, out = L / 1000.0, []
    for (yi, _, li), m in zip(pos, M):
        yi, li = yi / 1000.0, li / 1000.0
        a, b = (0.0, li) if yi <= 0.0 else ((Lm - li, Lm) if yi >= Lm - 1e-9 else (yi - li / 2.0, yi + li / 2.0))
        x = min(max(Lm / 2.0, a), b)
        out.append(1.5 * 3.5 * x * (Lm - x) / 2.0 / (m - mo))
    w = np.array([p[2] for p in pos])
    return float((w * np.array(out)).sum() / w.sum())


def load():
    """Per floor the front designs T with their uniform pairs U, each with gwp, cost, mass, w_qp, mean utilisation; pairs whose uniform design does not exist are dropped."""
    res = {}
    for L in st.SIZES:
        p, q = os.path.join(floor_dir(L), "front.json"), os.path.join(floor_dir(L), "uniform.json")
        if not (os.path.exists(p) and os.path.exists(q)):
            print(f"WARNING missing results of L {L}, run compute()")
            continue
        with open(p) as fh:
            f = json.load(fh)
        with open(q) as fh:
            u = json.load(fh)
        pairs = []
        for T, U in zip(f["front"], u["uniform"]):
            if U is None or not U["carries"]:
                continue
            U = dict(U, n_x=T["n_x"], n_y=T["n_y"])
            for d in (T, U):
                d["mass"], d["eta"] = masses(dict(d, A_f=d.get("A_f", T["A_f"]))), utilisation(d, L)
            pairs.append((T, U))
        res[L] = dict(pairs=pairs, n_feasible=f["n_feasible"], n_front=len(f["front"]), seconds=f["seconds"] + u["seconds"], n_mk=f["n_mk"])
    return res


def table(res):
    """One row per floor: front size, the changes from tailored to uniform over the front (median, least, largest) and the mean utilisations."""
    import pandas as pd
    out = []
    for L, r in res.items():
        P = r["pairs"]
        d = {k: np.array([100.0 * (U[k] / T[k] - 1.0) for T, U in P]) for k in ("gwp", "cost", "mass")}
        row = {"floor [m]": L / 1000.0, "feasible": r["n_feasible"], "front": r["n_front"], "pairs": len(P),
               "CO2 tailored [kg/m2]": f"{min(T['gwp'] for T, _ in P):.1f} to {max(T['gwp'] for T, _ in P):.1f}",
               "w_qp tailored [mm]": f"{min(T['w_qp'] for T, _ in P):.0f} to {max(T['w_qp'] for T, _ in P):.0f}"}
        for k, lab in (("gwp", "dCO2"), ("cost", "dcost"), ("mass", "dmass")):
            row[f"{lab} median [%]"] = round(float(np.median(d[k])), 1)
            row[f"{lab} range [%]"] = f"{d[k].min():+.1f} to {d[k].max():+.1f}"
        row["eta tailored"] = f"{min(T['eta'] for T, _ in P):.2f} to {max(T['eta'] for T, _ in P):.2f}"
        row["eta uniform"] = f"{min(U['eta'] for _, U in P):.2f} to {max(U['eta'] for _, U in P):.2f}"
        row["time"] = st.hms(r["seconds"])
        out.append(row)
    return pd.DataFrame(out).set_index("floor [m]")


def findings(res, path=None):
    """The findings of the notebook as markdown, every number from the results, written to findings.md beside them."""
    import slab_size_study as st0
    Ls = sorted(res)
    med = lambda L, k: float(np.median([100.0 * (U[k] / T[k] - 1.0) for T, U in res[L]["pairs"]]))  # noqa: E731
    rng = lambda L, k: [100.0 * (U[k] / T[k] - 1.0) for T, U in res[L]["pairs"]]  # noqa: E731
    eta = lambda L, j: float(np.median([p[j]["eta"] for p in res[L]["pairs"]]))  # noqa: E731
    a, z = Ls[0], Ls[-1]
    first_mass = next(L for L in Ls if med(L, "mass") > 0.5)
    widest = max(Ls, key=lambda L: np.ptp(rng(L, "gwp")))
    ok = {L: [T for T, _ in res[L]["pairs"] if T["w_qp"] <= L / 250.0] for L in Ls}
    ok_L = [L for L in Ls if ok[L]]
    guided = st0.load()
    gw = {L: guided[(L, "tailored")]["best"]["gwp"] for L in Ls if (L, "tailored") in guided}
    fr = {L: min(T["gwp"] for T, _ in res[L]["pairs"]) for L in Ls}
    ny = sorted({int(T["n_y"]) for L in Ls for T, _ in res[L]["pairs"]})
    ey = [T["e_y"] for L in Ls for T, _ in res[L]["pairs"]]
    t = sum(res[L]["seconds"] for L in Ls)
    f = lambda v: f"{v:.1f}"  # noqa: E731
    md = f"""## Findings
**The price of one module type is small on the small floors and grows with the span.** Over the front designs the uniform reinforcement raises the embodied carbon by a median of {f(med(a, "gwp"))} % at {a / 1000:.1f} m and {f(med(z, "gwp"))} % at {z / 1000:.1f} m, panel (c). The material cost follows within about one point, {f(med(a, "cost"))} to {f(med(z, "cost"))} %, panel (d). The mass hardly changes up to {(first_mass - 500) / 1000:.1f} m, where no module needs extra layers and the concrete of both floors is the same. From {first_mass / 1000:.1f} m on every uniform module carries the strip thickening of the extra layers, and the median mass grows by {f(min(med(L, "mass") for L in Ls if L >= first_mass))} to {f(max(med(L, "mass") for L in Ls if L >= first_mass))} %, panel (e).

**Within a floor the price depends on the design.** Light designs with a large deflection lose most, stiff designs least, panel (b). A stiff design has a deep module whose least reinforcement, the full layer on the 20 mm grid, already carries most modules, so that the tailoring has little to remove. At the stiff end of the {a / 1000:.1f} m front every module sits at that least reinforcement and the uniform floor equals the tailored one. A light design needs dense grids and extra layers at mid-span, and the uniform rule puts them into every module. The widest spread is at {widest / 1000:.1f} m, from {min(rng(widest, "gwp")):+.1f} to {max(rng(widest, "gwp")):+.1f} % over the front. A comparison on the least-carbon design alone would therefore report one point of this spread.

**The utilisation separates the two rules on every floor.** The median of the mean utilisation $\\bar\\eta$ over the front rises from {eta(a, 0):.2f} to {eta(z, 0):.2f} for the tailored floors and stays at {min(eta(L, 1) for L in Ls):.2f} to {max(eta(L, 1) for L in Ls):.2f} for the uniform ones, panel (f).

**Stiffness.** {", ".join(f"{len(ok[L])}" for L in ok_L)} front designs of the {", ".join(f"{L / 1000:.1f}" for L in ok_L)} m floors meet $L_y/250$, the least of them at {f(min(min(T["gwp"] for T in ok[L]) for L in ok_L))} to {f(max(min(T["gwp"] for T in ok[L]) for L in ok_L))} kg CO₂-eq/m². No front design of the larger floors meets it.

**The fronts lie on grids that the guided search does not list.** Every front design has {" or ".join(str(v) for v in ny)} units along the span and a wide top flange, $e_y$ = {min(ey):.0f} to {max(ey):.0f} mm, with which the module $L_y / n_y - 2e_y$ fits the 1200 mm limit. The guided search lists its grids with $e_y$ = 20 mm and misses them. They meet every rule of the model, $h = h_{{\\min}}$ included, and emit less than the guided optimum of the size study, {f(fr[a])} against {f(gw[a])} kg CO₂-eq/m² at {a / 1000:.1f} m and {f(fr[z])} against {f(gw[z])} at {z / 1000:.1f} m. Whether a top flange of {max(ey):.0f} mm is a reasonable module is open. If it is not, the rules need a limit on $e_y$.

The {len(Ls)} floors took {st0.hms(t)}, NSGA-II and the uniform pairs together."""
    if path:
        with open(path, "w", encoding="utf8") as fh:
            fh.write(md)
    return md


def _box(ax, L, vals, col, dx=0.0, hw=0.14):
    """Median, quartiles and range of the values of every floor."""
    for x, v in zip(L, vals):
        x, v = x + dx, np.asarray(v)
        q1, q2, q3 = np.percentile(v, (25, 50, 75))
        ax.plot([x, x], [v.min(), v.max()], color=col, lw=0.8)
        ax.add_patch(__import__("matplotlib.patches", fromlist=["Rectangle"]).Rectangle((x - hw, q1), 2 * hw, max(q3 - q1, 1e-3), facecolor=col, alpha=0.35, edgecolor=col, lw=0.6))
        ax.plot([x - hw, x + hw], [q2, q2], color=col, lw=1.4)


def figure(res, path=None):
    """(a) tailored fronts and their uniform pairs, (b) change of the embodied carbon along the front against w_qp / (L_y / 250),
    (c) to (e) changes of carbon, cost and mass over the front designs of every floor, (f) mean utilisation of the modules."""
    import matplotlib.pyplot as plt
    from matplotlib import cm
    import fig_style
    fig_style.setup()
    INK = fig_style.INK
    BLUE, ORANGE = "#2a78d6", "#eb6834"
    Ls = sorted(res)
    cols = {L: cm.viridis(0.08 + 0.84 * k / max(1, len(Ls) - 1)) for k, L in enumerate(Ls)}
    fig = plt.figure(figsize=(7.1, 4.3))
    gs = fig.add_gridspec(2, 3, wspace=0.42, hspace=0.62)
    ax = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(3)]
    for L in Ls:
        P = res[L]["pairs"]
        c = cols[L]
        ax[0].plot([T["w_qp"] for T, _ in P], [T["gwp"] for T, _ in P], color=c, lw=1.0, marker="o", ms=1.8, label=rf"{L / 1000:.1f}\,m")
        ax[0].scatter([U["w_qp"] for _, U in P], [U["gwp"] for _, U in P], s=6, facecolors="none", edgecolors=c, lw=0.5)
        ax[1].scatter([T["w_qp"] / (L / 250.0) for T, _ in P], [100.0 * (U["gwp"] / T["gwp"] - 1.0) for T, U in P], s=4, color=c, lw=0)
    ax[0].set_xlabel(r"$w_{qp}$ [mm]")
    ax[0].set_ylabel(r"kg\,CO$_2$-eq/m$^2$")
    ax[0].set_title(r"(a) Tailored fronts, uniform pairs", fontsize=7.5, loc="left", color=INK)
    h0, l0 = ax[0].get_legend_handles_labels()
    h0 += [ax[0].scatter([], [], s=6, color=INK, lw=0), ax[0].scatter([], [], s=6, facecolors="none", edgecolors=INK, lw=0.5)]
    l0 += ["tailored front", "uniform, same geometry"]
    fig.legend(h0, l0, fontsize=6.0, frameon=False, ncol=9, loc="upper center", bbox_to_anchor=(0.5, 0.03), handlelength=1.4, columnspacing=1.0)
    ax[1].set_xlabel(r"$w_{qp} / (L_y/250)$")
    ax[1].set_ylabel(r"$\Delta$CO$_2$ [\%]")
    ax[1].set_title(r"(b) Change along the front", fontsize=7.5, loc="left", color=INK)
    Lm = np.array(Ls) / 1000.0
    for a, k, t, col in ((ax[2], "gwp", r"(c) $\Delta$ embodied carbon", BLUE), (ax[3], "cost", r"(d) $\Delta$ material cost", BLUE), (ax[4], "mass", r"(e) $\Delta$ mass", BLUE)):
        _box(a, Lm, [[100.0 * (U[k] / T[k] - 1.0) for T, U in res[L]["pairs"]] for L in Ls], col)
        a.set_title(t, fontsize=7.5, loc="left", color=INK)
        a.set_ylabel(r"uniform against tailored [\%]")
    _box(ax[5], Lm, [[T["eta"] for T, _ in res[L]["pairs"]] for L in Ls], BLUE, dx=-0.11, hw=0.09)
    _box(ax[5], Lm, [[U["eta"] for _, U in res[L]["pairs"]] for L in Ls], ORANGE, dx=0.11, hw=0.09)
    ax[5].set_ylim(0.5, 1.02)
    ax[5].set_ylabel(r"$\bar\eta$")
    ax[5].set_title(r"(f) Mean utilisation $\bar\eta$", fontsize=7.5, loc="left", color=INK)
    ax[5].plot([], [], color=BLUE, lw=1.4, label="tailored")
    ax[5].plot([], [], color=ORANGE, lw=1.4, label="uniform")
    ax[5].legend(fontsize=5.8, frameon=False, loc="lower left")
    for a in ax[2:]:
        a.set_xlabel(r"floor $L_x = L_y$ [m]")
        a.set_xticks(Lm[::2])
        a.set_xlim(Lm[0] - 0.35, Lm[-1] + 0.35)
    if path:
        for ext in ("pdf", "png"):
            fig.savefig(f"{path}.{ext}", bbox_inches="tight", dpi=300)
    return fig


if __name__ == "__main__":
    if "--front" in sys.argv:
        _front(int(sys.argv[sys.argv.index("--front") + 1]))
    elif "--uniform" in sys.argv:
        _uniform(int(sys.argv[sys.argv.index("--uniform") + 1]))
    elif "--sketch" in sys.argv:
        _sketch(int(sys.argv[sys.argv.index("--sketch") + 1]))
    else:
        compute("--recalculate" in sys.argv)
        res = load()
        print(table(res).to_string())
        findings(res, os.path.join(OUT, "findings.md"))
