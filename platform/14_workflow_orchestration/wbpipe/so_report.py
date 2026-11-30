"""The report of the surrogate optimisation (notebooks/mk_surrogate.ipynb): the surrogate models the objective and chooses the next simulation.

User, 24 Nov 2026: "rewrite the mk_surrogate ipynb, I want only the optimizer surrogate, not the simulation surrogate, clean it, show the
mathematics, the objective and how it is set up". The method and the runs are in wbpipe.surrogate_opt; this module draws the figure and the
tables from its results (runs/surrogate/surrogate_opt/). Figures in LaTeX (wbpipe.fw_figures style), PDF and PNG in
runs/surrogate/surrogate_opt/report/.

    ctx = load()
    run(fig_loop, ctx)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import fw_figures as ff
from . import surrogate_opt as so
from .timing import hms

REPORT = so.OUT / "report"
SYMBOL = dict(a=r"$a$", b=r"$b$", gamma=r"$\gamma$", h=r"$h$", e_x=r"$e_x$", e_y=r"$e_y$")          # figures (LaTeX)
HTML_SYMBOL = dict(a="a", b="b", gamma="γ", h="h", e_x="e<sub>x</sub>", e_y="e<sub>y</sub>", n_L="n<sub>L</sub>", n_E="n<sub>E</sub>",
                   A_f="A<sub>f</sub>", s_W="s<sub>W</sub>", s_F="s<sub>F</sub>", h_e="h<sub>e</sub>", h_t="h<sub>t</sub>")    # tables (HTML)
MEANING = dict(a="base-cell dimension along x", b="base-cell dimension along y (span direction)", gamma="fold angle",
               h="plate thickness", e_x="half-width of the bottom-flange strip (tension zone at mid-span)",
               e_y="half-width of the central strip (load band of the test)", n_L="textile layers",
               n_E="extra layers in the strip", A_f="warp roving area / area of the 3200 tex roving", s_W="roving spacing in the webs",
               s_F="roving spacing in the bottom flange", h_e="thickening of the strip", h_t="thickening of the steep facets")
INPUTS = ("a", "b", "gamma", "h", "e_x", "e_y")


def _save(fig, name: str) -> Path:
    return ff._save(fig, name, REPORT)


def run(fn, ctx, width: int = 980):
    """One figure or table: compute it, show it, print its run time."""
    from IPython.display import Image, display
    t0 = time.time()
    out = fn(ctx)
    if isinstance(out, Path):
        display(Image(filename=str(out), width=width))
    print(f"run time {hms(time.time() - t0)}")


def load(recalculate: bool = False) -> dict:
    """The results of wbpipe.surrogate_opt from disk. recalculate=True runs the M-k test bench again (about 6 min); the FE run is not
    repeated here (python -m wbpipe.surrogate_opt fe, about 16 min)."""
    if recalculate or not (so.OUT / "bench.csv").exists():
        so.mk_optimum(recalculate=recalculate)
        so.bench(recalculate=recalculate)
    fe_files = sorted(so.OUT.glob("fe_trial_*.csv"))
    ctx = dict(opt=json.loads((so.OUT / "mk_optimum.json").read_text()), bench=pd.read_csv(so.OUT / "bench.csv"),
               fe=pd.read_csv(fe_files[-1]) if fe_files else None)
    at = so.OUT / "fe_at_mk_optimum.json"
    ctx["fe_at_mk"] = json.loads(at.read_text()) if at.exists() else None
    ff._keep_minus()
    return ctx


# ------------------------------------------------------------------------------------------------------------- tables
def setup_table(ctx):
    """The design variables with their bounds, and the fixed quantities of the module."""
    from IPython.display import HTML, display
    from .doe_geo import FIXED_1L, VARIABLES_1L
    rows = []
    for v in VARIABLES_1L:
        rows.append((HTML_SYMBOL[v.name], MEANING[v.name], f"{v.lo:g} – {v.hi:g}", v.unit, "design variable"))
    for k in ("n_L", "n_E", "A_f", "s_W", "s_F", "h_e", "h_t"):
        unit = "mm" if k in ("s_W", "s_F", "h_e", "h_t") else "–"
        rows.append((HTML_SYMBOL[k], MEANING[k], f"{FIXED_1L[k]:g}", unit, "fixed, as WB2.0"))
    html = ["<table style='border-collapse:collapse;font-size:14px'><tr>"]
    for h in ("symbol", "meaning", "bounds / value", "unit", "role"):
        html.append(f"<th style='padding:3px 10px;text-align:left'>{h}</th>")
    html.append("</tr>")
    for r in rows:
        html.append("<tr>" + "".join(f"<td style='padding:3px 10px;text-align:left'>{c}</td>" for c in r) + "</tr>")
    html.append("</table>")
    display(HTML("".join(html)))


def bench_table(ctx):
    """M-k test bench: per method and setting, the share of the optimum reached after 15, 20, 30 and 60 simulations (median of the
    trials) and the simulations needed to come within 1 % (median, and in how many trials)."""
    from IPython.display import HTML, display
    b = ctx["bench"]
    opt = ctx["opt"]["F_per_V"]
    rows = []
    for (method, ns, nt), g in b.groupby(["method", "n_seed", "n_total"]):
        piv = g.pivot_table(index="step", columns="trial", values="best_F_per_V") / opt
        row = {"method": method, "seeds": "–" if method != "surrogate opt." else int(ns), "simulations": int(nt)}
        for n in (15, 20, 30, 60):
            row[f"after {n}"] = f"{100 * piv.iloc[n - 1].median():.0f} %" if n <= len(piv) and method == "surrogate opt." else ""
        if method != "surrogate opt.":
            row[f"after {int(nt)}"] = f"{100 * piv.iloc[-1].median():.0f} %"
        hit = (piv >= 0.99)
        reached = hit.any()
        first = hit.idxmax() + 1
        row["to within 1 %"] = f"{int(first[reached].median())} ({int(reached.sum())} of {len(reached)} trials)" if reached.any() else "never"
        rows.append(row)
    t = pd.DataFrame(rows)
    order = {"surrogate opt.": 0, "fixed DoE + GP": 1}
    t = t.sort_values(by=["method", "simulations", "seeds"], key=lambda c: c.map(order) if c.name == "method" else c.astype(str))
    t["method"] = t["method"].replace({"surrogate opt.": "surrogate optimisation", "fixed DoE + GP": "fixed DoE + GP (no loop)"})
    display(HTML(t.to_html(index=False)))
    print(f"share of the M-k optimum F_cr/V = {opt:.4f} kN/l reached (median of {b['trial'].nunique()} trials)")


def designs_table(ctx):
    """The best FE designs of the loop, the M-k optimum and its FE value: inputs, F_cr, V, F_cr / V."""
    from IPython.display import HTML, display
    rows = []
    fe = ctx["fe"]
    if fe is not None:
        top = fe[fe["ok"]].sort_values("F_per_V", ascending=False).head(5)
        for k, (_, r) in enumerate(top.iterrows()):
            rows.append(dict(design=f"FE loop, rank {k + 1} (simulation {int(r['step']) + 1})", **{HTML_SYMBOL[i]: r[i] for i in INPUTS},
                             F_cr=r["F_cr_kN"], V=r["V_l"], F_per_V=r["F_per_V"]))
    o = ctx["opt"]
    if ctx["fe_at_mk"] is not None:
        a = ctx["fe_at_mk"]
        rows.append(dict(design="M-k optimum, solved with the FE", **{HTML_SYMBOL[i]: o["design"][i] for i in INPUTS},
                         F_cr=a["F_cr_kN"], V=a["V_l"], F_per_V=a["F_per_V"]))
    rows.append(dict(design="M-k optimum, M-k value", **{HTML_SYMBOL[i]: o["design"][i] for i in INPUTS}, F_cr=np.nan, V=np.nan,
                     F_per_V=o["F_per_V"]))
    t = pd.DataFrame(rows)
    fmt = {HTML_SYMBOL["gamma"]: "{:.3f}", "F_cr": "{:.3f}", "V": "{:.2f}", "F_per_V": "{:.4f}"}
    for c in t.columns[1:]:
        f = fmt.get(c, "{:.1f}")
        t[c] = t[c].map(lambda v: "" if pd.isna(v) else f.format(v))
    t = t.rename(columns={"F_cr": "F<sub>cr</sub> [kN]", "V": "V [l]", "F_per_V": "F<sub>cr</sub>/V [kN/l]"})
    display(HTML(t.to_html(index=False, escape=False)))
    print("lengths in mm, gamma in rad; FE = linear elastic, no self-weight")


# ------------------------------------------------------------------------------------------------------------- figure
def fig_loop(ctx) -> Path:
    """(a) M-k test bench: best F_cr / V over the optimum against the simulations, median and quartiles of the trials, and the fixed DoE +
    GP; (b) the simulated points of one M-k trial and of the FE run in the (h, e_x) plane; (c) FE run: F_cr / V of every simulation and
    the best so far, the FE value at the M-k optimum."""
    b = ctx["bench"]
    opt = ctx["opt"]
    fe = ctx["fe"]
    with plt.rc_context(ff.STYLE):
        fig, ax = plt.subplots(1, 3, figsize=(13.8, 4.4))
        a = ax[0]
        styles = {(10, 60): (ff.RED, "-", "10 seeds"), (30, 60): (ff.BLUE, "--", "30 seeds")}
        for (ns, nt), (colour, ls, lab) in styles.items():
            g = b[(b["method"] == "surrogate opt.") & (b["n_seed"] == ns) & (b["n_total"] == nt)]
            piv = g.pivot_table(index="step", columns="trial", values="best_F_per_V") / opt["F_per_V"]
            n = piv.index.to_numpy() + 1
            a.fill_between(n, piv.quantile(0.25, axis=1), piv.quantile(0.75, axis=1), color=colour, alpha=0.15, lw=0)
            a.plot(n, piv.median(axis=1), color=colour, ls=ls, lw=1.5, label=f"surrogate optimisation, {lab}")
        base = b[b["method"] == "fixed DoE + GP"].groupby(["n_total", "trial"])["best_F_per_V"].last().reset_index()
        for nt, g in base.groupby("n_total"):
            r = g["best_F_per_V"] / opt["F_per_V"]
            a.errorbar([nt], [r.median()], yerr=[[r.median() - r.quantile(0.25)], [r.quantile(0.75) - r.median()]], fmt="o",
                       color=ff.MUTED, ms=6, capsize=3, label="fixed DoE + GP" if nt == 30 else None)
        a.axhline(1.0, color=ff.INK, lw=0.8)
        a.set_ylim(0.4, 1.05)
        a.set_xlim(1, 61)
        a.set_xlabel("simulations")
        a.set_ylabel(r"best $F_{cr}/V$ found / optimum")
        a.legend(loc="lower right", fontsize=8.5)
        g = b[(b["method"] == "surrogate opt.") & (b["n_seed"] == 10) & (b["n_total"] == 60)]
        piv = g.pivot_table(index="step", columns="trial", values="best_F_per_V") / opt["F_per_V"]
        steps = (piv >= 0.99).idxmax() + 1
        gap = 100 * (1 - base[base["n_total"] == 60]["best_F_per_V"].median() / opt["F_per_V"])
        a.set_title(rf"(a) M-k: within 1\,\% after {int(steps.median())} simulations; fixed DoE {gap:.0f}\,\% short at 60", fontsize=9.5)

        a = ax[1]
        t = b[(b["method"] == "surrogate opt.") & (b["n_seed"] == 10) & (b["n_total"] == 30) & (b["trial"] == 0)]
        a.scatter(t["h"], t["e_x"], s=22, facecolor="white", edgecolor=ff.MUTED, label="M-k loop (one trial)")
        a.scatter([opt["design"]["h"]], [opt["design"]["e_x"]], marker="*", s=220, color=ff.MUTED, zorder=5, label="M-k optimum")
        title = r"(b) M-k goes to the corner"
        if fe is not None:
            f = fe[fe["ok"]]
            sc = a.scatter(f["h"], f["e_x"], s=30, c=f["step"] + 1, cmap="viridis", label="FE loop, by simulation", zorder=4)
            cb = fig.colorbar(sc, ax=a, pad=0.02)
            cb.set_label("FE simulation")
            r = f.loc[f["F_per_V"].idxmax()]
            a.scatter([r["h"]], [r["e_x"]], marker="*", s=220, color=ff.RED, zorder=6, label="FE best")
            title += rf"; the FE optimum is inside: $h$ {r['h']:.0f}, $e_x$ {r['e_x']:.0f} mm"
        a.set_xlabel(r"$h$ [mm]")
        a.set_ylabel(r"$e_x$ [mm]")
        a.set_xlim(13, 52)
        a.set_ylim(-2, 52)
        a.legend(loc="lower right", fontsize=8)
        a.set_title(title, fontsize=9.5)

        a = ax[2]
        if fe is not None:
            n = fe["step"].to_numpy() + 1
            s = (fe["phase"] == "seed").to_numpy()
            a.scatter(n[s], fe["F_per_V"][s], s=30, facecolor="white", edgecolor=ff.MUTED, label="seeds")
            a.scatter(n[~s], fe["F_per_V"][~s], s=30, color=ff.BLUE, label="searched points")
            a.step(n, fe["F_per_V"].ffill().cummax(), where="post", color=ff.RED, lw=1.4, label="best so far")
            fails = fe[~fe["ok"]]
            if len(fails):
                a.scatter(fails["step"] + 1, np.zeros(len(fails)), marker="x", color=ff.INK, label="not built")
            if ctx["fe_at_mk"] is not None:
                v = ctx["fe_at_mk"]["F_per_V"]
                a.axhline(v, color=ff.INK, lw=0.9, ls=":", label=rf"FE at the M-k optimum ({v:.3f})")
            i = int(fe["F_per_V"].idxmax())
            r = fe.loc[i]
            a.set_title(rf"(c) FE: best {r['F_per_V']:.3f} kN/l at simulation {i + 1}, seeds best {fe[fe['phase'] == 'seed']['F_per_V'].max():.3f}",
                        fontsize=9.5)
            a.set_ylim(-0.01, 0.30)
            a.legend(loc="upper left", fontsize=8, ncol=2)
        a.set_xlabel("simulations")
        a.set_ylabel(r"$F_{cr}/V$ [kN/l], FE")
        fig.tight_layout(w_pad=1.5)
        return _save(fig, "fig1_loop")


# ============================================================================================================= M-k only: full vs surrogate
# User, 24 Nov 2026: "forget the FE, focus only on the M-K, you have the full run of the M-K optimization workflow, then run the surrogate
# and compare". Full = differential evolution directly on M-k (surrogate_opt.mk_full) and the dense reference (surrogate_opt.mk_optimum);
# surrogate = the loop of Ha and Carstensen on M-k (surrogate_opt.bench). The FE functions above (fig_loop, designs_table) stay unused.
S_PER_EVAL = 0.41                    # s per M-k evaluation (module built + M-k), measured on the Mac M1 Pro, one core


def load_mk(recalculate: bool = False) -> dict:
    """The M-k results: reference optimum, full optimisation, surrogate loop and fixed DoE (from disk; recalculate=True runs them again,
    about 25 min)."""
    if recalculate or not (so.OUT / "mk_full.csv").exists():
        so.mk_full(recalculate=recalculate)
    if recalculate or not (so.OUT / "bench.csv").exists():
        so.bench(recalculate=recalculate)
    if recalculate or not (so.OUT / "curve_study.csv").exists():
        so.curve_study(recalculate=recalculate)
    ff._keep_minus()
    return dict(opt=json.loads((so.OUT / "mk_optimum.json").read_text()), full=pd.read_csv(so.OUT / "mk_full.csv"),
                bench=pd.read_csv(so.OUT / "bench.csv"), curve=pd.read_csv(so.OUT / "curve_study.csv"))


def _loop_curves(b: pd.DataFrame, opt: float, method: str, ns: int, nt: int) -> pd.DataFrame:
    g = b[(b["method"] == method) & (b["n_seed"] == ns) & (b["n_total"] == nt)]
    return g.pivot_table(index="step", columns="trial", values="best_F_per_V") / opt


def _first_within(curve: pd.Series, x: np.ndarray, level: float = 0.99) -> float:
    """The first x at which the curve reaches level; NaN if never."""
    hit = np.flatnonzero(curve.to_numpy() >= level)
    return float(x[hit[0]]) if len(hit) else np.nan


def compare_rows(ctx) -> pd.DataFrame:
    """One row per workflow: runs, M-k evaluations and time to come within 1 % of the optimum (median over the runs), best F_cr / V at the
    end (median), and its share of the optimum."""
    opt = ctx["opt"]["F_per_V"]
    rows = []
    full = ctx["full"]
    ev, tm, end = [], [], []
    for seed, g in full.groupby("seed"):
        g = g.sort_values("evaluations")
        r = g["best_F_per_V"] / opt
        ev.append(_first_within(r, g["evaluations"].to_numpy()))
        tm.append(_first_within(r, g["seconds"].to_numpy()))
        end.append(g["best_F_per_V"].iloc[-1])
    rows.append(dict(workflow="full: differential evolution on M-k", runs=full["seed"].nunique(),
                     evals_1pct=np.nanmedian(ev), time_1pct=np.nanmedian(tm), evals_total=int(full.groupby("seed")["evaluations"].max().median()),
                     best=float(np.median(end)), parallel="8 cores"))
    o = ctx["opt"]
    rows.append(dict(workflow="full: 4000 Halton points + Nelder-Mead (reference)", runs=1, evals_1pct=np.nan, time_1pct=np.nan,
                     evals_total=o["n_points"] + 1200, best=o["F_per_V"], parallel="8 cores"))
    b = ctx["bench"]
    for ns, nt in ((10, 30), (10, 60), (30, 60)):
        piv = _loop_curves(b, opt, "surrogate opt.", ns, nt)
        secs = b[(b["method"] == "surrogate opt.") & (b["n_seed"] == ns) & (b["n_total"] == nt)].pivot_table(index="step", columns="trial",
                                                                                                         values="seconds")
        n = piv.index.to_numpy() + 1
        ev = [_first_within(piv[c], n) for c in piv.columns]
        tm = [_first_within(piv[c], secs[c].to_numpy()) for c in piv.columns]
        rows.append(dict(workflow=f"surrogate: {ns} seeds, {nt} simulations", runs=piv.shape[1], evals_1pct=np.nanmedian(ev),
                         time_1pct=np.nanmedian(tm), evals_total=nt, best=float(np.median(piv.iloc[-1] * opt)), parallel="1 core"))
    for nt in (30, 60):
        piv = _loop_curves(b, opt, "fixed DoE + GP", nt - 1, nt)
        rows.append(dict(workflow=f"fixed DoE + GP, {nt} simulations", runs=piv.shape[1], evals_1pct=np.nan, time_1pct=np.nan,
                         evals_total=nt, best=float(np.median(piv.iloc[-1] * opt)), parallel="1 core"))
    t = pd.DataFrame(rows)
    t["share"] = t["best"] / opt
    return t


def compare_table(ctx):
    from IPython.display import HTML, display
    t = compare_rows(ctx)
    out = pd.DataFrame({
        "workflow": t["workflow"],
        "runs": t["runs"],
        "M-k evaluations to within 1 %": t["evals_1pct"].map(lambda v: "–" if pd.isna(v) else f"{v:.0f}"),
        "time to within 1 %": t["time_1pct"].map(lambda v: "–" if pd.isna(v) else hms(v)),
        "M-k evaluations in total": t["evals_total"].map(lambda v: f"{v:.0f}"),
        "best F<sub>cr</sub>/V [kN/l]": t["best"].map(lambda v: f"{v:.4f}"),
        "share of the optimum": t["share"].map(lambda v: f"{100 * v:.1f} %"),
        "cores": t["parallel"]})
    display(HTML(out.to_html(index=False, escape=False)))
    print(f"medians over the runs; the optimum F_cr/V = {ctx['opt']['F_per_V']:.4f} kN/l; one M-k evaluation {S_PER_EVAL} s on one core")


def designs_mk_table(ctx):
    """The design of the optimum, the final design of every full run, and the best design of the surrogate loop (median and range over
    its 20 trials, 10 seeds and 30 simulations)."""
    from IPython.display import HTML, display
    o = ctx["opt"]
    rows = [dict(design="optimum (reference)", **{HTML_SYMBOL[i]: f"{o['design'][i]:g}" for i in INPUTS}, F=f"{o['F_per_V']:.4f}")]
    full = ctx["full"]
    for seed, g in full.groupby("seed"):
        r = g.sort_values("evaluations").iloc[-1]
        rows.append(dict(design=f"full, seed {seed} ({int(r['evaluations'])} evaluations)",
                         **{HTML_SYMBOL[i]: f"{r[i]:.3g}" if i == "gamma" else f"{r[i]:.1f}" for i in INPUTS}, F=f"{r['best_F_per_V']:.4f}"))
    b = ctx["bench"]
    g = b[(b["method"] == "surrogate opt.") & (b["n_seed"] == 10) & (b["n_total"] == 30) & b["ok"]]
    best = g.loc[g.groupby("trial")["F_per_V"].idxmax()]
    cells = {}
    for i in INPUTS:
        f = "{:.3f}" if i == "gamma" else "{:.1f}"
        cells[HTML_SYMBOL[i]] = f"{f.format(best[i].median())} ({f.format(best[i].min())}–{f.format(best[i].max())})"
    rows.append(dict(design="surrogate, 20 trials: median (range)", **cells,
                     F=f"{best['F_per_V'].median():.4f} ({best['F_per_V'].min():.4f}–{best['F_per_V'].max():.4f})"))
    t = pd.DataFrame(rows).rename(columns={"F": "F<sub>cr</sub>/V [kN/l]"})
    display(HTML(t.to_html(index=False, escape=False)))
    print("lengths in mm, gamma in rad; bounds a 100-160, b 280-380, gamma 0.48-0.60, h 15-50, e_x 0-50, e_y 5-50")


def fig_compare(ctx) -> Path:
    """(a) best F_cr / V over the optimum against the M-k evaluations (log): the full runs, the surrogate loop (median and quartiles of
    20 trials), the fixed DoE + GP; (b) the designs found, every variable scaled to its bounds: optimum, full runs, surrogate trials."""
    opt = ctx["opt"]
    full = ctx["full"]
    b = ctx["bench"]
    from .doe_geo import VARIABLES_1L
    with plt.rc_context(ff.STYLE):
        fig, ax = plt.subplots(1, 2, figsize=(13.0, 4.5), gridspec_kw=dict(width_ratios=[1.25, 1.0]))
        a = ax[0]
        for k, (seed, g) in enumerate(full.groupby("seed")):
            g = g.sort_values("evaluations")
            a.step(g["evaluations"], g["best_F_per_V"] / opt["F_per_V"], where="post", color=ff.BLUE, lw=1.0, alpha=0.8,
                   label="full optimisation (differential evolution), 5 runs" if k == 0 else None)
        for (ns, nt), (colour, ls, lab) in {(10, 60): (ff.RED, "-", "10 seeds"), (30, 60): (ORANGE_SO, "--", "30 seeds")}.items():
            piv = _loop_curves(b, opt["F_per_V"], "surrogate opt.", ns, nt)
            n = piv.index.to_numpy() + 1
            a.fill_between(n, piv.quantile(0.25, axis=1), piv.quantile(0.75, axis=1), color=colour, alpha=0.15, lw=0)
            a.plot(n, piv.median(axis=1), color=colour, ls=ls, lw=1.6, label=f"surrogate optimisation, {lab} (20 trials)")
        for nt in (30, 60):
            r = _loop_curves(b, opt["F_per_V"], "fixed DoE + GP", nt - 1, nt).iloc[-1]
            a.errorbar([nt], [r.median()], yerr=[[r.median() - r.quantile(0.25)], [r.quantile(0.75) - r.median()]], fmt="o",
                       color=ff.MUTED, ms=6, capsize=3, label="fixed DoE + GP (20 trials)" if nt == 30 else None)
        a.axhline(1.0, color=ff.INK, lw=0.8)
        a.axhline(0.99, color=ff.INK, lw=0.6, ls=":")
        a.set_xscale("log")
        a.set_xlim(1, 5000)
        a.set_ylim(0.4, 1.03)
        a.set_xlabel("M-k evaluations")
        a.set_ylabel(r"best $F_{cr}/V$ found / optimum")
        a.legend(loc="lower right", fontsize=8.5)
        t = compare_rows(ctx)
        e_full = t.loc[0, "evals_1pct"]
        e_sur = t.loc[2, "evals_1pct"]
        a.set_title(rf"(a) within 1\,\%: {e_sur:.0f} evaluations with the surrogate, {e_full:.0f} without ({e_full / e_sur:.0f}$\times$)",
                    fontsize=9.5)
        a = ax[1]
        names = [v.name for v in VARIABLES_1L]
        x = np.arange(len(names))
        g = b[(b["method"] == "surrogate opt.") & (b["n_seed"] == 10) & (b["n_total"] == 30) & b["ok"]]
        best = g.loc[g.groupby("trial")["F_per_V"].idxmax()]
        rng = np.random.default_rng(1)
        for j, nm in enumerate(names):
            a.scatter(j + 0.12 + rng.uniform(-0.05, 0.05, len(best)), best[f"u_{nm}"], s=14, color=ff.RED, lw=0, alpha=0.7,
                      label="surrogate, best of each trial (30 simulations)" if j == 0 else None)
            ends = full.sort_values("evaluations").groupby("seed").tail(1)
            a.scatter(j - 0.12 + rng.uniform(-0.05, 0.05, len(ends)), ends[f"u_{nm}"], s=22, facecolor="white", edgecolor=ff.BLUE,
                      label="full optimisation, end of each run" if j == 0 else None)
            a.scatter([j], [opt["u"][j]], marker="_", s=500, color=ff.INK, lw=2, label="optimum (reference)" if j == 0 else None)
        labels = []
        for v in VARIABLES_1L:
            labels.append(f"{SYMBOL[v.name]}\n{v.lo:g}--{v.hi:g}")
        a.set_xticks(x)
        a.set_xticklabels(labels, fontsize=9)
        a.set_ylabel("design variable, scaled to its bounds")
        a.set_ylim(-0.05, 1.05)
        a.legend(loc="center right", fontsize=8)
        a.set_title(r"(b) both find the same design: every variable at a bound", fontsize=9.5)
        fig.tight_layout(w_pad=2.0)
        return _save(fig, "fig1_compare")


ORANGE_SO = "#e08a2c"


# ------------------------------------------------------------------------------------------------------------- the predicted curve
# User, 24 Nov 2026: "we need to predict the curve Fcr and wcr and Fmax and wmax", then chose "one surrogate per value": the loop (objective
# F_cr / V) and the fixed DoE fit one cubic RBF per curve value on the same simulations (surrogate_opt.curve_study).
CURVE_SYM = dict(F_cr_kN=r"$F_{cr}$", w_cr_mm=r"$w_{cr}$", F_max_kN=r"$F_{max}$", w_max_mm=r"$w_{max}$")


def _true_curve(u) -> dict:
    from . import mk_features as mf
    row = so.design_of(np.asarray(u, float))
    x = {n: float(row[n]) for n in mf.INPUTS}
    x["volume_l"] = float(row["volume_l"])
    return mf.mk_curve(x)


def curve_error_table(ctx):
    """Median |relative error| of each predicted curve value, per method and test set (over the 20 trials and the test designs)."""
    from IPython.display import HTML, display
    c = ctx["curve"]
    c = c.assign(abs_err=100 * c["rel_err"].abs())
    t = c[c["test"].isin(("near", "global", "WB2.0"))].groupby(["test", "method", "output"])["abs_err"].median().unstack("output")
    t = t[list(so.CURVE)].rename(columns={"F_cr_kN": "F<sub>cr</sub>", "w_cr_mm": "w<sub>cr</sub>", "F_max_kN": "F<sub>max</sub>",
                                          "w_max_mm": "w<sub>max</sub>"})
    t = t.reindex(["near", "global", "WB2.0"], level=0)
    t.index = t.index.set_names(["test designs", "30 simulations placed by"])
    display(HTML(t.round(1).astype(str).add(" %").to_html(escape=False)))
    print("median |relative error| of the predicted value against the M-k value, over 20 trials and the test designs "
          "(near: 100 designs within +-10 % of every range around the optimum; global: 200 Halton designs over the box)")


def fig_curve(ctx) -> Path:
    """(a) median |relative error| of F_cr, w_cr, F_max, w_max for the loop and the fixed DoE, near the optimum and over the box;
    (b) the M-k curve at the optimum with the key points predicted by each of the 20 trials of both methods; (c) the same at WB2.0."""
    c = ctx["curve"]
    opt = ctx["opt"]
    colours = {"surrogate loop": ff.RED, "fixed DoE": ff.MUTED}
    with plt.rc_context(ff.STYLE):
        fig, ax = plt.subplots(1, 3, figsize=(13.8, 4.4))
        a = ax[0]
        x = np.arange(len(so.CURVE))
        width = 0.2
        bars = (("surrogate loop", "near", "-", ff.RED, None), ("fixed DoE", "near", "-", ff.MUTED, None),
                ("surrogate loop", "global", "", "white", ff.RED), ("fixed DoE", "global", "", "white", ff.MUTED))
        for k, (method, test, _, face, edge) in enumerate(bars):
            s = c[(c["method"] == method) & (c["test"] == test)]
            e = [100 * s[s["output"] == o]["rel_err"].abs().median() for o in so.CURVE]
            label = f"{'loop' if method == 'surrogate loop' else 'fixed DoE'}, {'near the optimum' if test == 'near' else 'whole box'}"
            if edge is None:
                a.bar(x + (k - 1.5) * width, e, width, color=face, label=label)
            else:
                a.bar(x + (k - 1.5) * width, e, width, facecolor=face, edgecolor=edge, hatch="////", lw=0.8, label=label)
        a.set_xticks(x)
        a.set_xticklabels([CURVE_SYM[o] for o in so.CURVE])
        a.set_yscale("log")
        a.set_ylabel(r"median $|$error$|$ of the prediction [\%]")
        a.legend(loc="upper left", fontsize=8)
        near_loop = 100 * c[(c["method"] == "surrogate loop") & (c["test"] == "near")].groupby("output")["rel_err"].apply(lambda e: e.abs().median()).max()
        near_doe = 100 * c[(c["method"] == "fixed DoE") & (c["test"] == "near")].groupby("output")["rel_err"].apply(lambda e: e.abs().median()).max()
        a.set_title(rf"(a) 30 simulations: near the optimum {near_loop:.1f}\,\% (loop) vs {near_doe:.1f}\,\% (DoE) at most", fontsize=9.5)
        test = pd.read_csv(so.TEST_SETS_CSV)
        for k, (label, panel) in enumerate((("optimum", ax[1]), ("WB2.0", ax[2]))):
            a = panel
            i = int(np.flatnonzero(test["set"] == label)[0])
            u = test.loc[i, [f"u_{n}" for n in INPUTS]].to_numpy(float)
            tc = _true_curve(u)
            a.plot(tc["w"], tc["F"], color=ff.INK, lw=1.4, label="M-k curve")
            a.plot([tc["w_cr_mm"], tc["w_max_mm"]], [tc["F_cr_kN"], tc["F_max_kN"]], "o", color=ff.INK, ms=6, mfc="white", zorder=5,
                   label=r"M-k $(w_{cr}, F_{cr})$, $(w_{max}, F_{max})$")
            for method, colour in colours.items():
                s = c[(c["method"] == method) & (c["design"] == i)]
                p = s.pivot_table(index="trial", columns="output", values="pred")
                a.scatter(p["w_cr_mm"], p["F_cr_kN"], s=12, color=colour, alpha=0.7, lw=0, zorder=4)
                a.scatter(p["w_max_mm"], p["F_max_kN"], s=12, color=colour, alpha=0.7, lw=0, zorder=4,
                          label=f"predicted, {method} (20 trials)")
            a.set_xlabel(r"mid-span deflection $w$ [mm]")
            a.set_ylabel(r"force $F$ [kN]")
            a.set_xlim(0, None)
            a.set_ylim(0, None)
            a.legend(loc="lower right", fontsize=8)
            name = "the M-k optimum" if label == "optimum" else "WB2.0"
            a.set_title(rf"({'bc'[k]}) {name}: $F_{{max}}$ {tc['F_max_kN']:.1f} kN at {tc['w_max_mm']:.2f} mm, "
                        rf"$F_{{cr}}$ {tc['F_cr_kN']:.2f} kN", fontsize=9.5)
            ins = a.inset_axes([0.07, 0.55, 0.38, 0.38])
            ins.plot(tc["w"], tc["F"], color=ff.INK, lw=1.0)
            ins.plot([tc["w_cr_mm"]], [tc["F_cr_kN"]], "o", color=ff.INK, ms=4, mfc="white")
            for method, colour in colours.items():
                s = c[(c["method"] == method) & (c["design"] == i)]
                p = s.pivot_table(index="trial", columns="output", values="pred")
                ins.scatter(p["w_cr_mm"], p["F_cr_kN"], s=8, color=colour, alpha=0.7, lw=0)
            ins.set_xlim(0, 2.5 * tc["w_cr_mm"])
            ins.set_ylim(0, 1.6 * tc["F_cr_kN"])
            ins.tick_params(labelsize=7)
            ins.set_title("cracking point", fontsize=7.5)
        fig.tight_layout(w_pad=1.5)
        return _save(fig, "fig2_curve")
