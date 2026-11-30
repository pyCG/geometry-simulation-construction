"""The report of the MDO on M-k (notebooks/mk_surrogate.ipynb): the MDO's NSGA-II run directly on M-k against ParEGO, the surrogate of
the objective that chooses the next M-k run (wbpipe.mdo_mk). Figures in LaTeX (wbpipe.fw_figures style), PDF and PNG in
runs/surrogate/surrogate_opt/mdo/report/.

    ctx = load()
    run(fig_mdo, ctx)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import fw_figures as ff
from . import mdo_mk as mm
from .timing import hms

REPORT = mm.OUT / "report"
HTML_SYMBOL = dict(a="a", b="b", gamma="γ", h="h", e_x="e<sub>x</sub>", e_y="e<sub>y</sub>")


def _save(fig, name: str) -> Path:
    return ff._save(fig, name, REPORT)


def run(fn, ctx, width: int = 980):
    from IPython.display import Image, display
    t0 = time.time()
    out = fn(ctx)
    if isinstance(out, Path):
        display(Image(filename=str(out), width=width))
    print(f"run time {hms(time.time() - t0)}")


def load(recalculate: bool = False) -> dict:
    """Every M-k run of both methods and the hypervolume table (recalculate=True runs them again, about 20 min)."""
    runs = mm.run_all(recalculate=recalculate)
    hv = mm.hv_table(runs)
    setup = json.loads((mm.so.OUT / "mdo_setup.json").read_text()) if (mm.so.OUT / "mdo_setup.json").exists() else None
    ff._keep_minus()
    return dict(runs=runs, hv=hv, wb20=setup["WB20"] if setup else None)


def front_of(t: pd.DataFrame) -> pd.DataFrame:
    """The non-dominated successful runs of t, sorted by GWP."""
    ok = t[t["ok"]].drop_duplicates(subset=list(mm.NAMES))
    F = ok[list(mm.OBJ)].to_numpy(float)
    return ok[mm.nondominated(F)].sort_values("gwp")


def reference_hv(ctx) -> float:
    """The hypervolume of the MDO's NSGA-II on M-k after all its runs (median of its seeds): 100 % in the comparison."""
    hv = ctx["hv"]
    s = hv[hv["method"] == "NSGA-II on M-k"]
    last = s.loc[s.groupby("trial")["runs"].idxmax()]
    return float(last["hv"].median())


def runs_to(ctx, share: float) -> pd.DataFrame:
    """M-k runs each trial needs to reach share of the reference hypervolume (from the full curves, every run)."""
    runs = ctx["runs"]
    ok = runs[runs["ok"]]
    lo = ok[list(mm.OBJ)].min().to_numpy(float)
    hi = ok[list(mm.OBJ)].max().to_numpy(float)
    ref = reference_hv(ctx)
    rows = []
    for (method, trial), g in runs.groupby(["method", "trial"]):
        n_max = len(g)
        steps = list(range(10, 201, 5)) + list(range(240, n_max + 1, 60))
        steps = [n for n in steps if n <= n_max]
        curve = mm.hypervolume_curve(g, lo, hi, steps)
        hit = [n for n, v in zip(steps, curve) if v >= share * ref]
        rows.append(dict(method=method, trial=trial, runs=hit[0] if hit else np.nan, final=curve[-1] / ref))
    return pd.DataFrame(rows)


def compare_table(ctx):
    """Per method: trials, M-k runs to 95 % and 99 % of the reference hypervolume, hypervolume share after 100, 200 and all runs."""
    from IPython.display import HTML, display
    hv = ctx["hv"]
    ref = reference_hv(ctx)
    r95 = runs_to(ctx, 0.95)
    r99 = runs_to(ctx, 0.99)
    rows = []
    for method in ("ParEGO", "NSGA-II on M-k"):
        s = hv[hv["method"] == method]
        row = {"method": "ParEGO (surrogate of the objective)" if method == "ParEGO" else "MDO NSGA-II on M-k (full)",
               "trials": s["trial"].nunique()}
        for n in (100, 200):
            v = s[s["runs"] == n]["hv"]
            row[f"hypervolume after {n} runs"] = f"{100 * v.median() / ref:.1f} %" if len(v) else "–"
        last = s.loc[s.groupby("trial")["runs"].idxmax()]
        row["after all runs"] = f"{100 * last['hv'].median() / ref:.1f} % ({int(last['runs'].median())} runs)"
        for lab, t in (("95 %", r95), ("99 %", r99)):
            v = t[t["method"] == method]["runs"]
            row[f"M-k runs to {lab}"] = f"{v.median():.0f} ({int(v.notna().sum())} of {len(v)})" if v.notna().any() else "not reached"
        rows.append(row)
    display(HTML(pd.DataFrame(rows).to_html(index=False)))
    print(f"hypervolume in the normalised objective space (-M_R, GWP, cost), reference point 1.1; 100 % = the MDO's NSGA-II on M-k "
          f"after its 3600 runs (median of its seeds), {ref:.4f}; runs to a share: median over the trials (trials that reach it)")


def front_table(ctx, n: int = 8):
    """Designs along the ParEGO front (one trial, 200 runs), from light to strong, with the M-k curve values."""
    from IPython.display import HTML, display
    runs = ctx["runs"]
    t = runs[(runs["method"] == "ParEGO") & (runs["trial"] == 0)]
    f = front_of(t)
    pick = f.iloc[np.linspace(0, len(f) - 1, min(n, len(f))).round().astype(int)]
    out = pd.DataFrame({HTML_SYMBOL[k]: pick[k].map(lambda v, k=k: f"{v:.3f}" if k == "gamma" else f"{v:.1f}") for k in mm.NAMES})
    out["M<sub>R</sub> [kNm]"] = pick["M_R_kNm"].map(lambda v: f"{v:.2f}")
    out["GWP [kg]"] = pick["gwp"].map(lambda v: f"{v:.1f}")
    out["cost [EUR]"] = pick["cost"].map(lambda v: f"{v:.0f}")
    out["F<sub>cr</sub> [kN]"] = pick["F_cr_kN"].map(lambda v: f"{v:.2f}")
    out["w<sub>cr</sub> [mm]"] = pick["w_cr_mm"].map(lambda v: f"{v:.3f}")
    out["F<sub>max</sub> [kN]"] = pick["F_max_kN"].map(lambda v: f"{v:.1f}")
    out["w<sub>max</sub> [mm]"] = pick["w_max_mm"].map(lambda v: f"{v:.2f}")
    display(HTML(out.to_html(index=False, escape=False)))
    print(f"{len(f)} non-dominated designs in ParEGO trial 0 after 200 M-k runs; {len(pick)} shown from the lightest to the strongest; "
          "lengths in mm, gamma in rad; the curve values are those of the M-k run of each design")


def fig_mdo(ctx) -> Path:
    """(a) the fronts M_R against GWP: the MDO's NSGA-II on M-k (all seeds, 3600 runs each) and ParEGO (all trials, 200 runs each), WB2.0;
    (b) hypervolume share against the M-k runs (log): NSGA-II per seed, ParEGO median and quartiles."""
    runs = ctx["runs"]
    ref = reference_hv(ctx)
    hv = ctx["hv"]
    with plt.rc_context(ff.STYLE):
        fig, ax = plt.subplots(1, 2, figsize=(13.0, 4.6))
        a = ax[0]
        full = front_of(runs[runs["method"] == "NSGA-II on M-k"])
        par = runs[runs["method"] == "ParEGO"]
        p_all = front_of(par)
        a.scatter(par[par["ok"]]["gwp"], par[par["ok"]]["M_R_kNm"], s=4, color="#c9d6e6", lw=0, label="ParEGO runs (all trials)")
        a.plot(full["gwp"], full["M_R_kNm"], "-", color=ff.INK, lw=1.4, label="front, MDO NSGA-II on M-k (3 x 3600 runs)")
        for k, (trial, g) in enumerate(par.groupby("trial")):
            f = front_of(g)
            a.plot(f["gwp"], f["M_R_kNm"], ".", color=ff.RED, ms=3, alpha=0.6, label="front, ParEGO (10 x 200 runs)" if k == 0 else None)
        if ctx["wb20"]:
            a.scatter([ctx["wb20"]["gwp"]], [ctx["wb20"]["M_R_kNm"]], marker="*", s=160, color=ff.BLUE, zorder=5, label="WB2.0")
        a.set_xlabel(r"GWP [kg CO$_2$-eq]")
        a.set_ylabel(r"$M_R = F_{max} L / 4$ [kNm]")
        a.set_xlim(0, float(full["gwp"].max()) * 1.05)
        a.legend(loc="lower right", fontsize=8)
        a.set_title(r"(a) the fronts: maximise $M_R$, minimise GWP (and cost)", fontsize=9.5)
        a = ax[1]
        for k, (trial, g) in enumerate(hv[hv["method"] == "NSGA-II on M-k"].groupby("trial")):
            g = g.sort_values("runs")
            a.plot(g["runs"], g["hv"] / ref, "-o", color=ff.INK, ms=3, lw=1.0, label="MDO NSGA-II on M-k (3 seeds)" if k == 0 else None)
        s = hv[hv["method"] == "ParEGO"]
        piv = s.pivot_table(index="runs", columns="trial", values="hv") / ref
        n = piv.index.to_numpy()
        a.fill_between(n, piv.quantile(0.25, axis=1), piv.quantile(0.75, axis=1), color=ff.RED, alpha=0.15, lw=0)
        a.plot(n, piv.median(axis=1), "-s", color=ff.RED, ms=4, lw=1.5, label="ParEGO (10 trials)")
        a.axhline(1.0, color=ff.INK, lw=0.6, ls=":")
        a.set_xscale("log")
        a.set_xlabel("M-k runs")
        a.set_ylabel("hypervolume / NSGA-II after 3600 runs")
        a.legend(loc="lower right", fontsize=8.5)
        r95 = runs_to(ctx, 0.95)
        e_p = r95[r95["method"] == "ParEGO"]["runs"].median()
        e_n = r95[r95["method"] == "NSGA-II on M-k"]["runs"].median()
        a.set_title(rf"(b) 95\,\% of the hypervolume: ParEGO {e_p:.0f} M-k runs, NSGA-II {e_n:.0f}", fontsize=9.5)
        fig.tight_layout(w_pad=2.0)
        return _save(fig, "fig1_mdo")
