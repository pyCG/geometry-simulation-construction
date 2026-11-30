"""The report of the module surrogate up to first cracking (notebooks/fw_surrogate.ipynb): one function per figure, one call per cell.

User, 23 Nov 2026: "the curve should stop at Fcr, after that the module fails, cut all curves". The surrogate is
wbpipe.cr_surrogate (GPs on log k, log F_cr, log w_cr); the report of the earlier rupture-based surrogate is
wbpipe.fw_report_rupture. Every figure is set in LaTeX (the style of wbpipe.fw_figures), saved as PDF and PNG in
runs/surrogate/fe_elastic/report/ and shown from that PNG. Panel titles carry the finding with its numbers, computed here.

    ctx = load()                     # FE data, surrogate, metrics, optimisation (from disk; recalculate=True runs them again)
    run(fig_problem, ctx)            # Fig. 1 ... Fig. 9
"""
from __future__ import annotations

import json
import math
import pickle
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from . import cr_surrogate as cs
from . import fw_figures as ff
from . import fw_surrogate as fs
from .curve_gp import FEATURES
from .timing import hms

REPORT = fs.STAGE / "report"
Z90 = cs.Z90

SYMBOL = dict(a=r"$a$", b=r"$b$", gamma=r"$\gamma$", h=r"$h$", e_x=r"$e_x$", e_y=r"$e_y$", n_L=r"$n_L$", n_E=r"$n_E$", A_f=r"$A_f$",
              s_W=r"$s_W$", s_F=r"$s_F$", h_e=r"$h_e$", h_t=r"$h_t$")
UNIT = dict(a="mm", b="mm", gamma="rad", h="mm", e_x="mm", e_y="mm", n_L="", n_E="", A_f="", s_W="mm", s_F="mm", h_e="mm", h_t="mm")
DISCRETE = dict(n_L=[1, 2], n_E=[0, 1, 2, 3, 4, 5, 6], A_f=[1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
OUT = dict(k_kN_mm=r"$k$", F_cr_kN=r"$F_{cr}$", w_cr_mm=r"$w_{cr}$")
OUT_UNIT = dict(k_kN_mm="kN/mm", F_cr_kN="kN", w_cr_mm="mm")
WB20 = dict(a=120.0, b=330.0, gamma=0.524, h=15.0, e_x=40.0, e_y=20.0, n_L=1, n_E=0, A_f=1.0, s_W=12.7, s_F=12.7, h_e=0.0, h_t=0.0)
ORANGE = "#e08a2c"


def pct(x: float, digits: int = 1) -> str:
    """A percentage for a LaTeX text: 12.3\\,\\%."""
    return f"{x:.{digits}f}" + r"\,\%"


def _log_ticks(axis):
    """Log axis with plain numbers at 1, 2, 5 x 10^n and no labels on the minor ticks."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    axis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(NullFormatter())


def show(path: Path, width: int = 980):
    from IPython.display import Image, display
    display(Image(filename=str(path), width=width))


def run(fn, ctx, width: int = 980, **kwargs):
    """One figure of the report: compute it, show it and print its run time."""
    t0 = time.time()
    path = fn(ctx, **kwargs)
    show(path, width)
    print(f"run time {hms(time.time() - t0)}")


def _save(fig, name: str) -> Path:
    return ff._save(fig, name, REPORT)


# ------------------------------------------------------------------------------------------------------------- data
def load(recalculate: bool = False) -> dict:
    """Everything the report needs. recalculate=True writes the FE files, fits the GPs and runs the optimisation again (minutes);
    otherwise all comes from disk."""
    if recalculate or not any(fs.FW.glob("*_*.json")):
        fs.write_fw_files()
    if recalculate or not (cs.CR / "surrogate.pkl").exists():
        cs.fit()
    if recalculate or not (cs.CR / "bo.json").exists():
        cs.optimise()
    records = []
    for f in sorted(fs.FW.glob("*_*.json")):
        records.append(json.loads(f.read_text()))
    with open(cs.CR / "surrogate.pkl", "rb") as f:
        model = pickle.load(f)
    ctx = dict(df=cs.load(), model=model, records=records,
               metrics=json.loads((cs.CR / "metrics.json").read_text()), bo=json.loads((cs.CR / "bo.json").read_text()))
    ff._keep_minus()
    return ctx


def gp_band(model, name: str, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """GP value e^mu, 5 % and 95 % of one output at the rows, in the units of the data (the GP works on the log)."""
    mu, sd = model.mean_sd(rows, name)
    return np.exp(mu), np.exp(mu - Z90 * sd), np.exp(mu + Z90 * sd)


def _failure_cause(error: str) -> str:
    if "boundary faces lie on no facet" in error:
        return "module faces off the facets"
    if "pierces no opposite face" in error:
        return "bolt axis hits no face"
    if "bolt node" in error and "off facet" in error:
        return "bolt node off its facet"
    if "rigid-body" in error:
        return "supports leave a free motion"
    return "other error (" + error.split(":")[0] + ")"


def _reference(ctx) -> pd.Series:
    df = ctx["df"]
    return df[df["set"] == "reference"].iloc[0]


# ------------------------------------------------------------------------------------------------------------- key messages
def key_messages(ctx):
    """The opening table: question, answer with the numbers of the data, figure."""
    from IPython.display import HTML, display
    df, model, m, bo = ctx["df"], ctx["model"], ctx["metrics"], ctx["bo"]
    n_all = len(ctx["records"])
    n_ok = sum(1 for r in ctx["records"] if r["ok"])
    t = m["test"]
    v = m["validation"]
    nf = m["noise_floor"]
    lengths = model.gps["w_cr_mm"].kernel_.k1.k2.length_scale      # the cracking GP (F_cr = k w_cr)
    order = np.argsort(lengths)
    top = [model.features[i] for i in order[:3]]
    none = [model.features[i] for i in range(len(lengths)) if lengths[i] >= 49.9]
    gain = 100.0 * (bo["best_predicted"]["pred_F_cr_per_litre"] / bo["best_seen"]["F_cr_per_litre"] - 1.0)
    test = df[df["set"] == "test"]
    pred = gp_band(model, "F_cr_kN", test)[0]
    fe = test["F_cr_kN"].to_numpy(float)
    worst = 1.0
    for i in range(len(fe)):                                # the largest miss as a factor, too strong or too weak
        worst = max(worst, pred[i] / fe[i], fe[i] / pred[i])
    s = m["settings"]["w_cr_mm"]
    q = df[df["set"].isin(("screening", "noise"))]
    jump = 1.0                                              # the largest change of F_cr between the meshes of one noise design
    for _, g in q.groupby("seq"):
        if len(g) > 1 and (g["set"] == "noise").any():
            values = g["F_cr_kN"].to_numpy(float)
            jump = max(jump, values.max() / values.min())
    lc = cs.learning_curve()
    lc_mean = lc[lc["output"] == "F_cr_kN"].groupby("n")["MAPE"].mean()
    lc_n = int(lc_mean.index.max())
    lc_cr = (float(lc_mean.loc[100]), float(lc_mean.loc[lc_n]), learning_trend(lc, "F_cr_kN")[1])
    dom = domain_table(ctx)
    dom_bo = float(dom.loc[dom["group"] == "BO designs", "r"].median())
    dom_te = float(dom.loc[dom["group"] == "test", "r"].median())
    known = dom[dom["group"] != "BO designs"]
    dom_corr = float(np.corrcoef(known["r"], known["err"])[0, 1])
    tune = tuning_best(cs.tuning_study())
    t_base = tune[tune["variant"] == "baseline"].iloc[0]
    t_best = tune.sort_values("select", ascending=False).iloc[0]
    dom_tr = float(dom.loc[dom["group"] == "training (leave-one-out)", "r"].median())
    b_cr = learning_trend(lc, "F_cr_kN")[0]
    mt = cs.method_study()
    m_select = 0.5 * (mt["cv_R2"] + mt["val_R2"])
    m_gp = float(m_select.iloc[0])
    m_best = float(m_select.iloc[1:].max())
    m_cv = float(mt["cv_R2"].max())
    rows = [
        ("What was computed?", f"{n_all} module designs in the linear elastic FE model. {n_ok} ran, {n_all - n_ok} could not be built. "
                               f"Every curve is cut at first cracking, where the module fails, and starts at the origin. "
                               f"{len(df)} runs have a cracking point.", "1, 2"),
        ("How well is the stiffness k predicted?", f"Test error {100 * t['k_kN_mm']['MAPE']:.1f} % (R² {t['k_kN_mm']['R2']:.3f}).", "6"),
        ("Can the model be tuned for F_cr and w_cr?",
         f"A little. A GP on w_cr with F_cr = k w_cr beats a GP on F_cr: validation R² {t_base['val_R2']:.2f} → {t_best['val_R2']:.2f}, "
         f"test error {100 * t_base['test_MAPE']:.0f} → {100 * t_best['test_MAPE']:.0f} %. No variant reaches a cross-validated R² of 0.55.",
         "4"),
        ("Do other methods do better?",
         f"No. Eight other methods (polynomials, SVR, neural network, nearest neighbours, random forest, gradient boosting) "
         f"reach about the same selection score as the GP or a lower one, best {m_best:.2f} against {m_gp:.2f}. None exceeds a "
         f"cross-validated R² of {m_cv:.2f}.", "5"),
        ("How well is the cracking force F_cr predicted?",
         f"Poorly. Validation error {100 * v['F_cr_kN']['MAPE']:.0f} % (R² {v['F_cr_kN']['R2']:.2f}), test error "
         f"{100 * t['F_cr_kN']['MAPE']:.0f} % (R² {t['F_cr_kN']['R2']:.2f}). The worst test design is missed by a factor of {worst:.1f}. "
         f"w_cr = F_cr / k has the same error, since k is nearly exact.", "6, 9, 10"),
        ("Why is F_cr hard?", f"The FE cracking point depends on the mesh. On the finer mesh F_cr of one of the {nf['designs']} noise "
                              f"designs changes by a factor of {jump:.1f}, which makes a mean scatter of {100 * nf['sd_log_F_cr_kN']:.0f} % "
                              f"(k {100 * nf['sd_log_k_kN_mm']:.2f} %). The GP error is still about three times larger.", "3, 6"),
        ("Which design variables set F_cr?", f"{', '.join(top)} (shortest length scales). {', '.join(none)} have no effect.", "7, 8"),
        ("Does the optimisation find a better design?",
         f"No. Best predicted {bo['best_predicted']['pred_F_cr_per_litre']:.3f} kN/L against {bo['best_seen']['F_cr_per_litre']:.3f} kN/L "
         f"of the best FE run ({gain:+.1f} %). 5 designs are proposed for the next FE runs.", "11"),
        ("Are the BO designs inside the training domain?",
         f"Yes. Every input lies inside the training range. Their median distance to the nearest training run is {dom_bo:.2f}, "
         f"against {dom_te:.2f} for the test designs and {dom_tr:.2f} for the training runs themselves. The F_cr error does not grow "
         f"with this distance (correlation {dom_corr:.2f}).", "12"),
        ("Is there enough training data?",
         f"For k yes, its error has been below 1 % since 60 runs. The F_cr error still falls slowly, from {100 * lc_cr[0]:.0f} % at 100 "
         f"runs to {100 * lc_cr[1]:.0f} % at {lc_n} runs (trend exponent {b_cr:.2f}), and the trend gives about {100 * lc_cr[2]:.0f} % "
         f"for twice the runs.", "13"),
    ]
    html = ["<table style='border-collapse:collapse;font-size:14px'>",
            "<tr><th style='text-align:left;padding:4px 10px'>Question</th><th style='text-align:left;padding:4px 10px'>Answer</th>"
            "<th style='padding:4px 10px'>Fig.</th></tr>"]
    for q, a, f in rows:
        html.append(f"<tr><td style='text-align:left;padding:4px 10px;vertical-align:top'><b>{q}</b></td>"
                    f"<td style='text-align:left;padding:4px 10px'>{a}</td><td style='padding:4px 10px'>{f}</td></tr>")
    html.append("</table>")
    display(HTML("".join(html)))


# ------------------------------------------------------------------------------------------------------------- Fig. 1
def fig_problem(ctx) -> Path:
    """The FE line of WB2.0 up to first cracking, from the origin (self-weight offset removed), with k and the cracking point."""
    r = _reference(ctx)
    k, F_cr, w_cr = r["k_kN_mm"], r["F_cr_kN"], r["w_cr_mm"]
    w0 = 0.0
    with plt.rc_context(ff.STYLE):
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        ax.plot([w0, w_cr], [0.0, F_cr], color=ff.INK, lw=1.6)
        # slope triangle of k
        wa, wb = w0 + 0.35 * (w_cr - w0), w0 + 0.65 * (w_cr - w0)
        Fa, Fb = k * (wa - w0), k * (wb - w0)
        ax.plot([wa, wb, wb], [Fa, Fa, Fb], color=ff.BLUE, lw=1.0)
        ax.annotate(r"$k$", (wb, 0.5 * (Fa + Fb)), xytext=(6, 0), textcoords="offset points", va="center", color=ff.BLUE)
        # the cracking point ends the curve
        ax.plot(w_cr, F_cr, "o", color=ff.RED, ms=7)
        ax.annotate(r"first cracking $(w_{cr}, F_{cr})$, the module fails", (w_cr, F_cr), xytext=(-10, 10),
                    textcoords="offset points", ha="right", color=ff.RED)
        ax.set_xlabel(r"deflection $w$ [mm]")
        ax.set_ylabel(r"force $F$ [kN]")
        ax.set_xlim(0, 1.15 * w_cr)
        ax.set_ylim(0, 1.2 * F_cr)
        ax.set_title(rf"WB2.0 (FE): $k = {k:.2f}$ kN/mm, $F_{{cr}} = {F_cr:.2f}$ kN at $w_{{cr}} = {w_cr:.3f}$ mm")
        return _save(fig, "fig1_problem")


# ------------------------------------------------------------------------------------------------------------- Fig. 2
def fig_data(ctx) -> Path:
    """(a) designs per set, (b) why designs failed, (c) all FE curves cut at first cracking."""
    df, records = ctx["df"], ctx["records"]
    sets = ["reference", "screening", "fill", "validation", "test", "noise"]
    cracked = []
    no_cr = []
    failed = []
    for s in sets:
        n_cr = int((df["set"] == s).sum())
        n_ok = sum(1 for r in records if r["set"] == s and r["ok"])
        cracked.append(n_cr)
        no_cr.append(n_ok - n_cr)
        failed.append(sum(1 for r in records if r["set"] == s and not r["ok"]))
    causes = {}
    for r in records:
        if not r["ok"]:
            c = _failure_cause(r.get("error", ""))
            causes[c] = causes.get(c, 0) + 1
    with plt.rc_context(ff.STYLE):
        fig, ax = plt.subplots(1, 3, figsize=(13.0, 3.9), gridspec_kw=dict(width_ratios=[1.0, 1.0, 1.3]))
        a = ax[0]
        y = np.arange(len(sets))
        a.barh(y, cracked, color=ff.BLUE, label="ran, cracking point")
        a.barh(y, no_cr, left=cracked, color=ORANGE, label="ran, self-weight cracks")
        a.barh(y, failed, left=np.add(cracked, no_cr), color=ff.RED, label="not built")
        for i in range(len(sets)):
            a.annotate(f"{cracked[i]} + {no_cr[i]} + {failed[i]}", (cracked[i] + no_cr[i] + failed[i], y[i]), xytext=(4, 0),
                       textcoords="offset points", va="center", fontsize=9)
        a.set_yticks(y)
        a.set_yticklabels(sets)
        a.invert_yaxis()
        a.set_xlabel("designs")
        a.set_xlim(0, 1.4 * max(np.add(np.add(cracked, no_cr), failed)))
        a.legend(loc="lower right", fontsize=8.5)
        a.set_title(rf"(a) {len(records)} designs, {sum(cracked)} with a cracking point")
        a = ax[1]
        names = sorted(causes, key=lambda c: -causes[c])
        a.barh(np.arange(len(names)), [causes[c] for c in names], color=ff.RED)
        a.set_yticks(np.arange(len(names)))
        a.set_yticklabels(names)
        a.invert_yaxis()
        a.set_xlabel("designs")
        a.set_title(rf"(b) why {sum(failed)} designs could not be built")
        a = ax[2]
        for _, r in df[df["set"] != "reference"].iterrows():
            a.plot(r["w"], r["F"], color=ff.BLUE, lw=0.6, alpha=0.4)
            a.plot(r["w"][-1], r["F"][-1], "o", color=ff.BLUE, ms=2.0, alpha=0.6)
        ref = _reference(ctx)
        a.plot(ref["w"], ref["F"], color=ff.INK, lw=1.6)
        a.plot(ref["w"][-1], ref["F"][-1], "o", color=ff.INK, ms=4)
        a.legend(handles=[Line2D([], [], color=ff.INK, lw=1.6, label="WB2.0"),
                          Line2D([], [], color=ff.BLUE, lw=0.8, marker="o", ms=3, label="other designs, dot = cracking")],
                 loc="upper right")
        a.set_xlabel(r"$w$ [mm]")
        a.set_ylabel(r"$F$ [kN]")
        a.set_xlim(0, None)
        a.set_ylim(0, None)
        a.set_title(rf"(c) $F_{{cr}}$ {df['F_cr_kN'].min():.2f}--{df['F_cr_kN'].max():.2f} kN, "
                    rf"$w_{{cr}}$ {df['w_cr_mm'].min():.3f}--{df['w_cr_mm'].max():.2f} mm")
        fig.tight_layout(w_pad=1.5)
        return _save(fig, "fig2_data")


# ------------------------------------------------------------------------------------------------------------- Fig. 3
def gp_slice(model, name: str, base: dict, feature: str, n: int = 60):
    """One input varied over its range, the others at ``base``: the input values, GP value, 5 % and 95 % of output ``name``."""
    if feature in DISCRETE:
        values = np.array(DISCRETE[feature], float)
    else:
        lo, hi = FEATURES[feature]
        values = np.linspace(lo, hi, n)
    rows = []
    for v in values:
        row = dict(base)
        row[feature] = v
        rows.append(row)
    mean, p05, p95 = gp_band(model, name, pd.DataFrame(rows))
    return values, mean, p05, p95


def fig_method(ctx) -> Path:
    """(a) the FE scatter between meshes, (b) the GP of F_cr along h, (c) the GP of k along h."""
    df, model, m = ctx["df"], ctx["model"], ctx["metrics"]
    q = df[df["set"].isin(("screening", "noise"))]
    groups = [g for _, g in q.groupby("seq") if len(g) > 1 and (g["set"] == "noise").any()]
    with plt.rc_context(ff.STYLE):
        fig, ax = plt.subplots(1, 3, figsize=(13.0, 3.9))
        a = ax[0]
        colours = dict(k_kN_mm=ff.INK, F_cr_kN=ff.RED, w_cr_mm=ORANGE)
        for name in cs.OUTPUTS:
            for g in groups:
                g = g.sort_values("mesh_factor")
                base = float(g.loc[g["mesh_factor"] == 1.0, name].iloc[0])
                a.plot(g["mesh_factor"], g[name] / base, "o-", color=colours[name], ms=4, lw=1.0, alpha=0.8)
        a.legend(handles=[Line2D([], [], color=colours[n], marker="o", ms=4, label=OUT[n]) for n in cs.OUTPUTS], loc="center right")
        a.axhline(1.0, color=ff.MUTED, lw=0.6)
        a.set_xticks([0.95, 1.0, 1.05])
        a.set_xlabel(r"element size / $l_e$")
        a.set_ylabel(r"value / value on $l_e$")
        jump = 0.0                                      # the largest change of F_cr between the meshes of one design
        for g in groups:
            values = g["F_cr_kN"].to_numpy(float)
            jump = max(jump, values.max() / values.min())
        a.set_title(rf"(a) {len(groups)} designs on 3 meshes: $F_{{cr}}$ changes up to ${jump:.1f}\times$, $k$ stays")
        ref = _reference(ctx)
        for i, (name, panel) in enumerate((("F_cr_kN", ax[1]), ("k_kN_mm", ax[2]))):
            x, mean, p05, p95 = gp_slice(model, name, WB20, "h")
            panel.fill_between(x, p05, p95, color=ff.BLUE, alpha=0.18, lw=0, label=r"GP 5--95\,\%")
            panel.plot(x, mean, color=ff.BLUE, label="GP value")
            panel.plot(ref["h"], ref[name], "o", mfc="white", mec=ff.INK, ms=6, label="FE of WB2.0")
            panel.legend(loc="upper left")
            panel.set_xlabel(r"plate thickness $h$ [mm]")
            panel.set_ylabel(rf"{OUT[name]} [{OUT_UNIT[name]}]")
            panel.set_ylim(0, None)
            panel.set_title(rf"({'bc'[i]}) GP of {OUT[name]} along $h$, the rest at WB2.0")
        fig.tight_layout(w_pad=1.5)
        return _save(fig, "fig3_method")


# ------------------------------------------------------------------------------------------------------------- Fig. 4
def fig_accuracy(ctx) -> Path:
    """(a)-(c) GP against FE on validation and test, (d) error against the FE scatter, (e) band coverage, (f) the GP settings."""
    df, model, m = ctx["df"], ctx["model"], ctx["metrics"]
    parts = dict(validation=df[df["set"] == "validation"], test=df[df["set"] == "test"])
    marker = dict(validation="o", test="s")
    with plt.rc_context(ff.STYLE):
        fig, axes = plt.subplots(2, 3, figsize=(12.5, 8.2))
        for i, name in enumerate(cs.OUTPUTS):
            a = axes[0, i]
            values = []
            for part, sub in parts.items():
                y_fe = sub[name].to_numpy(float)
                mean, lo, hi = gp_band(model, name, sub)
                a.errorbar(y_fe, mean, yerr=[mean - lo, hi - mean], fmt=marker[part], ms=4, lw=0.6, capsize=0,
                           color=ff.BLUE if part == "validation" else ff.RED, mfc="white" if part == "test" else ff.BLUE,
                           alpha=0.85, label=part)
                values += list(y_fe) + list(mean)
            v0, v1 = min(values) * 0.8, max(values) * 1.25
            a.plot([v0, v1], [v0, v1], color=ff.MUTED, lw=0.8)
            a.set_xscale("log")
            a.set_yscale("log")
            _log_ticks(a.xaxis)
            _log_ticks(a.yaxis)
            a.set_xlim(v0, v1)
            a.set_ylim(v0, v1)
            a.set_aspect("equal")
            sym = OUT[name]
            a.set_xlabel(rf"{sym} FE [{OUT_UNIT[name]}]")
            a.set_ylabel(rf"{sym} GP [{OUT_UNIT[name]}]")
            t = m["test"][name]
            a.set_title(rf"({'abc'[i]}) {sym}: test error {pct(100 * t['MAPE'])}, $R^2 = {t['R2']:.2f}$")
            if i == 0:
                a.legend(loc="upper left")
        x = np.arange(len(cs.OUTPUTS))
        a = axes[1, 0]
        val = [100 * m["validation"][n]["MAPE"] for n in cs.OUTPUTS]
        tst = [100 * m["test"][n]["MAPE"] for n in cs.OUTPUTS]
        scatter = [100 * m["noise_floor"][f"sd_log_{n}"] for n in cs.OUTPUTS]
        a.bar(x - 0.2, val, 0.4, color=ff.BLUE, label="validation")
        a.bar(x + 0.2, tst, 0.4, color=ff.RED, label="test")
        a.plot(x, scatter, "_", color=ff.INK, ms=26, mew=2.0)
        a.plot([], [], color=ff.INK, lw=2.0, label="FE mesh scatter")
        a.set_xticks(x)
        a.set_xticklabels([OUT[n] for n in cs.OUTPUTS])
        a.set_ylabel(r"mean error [\%]")
        a.set_ylim(0, 1.35 * max(max(val), max(tst)))
        a.legend(loc="upper left", ncol=3, fontsize=9, handlelength=1.2, columnspacing=0.8)
        a.set_title(r"(d) GP error against the FE scatter")
        a = axes[1, 1]
        cov_val = [100 * m["validation"][n]["coverage"] for n in cs.OUTPUTS]
        cov_tst = [100 * m["test"][n]["coverage"] for n in cs.OUTPUTS]
        a.bar(x - 0.2, cov_val, 0.4, color=ff.BLUE, label="validation")
        a.bar(x + 0.2, cov_tst, 0.4, color=ff.RED, label="test")
        a.axhline(90, color=ff.INK, lw=0.9, ls="--", label=r"90\,\% expected")
        a.set_xticks(x)
        a.set_xticklabels([OUT[n] for n in cs.OUTPUTS])
        a.set_ylim(0, 130)
        a.set_yticks([0, 20, 40, 60, 80, 100])
        a.set_ylabel(r"FE inside the band [\%]")
        a.legend(loc="upper left", ncol=3, fontsize=9, handlelength=1.2, columnspacing=0.8)
        a.set_title(r"(e) FE values inside the 5--95\,\% band")
        a = axes[1, 2]
        labels = []
        r2 = []
        colours = []
        chosen = m["settings"]["w_cr_mm"]
        for t in m["trials"]:
            s = t["setting"]
            labels.append(rf"$\nu = {s['nu']:g}$" + "\n" + ("noise fitted" if s["noise"] == "fitted" else "noise = FE"))
            r2.append(t["validation"]["F_cr_kN"]["R2"])
            colours.append(ff.BLUE if s == chosen else "#9fb8d3")
        a.bar(np.arange(len(r2)), r2, color=colours)
        for i in range(len(r2)):
            a.annotate(f"{r2[i]:.3f}", (i, r2[i]), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
        a.set_xticks(np.arange(len(r2)))
        a.set_xticklabels(labels, fontsize=8.5)
        a.set_ylim(0, 1.0)
        a.set_ylabel(r"validation $R^2$ of $F_{cr}$")
        a.set_title(r"(f) settings of the $w_{cr}$ GP, chosen dark")
        fig.tight_layout(h_pad=1.6, w_pad=1.5)
        return _save(fig, "fig4_accuracy")


# ------------------------------------------------------------------------------------------------------------- Fig. 5
def fig_relevance(ctx) -> Path:
    """The fitted length scale of every input in every GP: short = the input matters, 50 = the bound = no effect."""
    model = ctx["model"]
    L = np.zeros((len(cs.GP_OUTPUTS), len(model.features)))
    for i, name in enumerate(cs.GP_OUTPUTS):
        L[i] = model.gps[name].kernel_.k1.k2.length_scale
    cr = list(cs.GP_OUTPUTS).index("w_cr_mm")
    order = np.argsort(L[cr])
    with plt.rc_context(ff.STYLE):
        fig, ax = plt.subplots(figsize=(11.5, 2.2))
        relevance = 1.0 / L
        im = ax.imshow(np.log10(relevance), cmap="Blues", aspect="auto", vmin=np.log10(1 / 50), vmax=np.log10(1 / 0.08))
        for i in range(L.shape[0]):
            for j in range(L.shape[1]):
                if L[i, j] >= 49.9:
                    text = r"--"
                elif L[i, j] < 1:
                    text = f"{L[i, j]:.2f}"
                else:
                    text = f"{L[i, j]:.1f}"
                dark = np.log10(relevance[i, j]) > 0.35 * np.log10(1 / 0.08)
                ax.text(j, i, text, ha="center", va="center", fontsize=9.5, color="white" if dark else ff.INK)
        ax.set_xticks(np.arange(len(model.features)))
        ax.set_xticklabels([SYMBOL[f] for f in model.features])
        ax.set_yticks(np.arange(len(cs.GP_OUTPUTS)))
        ax.set_yticklabels([OUT[n] for n in cs.GP_OUTPUTS])
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0)
        top = [SYMBOL[model.features[j]] for j in order[:3]]
        ax.set_title(rf"length scale $\ell_j$ of each input (short = strong effect, -- = bound 50 = no effect): "
                     rf"$w_{{cr}}$ and so $F_{{cr}} = k\,w_{{cr}}$ react most to {top[0]}, {top[1]}, {top[2]}")
        cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
        cb.set_label(r"$\log_{10}(1/\ell_j)$")
        fig.tight_layout()
        return _save(fig, "fig5_relevance")


# ------------------------------------------------------------------------------------------------------------- Fig. 6
def fig_slices(ctx, name: str = "F_cr_kN") -> Path:
    """The GP of one output along each input, the other inputs at WB2.0, the same y-axis in every panel."""
    model = ctx["model"]
    feats = model.features
    ncol = 7
    nrow = int(math.ceil(len(feats) / ncol))
    curves = {}
    top = 0.0
    for f in feats:
        curves[f] = gp_slice(model, name, WB20, f)
        top = max(top, float(np.max(curves[f][3])))
    base_mean = float(gp_band(model, name, pd.DataFrame([WB20]))[0][0])
    with plt.rc_context(ff.STYLE):
        fig, axes = plt.subplots(nrow, ncol, figsize=(14.0, 2.5 * nrow + 0.4), sharey=True)
        axes = axes.ravel()
        for j, f in enumerate(feats):
            a = axes[j]
            x, mean, p05, p95 = curves[f]
            if f in DISCRETE:
                a.errorbar(x, mean, yerr=[mean - p05, p95 - mean], fmt="o", ms=4, color=ff.BLUE, capsize=2, lw=0.9)
                a.set_xticks(x if len(x) <= 4 else x[::2])
            else:
                a.fill_between(x, p05, p95, color=ff.BLUE, alpha=0.18, lw=0)
                a.plot(x, mean, color=ff.BLUE)
            a.plot(WB20[f], base_mean, "o", mfc="white", mec=ff.INK, ms=5, zorder=5)
            unit = f" [{UNIT[f]}]" if UNIT[f] else ""
            a.set_xlabel(SYMBOL[f] + unit)
            change = 100.0 * (np.max(mean) / np.min(mean) - 1.0)
            a.set_title(rf"{pct(change, 0)}", fontsize=9.5)
            a.set_ylim(0, 1.05 * top)
        for j in range(len(feats), len(axes)):
            axes[j].axis("off")
        for r in range(nrow):
            axes[r * ncol].set_ylabel(OUT[name] + f" [{OUT_UNIT[name]}]")
        fig.suptitle(rf"{OUT[name]} along each input with the other inputs at WB2.0 (open circle). Panel title = change of the GP "
                     r"value over the range", y=1.0)
        fig.tight_layout(h_pad=1.2, w_pad=0.6)
        return _save(fig, f"fig6_slices_{name}")


# ------------------------------------------------------------------------------------------------------------- Fig. 7, 8
def check_tables(ctx) -> tuple[dict, dict]:
    """The saved validation and test designs (cracking/check/<set>_designs.csv) and their predictions next to the FE."""
    if not (cs.CHECK / "test_designs.csv").exists():
        cs.save_check_designs(ctx["df"])
    designs = {}
    tables = {}
    for part in ("validation", "test"):
        designs[part] = pd.read_csv(cs.CHECK / f"{part}_designs.csv")
        tables[part] = cs.predict_table(ctx["model"], designs[part])
        tables[part].to_csv(cs.CHECK / f"{part}_predictions.csv", index=False)
    return designs, tables


def _gp_curve(ax, p: dict, label: bool = True):
    """The predicted line up to the cracking point (dot) and the 5-95 % range of that point. w_cr = F_cr / k and k is known to
    about 1 %, so the range lies along the line: a wide light band from (w_05, F_05) to (w_95, F_95)."""
    (wa, wb), (Fa, Fb) = p["end_band"]["w_mm"], p["end_band"]["F_kN"]
    ax.plot([wa, wb], [Fa, Fb], color=ff.BLUE, lw=9, alpha=0.22, solid_capstyle="butt",
            label=r"GP $(w_{cr}, F_{cr})$ 5--95\,\%" if label else None)
    ax.plot(p["curve"]["w_mm"], p["curve"]["F_kN"], color=ff.BLUE, label="GP" if label else None)
    ax.plot(p["curve"]["w_mm"][-1], p["curve"]["F_kN"][-1], "o", color=ff.BLUE, ms=5,
            label=r"GP $(w_{cr}, F_{cr})$" if label else None)


def _fe_curve(ax, r, label: bool = True):
    ax.plot(r["w"], r["F"], "--", color=ff.INK, lw=1.0, label="FE" if label else None)
    ax.plot(r["w_cr_mm"], r["F_cr_kN"], "o", mfc="white", mec=ff.INK, mew=1.0, ms=5,
            label=r"FE $(w_{cr}, F_{cr})$" if label else None)


def fig_check_curves(ctx) -> Path:
    """Two rows (validation V1-V5, test T1-T5): the predicted line and cracking point against the FE."""
    designs, _ = check_tables(ctx)
    model = ctx["model"]
    fe = ctx["df"].set_index("uid")
    n = max(len(t) for t in designs.values())
    with plt.rc_context(ff.STYLE):
        fig, axes = plt.subplots(len(designs), n, figsize=(2.05 * n, 2.0 * len(designs) + 0.3), squeeze=False)
        for row, (part, table) in enumerate(designs.items()):
            letter = "V" if part == "validation" else "T"
            for j in range(n):
                a = axes[row, j]
                if j >= len(table):
                    a.axis("off")
                    continue
                d = table.iloc[j]
                p = cs.predict_design(model, {f: float(d[f]) for f in model.features})
                first = row == 0 and j == 0
                _gp_curve(a, p, label=first)
                if d["uid"] in fe.index:
                    _fe_curve(a, fe.loc[d["uid"]], label=first)
                a.set_title(rf"$\mathrm{{{letter}}}{j + 1}$")
                a.set_xlim(0, None)
                a.set_ylim(0, None)
                if row == len(designs) - 1:
                    a.set_xlabel(r"$w$ [mm]")
                if j == 0:
                    a.set_ylabel(r"$F$ [kN]")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.05))
        fig.tight_layout(h_pad=1.0, w_pad=0.6)
        return _save(fig, "fig7_check_curves")


def fig_check_parity(ctx) -> Path:
    """(a) F_cr and (b) w_cr of the ten designs, GP band against FE; (c) error of the GP value per design."""
    _, tables = check_tables(ctx)
    marker = dict(validation="o", test="s")
    with plt.rc_context(ff.STYLE):
        fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.4), gridspec_kw=dict(width_ratios=[1, 1, 1.35]))
        for i, name in enumerate(("F_cr_kN", "w_cr_mm")):
            a = ax[i]
            values = []
            for part, t in tables.items():
                x = t[f"FE_{name}"].to_numpy(float)
                y = t[name].to_numpy(float)
                lo = y - t[f"{name}_p05"].to_numpy(float)
                hi = t[f"{name}_p95"].to_numpy(float) - y
                inside = t[f"{name}_in_band"].to_numpy(bool)
                for k in range(len(x)):
                    c = ff.BLUE if inside[k] else ff.RED
                    a.errorbar(x[k], y[k], yerr=[[lo[k]], [hi[k]]], fmt=marker[part], color=c, ms=4.5, capsize=2, lw=0.9,
                               mfc="white" if part == "test" else c)
                values += list(x) + list(t[f"{name}_p05"]) + list(t[f"{name}_p95"])
            v0, v1 = min(values) * 0.8, max(values) * 1.25
            a.plot([v0, v1], [v0, v1], color=ff.MUTED, lw=0.8)
            a.set_xscale("log")
            a.set_yscale("log")
            _log_ticks(a.xaxis)
            _log_ticks(a.yaxis)
            a.set_xlim(v0, v1)
            a.set_ylim(v0, v1)
            a.set_aspect("equal")
            a.set_xlabel(rf"{OUT[name]} FE [{OUT_UNIT[name]}]")
            a.set_ylabel(rf"{OUT[name]} GP [{OUT_UNIT[name]}]")
            a.set_title(rf"({'ab'[i]}) {OUT[name]}")
        ax[0].legend(handles=[Line2D([], [], marker="o", ls="", color=ff.INK, ms=4.5, label="validation"),
                              Line2D([], [], marker="s", ls="", color=ff.INK, mfc="white", ms=4.5, label="test"),
                              Line2D([], [], marker="o", ls="", color=ff.BLUE, ms=4.5, label="FE in band"),
                              Line2D([], [], marker="o", ls="", color=ff.RED, ms=4.5, label="FE outside")],
                     loc="upper left", fontsize=8.5, handletextpad=0.2)
        a = ax[2]
        names = []
        rows = []
        for part, t in tables.items():
            letter = "V" if part == "validation" else "T"
            for j in range(len(t)):
                names.append(rf"$\mathrm{{{letter}}}{j + 1}$")
                rows.append([t["err_k_kN_mm_%"].iloc[j], t["err_F_cr_kN_%"].iloc[j], t["err_w_cr_mm_%"].iloc[j]])
        E = np.array(rows)
        x = np.arange(len(names))
        width = 0.27
        for k, (sym, colour) in enumerate(((r"$k$", ff.MUTED), (r"$F_{cr}$", ff.BLUE), (r"$w_{cr}$", "#7fa9cf"))):
            a.bar(x + (k - 1) * width, E[:, k], width, color=colour, label=sym)
        a.axhline(0, color=ff.INK, lw=0.6)
        a.set_xticks(x)
        a.set_xticklabels(names)
        a.set_ylabel(r"$(\hat y - y_{FE})/y_{FE}$ [\%]")
        a.set_title(r"(c) error of the GP value", pad=16)
        a.legend(loc="upper left", ncol=1, handlelength=1.2)
        TOP = 120.0
        if np.nanmax(E) > TOP:                          # one large miss would flatten the others: clip it and write its value once
            a.set_ylim(min(-60.0, np.nanmin(E) * 1.15), TOP)
            for i_row in range(E.shape[0]):
                if np.nanmax(E[i_row]) > TOP:
                    a.annotate(rf"${np.nanmax(E[i_row]):.0f}\,\%$", (x[i_row], TOP), xytext=(0, 2), textcoords="offset points",
                               ha="center", va="bottom", fontsize=8.5, annotation_clip=False)
        fig.tight_layout(w_pad=1.2)
        return _save(fig, "fig8_check_parity")


# ------------------------------------------------------------------------------------------------------------- prediction
def predict(ctx, design: dict, name: str = "prediction") -> Path:
    """The outputs of one design: a table (GP value and 5-95 % band) and its line up to cracking (with the FE if it has a run)."""
    from IPython.display import HTML, display
    model, df = ctx["model"], ctx["df"]
    p = cs.predict_design(model, design)
    labels = dict(k_kN_mm="stiffness k [kN/mm]", F_cr_kN="cracking force F_cr [kN]", w_cr_mm="cracking deflection w_cr [mm]")
    html = ["<table style='border-collapse:collapse;font-size:14px'><tr><th style='text-align:left;padding:3px 10px'>output</th>"
            "<th style='padding:3px 10px'>GP value</th><th style='padding:3px 10px'>5 %</th><th style='padding:3px 10px'>95 %</th></tr>"]
    for n in cs.OUTPUTS:
        q = p[n]
        html.append(f"<tr><td style='text-align:left;padding:3px 10px'>{labels[n]}</td><td style='padding:3px 10px'>{q['mean']:.3g}</td>"
                    f"<td style='padding:3px 10px'>{q['p05']:.3g}</td><td style='padding:3px 10px'>{q['p95']:.3g}</td></tr>")
    html.append("</table>")
    if p["outside"]:
        html.append(f"<p style='color:#cc071e'><b>Outside the DoE, the GP extrapolates:</b> {'; '.join(p['outside'])}</p>")
    display(HTML("".join(html)))
    same = df[(df[model.features] - pd.Series(design)[model.features]).abs().max(axis=1) < 1e-6]
    with plt.rc_context(ff.STYLE):
        fig, ax = plt.subplots(figsize=(4.8, 3.3))
        _gp_curve(ax, p)
        if len(same):
            _fe_curve(ax, same.iloc[0])
        ax.set_xlabel(r"$w$ [mm]")
        ax.set_ylabel(r"$F$ [kN]")
        ax.set_xlim(0, 1.25 * max(p["end_band"]["w_mm"][1], p["w_cr_mm"]["mean"]))
        ax.set_ylim(0, 1.25 * p["end_band"]["F_kN"][1])
        ax.legend(loc="upper left", fontsize=8.5)
        return _save(fig, name)


# ------------------------------------------------------------------------------------------------------------- Fig. 9
def fig_optimisation(ctx) -> Path:
    """(a) F_cr per litre of every FE run against its volume, the best predicted design and the 5 proposals with their bands,
    (b) where these designs lie inside the ranges of the inputs."""
    df, bo = ctx["df"], ctx["bo"]
    data = df[df["set"] != "noise"]
    J = data["F_cr_kN"].to_numpy(float) / data["volume_l"].to_numpy(float)
    best_seen = bo["best_seen"]
    best = bo["best_predicted"]
    proposals = bo["next_to_run"]
    top = max(J)
    with plt.rc_context(ff.STYLE):
        fig, ax = plt.subplots(1, 2, figsize=(13.0, 4.6), gridspec_kw=dict(width_ratios=[1.0, 1.25]))
        a = ax[0]
        a.plot(data["volume_l"], J, "o", color=ff.MUTED, ms=3.5, alpha=0.7, label=f"{len(data)} FE runs")
        a.plot(best_seen["volume_l"], best_seen["F_cr_per_litre"], "o", mfc="none", mec=ff.INK, ms=11, mew=1.4, label="best FE run")
        for i, q in enumerate([best] + proposals):
            mean = q["pred_F_cr_per_litre"]
            lo = mean * math.exp(-Z90 * q["sd_log"])
            hi = mean * math.exp(Z90 * q["sd_log"])
            top = max(top, hi)
            is_best = i == 0
            a.errorbar(q["volume_l"], mean, yerr=[[mean - lo], [hi - mean]], fmt="*" if is_best else "D",
                       ms=11 if is_best else 5, color=ff.BLUE, mfc=ff.BLUE if is_best else "white", capsize=2, lw=0.9,
                       label=("best predicted" if is_best else ("5 proposals (largest EI)" if i == 1 else None)))
        a.set_xlabel(r"concrete volume $V$ [L]")
        a.set_ylabel(r"$F_{cr} / V$ [kN/L]")
        a.set_ylim(0, 1.45 * top)
        a.legend(loc="upper left", ncol=2, fontsize=9.5)
        gain = 100.0 * (best["pred_F_cr_per_litre"] / best_seen["F_cr_per_litre"] - 1.0)
        a.set_title(rf"(a) best predicted {best['pred_F_cr_per_litre']:.3f} kN/L, best FE run "
                    rf"{best_seen['F_cr_per_litre']:.3f} kN/L (${gain:+.1f}$\,\%)")
        a = ax[1]
        feats = list(FEATURES)
        y = np.arange(len(feats))
        a.axvspan(0, 0.05, color=ff.RED, alpha=0.08, lw=0)
        a.axvspan(0.95, 1.0, color=ff.RED, alpha=0.08, lw=0)
        edge = []
        for j, f in enumerate(feats):
            lo, hi = FEATURES[f]
            for q in proposals:
                a.plot((q[f] - lo) / (hi - lo), y[j], "D", mfc="white", mec=ff.BLUE, ms=5)
            u = (best[f] - lo) / (hi - lo)
            a.plot(u, y[j], "*", color=ff.BLUE, ms=11)
            useen = (best_seen["design"][f] - lo) / (hi - lo)
            a.plot(useen, y[j], "o", mfc="none", mec=ff.INK, ms=8, mew=1.2)
            if u < 0.05 or u > 0.95:
                edge.append(SYMBOL[f])
        a.set_yticks(y)
        a.set_yticklabels([SYMBOL[f] for f in feats])
        a.invert_yaxis()
        a.set_xlim(-0.03, 1.03)
        a.set_xlabel(r"position inside the range of the input (0 = lower, 1 = upper bound)")
        where = ", ".join(edge) if edge else "none of the inputs"
        a.set_title(rf"(b) the best predicted design sits at a bound in {where}")
        fig.tight_layout(w_pad=2.0)
        return _save(fig, "fig9_optimisation")


# ------------------------------------------------------------------------------------------------------------- Fig. 10
def nearest_r(model, name: str, rows: pd.DataFrame, train: pd.DataFrame, skip_self: bool = False) -> np.ndarray:
    """The distance r of the GP of ``name`` from every row to its nearest training run, r = sqrt(sum_j (dx_j / l_j)^2) on the
    scaled inputs. skip_self: the rows are the training runs, each one's own zero distance is left out."""
    ell = model.gps[name].kernel_.k1.k2.length_scale
    X_rows = model.X(rows)
    X_train = model.X(train)
    out = []
    for i in range(len(X_rows)):
        r = np.sqrt((((X_train - X_rows[i]) / ell) ** 2).sum(axis=1))
        if skip_self:
            r[i] = np.inf
        out.append(float(r.min()))
    return np.array(out)


def loo_log(model, name: str, train: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Leave-one-out mean and standard deviation of log(output) for every training run, in closed form for a GP with fixed
    parameters: with C = K + s_n^2 I on the standardised targets z and a = C^-1 z, the prediction of run i from all the others is
    z_i - a_i / [C^-1]_ii with the variance 1 / [C^-1]_ii (the parameters stay those fitted on all runs)."""
    gp = model.gps[name]
    X = model.X(train)
    C = gp.kernel_(X)
    C_inv = np.linalg.inv(C)
    z = (np.log(train[name].to_numpy(float)) - gp._y_train_mean) / gp._y_train_std
    a = C_inv @ z
    diag = np.diag(C_inv)
    mu_z = z - a / diag
    sd_z = np.sqrt(1.0 / diag)
    return mu_z * gp._y_train_std + gp._y_train_mean, sd_z * gp._y_train_std


def domain_table(ctx, name: str = "F_cr_kN") -> pd.DataFrame:
    """Every DoE design with an FE value and the BO designs: group, distance r to the nearest training run, correlation M(r),
    the GP standard deviation of log(output) and, where the FE value is known, the error |log(GP / FE)|. Training runs are taken
    leave-one-out (prediction without the run, distance to the nearest other run)."""
    import math as _m
    df, model, bo = ctx["df"], ctx["model"], ctx["bo"]
    nu = ctx["metrics"]["settings"]["w_cr_mm" if name == "F_cr_kN" else name]["nu"]

    def corr(r):
        if nu == 1.5:
            return (1 + _m.sqrt(3) * r) * _m.exp(-_m.sqrt(3) * r)
        return (1 + _m.sqrt(5) * r + 5.0 / 3.0 * r * r) * _m.exp(-_m.sqrt(5) * r)

    train, val, tst = cs.split(df)
    rows = []
    gp_name = "w_cr_mm" if name == "F_cr_kN" else name          # the GP behind F_cr = k w_cr
    mu, sd = loo_log(model, gp_name, train)
    if gp_name != name:                                         # log F_cr = log w_cr + log k, k from its GP (known to 0.5 %)
        mu_k, sd_k = model.mean_sd(train, "k_kN_mm")
        mu = mu + mu_k
        sd = np.sqrt(sd ** 2 + sd_k ** 2)
    r = nearest_r(model, gp_name, train, train, skip_self=True)
    y = np.log(train[name].to_numpy(float))
    for i in range(len(train)):
        rows.append(dict(group="training (leave-one-out)", r=r[i], rho=corr(r[i]), sd=sd[i], err=abs(mu[i] - y[i])))
    for label, sub in (("validation", val), ("test", tst)):
        mu, sd = model.mean_sd(sub, name)
        r = nearest_r(model, gp_name, sub, train)
        y = np.log(sub[name].to_numpy(float))
        for i in range(len(sub)):
            rows.append(dict(group=label, r=r[i], rho=corr(r[i]), sd=sd[i], err=abs(mu[i] - y[i])))
    new = pd.DataFrame([bo["best_predicted"]] + bo["next_to_run"])
    mu, sd = model.mean_sd(new, name)
    r = nearest_r(model, gp_name, new, train)
    for i in range(len(new)):
        rows.append(dict(group="BO designs", r=r[i], rho=corr(r[i]), sd=sd[i], err=np.nan,
                         label="best" if i == 0 else f"P{i}"))
    return pd.DataFrame(rows)


def fig_domain(ctx, name: str = "F_cr_kN") -> Path:
    """(a) distance of every design to its nearest training run, by group, (b) the error of log F_cr against that distance,
    (c) the GP standard deviation against that distance."""
    t = domain_table(ctx, name)
    groups = ["training (leave-one-out)", "validation", "test", "BO designs"]
    colours = {"training (leave-one-out)": "#9fb8d3", "validation": ff.BLUE, "test": ff.RED, "BO designs": ORANGE}
    markers = {"training (leave-one-out)": "o", "validation": "o", "test": "s", "BO designs": "D"}
    known = t[t["group"] != "BO designs"]
    # the share of designs whose error lies inside the 5-95 % band: |error| <= 1.645 sd
    inside = float(np.mean(known["err"] <= Z90 * known["sd"]))
    corr_err = float(np.corrcoef(known["r"], known["err"])[0, 1])
    with plt.rc_context(ff.STYLE):
        fig, ax = plt.subplots(1, 3, figsize=(13.0, 4.0), gridspec_kw=dict(width_ratios=[1.0, 1.15, 1.15]))
        a = ax[0]
        rng = np.random.default_rng(3)
        for j, g in enumerate(groups):
            sub = t[t["group"] == g]
            x = j + rng.uniform(-0.18, 0.18, len(sub))
            a.plot(x, sub["r"], markers[g], color=colours[g], ms=4, alpha=0.8, mfc="white" if g == "test" else colours[g])
            a.plot([j - 0.3, j + 0.3], [sub["r"].median()] * 2, color=ff.INK, lw=1.4)
        a.set_xticks(range(len(groups)))
        a.set_xticklabels(["training\n(leave-one-out)", "validation", "test", "BO\ndesigns"], fontsize=9)
        a.set_ylabel(r"GP distance $r_{min}$ to the nearest training run")
        bo_med = t.loc[t["group"] == "BO designs", "r"].median()
        te_med = t.loc[t["group"] == "test", "r"].median()
        tr_med = t.loc[t["group"] == "training (leave-one-out)", "r"].median()
        a.set_title(rf"(a) median $r_{{min}}$: BO {bo_med:.2f}, test {te_med:.2f}, training {tr_med:.2f}")
        a = ax[1]
        for g in groups[:3]:
            sub = t[t["group"] == g]
            a.plot(sub["r"], sub["err"], markers[g], color=colours[g], ms=4, alpha=0.85, mfc="white" if g == "test" else colours[g],
                   label=g)
        a.set_xlabel(r"GP distance $r_{min}$ to the nearest training run")
        a.set_ylabel(rf"error $|\log(\hat y / y_{{FE}})|$ of {OUT[name]}")
        a.legend(loc="upper right", fontsize=9)
        a.set_title(rf"(b) the error hardly grows with the distance (correlation {corr_err:.2f})")
        a = ax[2]
        for g in groups:
            sub = t[t["group"] == g]
            a.plot(sub["r"], sub["sd"], markers[g], color=colours[g], ms=4 if g != "BO designs" else 6, alpha=0.85,
                   mfc="white" if g == "test" else colours[g], label=g)
        a.set_xlabel(r"GP distance $r_{min}$ to the nearest training run")
        a.set_ylabel(rf"GP standard deviation $\sigma$ of $\log$ {OUT[name]}")
        a.legend(loc="lower right", fontsize=9)
        a.set_title(rf"(c) $\sigma$ grows with the distance, {pct(100 * inside, 0)} of the errors $\le 1.645\,\sigma$")
        fig.tight_layout(w_pad=1.5)
        return _save(fig, "fig10_domain")


# ------------------------------------------------------------------------------------------------------------- Fig. 11
def learning_trend(table: pd.DataFrame, name: str, n_from: int = 60) -> tuple[float, float]:
    """The recent trend of the mean error of one output as a power law E = E_last (n / n_last)^-b, with b from the two points
    n_from and the largest n (simple, no regression): returns b and the error the trend gives for twice the largest n."""
    sub = table[table["output"] == name].groupby("n")["MAPE"].mean()
    n_last = int(sub.index.max())
    e_from = float(sub.loc[n_from])
    e_last = float(sub.loc[n_last])
    b = math.log(e_from / e_last) / math.log(n_last / n_from)
    e_double = e_last * 2.0 ** (-b)
    return b, e_double


def fig_learning(ctx) -> Path:
    """(a) mean error of k, F_cr and w_cr on the 50 validation and test designs against the number of training runs, with the FE
    scatter and the recent trend extended to twice the runs; (b) R^2; (c) the share of FE values inside the band."""
    table = cs.learning_curve()
    nf = ctx["metrics"]["noise_floor"]
    colours = dict(k_kN_mm=ff.INK, F_cr_kN=ff.RED, w_cr_mm=ORANGE)
    with plt.rc_context(ff.STYLE):
        fig, ax = plt.subplots(1, 3, figsize=(13.0, 4.0))
        titles = []
        for name in cs.OUTPUTS:
            g = table[table["output"] == name].groupby("n")
            n = np.array(sorted(g.groups))
            e_mean = 100 * g["MAPE"].mean().to_numpy()
            e_sd = 100 * g["MAPE"].std().fillna(0.0).to_numpy()
            r2 = g["R2"].mean().to_numpy()
            r2_sd = g["R2"].std().fillna(0.0).to_numpy()
            cov = 100 * g["coverage"].mean().to_numpy()
            c = colours[name]
            ax[0].fill_between(n, e_mean - e_sd, e_mean + e_sd, color=c, alpha=0.12, lw=0)
            ax[0].plot(n, e_mean, "o-", color=c, ms=4, label=OUT[name])
            ax[0].axhline(100 * nf[f"sd_log_{name}"], color=c, lw=0.8, ls=":")
            b, e2 = learning_trend(table, name)
            n_last = n[-1]
            ax[0].plot([n_last, 2 * n_last], [e_mean[-1], 100 * e2], "--", color=c, lw=1.0)
            titles.append((name, e_mean[-1], 100 * e2))
            ax[1].fill_between(n, r2 - r2_sd, r2 + r2_sd, color=c, alpha=0.12, lw=0)
            ax[1].plot(n, r2, "o-", color=c, ms=4, label=OUT[name])
            ax[2].plot(n, cov, "o-", color=c, ms=4, label=OUT[name])
        from matplotlib.ticker import NullFormatter
        a = ax[0]
        a.set_xscale("log")
        a.set_yscale("log")
        _log_ticks(a.yaxis)
        a.set_ylim(0.3, 80)                             # the mesh scatter of k, 0.02 %, lies below the axis
        a.xaxis.set_minor_formatter(NullFormatter())
        a.set_xticks([20, 40, 80, 152, 304])
        a.set_xticklabels(["20", "40", "80", "152", "304"])
        a.set_xlabel("training runs")
        a.set_ylabel(r"mean error on validation + test [\%]")
        a.legend(handles=[Line2D([], [], color=colours[n], marker="o", ms=4, label=OUT[n]) for n in cs.OUTPUTS]
                 + [Line2D([], [], color=ff.MUTED, ls=":", label="FE mesh scatter"),
                    Line2D([], [], color=ff.MUTED, ls="--", label="trend to twice the runs")], loc="lower left", fontsize=8.5)
        cr = [t for t in titles if t[0] == "F_cr_kN"][0]
        a.set_title(rf"(a) twice the runs: $F_{{cr}}$ error {cr[1]:.0f} $\to$ about {cr[2]:.0f}\,\%")
        a = ax[1]
        a.set_xscale("log")
        a.xaxis.set_minor_formatter(NullFormatter())
        a.set_xticks([20, 40, 80, 152])
        a.set_xticklabels(["20", "40", "80", "152"])
        a.set_xlabel("training runs")
        a.set_ylabel(r"$R^2$ on validation + test")
        a.set_ylim(-0.6, 1.05)
        a.axhline(0, color=ff.MUTED, lw=0.6)
        a.legend(loc="lower right")
        r2_cr = table[(table["output"] == "F_cr_kN")].groupby("n")["R2"].mean()
        a.set_title(rf"(b) $R^2$ of $F_{{cr}}$: {r2_cr.loc[60]:.2f} at 60, {r2_cr.loc[100]:.2f} at 100, {r2_cr.iloc[-1]:.2f} at 152 runs")
        a = ax[2]
        a.set_xscale("log")
        a.xaxis.set_minor_formatter(NullFormatter())
        a.set_xticks([20, 40, 80, 152])
        a.set_xticklabels(["20", "40", "80", "152"])
        a.axhline(90, color=ff.INK, lw=0.9, ls="--")
        a.set_ylim(50, 100)
        a.set_xlabel("training runs")
        a.set_ylabel(r"FE inside the 5--95\,\% band [\%]")
        a.legend(loc="lower right")
        a.set_title(r"(c) the band becomes honest with the runs")
        fig.tight_layout(w_pad=1.5)
        return _save(fig, "fig11_learning")


# ------------------------------------------------------------------------------------------------------------- Fig. 4 (tuning)
def tuning_best(table: pd.DataFrame) -> pd.DataFrame:
    """The best setting (nu, noise) of every variant, chosen by the mean of the cross-validation R^2 and the validation R^2."""
    t = table.copy()
    t["select"] = 0.5 * (t["cv_R2"] + t["val_R2"])
    best = t.sort_values("select", ascending=False).groupby("variant", sort=False).head(1)
    order = list(cs.VARIANTS)
    best["order"] = [order.index(v) for v in best["variant"]]
    return best.sort_values("order")


def fig_tuning(ctx) -> Path:
    """(a) R^2 of F_cr and (b) its mean error for every variant of the cracking model, each with its best setting: cross-validation
    on the training runs and validation choose, the test is shown but not used."""
    best = tuning_best(cs.tuning_study())
    names = {"baseline": "GP on $F_{cr}$", "h_t on/off input": "+ $h_t$ on/off", "linear trend": "+ linear trend",
             "GP on w_cr = F_cr / k": "GP on $w_{cr}$", "log inputs h, a, b": "+ log $h, a, b$", "all four": "all four"}
    labels = [names[v] for v in best["variant"]]
    x = np.arange(len(best))
    chosen = best.sort_values("select", ascending=False).iloc[0]
    base = best[best["variant"] == "baseline"].iloc[0]
    with plt.rc_context(ff.STYLE):
        fig, ax = plt.subplots(1, 2, figsize=(13.0, 3.9))
        for i, (metric, ylab) in enumerate((("R2", r"$R^2$ of $F_{cr}$"), ("MAPE", r"mean error of $F_{cr}$ [\%]"))):
            a = ax[i]
            scale = 100.0 if metric == "MAPE" else 1.0
            a.bar(x - 0.27, scale * best[f"cv_{metric}"], 0.27, color="#9fb8d3", label="cross-validation (training)")
            a.bar(x, scale * best[f"val_{metric}"], 0.27, color=ff.BLUE, label="validation")
            a.bar(x + 0.27, scale * best[f"test_{metric}"], 0.27, color="white", edgecolor=ff.RED, hatch="////", lw=0.8,
                  label="test (not used to choose)")
            k = list(best["variant"]).index(chosen["variant"])
            a.annotate("chosen", (x[k], 0), xytext=(0, -30), textcoords="offset points", ha="center", fontsize=9, color=ff.BLUE,
                       annotation_clip=False)
            a.set_xticks(x)
            a.set_xticklabels(labels, fontsize=9)
            a.set_ylabel(ylab)
            if metric == "R2":
                a.set_ylim(0, 1.0)
                a.legend(loc="upper left", fontsize=8.5)
                a.set_title(rf"(a) GP on $w_{{cr}}$ best: validation $R^2$ {base['val_R2']:.2f} $\to$ {chosen['val_R2']:.2f}")
            else:
                a.set_ylim(0, 85)
                a.set_title(rf"(b) test error {100 * base['test_MAPE']:.0f} $\to$ {100 * chosen['test_MAPE']:.0f}\,\%, "
                            r"cross-validation $R^2$ stays below 0.55")
        fig.tight_layout(w_pad=1.5)
        return _save(fig, "fig4b_tuning")


# ------------------------------------------------------------------------------------------------------------- training table
def training_table(ctx):
    """The fitted parameters of the two GPs: target, the setting chosen on validation, the variance s^2, the noise s_n^2 (fitted or
    fixed), the log marginal likelihood, the training mean and standard deviation of the log target, and the time to fit both."""
    from IPython.display import HTML, display
    model, m, df = ctx["model"], ctx["metrics"], ctx["df"]
    train = cs.split(df)[0]
    t0 = time.time()
    scatter = {n: m["noise_floor"][f"sd_log_{n}"] for n in cs.OUTPUTS}
    cs.CrSurrogate(m["features"], m["settings"], scatter).fit(train)
    seconds = time.time() - t0
    labels = dict(k_kN_mm="log k", w_cr_mm="log w_cr")
    head = ["GP", "ν", "noise", "s²", "s_n²", "log marginal likelihood", "mean of log y", "sd of log y", "parameters"]
    html = ["<table style='border-collapse:collapse;font-size:14px'><tr>"]
    for h in head:
        html.append(f"<th style='padding:3px 10px'>{h}</th>")
    html.append("</tr>")
    for name in cs.GP_OUTPUTS:
        gp = model.gps[name]
        kern = gp.kernel_
        s = m["settings"][name]
        fixed = s["noise"] == "FE scatter"
        n_par = 1 + len(model.features) + (0 if fixed else 1)
        cells = [labels[name], f"{s['nu']:g}", "fixed to the FE scatter" if fixed else "fitted", f"{kern.k1.k1.constant_value:.3g}",
                 f"{kern.k2.noise_level:.3g}", f"{gp.log_marginal_likelihood_value_:.1f}", f"{float(gp._y_train_mean):.3f}",
                 f"{float(gp._y_train_std):.3f}", f"{n_par}"]
        html.append("<tr>" + "".join(f"<td style='padding:3px 10px;text-align:center'>{c}</td>" for c in cells) + "</tr>")
    html.append("</table>")
    display(HTML("".join(html)))
    print(f"{len(train)} training runs, {len(model.features)} inputs; fitting both GPs again took {hms(seconds)}")


# ------------------------------------------------------------------------------------------------------------- Fig. 4 (other methods)
def fig_methods(ctx) -> Path:
    """R^2 and mean error of F_cr for other regression methods in place of the w_cr GP: cross-validation and validation choose,
    the test is shown but not used. Tree methods are piecewise constant (hatched names)."""
    t = cs.method_study().copy()
    t["select"] = 0.5 * (t["cv_R2"] + t["val_R2"])
    short = {"Gaussian process (chosen)": "GP\n(chosen)", "linear (ridge)": "linear", "quadratic (ridge)": "quadratic",
             "cubic, sparse (lasso)": "cubic\nsparse", "SVR (RBF kernel)": "SVR", "neural network (5 MLPs)": "neural\nnetwork",
             "k nearest neighbours": "nearest\nneighbours", "random forest": "random\nforest$^\dagger$", "gradient boosting": "gradient\nboosting$^\dagger$"}
    x = np.arange(len(t))
    gp = t.iloc[0]
    best = t.sort_values("select", ascending=False).iloc[0]
    with plt.rc_context(ff.STYLE):
        fig, ax = plt.subplots(2, 1, figsize=(12.5, 6.8), sharex=True)
        a = ax[0]
        a.bar(x - 0.27, t["cv_R2"], 0.27, color="#9fb8d3", label="cross-validation (training)")
        a.bar(x, t["val_R2"], 0.27, color=ff.BLUE, label="validation")
        a.bar(x + 0.27, t["test_R2"], 0.27, color="white", edgecolor=ff.RED, hatch="////", lw=0.8, label="test (not used to choose)")
        for i in range(len(t)):
            a.annotate(f"{t['select'].iloc[i]:.2f}", (x[i], max(0.0, t[["cv_R2", "val_R2"]].iloc[i].max())), xytext=(0, 4),
                       textcoords="offset points", ha="center", fontsize=8.5, color=ff.INK)
        a.axhline(0, color=ff.MUTED, lw=0.6)
        a.set_ylim(-0.45, 1.0)
        a.set_ylabel(r"$R^2$ of $F_{cr}$")
        a.legend(loc="upper right", fontsize=8.5, ncol=3)
        a.set_title(rf"(a) score $S$ above the bars: best {best['select']:.2f} ({best['method'].split(' (')[0]}), "
                    rf"GP {gp['select']:.2f}, no method above a cross-validated $R^2$ of {t['cv_R2'].max():.2f}")
        a = ax[1]
        a.bar(x - 0.27, 100 * t["cv_MAPE"], 0.27, color="#9fb8d3")
        a.bar(x, 100 * t["val_MAPE"], 0.27, color=ff.BLUE)
        a.bar(x + 0.27, 100 * t["test_MAPE"], 0.27, color="white", edgecolor=ff.RED, hatch="////", lw=0.8)
        a.set_ylabel(r"mean error of $F_{cr}$ [\%]")
        a.set_ylim(0, 80)
        a.set_xticks(x)
        a.set_xticklabels([short[m] for m in t["method"]], fontsize=9)
        lo = 100 * min(t["val_MAPE"].min(), t["test_MAPE"].min())
        hi = 100 * max(t["val_MAPE"].max(), t["test_MAPE"].max())
        a.set_title(rf"(b) mean error {lo:.0f}--{hi:.0f}\,\% on validation and test for every method. "
                    r"$^\dagger$ piecewise constant, not usable in the MDO")
        fig.tight_layout(h_pad=1.2)
        return _save(fig, "fig4c_methods")
