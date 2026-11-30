"""The report of the F-w surrogate (notebooks/fw_surrogate.ipynb): one function per figure, each notebook cell one call.

Every figure is set in LaTeX (the style of wbpipe.fw_figures), saved as PDF and PNG in runs/surrogate/fe_elastic/report/ and shown
from that PNG. Panel titles carry the finding with its numbers, computed here from the data, so a recalculation updates them.

    ctx = load()                 # FE files, surrogate, metrics, BO result (from disk; recalculate=True runs the three steps again)
    show(fig_problem(ctx))       # Fig. 1 ... Fig. 9
"""
from __future__ import annotations

import json
import math
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import fw_figures as ff
from . import fw_surrogate as fs
from .curve_gp import FEATURES

REPORT = fs.STAGE / "report_rupture"
Z90 = 1.6449                                   # the 5 % and 95 % quantiles of a normal distribution lie at mean -+ 1.6449 sd

SYMBOL = dict(a=r"$a$", b=r"$b$", gamma=r"$\gamma$", h=r"$h$", e_x=r"$e_x$", e_y=r"$e_y$", n_L=r"$n_L$", n_E=r"$n_E$", A_f=r"$A_f$",
              s_W=r"$s_W$", s_F=r"$s_F$", h_e=r"$h_e$", h_t=r"$h_t$")
UNIT = dict(a="mm", b="mm", gamma="rad", h="mm", e_x="mm", e_y="mm", n_L="", n_E="", A_f="", s_W="mm", s_F="mm", h_e="mm", h_t="mm")
DISCRETE = dict(n_L=[1, 2], n_E=[0, 1, 2, 3, 4, 5, 6], A_f=[1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
OUT = dict(k_kN_mm=r"$k$", F_cr_kN=r"$F_{cr}$", F_ru_kN=r"$F_{ru}$", F_end_kN=r"$F_{end}$")
OUT_UNIT = dict(k_kN_mm="kN/mm", F_cr_kN="kN", F_ru_kN="kN", F_end_kN="kN")
SET_COLOUR = dict(reference=ff.INK, screening=ff.BLUE, fill="#7fa9cf", validation="#e08a2c", test=ff.RED, noise="#5b8c5a")
WB20 = dict(a=120.0, b=330.0, gamma=0.524, h=15.0, e_x=40.0, e_y=20.0, n_L=1, n_E=0, A_f=1.0, s_W=12.7, s_F=12.7, h_e=0.0, h_t=0.0)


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
    import time
    from .timing import hms
    t0 = time.time()
    path = fn(ctx, **kwargs)
    show(path, width)
    print(f"run time {hms(time.time() - t0)}")


def _save(fig, name: str) -> Path:
    return ff._save(fig, name, REPORT)


# ------------------------------------------------------------------------------------------------------------- data
def load(recalculate: bool = False) -> dict:
    """Everything the report needs. recalculate=True writes the F-w files, fits the GPs and runs the BO again (minutes);
    otherwise all comes from disk."""
    if recalculate or not any(fs.FW.glob("*_*.json")):
        fs.write_fw_files()
    if recalculate or not (fs.FW / "surrogate.pkl").exists():
        fs.fit(fs.FW)
    if recalculate or not (fs.FW / "bo.json").exists():
        fs.optimise(fs.FW, n_candidates=3000)
    records = []
    for f in sorted(fs.FW.glob("*_*.json")):
        records.append(json.loads(f.read_text()))
    with open(fs.FW / "surrogate.pkl", "rb") as f:
        model = pickle.load(f)
    ctx = dict(df=fs.load_fw(fs.FW), model=model, records=records,
               metrics=json.loads((fs.FW / "metrics.json").read_text()), bo=json.loads((fs.FW / "bo.json").read_text()))
    ff._keep_minus()
    return ctx


def gp_band(model, name: str, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean, 5 % and 95 % of one scalar GP at the rows, in the units of the data (the GP works on the log)."""
    X = model.X(rows)
    mu, sd = model.gps[name].predict(X, return_std=True)
    return np.exp(mu), np.exp(mu - Z90 * sd), np.exp(mu + Z90 * sd)


def coverage(model, name: str, rows: pd.DataFrame) -> float:
    """The share of the FE values that lie inside the 5-95 % band of the GP (90 % if the band is right)."""
    values = rows[name].to_numpy(float)
    usable = np.isfinite(values) & (values > 0)
    _, lo, hi = gp_band(model, name, rows[usable])
    inside = (values[usable] >= lo) & (values[usable] <= hi)
    return float(np.mean(inside))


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


def _reference(ctx) -> tuple[pd.Series, dict]:
    df = ctx["df"]
    row = df[df["set"] == "reference"].iloc[0]
    rec = [r for r in ctx["records"] if r["set"] == "reference"][0]
    return row, rec["scalars"]


# ------------------------------------------------------------------------------------------------------------- key messages
def key_messages(ctx):
    """The opening table: question, answer with the numbers of the data, figure."""
    from IPython.display import HTML, display
    df, model, m, bo = ctx["df"], ctx["model"], ctx["metrics"], ctx["bo"]
    n_all = len(ctx["records"])
    n_ok = sum(1 for r in ctx["records"] if r["ok"])
    test = df[df["set"] == "test"]
    t = m["test"]
    lengths = model.gps["F_ru_kN"].kernel_.k1.k2.length_scale
    order = np.argsort(lengths)
    top = [model.features[i] for i in order[:2]]
    none = [model.features[i] for i in range(len(lengths)) if lengths[i] >= 49.9]
    gain = 100.0 * (bo["best_predicted"]["pred_F_ru_per_litre"] / bo["best_seen"]["F_ru_per_litre"] - 1.0)
    pred_test = gp_band(model, "F_ru_kN", test)[0]
    fe_test = test["F_ru_kN"].to_numpy(float)
    worst = 1.0
    for i in range(len(fe_test)):                      # the largest miss as a factor, too strong or too weak
        worst = max(worst, pred_test[i] / fe_test[i], fe_test[i] / pred_test[i])
    rows = [
        ("What was computed?", f"{n_all} module designs in the linear elastic FE model. {n_ok} ran, {n_all - n_ok} could not be built "
                               f"as FE models.", "1, 2"),
        ("How well is the stiffness k predicted?", f"Test error {100 * t['k_kN_mm']['MAPE']:.1f} % (R² {t['k_kN_mm']['R2']:.3f}).", "4"),
        ("How well is the rupture force F_ru predicted?",
         f"Test error {100 * t['F_ru_kN']['MAPE']:.0f} % (R² {t['F_ru_kN']['R2']:.2f}). {100 * coverage(model, 'F_ru_kN', test):.0f} % "
         f"of the test FE values lie inside the 5–95 % band. The worst test design is missed by a factor of {worst:.1f}.", "4, 7, 8"),
        ("Can the first cracking F_cr be predicted?",
         f"No. Test R² {t['F_cr_kN']['R2']:.2f}. The FE result itself changes by about "
         f"{100 * m['noise_floor']['sd_log_F_cr_kN']:.0f} % from one mesh to the next.", "4"),
        ("Which design variables set F_ru?", f"{' and '.join(top)} (shortest length scales). {', '.join(none)} have no effect.", "5, 6"),
        ("Does the optimisation find a better design?",
         f"No. Best predicted {bo['best_predicted']['pred_F_ru_per_litre']:.1f} kN/L against {bo['best_seen']['F_ru_per_litre']:.1f} kN/L "
         f"of the best FE run ({gain:+.1f} %). 5 designs are proposed for the next FE runs.", "9"),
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
    """The FE curve of WB2.0 with the four numbers the surrogate predicts."""
    row, s = _reference(ctx)
    k, F_cr, w_cr, F_ru, w_ru = s["k_kN_mm"], s["F_cr_kN"], s["w_cr_mm"], s["F_ru_kN"], s["w_ru_mm"]
    F_end, w_end = s["F_end_kN"], s["w_end_mm"]
    with plt.rc_context(ff.STYLE):
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        ax.plot(row["w"], row["F"], color=ff.INK, lw=1.4)
        # slope triangle of k
        w0, w1 = 0.25 * w_ru, 0.45 * w_ru
        ax.plot([w0, w1, w1], [k * w0, k * w0, k * w1], color=ff.BLUE, lw=1.0)
        ax.annotate(r"$k$", (w1, k * (w0 + w1) / 2), xytext=(6, 0), textcoords="offset points", va="center", color=ff.BLUE)
        # first rupture and end
        ax.plot(w_ru, F_ru, "o", color=ff.BLUE, ms=6)
        ax.annotate(r"first roving rupture $(w_{ru}, F_{ru})$", (w_ru, F_ru), xytext=(-10, 12), textcoords="offset points",
                    ha="right", color=ff.BLUE)
        ax.plot(w_end, F_end, "s", color=ff.BLUE, ms=5)
        ax.annotate(r"$(w_{end}, F_{end})$, $w_{end} = 1.5\,w_{ru}$", (w_end, F_end), xytext=(-10, 10), textcoords="offset points",
                    ha="right", color=ff.BLUE)
        w_mid = 0.5 * (w_ru + w_end)
        F_mid = float(np.interp(w_mid, row["w"], row["F"]))
        ax.annotate(r"rovings break one by one", (w_mid, F_mid), xytext=(-10, 12), textcoords="offset points", ha="right",
                    color=ff.MUTED)
        ax.set_xlabel(r"deflection $w$ [mm]")
        ax.set_ylabel(r"force $F$ [kN]")
        ax.set_xlim(0, 1.08 * w_end)
        ax.set_ylim(0, 1.15 * F_end)
        # inset: the first cracking happens at a fraction of a millimetre
        ins = ax.inset_axes([0.60, 0.10, 0.36, 0.33])
        w_small = np.linspace(0, 3 * w_cr, 40)
        F_small = F_cr + k * (w_small - w_cr)                      # the FE line near the origin (slope k through the cracking point)
        keep = F_small >= 0
        ins.plot(w_small[keep], F_small[keep], color=ff.INK, lw=1.2)
        ins.plot(w_cr, F_cr, "o", color=ff.BLUE, ms=5)
        ins.annotate(r"$(w_{cr}, F_{cr})$", (w_cr, F_cr), xytext=(-6, 6), textcoords="offset points", ha="right", color=ff.BLUE,
                     fontsize=9)
        ins.set_xlim(0, 3 * w_cr)
        ins.set_ylim(0, 3 * k * w_cr)
        ins.set_title(rf"first ${3 * w_cr:.1f}$ mm", fontsize=9)
        ins.tick_params(labelsize=8)
        ax.set_title(rf"WB2.0 (FE): $k = {k:.2f}$ kN/mm, $F_{{cr}} = {F_cr:.2f}$ kN, $F_{{ru}} = {F_ru:.0f}$ kN, "
                     rf"$F_{{end}} = {F_end:.0f}$ kN")
        return _save(fig, "fig1_problem")


# ------------------------------------------------------------------------------------------------------------- Fig. 2
def fig_data(ctx) -> Path:
    """(a) runs per set, (b) why designs failed, (c) all F-w curves."""
    df, records = ctx["df"], ctx["records"]
    sets = ["reference", "screening", "fill", "validation", "test", "noise"]
    ok_count = []
    fail_count = []
    for s in sets:
        ok_count.append(sum(1 for r in records if r["set"] == s and r["ok"]))
        fail_count.append(sum(1 for r in records if r["set"] == s and not r["ok"]))
    causes = {}
    for r in records:
        if not r["ok"]:
            c = _failure_cause(r.get("error", ""))
            causes[c] = causes.get(c, 0) + 1
    with plt.rc_context(ff.STYLE):
        fig, ax = plt.subplots(1, 3, figsize=(13.0, 3.9), gridspec_kw=dict(width_ratios=[1.0, 1.0, 1.3]))
        a = ax[0]
        y = np.arange(len(sets))
        a.barh(y, ok_count, color=ff.BLUE, label="ran")
        a.barh(y, fail_count, left=ok_count, color=ff.RED, label="not built")
        for i in range(len(sets)):
            a.annotate(f"{ok_count[i]} + {fail_count[i]}", (ok_count[i] + fail_count[i], y[i]), xytext=(4, 0),
                       textcoords="offset points", va="center", fontsize=9)
        a.set_yticks(y)
        a.set_yticklabels(sets)
        a.invert_yaxis()
        a.set_xlabel("designs")
        a.set_xlim(0, 1.25 * max(np.add(ok_count, fail_count)))
        a.legend(loc="lower right")
        a.set_title(rf"(a) {len(records)} designs, {sum(ok_count)} ran, {sum(fail_count)} not built")
        a = ax[1]
        names = sorted(causes, key=lambda c: -causes[c])
        a.barh(np.arange(len(names)), [causes[c] for c in names], color=ff.RED)
        a.set_yticks(np.arange(len(names)))
        a.set_yticklabels(names)
        a.invert_yaxis()
        a.set_xlabel("designs")
        a.set_title(rf"(b) why {sum(fail_count)} designs could not be built")
        a = ax[2]
        for _, r in df[df["set"] != "reference"].iterrows():
            a.plot(r["w"], r["F"], color=ff.BLUE, lw=0.5, alpha=0.35)
        ref = df[df["set"] == "reference"].iloc[0]
        a.plot(ref["w"], ref["F"], color=ff.INK, lw=1.6)
        a.plot([], [], color=ff.INK, lw=1.6, label="WB2.0")
        a.plot([], [], color=ff.BLUE, lw=0.8, label="other designs")
        a.legend(loc="upper left")
        a.set_xlabel(r"$w$ [mm]")
        a.set_ylabel(r"$F$ [kN]")
        a.set_xlim(0, None)
        a.set_ylim(0, None)
        a.set_title(rf"(c) $F_{{ru}}$ from {df['F_ru_kN'].min():.0f} to {df['F_ru_kN'].max():.0f} kN, "
                    rf"$w_{{ru}}$ from {df['w_ru_mm'].min():.0f} to {df['w_ru_mm'].max():.0f} mm")
        fig.tight_layout(w_pad=1.5)
        return _save(fig, "fig2_data")


# ------------------------------------------------------------------------------------------------------------- Fig. 3
def gp_slice(model, name: str, base: dict, feature: str, n: int = 60) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One input varied over its range, the others at ``base``: the input values, mean, 5 % and 95 % of the GP of ``name``."""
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
    """(a) the curves past the rupture on lined-up axes, (b) their principal shapes, (c) one GP along h."""
    df, model = ctx["df"], ctx["model"]
    train = df[df["set"].isin(fs.TRAIN_SETS)]
    S = np.stack(train["shape"].to_list())
    w_rel = train["w_rel"].iloc[0]
    centred = S - S.mean(axis=0)
    _, sv, _ = np.linalg.svd(centred, full_matrices=False)
    share = sv ** 2 / np.sum(sv ** 2)
    K = len(model.modes)
    with plt.rc_context(ff.STYLE):
        fig, ax = plt.subplots(1, 3, figsize=(13.0, 3.9))
        a = ax[0]
        for shape in S:
            a.plot(w_rel, shape, color=ff.BLUE, lw=0.5, alpha=0.35)
        a.plot(w_rel, model.mean_shape, color=ff.INK, lw=1.6, label="mean shape")
        a.plot([], [], color=ff.BLUE, lw=0.8, label=f"{len(S)} training runs")
        a.legend(loc="upper left")
        a.set_xlabel(r"$w / w_{ru}$")
        a.set_ylabel(r"$F / F_{ru}$")
        a.set_title(r"(a) past the rupture, all curves pass $(1, 1)$")
        a = ax[1]
        colours = [ff.BLUE, ff.RED, "#e08a2c", "#5b8c5a"]
        for k in range(K):
            a.plot(w_rel, model.modes[k], color=colours[k], marker="o", ms=3, label=rf"$\phi_{k + 1}$, {pct(100 * share[k])}")
        a.axhline(0, color=ff.MUTED, lw=0.6)
        a.legend(loc="lower left", fontsize=9)
        a.set_xlabel(r"$w / w_{ru}$")
        a.set_ylabel(r"principal shape $\phi_k$")
        a.set_title(rf"(b) {K} shapes explain {pct(100 * np.sum(share[:K]), 2)}")
        a = ax[2]
        x, mean, p05, p95 = gp_slice(model, "F_ru_kN", WB20, "h")
        a.fill_between(x, p05, p95, color=ff.BLUE, alpha=0.18, lw=0, label=r"GP 5--95\,\%")
        a.plot(x, mean, color=ff.BLUE, label="GP mean")
        row, s = _reference(ctx)
        a.plot(row["h"], s["F_ru_kN"], "o", mfc="white", mec=ff.INK, ms=6, label="FE of WB2.0")
        a.legend(loc="upper left")
        a.set_xlabel(r"plate thickness $h$ [mm]")
        a.set_ylabel(r"$F_{ru}$ [kN]")
        a.set_ylim(0, None)
        a.set_title(r"(c) GP of $F_{ru}$ along $h$, the rest at WB2.0")
        fig.tight_layout(w_pad=1.5)
        return _save(fig, "fig3_method")


# ------------------------------------------------------------------------------------------------------------- Fig. 4
def fig_accuracy(ctx) -> Path:
    """(a)-(d) GP against FE on the validation and test designs, (e) error against the FE scatter, (f) band coverage."""
    df, model, m = ctx["df"], ctx["model"], ctx["metrics"]
    parts = dict(validation=df[df["set"] == "validation"], test=df[df["set"] == "test"])
    marker = dict(validation="o", test="s")
    with plt.rc_context(ff.STYLE):
        fig, axes = plt.subplots(2, 3, figsize=(12.5, 8.2))
        panels = [axes[0, 0], axes[0, 1], axes[0, 2], axes[1, 0]]
        for i, name in enumerate(fs.SCALARS):
            a = panels[i]
            values = []
            for part, sub in parts.items():
                y_fe = sub[name].to_numpy(float)
                usable = np.isfinite(y_fe) & (y_fe > 0)
                mean, lo, hi = gp_band(model, name, sub[usable])
                a.errorbar(y_fe[usable], mean, yerr=[mean - lo, hi - mean], fmt=marker[part], ms=4, lw=0.6, capsize=0,
                           color=ff.BLUE if part == "validation" else ff.RED, mfc="white" if part == "test" else ff.BLUE,
                           alpha=0.85, label=part)
                values += list(y_fe[usable]) + list(mean)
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
            a.set_title(rf"({'abcd'[i]}) {sym}: test error {pct(100 * t['MAPE'])}, $R^2 = {t['R2']:.2f}$")
            if i == 0:
                a.legend(loc="upper left")
        # (e) mean error of the GP against the FE scatter between meshes
        a = axes[1, 1]
        x = np.arange(len(fs.SCALARS))
        val = [100 * m["validation"][n]["MAPE"] for n in fs.SCALARS]
        tst = [100 * m["test"][n]["MAPE"] for n in fs.SCALARS]
        scatter = [100 * m["noise_floor"][f"sd_log_{n}"] for n in fs.SCALARS]
        a.bar(x - 0.2, val, 0.4, color=ff.BLUE, label="validation")
        a.bar(x + 0.2, tst, 0.4, color=ff.RED, label="test")
        a.plot(x, scatter, "_", color=ff.INK, ms=26, mew=2.0)
        a.plot([], [], color=ff.INK, lw=2.0, label="FE mesh scatter")      # legend entry as a short line
        a.set_xticks(x)
        a.set_xticklabels([OUT[n] for n in fs.SCALARS])
        a.set_ylabel(r"mean error [\%]")
        a.set_ylim(0, 1.35 * max(max(val), max(tst)))
        a.legend(loc="upper left", ncol=3, fontsize=9, handlelength=1.2, columnspacing=0.8)
        a.set_title(r"(e) GP error against the FE scatter")
        # (f) the share of FE values inside the 5-95 % band
        a = axes[1, 2]
        cov_val = [100 * coverage(model, n, parts["validation"]) for n in fs.SCALARS]
        cov_tst = [100 * coverage(model, n, parts["test"]) for n in fs.SCALARS]
        a.bar(x - 0.2, cov_val, 0.4, color=ff.BLUE, label="validation")
        a.bar(x + 0.2, cov_tst, 0.4, color=ff.RED, label="test")
        a.axhline(90, color=ff.INK, lw=0.9, ls="--", label=r"90\,\% expected")
        a.set_xticks(x)
        a.set_xticklabels([OUT[n] for n in fs.SCALARS])
        a.set_ylim(0, 130)
        a.set_yticks([0, 20, 40, 60, 80, 100])
        a.set_ylabel(r"FE inside the band [\%]")
        a.legend(loc="upper left", ncol=3, fontsize=9, handlelength=1.2, columnspacing=0.8)
        a.set_title(r"(f) FE values inside the 5--95\,\% band")
        fig.tight_layout(h_pad=1.6, w_pad=1.5)
        return _save(fig, "fig4_accuracy")


# ------------------------------------------------------------------------------------------------------------- Fig. 5
def fig_relevance(ctx) -> Path:
    """The fitted length scale of every input in every scalar GP: short = the input matters, 50 = the bound = no effect."""
    model = ctx["model"]
    L = np.zeros((len(fs.SCALARS), len(model.features)))
    for i, name in enumerate(fs.SCALARS):
        L[i] = model.gps[name].kernel_.k1.k2.length_scale
    ru = list(fs.SCALARS).index("F_ru_kN")
    order = np.argsort(L[ru])
    with plt.rc_context(ff.STYLE):
        fig, ax = plt.subplots(figsize=(11.5, 3.3))
        relevance = 1.0 / L
        im = ax.imshow(np.log10(relevance), cmap="Blues", aspect="auto", vmin=np.log10(1 / 50), vmax=np.log10(1 / 0.5))
        for i in range(L.shape[0]):
            for j in range(L.shape[1]):
                text = r"--" if L[i, j] >= 49.9 else f"{L[i, j]:.1f}"
                dark = np.log10(relevance[i, j]) > 0.4 * np.log10(1 / 0.5)
                ax.text(j, i, text, ha="center", va="center", fontsize=9.5, color="white" if dark else ff.INK)
        ax.set_xticks(np.arange(len(model.features)))
        ax.set_xticklabels([SYMBOL[f] for f in model.features])
        ax.set_yticks(np.arange(len(fs.SCALARS)))
        ax.set_yticklabels([OUT[n] for n in fs.SCALARS])
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0)
        top = [SYMBOL[model.features[j]] for j in order[:2]]
        ax.set_title(rf"length scale $\ell_j$ of each input (short = strong effect, -- = bound 50 = no effect): "
                     rf"$F_{{ru}}$ is set by {top[0]} and {top[1]}")
        cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
        cb.set_label(r"$\log_{10}(1/\ell_j)$")
        fig.tight_layout()
        return _save(fig, "fig5_relevance")


# ------------------------------------------------------------------------------------------------------------- Fig. 6
def fig_slices(ctx, name: str = "F_ru_kN") -> Path:
    """The GP of one output along each input, the other inputs at WB2.0; the same y-axis in every panel, so a flat panel is an
    input without effect."""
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
                     r"mean over the range", y=1.0)
        fig.tight_layout(h_pad=1.2, w_pad=0.6)
        return _save(fig, f"fig6_slices_{name}")


# ------------------------------------------------------------------------------------------------------------- Fig. 7, 8
def check_tables(ctx) -> tuple[dict, dict]:
    """The saved validation and test designs (check/<set>_designs.csv) and their predictions next to the FE."""
    if not (fs.CHECK / "test_designs.csv").exists():
        fs.save_check_designs()
    designs = {}
    tables = {}
    for part in ("validation", "test"):
        designs[part] = pd.read_csv(fs.CHECK / f"{part}_designs.csv")
        tables[part] = fs.predict_table(ctx["model"], designs[part])
        tables[part].to_csv(fs.CHECK / f"{part}_predictions.csv", index=False)
    return designs, tables


def fig_check_curves(ctx) -> Path:
    designs, _ = check_tables(ctx)
    png = ff.check_curves_figure(designs, ctx["model"], ctx["df"], name="fig7_check_curves")
    return _copy_to_report(png)


def fig_check_parity(ctx) -> Path:
    _, tables = check_tables(ctx)
    png = ff.check_parity_figure(tables, name="fig8_check_parity")
    return _copy_to_report(png)


def _copy_to_report(png: Path) -> Path:
    import shutil
    REPORT.mkdir(parents=True, exist_ok=True)
    for ext in (".png", ".pdf"):
        shutil.copy(png.with_suffix(ext), REPORT / png.with_suffix(ext).name)
    return REPORT / png.name


# ------------------------------------------------------------------------------------------------------------- prediction
def predict(ctx, design: dict, name: str = "prediction") -> Path:
    """The outputs of one design: a table (mean and 5-95 % band) and its F-w figure (with the FE run if the design has one)."""
    from IPython.display import HTML, display
    model, df = ctx["model"], ctx["df"]
    p = fs.predict_design(model, design)
    html = ["<table style='border-collapse:collapse;font-size:14px'><tr><th style='text-align:left;padding:3px 10px'>output</th>"
            "<th style='padding:3px 10px'>mean</th><th style='padding:3px 10px'>5 %</th><th style='padding:3px 10px'>95 %</th></tr>"]
    labels = dict(k_kN_mm="stiffness k [kN/mm]", F_cr_kN="first cracking F_cr [kN]", F_ru_kN="first roving rupture F_ru [kN]",
                  F_end_kN="force at 1.5 w_ru, F_end [kN]")
    for n in fs.SCALARS:
        q = p[n]
        html.append(f"<tr><td style='text-align:left;padding:3px 10px'>{labels[n]}</td><td style='padding:3px 10px'>{q['mean']:.3g}</td>"
                    f"<td style='padding:3px 10px'>{q['p05']:.3g}</td><td style='padding:3px 10px'>{q['p95']:.3g}</td></tr>")
    w0, w1 = p["rupture_band"]["w_mm"]
    html.append(f"<tr><td style='text-align:left;padding:3px 10px'>rupture deflection w_ru [mm]</td>"
                f"<td style='padding:3px 10px'>{p['w_ru_mm']:.3g}</td><td style='padding:3px 10px'>{w0:.3g}</td>"
                f"<td style='padding:3px 10px'>{w1:.3g}</td></tr></table>")
    if p["outside"]:
        html.append(f"<p style='color:#cc071e'><b>Outside the DoE, the GP extrapolates:</b> {'; '.join(p['outside'])}</p>")
    display(HTML("".join(html)))
    same = df[(df[model.features] - pd.Series(design)[model.features]).abs().max(axis=1) < 1e-6]
    fe_run = same.iloc[0] if len(same) else None
    png = ff.design_figure(p, name, fe=fe_run)
    return _copy_to_report(png)


# ------------------------------------------------------------------------------------------------------------- Fig. 9
def fig_optimisation(ctx) -> Path:
    """(a) F_ru per litre of every FE run against its volume, the best predicted design and the 5 proposals with their bands,
    (b) where these designs lie inside the ranges of the inputs."""
    df, bo = ctx["df"], ctx["bo"]
    data = df[df["set"] != "noise"]
    J = data["F_ru_kN"].to_numpy(float) / data["volume_l"].to_numpy(float)
    best_seen = bo["best_seen"]
    best = bo["best_predicted"]
    proposals = bo["next_to_run"]
    with plt.rc_context(ff.STYLE):
        fig, ax = plt.subplots(1, 2, figsize=(13.0, 4.6), gridspec_kw=dict(width_ratios=[1.0, 1.25]))
        a = ax[0]
        a.plot(data["volume_l"], J, "o", color=ff.MUTED, ms=3.5, alpha=0.7, label=f"{len(data)} FE runs")
        a.plot(best_seen["volume_l"], best_seen["F_ru_per_litre"], "o", mfc="none", mec=ff.INK, ms=11, mew=1.4, label="best FE run")
        for i, q in enumerate([best] + proposals):
            mean = q["pred_F_ru_per_litre"]
            lo = mean * math.exp(-Z90 * q["sd_log"])
            hi = mean * math.exp(Z90 * q["sd_log"])
            is_best = i == 0
            a.errorbar(q["volume_l"], mean, yerr=[[mean - lo], [hi - mean]], fmt="*" if is_best else "D",
                       ms=11 if is_best else 5, color=ff.BLUE, mfc=ff.BLUE if is_best else "white", capsize=2, lw=0.9,
                       label=("best predicted" if is_best else ("5 proposals (largest EI)" if i == 1 else None)))
        a.set_xlabel(r"concrete volume $V$ [L]")
        a.set_ylabel(r"$F_{ru} / V$ [kN/L]")
        a.set_ylim(0, 92)
        a.legend(loc="upper left", ncol=2, fontsize=9.5)
        gain = 100.0 * (best["pred_F_ru_per_litre"] / best_seen["F_ru_per_litre"] - 1.0)
        a.set_title(rf"(a) best predicted {best['pred_F_ru_per_litre']:.1f} kN/L, best FE run "
                    rf"{best_seen['F_ru_per_litre']:.1f} kN/L (${gain:+.1f}$\,\%)")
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
        a.set_title(rf"(b) the best predicted design sits at a bound in {', '.join(edge)}")
        fig.tight_layout(w_pad=2.0)
        return _save(fig, "fig9_optimisation")
