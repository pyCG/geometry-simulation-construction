"""The report of the cracking surrogate with the M-k tool added (notebooks/mk_surrogate.ipynb): one function per figure, one call per cell.

User, 24 Nov 2026: "can you run the linear doe in the M-K tool and add it to the bayesian optimnization and do the same benchmark as you
did for the linear?". The data are in wbpipe.mk_features (M-k of every design) and wbpipe.mk_surrogate (variants, fit, methods, learning
curve, optimisation, check designs); the surrogate without M-k is wbpipe.cr_surrogate. Figures in LaTeX (wbpipe.fw_figures style), PDF and
PNG in runs/surrogate/fe_elastic/mk/report/. Panel titles carry the finding with its numbers, computed here.

    ctx = load()                     # from disk; recalculate=True runs the M-k and the benchmark again
    run(fig_mk_vs_fe, ctx)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from . import cr_surrogate as cs
from . import fw_figures as ff
from . import fw_report as fr
from . import mk_features as mf
from . import mk_surrogate as ms
from .timing import hms

REPORT = mf.MK / "report"
OUT = fr.OUT
OUT_UNIT = fr.OUT_UNIT
ORANGE = fr.ORANGE
SET_STYLE = dict(train=dict(marker="o", color="#9fb8d3", label="training"), validation=dict(marker="s", color=ff.BLUE, label="validation"),
                 test=dict(marker="^", color=ff.RED, label="test"))
NAMES = {"no M-k (as before)": "no M-k\n(as before)", "M-k inputs": "M-k\ninputs", "M-k mean": "M-k\nmean",
         "M-k inputs + mean": "M-k inputs\n+ mean", "M-k alone (2 inputs)": "M-k alone\n(2 inputs)",
         "F_cr: M-k inputs": "on $F_{cr}$:\nM-k inputs", "F_cr: M-k inputs + mean": "on $F_{cr}$: M-k\ninputs + mean"}


def run(fn, ctx, width: int = 980, **kwargs):
    t0 = time.time()
    out = fn(ctx, **kwargs)
    if isinstance(out, Path):
        fr.show(out, width)
    print(f"run time {hms(time.time() - t0)}")


def _save(fig, name: str) -> Path:
    return ff._save(fig, name, REPORT)


def load(recalculate: bool = False) -> dict:
    """Everything the report needs, from disk (recalculate=True: the M-k of every design and the whole benchmark again, about 10 min)."""
    import pickle
    if recalculate or not mf.DESIGNS_CSV.exists():
        mf.designs_table(recalculate=recalculate)
        mf.candidates_table(recalculate=recalculate)
    if recalculate or not (ms.OUT / "bo.json").exists():
        ms.run_all(recalculate)
    with open(ms.OUT / "surrogate.pkl", "rb") as f:
        models = pickle.load(f)
    ctx = dict(df=ms.load(), models=models, metrics=json.loads((ms.OUT / "metrics.json").read_text()),
               bo=json.loads((ms.OUT / "bo.json").read_text()), variants=ms.variant_study(), methods=ms.method_study(),
               methods_before=cs.method_study(), learning=ms.learning_curve(), check=pd.read_csv(ms.OUT / "check_designs.csv"),
               mk_designs=pd.read_csv(mf.DESIGNS_CSV),
               bo_fe=pd.read_csv(ms.BO_FE / "check.csv") if (ms.BO_FE / "check.csv").exists() else None)
    ff._keep_minus()
    return ctx


def _best_per_variant(table: pd.DataFrame, output: str) -> pd.DataFrame:
    """The best setting (nu, noise) of every variant of one output, by S = (R2_CV + R2_val) / 2, in the order of the variants."""
    t = table[table["output"] == output]
    best = t.sort_values("S", ascending=False).groupby("variant", sort=False).head(1)
    order = list(ms.VARIANTS if output == "F_cr" else ms.K_VARIANTS)
    best = best.assign(order=[order.index(v) for v in best["variant"]])
    return best.sort_values("order")


# ------------------------------------------------------------------------------------------------------------- key messages
def key_messages(ctx):
    """The findings in one table, every number from the results on disk."""
    from IPython.display import HTML, display
    m = ctx["metrics"]
    v, t = m["validation"], m["test"]
    v0, t0 = m["validation_without_mk"], m["test_without_mk"]
    mk = m["mk_alone"]
    lc = ctx["learning"]
    bo = ctx["bo"]
    d = ctx["df"]
    r_k = float(np.corrcoef(np.log(d["k_MK_kN_mm"]), np.log(d["k_kN_mm"]))[0, 1])
    r_f = float(np.corrcoef(np.log(d["F_cr_MK_kN"]), np.log(d["F_cr_kN"]))[0, 1])
    ratio_k = float(np.exp(np.median(np.log(d["k_kN_mm"] / d["k_MK_kN_mm"]))))
    ratio_f = float(np.exp(np.median(np.log(d["F_cr_kN"] / d["F_cr_MK_kN"]))))
    secs = float(ctx["mk_designs"]["seconds"].median())

    def lc_at(model, n, output="F_cr_kN"):
        s = lc[(lc["model"] == model) & (lc["output"] == output) & (lc["n"] == n)]
        return 100 * float(s["MAPE"].mean())

    rows = [
        ("M-k tool", f"{len(ctx['mk_designs'])} DoE designs and {bo['n_candidates']} candidates, {secs:.1f} s per design (median)"),
        ("M-k alone vs FE", f"k {1 / ratio_k:.1f}× too stiff (median), log correlation {r_k:.2f}; F_cr {1 / ratio_f:.1f}× too high, "
                            f"log correlation {r_f:.2f}; test error of M-k alone: k {100 * mk['test']['k']['MAPE']:.0f} %, "
                            f"F_cr {100 * mk['test']['F_cr']['MAPE']:.0f} %"),
        ("chosen with M-k", f"k: {m['chosen']['k']['variant']}; F_cr: {m['chosen']['F_cr']['variant']} "
                            f"(ν {m['chosen']['F_cr']['nu']:g}, noise {m['chosen']['F_cr']['noise']}), S {m['chosen']['F_cr']['S']:.2f} "
                            f"vs {m['without_mk']['F_cr']['S']:.2f} without M-k"),
        ("F_cr, validation", f"R² {v0['F_cr_kN']['R2']:.2f} → {v['F_cr_kN']['R2']:.2f}, mean error {100 * v0['F_cr_kN']['MAPE']:.0f} → "
                             f"{100 * v['F_cr_kN']['MAPE']:.0f} %"),
        ("F_cr, test (not used to choose)", f"R² {t0['F_cr_kN']['R2']:.2f} → {t['F_cr_kN']['R2']:.2f}, mean error "
                                            f"{100 * t0['F_cr_kN']['MAPE']:.0f} → {100 * t['F_cr_kN']['MAPE']:.0f} %, in band "
                                            f"{100 * t0['F_cr_kN']['coverage']:.0f} → {100 * t['F_cr_kN']['coverage']:.0f} %"),
        ("k, test", f"mean error {100 * t0['k_kN_mm']['MAPE']:.2f} → {100 * t['k_kN_mm']['MAPE']:.2f} %"),
        ("learning curve (F_cr)", f"60 runs: {lc_at('without M-k', 60):.0f} → {lc_at('with M-k', 60):.0f} %; 152 runs: "
                                  f"{lc_at('without M-k', 152):.0f} → {lc_at('with M-k', 152):.0f} % (validation + test)"),
        ("optimisation F_cr / V", f"best seen FE {bo['best_seen']['F_cr_per_litre']:.3f} kN/L; best predicted "
                                  f"{bo['without_mk']['best_predicted']['pred_F_cr_per_litre']:.3f} → "
                                  f"{bo['with_mk']['best_predicted']['pred_F_cr_per_litre']:.3f} kN/L; {bo['top50_shared']} of the top 50 "
                                  f"candidates shared, rank correlation {bo['rank_correlation']:.2f}"),
    ]
    chk = ctx.get("bo_fe")
    if chk is not None:
        parts = []
        for key in ("without_mk", "with_mk"):
            s = chk[(chk["bo"] == key) & chk["ok"]]
            ratio = s["FE_F_cr_per_litre"] / s["pred_F_cr_per_litre"]
            parts.append(f"{len(s)} of 5 solved, best FE {s['FE_F_cr_per_litre'].max():.3f} kN/L, FE/predicted "
                         f"{ratio.median():.2f} (median)")
        rows.append(("FE of the 5 BO proposals", " → ".join(parts)))
    html = ["<table style='border-collapse:collapse;font-size:14px'><tr><th style='text-align:left;padding:3px 10px'>"
            "</th><th style='text-align:left;padding:3px 10px'>without M-k → with M-k</th></tr>"]
    for a, b in rows:
        html.append(f"<tr><td style='text-align:left;padding:3px 10px'><b>{a}</b></td><td style='text-align:left;padding:3px 10px'>{b}</td></tr>")
    html.append("</table>")
    display(HTML("".join(html)))


# ------------------------------------------------------------------------------------------------------------- Fig. 1
def fig_mk_vs_fe(ctx) -> Path:
    """FE against M-k for k, F_cr and w_cr of every design with a cracking point, log axes, the 1:1 line and the median ratio."""
    d = ctx["df"]
    pairs = (("k_kN_mm", "k_MK_kN_mm"), ("F_cr_kN", "F_cr_MK_kN"), ("w_cr_mm", "w_cr_MK_mm"))
    with plt.rc_context(ff.STYLE):
        fig, ax = plt.subplots(1, 3, figsize=(13.0, 4.2))
        for i, (fe, mk) in enumerate(pairs):
            a = ax[i]
            for part, key in (("train", cs.TRAIN_SETS), ("validation", ("validation",)), ("test", ("test",))):
                s = d[d["set"].isin(key)]
                st = SET_STYLE[part]
                a.scatter(s[mk], s[fe], s=14, marker=st["marker"], color=st["color"], label=st["label"], lw=0)
            x = np.log(d[mk].to_numpy(float))
            y = np.log(d[fe].to_numpy(float))
            r = float(np.corrcoef(x, y)[0, 1])
            ratio = float(np.exp(np.median(y - x)))
            lo = float(np.exp(min(x.min(), y.min())) * 0.8)
            hi = float(np.exp(max(x.max(), y.max())) * 1.25)
            a.plot([lo, hi], [lo, hi], color=ff.INK, lw=0.8, label="FE = M-k")
            a.plot([lo, hi], [ratio * lo, ratio * hi], color=ff.MUTED, lw=0.8, ls="--", label=f"FE = {ratio:.2f} M-k (median)")
            a.set_xscale("log")
            a.set_yscale("log")
            fr._log_ticks(a.xaxis)
            fr._log_ticks(a.yaxis)
            a.set_xlim(lo, hi)
            a.set_ylim(lo, hi)
            a.set_aspect("equal")
            a.set_xlabel(f"M-k {OUT[fe]} [{OUT_UNIT[fe]}]")
            a.set_ylabel(f"FE {OUT[fe]} [{OUT_UNIT[fe]}]")
            a.set_title(f"({'abc'[i]}) {OUT[fe]}: log correlation {r:.2f}, FE/M-k {ratio:.2f}")
            if i == 0:
                a.legend(loc="upper left", fontsize=8)
        fig.tight_layout(w_pad=1.5)
        return _save(fig, "fig1_mk_vs_fe")


# ------------------------------------------------------------------------------------------------------------- Fig. 2
def fig_variants(ctx) -> Path:
    """R^2 and mean error of F_cr for every variant (best setting): CV and validation choose, the test is shown."""
    best = _best_per_variant(ctx["variants"], "F_cr")
    x = np.arange(len(best))
    top = best.sort_values("S", ascending=False).iloc[0]
    base = best[best["variant"] == "no M-k (as before)"].iloc[0]
    with plt.rc_context(ff.STYLE):
        fig, ax = plt.subplots(2, 1, figsize=(12.5, 6.8), sharex=True)
        for i, (metric, ylab) in enumerate((("R2", r"$R^2$ of $F_{cr}$"), ("MAPE", r"mean error of $F_{cr}$ [\%]"))):
            a = ax[i]
            scale = 100.0 if metric == "MAPE" else 1.0
            a.bar(x - 0.27, scale * best[f"cv_{metric}"], 0.27, color="#9fb8d3", label="cross-validation (training)")
            a.bar(x, scale * best[f"val_{metric}"], 0.27, color=ff.BLUE, label="validation")
            a.bar(x + 0.27, scale * best[f"test_{metric}"], 0.27, color="white", edgecolor=ff.RED, hatch="////", lw=0.8,
                  label="test (not used to choose)")
            if metric == "R2":
                for j in range(len(best)):
                    a.annotate(f"{best['S'].iloc[j]:.2f}", (x[j], max(0.0, best[['cv_R2', 'val_R2']].iloc[j].max())), xytext=(0, 4),
                               textcoords="offset points", ha="center", fontsize=8.5)
                a.axhline(0, color=ff.MUTED, lw=0.6)
                a.set_ylim(min(-0.2, float(best[["cv_R2", "val_R2", "test_R2"]].min().min()) - 0.05), 1.0)
                a.legend(loc="upper left", fontsize=8.5, ncol=3)
                a.set_title(rf"(a) score $S$ above the bars: chosen ({NAMES[top['variant']].replace(chr(10), ' ')}) {top['S']:.2f}, "
                            rf"without M-k {base['S']:.2f}")
            else:
                a.set_ylim(0, 85)
                a.set_title(rf"(b) test error {100 * base['test_MAPE']:.0f}\,\% without M-k, {100 * top['test_MAPE']:.0f}\,\% chosen")
            a.set_ylabel(ylab)
        k = list(best["variant"]).index(top["variant"])
        ax[1].annotate("chosen", (x[k], 0), xytext=(0, -42), textcoords="offset points", ha="center", fontsize=9, color=ff.BLUE,
                       annotation_clip=False)
        ax[1].set_xticks(x)
        ax[1].set_xticklabels([NAMES[v] for v in best["variant"]], fontsize=9)
        fig.tight_layout(h_pad=1.2)
        return _save(fig, "fig2_variants")


# ------------------------------------------------------------------------------------------------------------- Fig. 3
def fig_accuracy(ctx) -> Path:
    """GP against FE for F_cr on the validation and test designs, without and with M-k, 5-95 % bars."""
    d = ctx["df"]
    m = ctx["metrics"]
    held = d[d["set"].isin(("validation", "test"))]
    with plt.rc_context(ff.STYLE):
        fig, ax = plt.subplots(1, 2, figsize=(11.0, 4.9))
        lo = float(held["F_cr_kN"].min()) * 0.5
        hi = float(held["F_cr_kN"].max()) * 2.0
        for i, (label, key) in enumerate((("without M-k", "without_mk"), ("with M-k", "with_mk"))):
            a = ax[i]
            model = ctx["models"][key]
            for part in ("validation", "test"):
                s = held[held["set"] == part]
                mu, sd = model.mean_sd(s, "F_cr_kN")
                st = SET_STYLE[part]
                y = s["F_cr_kN"].to_numpy(float)
                p = np.exp(mu)
                err = np.vstack([p - np.exp(mu - fr.Z90 * sd), np.exp(mu + fr.Z90 * sd) - p])
                a.errorbar(y, p, yerr=err, fmt=st["marker"], color=st["color"], ms=5, lw=0.7, capsize=0, label=st["label"])
            a.plot([lo, hi], [lo, hi], color=ff.INK, lw=0.8)
            a.set_xscale("log")
            a.set_yscale("log")
            fr._log_ticks(a.xaxis)
            fr._log_ticks(a.yaxis)
            a.set_xlim(lo, hi)
            a.set_ylim(lo, hi)
            a.set_aspect("equal")
            a.set_xlabel(r"FE $F_{cr}$ [kN]")
            a.set_ylabel(r"GP $F_{cr}$ [kN], 5--95\,\% band")
            v = m["validation" if key == "with_mk" else "validation_without_mk"]["F_cr_kN"]
            t = m["test" if key == "with_mk" else "test_without_mk"]["F_cr_kN"]
            a.set_title(rf"({'ab'[i]}) {label}: $R^2$ val {v['R2']:.2f}, test {t['R2']:.2f}; error {100 * v['MAPE']:.0f} / {100 * t['MAPE']:.0f}\,\%")
            a.legend(loc="upper left", fontsize=8.5)
        fig.tight_layout(w_pad=2.0)
        return _save(fig, "fig3_accuracy")


# ------------------------------------------------------------------------------------------------------------- Fig. 4
def fig_methods(ctx) -> Path:
    """Score S = (R2_CV + R2_val) / 2 and test R^2 of F_cr per method, without M-k (cr_surrogate.method_study) and with the inputs and
    the target of the chosen M-k variant."""
    a_t = ctx["methods_before"].copy()
    a_t["S"] = 0.5 * (a_t["cv_R2"] + a_t["val_R2"])
    b_t = ctx["methods"]
    short = {"Gaussian process (chosen)": "GP", "linear (ridge)": "linear", "quadratic (ridge)": "quadratic",
             "cubic, sparse (lasso)": "cubic\nsparse", "SVR (RBF kernel)": "SVR", "neural network (5 MLPs)": "neural\nnetwork",
             "k nearest neighbours": "nearest\nneighbours", "random forest": "random\nforest$^\\dagger$",
             "gradient boosting": "gradient\nboosting$^\\dagger$"}
    x = np.arange(len(b_t))
    best_b = b_t.sort_values("S", ascending=False).iloc[0]
    with plt.rc_context(ff.STYLE):
        fig, ax = plt.subplots(2, 1, figsize=(12.5, 6.6), sharex=True)
        for i, (col, ylab) in enumerate((("S", r"score $S$ of $F_{cr}$"), ("test_R2", r"test $R^2$ of $F_{cr}$"))):
            a = ax[i]
            a.bar(x - 0.2, a_t[col], 0.4, color="white", edgecolor=ff.MUTED, hatch="////", lw=0.8, label="without M-k")
            a.bar(x + 0.2, b_t[col], 0.4, color=ff.BLUE, label="with M-k")
            a.axhline(0, color=ff.MUTED, lw=0.6)
            a.set_ylim(min(-0.4, float(min(a_t[col].min(), b_t[col].min())) - 0.05), 1.0)
            a.set_ylabel(ylab)
            if i == 0:
                a.legend(loc="upper right", fontsize=8.5, ncol=2)
                gain = float((b_t["S"].to_numpy() - a_t["S"].to_numpy()).mean())
                a.set_title(rf"(a) M-k raises $S$ by {gain:+.2f} on average; best with M-k: {best_b['method'].split(' (')[0]} {best_b['S']:.2f}")
            else:
                a.set_title(r"(b) test (not used to choose). $^\dagger$ piecewise constant, not usable in the MDO")
        ax[1].set_xticks(x)
        ax[1].set_xticklabels([short[mm] for mm in b_t["method"]], fontsize=9)
        fig.tight_layout(h_pad=1.2)
        return _save(fig, "fig4_methods")


# ------------------------------------------------------------------------------------------------------------- Fig. 5
def fig_learning(ctx) -> Path:
    """Mean error and R^2 of F_cr, and mean error of k, against the training runs, with and without M-k (same subsets)."""
    lc = ctx["learning"]
    nf = ctx["metrics"]["noise_floor"]
    style = {"without M-k": dict(color=ff.MUTED, ls="--", marker="o"), "with M-k": dict(color=ff.RED, ls="-", marker="s")}
    panels = (("F_cr_kN", "MAPE", r"mean error of $F_{cr}$ [\%]"), ("F_cr_kN", "R2", r"$R^2$ of $F_{cr}$"),
              ("k_kN_mm", "MAPE", r"mean error of $k$ [\%]"))
    from matplotlib.ticker import NullFormatter
    with plt.rc_context(ff.STYLE):
        fig, ax = plt.subplots(1, 3, figsize=(13.0, 4.0))
        for i, (out, metric, ylab) in enumerate(panels):
            a = ax[i]
            for label, st in style.items():
                g = lc[(lc["model"] == label) & (lc["output"] == out)].groupby("n")[metric]
                n = np.array(sorted(g.groups))
                scale = 100.0 if metric == "MAPE" else 1.0
                mean = scale * g.mean().to_numpy()
                sd = scale * g.std().fillna(0.0).to_numpy()
                a.fill_between(n, mean - sd, mean + sd, color=st["color"], alpha=0.12, lw=0)
                a.plot(n, mean, color=st["color"], ls=st["ls"], marker=st["marker"], ms=4, label=label)
            a.set_xscale("log")
            a.xaxis.set_minor_formatter(NullFormatter())
            a.set_xticks([20, 40, 80, 152])
            a.set_xticklabels(["20", "40", "80", "152"])
            a.set_xlabel("training runs")
            a.set_ylabel(ylab)
            if metric == "MAPE":
                a.set_yscale("log")
                fr._log_ticks(a.yaxis)
                a.axhline(100 * nf[f"sd_log_{out}"], color=ff.INK, lw=0.8, ls=":", label="FE mesh scatter")
            else:
                a.axhline(0, color=ff.MUTED, lw=0.6)
                a.set_ylim(-0.6, 1.0)
            a.legend(loc="best", fontsize=8.5)

        def at(model, out, metric, n):
            s = lc[(lc["model"] == model) & (lc["output"] == out) & (lc["n"] == n)]
            return float(s[metric].mean())

        ax[0].set_title(rf"(a) $F_{{cr}}$ at 60 runs: {100 * at('without M-k', 'F_cr_kN', 'MAPE', 60):.0f} $\to$ "
                        rf"{100 * at('with M-k', 'F_cr_kN', 'MAPE', 60):.0f}\,\%, at 152: {100 * at('without M-k', 'F_cr_kN', 'MAPE', 152):.0f} "
                        rf"$\to$ {100 * at('with M-k', 'F_cr_kN', 'MAPE', 152):.0f}\,\%")
        ax[1].set_title(rf"(b) $R^2$ at 152 runs: {at('without M-k', 'F_cr_kN', 'R2', 152):.2f} $\to$ {at('with M-k', 'F_cr_kN', 'R2', 152):.2f}")
        ax[2].set_title(rf"(c) $k$ at 20 runs: {100 * at('without M-k', 'k_kN_mm', 'MAPE', 20):.1f} $\to$ "
                        rf"{100 * at('with M-k', 'k_kN_mm', 'MAPE', 20):.1f}\,\%")
        fig.tight_layout(w_pad=1.5)
        return _save(fig, "fig5_learning")


# ------------------------------------------------------------------------------------------------------------- Fig. 6
def fig_optimisation(ctx) -> Path:
    """(a) predicted F_cr / V of every candidate without and with M-k; (b) the five next runs (largest EI) of each, F_cr / V against V."""
    bo = ctx["bo"]
    p0 = np.array(bo["without_mk_pred"])
    p1 = np.array(bo["with_mk_pred"])
    C = pd.read_csv(mf.CANDIDATES_CSV)
    C = C[C["F_cr_MK_kN"].notna() & C["k_MK_kN_mm"].notna()].reset_index(drop=True)
    d = ctx["df"]
    data = d[d["set"] != "noise"]
    with plt.rc_context(ff.STYLE):
        fig, ax = plt.subplots(1, 2, figsize=(12.0, 4.6))
        a = ax[0]
        a.scatter(p0, p1, s=4, color=ff.MUTED, alpha=0.5, lw=0, label=f"{len(p0)} candidates")
        lo, hi = float(min(p0.min(), p1.min())) * 0.9, float(max(p0.max(), p1.max())) * 1.1
        a.plot([lo, hi], [lo, hi], color=ff.INK, lw=0.8)
        b0 = bo["without_mk"]["best_predicted"]
        b1 = bo["with_mk"]["best_predicted"]
        a.axhline(bo["best_seen"]["F_cr_per_litre"], color=ff.RED, lw=0.8, ls=":", label="best FE run")
        a.axvline(bo["best_seen"]["F_cr_per_litre"], color=ff.RED, lw=0.8, ls=":")
        a.set_xlim(lo, hi)
        a.set_ylim(lo, hi)
        a.set_xlabel(r"predicted $F_{cr}/V$ without M-k [kN/l]")
        a.set_ylabel(r"predicted $F_{cr}/V$ with M-k [kN/l]")
        a.set_title(rf"(a) rank correlation {bo['rank_correlation']:.2f}; {bo['top50_shared']} of the top 50 shared")
        a.legend(loc="upper left", fontsize=8.5)
        a = ax[1]
        a.scatter(data["volume_l"], data["F_cr_kN"] / data["volume_l"], s=10, color="#9fb8d3", lw=0, label="FE runs")
        for key, st, lab in (("without_mk", dict(marker="o", color=ff.MUTED), "next runs without M-k"),
                             ("with_mk", dict(marker="s", color=ff.RED), "next runs with M-k")):
            nxt = pd.DataFrame(bo[key]["next_to_run"])
            a.scatter(nxt["volume_l"], nxt["pred_F_cr_per_litre"], s=40, facecolor="none", edgecolor=st["color"], marker=st["marker"],
                      lw=1.2, label=lab)
        a.scatter([b0["volume_l"]], [b0["pred_F_cr_per_litre"]], marker="*", s=120, color=ff.MUTED, label="best predicted without M-k")
        a.scatter([b1["volume_l"]], [b1["pred_F_cr_per_litre"]], marker="*", s=120, color=ff.RED, label="best predicted with M-k")
        chk = ctx.get("bo_fe")
        title_fe = ""
        if chk is not None:
            for key, st, lab in (("without_mk", dict(marker="o", color=ff.MUTED), "FE of the next runs without M-k"),
                                 ("with_mk", dict(marker="s", color=ff.RED), "FE of the next runs with M-k")):
                s = chk[(chk["bo"] == key) & chk["ok"]]
                for _, r in s.iterrows():
                    a.plot([r["volume_l"], r["volume_l"]], [r["pred_F_cr_per_litre"], r["FE_F_cr_per_litre"]], color=st["color"], lw=0.7, ls=":")
                a.scatter(s["volume_l"], s["FE_F_cr_per_litre"], s=40, color=st["color"], marker=st["marker"], label=lab)
            best = {k: chk[(chk["bo"] == k) & chk["ok"]]["FE_F_cr_per_litre"].max() for k in ("without_mk", "with_mk")}
            title_fe = "\n" + rf"FE of the proposals: best {best['without_mk']:.3f} without, {best['with_mk']:.3f} with M-k"
        a.set_xscale("log")
        fr._log_ticks(a.xaxis)
        a.set_xlabel(r"concrete volume $V$ [l]")
        a.set_ylabel(r"$F_{cr}/V$ [kN/l]")
        a.set_title(rf"(b) predicted best {b0['pred_F_cr_per_litre']:.3f} / {b1['pred_F_cr_per_litre']:.3f} kN/l (without / with M-k), "
                    rf"best DoE run {bo['best_seen']['F_cr_per_litre']:.3f}" + title_fe, fontsize=9)
        a.legend(loc="upper right", fontsize=7.5)
        fig.tight_layout(w_pad=2.0)
        return _save(fig, "fig6_optimisation")


# ------------------------------------------------------------------------------------------------------------- tables
def check_table(ctx):
    """The 10 check designs of the cracking surrogate: FE, M-k, and the GP without and with M-k (error, inside the 5-95 % band)."""
    from IPython.display import HTML, display
    t = ctx["check"]
    head = ["set", "design", "FE F_cr [kN]", "M-k F_cr [kN]", "without M-k [kN]", "error", "in band", "with M-k [kN]", "error", "in band"]
    html = ["<table style='border-collapse:collapse;font-size:14px'><tr>"]
    for h in head:
        html.append(f"<th style='padding:3px 10px'>{h}</th>")
    html.append("</tr>")
    for _, r in t.iterrows():
        cells = [r["set"], r["uid"], f"{r['FE_F_cr_kN']:.3f}", f"{r['MK_F_cr_kN']:.3f}",
                 f"{r['without_mk_F_cr_kN']:.3f}", f"{r['without_mk_err_%']:+.0f} %", "yes" if r["without_mk_in_band"] else "no",
                 f"{r['with_mk_F_cr_kN']:.3f}", f"{r['with_mk_err_%']:+.0f} %", "yes" if r["with_mk_in_band"] else "no"]
        html.append("<tr>" + "".join(f"<td style='padding:3px 10px;text-align:center'>{c}</td>" for c in cells) + "</tr>")
    html.append("</table>")
    display(HTML("".join(html)))
    print(f"inside the band: without M-k {int(t['without_mk_in_band'].sum())}/{len(t)}, with M-k {int(t['with_mk_in_band'].sum())}/{len(t)}")


def variants_table(ctx, output: str = "k"):
    """Best setting of every variant of one output (k or F_cr): CV, validation and test R^2 and mean error, S."""
    from IPython.display import HTML, display
    best = _best_per_variant(ctx["variants"], output)
    cols = ["variant", "nu", "noise", "cv_R2", "val_R2", "test_R2", "cv_MAPE", "val_MAPE", "test_MAPE", "S"]
    t = best[cols].copy()
    for c in ("cv_MAPE", "val_MAPE", "test_MAPE"):
        t[c] = (100 * t[c]).map(lambda v: f"{v:.2f} %" if output == "k" else f"{v:.0f} %")
    for c in ("cv_R2", "val_R2", "test_R2", "S"):
        t[c] = t[c].map(lambda v: f"{v:.4f}" if output == "k" else f"{v:.2f}")
    display(HTML(t.to_html(index=False)))


def bo_fe_table(ctx):
    """The five next runs of each optimisation solved with the linear elastic FE: predicted F_cr / V, its 5-95 % band, the FE value."""
    from IPython.display import HTML, display
    t = ctx["bo_fe"]
    if t is None:
        print("the proposals are not solved yet: mk_surrogate.bo_check()")
        return
    head = ["BO", "rank", "h [mm]", "n_E", "h_e [mm]", "h_t [mm]", "V [l]", "predicted F_cr/V", "5–95 %", "FE F_cr/V", "FE/predicted", "in band"]
    html = ["<table style='border-collapse:collapse;font-size:14px'><tr>"]
    for h in head:
        html.append(f"<th style='padding:3px 10px'>{h}</th>")
    html.append("</tr>")
    for _, r in t.iterrows():
        fe = f"{r['FE_F_cr_per_litre']:.3f}" if r["ok"] else f"failed: {r['error']}"
        ratio = f"{r['FE_F_cr_per_litre'] / r['pred_F_cr_per_litre']:.2f}" if r["ok"] else ""
        cells = ["with M-k" if r["bo"] == "with_mk" else "without M-k", int(r["rank"]) + 1, f"{r['h']:.1f}", int(r["n_E"]), f"{r['h_e']:.1f}",
                 f"{r['h_t']:.1f}", f"{r['volume_l']:.1f}", f"{r['pred_F_cr_per_litre']:.3f}", f"{r['p05']:.3f}–{r['p95']:.3f}", fe, ratio,
                 "yes" if r["in_band"] else "no"]
        html.append("<tr>" + "".join(f"<td style='padding:3px 10px;text-align:center'>{c}</td>" for c in cells) + "</tr>")
    html.append("</table>")
    display(HTML("".join(html)))
    print("F_cr / V in kN per litre; V is the flat-pattern volume h x area (without the thickenings h_e, h_t), as in the objective")


# ------------------------------------------------------------------------------------------------------------- Figs. 7-8: M-k as the data
def load_geo() -> dict:
    """The benchmark on M-k data (wbpipe.mk_geo): one-layer geometry DoE with its M-k values, the GP of each output, the methods and the
    learning curves, and the same-designs study on the 13-input DoE."""
    from . import mk_geo as mg
    d = mg.data()
    train, val, tst = mg.split(d)
    best = json.loads((mg.OUT / "chosen.json").read_text())
    gps = {}
    for name in mg.OUTPUTS:
        gps[name] = mg.fit_gp(train, name, best[name])
    return dict(data=d, train=train, val=val, test=tst, gps=gps, best=best, methods=pd.read_csv(mg.OUT / "methods.csv"),
                learning=pd.read_csv(mg.OUT / "learning_curve.csv"), same=mg.same_designs_study(), mg=mg)


def fig_mk_data(ctx) -> Path:
    """(a) GP against M-k for F_cr on the 25 validation and 25 test designs of the one-layer DoE (6 inputs); (b) mean error of F_cr against
    the training runs: M-k data with 6 and 13 inputs, FE data with 13 inputs; (c) test error with all training runs, the same 13-input
    designs and GP, M-k or FE as the data."""
    g = ctx.setdefault("geo", load_geo())
    mg = g["mg"]
    from matplotlib.ticker import NullFormatter
    with plt.rc_context(ff.STYLE):
        fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.3))
        a = ax[0]
        gp = g["gps"]["F_cr_MK_kN"]
        for part in ("validation", "test"):
            s = g["val"] if part == "validation" else g["test"]
            mu, sd = gp.predict(mg.X(s), return_std=True)
            st = SET_STYLE[part]
            a.scatter(s["F_cr_MK_kN"], np.exp(mu), s=18, marker=st["marker"], color=st["color"], label=st["label"], lw=0)
        y = pd.concat([g["val"], g["test"]])["F_cr_MK_kN"]
        lo, hi = float(y.min()) * 0.8, float(y.max()) * 1.25
        a.plot([lo, hi], [lo, hi], color=ff.INK, lw=0.8)
        a.set_xscale("log")
        a.set_yscale("log")
        fr._log_ticks(a.xaxis)
        fr._log_ticks(a.yaxis)
        a.set_xlim(lo, hi)
        a.set_ylim(lo, hi)
        a.set_aspect("equal")
        a.set_xlabel(r"M-k $F_{cr}$ [kN]")
        a.set_ylabel(r"GP $F_{cr}$ [kN]")
        t = g["best"]
        sc = mg.score(gp, g["test"], "F_cr_MK_kN")
        a.set_title(rf"(a) 6 inputs, {len(g['train'])} runs: test error {100 * sc['MAPE']:.1f}\,\%, $R^2 > 0.999$")
        a.legend(loc="upper left", fontsize=8.5)
        a = ax[1]
        lc = g["learning"]
        sub = lc[lc["output"] == "F_cr_MK_kN"].groupby("n")["MAPE"]
        same = g["same"]
        curves = [("M-k data, 6 inputs", sub.mean(), sub.std().fillna(0.0), ff.BLUE, "s", "-")]
        for source, colour, marker, ls in (("M-k", ORANGE, "^", "-"), ("FE", ff.RED, "o", "--")):
            q = same[(same["source"] == source) & (same["output"] == "F_cr") & (same["part"] == "validation + test")].groupby("n")["MAPE"]
            curves.append((f"{source} data, 13 inputs", q.mean(), q.std().fillna(0.0), colour, marker, ls))
        for label, mean, sd, colour, marker, ls in curves:
            n = mean.index.to_numpy()
            a.fill_between(n, 100 * (mean - sd), 100 * (mean + sd), color=colour, alpha=0.12, lw=0)
            a.plot(n, 100 * mean, color=colour, marker=marker, ms=4, ls=ls, label=label)
        a.set_xscale("log")
        a.set_yscale("log")
        fr._log_ticks(a.yaxis)
        a.xaxis.set_minor_formatter(NullFormatter())
        a.set_xticks([20, 40, 80, 152])
        a.set_xticklabels(["20", "40", "80", "152"])
        a.set_xlabel("training runs")
        a.set_ylabel(r"mean error of $F_{cr}$ on validation + test [\%]")
        a.legend(loc="center right", fontsize=8.5)
        fe40 = 100 * same[(same["source"] == "FE") & (same["output"] == "F_cr") & (same["part"] == "validation + test") & (same["n"] == 152)]["MAPE"].mean()
        a.set_title(rf"(b) M-k: 1\,\% from 40 runs (6 inputs); FE: {fe40:.0f}\,\% at 152 runs", fontsize=9.5)
        a = ax[2]
        full = same[same["part"] == "test"]
        labels = []
        vals = []
        colours = []
        for out, sym in (("F_cr", r"$F_{cr}$"), ("k", r"$k$")):
            for source, colour in (("M-k", ORANGE), ("FE", ff.RED)):
                r = full[(full["source"] == source) & (full["output"] == out)].iloc[0]
                labels.append(f"{sym}\n{source} data")
                vals.append(100 * r["MAPE"])
                colours.append(colour)
        x = np.arange(len(vals))
        a.bar(x, vals, 0.6, color=colours)
        for i, v in enumerate(vals):
            a.annotate(f"{v:.1f}\\,\\%", (x[i], v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
        a.set_xticks(x)
        a.set_xticklabels(labels, fontsize=9)
        a.set_yscale("log")
        fr._log_ticks(a.yaxis)
        a.set_ylim(0.2, 100)
        a.set_ylabel(r"test error, 152 runs, 13 inputs [\%]")
        a.set_title(rf"(c) same designs and GP: $F_{{cr}}$ {vals[0]:.1f}\,\% on M-k, {vals[1]:.0f}\,\% on FE data")
        fig.tight_layout(w_pad=1.5)
        return _save(fig, "fig7_mk_data")


def fig_mk_data_methods(ctx) -> Path:
    """R^2 of F_cr for every method on the M-k data of the one-layer DoE (6 inputs): CV, validation, test."""
    g = ctx.setdefault("geo", load_geo())
    t = g["methods"]
    short = {"Gaussian process (chosen)": "GP", "linear (ridge)": "linear", "quadratic (ridge)": "quadratic",
             "cubic, sparse (lasso)": "cubic\nsparse", "SVR (RBF kernel)": "SVR", "neural network (5 MLPs)": "neural\nnetwork",
             "k nearest neighbours": "nearest\nneighbours", "random forest": "random\nforest$^\\dagger$",
             "gradient boosting": "gradient\nboosting$^\\dagger$"}
    x = np.arange(len(t))
    with plt.rc_context(ff.STYLE):
        fig, ax = plt.subplots(2, 1, figsize=(12.5, 6.2), sharex=True)
        a = ax[0]
        a.bar(x - 0.27, t["cv_R2"], 0.27, color="#9fb8d3", label="cross-validation (training)")
        a.bar(x, t["val_R2"], 0.27, color=ff.BLUE, label="validation")
        a.bar(x + 0.27, t["test_R2"], 0.27, color="white", edgecolor=ff.RED, hatch="////", lw=0.8, label="test")
        a.set_ylim(0.7, 1.005)
        a.set_ylabel(r"$R^2$ of $F_{cr}$")
        a.set_title(rf"(a) M-k data, 6 inputs: every method above $R^2$ = {t[['cv_R2', 'val_R2', 'test_R2']].min().min():.2f}")
        a = ax[1]
        a.bar(x - 0.27, 100 * t["cv_MAPE"], 0.27, color="#9fb8d3")
        a.bar(x, 100 * t["val_MAPE"], 0.27, color=ff.BLUE)
        a.bar(x + 0.27, 100 * t["test_MAPE"], 0.27, color="white", edgecolor=ff.RED, hatch="////", lw=0.8)
        a.set_yscale("log")
        fr._log_ticks(a.yaxis)
        a.set_ylim(0.2, 100)
        a.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="#9fb8d3"), plt.Rectangle((0, 0), 1, 1, color=ff.BLUE),
                          plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=ff.RED, hatch="////")],
                 labels=["cross-validation (training)", "validation", "test"], loc="upper left", fontsize=8.5, ncol=3)
        a.set_ylabel(r"mean error of $F_{cr}$ [\%]")
        a.set_xticks(x)
        a.set_xticklabels([short[m] for m in t["method"]], fontsize=9)
        gp = t.iloc[0]
        a.set_title(rf"(b) GP {100 * gp['test_MAPE']:.1f}\,\%, quadratic {100 * t.iloc[2]['test_MAPE']:.1f}\,\%, "
                    rf"{100 * t.iloc[7]['test_MAPE']:.0f}\,\% (random forest) on test. $^\dagger$ piecewise constant")
        fig.tight_layout(h_pad=1.2)
        return _save(fig, "fig8_mk_data_methods")


# ============================================================================================================= compact report
# User, 24 Nov 2026: "reduce the amount of plots, I want to analyse the inputs and the outputs, and benchmarks". Three figures: inputs,
# outputs, benchmarks, on the M-k surrogate of the one-layer geometry DoE (6 inputs), with the FE benchmarks beside it. The figures above
# (fig_mk_vs_fe ... fig_mk_data_methods) are kept but no longer called by the notebook.
GEO_INPUTS = ("a", "b", "gamma", "h", "e_x", "e_y")
GEO_OUT = dict(k_MK_kN_mm=r"$k$", F_cr_MK_kN=r"$F_{cr}$", w_cr_MK_mm=r"$w_{cr}$")
GEO_UNIT = dict(k_MK_kN_mm="kN/mm", F_cr_MK_kN="kN", w_cr_MK_mm="mm")
GEO_COLOUR = dict(k_MK_kN_mm=ff.INK, F_cr_MK_kN=ff.RED, w_cr_MK_mm=ORANGE)


def _geo_rows(u: np.ndarray) -> pd.DataFrame:
    """Designs from points u in [0, 1]^6, the 6 inputs over their DoE ranges."""
    from .curve_gp import FEATURES
    cols = {}
    for j, name in enumerate(GEO_INPUTS):
        lo, hi = FEATURES[name]
        cols[name] = lo + u[:, j] * (hi - lo)
    return pd.DataFrame(cols)


def first_order_indices(g: dict, n: int = 20000, bins: int = 20, seed: int = 3) -> pd.DataFrame:
    """First-order Sobol index of every input for log k, log F_cr, log w_cr of the GP: S_j = Var(E[y | x_j]) / Var(y), from n random
    designs; E[y | x_j] is the mean of y in each of ``bins`` equal slices of x_j. 1 - sum S_j is the share of the interactions."""
    mg = g["mg"]
    u = np.random.default_rng(seed).random((n, len(GEO_INPUTS)))
    rows = _geo_rows(u)
    out = []
    for name, gp in g["gps"].items():
        y = gp.predict(mg.X(rows))
        var = float(np.var(y))
        for j, inp in enumerate(GEO_INPUTS):
            slot = np.minimum((u[:, j] * bins).astype(int), bins - 1)
            means = np.zeros(bins)
            counts = np.zeros(bins)
            for b in range(bins):
                means[b] = y[slot == b].mean()
                counts[b] = (slot == b).sum()
            s = float(np.sum(counts * (means - y.mean()) ** 2) / counts.sum() / var)
            out.append(dict(output=name, input=inp, S=s))
    return pd.DataFrame(out)


def fig_inputs(ctx) -> Path:
    """(a) the designs of the one-layer DoE on each input, by set, WB2.0 marked; (b) first-order Sobol index of each input for every output."""
    from .curve_gp import FEATURES
    from . import doe
    g = ctx.setdefault("geo", load_geo())
    d = g["data"]
    S = first_order_indices(g)
    ctx["sobol"] = S
    rng = np.random.default_rng(0)
    with plt.rc_context(ff.STYLE):
        fig, ax = plt.subplots(1, 2, figsize=(13.0, 4.3), gridspec_kw=dict(width_ratios=[1.15, 1.0]))
        a = ax[0]
        for part, key in (("train", ("reference", "screening", "fill")), ("validation", ("validation",)), ("test", ("test",))):
            s = d[d["set"].isin(key)]
            st = SET_STYLE[part]
            for j, inp in enumerate(GEO_INPUTS):
                lo, hi = FEATURES[inp]
                off = {"train": -0.2, "validation": 0.0, "test": 0.2}[part]
                x = j + off + rng.uniform(-0.06, 0.06, len(s))
                a.scatter(x, (s[inp] - lo) / (hi - lo), s=8, color=st["color"], marker=st["marker"], lw=0,
                          label=f"{st['label']} ({len(s)})" if j == 0 else None)
        for j, inp in enumerate(GEO_INPUTS):
            lo, hi = FEATURES[inp]
            a.plot([j - 0.32, j + 0.32], [(doe.REFERENCE[inp] - lo) / (hi - lo)] * 2, color=ff.INK, lw=1.6,
                   label="WB2.0" if j == 0 else None)
        labels = []
        for inp in GEO_INPUTS:
            lo, hi = FEATURES[inp]
            unit = fr.UNIT[inp]
            labels.append(f"{fr.SYMBOL[inp]}\n{lo:g}--{hi:g} {unit}")
        a.set_xticks(range(len(GEO_INPUTS)))
        a.set_xticklabels(labels, fontsize=9)
        a.set_ylabel("input, scaled to its range")
        a.set_ylim(-0.03, 1.03)
        a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4, fontsize=8.5)
        a.set_title(r"(a) one-layer DoE: every input covered evenly by each set")
        a = ax[1]
        x = np.arange(len(GEO_INPUTS))
        width = 0.26
        for k, name in enumerate(GEO_OUT):
            s = S[S["output"] == name].set_index("input").loc[list(GEO_INPUTS), "S"]
            a.bar(x + (k - 1) * width, s.to_numpy(), width, color=GEO_COLOUR[name], label=GEO_OUT[name])
        a.set_xticks(x)
        a.set_xticklabels([fr.SYMBOL[i] for i in GEO_INPUTS])
        a.set_ylabel(r"first-order index $S_j$ of $\log y$")
        a.set_ylim(0, 1)
        a.legend(loc="upper left")
        top = {}
        for name in GEO_OUT:
            s = S[S["output"] == name].sort_values("S", ascending=False)
            top[name] = (s.iloc[0]["input"], s.iloc[0]["S"], 1.0 - s["S"].sum())
        drivers = []
        for name in GEO_OUT:
            s = S[S["output"] == name].sort_values("S", ascending=False)
            main = [fr.SYMBOL[i] for i, v in zip(s["input"], s["S"]) if v >= 0.3]
            drivers.append(f"{' and '.join(main)} drive{'s' if len(main) == 1 else ''} {GEO_OUT[name]}")
        inter = max(abs(t[2]) for t in top.values())
        a.set_title(rf"(b) {'; '.join(drivers)}; interactions {100 * inter:.0f}\,\% at most", fontsize=9.5)
        fig.tight_layout(w_pad=2.0)
        return _save(fig, "figA_inputs")


def fig_outputs(ctx) -> Path:
    """k, F_cr and w_cr of the GP along each input through WB2.0 (the other inputs at WB2.0), the range of the DoE designs shaded."""
    from . import doe
    g = ctx.setdefault("geo", load_geo())
    mg = g["mg"]
    d = g["data"]
    from .curve_gp import FEATURES
    styles = dict(a="-", b="--", gamma=":", h="-", e_x="--", e_y=":")
    colours = dict(a=ff.MUTED, b=ff.MUTED, gamma=ff.MUTED, h=ff.BLUE, e_x=ff.RED, e_y=ORANGE)
    t = np.linspace(0.0, 1.0, 61)
    with plt.rc_context(ff.STYLE):
        fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.2))
        for i, name in enumerate(GEO_OUT):
            a = ax[i]
            gp = g["gps"][name]
            ys = d[name].dropna()
            ratios = {}
            for inp in GEO_INPUTS:
                lo, hi = FEATURES[inp]
                rows = pd.DataFrame([{k: doe.REFERENCE[k] for k in GEO_INPUTS}] * len(t))
                rows[inp] = lo + t * (hi - lo)
                y = np.exp(gp.predict(mg.X(rows)))
                ratios[inp] = float(y.max() / y.min())
                a.plot(t, y, ls=styles[inp], color=colours[inp], lw=1.4, label=fr.SYMBOL[inp])
            ref = pd.DataFrame([{k: doe.REFERENCE[k] for k in GEO_INPUTS}])
            a.plot([], [], " ")
            y0 = float(np.exp(gp.predict(mg.X(ref)))[0])
            a.axhline(y0, color=ff.INK, lw=0.6, ls="-.")
            a.set_yscale("log")
            fr._log_ticks(a.yaxis)
            a.set_ylim(float(ys.min()), float(ys.max()))           # the axis spans the outputs of the DoE designs
            a.set_xlim(0, 1)
            a.set_xlabel("input, scaled to its range (the others at WB2.0)")
            a.set_ylabel(f"{GEO_OUT[name]} [{GEO_UNIT[name]}]")
            first = max(ratios, key=ratios.get)
            a.set_title(rf"({'abc'[i]}) {GEO_OUT[name]}: WB2.0 {y0:.3g} {GEO_UNIT[name]}; {fr.SYMBOL[first]} "
                        rf"changes it {ratios[first]:.1f}$\times$", fontsize=9.5)
            if i == 0:
                a.legend(loc="upper left", fontsize=8, ncol=2)
        fig.tight_layout(w_pad=1.5)
        return _save(fig, "figB_outputs")


def benchmark_cases(ctx) -> pd.DataFrame:
    """Test error and R^2 of k and F_cr for every case of this study: data (M-k or FE), inputs, runs, model."""
    g = ctx.setdefault("geo", load_geo())
    mg = g["mg"]
    same = g["same"]
    m = ctx["metrics"]
    rows = []
    sk = mg.score(g["gps"]["k_MK_kN_mm"], g["test"], "k_MK_kN_mm")
    sf = mg.score(g["gps"]["F_cr_MK_kN"], g["test"], "F_cr_MK_kN")
    rows.append(dict(case="M-k data, 6 inputs", runs=len(g["train"]), k_err=sk["MAPE"], F_err=sf["MAPE"], F_R2=sf["R2"]))
    for source in ("M-k", "FE"):
        q = same[(same["source"] == source) & (same["part"] == "test")]
        rk = q[q["output"] == "k"].iloc[0]
        rf_ = q[q["output"] == "F_cr"].iloc[0]
        rows.append(dict(case=f"{source} data, 13 inputs", runs=int(rf_["n"]), k_err=rk["MAPE"], F_err=rf_["MAPE"], F_R2=rf_["R2"]))
    t0, t1 = m["test_without_mk"], m["test"]
    rows.append(dict(case="FE data, 13 inputs, cracking surrogate", runs=m["n_train"], k_err=t0["k_kN_mm"]["MAPE"],
                     F_err=t0["F_cr_kN"]["MAPE"], F_R2=t0["F_cr_kN"]["R2"]))
    rows.append(dict(case="FE data, 13 inputs + M-k mean", runs=m["n_train"], k_err=t1["k_kN_mm"]["MAPE"],
                     F_err=t1["F_cr_kN"]["MAPE"], F_R2=t1["F_cr_kN"]["R2"]))
    return pd.DataFrame(rows)


def fig_benchmarks(ctx) -> Path:
    """(a) GP against M-k for k, F_cr, w_cr of the validation and test designs (6 inputs); (b) mean error of F_cr against the training runs;
    (c) test error of k and F_cr for every case."""
    g = ctx.setdefault("geo", load_geo())
    mg = g["mg"]
    same = g["same"]
    from matplotlib.ticker import NullFormatter
    with plt.rc_context(ff.STYLE):
        fig, ax = plt.subplots(1, 3, figsize=(13.8, 4.5))
        a = ax[0]
        held = pd.concat([g["val"], g["test"]])
        for name in GEO_OUT:
            mu = g["gps"][name].predict(mg.X(held))
            err = 100 * (np.exp(mu) / held[name].to_numpy(float) - 1.0)
            sc = mg.score(g["gps"][name], g["test"], name)
            a.scatter(held[name] / held[name].median(), err, s=12, color=GEO_COLOUR[name], lw=0,
                      label=rf"{GEO_OUT[name]}: test {100 * sc['MAPE']:.1f}\,\%")
        a.axhline(0, color=ff.INK, lw=0.8)
        a.set_xscale("log")
        fr._log_ticks(a.xaxis)
        a.set_ylim(-3, 3)
        a.set_xlabel("M-k value / median of its output")
        a.set_ylabel(r"GP error [\%]")
        a.legend(loc="upper right", fontsize=8.5)
        a.set_title(r"(a) 6 inputs, M-k data: every design within $\pm$3\,\%")
        a = ax[1]
        lc = g["learning"]
        sub = lc[lc["output"] == "F_cr_MK_kN"].groupby("n")["MAPE"]
        curves = [("M-k data, 6 inputs", sub.mean(), sub.std().fillna(0.0), ff.BLUE, "s", "-")]
        for source, colour, marker, ls in (("M-k", ORANGE, "^", "-"), ("FE", ff.RED, "o", "--")):
            q = same[(same["source"] == source) & (same["output"] == "F_cr") & (same["part"] == "validation + test")].groupby("n")["MAPE"]
            curves.append((f"{source} data, 13 inputs", q.mean(), q.std().fillna(0.0), colour, marker, ls))
        for label, mean, sd, colour, marker, ls in curves:
            n = mean.index.to_numpy()
            a.fill_between(n, 100 * (mean - sd), 100 * (mean + sd), color=colour, alpha=0.12, lw=0)
            a.plot(n, 100 * mean, color=colour, marker=marker, ms=4, ls=ls, label=label)
        a.set_xscale("log")
        a.set_yscale("log")
        fr._log_ticks(a.yaxis)
        a.xaxis.set_minor_formatter(NullFormatter())
        a.set_xticks([20, 40, 80, 152])
        a.set_xticklabels(["20", "40", "80", "152"])
        a.set_xlabel("training runs")
        a.set_ylabel(r"mean error of $F_{cr}$, validation + test [\%]")
        a.legend(loc="center right", fontsize=8.5)
        a.set_title(r"(b) M-k data: error falls with the runs; FE data: flat")
        a = ax[2]
        cases = benchmark_cases(ctx)
        short = ["M-k\n6 inputs", "M-k\n13 inputs", "FE\n13 inputs", "FE + M-k\n13 inputs"]
        keep = cases[cases["case"] != "FE data, 13 inputs, cracking surrogate"].reset_index(drop=True)
        x = np.arange(len(keep))
        a.bar(x - 0.2, 100 * keep["k_err"], 0.4, color=ff.INK, label=r"$k$")
        a.bar(x + 0.2, 100 * keep["F_err"], 0.4, color=ff.RED, label=r"$F_{cr}$")
        for i in range(len(keep)):
            a.annotate(f"{100 * keep['F_err'].iloc[i]:.1f}", (x[i] + 0.2, 100 * keep["F_err"].iloc[i]), xytext=(0, 3),
                       textcoords="offset points", ha="center", fontsize=8.5)
        a.set_xticks(x)
        a.set_xticklabels(short, fontsize=9)
        a.set_yscale("log")
        fr._log_ticks(a.yaxis)
        a.set_ylim(0.2, 100)
        a.set_ylabel(r"test error [\%]")
        a.legend(loc="upper left", fontsize=8.5)
        a.set_title(r"(c) the GP fits M-k data; the FE $F_{cr}$ stays at 35--42\,\%")
        fig.tight_layout(w_pad=1.5)
        return _save(fig, "figC_benchmarks")


def benchmark_table(ctx):
    """Two tables: (1) every case: data, inputs, runs, test error of k and F_cr, test R^2 of F_cr; (2) every method: test error of F_cr on
    M-k data (6 inputs), on FE data (13 inputs) and on FE data with the M-k mean."""
    from IPython.display import HTML, display
    cases = benchmark_cases(ctx)
    c = cases.copy()
    c["k_err"] = (100 * c["k_err"]).map(lambda v: f"{v:.1f} %")
    c["F_err"] = (100 * c["F_err"]).map(lambda v: f"{v:.1f} %")
    c["F_R2"] = c["F_R2"].map(lambda v: f"{v:.3f}")
    c.columns = ["case", "training runs", "k, test error", "F_cr, test error", "F_cr, test R²"]
    display(HTML(c.to_html(index=False)))
    g = ctx.setdefault("geo", load_geo())
    a = g["methods"].set_index("method")["test_MAPE"]
    b = ctx["methods_before"].set_index("method")["test_MAPE"]
    m = ctx["methods"].set_index("method")["test_MAPE"]
    t = pd.DataFrame({"M-k data, 6 inputs": a, "FE data, 13 inputs": b, "FE data + M-k mean, 13 inputs": m})
    t.index = [i.replace(" (chosen)", "") for i in t.index]
    display(HTML((100 * t).round(1).astype(str).add(" %").to_html()))
    print("test error of F_cr per method; tree methods (random forest, gradient boosting) are piecewise constant and not usable in the MDO")


# ------------------------------------------------------------------------------------------------------------- where to run the simulation
def fig_surrogate_opt(ctx) -> Path:
    """Surrogate optimisation as in Ha and Carstensen (2024), wbpipe.surrogate_opt. (a) M-k test bench: best F_cr / V found over the
    optimum against the number of simulations, median and quartiles of 20 trials, and the fixed DoE + GP with the same budgets; (b) the
    simulated points of one M-k trial in the (h, e_x) plane; (c) the run with the FE: F_cr / V of every simulation and the best so far."""
    from . import surrogate_opt as so
    opt = json.loads((so.OUT / "mk_optimum.json").read_text())
    b = pd.read_csv(so.OUT / "bench.csv")
    fe_files = sorted(so.OUT.glob("fe_trial_*.csv"))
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
        a.scatter(t["h"], t["e_x"], s=22, facecolor="white", edgecolor=ff.MUTED, label="M-k run (one trial)")
        a.scatter([opt["design"]["h"]], [opt["design"]["e_x"]], marker="*", s=220, color=ff.MUTED, zorder=5, label="M-k optimum")
        title_b = r"(b) M-k goes to the corner"
        if fe_files:
            f = pd.read_csv(fe_files[-1])
            f = f[f["ok"]]
            sc = a.scatter(f["h"], f["e_x"], s=30, c=f["step"] + 1, cmap="viridis", label="FE run, by simulation", zorder=4)
            cb = fig.colorbar(sc, ax=a, pad=0.02)
            cb.set_label("FE simulation")
            r = f.loc[f["F_per_V"].idxmax()]
            a.scatter([r["h"]], [r["e_x"]], marker="*", s=220, color=ff.RED, zorder=6, label="FE best")
            title_b += rf"; the FE optimum is inside: $h$ {r['h']:.0f}, $e_x$ {r['e_x']:.0f} mm"
        a.set_xlabel(r"$h$ [mm]")
        a.set_ylabel(r"$e_x$ [mm]")
        a.set_xlim(13, 52)
        a.set_ylim(-2, 52)
        a.legend(loc="lower right", fontsize=8)
        a.set_title(title_b, fontsize=9.5)
        a = ax[2]
        if fe_files:
            t = pd.read_csv(fe_files[-1])
            n = t["step"].to_numpy() + 1
            s = t["phase"] == "seed"
            a.scatter(n[s], t["F_per_V"][s], s=30, facecolor="white", edgecolor=ff.MUTED, label="seeds")
            a.scatter(n[~s], t["F_per_V"][~s], s=30, color=ff.BLUE, label="searched points")
            a.step(n, t["F_per_V"].ffill().cummax(), where="post", color=ff.RED, lw=1.4, label="best so far")
            fails = t[~t["ok"]]
            if len(fails):
                a.scatter(fails["step"] + 1, np.zeros(len(fails)), marker="x", color=ff.INK, label="not built / failed")
            at_mk = so.OUT / "fe_at_mk_optimum.json"
            if at_mk.exists():
                v = json.loads(at_mk.read_text())["F_per_V"]
                a.axhline(v, color=ff.INK, lw=0.9, ls=":", label=rf"FE at the M-k optimum ({v:.3f})")
            i = int(t["F_per_V"].idxmax())
            r = t.loc[i]
            a.set_title(rf"(c) FE: best {r['F_per_V']:.3f} kN/l at simulation {i + 1} ($h$ {r['h']:.1f}, $e_x$ {r['e_x']:.1f})",
                        fontsize=9.5)
            a.set_ylim(-0.01, 0.30)
            a.legend(loc="upper left", fontsize=8, ncol=2)
        else:
            a.set_title("(c) FE run not done yet")
        a.set_xlabel("simulations")
        a.set_ylabel(r"$F_{cr}/V$ [kN/l], FE")
        fig.tight_layout(w_pad=1.5)
        return _save(fig, "figD_surrogate_opt")
