"""Stage 4, Reports: the figures and a LaTeX report of the run (report.pdf), every number read from the stage outputs.

Figures: the sampled designs in (a, b) with gamma as colour and the failed ones marked; the FE response of every design
(load-deflection curves of a nonlinear run, the bar of F_cr of a linear one); the cross-validation, FE against predicted
capacity with the conformal band; the Pareto front, capacity (lower bound) against GWP with cost as colour and the FE
designs behind it.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import sys

import matplotlib
if "ipykernel" not in sys.modules:                         # files only; in a notebook the inline backend shows the figures
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .timing import hms

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight",
                     "axes.unicode_minus": False})         # mathtext minus: the PDF minus bug of usetex in mpl 3.11 is avoided


def _done(fig, out):
    """Save and close for the report; return the figure for the notebook (out None)."""
    if out is None:
        plt.close(fig)                                     # returned and shown once by the notebook, not twice
        return fig
    fig.savefig(out); plt.close(fig)


def _fig_designs(df, out=None):
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    good = df["M_R"].notna()
    sc = ax.scatter(df.loc[good, "a"], df.loc[good, "b"], c=df.loc[good, "gamma"], cmap="viridis", s=28, edgecolor="k", lw=0.4)
    if (~good).any():
        ax.scatter(df.loc[~good, "a"], df.loc[~good, "b"], marker="x", c="#c0392b", s=30, label="no result")
        ax.legend(frameon=False, loc="upper left")
    fig.colorbar(sc, ax=ax, label=r"$\gamma$ [rad]")
    ax.set(xlabel=r"$a$ [mm]", ylabel=r"$b$ [mm]")
    return _done(fig, out)


def _fig_response(results, df, out=None):
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    curves = [r for r in results if r.get("ok") and r.get("curve")]
    if curves:
        cmap = plt.get_cmap("viridis")
        for i, r in enumerate(curves):
            c = r["curve"]
            eq = [k for k, v in enumerate(c["resid"]) if v <= 0.10]
            ax.plot(c["w"], c["F_kN"], color=cmap(i / max(len(curves) - 1, 1)), lw=0.8, alpha=0.4)
            ax.plot([c["w"][k] for k in eq], [c["F_kN"][k] for k in eq], color=cmap(i / max(len(curves) - 1, 1)), lw=1.2)
        ax.set(xlabel=r"imposed deflection $w$ [mm]", ylabel=r"$F$ [kN]")
    else:
        d = df[df["M_R"].notna()].sort_values("F_kN")
        ax.barh(range(len(d)), d["F_kN"], color="#3b6ea5")
        ax.set_yticks(range(len(d)), d["uid"], fontsize=6)
        ax.set(xlabel=r"$F_{cr}$ [kN]", ylabel="design id")
    return _done(fig, out)


def _fig_cv(cv, metrics, out=None):
    fig, ax = plt.subplots(figsize=(3.0, 2.8))
    lo, hi = cv[["M_R", "M_R_cv"]].min().min() * 0.9, cv[["M_R", "M_R_cv"]].max().max() * 1.1
    t = np.linspace(lo, hi, 50); f = metrics["interval_factor"]
    ax.fill_between(t, t / f, t * f, color="#9ecae1", alpha=0.5, lw=0, label=f"{1 - metrics['alpha']:.0%} conformal band")
    ax.plot(t, t, color="k", lw=0.8)
    ax.scatter(cv["M_R"], cv["M_R_cv"], s=18, color="#08519c", zorder=3)
    ax.set(xlabel=r"$M_R$ FE [kNm]", ylabel=r"$M_R$ predicted, design unseen [kNm]", xlim=(lo, hi), ylim=(lo, hi))
    ax.legend(frameon=False, loc="upper left", fontsize=7)
    return _done(fig, out)


def _fig_front(front, df, out=None):
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    d = df[df["M_R"].notna()]
    ax.scatter(d["gwp"], d["M_R"], s=16, facecolor="none", edgecolor="#7f7f7f", lw=0.7, label="FE designs")
    sc = ax.scatter(front["gwp"], front["M_R_lower"], c=front["cost"], cmap="coolwarm", s=16, zorder=3, label="front (lower bound)")
    fig.colorbar(sc, ax=ax, label="cost [EUR]")
    ax.set(xlabel=r"GWP [kg CO$_2$-eq]", ylabel=r"$M_R$ [kNm]")
    ax.legend(frameon=False, loc="upper left", fontsize=7)
    return _done(fig, out)


def _web_section(cfg, run_dir: Path) -> str:
    """Where the fields are: the web page of the run (ParaView removed 26 Nov 2026)."""
    f = run_dir / "web" / "page.json"
    if not f.exists() or not json.loads(f.read_text()).get("page"):
        return ""
    cmd = rf"\texttt{{python -m wbpipe view runs/{_tex_escape(cfg.name)}}}"
    return (r"\section*{Fields}" "\n"
            f"The stresses, cracks, rovings and displacements of every FE design are on the web page of the run, {cmd}.")


def _tex_escape(s: str) -> str:
    return (str(s).replace("\\", "/").replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")
            .replace("|", r"$|$").replace("γ", r"$\gamma$").replace("σ", r"$\sigma$").replace("°", r"$^\circ$"))


def run_stage(cfg, run_dir: Path, manifest: dict, stage_dir: Path, log=print) -> dict:
    stage_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(run_dir / "mdo" / "dataset.csv")
    cv = pd.read_csv(run_dir / "mdo" / "cv.csv")
    front = pd.read_csv(run_dir / "mdo" / "front.csv")
    metrics = json.loads((run_dir / "mdo" / "metrics.json").read_text())
    results = json.loads((run_dir / "solver" / "results.json").read_text())
    _fig_designs(df, stage_dir / "fig_designs.pdf")
    if any(r.get("curve") for r in results):                 # F-w curves in the style of the solver
        from .curves import atena_wb20, design_curves, plot
        cur = design_curves(results, df)
        best = df.loc[df["M_R"].idxmax(), "uid"] if df["M_R"].notna().any() else None
        ref = atena_wb20() if any(c["wb20"] for c in cur) else None
        plot(cur, [ref] if ref else [], peaks={c["id"] for c in cur if c["wb20"]} | {best}, out=stage_dir / "fig_response.pdf",
             size=(6.4, 4.2))
    else:
        _fig_response(results, df, stage_dir / "fig_response.pdf")
    _fig_cv(cv, metrics, stage_dir / "fig_cv.pdf")
    _fig_front(front, df, stage_dir / "fig_front.pdf")

    s, sv, sp = cfg.solver, cfg.solver.law, cfg.design
    resp = "first-cracking load $F_{cr}$ (linear elastic, smoke run)" if sv == "linear" else \
        f"peak load $F_{{max}}$ over the steps in equilibrium ({ {'c2': 'Cementitious2', 'm7': 'microplane M7'}[sv] } with embedded rovings)"
    solver_note = ("imposed deflection scaled to $\\sigma_{1,max} = f_{ct}$" if sv == "linear"
                   else f"{s.n_steps} steps to $w$ = {s.w_imposed:g} mm")
    n_ok = int(df["M_R"].notna().sum())
    from .failure import classify
    fl = [(r, classify(r)) for r in results if r.get("ok") and r.get("curve")]
    if fl:
        from .design import design_name
        nm = {r.uid: design_name(r.a, r.b, r.gamma) for r in df.itertuples()}
        name = lambda u: nm.get(u, u)                                                             # noqa: E731
        at = lambda v: "--" if v is None else f"{v:.1f}"                                             # noqa: E731
        mode = {"rupture": "roving rupture", "crushing": "concrete crushing", "none": "none up to w"}
        rows = "".join(rf"{_tex_escape(name(r['uid']))} & {f['F_peak']:.2f} & {f['w_peak']:.1f} & {at(f['crush_w'])} & "
                       rf"{at(f['rupture_w'])} & {100 * f['u_r_peak']:.0f} & {mode[f['mode']]}\\" + "\n" for r, f in fl)
        fail_tex = ("\\paragraph{Failure.} At every step the solver records the largest compressive strain against the peak strain "
                    "$\\varepsilon_{c1}$ of the law ($\\eta_c \\geq 1$: crushing begins) and the broken roving pieces. The mode is what ends the "
                    "capacity at the peak: roving rupture when the first piece breaks at or before the step after the peak, concrete crushing when "
                    "the force falls after its peak with $\\eta_c \\geq 1$ and no broken roving, none when the force still rises at the last step.\\\\[4pt]"
                    "\\begin{tabular}{lrrrrrl}\\toprule design & $F_{max}$ [kN] & $w$ [mm] & crushing at $w$ & first rupture at $w$ & "
                    "$\\sigma_r/f_{ru}$ [\\%] & failure\\\\\\midrule\n" + rows + "\\bottomrule\\end{tabular}")
    else:
        fail_tex = ""
    curve_caption = ("Force against the imposed deflection of every FE design, in the style of the solver: a marker per step, hollow "
                     "where the residual is above 10\\,\\%; the maxima of WB2.0 and of the strongest design marked"
                     + ("; dashed: the ATENA simulation of the WB2.0 module (WCCM run 000)." if sv != "linear" else ".")
                     if sv != "linear" else "The first-cracking load of every design.")
    if sv == "linear":
        peak_note = ""
    else:
        n_rise = n_ok - metrics.get("n_peak_reached", 0)
        peak_note = (f" In {n_rise} of {n_ok} designs the force still rises at the last step ($w$ = {s.w_imposed:g} mm): there $F_{{max}}$ is the"
                     f" force at the imposed deflection, a lower bound of the peak, as in the ATENA deck." if n_rise else
                     " Every design passed its peak before the last step.")
    fail = df[df["M_R"].isna()]
    fail_rows = "".join(f"{_tex_escape(r.uid)} & {r.a:.1f} & {r.b:.1f} & {r.gamma:.3f} & {_tex_escape(str(r.get('error', r.get('invalid_reason', '')))[:70])}\\\\\n"
                        for r in fail.to_dict("records")) or r"\multicolumn{5}{l}{none}\\" + "\n"
    best = front.iloc[[0, len(front) // 2, len(front) - 1]].drop_duplicates()
    front_rows = "".join(f"{r.a:.1f} & {r.b:.1f} & {r.gamma:.3f} & {r.c:.1f} & {r.M_R_lower:.3g} & {r.M_R:.3g} & {r.gwp:.3g} & {r.cost:.3g}\\\\\n"
                         for r in best.itertuples())
    pv_tex = _web_section(cfg, run_dir)
    st = manifest["stages"]
    fe = sum(r.get("seconds", 0) for r in results)
    times = (f"geometry {hms(st['geometry']['seconds'])}; FE {hms(fe)} summed over {len(results)} designs "
             f"(longest {hms(max(r.get('seconds', 0) for r in results))}, {s.processes} in parallel); MDO {hms(st['mdo']['seconds'])}")
    cap_note = (r" With so few designs the quantile is the largest residual, so the coverage is at least the nominal one"
                r" but the band is wide; it narrows as designs are added." if metrics["q_is_max_residual"] else "")
    tex = rf"""\documentclass[10pt,a4paper]{{article}}
\usepackage[margin=2.2cm]{{geometry}}
\usepackage{{graphicx,booktabs,amsmath,float,xcolor}}
\usepackage[hidelinks]{{hyperref}}
\setlength{{\parindent}}{{0pt}}\setlength{{\parskip}}{{4pt}}
\title{{Production run \texttt{{{_tex_escape(cfg.name)}}}\\\large Geometry $\to$ Solver $\to$ MDO $\to$ Report}}
\date{{{manifest['started'][:10]}}}
\author{{wbpipe {manifest['wbpipe']}, commit \texttt{{{manifest['git']['commit'][:10]}}}{' (uncommitted changes)' if manifest['git']['dirty'] else ''}}}
\begin{{document}}\maketitle
{_tex_escape(cfg.description)}

\section*{{Run}}
\begin{{tabular}}{{ll}}\toprule
design space & $a$ {sp.a.lo:g}--{sp.a.hi:g} mm, $b$ {sp.b.lo:g}--{sp.b.hi:g} mm, $\gamma$ {sp.gamma.lo:g}--{sp.gamma.hi:g} rad; $e_x$ {sp.e_x:g}, $e_y$ {sp.e_y:g}, $h$ {sp.h:g} mm\\
designs & {len(df)} sampled (scrambled Sobol, seed {sp.seed}{', WB2.0 first' if sp.include_reference else ''}), {int(df['valid'].sum())} valid, {n_ok} with an FE result\\
solver & fesolver \texttt{{{manifest['fesolver']}}}, law {sv}, $l_e$ {s.mesh_size:g} mm, {solver_note}\\
response & {resp}\\
capacity & $M_R = F\,L/4$, $L$ the distance of the support lines\\
GWP, cost & closed form of the flat area and volume (coefficients of 12\_MDO)\\
computing time & {times}\\
\bottomrule\end{{tabular}}

\section*{{Designs and FE responses}}
\begin{{figure}}[H]\centering
\includegraphics[width=0.42\linewidth]{{fig_designs.pdf}}
\caption{{The sampled designs.}}\end{{figure}}
\begin{{figure}}[H]\centering\includegraphics[width={'0.6' if sv == 'linear' else '0.9'}\linewidth]{{fig_response.pdf}}
\caption{{{curve_caption}}}\end{{figure}}
{peak_note}

{fail_tex}

Designs without a result:\\[2pt]
\begin{{tabular}}{{lrrrl}}\toprule id & $a$ & $b$ & $\gamma$ & reason\\\midrule
{fail_rows}\bottomrule\end{{tabular}}

{pv_tex}

\section*{{Surrogate and its error}}
Gaussian process on $\log M_R$, kernel \texttt{{{_tex_escape(metrics['kernel'])}}}.
In {cfg.mdo.folds}-fold cross-validation, each design predicted by a model that has not seen it:
$R^2 = {metrics['r2_cv']:.3f}$, RMSE ${metrics['rmse_cv']:.3g}$ kNm, largest relative error {100 * metrics['max_rel_err_cv']:.1f}\,\%.
The split-conformal interval multiplies and divides the prediction by {metrics['interval_factor']:.3f}
and covers a new design of this space with probability at least {100 * (1 - metrics['alpha']):.0f}\,\%.{cap_note}
\begin{{figure}}[H]\centering\includegraphics[width=0.42\linewidth]{{fig_cv.pdf}}
\caption{{Cross-validation: FE capacity against the prediction of a model that did not see the design.}}\end{{figure}}

\section*{{Pareto front}}
NSGA-II, population {cfg.mdo.pop_size}, {cfg.mdo.n_gen} generations: maximise the {'lower interval bound' if cfg.mdo.capacity_from == 'lower' else 'mean'} of $M_R$, minimise GWP and cost; {len(front)} designs on the front.
\begin{{figure}}[H]\centering\includegraphics[width=0.5\linewidth]{{fig_front.pdf}}
\caption{{The front against the FE designs.}}\end{{figure}}
\begin{{tabular}}{{rrrrrrrr}}\toprule
$a$ [mm] & $b$ [mm] & $\gamma$ [rad] & $c$ [mm] & $M_R$ lower [kNm] & $M_R$ [kNm] & GWP [kg] & cost [EUR]\\\midrule
{front_rows}\bottomrule\end{{tabular}}

Least GWP, middle and largest capacity of the front. A front design is a prediction: before it is built it is solved
with the FE solver (add it to the design list and rerun; only the new design is solved).
\end{{document}}
"""
    (stage_dir / "report.tex").write_text(tex)
    out = dict(tex=str(stage_dir / "report.tex"), pdf=None)
    if cfg.report.build_pdf and shutil.which("latexmk"):
        p = subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "-synctex=1", "report.tex"],
                           cwd=stage_dir, capture_output=True, text=True)
        if p.returncode == 0:
            subprocess.run(["latexmk", "-c"], cwd=stage_dir, capture_output=True)
            (stage_dir / "latex_error.txt").unlink(missing_ok=True)
            out["pdf"] = str(stage_dir / "report.pdf")
        else:
            (stage_dir / "latex_error.txt").write_text(p.stdout[-5000:])
            raise RuntimeError(f"LaTeX failed, see {stage_dir / 'latex_error.txt'}")
    log(f"report: {out['pdf'] or out['tex']}")
    return out
