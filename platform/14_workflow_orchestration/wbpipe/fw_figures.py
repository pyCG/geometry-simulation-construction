"""Figures of the F-w surrogate predictions (wbpipe.fw_surrogate): one design, and the saved validation and test designs.

Every text is set by LaTeX (text.usetex, Computer Modern serif), inside a matplotlib rc_context, so the other figures of a notebook
keep their style. Every figure is saved as PDF and PNG (300 dpi) and the PNG is returned to be shown: what the notebook shows is the
file on disk. Colours: the FE is the reference (black, dashed), the GP is the house blue #00549f; the 5-95 % range
of the first rupture is a wide band along the line F = k w (k is known to ~1 %, the rupture point is what is uncertain).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import fw_surrogate as fs

BLUE = "#00549f"
RED = "#cc071e"
INK = "#0b0b0b"
MUTED = "#8a8984"
FIGURES = fs.CHECK / "figures"

STYLE = {"text.usetex": True, "font.family": "serif", "font.serif": ["Computer Modern Roman"],
         "text.latex.preamble": r"\usepackage{amsmath}", "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10,
         "legend.fontsize": 9.5, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
         "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8, "lines.linewidth": 1.4,
         "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.03}


def _latex_ready() -> bool:
    """usetex needs latex and dvipng on the PATH. A kernel started from the VS Code GUI may lack /Library/TeX/texbin (MacTeX):
    add it when it exists. Without LaTeX the figures fall back to matplotlib's own mathtext (same symbols, not the LaTeX font)."""
    import os
    import shutil
    for folder in ("/Library/TeX/texbin", "/usr/local/texlive/bin", "/opt/homebrew/bin"):
        if os.path.isdir(folder) and folder not in os.environ.get("PATH", "").split(os.pathsep):
            os.environ["PATH"] = os.environ.get("PATH", "") + os.pathsep + folder
    ok = shutil.which("latex") is not None and shutil.which("dvipng") is not None
    if not ok:
        STYLE["text.usetex"] = False
        STYLE["mathtext.fontset"] = "cm"
        print("fw_figures: latex/dvipng not found, figures use matplotlib mathtext instead of LaTeX")
    return ok


def _keep_minus():
    """matplotlib 3.11 drops the maths minus from usetex PDFs; the fix of 12_MDO/scripts/fig_style (applied only if needed)."""
    if not _latex_ready():
        return
    import sys
    from .paths import mdo_scripts
    if mdo_scripts() is None:                           # the MDO scripts (stage 08) not in this repository: no fix
        return
    p = str(mdo_scripts())
    if p not in sys.path:
        sys.path.insert(0, p)
    backend = matplotlib.get_backend()
    import fig_style                                    # it calls matplotlib.use("Agg"): put the notebook backend back
    fig_style.keep_type1_code0()
    matplotlib.use(backend)


def _save(fig, name: str, folder: Path = FIGURES) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.pdf")
    fig.savefig(folder / f"{name}.png", dpi=300)
    plt.close(fig)
    return folder / f"{name}.png"


def _curve(ax, p: dict, label: bool = True):
    """The GP prediction of one design: F = k w up to the first rupture (dot), its 5-95 % range drawn as a wide band along the
    line (where the rupture can lie), then the curve past the rupture to w_end = 1.5 w_ru."""
    c = p["curve"]
    band = p["rupture_band"]
    k = p["k_kN_mm"]["mean"]
    w0, w1 = band["w_mm"]
    ax.plot([w0, w1], [k * w0, k * w1], color=BLUE, lw=9, alpha=0.22, solid_capstyle="butt",
            label=r"GP $F_{ru}$ 5--95\,\%" if label else None)
    ax.plot(c["w_mm"], c["F_kN"], color=BLUE, label="GP" if label else None)
    ax.plot(c["w_mm"][2], c["F_kN"][2], "o", color=BLUE, ms=5, label=r"GP $(w_{ru}, F_{ru})$" if label else None)


def _fe(ax, run: pd.Series, label: bool = True):
    """The FE curve and its first rupture (open circle)."""
    ax.plot(run["w"], run["F"], "--", color=INK, lw=1.0, label="FE" if label else None)
    ax.plot(run["w_ru_mm"], run["F_ru_kN"], "o", mfc="white", mec=INK, mew=1.0, ms=5,
            label=r"FE $(w_{ru}, F_{ru})$" if label else None)


def design_figure(p: dict, name: str = "design", fe: pd.Series | None = None) -> Path:
    """F-w of one predicted design (wbpipe.fw_surrogate.predict_design), with the FE curve when it exists."""
    _keep_minus()
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(4.6, 3.2))
        _curve(ax, p)
        if fe is not None:
            _fe(ax, fe)
        ax.set_xlabel(r"$w$ [mm]")
        ax.set_ylabel(r"$F$ [kN]")
        ax.set_xlim(0, None)
        ax.set_ylim(0, None)
        ax.legend(loc="upper left")
        return _save(fig, name)


def check_curves_figure(designs: dict, model, fe_runs: pd.DataFrame, name: str = "check_curves") -> Path:
    """Two rows (validation, test), one panel per saved design: the GP curve with its band against the FE curve.
    designs: {"validation": table, "test": table} as read from check/<set>_designs.csv. Panels are named V1.. and T1.."""
    _keep_minus()
    fe = fe_runs.set_index("uid")
    n = max(len(t) for t in designs.values())
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(designs), n, figsize=(2.05 * n, 2.0 * len(designs) + 0.3), squeeze=False)
        for row, (part, table) in enumerate(designs.items()):
            letter = "V" if part == "validation" else "T"
            for j in range(n):
                ax = axes[row, j]
                if j >= len(table):
                    ax.axis("off")
                    continue
                d = table.iloc[j]
                p = fs.predict_design(model, {f: float(d[f]) for f in model.features})
                _curve(ax, p, label=(row == 0 and j == 0))
                if d["uid"] in fe.index:
                    _fe(ax, fe.loc[d["uid"]], label=(row == 0 and j == 0))
                ax.set_title(rf"$\mathrm{{{letter}}}{j + 1}$")
                ax.set_xlim(0, None)
                ax.set_ylim(0, None)
                if row == len(designs) - 1:
                    ax.set_xlabel(r"$w$ [mm]")
                if j == 0:
                    ax.set_ylabel(r"$F$ [kN]")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.05))
        fig.tight_layout(h_pad=1.0, w_pad=0.6)
        return _save(fig, name)


def check_parity_figure(tables: dict, name: str = "check_parity") -> Path:
    """(a) F_ru and (b) F_end of the GP (mean and 5-95 % band) against the FE, log axes; (c) the error of the mean of k, F_ru and
    F_end per design. tables: {"validation": predict_table(...), "test": ...}."""
    _keep_minus()
    marker = dict(validation="o", test="s")
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(1, 3, figsize=(10.0, 3.3), gridspec_kw=dict(width_ratios=[1, 1, 1.35]))
        for i, (target, symbol) in enumerate((("F_ru_kN", r"F_{ru}"), ("F_end_kN", r"F_{end}"))):
            a = ax[i]
            values = []
            for part, t in tables.items():
                x = t[f"FE_{target}"].to_numpy(float)
                y = t[target].to_numpy(float)
                lo = y - t[f"{target}_p05"].to_numpy(float)
                hi = t[f"{target}_p95"].to_numpy(float) - y
                inside = t[f"{target}_in_band"].to_numpy(bool)
                colour = [BLUE if q else RED for q in inside]
                for k in range(len(x)):
                    a.errorbar(x[k], y[k], yerr=[[lo[k]], [hi[k]]], fmt=marker[part], color=colour[k], ms=4.5, capsize=2,
                               lw=0.9, mfc="white" if part == "test" else colour[k])
                values += list(x) + list(y)
            v0, v1 = min(values) * 0.7, max(values) * 1.4
            a.plot([v0, v1], [v0, v1], color=MUTED, lw=0.8)
            a.set_xscale("log")
            a.set_yscale("log")
            a.set_xlim(v0, v1)
            a.set_ylim(v0, v1)
            a.set_aspect("equal")
            a.set_xlabel(rf"${symbol}$ FE [kN]")
            a.set_ylabel(rf"${symbol}$ GP [kN]")
            a.set_title(rf"({'ab'[i]}) ${symbol}$")
        # legend of (a): marker = set, colour = FE value inside / outside the band
        from matplotlib.lines import Line2D
        legend = [Line2D([], [], marker="o", ls="", color=INK, ms=4.5, label="validation"),
                  Line2D([], [], marker="s", ls="", color=INK, mfc="white", ms=4.5, label="test"),
                  Line2D([], [], marker="o", ls="", color=BLUE, ms=4.5, label="FE in band"),
                  Line2D([], [], marker="o", ls="", color=RED, ms=4.5, label="FE outside")]
        ax[0].legend(handles=legend, loc="upper left", fontsize=8.5, handletextpad=0.2)

        a = ax[2]
        names = []
        rows = []
        for part, t in tables.items():
            letter = "V" if part == "validation" else "T"
            for j in range(len(t)):
                names.append(rf"$\mathrm{{{letter}}}{j + 1}$")
                rows.append([t["err_k_kN_mm_%"].iloc[j], t["err_F_ru_kN_%"].iloc[j], t["err_F_end_kN_%"].iloc[j]])
        E = np.array(rows)
        x = np.arange(len(names))
        width = 0.27
        for k, (symbol, colour) in enumerate(((r"$k$", MUTED), (r"$F_{ru}$", BLUE), (r"$F_{end}$", "#7fa9cf"))):
            a.bar(x + (k - 1) * width, E[:, k], width, color=colour, label=symbol)
        a.axhline(0, color=INK, lw=0.6)
        a.set_xticks(x)
        a.set_xticklabels(names)
        a.set_ylabel(r"$(\hat y - y_{FE})/y_{FE}$ [\%]")
        a.set_title(r"(c) error of the GP mean", pad=16)
        a.legend(loc="upper left", ncol=1, handlelength=1.2)
        TOP = 60.0
        if np.nanmax(E) > TOP:                          # one large miss would flatten the others: clip it and write its value once
            a.set_ylim(min(-25.0, np.nanmin(E) * 1.15), TOP)
            for i_row in range(E.shape[0]):
                if np.nanmax(E[i_row]) > TOP:
                    a.annotate(rf"${np.nanmax(E[i_row]):.0f}\,\%$", (x[i_row], TOP), xytext=(0, 2), textcoords="offset points",
                               ha="center", va="bottom", fontsize=8.5, annotation_clip=False)
        fig.tight_layout(w_pad=1.2)
        return _save(fig, name)
