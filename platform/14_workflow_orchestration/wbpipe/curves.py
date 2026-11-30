"""Force against deflection of the FE designs in the style of the curves of the solver (fesolver page, *Compare curves*):
the palette of the page, a marker at every step (filled in equilibrium, hollow where the residual is above 10 %), the curve
trimmed after a streak of steps without equilibrium (fesolver.curves.trim), the ATENA simulation dashed, the maximum of a
curve with dashed guides to both axes and F and w written at the axes, the legend in the upper left corner, light grid,
Latin Modern (the fonts the solver ships)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.patheffects
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from .paths import MODELING, add_thesis_packages

add_thesis_packages()

CVCOL = ["#00549f", "#cc071e", "#57ab27", "#f6a800", "#612158", "#0098a1", "#e30066", "#7a6f00", "#5f8fd0", "#a25b00"]
CONVERGED = 0.10
_FONTS = MODELING / "fesolver" / "vendor" / "fonts"
for f in _FONTS.glob("lmroman10-*.otf"):
    font_manager.fontManager.addfont(str(f))
STYLE = {"font.family": "serif", "font.serif": ["Latin Modern Roman", "LM Roman 10", "Georgia", "DejaVu Serif"],
         "mathtext.fontset": "cm", "axes.unicode_minus": False, "font.size": 10}


def trim(c: dict) -> dict:
    """The curve up to the first streak of steps without equilibrium, as the solver draws it."""
    from fesolver.curves import trim as _trim
    rec = dict(w=list(c["w"]), F=list(c["F_kN"]), resid=list(c.get("resid") or [0.0] * len(c["w"])))
    rec = _trim(rec) or rec
    return dict(c, w=rec["w"], F_kN=rec["F"], resid=rec["resid"])


def atena_wb20() -> dict | None:
    """The ATENA run of the WB2.0 module (WCCM run 000), the reference the solver shows for that module."""
    try:
        from fesolver.curves import references
        r = next(x for x in references("wb20_module") if x["source"] == "atena" and x["F"])
        return dict(label=r["label"], w=r["w"], F_kN=[f / 1000.0 for f in r["F"]])
    except Exception:
        return None


def plot(curves: list[dict], refs: list[dict] = (), peaks: set | None = None, out=None, size=(6.4, 3.6)):
    """curves: {label, w, F_kN, resid, id}; refs: other simulations {label, w, F_kN} (dashed); peaks: the ids whose maximum
    is marked (None = all)."""
    with matplotlib.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=size)
        allw = [w for c in list(curves) + list(refs) for w in c["w"]] or [1.0]
        allF = [f for c in list(curves) + list(refs) for f in c["F_kN"]] or [1.0]
        ax.set_xlim(0, max(allw) * 1.04); ax.set_ylim(0, max(allF) * (1.08 + 0.045 * (len(curves) + len(refs))))
        ax.grid(True, color="#eef1f4", lw=0.8); ax.set_axisbelow(True)
        for sp in ax.spines.values():
            sp.set_color("#555"); sp.set_linewidth(0.8); sp.set_visible(True)
        for r in refs:
            ax.plot(r["w"], r["F_kN"], color="#222", lw=1.3, ls=(0, (8, 4)), label=r["label"], zorder=2)
        marks = []
        for k, c in enumerate(curves):
            c = trim(c); col = CVCOL[k % len(CVCOL)]
            w = np.r_[0.0, c["w"]] if c["w"][0] > 0 else np.asarray(c["w"]); F = np.r_[0.0, c["F_kN"]] if c["w"][0] > 0 else np.asarray(c["F_kN"])
            last_eq = int(np.flatnonzero(np.r_[0.0, c["resid"]] <= CONVERGED).max()) if c["w"][0] > 0 else int(np.flatnonzero(np.asarray(c["resid"]) <= CONVERGED).max())
            ax.plot(w[:last_eq + 1], F[:last_eq + 1], color=col, lw=1.6, label=c["label"], zorder=3)   # the line ends at the last step in equilibrium
            ok = np.asarray(c["resid"]) <= CONVERGED
            ax.scatter(np.asarray(c["w"])[ok], np.asarray(c["F_kN"])[ok], s=11, color=col, zorder=4, lw=0.9)
            ax.scatter(np.asarray(c["w"])[~ok], np.asarray(c["F_kN"])[~ok], s=11, facecolor="white", edgecolor=col, zorder=4, lw=0.9)
            for key, mk, ms in (("crush", "x", 46), ("rupture", "^", 52)):    # crushing begins (eta_c >= 1), first roving breaks
                k = c.get(key)
                if k is not None and k < len(c["w"]):
                    ax.scatter([c["w"][k]], [c["F_kN"][k]], marker=mk, s=ms, color=col, zorder=6,
                               edgecolor="white" if mk == "^" else None, linewidths=0.6 if mk == "^" else 1.8)
            if peaks is None or c.get("id") in peaks:
                Fo = np.where(ok, c["F_kN"], -np.inf)
                if np.isfinite(Fo).any():
                    i = int(np.argmax(Fo)); marks.append((c["w"][i], c["F_kN"][i], col))
        x0, y0 = ax.get_xlim()[0], ax.get_ylim()[0]
        halo = [matplotlib.patheffects.withStroke(linewidth=2.5, foreground="white")]
        for wp, Fp, col in marks:
            ax.plot([x0, wp], [Fp, Fp], color=col, lw=0.8, ls=(0, (4, 3)), alpha=0.85, zorder=2)
            ax.plot([wp, wp], [y0, Fp], color=col, lw=0.8, ls=(0, (4, 3)), alpha=0.85, zorder=2)
            ax.scatter([wp], [Fp], s=34, color=col, edgecolor=col, zorder=5)
            ax.annotate(f"{Fp:.1f} kN", (x0, Fp), xytext=(3, 2), textcoords="offset points", color=col, fontsize=8.5,
                        fontweight="bold", path_effects=halo)
            right = wp > 0.8 * ax.get_xlim()[1]                 # near the right edge: the label left of its guide
            ax.annotate(f"{wp:.1f} mm", (wp, y0), xytext=(-3 if right else 3, 3), textcoords="offset points", color=col, fontsize=8.5,
                        fontweight="bold", path_effects=halo, ha="right" if right else "left")
        if any(c.get("crush") is not None or c.get("rupture") is not None for c in curves):
            ax.scatter([], [], marker="x", color="#555", label=r"crushing begins ($\eta_c \geq 1$)")
            ax.scatter([], [], marker="^", color="#555", label="first roving breaks")
        ax.set_xlabel(r"deflection $w$ [mm]"); ax.set_ylabel(r"force $F$ [kN]")
        leg = ax.legend(loc="upper left", frameon=False, fontsize=8, handlelength=2.4)
        for t in leg.get_texts():
            t.set_path_effects(halo)
        fig.tight_layout()
        if out is None:
            plt.close(fig)
            return fig
        fig.savefig(out, dpi=300); plt.close(fig)
        return out


def design_curves(results: list[dict], designs) -> list[dict]:
    """The curves of the solved designs with their labels (WB2.0 named)."""
    import pandas as pd
    df = designs if isinstance(designs, pd.DataFrame) else pd.DataFrame(designs)
    from .failure import converged
    out = []
    for r in results:
        if not (r.get("ok") and r.get("curve")):
            continue
        r, _ = converged(r)
        row = df[df["uid"] == r["uid"]].iloc[0]
        wb20 = abs(row["a"] - 120) < 1e-6 and abs(row["b"] - 330) < 1e-6 and abs(row["gamma"] - 0.524) < 1e-9
        from .design import design_name
        lab = design_name(float(row["a"]), float(row["b"]), float(row["gamma"]))
        from .failure import classify
        f = classify(r)
        out.append(dict(id=r["uid"], label=lab, w=r["curve"]["w"], F_kN=r["curve"]["F_kN"], resid=r["curve"]["resid"], wb20=wb20,
                        crush=None if f.get("crush_step") is None else f["crush_step"] - 1,
                        rupture=None if f.get("rupture_step") is None else f["rupture_step"] - 1, mode=f.get("mode")))
    return out
