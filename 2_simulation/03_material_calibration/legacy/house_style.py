"""Figure style of PhD/PLOTTING_CONVENTIONS.md for the method folders 14 and 15 (serif text, coolwarm maps,
reference black against computed red, house blue for accents, PNG at 200 dpi)."""
from __future__ import annotations

import json
import time
from pathlib import Path

RED, BLUE, ORANGE, GREY = "#cc071e", "#00549f", "#d55e00", "#8899aa"


def use():
    import matplotlib
    matplotlib.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "cm", "image.cmap": "coolwarm",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#dddddd",
        "grid.linewidth": 0.5, "lines.linewidth": 1.5, "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False, "figure.dpi": 110})


PNG_DPI = 200                                                                   # a folder may raise it (15_Homogenization: 300)


def save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=PNG_DPI, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    return path


def cached(path, compute, recalculate=False, sources=()):
    """Read the JSON at ``path`` unless ``recalculate`` or it is missing; otherwise compute, write and return.
    A cache older than one of ``sources`` is still read, with a warning that names them and the switch."""
    path = Path(path)
    if path.exists() and not recalculate:
        stale = [str(Path(s).name) for s in sources if Path(s).exists() and Path(s).stat().st_mtime > path.stat().st_mtime]
        if stale:
            print(f"WARNING: {path.name} is older than {', '.join(stale)}; set RECALCULATE = True to compute it again")
        return json.loads(path.read_text(encoding="utf-8"))
    t0 = time.time()
    out = compute()
    out = dict(out, _seconds=round(time.time() - t0, 1), _date=time.strftime("%Y-%m-%d %H:%M"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    return out
