"""One function per cell of notebooks/production_pipeline.ipynb; the figures are those of the report."""
from __future__ import annotations

import json

import pandas as pd

from . import report as R
from .config import load_config
from .paths import PROD, RUNS
from .pipeline import run as _run
from .timing import hms


def configure(path="config/smoke.yaml"):
    cfg = load_config(PROD / path)
    sp, s = cfg.design, cfg.solver
    print(f"run {cfg.name}: {sp.n_designs} designs in a {sp.a.lo:g}-{sp.a.hi:g}, b {sp.b.lo:g}-{sp.b.hi:g} mm, "
          f"gamma {sp.gamma.lo:g}-{sp.gamma.hi:g} rad; law {s.law}, l_e {s.mesh_size:g} mm, {s.processes} processes")
    return cfg


def run(cfg, recalculate=(), until="report"):
    """The four stages; what is on disk and unchanged is read, not recomputed."""
    return _run(cfg, RUNS, tuple(recalculate), until, log=lambda *x: print(*x, flush=True))


def _d(cfg):
    return RUNS / cfg.name


def designs(cfg):
    df = pd.read_csv(_d(cfg) / "mdo" / "dataset.csv")
    return R._fig_designs(df)


def responses(cfg):
    df = pd.read_csv(_d(cfg) / "mdo" / "dataset.csv")
    res = json.loads((_d(cfg) / "solver" / "results.json").read_text())
    fe = sum(r.get("seconds", 0) for r in res)
    print(f"{sum(r['ok'] for r in res)} of {len(res)} designs solved, FE time {hms(fe)} summed")
    if any(r.get("curve") for r in res):
        return curves(cfg)                                   # F-w in the style of the solver
    return R._fig_response(res, df)


def surrogate(cfg):
    m = json.loads((_d(cfg) / "mdo" / "metrics.json").read_text())
    print(f"cross-validation on {m['n']} designs: R2 {m['r2_cv']:.3f}, RMSE {m['rmse_cv']:.3g} kNm, largest error "
          f"{100 * m['max_rel_err_cv']:.1f} %; {100 * (1 - m['alpha']):.0f} % interval: prediction x/÷ {m['interval_factor']:.3f}")
    return R._fig_cv(pd.read_csv(_d(cfg) / "mdo" / "cv.csv"), m)


def front(cfg):
    return R._fig_front(pd.read_csv(_d(cfg) / "mdo" / "front.csv"), pd.read_csv(_d(cfg) / "mdo" / "dataset.csv"))


def report(cfg):
    pdf = _d(cfg) / "report" / "report.pdf"
    print(pdf if pdf.exists() else "no PDF (report.build_pdf false or LaTeX missing)")


def curves(cfg, designs=None):
    """F-w of the FE designs in the style of the solver; designs: ids to show (default all), WB2.0 with the ATENA run."""
    from .curves import atena_wb20, design_curves, plot
    res = json.loads((_d(cfg) / "solver" / "results.json").read_text())
    cur = design_curves(res, pd.read_csv(_d(cfg) / "geometry" / "designs.csv"))
    if designs:
        cur = [c for c in cur if any(c["id"].startswith(d) for d in designs)]
    if not cur:
        print("no nonlinear curves in this run (linear solver)")
        return None
    ref = atena_wb20() if any(c["wb20"] for c in cur) else None
    return plot(cur, [ref] if ref else [], peaks=None if len(cur) <= 3 else {c["id"] for c in cur if c["wb20"]}, size=(7.5, 4.6))


def viewer(cfg, height=820):
    """The web page of the run in the notebook: designs table, geometry, F-w of all designs (select, rename, maxima), the
    3-D fields of a design or of up to four in 2x2 (vtk.js)."""
    from .web import RunViewer
    if not (_d(cfg) / "web" / "designs").exists():
        print("no web page: run the pipeline with web.page true")
        return None
    return RunViewer(cfg, _d(cfg), height)
