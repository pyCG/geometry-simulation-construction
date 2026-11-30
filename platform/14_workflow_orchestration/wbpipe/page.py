"""Stage 4, web: the page of the run (wbpipe.web, vtk.js under our own controls) and the F-w figure of every FE design.

ParaView was removed on 26 Nov 2026 (user: "Do we need Paraview? Is it inside the WB-Workflow Web? if not, remove it."): the web
page already shows every design's fields, rovings, cracks and boundary conditions, so the VTK files, the pvpython renders of the
report and the GUI scripts are gone. The raw fields of the solver stage (fields/<design>/skin.npz, steps.npz, rovings.npz,
cracks.npz) stay the source of the page, so a change of the page never needs a new FE run.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from .config import PipelineConfig
from .timing import hms


def run_stage(cfg: PipelineConfig, run_dir: Path, stage_dir: Path, log=print) -> dict:
    t0 = time.time()
    stage_dir.mkdir(parents=True, exist_ok=True)
    results = [r for r in json.loads((run_dir / "solver" / "results.json").read_text())
               if r.get("ok") and r.get("fields") and Path(r["fields"], "steps.npz").exists()]
    from .curves import atena_wb20, design_curves, plot
    curves = {c["id"]: c for c in design_curves(results, pd.read_csv(run_dir / "geometry" / "designs.csv"))}
    ref = atena_wb20()
    (stage_dir / "curves").mkdir(exist_ok=True)
    n = 0
    for r in results:                                        # the F-w figure of every design with fields, in the solver's style
        c = curves.get(r["uid"])
        if c:
            plot([c], [ref] if (ref and c["wb20"]) else [], out=stage_dir / "curves" / f"Fw_{r['uid']}.png")
            n += 1
    page = bool(cfg.web.page and results)
    if page:
        from .web import build_run
        build_run(cfg, run_dir)
    summary = dict(designs=len(results), curves=n, page=page)
    (stage_dir / "page.json").write_text(json.dumps(summary, indent=1))
    log(f"web: {len(results)} designs with fields, {n} F-w figures" + (", page written" if page else ", no page") + f", {hms(time.time() - t0)}")
    return summary
