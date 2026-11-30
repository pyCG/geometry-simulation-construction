"""The five stages in order, each skipped when its stamp matches.

A stamp is the hash of what the stage depends on: its section of the configuration, the source of the stage, the source of
the thesis package it calls, and the stamp of the stage before. Equal hash = equal output, so the stage is not run; any
change reruns this stage and every stage after it. ``recalculate`` forces stages. runs/<name>/manifest.json records who ran
what: git commit and uncommitted changes, Python and package versions, every stamp and every computing time.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import time
from importlib import metadata
from pathlib import Path

import pandas as pd

from . import __version__
from .config import PipelineConfig
from .design import sample
from .paths import HERE, PHD, RUNS, TRACKED, WATERBOMB
from .timing import hms

STAGES = ("geometry", "solver", "mdo", "web", "report")


def _src_hash(*paths: Path) -> str:
    h = hashlib.sha256()
    for p in paths:
        files = sorted(p.rglob("*.py")) if p.is_dir() else [p]
        for f in files:
            if "__pycache__" not in f.parts:
                h.update(f.name.encode()); h.update(f.read_bytes())
    return h.hexdigest()[:16]


def _git() -> dict:
    def g(*a):
        try:
            return subprocess.run(["git", *a], cwd=PHD, capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception:
            return ""
    return dict(commit=g("rev-parse", "HEAD") or "unknown",
                dirty=bool(g("status", "--porcelain", "--", *TRACKED)))


def _versions() -> dict:
    out = {}
    for p in ("numpy", "scipy", "scikit-learn", "pymoo", "pandas", "pydantic", "gmsh", "numba"):
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def stage_geometry(cfg, d_stage: Path, log):
    from .geometry import InvalidDesign, describe
    rows = []
    for d in sample(cfg.design):
        try:
            rows.append(dict(describe(d), valid=True, invalid_reason=""))
        except InvalidDesign as e:
            rows.append(dict(d.row(), valid=False, invalid_reason=str(e)))
    df = pd.DataFrame(rows)
    df.to_csv(d_stage / "designs.csv", index=False)
    log(f"geometry: {len(df)} designs, {int(df['valid'].sum())} valid")
    return dict(n=len(df), valid=int(df["valid"].sum()))


def stage_solver(cfg, d_stage: Path, run_dir: Path, log):
    from .slurm import SolverPending, valid_designs
    from .solver import plan, run_stage
    designs = valid_designs(run_dir)
    if cfg.executor.kind == "slurm" and plan(designs, cfg.solver, d_stage, cfg.material.preset)[1]:
        from .slurm import prepare                                     # the designs not on disk go to a Slurm batch (written, not
        bdir, n = prepare(cfg, run_dir, log=log)                       # submitted); the stage waits for it, no stamp
        raise SolverPending(bdir or run_dir / "slurm", n)
    results = run_stage(designs, cfg.solver, d_stage, log, material=cfg.material.preset)
    (d_stage / "results.json").write_text(json.dumps(results, indent=1))
    ok = sum(r["ok"] for r in results)
    log(f"solver: {ok} of {len(results)} designs solved")
    return dict(n=len(results), ok=ok)


def run(cfg: PipelineConfig, out_root: Path = RUNS, recalculate: tuple[str, ...] = (), until: str = "report", log=print) -> dict:
    run_dir = out_root / cfg.name
    run_dir.mkdir(parents=True, exist_ok=True)
    from .solver import solver_code_hash
    fesolver = solver_code_hash()
    deps = {
        "geometry": (cfg.section_hash("design"), _src_hash(HERE / "design.py", HERE / "geometry.py", WATERBOMB / "waterbomb")),
        "solver": (cfg.section_hash("solver", "material"), _src_hash(HERE / "solver.py", HERE / "geometry.py"), fesolver),
        "mdo": (cfg.section_hash("mdo"), _src_hash(HERE / "mdo.py")),
        "web": (cfg.section_hash("web"), _src_hash(HERE / "page.py", HERE / "web.py", HERE / "curves.py", HERE / "run_template.html", HERE / "failure.py")),
        "report": (cfg.section_hash("report"), _src_hash(HERE / "report.py")),
    }
    manifest = dict(run=cfg.name, wbpipe=__version__, started=time.strftime("%Y-%m-%d %H:%M:%S"), git=_git(),
                    python=platform.python_version(), platform=platform.platform(), packages=_versions(), fesolver=fesolver,
                    config=cfg.model_dump(), stages={})
    prev, forced = "", False
    for name in STAGES[: STAGES.index(until) + 1]:
        stamp = hashlib.sha256(json.dumps([prev, *deps[name]]).encode()).hexdigest()[:16]
        d_stage = run_dir / name; d_stage.mkdir(exist_ok=True)
        f_stamp = d_stage / "stamp.json"
        old = json.loads(f_stamp.read_text()) if f_stamp.exists() else {}
        forced = forced or name in recalculate or "all" in recalculate
        if old.get("stamp") == stamp and not forced:
            log(f"{name}: up to date ({stamp}), computed {old.get('finished', '?')} in {hms(old.get('seconds', 0))}")
            manifest["stages"][name] = old
        else:
            t0 = time.time()
            if name == "geometry":
                out = stage_geometry(cfg, d_stage, log)
            elif name == "solver":
                from .slurm import SolverPending
                try:
                    out = stage_solver(cfg, d_stage, run_dir, log)
                except SolverPending as e:                             # executor slurm: the stage is not done, no stamp, the chain stops here
                    log(f"solver: waiting for Slurm ({e}); submit it (python -m wbpipe submit), then python -m wbpipe collect "
                        f"{run_dir} --finish")
                    manifest["pending"] = dict(stage="solver", batch=str(e.batch), designs=e.n)
                    break
            elif name == "mdo":
                from .mdo import run_stage as mdo_stage
                out = mdo_stage(cfg, run_dir / "geometry" / "designs.csv", run_dir / "solver" / "results.json", d_stage, log)
            elif name == "web":
                from .page import run_stage as web_stage
                out = web_stage(cfg, run_dir, d_stage, log)
            else:
                from .report import run_stage as report_stage
                out = report_stage(cfg, run_dir, manifest, d_stage, log)
            rec = dict(stamp=stamp, seconds=round(time.time() - t0, 1), finished=time.strftime("%Y-%m-%d %H:%M:%S"), summary=out)
            f_stamp.write_text(json.dumps(rec, indent=1))
            manifest["stages"][name] = rec
            log(f"{name}: done in {hms(rec['seconds'])}")
            forced = True                                              # everything after a rerun stage reruns
        prev = stamp
    manifest["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    return manifest
