"""Command line.

    python -m wbpipe run config/smoke.yaml                    # the four stages, only what changed
    python -m wbpipe run config/pilot_m7.yaml --recalculate solver
    python -m wbpipe run config/pilot_m7.yaml --until solver
    python -m wbpipe check config/pilot_m7.yaml               # validate the configuration only
    python -m wbpipe serve runs/pilot_m7 --port 8790          # the app: Geometry, DoE, Experiment, MDO, Modeling, Surrogate, 3D Scans; surrogate API at /surrogate
    python -m wbpipe view runs/pilot_m7 --design 93bf65ec7c      # one design in the browser (vtk.js page)
    python -m wbpipe record <case.json> --out <dir>             # a solver case with rovings, cracks and interface recorded
    python -m wbpipe doe --sets reference,screening,validation --processes 4   # the FE campaign of the module surrogate (wbpipe.doe_fe)
    python -m wbpipe submit config/pilot_m7_slurm_gpu.yaml       # solver stage as a Slurm array job: scripts in runs/<run>/slurm/ (dry run)
    python -m wbpipe submit config/smoke.yaml --fake            # the array tasks here, one after the other, then collect
    python -m wbpipe submit config/pilot_m7_slurm_gpu.yaml --no-dry-run   # on the cluster login node: sbatch
    python -m wbpipe collect runs/pilot_m7 [--finish]          # the Slurm results into solver/results/ [and MDO, web page, report]
    python -m wbpipe task runs/<run>/slurm/<batch>/tasks.json  # one array task (the job script calls it)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import load_config
from .paths import RUNS
from .pipeline import STAGES, run


def main(argv=None):
    ap = argparse.ArgumentParser(prog="wbpipe")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("config"); r.add_argument("--out", default=str(RUNS))
    r.add_argument("--recalculate", nargs="*", default=[], choices=list(STAGES) + ["all"])
    r.add_argument("--until", default="report", choices=STAGES)
    c = sub.add_parser("check"); c.add_argument("config")
    s = sub.add_parser("serve"); s.add_argument("run_dir"); s.add_argument("--port", type=int, default=8790); s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--config", default=None, help="the config of the run (default config/<run>.yaml)"); s.add_argument("--no-browser", action="store_true")
    w = sub.add_parser("view"); w.add_argument("run_dir"); w.add_argument("--design", default=None)
    rc = sub.add_parser("record"); rc.add_argument("case"); rc.add_argument("--out", required=True)
    dq = sub.add_parser("doe"); dq.add_argument("--sets", default="reference,screening,validation,fill,test,noise"); dq.add_argument("--processes", type=int, default=4); dq.add_argument("--law", default="m7", choices=["m7", "elastic"]); dq.add_argument("--limit", type=int, default=0); dq.add_argument("--doe-csv", default=""); dq.add_argument("--stage", default=""); dq.add_argument("--no-self-weight", action="store_true")
    dq.add_argument("--threads", type=int, default=None); dq.add_argument("--tag", default="")
    sb = sub.add_parser("submit", help="the solver stage as one Slurm array job (executor.slurm of the config)")
    sb.add_argument("config"); sb.add_argument("--out", default=str(RUNS))
    g = sb.add_mutually_exclusive_group()
    g.add_argument("--dry-run", dest="mode", action="store_const", const="dry", help="write the scripts and print the commands (default)")
    g.add_argument("--no-dry-run", dest="mode", action="store_const", const="sbatch", help="sbatch the job (on the cluster)")
    g.add_argument("--fake", dest="mode", action="store_const", const="fake", help="run the array tasks here in sequence, then collect")
    sb.set_defaults(mode="dry")
    sb.add_argument("--resubmit", action="store_true", help="also the designs that wait in submitted batches")
    co = sub.add_parser("collect", help="results of the Slurm batches into solver/results/"); co.add_argument("run_dir")
    co.add_argument("--finish", action="store_true", help="then run the rest of the chain with the run's configuration")
    tk = sub.add_parser("task", help="one Slurm array task"); tk.add_argument("tasks"); tk.add_argument("--index", type=int, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "check":
        cfg = load_config(a.config); print(f"{a.config}: valid ({cfg.name}, {cfg.design.n_designs} designs, law {cfg.solver.law})")
    elif a.cmd == "run":
        run(load_config(a.config), Path(a.out), tuple(a.recalculate), a.until, log=lambda *x: print(*x, flush=True))
    elif a.cmd == "doe":
        from .doe_fe import run_doe
        from pathlib import Path as _P
        t = run_doe(a.sets.split(","), a.processes, log=lambda *x, **k: print(*x, flush=True), threads=a.threads, tag=a.tag, law=a.law, limit=a.limit,
                    doe_csv=_P(a.doe_csv) if a.doe_csv else None, stage_dir=_P(a.stage) if a.stage else None, self_weight=not a.no_self_weight)
        print(t.groupby("set").agg(runs=("uid", "size"), ok=("ok", "sum")).to_string())
    elif a.cmd == "submit":
        from .slurm import submit
        submit(load_config(a.config), Path(a.out), a.mode, a.resubmit, log=lambda *x: print(*x, flush=True))
    elif a.cmd == "collect":
        from .slurm import collect, finish
        n = collect(Path(a.run_dir), log=lambda *x: print(*x, flush=True))
        if a.finish:
            finish(Path(a.run_dir), log=lambda *x: print(*x, flush=True))
        return 1 if n["batches"] == 0 else 0
    elif a.cmd == "task":
        from .slurm import run_task
        return run_task(a.tasks, a.index)
    elif a.cmd == "record":
        from .solver import record_case
        print("recorded:", record_case(a.case, a.out))
    elif a.cmd == "view":
        import webbrowser
        page = Path(a.run_dir).resolve() / "web" / "index.html"
        if not page.exists():
            sys.exit(f"no page {page}; run the pipeline with web.page true")
        webbrowser.open(page.as_uri() + (f"#design={a.design}" if a.design else "")); print("browser:", page)
    else:
        import threading
        import uvicorn
        import webbrowser
        from .app import create_app
        url = f"http://{a.host}:{a.port}/"
        if not a.no_browser:
            threading.Timer(2.0, lambda: webbrowser.open(url)).start()
        print("app:", url, "(the surrogate API under /surrogate)")
        uvicorn.run(create_app(Path(a.run_dir), a.config), host=a.host, port=a.port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
