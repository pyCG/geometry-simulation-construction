"""The calculation of the scan app, run as its own process so the page stays free while it computes:

    python -m scanapp.engine <campaign> <scan id> [<scan id> ...] [--recalculate]

For every scan, with the module of app/module.json: the pipeline (alignment, Methods 1-3, thickness, bolt holes),
the aligned mesh, the positioning fields and the full-resolution thickness h, then the views of the page. Every
step reads its cache when it exists (the notebook's caches are the same files) and writes it when it computes;
--recalculate deletes the scan's caches first, as --recompute does for the scans whose STL has changed. The heavy steps run in isolated workers of scan_pipeline, as from
the notebook. The state goes to app/status.json after every step, the stage inside a step to app/progress.json
(scan_pipeline._progress), the output to app/engine.log.
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path

from . import campaign as cp

#: share of a scan's computing time per step, for the progress bar (timings of the E scans, 2026-10-03)
WEIGHTS = {"pipeline": 0.50, "aligned mesh": 0.14, "positioning and h": 0.32, "views": 0.04}


class Status:
    def __init__(self, path, scans, module, recalculate):
        self.path = Path(path)
        self.s = dict(state="running", pid=os.getpid(), started=time.time(), finished=None, module=module, set=cp.set_name(),
                      recalculate=recalculate, queue=list(scans), current=None, error=None,
                      scans={sid: dict(state="queued", step=None, steps={}, t0=None, dt_s=None, error=None)
                             for sid in scans})
        self.write()

    def write(self):
        self.s["updated"] = time.time()
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.s), encoding="utf-8")
        os.replace(tmp, self.path)

    def scan(self, sid, **kw):
        self.s["scans"][sid].update(kw)
        self.write()


def run(name, scans, recalculate=False, recompute=()):
    """recompute: scans whose STL has changed, their stored results are deleted as with recalculate."""
    sp = cp.activate(name)
    app = cp.app_dir(name)
    progress = app / "progress.json"
    os.environ["SCAN_PROGRESS"] = str(progress)
    from . import views
    module = cp.load_module(name)
    cp.configure(module)
    paths = dict(cp.register(name))
    # earlier scans of a specimen first: a later one takes their half-turn
    scans = sorted(scans, key=lambda s: (sp.SCAN_REGISTRY.get(s, {}).get("date") or "", s))
    st = Status(app / "status.json", scans, module, recalculate)
    print("module %s %s, tag %r, %d scans" % (module.get("preset") or "custom", sp.KIND, sp.CACHE_TAG, len(scans)), flush=True)
    for sid in scans:
        st.s["current"] = sid
        if sid not in paths:
            st.scan(sid, state="failed", error="no STL of this scan in raw/")
            continue
        t_scan = time.time()
        st.scan(sid, state="running", t0=t_scan)
        print("\n=== %s  (%s)" % (sid, paths[sid].name), flush=True)
        steps = {}
        try:
            delete = recalculate or sid in recompute
            if delete or not all(os.path.exists(f) for f in sp.cache_files(sid)):
                problem = cp.stl_problem(paths[sid])             # before anything stored goes
                if problem:
                    print(problem, flush=True)
                    st.scan(sid, state="failed", step=None, error=problem, dt_s=time.time() - t_scan)
                    continue
            if delete:
                for f in sp.cache_files(sid):
                    if os.path.exists(f):
                        os.remove(f)
            was = [os.path.exists(f) for f in sp.cache_files(sid)]
            cached = all(was)
            computes = {"pipeline": not was[0], "aligned mesh": not was[1], "positioning and h": not all(was[2:])}

            def step(key, fn):
                st.scan(sid, step=key)
                if progress.exists():
                    progress.unlink()
                t0 = time.time()
                out = fn()
                steps[key] = time.time() - t0
                st.scan(sid, steps=dict(steps))
                return out

            r = step("pipeline", lambda: sp.process_module(sid))
            sp.RESULTS[sid] = r
            step("aligned mesh", lambda: sp.get_aligned_mesh(sid))
            step("positioning and h", lambda: sp._compute_positioning(r))
            if not cached:
                # the computing time of each step: measured now where it computed, kept from an earlier
                # calculation where it read a cache (the pipeline's own record for the pipeline)
                tm = views.timing(sid, name).get("steps", {})
                tm["pipeline"] = r["timings"]["total_s"]
                tm.update({k: v for k, v in steps.items() if computes.get(k)})
                (views.view_dir(sid, name) / "timing.json").write_text(json.dumps(dict(steps=tm)), encoding="utf-8")
            step("views", lambda: (views.ensure(sid, name), views.summary(sid, name), ladders(views, sid, name)))
            sp.RESULTS.pop(sid, None)
            st.scan(sid, state="cached" if cached else "done", step=None, dt_s=time.time() - t_scan)
        except Exception as e:                                   # one failed scan does not stop the others
            traceback.print_exc()
            sys.stdout.flush()
            st.scan(sid, state="failed", step=None, error=reason(e, app / "engine.log", sid), dt_s=time.time() - t_scan)
    failed = [s for s, v in st.s["scans"].items() if v["state"] == "failed"]
    st.s.update(state="failed" if failed and len(failed) == len(scans) else "done", current=None,
                finished=time.time(), error=("%d of %d scans failed" % (len(failed), len(scans))) if failed else None)
    st.write()
    if progress.exists():
        progress.unlink()
    print("\nfinished in %s" % hms(time.time() - st.s["started"]), flush=True)


def ladders(views, sid, name):
    """The stored cuts of a scan. They spare the page a wait and nothing more: a failure is no failed scan, the page
    builds them when it needs them."""
    for axis in (1, 0, 2):
        try:
            views.ladder(sid, axis, name)
        except Exception:
            traceback.print_exc()
            sys.stdout.flush()


def reason(e, log, sid):
    """What went wrong, in one line: for a failed isolated worker its own last exception from this scan's part of the
    log (the worker writes there), not the command that started it."""
    import re
    import subprocess
    if isinstance(e, subprocess.CalledProcessError) and log.exists():
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
        start = max((i for i, ln in enumerate(lines) if ln.startswith("=== %s " % sid)), default=0)
        for ln in reversed(lines[start:]):
            if re.match(r"^[A-Za-z_][\w.]*(Error|Exception|Interrupt)\b", ln) and "CalledProcessError" not in ln:
                return "in the worker: " + ln.strip()[:300]
        return "the worker stopped (exit code %s), see the log" % e.returncode
    return ("%s: %s" % (type(e).__name__, e))[:300]


def hms(s):
    s = int(round(s or 0))
    return "%dh%02dm%02ds" % (s // 3600, s % 3600 // 60, s % 60)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="the calculation of the scan app")
    ap.add_argument("campaign")
    ap.add_argument("scans", nargs="+")
    ap.add_argument("--recalculate", action="store_true")
    ap.add_argument("--recompute", default="", help="scans whose STL has changed, comma separated")
    a = ap.parse_args(argv)
    run(a.campaign, a.scans, a.recalculate, [s for s in a.recompute.split(",") if s])


if __name__ == "__main__":
    main()
