"""The scan app: a page that compares the scans of a campaign with the analytical module.

    notebooks/scan_app.ipynb                    # the page in the notebook, answered by its kernel (scanapp.widget)
    python -m scanapp.app                       # the same page in a browser tab, from 4_experiments/11_scan_to_simulation, port 8772

The campaign folder data/<campaign>/raw is watched: an STL put there (or dropped onto the page) appears in
the scan list, is calculated on request by the engine (python -m scanapp.engine, its own process) and can then be
analysed: cross-sections of up to three scans against the analytical module, the top-view fields, the 3-D view and
the results table. Everything computed is stored (the pipeline caches, shared with the notebook, and the views),
so a scan is calculated once per module.

Routes: GET / the page; GET /api/state; POST /api/campaign {name, create}; GET /api/scans, /api/scans/signature;
POST /api/scans/upload?filename=&offset=&total= (one piece of the file as the body); POST /api/open; PUT /api/module;
POST /api/presets {name}; POST /api/run {scans, recalculate}; GET /api/status; POST /api/cancel; GET /api/nominal;
GET /api/view/<scan>/heat, /api/view/<scan>/mesh; GET /api/sections/meta?scans=; GET /api/sections/ladder?axis=&scan=;
GET /api/section?scans=&axis=&station=; POST /api/results/export (the CSV into the results folder); GET, PUT /api/ui
(tab, compared scans and the other choices of the page, kept in the campaign's app folder).
"""

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import campaign as cp

PAGE = Path(__file__).resolve().parent / "page" / "index.html"
VENDOR = Path(__file__).resolve().parent / "vendor"

#: where a step of the engine stands when scan_pipeline reports a stage (share of the step done at its start)
SUBSTAGES = {
    "pipeline": {"reading the scan": 0.0, "removing the floor": 0.10, "alignment (ICP)": 0.14,
                 "Method 1: parameter fit": 0.42, "Method 2: facet planes": 0.58, "Method 3: Poisson surface": 0.62,
                 "thickness t and orientation": 0.68, "bolt holes": 0.95},
    "aligned mesh": {"aligned mesh": 0.1},
    "positioning and h": {"positioning fields": 0.0, "h scan (full resolution)": 0.4, "h analytical": 0.85},
}


#: starts the calculation and ends, so the engine's parent is the init process and not this one. VS Code signals every
#: descendant of a kernel by parent pid, on Restart and on Interrupt, whatever its session, and a finished child of a
#: live parent would stay a zombie that reads as alive.
_LAUNCH = """import subprocess, sys
log, pid = sys.argv[1:3]
p = subprocess.Popen(sys.argv[3:], stdin=subprocess.DEVNULL, stdout=open(log, "w"), stderr=subprocess.STDOUT, start_new_session=True)
open(pid, "w").write(str(p.pid))
"""


def _engine_alive(pid):
    """The process is there and is a calculation of this app: a pid the system has since given to another program does
    not count."""
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    # -ww: the whole command; the ps of Linux cuts it to 80 columns when it writes to a pipe
    out = subprocess.run(["ps", "-ww", "-o", "stat=", "-o", "command=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return "scanapp.engine" in out and not out.startswith("Z")


def _read_pid(path):
    try:
        return int(path.read_text())
    except (OSError, ValueError):
        return None


def build_page(page=None):
    """The page as one text for the notebook widget: three.js inlined, there is no server to fetch it from, and the
    web fonts left out (a webview blocks them, elsewhere a slow connection would hold the page back; the system font
    takes over). page: the file in page/, the scan app by default, explorer.html the cross-section explorer (no
    three.js)."""
    path = PAGE if page is None else PAGE.parent / page
    html = re.sub(r'<link [^>]*fonts\.g[^>]*>\n?', "", path.read_text(encoding="utf-8"))
    tag = '<script src="/vendor/three.min.js"></script>'
    if "fonts.g" in html or (page is None and tag not in html):
        raise RuntimeError("the page does not load its resources as expected")
    return html.replace(tag, "<script>" + (VENDOR / "three.min.js").read_text(encoding="utf-8") + "</script>")


def create_app(name, embedded=False):
    """The app of one campaign. embedded: it runs inside the notebook's kernel, so another campaign is opened by the
    widget (app.state.switch_to), never by replacing the process, and nothing is printed into the cell's output."""
    from fastapi import Body, FastAPI, Request
    from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

    from . import engine as en
    from . import views as vw

    sp = cp.activate(name)
    app = FastAPI(title="WB Scan Analysis")
    app.state.name, app.state.switch_to = name, None
    st = dict(module=cp.load_module(name))
    with vw.LOCK:
        cp.configure(st["module"])
    sections = app.state.sections = vw.Sections()
    adir = cp.app_dir(name)
    run_lock = threading.Lock()
    cp.remember_campaign(name)
    for part in (cp.folder(name) / "raw").glob(".*.part"):       # a copy abandoned days ago
        if time.time() - part.stat().st_mtime > 86400:
            part.unlink()
    COOLWARM = vw.coolwarm()

    def err(e, code=400):
        return JSONResponse({"error": str(e)}, status_code=code)

    @app.get("/", response_class=HTMLResponse)
    def page():
        return PAGE.read_text(encoding="utf-8")

    @app.get("/explorer", response_class=HTMLResponse)
    def explorer():
        return (PAGE.parent / "explorer.html").read_text(encoding="utf-8")

    @app.get("/vendor/three.min.js")
    def three():
        return FileResponse(VENDOR / "three.min.js", media_type="application/javascript")

    def state():
        skipped = []
        return dict(campaign=name, campaigns=cp.campaigns(), raw=str(cp.folder(name) / "raw"),
                    cache=sp.CACHE_DIR, out=sp.OUT, app=str(adir), module=st["module"], presets=cp.presets(skipped),
                    bad_presets=skipped,
                    kinds=list(cp.KINDS), params=cp.PARAMS, tag=sp.CACHE_TAG, set=cp.set_name(),
                    coolwarm=COOLWARM, levels=[0.5, 2.0, 4.0, 6.0, 10.0, 15.0, 20.0, 30.0, 40.0])

    @app.get("/api/state")
    def get_state():
        return state()

    @app.post("/api/campaign")
    def switch(body: dict = Body(...)):
        """Another campaign: the server starts again on it, the notebook widget opens it in its kernel."""
        try:
            new = cp.create(body["name"]) if body.get("create") else body["name"]
        except (KeyError, ValueError) as e:
            return err(e)
        if new not in cp.campaigns():
            return err("no campaign %s" % new, 404)
        if new == name:
            return dict(ok=True, campaign=new)
        if status_of().get("state") in ("running", "starting"):
            return err("a calculation is running in %s" % name)
        if embedded:
            app.state.switch_to = new
            return dict(ok=True, campaign=new, switched=True)
        args = [sys.executable, "-m", "scanapp.app", "--campaign", new, "--port", str(app.state.port), "--no-browser"]
        threading.Timer(0.4, lambda: os.execv(sys.executable, args)).start()
        return dict(ok=True, campaign=new, restarting=True)

    # ---------------------------------------------------------------- scans

    @app.get("/api/scans/signature")
    def signature():
        sig, n = cp.signature(name)
        return dict(signature=sig, n=n)

    @app.get("/api/scans")
    def scans():
        with vw.LOCK:
            problems = cp.reload_registry()
            listing = cp.register(name)
            run = status_of()
            rows = []
            for sid, p in listing:
                s = sp.SCAN_REGISTRY.get(sid, {})
                state_, n = _state(sid, p)
                row = dict(id=sid, label=sp.label(sid), file=p.name, group=s.get("group"), specimen=s.get("specimen"),
                           date=s.get("date"), demoulded=s.get("demoulded"), age=sp.age_days(sid),
                           size_mb=round(p.stat().st_size / 1e6, 1), state=state_, cached=n, summary=None,
                           stamp=max((os.path.getmtime(f) for f in sp.cache_files(sid) if os.path.exists(f)), default=0))
                rs = run.get("scans", {}).get(sid)
                if rs and run.get("state") in ("running", "starting") and rs["state"] in ("queued", "running"):
                    row["state"] = rs["state"]
                    row["step"] = rs.get("step")
                elif rs and rs["state"] == "failed" and state_ != "computed" and run.get("set") == cp.set_name():
                    row["state"], row["error"] = "failed", rs.get("error")
                if state_ in ("computed", "stale"):
                    try:
                        row["summary"] = vw.summary(sid, name)
                    except Exception as e:                       # a cache that does not read: report, keep listing
                        row["state"], row["error"] = "failed", "%s: %s" % (type(e).__name__, e)
                rows.append(row)
            labels = [r["label"] for r in rows]
            for r in rows:
                if labels.count(r["label"]) > 1:                 # two scans of a specimen with no date to tell them
                    r["label"] = r["id"]
            order = {"M": 0, "E": 1, "EK": 2}
            rows.sort(key=lambda r: (order.get(r["group"], 3), r["group"] or "", r["specimen"] or r["id"],
                                     r["date"] or "", r["id"]))
            return dict(scans=rows, raw=str(cp.folder(name) / "raw"), set=cp.set_name(), tag=sp.CACHE_TAG, problems=problems)

    def _state(sid, p):
        """As cp.state_of, and a file replaced under a stored result reads as changed whatever its date."""
        state_, n = cp.state_of(sid, p)
        if state_ == "computed" and vw.source_changed(sid, p, name):
            state_ = "stale"
        return state_, n

    @app.post("/api/scans/upload")
    async def upload(request: Request, filename: str, offset: int = 0, total: int = -1):
        """One piece of a file, in order. The file stays hidden from the list until complete and an existing one is
        never replaced."""
        fn = Path(filename).name
        if Path(fn).suffix.lower() != ".stl":
            return err("%s is not an STL" % fn)
        if total == 0:
            return err("%s is empty" % fn)
        dest = cp.folder(name) / "raw" / fn
        if dest.exists():
            return err("%s is already in the folder" % fn, 409)
        part = dest.with_name("." + fn + ".part")
        if offset > 0 and (not part.exists() or part.stat().st_size != offset):
            return err("%s: the piece at %d comes out of order" % (fn, offset), 409)
        with open(part, "wb" if offset == 0 else "ab") as f:
            async for chunk in request.stream():
                f.write(chunk)
        if total >= 0 and part.stat().st_size < total:
            return dict(ok=True, file=fn, done=False)
        os.replace(part, dest)
        return dict(ok=True, file=fn, done=True)

    @app.post("/api/open")
    def open_folder(what: str = "raw"):
        p = {"raw": cp.folder(name) / "raw", "cache": Path(sp.CACHE_DIR), "out": Path(sp.OUT), "app": adir}.get(what)
        if p is None:
            return err("unknown folder %s" % what)
        p.mkdir(parents=True, exist_ok=True)
        subprocess.Popen({"darwin": ["open"], "win32": ["explorer"]}.get(sys.platform, ["xdg-open"]) + [str(p)])
        return dict(ok=True, folder=str(p))

    # ---------------------------------------------------------------- the module

    @app.put("/api/module")
    def put_module(body: dict = Body(...)):
        if status_of().get("state") in ("running", "starting"):
            return err("the module cannot change while a calculation runs")
        try:
            m = cp.clean_module(body)
            with vw.LOCK:
                cp.configure(m)
                sections.clear()
        except (TypeError, ValueError, KeyError) as e:
            with vw.LOCK:
                cp.configure(st["module"])
            return err(e)
        except Exception as e:                                   # a module the geometry cannot build
            with vw.LOCK:
                cp.configure(st["module"])
            return err("the module does not build: %s: %s" % (type(e).__name__, e))
        st["module"] = cp.save_module(m, name)
        return state()

    @app.post("/api/presets")
    def save_preset(body: dict = Body(...)):
        try:
            p = cp.save_preset(body.get("name"), st["module"], overwrite=bool(body.get("overwrite")))
        except FileExistsError as e:
            return err("the preset %s exists" % e, 409)
        except ValueError as e:
            return err(e)
        st["module"]["preset"] = p
        cp.save_module(st["module"], name)
        return state()

    # ---------------------------------------------------------------- the calculation

    def status_of():
        s, pid_f, lf, pr = adir / "status.json", adir / "run.pid", adir / "engine.log", adir / "progress.json"
        pid = _read_pid(pid_f)
        if s.exists():
            try:
                res = json.loads(s.read_text(encoding="utf-8"))
            except ValueError:
                res = dict(state="starting", scans={})
            if res.get("state") == "running" and not _engine_alive(pid):
                res["state"] = "interrupted"
        elif _engine_alive(pid):
            res = dict(state="starting", scans={})
        elif pid and lf.exists():
            res = dict(state="failed", scans={}, error="the calculation stopped before it started")
        else:
            res = dict(state="idle", scans={})
        res["now"] = time.time()
        if lf.exists():
            res["log"] = lf.read_text(encoding="utf-8", errors="replace").splitlines()[-60:]
        sub = None
        if res.get("state") == "running" and pr.exists():
            try:
                sub = json.loads(pr.read_text(encoding="utf-8"))
            except ValueError:
                sub = None
        res["substage"] = sub
        # the share done: finished scans whole, the running one by its finished steps and the stage of its step
        n = max(len(res.get("scans", {})), 1)
        done = 0.0
        for sid, v in res.get("scans", {}).items():
            if v["state"] in ("done", "cached", "failed"):
                done += 1.0
            elif v["state"] == "running":
                f = sum(en.WEIGHTS[k] for k in v.get("steps", {}) if k in en.WEIGHTS)
                k = v.get("step")
                if k in en.WEIGHTS:
                    frac = SUBSTAGES.get(k, {}).get((sub or {}).get("stage"), 0.0)
                    f += en.WEIGHTS[k] * frac
                v["frac"] = min(f, 0.99)
                done += v["frac"]
        res["progress"] = done / n if res.get("scans") else (1.0 if res.get("state") == "done" else 0.0)
        return res

    @app.post("/api/run")
    def run(body: dict = Body(default={})):
        with run_lock:                                           # two clicks start one calculation
            if status_of().get("state") in ("running", "starting"):
                return err("a calculation is running")
            with vw.LOCK:
                known = dict(cp.register(name))
                sids = [s for s in body.get("scans", []) if s in known]
                changed = [s for s in sids if _state(s, known[s])[0] == "stale"]
                cp.save_module(st["module"], name)               # the engine reads the module of this page
            if not sids:
                return err("no scan selected")
            for f in ("status.json", "progress.json", "run.pid"):
                if (adir / f).exists():
                    (adir / f).unlink()
            cmd = [sys.executable, "-m", "scanapp.engine", name] + sids
            cmd += (["--recalculate"] if body.get("recalculate") else []) + (["--recompute", ",".join(changed)] if changed else [])
            subprocess.run([sys.executable, "-c", _LAUNCH, str(adir / "engine.log"), str(adir / "run.pid")] + cmd, cwd=cp.SCANS,
                           check=True, stdin=subprocess.DEVNULL, capture_output=True, timeout=60,
                           env=dict(os.environ, MPLBACKEND="Agg", PYTHONUNBUFFERED="1"))
            return dict(ok=True, pid=_read_pid(adir / "run.pid"))

    @app.get("/api/status")
    def status():
        return status_of()

    @app.post("/api/cancel")
    def cancel():
        pid = _read_pid(adir / "run.pid")
        if _engine_alive(pid):
            try:
                os.killpg(os.getpgid(pid), signal.SIGTERM)
            except OSError:
                pass
        s = adir / "status.json"
        if s.exists():
            res = json.loads(s.read_text(encoding="utf-8"))
            res.update(state="cancelled", finished=time.time())
            for v in res.get("scans", {}).values():
                if v["state"] in ("queued", "running"):
                    v["state"], v["step"] = "cancelled", None
            s.write_text(json.dumps(res), encoding="utf-8")
        return dict(ok=True)

    # ---------------------------------------------------------------- the views

    def computed(sid):
        with vw.LOCK:
            cp.reload_registry()
            return sid in sp.SCAN_REGISTRY and all(os.path.exists(f) for f in sp.cache_files(sid))

    @app.get("/api/nominal")
    def nominal():
        return vw.nominal()

    @app.get("/api/view/{sid}/heat")
    def heat(sid: str):
        if not computed(sid):
            return err("%s is not computed for this module" % sid, 404)
        return FileResponse(vw.ensure(sid, name) / "heat.json", media_type="application/json")

    @app.get("/api/view/{sid}/mesh")
    def mesh(sid: str):
        if not computed(sid):
            return err("%s is not computed for this module" % sid, 404)
        return FileResponse(vw.ensure(sid, name) / "mesh.bin", media_type="application/octet-stream")

    def _sids(scans):
        sids = [s for s in (scans or "").split(",") if s][:3]
        bad = [s for s in sids if not computed(s)]
        if bad:
            raise FileNotFoundError("not computed for this module: %s" % ", ".join(bad))
        return sids

    @app.get("/api/sections/meta")
    def sections_meta(scans: str = ""):
        try:
            return sections.meta(_sids(scans))
        except FileNotFoundError as e:
            return err(e, 404)

    @app.get("/api/sections/ladder")
    def ladder(axis: str, scan: str = ""):
        """Every cut of one scan (none: the design) along one direction, for the slider to move without asking."""
        if axis not in ("x", "y", "z"):
            return err("axis is x, y or z")
        if scan and not computed(scan):
            return err("%s is not computed for this module" % scan, 404)
        return FileResponse(vw.ladder(scan or None, "xyz".index(axis), name), media_type="application/json")

    def warm():
        """The ladders of every computed scan built in the background, so a comparison opens at once; again every
        half minute for scans that finish meanwhile or another module (a stored ladder costs a file check). A scan
        that does not read is tried again the next time, the others go on."""
        if app.state.stop.wait(3):
            return
        while True:
            try:
                with vw.LOCK:
                    ids = [sid for sid, _ in cp.register(name) if all(os.path.exists(f) for f in sp.cache_files(sid))]
            except Exception:                                    # a registry that does not read, as during a hand edit
                ids = []
            for axis in (1, 0, 2):
                for sid in [None] + ids:
                    if app.state.stop.is_set():
                        return
                    try:
                        vw.ladder(sid, axis, name)
                    except Exception as e:
                        if not embedded:
                            print("ladder of %s: %s: %s" % (sid, type(e).__name__, e), flush=True)
            if app.state.stop.wait(30):
                return

    app.state.stop = threading.Event()
    app.state.warm = threading.Thread(target=warm, daemon=True, name="scan-ladders")
    app.state.warm.start()

    @app.get("/api/section")
    def section(axis: str, station: float, scans: str = ""):
        if axis not in ("x", "y", "z"):
            return err("axis is x, y or z")
        try:
            sids = _sids(scans)
            meta = sections.meta(sids)[axis]
            return sections.section(sids, "xyz".index(axis), float(station), meta["marks"])
        except FileNotFoundError as e:
            return err(e, 404)

    @app.post("/api/results/export")
    def results_export():
        """The results table as a CSV in the results folder of the campaign, one file per module."""
        import csv
        rows = [r for r in scans()["scans"] if r.get("summary")]
        path = Path(sp.OUT) / ("scan_results_%s.csv" % cp.set_name())
        with open(path, "w", newline="", encoding="utf-8") as f:
            _results_csv(csv.writer(f), rows)
        return dict(ok=True, file=str(path), n=len(rows))

    def _results_csv(w, rows):
        pars = ["a", "b", "c", "e_x", "e_y", "gamma", "h"]
        w.writerow(["scan", "file", "state", "icp_rms_mm", "rms_rigid_mm", "rms_m1_mm", "rms_m2_mm", "poisson_vs_m2_mm"]
                   + ["%s_fit" % p for p in pars] + ["%s_design" % p for p in pars]
                   + ["h_scan_mean_mm", "dh_mean_mm", "dh_p95_mm", "dh_min_mm", "dh_max_mm", "d_pos_rms_mm",
                      "bolts_matched", "time_s"])
        for r in rows:
            s = r["summary"]
            w.writerow([r["id"], r["file"], r["state"], s["icp_rms"], s["rms"]["rigid"], s["rms"]["m1"], s["rms"]["m2"],
                        s["rms"]["poisson"]] + [s["fit"].get(p, {}).get("value") for p in pars]
                       + [s["fit"].get(p, {}).get("nominal") for p in pars]
                       + [s["h"]["scan_mean"], s["h"]["dh_mean"], s["h"]["dh_p95"], s["h"]["dh_min"], s["h"]["dh_max"],
                          s["dpos"]["rms"], s["bolts"]["matched"], s["t_total"]])

    # ---------------------------------------------------------------- the choices of the page

    @app.get("/api/ui")
    def get_ui():
        p = adir / "ui.json"
        try:
            return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        except ValueError:
            return {}

    @app.put("/api/ui")
    def put_ui(body: dict = Body(...)):
        (adir / "ui.json").write_text(json.dumps(body), encoding="utf-8")
        return dict(ok=True)

    return app


def main(argv=None):
    import argparse
    import webbrowser
    import uvicorn
    ap = argparse.ArgumentParser(description="the scan app")
    ap.add_argument("--campaign", default=None, help="the campaign of the last session when not given")
    ap.add_argument("--port", type=int, default=8772)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args(argv)
    a.campaign = a.campaign or cp.last_campaign()
    if a.campaign not in cp.campaigns():
        raise SystemExit("no campaign %s in %s (one with a raw/ folder)" % (a.campaign, cp.ROOT))
    app = create_app(a.campaign)
    app.state.port = a.port
    url = "http://127.0.0.1:%d/" % a.port
    print("WB Scan Analysis (%s) at %s  (ctrl-c to stop)" % (a.campaign, url), flush=True)
    if not a.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
