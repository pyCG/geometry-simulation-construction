"""The app of 10_Modeling, a local web page with four tabs on one server.

    python -m fesolver.app                 # from 10_Modeling/, opens http://127.0.0.1:8770/
    python -m fesolver.app --port 8771 --no-browser

Calibration: the projects under calibration/ (fesolver.calib.project), each with its test files in tests/tension/, tests/bending/
and tests/module/ (put in by the user or dropped onto the page) and its inputs in project.json: the tests, the specimens, the N-M
interaction and the coupons from the section (fesolver.calib.section), the jobs (fesolver.calib.jobs): a calibration or a mesh
convergence, on the coupons or on the model of the Simulation, each job its own process, saved in job_calibration/ with the state
and percent of each of its cases. A finished job sends its material and its mesh to the Simulation with a click.
Simulation, DOE and Post-processing: fesolver.server mounted under /sim, the model on sub-tabs (geometry, material, mesh,
boundary conditions, loads, analysis, run), linear or nonlinear (fesolver.nlrun), the designs of experiments, the results.

Routes: GET / the page; GET /api/materials; GET /api/projects; POST /api/projects {name, template}; GET, PUT
/api/projects/<p> (the inputs); GET /api/projects/<p>/tests (every test file conditioned, means, statistics); GET
.../tests/signature; POST .../tests/<kind>?filename=; DELETE .../tests/<kind>/<file>; POST .../open?kind=; GET .../results (the
latest calibration on the coupons); GET .../runs, .../runs/<law>/<run>, .../runs/<law>/<run>/step/<k>; GET .../nm?E_r=&eps_cu= (the
N-M interaction); POST .../nm/fit (the sets from the section); GET, POST .../jobs; GET .../jobs/<id>, .../jobs/<id>/curves; POST
.../jobs/<id>/stop, .../jobs/<id>/again; DELETE .../jobs/<id>; POST .../mesh/default {l_e}; /sim/... the routes of fesolver.server;
GET /wb10 the 3-D view of the WB1.0 module on the model of its ATENA run (fesolver.wb10view), GET /api/wb10/runs, .../runs/<run>,
.../runs/<run>/curve, .../runs/<run>/step/<k> (the state of a step as float32 bytes)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from .calib import experiments as ex, jobs as jb, library as lb, project as pj, runs as rn

SOLVER = Path(__file__).resolve().parents[1]
PAGE = Path(__file__).resolve().parent / "app" / "index.html"


def create_app():
    from fastapi import FastAPI, Body, Request
    from fastapi.responses import HTMLResponse, JSONResponse

    app = FastAPI(title="WB FE Solver")
    procs = []                                                   # the processes of the jobs, to reap them

    def folder(name):
        f = pj.ROOT / name
        if not f.is_dir():
            raise FileNotFoundError(name)
        return f

    def err(e, code=400):
        return JSONResponse({"error": str(e)}, status_code=code)

    @app.get("/", response_class=HTMLResponse)
    def page():
        return PAGE.read_text(encoding="utf-8")

    @app.get("/api/projects")
    def projects():
        return dict(root=str(pj.ROOT), projects=pj.projects())

    @app.post("/api/projects")
    def new_project(body: dict = Body(...)):
        try:
            f = pj.create(body.get("name", ""), body.get("template") or None)
        except ValueError as e:
            return err(e)
        return dict(name=f.name)

    @app.get("/api/projects/{name}")
    def get_project(name: str):
        try:
            f = folder(name)
        except FileNotFoundError as e:
            return err(e, 404)
        return dict(inputs=pj.load(f), folder=str(f), defaults=pj.DEFAULTS)

    @app.put("/api/projects/{name}")
    def put_project(name: str, body: dict = Body(...)):
        """The inputs as the page holds them, in full (an option the page removed is gone), over the defaults."""
        import copy
        f = folder(name); pj.save(f, pj._merge(copy.deepcopy(pj.DEFAULTS), body))
        return dict(ok=True)

    @app.get("/api/projects/{name}/tests")
    def tests(name: str):
        f = folder(name); P = pj.load(f)
        return dict(folders={k: str(f / "tests" / k) for k in ex.KINDS}, kinds=pj.scan(f, P))

    @app.get("/api/projects/{name}/tests/signature")
    def signature(name: str):
        f = folder(name)
        sig = [(k, p.name, p.stat().st_mtime, p.stat().st_size) for k in ex.KINDS for p, _ in ex.files(f / "tests" / k)]
        return dict(signature=str(hash(tuple(sig))), n=len(sig))

    @app.post("/api/projects/{name}/tests/{kind}")
    async def upload(name: str, kind: str, request: Request, filename: str):
        if kind not in ex.KINDS:
            return err("unknown kind %s" % kind)
        fn = Path(filename).name
        if Path(fn).suffix.lower() not in ex.TEXT | ex.SHEET | ex.BINARY:
            return err("%s: not a test table (txt, asc, csv, tsv, dat, xlsx)" % fn)
        d = folder(name) / "tests" / kind; d.mkdir(parents=True, exist_ok=True)
        (d / fn).write_bytes(await request.body())
        return dict(ok=True, file=fn)

    @app.delete("/api/projects/{name}/tests/{kind}/{file}")
    def remove(name: str, kind: str, file: str):
        p = folder(name) / "tests" / kind / Path(file).name
        if p.exists():
            trash = folder(name) / "tests" / "_removed"; trash.mkdir(exist_ok=True)
            p.replace(trash / p.name)                            # kept aside, not deleted
        return dict(ok=True)

    @app.post("/api/projects/{name}/open")
    def open_folder(name: str, kind: str = ""):
        p = folder(name) / ("tests/" + kind if kind else "")
        p.mkdir(parents=True, exist_ok=True)
        opener = {"darwin": ["open"], "win32": ["explorer"]}.get(sys.platform, ["xdg-open"])
        subprocess.Popen(opener + [str(p)])
        return dict(ok=True, folder=str(p))

    @app.get("/api/projects/{name}/results")
    def results(name: str):
        r = folder(name) / "results" / "calibration.json"
        if not r.exists():
            return err("not calibrated yet", 404)
        return JSONResponse(json.loads(r.read_text(encoding="utf-8")))

    @app.get("/api/projects/{name}/runs")
    def run_list(name: str):
        return dict(runs=rn.listing(folder(name)))

    @app.get("/api/projects/{name}/runs/{law}/{run}")
    def run_detail(name: str, law: str, run: str):
        try:
            return rn.detail(folder(name), law, run)
        except FileNotFoundError as e:
            return err(e, 404)

    @app.get("/api/projects/{name}/runs/{law}/{run}/step/{k}")
    def run_step(name: str, law: str, run: str, k: int):
        try:
            return rn.step(folder(name), law, run, k)
        except FileNotFoundError as e:
            return err(e, 404)

    # ---- the WB1.0 module on the model of its ATENA run: the 3-D view of the steps the runs saved ------------------------
    @app.get("/wb10", response_class=HTMLResponse)
    def wb10_page():
        return (PAGE.parent / "wb10.html").read_text(encoding="utf-8")

    @app.get("/api/wb10/runs")
    def wb10_runs():
        from . import wb10view as wv
        from .explorer import COOLWARM
        return dict(runs=wv.listing(), coolwarm=COOLWARM)

    @app.get("/api/wb10/runs/{run}")
    def wb10_detail(run: str):
        from fastapi.responses import Response
        from . import wb10view as wv
        try:
            return Response(json.dumps(wv.detail(run)), media_type="application/json")     # the mesh: written out once, not walked by the encoder
        except FileNotFoundError as e:
            return err(e, 404)

    @app.get("/api/wb10/runs/{run}/curve")
    def wb10_curve(run: str):
        from . import wb10view as wv
        try:
            return wv.curve(run)
        except FileNotFoundError as e:
            return err(e, 404)

    @app.get("/api/wb10/runs/{run}/step/{k}")
    def wb10_step(run: str, k: int):
        from fastapi.responses import Response
        from . import wb10view as wv
        try:
            return Response(wv.step(run, k), media_type="application/octet-stream")
        except FileNotFoundError as e:
            return err(e, 404)

    @app.get("/vendor/three.min.js")
    def three():
        from fastapi.responses import FileResponse
        return FileResponse(Path(__file__).resolve().parent / "vendor" / "three.min.js", media_type="application/javascript")

    # ---- the N-M interaction and the coupons from the section -----------------------------------------------------------
    @app.get("/api/projects/{name}/nm")
    def nm(name: str, E_r: float = 0.0, eps_cu: float = 0.0):
        from .calib.section import Section
        f = folder(name)
        try:
            S_ = Section(f)
        except ValueError as e:
            return err(e)
        sets = lb.sets()
        E0 = E_r or next((q["E_r"] for q in sets if q["project"] == name), 115000.0)
        out = dict(S_.interaction(E0, eps_cu or None), E_r=E0)
        r = f / "results" / "section.json"
        if r.exists():
            out["section"] = json.loads(r.read_text(encoding="utf-8"))
        return out

    @app.post("/api/projects/{name}/nm/fit")
    def nm_fit(name: str):
        from .calib.section import Section
        try:
            return Section(folder(name)).calibrate()
        except ValueError as e:
            return err(e)

    # ---- the jobs: a calibration or a mesh convergence, on the coupons or on a module --------------------------------------
    @app.get("/api/projects/{name}/jobs")
    def jobs(name: str):
        for p in procs:
            p.poll()                                             # reap a finished job
        return dict(jobs=jb.listing(folder(name)))

    @app.post("/api/projects/{name}/jobs")
    def job_new(name: str, body: dict = Body(...)):
        try:
            j = jb.create(folder(name), body)
        except ValueError as e:
            return err(e)
        procs.append(jb.start(j))
        return dict(id=j.name)

    @app.get("/api/projects/{name}/jobs/{jid}")
    def job_get(name: str, jid: str):
        try:
            return JSONResponse(jb.detail(folder(name), jid))
        except FileNotFoundError as e:
            return err(e, 404)

    @app.get("/api/projects/{name}/jobs/{jid}/curves")
    def job_curves(name: str, jid: str):
        return dict(curves=jb.curves(folder(name), jid))

    @app.post("/api/projects/{name}/jobs/{jid}/stop")
    def job_stop(name: str, jid: str):
        jb.stop(jb.root(folder(name)) / jid)
        return dict(ok=True)

    @app.post("/api/projects/{name}/jobs/{jid}/again")
    def job_again(name: str, jid: str, body: dict = Body(default={})):
        """A new job with the settings of this one; what it computed is read from the cache."""
        q = json.loads((jb.root(folder(name)) / jid / "job.json").read_text(encoding="utf-8"))
        q.update(body); q["name"] = q.get("name")
        try:
            j = jb.create(folder(name), q)
        except ValueError as e:
            return err(e)
        procs.append(jb.start(j))
        return dict(id=j.name)

    @app.delete("/api/projects/{name}/jobs/{jid}")
    def job_delete(name: str, jid: str):
        st = jb.status_of(jb.root(folder(name)) / jid)
        if st.get("state") in ("running", "starting"):
            return err("the job is running: stop it first", 409)
        jb.remove(folder(name), jid)
        return dict(ok=True)

    @app.post("/api/projects/{name}/mesh/default")
    def mesh_default(name: str, body: dict = Body(...)):
        f = folder(name); P = pj.load(f); P["calibration"]["fe"]["mesh"] = float(body["l_e"]); pj.save(f, P)
        return dict(ok=True, mesh=float(body["l_e"]))

    # ---- the material library and the simulation -------------------------------------------------------------------------
    @app.get("/api/materials")
    def materials():
        return dict(sets=lb.sets())

    from .server import create_app as simulation_app
    app.mount("/sim", simulation_app(out_dir=SOLVER / "simulations", base="/sim"))

    return app


def main(argv=None):
    import argparse
    import threading
    import webbrowser
    import uvicorn
    ap = argparse.ArgumentParser(description="the FE solver app")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args(argv)
    url = "http://127.0.0.1:%d/" % a.port
    print("WB FE Solver at %s  (ctrl-c to stop)" % url, flush=True)
    if not a.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(create_app(), host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
