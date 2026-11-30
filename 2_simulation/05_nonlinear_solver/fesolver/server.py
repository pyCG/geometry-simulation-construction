"""Local server behind the setup page: geometry for new parameters, FE runs with progress.

    python -m fesolver.server --port 8765            # from 10_Modeling/, then open http://127.0.0.1:8765/

or, in a notebook, ``url = serve()`` starts it in a background thread.  Routes:
GET / (the setup page for the current geometry), GET /ping, POST /geometry
{kind, parameters, assembly} -> geometry record, POST /solve {case} -> starts
the run in a worker thread and returns a job id, GET /status/<job> -> percent,
stage, elapsed, done, error and the results location, GET /runs (the results
in the output folder, newest first, for the post-processing tab), GET
/results/<name> (the explorer page the run wrote), GET /outputs/<file> (the
results JSON the page mounts).  Job list, persistent in <out>/jobs.json: GET
/jobs (the list and whether the runner is active), POST /jobs {case} (add a
queued job, unique name), POST /jobs/run (run every queued job one after the
other in a worker thread), POST /jobs/<id>/run (queue and run that job alone,
or add it to the running scope), POST /jobs/<id>/requeue, DELETE /jobs/<id>,
DELETE /jobs (the finished ones).  A finished job keeps its results location, so the
page opens it without computing again.  One run at a time (gmsh is not thread
safe; the whole package is reloaded from disk before a build, a mesh or a run when a source changed).  CORS is open, so the page embedded in a notebook (srcdoc iframe) can
talk to it.
"""
from __future__ import annotations

import importlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path


def create_app(out_dir="outputs", kind="TMSE", assembly=None, base="", nl_module="fesolver.nlrun", nl_env=None):
    """The server; ``base`` is the path it is mounted under, for the requests of its page ("" when it runs alone).
    ``nl_module``: the module a nonlinear run is started with (``python -m <nl_module> case.json --out <dir>``), with
    ``nl_env`` added to its environment; the production pipeline passes its step recorder (wbpipe.record_nl)."""
    from fastapi import FastAPI, Body
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

    from . import (elements as _el, material as _mat, geometry as _geo, mesh as _mesh, constraints as _con, results as _res, hex20 as _hex20,
                   swept_mesh as _swept, run as _run, cases as _cases, presets as _presets, curves as _curves, explorer as _explorer,
                   setup_page as _setup_page)

    mods = [_el, _mat, _geo, _mesh, _con, _res, _hex20, _swept, _run, _cases, _presets, _curves, _explorer, _setup_page]      # dependency order: a module after the ones it imports from
    stamps = {m.__name__: Path(m.__file__).stat().st_mtime for m in mods}
    jobs, lock = {}, threading.Lock()

    def fresh():
        """Reload the package when any of its sources changed since it was imported, in
        dependency order so that every ``from .x import y`` binds the current code, so
        a server left running in a notebook kernel builds, meshes and solves with the
        code on disk after an edit.  Not while a run holds the lock (gmsh and the
        constants stay as they are)."""
        if lock.locked() or all(Path(m.__file__).stat().st_mtime == stamps[m.__name__] for m in mods):
            return
        for m in mods:
            importlib.reload(m)
            stamps[m.__name__] = Path(m.__file__).stat().st_mtime

    def build_setup_page(*a, **k):
        fresh()
        return _setup_page.build_setup_page(*a, **k)

    def geometry_json(*a, **k):
        fresh()
        return _setup_page.geometry_json(*a, **k)

    def run_case(*a, **k):
        return _run.run_case(*a, **k)          # the caller reloads before it takes the lock
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    current = dict(procs={}, stop=False, names=set())             # the nonlinear processes in progress, by case name; names: the ones stopped alone

    def is_nonlinear(case):
        return (case.get("analysis") or {}).get("law") in ("c2", "m7")

    def solve_nonlinear(case, progress, threads=None):
        """Cementitious2 or M7: the case in its own process (python -m fesolver.nlrun), followed through its status
        file, so the server stays free, several run at once and each can be stopped; a stopped run keeps the steps it
        finished. threads: the cores of this run when several run at once."""
        name = case.get("name", "case")
        f = out / f"{name}_nl_input.json"
        f.write_text(json.dumps(case), encoding="utf-8")
        st = out / f"{name}_status.json"
        st.unlink(missing_ok=True)
        env = dict(os.environ, **(nl_env or {}), **({"OMP_NUM_THREADS": str(threads), "OPENBLAS_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads), "FESOLVER_FIT_PROCS": str(threads)} if threads else {}))
        if not current["procs"]:
            current["stop"] = False
        p = current["procs"][name] = subprocess.Popen([sys.executable, "-m", nl_module, str(f), "--out", str(out)], cwd=Path(__file__).resolve().parents[1],
                                                      stdout=open(out / f"{name}_nl.log", "w"), stderr=subprocess.STDOUT, start_new_session=True, env=env)
        while p.poll() is None:
            time.sleep(1.0)
            try:
                q = json.loads(st.read_text(encoding="utf-8"))
                progress(q.get("percent", 0.0), q.get("stage", ""))
            except (OSError, ValueError):
                pass
        current["procs"].pop(name, None)
        meta_f = out / f"{name}_nl_meta.json"
        stopped = current["stop"] or name in current["names"]; current["names"].discard(name)
        if p.returncode != 0:
            if stopped and meta_f.exists() and json.loads(meta_f.read_text(encoding="utf-8")).get("curve", {}).get("F"):
                from .nlrun import export
                export(name, out)                                 # the results of the steps it finished
            elif stopped:
                raise RuntimeError("stopped before the first step")
            else:
                q = json.loads(st.read_text(encoding="utf-8")) if st.exists() else {}
                raise RuntimeError(q.get("error") or (out / f"{name}_nl.log").read_text(encoding="utf-8", errors="ignore")[-400:])
        m = json.loads(meta_f.read_text(encoding="utf-8"))
        c = m["curve"]
        i = int(max(range(len(c["F"])), key=lambda k: c["F"][k] if c["resid"][k] <= 0.25 else -1.0))
        scal = [dict(name="F_max", value=c["F"][i] / 1e3, unit="kN", note="largest force of a step with a residual up to 25 %"), dict(name="w(F_max)", value=c["w"][i], unit="mm", note="deflection there"),
                dict(name="K_0", value=c["F"][0] / max(c["w"][0], 1e-30) / 1e3, unit="kN/mm", note="force over deflection of the first step"),
                dict(name="broken", value=c["broken"][-1], unit="pieces", note="roving pieces broken at the end"), dict(name="steps", value=len(c["F"]), unit="-", note="steps computed")]
        return dict(name=name, seconds=round(m["seconds"], 1), mesh=dict(l_e=m["l_e"], nodes=m["nodes"], tets=m["tets"], dofs=m["dofs"], retained=m["retained"], tie_rows=m["dofs"] - m["retained"]),
                    cases=[dict(name="nonlinear", scalars=scal)], stopped=bool(stopped))

    def solve_any(case, progress, threads=None):
        """The run of a case, linear or nonlinear, as one record."""
        if is_nonlinear(case):
            return solve_nonlinear(case, progress, threads)
        res = run_case(case, out, verbose=False, progress=progress)
        keep_linear_case(res.meta["name"], case)
        return dict(name=res.meta["name"], seconds=res.meta["seconds"], mesh=res.meta["mesh"], cases=[dict(name=c.name, scalars=c.scalars) for c in res.cases], stopped=False)

    def keep_linear_case(name, case):
        """The case of a linear run next to its results (<name>_case.json, as <name>_nl_case.json of a nonlinear run), so a click
        on its row of the job list opens it in pre-processing, mesher included."""
        try:
            (out / f"{name}_case.json").write_text(json.dumps(case), encoding="utf-8")
        except (OSError, TypeError, ValueError):
            pass
    assembly = assembly or {"n_x": 1, "n_y": 1}
    state = dict(geom=geometry_json(kind, None, assembly), case=None)       # no preset supports or loads
    model_path = out / "current_model.json"                        # the model on the page, kept over a restart
    if model_path.exists():
        try:
            c0 = json.loads(model_path.read_text(encoding="utf-8"))
            state.update(geom=geometry_json(c0.get("kind", kind), c0.get("parameters"), c0.get("assembly")), case=c0)
        except Exception:
            pass
    jobs_path = out / "jobs.json"                                  # the persistent job list
    JOBS = json.loads(jobs_path.read_text(encoding="utf-8")) if jobs_path.exists() else []
    for j in JOBS:
        if j.get("status") == "running":                           # interrupted by a restart
            j["status"] = "queued"
    runner = {"thread": None, "only": None, "parallel": 1}       # only: the job ids the runner is limited to (None = every queued job); parallel: nonlinear jobs at once

    def save_jobs():
        jobs_path.write_text(json.dumps(JOBS, indent=1), encoding="utf-8")

    def runner_alive():
        t = runner["thread"]
        return t is not None and t.is_alive()

    def run_one(j, threads=None):
        try:
            fresh()
            if is_nonlinear(j["case"]):                            # its own process: no gmsh in this one, several at once
                res = solve_any(j["case"], lambda p, m: j.update(percent=float(p), stage=m), threads)
            else:
                with lock:
                    res = solve_any(j["case"], lambda p, m: j.update(percent=float(p), stage=m))
            name = res["name"]
            j.update(status="done", percent=100.0, stage="stopped" if res["stopped"] else "done", seconds=res["seconds"], results_url=f"/results/{name}",
                     data_url=f"/outputs/{name}_results.json", scalars=res["cases"])
        except Exception as e:
            st = "stopped" if "stopped before the first step" in str(e) else "failed"
            j.update(status=st, stage=st, error=None if st == "stopped" else f"{type(e).__name__}: {e}")
        save_jobs()

    def run_queue():
        """The queued jobs in order: the linear ones one at a time, the nonlinear ones up to the parallel setting at once."""
        pool = []
        while True:
            pool = [t for t in pool if t[0].is_alive()]
            only, par = runner["only"], max(1, int(runner["parallel"]))
            j = next((x for x in JOBS if x["status"] == "queued" and (only is None or x["id"] in only)), None)
            if j is None and not pool:
                break
            linear = j is not None and not is_nonlinear(j["case"])
            busy = any(not t[1] for t in pool)                     # a linear job holds the queue
            if j is None or len(pool) >= par or busy or (linear and pool):
                time.sleep(0.5)
                continue
            j.update(status="running", percent=0.0, stage="starting", error=None)
            save_jobs()
            threads = max(1, (os.cpu_count() or 8) // par) if par > 1 else None
            t = threading.Thread(target=run_one, args=(j, threads), daemon=True, name=f"fesolver-job-{j['id']}")
            t.start()
            pool.append((t, not linear))

    def jobs_public():
        return dict(jobs=JOBS, running=runner_alive())

    app = FastAPI(title="fesolver")
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    @app.get("/ping")
    def ping():
        return {"ok": True, "time": time.strftime("%H:%M:%S"), "busy": lock.locked()}

    @app.get("/", response_class=HTMLResponse)
    def index():
        return build_setup_page(state["geom"], state["case"], server=base)

    @app.post("/case")
    def keep_case(case: dict = Body(...)):
        """The model as the page holds it: the next page and a restart open it."""
        state["case"] = case
        model_path.write_text(json.dumps(case), encoding="utf-8")
        return {"ok": True}

    @app.post("/geometry")
    def geometry(body: dict = Body(...)):
        try:
            g = geometry_json(body.get("kind", "TMSE"), body.get("parameters"), body.get("assembly"), web=body.get("web"), real=body.get("real"), extra=body.get("extra_solids"), tie=body.get("tie"),
                              quarter=bool(body.get("module_quarter")))
        except Exception as e:
            return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=400)
        state["geom"] = g
        return g

    @app.post("/line")
    def line(body: dict = Body(...)):
        """The pieces of a line on the facets of the assembly: {kind, parameters, assembly, p0, p1} -> [(module, facet, a, b)]."""
        from .geometry import assembly_solids, build_module, locate_line, resolve_instructions
        try:
            solids = assembly_solids(build_module(body.get("parameters")), body.get("kind", "TMSE"), resolve_instructions(body.get("assembly")), web=body.get("web"))
            pieces = locate_line(solids, body["p0"], body["p1"])
        except Exception as e:
            return JSONResponse({"error": f"{e}"}, status_code=400)
        if not pieces:
            return JSONResponse({"error": "the line lies on no facet: both of its points must be in the plane of a facet"}, status_code=400)
        return {"pieces": pieces}

    @app.post("/mesh")
    def mesh(body: dict = Body(...)):
        """Surface mesh of the assembly for the setup page (the swept mesh of the case's element, current element size)."""
        import numpy as np
        fresh()
        from .geometry import apply_lines, assembly_solids, bolt_records, build_module, resolve_instructions
        from .mesh import mesh_assembly
        from .run import skin_of
        try:
            mod = build_module(body.get("parameters"))
            instructions = resolve_instructions(body.get("assembly"))
            from .real_assembly import case_solids
            solids = apply_lines(case_solids(body, mod, body.get("kind", "TMSE"), instructions)[0], body)
            if not body.get("real"):
                bolt_records(mod, body.get("kind", "TMSE"), instructions, solids)
            l_e = float(body.get("mesh_size", mod.h))
            import time
            t0 = time.perf_counter()
            m = _run.mesh_case(body, solids, l_e)                     # the swept mesh with the case's element (Gmsh removed 27 Nov 2026)
            t_mesh = time.perf_counter() - t0
            sk, info = _run.mesh_info(m, body, l_e, t_mesh, {s["index"]: s for s in solids})
        except Exception as e:
            return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=400)
        try:                                               # the element quality of the Mesh view (fesolver/mesh_quality.py)
            from .mesh_quality import quality_view
            quality = quality_view(m, sk["index"])
        except Exception as e:
            quality = dict(error=f"{type(e).__name__}: {e}")
        return dict(nodes=np.round(sk["nodes"], 3).tolist(), tris=sk["tris"].tolist(), tri_module=sk["tri_module"].tolist(), quality=quality,
                    tri_facet=sk["tri_facet"].tolist(), edges=sk["mesh_edges"].tolist(), edge_module=sk["mesh_edge_module"].tolist(),
                    edge_facet=sk["mesh_edge_facet"].tolist(), info=info)

    def worker(job, case):
        j = jobs[job]
        try:
            fresh()
            with lock:
                res = solve_any(case, lambda p, m: j.update(percent=float(p), stage=m))
            name = res["name"]
            j.update(done=True, percent=100.0, stage="stopped" if res["stopped"] else "done", name=name, results_url=f"/results/{name}",
                     data_url=f"/outputs/{name}_results.json", mesh=res["mesh"], cases=res["cases"])
            state["case"] = case
        except Exception as e:
            j.update(done=True, error=f"{type(e).__name__}: {e}", stage="failed")

    @app.post("/solve")
    def solve(case: dict = Body(...)):
        if lock.locked():
            return JSONResponse({"error": "a run is in progress, wait for it to finish"}, status_code=409)
        job = uuid.uuid4().hex[:8]
        jobs[job] = dict(job=job, percent=0.0, stage="queued", started=time.time(), done=False, error=None)
        threading.Thread(target=worker, args=(job, case), daemon=True, name=f"fesolver-{job}").start()
        return {"job": job}

    @app.post("/stop")
    def stop():
        """Stop the nonlinear run in progress; the steps it finished stay as its results."""
        ps = [p for p in current["procs"].values() if p.poll() is None]
        if not ps:
            return JSONResponse({"error": "no nonlinear run in progress"}, status_code=409)
        current["stop"] = True
        for p in ps:
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGTERM)
            except OSError:
                p.terminate()
        return {"ok": True}

    @app.get("/status/{job}")
    def status(job: str):
        j = jobs.get(job)
        if j is None:
            return JSONResponse({"error": "unknown job"}, status_code=404)
        return {**j, "elapsed": round(time.time() - j["started"], 1)}

    @app.post("/simulate")
    def simulate(case: dict = Body(...)):
        t = time.time()
        try:
            fresh()
            with lock:
                res = run_case(case, out, verbose=False)
            keep_linear_case(res.meta["name"], case)
        except Exception as e:
            return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=400)
        state["case"] = case
        name = res.meta["name"]
        return dict(name=name, seconds=round(time.time() - t, 1), mesh=res.meta["mesh"], results_url=f"/results/{name}",
                    data_url=f"/outputs/{name}_results.json", cases=[dict(name=c.name, scalars=c.scalars) for c in res.cases])

    @app.get("/runs")
    def runs():
        """The results written to the output folder, newest first (post-processing tab)."""
        items = []
        for p in sorted(out.glob("*_results.json"), key=lambda q: q.stat().st_mtime, reverse=True):
            name = p.name[: -len("_results.json")]
            items.append(dict(name=name, date=time.strftime("%Y-%m-%d %H:%M", time.localtime(p.stat().st_mtime)), nonlinear=(out / f"{name}_nl_meta.json").exists(),
                              size_mb=round(p.stat().st_size / 1e6, 1), page=(out / f"{name}_explorer.html").exists()))
        return {"runs": items}

    @app.get("/curves")
    def curves_list():
        """Force against deflection of every run of the output folder that has one, and the tests and references of their groups."""
        fresh()
        try:
            return _curves.listing(out)
        except Exception as e:
            return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=400)

    @app.post("/curves/edit")
    def curves_edit(body: dict = Body(...)):
        """A change of the groups of the comparison: {action: add | rename | delete | assign | import | remove, ...}."""
        fresh()
        try:
            a = dict(body); return _curves.edit(out, a.pop("action", ""), **a)
        except Exception as e:
            return JSONResponse({"error": f"{e}"}, status_code=400)

    @app.post("/runs/remove")
    def runs_remove(body: dict = Body(...)):
        """A run out of the output folder, into <out>/_removed/ (fesolver.curves.remove_run)."""
        fresh()
        try:
            return _curves.remove_run(out, str(body["name"]))
        except Exception as e:
            return JSONResponse({"error": f"{e}"}, status_code=400)

    @app.get("/presets")
    def presets_list():
        """The predefined simulations (fesolver.presets): name, title, note, source."""
        fresh()
        return {"presets": _presets.catalogue()}

    @app.get("/presets/{name}")
    def presets_case(name: str):
        """One predefined simulation as a case, built on the geometry of its parameters."""
        fresh()
        try:
            return _presets.case(name)
        except Exception as e:
            return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=400)

    @app.get("/jobs")
    def jobs_list():
        return jobs_public()

    @app.post("/jobs")
    def jobs_add(body: dict = Body(...)):
        """Add a case as a queued job; its name is made unique in the list (the results file carries it)."""
        case = dict(body.get("case") or body)
        base = str(case.get("name") or "case")
        names = {j["name"] for j in JOBS}
        name, k = base, 2
        while name in names:
            name, k = f"{base}_{k}", k + 1
        case["name"] = name
        j = dict(id=uuid.uuid4().hex[:8], name=name, case=case, status="queued", percent=0.0, stage="", seconds=None, error=None,
                 added=time.strftime("%Y-%m-%d %H:%M"))
        JOBS.append(j)
        save_jobs()
        return j

    def start_runner(only):
        if runner_alive():                                         # widen or extend the scope of the running thread
            if only is None or runner["only"] is None:
                runner["only"] = None
            else:
                runner["only"] |= only
            return
        runner["only"] = only
        runner["thread"] = threading.Thread(target=run_queue, daemon=True, name="fesolver-jobs")
        runner["thread"].start()

    @app.post("/jobs/run")
    def jobs_run(body: dict = Body(default={})):
        """Solve all: every queued job, the nonlinear ones up to {parallel} at once."""
        runner["parallel"] = int(body.get("parallel", runner["parallel"]))
        if any(j["status"] == "queued" for j in JOBS):
            start_runner(None)
        return jobs_public()

    @app.post("/jobs/{job_id}/run")
    def jobs_run_one(job_id: str):
        """Solve one job: queued again (results dropped) and run alone, or within the scope already running."""
        j = next((x for x in JOBS if x["id"] == job_id), None)
        if j is None:
            return JSONResponse({"error": "unknown job"}, status_code=404)
        if j["status"] == "running":
            return JSONResponse({"error": "the job is running"}, status_code=409)
        for k in ("results_url", "data_url", "scalars", "seconds"):
            j.pop(k, None)
        j.update(status="queued", percent=0.0, stage="", error=None)
        save_jobs()
        start_runner({job_id})
        return jobs_public()

    @app.post("/jobs/{job_id}/requeue")
    def jobs_requeue(job_id: str):
        j = next((x for x in JOBS if x["id"] == job_id), None)
        if j is None:
            return JSONResponse({"error": "unknown job"}, status_code=404)
        if j["status"] == "running":
            return JSONResponse({"error": "the job is running"}, status_code=409)
        for k in ("results_url", "data_url", "scalars", "seconds"):
            j.pop(k, None)
        j.update(status="queued", percent=0.0, stage="", error=None)
        save_jobs()
        return jobs_public()

    @app.post("/jobs/stop")
    def jobs_stop_many(body: dict = Body(...)):
        """Stop several jobs at once (the points of a DoE): each as /jobs/{id}/stop."""
        for i in body.get("ids") or []:
            jobs_stop(str(i))
        return jobs_public()

    @app.post("/jobs/{job_id}/stop")
    def jobs_stop(job_id: str):
        """Stop one job (user, 19 Nov 2026: "stop the runs that are shown in the menu"): a queued one is taken out of the queue
        (status stopped, run it again from the list), a running nonlinear one ends its process and keeps the steps it finished."""
        j = next((x for x in JOBS if x["id"] == job_id), None)
        if j is None:
            return JSONResponse({"error": "unknown job"}, status_code=404)
        if j["status"] == "queued":
            j.update(status="stopped", stage="stopped before it ran", percent=0.0)
            save_jobs()
            return jobs_public()
        if j["status"] != "running":
            return JSONResponse({"error": f"the job is {j['status']}"}, status_code=409)
        name = (j.get("case") or {}).get("name", "case")
        p = current["procs"].get(name)
        if p is None or p.poll() is not None:
            return JSONResponse({"error": "a linear run cannot be stopped, it ends in seconds"}, status_code=409)
        current["names"].add(name)
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGTERM)
        except OSError:
            p.terminate()
        return jobs_public()

    @app.delete("/jobs/{job_id}")
    def jobs_delete(job_id: str):
        j = next((x for x in JOBS if x["id"] == job_id), None)
        if j is None:
            return JSONResponse({"error": "unknown job"}, status_code=404)
        if j["status"] == "running":
            return JSONResponse({"error": "the job is running"}, status_code=409)
        JOBS.remove(j)
        save_jobs()
        return jobs_public()

    @app.delete("/jobs")
    def jobs_clear():
        """Remove the finished jobs (done and failed); the results files stay."""
        JOBS[:] = [j for j in JOBS if j["status"] in ("queued", "running")]
        save_jobs()
        return jobs_public()

    # ---- design of experiments: factors over the module parameters of a template case, one job per point -------------
    def doe_path(name):
        return out / ("doe_%s.json" % "".join(c for c in name if c.isalnum() or c in "-_"))

    @app.post("/doe")
    def doe_new(body: dict = Body(...)):
        """A design from the template case: {name, case, method: "full" | "lhs" | "sobol" | "halton", n, seed, flat, factors: [{name, min, max,
        levels}]}. Every point is checked by the geometry (a module the constraints refuse is listed, not run), the
        valid ones become queued jobs; c follows a(1 - sin g)/cos^2 g when the design keeps the assembly flat."""
        import itertools
        import numpy as np
        fresh()
        name = str(body.get("name") or "doe").strip() or "doe"
        factors = [f for f in body.get("factors", []) if f.get("name")]
        if not factors:
            return JSONResponse({"error": "the design has no factor"}, status_code=400)
        if body.get("method") in ("lhs", "sobol", "halton"):
            from scipy.stats import qmc
            n, seed = int(body.get("n", 20)), int(body.get("seed", 1))
            if body.get("method") == "sobol":                # scrambled Sobol (user 19 Nov 2026): evenly spread, extendable; balanced at n = 2^m
                m = int(np.ceil(np.log2(max(n, 2))))
                u = qmc.Sobol(d=len(factors), scramble=True, seed=seed).random_base2(m)[:n]
            elif body.get("method") == "halton":             # scrambled Halton: extendable, any n; more even than Sobol in many factors at few points
                u = qmc.Halton(d=len(factors), scramble=True, seed=seed).random(n)
            else:
                u = qmc.LatinHypercube(d=len(factors), seed=seed).random(n)
            pts = [[float(f["min"]) + float(x) * (float(f["max"]) - float(f["min"])) for f, x in zip(factors, row)] for row in u]
        else:
            axes = [np.linspace(float(f["min"]), float(f["max"]), int(f.get("levels", 2))).tolist() if int(f.get("levels", 2)) > 1 else [float(f["min"])] for f in factors]
            pts = [list(p) for p in itertools.product(*axes)]
        if len(pts) > 2000:
            return JSONResponse({"error": f"{len(pts)} points: reduce the levels"}, status_code=400)
        base = dict(body.get("case") or {})
        rows = []
        for k, p in enumerate(pts, 1):
            params = {**(base.get("parameters") or {}), **{f["name"]: round(float(v), 4) for f, v in zip(factors, p)}}
            if body.get("flat"):
                params["c"] = round(_geo.flat_c(float(params["a"]), float(params["gamma"])), 3)
            row = dict(point=k, parameters=params, values={f["name"]: round(float(v), 4) for f, v in zip(factors, p)})
            try:
                _setup_page.geometry_json(base.get("kind", "TMSE"), params, base.get("assembly"))
            except Exception as e:
                row.update(status="invalid", error=f"{e}")
            else:
                c = dict(base, name=f"{name}_{k:03d}", parameters=params)
                c.pop("analysis_only", None)
                j = dict(id=uuid.uuid4().hex[:8], name=c["name"], case=c, status="queued", percent=0.0, stage="", seconds=None, error=None, added=time.strftime("%Y-%m-%d %H:%M"), doe=name)
                JOBS[:] = [x for x in JOBS if not (x["name"] == c["name"] and x["status"] != "running")]
                JOBS.append(j); row.update(status="queued", job=j["id"], job_name=c["name"])
            rows.append(row)
        save_jobs()
        d = dict(name=name, method=body.get("method", "full"), factors=factors, flat=bool(body.get("flat")), points=rows, created=time.strftime("%Y-%m-%d %H:%M"))
        doe_path(name).write_text(json.dumps(d, indent=1), encoding="utf-8")
        return doe_public(d)

    def doe_public(d):
        """The design with the state and the results of its jobs."""
        by = {j["name"]: j for j in JOBS}
        pts = []
        for r in d["points"]:
            r = dict(r); j = by.get(r.get("job_name"))
            if j:
                r.update(status=j["status"], percent=j.get("percent"), stage=j.get("stage"), seconds=j.get("seconds"), error=j.get("error"), results_url=j.get("results_url"))
                cases = j.get("scalars") or []
                if cases:
                    r["outputs"] = {s["name"]: s["value"] for s in cases[-1]["scalars"] if isinstance(s.get("value"), (int, float))}
                    r["units"] = {s["name"]: s.get("unit", "") for s in cases[-1]["scalars"]}
            pts.append(r)
        return {**d, "points": pts, "running": runner_alive()}

    @app.get("/doe")
    def doe_list():
        return dict(designs=[p.stem[4:] for p in sorted(out.glob("doe_*.json"), key=lambda q: q.stat().st_mtime, reverse=True)])

    @app.get("/doe/{name}")
    def doe_get(name: str):
        f = doe_path(name)
        if not f.exists():
            return JSONResponse({"error": "unknown design"}, status_code=404)
        return doe_public(json.loads(f.read_text(encoding="utf-8")))

    @app.post("/doe/{name}/run")
    def doe_run(name: str, body: dict = Body(default={})):
        runner["parallel"] = int(body.get("parallel", runner["parallel"]))
        f = doe_path(name)
        if not f.exists():
            return JSONResponse({"error": "unknown design"}, status_code=404)
        d = json.loads(f.read_text(encoding="utf-8"))
        sel = body.get("points")                          # the selected points only (their numbers); None = every point
        sel = {int(k) for k in sel} if sel is not None else None
        ids = {r["job"] for r in d["points"] if r.get("job") and (sel is None or int(r["point"]) in sel)}
        if sel is not None:                               # a selected point that failed or was stopped is queued again
            for j in JOBS:
                if j["id"] in ids and j["status"] in ("failed", "stopped"):
                    for k in ("results_url", "data_url", "scalars", "seconds"):
                        j.pop(k, None)
                    j.update(status="queued", percent=0.0, stage="", error=None)
            save_jobs()
        queued = {j["id"] for j in JOBS if j["id"] in ids and j["status"] == "queued"}
        if queued:
            start_runner(queued)
        return doe_public(d)

    @app.get("/doe/{name}/csv")
    def doe_csv(name: str, points: str = ""):
        """The table of the design; ``points`` = "1,4,7" keeps the selected points only."""
        from fastapi.responses import PlainTextResponse
        d = doe_public(json.loads(doe_path(name).read_text(encoding="utf-8")))
        if points.strip():
            keep = {int(k) for k in points.split(",") if k.strip()}
            d["points"] = [r for r in d["points"] if int(r["point"]) in keep]
        import csv
        import io
        keys = [f["name"] for f in d["factors"]]
        outs = sorted({k for r in d["points"] for k in (r.get("outputs") or {})})
        buf = io.StringIO(); w = csv.writer(buf)
        w.writerow(["point", "status"] + keys + outs)
        for r in d["points"]:
            w.writerow([r["point"], r.get("status")] + [r["values"].get(k, "") for k in keys] + [(r.get("outputs") or {}).get(k, "") for k in outs])
        return PlainTextResponse(buf.getvalue(), media_type="text/csv")

    @app.get("/results/{name}", response_class=HTMLResponse)
    def results(name: str):
        p = out / f"{name}_explorer.html"
        if not p.exists():
            return HTMLResponse(f"<p>no results page {p}</p>", status_code=404)
        return p.read_text(encoding="utf-8")

    def mesh_text(mesh, l_e=None):
        """The mesh column of the job list: "22.5 mm" or "20 mm, 2 layers"; a record without the element
        (every run before the swept Hex20 path, every nonlinear run) is Gmsh TET10."""
        mesh = mesh or {}
        l_e = mesh.get("l_e", l_e)
        size = f"{float(l_e):g} mm" if l_e is not None else "–"
        if mesh.get("element") == "HEX20":
            return f"{size}, {mesh.get('layers', 2)} layers"
        return size

    def support_text(c):
        sup = sorted({"hinge" if q.get("hinge") else "/".join(q.get("directions", [])) for q in c.get("supports", []) if not q.get("symmetry")})
        return ", ".join({"z": "roller (u_z)", "n": "plate normal to the facet (u_n)", "x/y/z": "fixed (u_x, u_y, u_z)", "hinge": "hinged plate (u_n, pushes only)"}.get(v, v) for v in sup)

    def load_text(c):
        L = [x for x in c.get("loads", []) if x.get("type") == "displacement"]
        return (f"{len(L[0].get('facets', []))} facets" + (f" + {len(L[0]['lines'])} lines" if L[0].get("lines") else "")) if L else "forces"

    lin_cache = {}

    def linear_meta(p):
        """The meta of a linear results record without parsing its arrays (the last top-level "meta" key), cached by mtime."""
        mt = p.stat().st_mtime
        hit = lin_cache.get(p.name)
        if hit and hit[0] == mt:
            return hit[1]
        txt = p.read_text(encoding="utf-8")
        k = txt.rfind('"meta":')
        meta, n_cases, F = None, 0, []
        if k >= 0:
            import re as _re
            meta = json.JSONDecoder().raw_decode(_re.sub(r"(?<![A-Za-z_\"])-?(?:NaN|Infinity)(?![A-Za-z_\"])", "null", txt[k + 7:k + 7 + 200000]))[0]
            n_cases = txt.count('"description":')
            F = [float(v) for v in _re.findall(r'\{"name":"F","value":(-?[0-9.eE+-]+)', txt)]
        lin_cache[p.name] = (mt, (meta, n_cases, F))
        return lin_cache[p.name][1]

    @app.get("/runlist")
    def jobs_on_disk():
        """Every run of the output folder as a row of the job list at the top of the page: its legend label (curve_groups.json), law,
        model, mesh (element, size, layers), supports, load, steps, time, start, largest force and state; newest first. The
        linear runs (<name>_results.json without <name>_nl_meta.json, no coupon) are rows too, their case in <name>_case.json."""
        cfg = _curves.load_config(out)
        rows = []
        for p in sorted(out.glob("*_nl_meta.json"), key=lambda q: q.stat().st_mtime, reverse=True):
            name = p.name[: -len("_nl_meta.json")]
            try:
                m = json.loads(p.read_text())
            except Exception:
                continue
            c = m.get("case") or {}
            an = c.get("analysis") or {}
            sym = float((c.get("symmetry") or {}).get("factor", 1.0))
            sup = support_text(c)
            load = load_text(c)
            F = [sym * float(v) / 1e3 for v in (m.get("curve") or {}).get("F", [])]
            group = cfg["runs"].get(name) or _curves._group_of(name, c)
            G = 0.0
            if group == "wb10_assembly":                     # as the curves of that group: F + G, the weights on the assembly at w = 0
                tf = _curves.ROOT.parent / "09_Experimental" / "WB1.0" / "Assembly" / "Output" / "assembly_tests_Fw.json"
                G = float(json.loads(tf.read_text()).get("G", 0.0)) if tf.exists() else 0.0
            st, stale = {}, None
            if (out / f"{name}_status.json").exists():
                try:
                    st = json.loads((out / f"{name}_status.json").read_text())
                    age = time.time() - (out / f"{name}_status.json").stat().st_mtime
                    stale = age if age > 600 else None           # no step written for 10 min: the run may have died
                except Exception:
                    st = {}
            state = "done" if m.get("done") or st.get("stage") == "done" else (st.get("stage") or "stopped")
            rows.append((p.stat().st_mtime, dict(name=name, label=cfg["labels"].get("run:" + name, name), group=group, G=G,
                             law={"c2": "Cem2", "m7": "M7"}.get(an.get("law"), an.get("law", "linear")),
                             model="quarter × 4" if (c.get("real") or {}).get("quarter") else ("assembly" if c.get("real") else "module"),
                             layers=(c.get("material") or {}).get("n_layers"), mesh=m.get("l_e") or c.get("mesh_size"),
                             mesh_text=mesh_text(dict(element=m.get("element"), n_gauss=m.get("n_gauss"), layers=m.get("layers")), m.get("l_e") or c.get("mesh_size")),
                             element=m.get("element") or "TET10", solver=_curves.solver_of(m), supports=sup, load=load,
                             steps=len(F), seconds=m.get("seconds"), started=m.get("started"), F_max=max(F) + G if F else None, state=state,
                             percent=st.get("percent"), stale=stale, results=(out / f"{name}_results.json").exists(), case=(out / f"{name}_nl_case.json").exists(),
                             case_url=f"/outputs/{name}_nl_case.json", linear=False)))
        specimens = []
        for p in sorted(out.glob("*_results.json"), key=lambda q: q.stat().st_mtime, reverse=True):     # the specimens (coupon records) and the linear runs
            name = p.name[: -len("_results.json")]
            if (out / f"{name}_nl_meta.json").exists():
                continue
            try:
                r = _curves.run_curve(out, name)
            except Exception:
                r = None
            if not r:
                try:
                    meta, n_cases, F = linear_meta(p)
                except Exception:
                    continue
                if not meta or meta.get("mock") or meta.get("coupon") or meta.get("curve"):
                    continue
                cf = out / f"{name}_case.json"
                try:
                    c = json.loads(cf.read_text()) if cf.exists() else {}
                except Exception:
                    c = {}
                msh = meta.get("mesh") or {}
                asm = meta.get("assembly", c.get("assembly"))
                rows.append((p.stat().st_mtime, dict(name=name, label=cfg["labels"].get("run:" + name, name), group=cfg["runs"].get(name) or _curves._group_of(name, c), G=0.0,
                                 law="linear", model=("assembly" if (c.get("real") or (asm and asm != [])) else "module"),
                                 layers=(c.get("material") or {}).get("n_layers"), mesh=msh.get("l_e"), mesh_text=mesh_text(msh), element=msh.get("element") or "TET10",
                                 solver=_curves.solver_of(dict(element=msh.get("element"), n_gauss=msh.get("n_gauss"), linsolve="direct")),
                                 supports=support_text(c) if c else "–", load=load_text(c) if c else "–", steps=n_cases, seconds=meta.get("seconds"),
                                 started=time.strftime("%Y-%m-%d %H:%M", time.localtime(p.stat().st_mtime)), F_max=max(F) if F else None, state="done",
                                 percent=None, stale=None, results=True, case=cf.exists(), case_url=f"/outputs/{name}_case.json", linear=True)))
                continue
            F = [float(v) / 1e3 for v in r.get("F", [])]
            specimens.append(dict(name=name, label=cfg["labels"].get("run:" + name, name), group=cfg["runs"].get(name) or r.get("group"), G=0.0,
                             law=r.get("law") or "-", model="coupon" if "coupon" in (r.get("group") or name) else "specimen", layers=None, mesh=None, mesh_text="–",
                             supports="-", load="-", steps=len(F), seconds=r.get("seconds"),
                             started=time.strftime("%Y-%m-%d %H:%M", time.localtime(p.stat().st_mtime)), F_max=max(F) if F else None, state="done",
                             percent=None, results=True, case=False, linear=False))
        rows = [r for _, r in sorted(rows, key=lambda t: t[0], reverse=True)] + specimens
        return {"runs": rows}

    @app.get("/results_lite/{name}")
    def results_lite(name: str, n: int = 18):
        """The results record of a run with at most n steps, evenly spread, plus the step of the largest force and the last one; the
        derived fields kept and the stress tensors left out, values to 4 significant digits. 250-400 MB records do not pass the
        notebook's kernel bridge; this one does. Written once as <name>_results_lite.json, again when the run is newer."""
        import numpy as _np
        src, dst = out / f"{name}_results.json", out / f"{name}_results_lite.json"
        if not src.exists():
            return JSONResponse({"error": f"no results of {name}"}, status_code=404)
        if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
            return FileResponse(dst)
        R = json.loads(src.read_text())
        cases = R.get("cases", [])
        N = len(cases)
        curve = (R.get("meta") or {}).get("curve") or {}
        keep = set(_np.unique(_np.round(_np.linspace(0, N - 1, min(n, N))).astype(int)).tolist()) | {N - 1}
        if curve.get("F") and len(curve["F"]) == N:
            keep.add(int(_np.argmax(curve["F"])))
        keep = sorted(keep)

        def sig(v):                                        # 4 significant digits of an array or a nested list
            a = _np.asarray(v, float)
            top = float(_np.nanmax(_np.abs(a))) if a.size else 0.0
            d = 4 - int(_np.floor(_np.log10(top))) - 1 if top > 0 else 4
            return _np.round(a, max(d, 0)).tolist()
        lite = []
        for i in keep:
            c = dict(cases[i])
            c.pop("tensors", None)
            c["u"] = sig(c["u"])
            c["fields"] = {k: dict(f, values=sig(f["values"])) for k, f in (c.get("fields") or {}).items()}
            lite.append(c)
        R["cases"] = lite
        meta = dict(R.get("meta") or {})
        if curve:
            meta["curve"] = {k: ([v[i] for i in keep] if isinstance(v, list) and len(v) == N else v) for k, v in curve.items()}
        meta["lite"] = dict(steps=[i + 1 for i in keep], of=N, note=f"{len(keep)} of the {N} steps, without the stress tensors")
        R["meta"] = meta
        import re as _re
        txt = json.dumps(R, separators=(",", ":"))
        txt = _re.sub(r"(?<![A-Za-z_\"])-?(?:NaN|Infinity)(?![A-Za-z_\"])", "null", txt)   # JSON has no NaN: the browser refuses it (contact slip_max)
        dst.write_text(txt)
        return FileResponse(dst)

    @app.get("/outputs/{file}")
    def outputs(file: str):
        p = out / file
        if not p.exists():
            return JSONResponse({"error": "not found"}, status_code=404)
        if file.endswith("_results.json"):                 # older records carry NaN (contact slip_max), which JSON has not: served as null
            import re as _re
            from fastapi.responses import Response
            txt = _re.sub(r"(?<![A-Za-z_\"])-?(?:NaN|Infinity)(?![A-Za-z_\"])", "null", p.read_text(encoding="utf-8"))
            return Response(txt, media_type="application/json")
        return FileResponse(p)

    return app


def serve(port=8765, out_dir="outputs", kind="TMSE", assembly=None, background=True):
    """Start the server; returns its URL.  ``background=True`` runs it in a
    daemon thread (for a notebook), otherwise this call blocks."""
    import uvicorn

    app = create_app(out_dir, kind, assembly)
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    url = f"http://127.0.0.1:{port}"
    if not background:
        server.run()
        return url
    thread = threading.Thread(target=server.run, daemon=True, name="fesolver-server")
    thread.start()
    for _ in range(200):
        time.sleep(0.05)
        if server.started:
            break
    serve.server = server
    return url


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="local server for the FE setup page")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("-o", "--out", default="outputs")
    ap.add_argument("--kind", default="TMSE")
    ap.add_argument("--nx", type=int, default=1)
    ap.add_argument("--ny", type=int, default=1)
    a = ap.parse_args(argv)
    print(f"setup page at http://127.0.0.1:{a.port}/  (ctrl-c to stop)")
    serve(a.port, a.out, a.kind, {"n_x": a.nx, "n_y": a.ny}, background=False)


if __name__ == "__main__":
    main()
