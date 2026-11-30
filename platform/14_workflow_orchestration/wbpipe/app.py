"""The production app: one local server for the page of a run and the pre-processing of the solver.

    python -m wbpipe serve runs/pilot_m7          # http://127.0.0.1:8790/

/            the page of the run (runs/<run>/web): upper menu 1 pre-processing, 2 results
/designs/    the data of each design, loaded by the page
/sim/        the pre-processing of fesolver (geometry, material, mesh, boundary conditions, loads, analysis, run): a module or
             an assembly defined on the page and run; a nonlinear run goes through the step recorder (wbpipe.record_nl)
             and lands in 10_Modeling/simulations, where the page finds it
POST /refresh   the page again with the runs finished since it was built (only the new ones are read)
GET  /categories       the categories of the simulations (the groups of 10_Modeling/simulations/curve_groups.json)
POST /new_simulation   {name, category | new_category}: the category of a simulation about to be defined (made when new)
GET  /design_case/<uid>?name=   the FE case of a design of the run (the WB2.0 test rule), to start a simulation from it
GET  /params_case?a=&b=&gamma=&e_x=&e_y=&h=&name=   the same for any parameters (a design of the MDO)
/geo/sym/    the module page of 01 (waterbomb.symmetric.module_page: the forward process, module and assembly, stages TM ... TMSEB)
/geo/facade/ the façade page of 01 (scripts/facade_page.py: the backward process of the façade)
/geo/finder  the assembly finder of 01 (scripts/assembly_explorer.py: the backward process of the symmetric assembly), its page
POST /geo/drawing {values}   the folding drawing (PDF, two A3 sheets) of the module the module page shows
POST /geo/export {source: sym|facade, scope: module|assembly, fmt: stl|step, values, name}   the file to download (wbpipe.geo_export)
GET  /geo/presets, POST /geo/presets {page: sym|finder|facade, name, values}   the saved geometries of each page (wbpipe.geo_presets)
/doe/        the DoE of the solver (10_Modeling fesolver/app: its DOE tab only, on the model of pre-processing; full factorial or Latin
             hypercube over the parameters, the points run several at once, CSV, the effect of a factor), its requests to /sim/doe
GET  /doe_case/<doe>/<k>   the case of point k of a DoE (its job in 10_Modeling/simulations/jobs.json)
POST /case_export {case | doe, k; fmt: stl|step; rovings; name}   a solver case as the run builds it (solids, bolt holes, the MDO
             additions) with its rovings (curves in STEP, tubes of their area in STL)
POST /doe_export {doe, fmt, rovings, points?}   every point (or the selected ones) of a DoE in one zip, as a task;
             GET /tasks/<id>/file the zip;  GET /progress   the tasks of the app and the MDO runs queued or running
GET  /exp/list, /exp/curve?id=   the experiments per category (wbpipe.experiments, in 10_Modeling/simulations/curve_groups.json)
POST /exp/parse {name, b64}   the numeric columns of a file of test data;  POST /exp/add, /exp/remove {id}, /exp/rename {id, label}
POST /scans/start   the scan app of 07_Scans (python -m scanapp.app, its own process on 8772: one campaign per process, its engine
             detached) started when it is not running; the 3D Scans tab shows it
/mdo/        the MDO of 12_MDO as its notebook shows it (scripts/slab_app.py: guided search, NSGA-II, GA, simulated annealing on the M-k
             of the folded section, the runs of slab_runs), its answers at POST /mdo/api/<path>, plotly at /plotly.min.js
GET  /mdo_batch/sources, POST /mdo_batch/build|submit|fetch, GET /mdo_batch/status?round=k   the MDO's designs as FE simulations of the single
             module, in rounds MDO_k (wbpipe.mdo_batch): the cases, their setup checked, Engaging, the results page
GET  /mdo_design/<i>   the design i of the open MDO run in the parameters of the solver (module, grid, layers), for pre-processing
GET  /mdo_case/<i>?what=asm|module|test&name=   its FE case exactly as the MDO builds it (wbpipe.mdo_fe: s_F, n_E, e_h per module, h_t,
             A_f, the rovings one by one in 10_Modeling/simulations/mdo_cases/<name>_bars.npz); test: the module with the WB2.0 test
/meshstudy/  the mesh studies of the solver (fesolver/mesh_study_page.py): convergence, run time and element quality on TET10, Hex20R, Hex20W, Hex27
/surrogate/  the surrogate of the run (wbpipe.api: /surrogate/health, /surrogate/predict, /surrogate/front), when the run has its MDO stage
/cal/        the calibration of the solver app (tension and 3-point bending coupons), its routes /api/... taken over
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import re

from fastapi import Body, FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .paths import MDO_SCRIPTS, MODELING, PHD, PROD, SCANS, add_thesis_packages


def create_app(run_dir: Path, config: str | None = None) -> FastAPI:
    add_thesis_packages()
    run_dir = Path(run_dir).resolve(); web = run_dir / "web"
    (web / "designs").mkdir(parents=True, exist_ok=True)
    app = FastAPI(title=f"wbpipe app, run {run_dir.name}")

    def cfg_of():
        from .config import load_config
        c = Path(config) if config else next((d / f"{run_dir.name}.yaml" for d in (PROD / "config", PHD / "config")    # the stage's configs,
                                              if (d / f"{run_dir.name}.yaml").exists()), PROD / "config" / f"{run_dir.name}.yaml")   # then config/ of the repository
        return load_config(c)

    @app.post("/refresh")
    def refresh():
        from .web import build_run
        before = {p.stem for p in (web / "designs").glob("*.js")}
        build_run(cfg_of(), run_dir, incremental=True)
        added = sorted({p.stem for p in (web / "designs").glob("*.js")} - before)
        return dict(added=added)

    SIM = MODELING / "simulations"

    @app.get("/categories")
    def categories():
        from fesolver.curves import load_config
        c = load_config(SIM)
        return dict(categories=[dict(id=g["id"], title=g["title"]) for g in c["groups"]], runs=c["runs"])

    @app.post("/new_simulation")
    def new_simulation(body: dict = Body(...)):
        from fesolver.curves import edit, load_config
        name = str(body.get("name", "")).strip()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,80}", name or ""):
            return JSONResponse({"error": "a name of letters, digits, '.', '_' or '-' (no spaces)"}, 400)
        if (SIM / f"{name}_nl_meta.json").exists() or (SIM / f"{name}_results.json").exists():
            return JSONResponse({"error": f"a simulation {name} exists already: choose another name"}, 400)
        g = body.get("category") or ""
        try:
            if body.get("new_category"):
                t = str(body["new_category"]).strip(); before = {x["id"] for x in load_config(SIM)["groups"]}
                edit(SIM, "add", title=t)
                g = next(x["id"] for x in load_config(SIM)["groups"] if x["id"] not in before)
            if g:
                edit(SIM, "assign", run=name, group=g)
        except Exception as e:
            return JSONResponse({"error": f"{e}"}, 400)
        return dict(name=name, category=g)

    @app.get("/design_case/{uid}")
    def design_case(uid: str, name: str = "design"):
        import pandas as pd
        from .design import Design
        from .geometry import case_of
        f = run_dir / "geometry" / "designs.csv"
        df = pd.read_csv(f).set_index("uid") if f.exists() else None
        if df is None or uid not in df.index:
            return JSONResponse({"error": f"no design {uid} in this run"}, 404)
        r = df.loc[uid]
        d = Design(**{k: float(r[k]) for k in ("a", "b", "gamma", "e_x", "e_y", "h")})
        try:
            return case_of(d, cfg_of().solver, name)
        except Exception as e:
            return JSONResponse({"error": f"{type(e).__name__}: {e}"}, 400)

    def case_from(a, b, gamma, e_x, e_y, h, name):
        from .design import Design
        from .geometry import case_of
        try:
            return case_of(Design(a=a, b=b, gamma=gamma, e_x=e_x, e_y=e_y, h=h), cfg_of().solver, name)
        except Exception as e:
            return JSONResponse({"error": f"{type(e).__name__}: {e}"}, 400)

    @app.get("/params_case")
    def params_case(a: float, b: float, gamma: float, e_x: float, e_y: float, h: float, name: str = "design"):
        return case_from(a, b, gamma, e_x, e_y, h, name)

    import threading
    from fastapi.responses import HTMLResponse, Response
    SLAB = MDO_SCRIPTS; slab_lock = threading.Lock(); slab = {}

    def slab_app():                                       # 12_MDO's page and its answers, imported once (its state is module-wide)
        if "m" not in slab:
            import sys
            for q in (str(SLAB),):
                if q not in sys.path:
                    sys.path.insert(0, q)
            import slab_app as m
            slab["m"] = m
        return slab["m"]

    @app.get("/mdo/", response_class=HTMLResponse)
    def mdo_page():
        m = slab_app()
        bridge = ("<script>window.__slab_http=true;window[\"__slab_comm\"]=r=>fetch(\"/mdo/api/\"+String(r.path).replace(/^\\//,\"\"),"
                  "{method:\"POST\",headers:{\"Content-Type\":\"application/json\"},body:JSON.stringify(r.body||{})}).then(x=>x.json())</script>")
        return m.page("__slab_comm").replace("<head>", "<head>" + bridge, 1)

    @app.post("/mdo/api/{path:path}")
    async def mdo_api(path: str, request: Request):
        try:
            body = await request.json()
        except Exception:
            body = {}
        m = slab_app()
        with slab_lock:                                   # the answers share the inputs, one at a time (as slab_app's own server)
            data = m._respond("/" + path, body)
        return Response(data, media_type="application/json")

    @app.get("/plotly.min.js")
    def plotly_js():
        from plotly.offline import get_plotlyjs
        return Response(get_plotlyjs(), media_type="text/javascript")

    @app.get("/mdo_design/{i}")
    def mdo_design(i: int):
        m = slab_app()
        try:
            r = m._row(i)
        except Exception as e:
            return JSONResponse({"error": f"{e}"}, 404)
        g = lambda k, d=None: float(r[k]) if k in r and r[k] == r[k] else d                    # noqa: E731
        out = dict(i=i, a=g("a"), b=g("b"), c=g("c"), gamma=g("gamma"), e_x=g("e_x"), e_y=g("e_y"), h=g("h"), n_x=int(g("n_x", 1)), n_y=int(g("n_y", 1)),
                   n_L=int(g("n_L", 1)), n_E=int(g("n_E", 0)), e_h=g("e_h", 0.0), A_f=g("A_f", 1.0), s_F=g("s_F"), s_W=g("s_W"), L_z=g("L_z"), L_x=g("L_x"), L_y=g("L_y"),
                   M_R=g("M_R"), gwp=g("gwp"))
        out["name"] = f"a{out['a']:.0f}-b{out['b']:.0f}-g{out['gamma'] * 180 / 3.141592653589793:.1f}-h{out['h']:g}-{out['n_x']}x{out['n_y']}"
        return out

    # ---- the Geometry tab: the pages of 01_Symmetric_Waterbomb themselves, and the export of what they show
    import sys
    from .paths import GEO_SCRIPTS
    scripts01 = str(GEO_SCRIPTS)                          # in this repository the pages of 01's scripts/ live in stage 02
    if scripts01 not in sys.path:
        sys.path.insert(0, scripts01)
    from waterbomb.symmetric import module_page as _module_page
    import facade_page as _facade_page
    app.mount("/geo/sym", _module_page.create_app())
    app.mount("/geo/facade", _facade_page.create_app())
    finder = {}

    # the backward page of the symmetric assembly as the one of the façade (user, 19 Nov 2026: "the backward interface of the symmetric
    # should be like the one from the façade, with the 3d visualization"): the static plan and module drawings of the finder give way to
    # the forward page's 3D view in the panel of the selected assembly; every design the finder shows (a row, the family sliders e_x, e_y,
    # the kind TM, TMS, TMSE) is built there, assembly or module
    FINDER_3D = """<style>.views{display:none!important} #symview{display:block;width:100%;height:620px;border:1px solid #d5dde6;border-radius:6px;background:#fff;margin-top:6px}
#symbar{display:flex;gap:6px;align-items:center;margin-top:6px;font-size:12.5px} #symbar button{font:600 12px Inter,sans-serif;padding:3px 12px;border:1px solid #9fb3cc;background:#fff;color:#00549f;border-radius:4px;cursor:pointer}
#symbar button.on{background:#00549f;color:#fff;border-color:#00549f} #symmsg{color:#4b5a6b}</style>
<script>(function () {
  try { window.__module_comm = window.parent.__module_comm; } catch (e) {}     // the forward page asks the app through its parent: this page hands on the app's bridge
  const panel = document.getElementById("selTitle").parentElement, views = panel.querySelector(".views");
  const bar = document.createElement("div"); bar.id = "symbar";
  bar.innerHTML = '<button data-s="assembly" class="on">assembly</button><button data-s="module">module</button><span id="symmsg">the selected design, built by the forward page: drag to orbit, wheel to zoom</span>';
  const fr = document.createElement("iframe"); fr.id = "symview"; fr.src = "/geo/sym/"; fr.title = "the selected design in 3D";
  views.after(bar); bar.after(fr);
  let scope = "assembly", last = "";
  bar.querySelectorAll("button").forEach(b => b.onclick = () => { scope = b.dataset.s; bar.querySelectorAll("button").forEach(q => q.classList.toggle("on", q === b)); last = ""; push(); });
  fr.addEventListener("load", () => { try { const d = fr.contentDocument, st = d.createElement("style");
    st.textContent = "#side{display:none!important} #app{grid-template-columns:1fr!important} #scopebar{display:none!important}"; d.head.appendChild(st); } catch (e) {} last = ""; setTimeout(push, 300); });
  function push() { if (typeof cur === "undefined" || !cur) return;
    const k = (document.querySelector('input[name="kind"]:checked') || {}).value || "TM";
    const v = {a: cur.a, b: cur.b, c: cur.c, gamma: cur.gamma, e_x: cur.ex, e_y: cur.ey, h: cur.h, n_x: cur.nx, n_y: cur.ny, stage: k, scope, flat_rule: false, flat: false, centroids: false, mapping: false};
    const key = JSON.stringify(v); if (key === last) return;
    try { if (!fr.contentWindow.schedule) throw 0;
      fr.contentWindow.eval("values = Object.assign({}, values, " + key + "); fitted = false; sync(); schedule();"); last = key;
      document.getElementById("symmsg").textContent = cur.nx + " x " + cur.ny + " units, " + k + ", " + scope + ": a " + cur.a.toFixed(1) + ", b " + cur.b.toFixed(1) + " mm, gamma " + (cur.gamma * 180 / Math.PI).toFixed(1) + " deg, e_x " + cur.ex.toFixed(1) + ", e_y " + cur.ey.toFixed(1) + " mm"; }
    catch (e) { setTimeout(push, 400); } }
  const r0 = render; render = function () { const out = r0.apply(this, arguments); push(); return out; };
  document.querySelectorAll('input[name="kind"]').forEach(r => r.addEventListener("change", () => { last = ""; push(); }));
  setTimeout(push, 800);
})();</script>"""

    @app.get("/geo/finder", response_class=HTMLResponse)
    def geo_finder():
        if "html" not in finder:
            import assembly_explorer as ae
            out = run_dir / "geometry_exports" / "assembly_finder.html"; out.parent.mkdir(parents=True, exist_ok=True)
            finder["html"] = ae.export_explorer(str(out)).replace("</body>", FINDER_3D + "</body>")
        return finder["html"]

    @app.get("/geo/presets")
    def geo_presets():
        from . import geo_presets as gp
        try:
            return gp.listing()
        except Exception as e:
            return JSONResponse({"error": f"{type(e).__name__}: {e}"}, 500)

    @app.post("/geo/presets")
    def geo_preset_save(body: dict = Body(...)):
        from . import geo_presets as gp
        try:
            name = gp.save(body.get("page"), body.get("name"), body.get("values") or {})
            return dict(name=name, presets=gp.listing())
        except Exception as e:
            return JSONResponse({"error": f"{type(e).__name__}: {e}"}, 400)

    @app.post("/geo/drawing")
    def geo_drawing(body: dict = Body(...)):
        """The folding drawing (two A3 sheets, folding_drawing.py) of the module the page shows: {values} -> PDF."""
        from fastapi.responses import Response as _R
        from waterbomb.symmetric import folding_drawing as fd, folding_table as ft
        mp = _module_page
        try:
            p = mp.inputs(dict(body.get("values") or {}))
            m = mp.model(p)
            got, shown, _ = mp.pieces(m, p["stage"])
            X, faces, _, _ = got["E"]
            table = ft.folding_table(m["wb"], shown, p["gamma_map"] if p.get("mapping") else None, piece=(X, faces), bolt=p.get("bolt") or None)
            pdf = fd.drawing_bytes(table)
        except Exception as e:
            return JSONResponse({"error": f"{type(e).__name__}: {e}"}, 400)
        name = re.sub(r"[^A-Za-z0-9._-]+", "_", str(p.get("name") or "module"))[:60]
        return _R(pdf, media_type="application/pdf", headers={"Content-Disposition": f'inline; filename="folding_drawing_{name}_{shown}.pdf"'})

    @app.post("/geo/export")
    def geo_export(body: dict = Body(...)):
        import subprocess
        from . import geo_export as ge
        src, scope, fmt = body.get("source", "sym"), body.get("scope", "module"), body.get("fmt", "stl")
        name = re.sub(r"[^A-Za-z0-9._-]+", "_", str(body.get("name") or f"{src}_{scope}"))[:80]
        try:
            P, shown = ge.symmetric_pieces(body.get("values") or {}, scope) if src == "sym" else ge.facade_pieces(body.get("values") or {}, scope)
        except Exception as e:
            return JSONResponse({"error": f"{type(e).__name__}: {e}"}, 400)
        folder = run_dir / "geometry_exports"; folder.mkdir(parents=True, exist_ok=True)
        if fmt == "step":
            js, out = folder / f"{name}.json", folder / f"{name}.step"
            ge.save_pieces(P, js)
            r = subprocess.run([sys.executable, "-m", "wbpipe.geo_export", "step", str(js), str(out)], cwd=str(PROD), capture_output=True, text=True)
            js.unlink(missing_ok=True)
            if r.returncode != 0 or not out.exists():
                return JSONResponse({"error": (r.stderr or r.stdout)[-600:]}, 500)
        else:
            out = ge.write_stl(P, folder / f"{name}.stl", name=f"{shown}")
        return FileResponse(out, filename=Path(out).name, media_type="application/octet-stream")

    def doe_point_case(doe, k):
        import json as _j
        jobs = _j.loads((MODELING / "simulations" / "jobs.json").read_text()) if (MODELING / "simulations" / "jobs.json").exists() else []
        name = f"{doe}_{int(k):03d}"
        return next((j["case"] for j in reversed(jobs) if j.get("name") == name and j.get("case")), None)

    @app.get("/doe_case/{doe}/{k}")
    def doe_case(doe: str, k: int):
        c = doe_point_case(doe, k)
        return c if c else JSONResponse({"error": f"point {k} of {doe} has no case (refused by the geometry, or the design is unknown)"}, 404)

    def export_case_file(case, fmt, rovings, name, folder):
        import subprocess
        from . import geo_export as ge
        js, out = folder / f"{name}.json", folder / f"{name}.{'step' if fmt == 'step' else 'stl'}"
        ge.save_case_parts(ge.case_parts(case, rovings), js)
        r = subprocess.run([sys.executable, "-m", "wbpipe.geo_export", "case", str(js), str(out), fmt], cwd=str(PROD), capture_output=True, text=True)
        js.unlink(missing_ok=True)
        if r.returncode != 0 or not out.exists():
            raise RuntimeError((r.stderr or r.stdout)[-600:])
        return out

    @app.post("/case_export")
    def case_export(body: dict = Body(...)):
        case = body.get("case") or doe_point_case(body.get("doe"), body.get("k", 0))
        if not case:
            return JSONResponse({"error": "no case"}, 404)
        name = re.sub(r"[^A-Za-z0-9._-]+", "_", str(body.get("name") or case.get("name") or "case"))[:80]
        folder = run_dir / "geometry_exports"; folder.mkdir(parents=True, exist_ok=True)
        try:
            out = export_case_file(case, body.get("fmt", "step"), bool(body.get("rovings", True)), name, folder)
        except Exception as e:
            return JSONResponse({"error": f"{type(e).__name__}: {e}"}, 400)
        return FileResponse(out, filename=out.name, media_type="application/octet-stream")

    # ---- the tasks of this app that take a while (the export of a DoE): run in a thread, their progress at GET /progress
    import threading as _th
    import time as _time
    import uuid as _uuid
    TASKS = {}

    def task_new(kind, label, N):
        t = dict(id=_uuid.uuid4().hex[:8], kind=kind, label=label, state="running", n=0, N=int(N), current="", started=_time.time(),
                 seconds=None, error=None, file=None)
        TASKS[t["id"]] = t
        return t

    def task_end(t, **kw):
        t.update(kw, seconds=_time.time() - t["started"])

    @app.post("/doe_export")
    def doe_export(body: dict = Body(...)):
        """Every point of a DoE (or the points of body.points) as STL or STEP in one zip, in a thread: {task}; its progress at
        GET /progress, the zip at GET /tasks/<task>/file."""
        import json as _j
        import zipfile
        doe = str(body.get("doe") or ""); fmt = body.get("fmt", "step"); rov = bool(body.get("rovings", True))
        f = MODELING / "simulations" / f"doe_{doe}.json"
        if not re.fullmatch(r"[A-Za-z0-9._-]+", doe) or not f.exists():
            return JSONResponse({"error": "unknown DoE"}, 404)
        pts = _j.loads(f.read_text())["points"]
        if body.get("points") is not None:
            keep = {int(k) for k in body["points"]}
            pts = [r for r in pts if int(r["point"]) in keep]
        if not pts:
            return JSONResponse({"error": "no point selected"}, 400)
        t = task_new("export", f"DoE {doe}: {len(pts)} points as {fmt.upper()}", len(pts))

        def work():
            try:
                folder = run_dir / "geometry_exports" / f"doe_{doe}"; folder.mkdir(parents=True, exist_ok=True)
                done, skipped = [], []
                for r in pts:
                    t["current"] = f"point {r['point']}"
                    c = doe_point_case(doe, r["point"])
                    if not c:
                        skipped.append(r["point"])
                    else:
                        try:
                            done.append(export_case_file(c, fmt, rov, f"{doe}_{int(r['point']):03d}", folder))
                        except Exception:
                            skipped.append(r["point"])
                    t["n"] += 1
                tag = "" if body.get("points") is None else f"_{len(pts)}pts"
                z = run_dir / "geometry_exports" / f"doe_{doe}{tag}_{fmt}.zip"
                with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
                    for q in done:
                        zf.write(q, q.name)
                    zf.writestr("README.txt", f"DoE {doe}: {len(done)} points as {fmt.upper()}{' with their rovings' if rov else ''}; refused or failed: {skipped or 'none'}\n")
                task_end(t, state="done", file=str(z), current=f"{len(done)} written, {len(skipped)} refused or failed")
            except Exception as e:
                task_end(t, state="failed", error=f"{type(e).__name__}: {e}")
        _th.Thread(target=work, daemon=True).start()
        return dict(task=t["id"])

    # ---- the MDO's designs as FE simulations of the single module, in rounds MDO_k (wbpipe.mdo_batch; user, 27 Nov 2026: "You should use the
    # WB-workflow app for that, not the tokens"): the dialog "simulate designs" of the MDO tab
    from . import mdo_batch as _mb

    @app.get("/mdo_batch/sources")
    def mdo_batch_sources():
        try:
            return dict(sources=_mb.sources(), rounds=_mb.rounds(), next=_mb.next_round(), mesh=_mb.MESH, element=_mb.ELEMENT["element"], law="M7")
        except Exception as e:
            return JSONResponse({"error": f"{type(e).__name__}: {e}"}, 400)

    def _mb_task(kind, label, fn):
        t = task_new(kind, label, 100)

        def work():
            try:
                res = fn(t)
                task_end(t, state="done", n=t["N"], current=str(res.get("note", "done")) if isinstance(res, dict) else "done", result=res)
            except Exception as e:
                task_end(t, state="failed", error=f"{type(e).__name__}: {e}")
        _th.Thread(target=work, daemon=True).start()
        return dict(task=t["id"])

    @app.post("/mdo_batch/build")
    def mdo_batch_build(body: dict = Body(...)):
        """The cases of a round from a source, every case's setup checked (dry run); {task}, progress at GET /progress."""
        src = next((q for q in _mb.sources() if q["id"] == body.get("source")), None)
        if not src:
            return JSONResponse({"error": "unknown source"}, 400)
        rnd = int(body.get("round", _mb.next_round())); mesh = float(body.get("mesh", _mb.MESH))

        def fn(t):
            def prog(n, N, msg):
                t.update(n=int(100 * n / max(N, 1)), current=msg)
            s = _mb.build(rnd, src, mesh, progress=prog)
            return dict(s, note=f"MDO_{rnd}: {s['ready']} of {s['designs']} cases ready")
        return _mb_task("mdo_batch", f"MDO_{rnd}: the cases of {src['label'][:60]}", fn)

    @app.post("/mdo_batch/submit")
    def mdo_batch_submit(body: dict = Body(...)):
        """The ready cases of a round to Engaging (sync, sbatch per shard, ledger row); {task} or {error} with the login note."""
        rnd = int(body.get("round"))
        if not _mb.engaging_ok():
            return JSONResponse({"error": _mb.LOGIN}, 400)

        def fn(t):
            t.update(current="syncing the cases and the code to Engaging")
            s = _mb.submit(rnd)
            return dict(s, note=f"MDO_{rnd}: jobs {', '.join(s['jobs'])} on {s['partition']}")
        return _mb_task("mdo_batch", f"MDO_{rnd} to Engaging", fn)

    @app.get("/mdo_batch/status")
    def mdo_batch_status(round: int):
        try:
            return _mb.status(int(round))
        except Exception as e:
            return JSONResponse({"error": f"{type(e).__name__}: {e}"}, 400)

    @app.post("/mdo_batch/fetch")
    def mdo_batch_fetch(body: dict = Body(...)):
        """The finished runs of a round from Engaging into the results page (sync down, then the page refreshed); {task}."""
        rnd = int(body.get("round"))
        if not _mb.engaging_ok():
            return JSONResponse({"error": _mb.LOGIN}, 400)

        def fn(t):
            t.update(current="copying the finished runs from Engaging")
            s = _mb.fetch(rnd)
            t.update(current="adding them to the results page")
            refresh()
            return dict(s, note=f"MDO_{rnd}: {s['fetched']} runs in the results (group MDO_{rnd})")
        return _mb_task("mdo_batch", f"MDO_{rnd} from Engaging", fn)

    @app.get("/tasks/{tid}/file")
    def task_file(tid: str):
        t = TASKS.get(tid)
        if not t or not t.get("file"):
            return JSONResponse({"error": "no file (the task is unknown or not done)"}, 404)
        return FileResponse(t["file"], filename=Path(t["file"]).name, media_type="application/zip")

    @app.post("/stop_run")
    def stop_run(body: dict = Body(...)):
        """Stop a nonlinear run the app did not start itself (python -m wbpipe.record_nl or fesolver.nlrun, by its case name): its
        process ends, the steps it finished stay in <name>_nl_meta.json, its status says stopped (user, 19 Nov 2026)."""
        import signal
        import subprocess
        name = str(body.get("name") or "")
        if not re.fullmatch(r"[A-Za-z0-9._-]+", name):
            return JSONResponse({"error": "no run name"}, 400)
        r = subprocess.run(["pgrep", "-f", f"(record_nl|nlrun|--child).*{re.escape(name)}(_nl_input)?\\.json"], capture_output=True, text=True)   # --child: the cases of a study script (solver_study.py), 27 Nov 2026
        pids = [int(v) for v in r.stdout.split() if v.strip().isdigit() and int(v) != os.getpid()]
        for pid in pids:
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
        st = SIM / f"{name}_status.json"
        try:
            q = json.loads(st.read_text()) if st.exists() else {}
            q.update(stage=f"stopped by the user at {q.get('stage', '')}".strip(), stopped=True, percent=100.0)
            st.write_text(json.dumps(q))
        except Exception:
            pass
        return dict(stopped=pids, name=name)

    @app.get("/progress")
    def progress():
        """What this app computes: its tasks (running, or ended in the last 30 s), the MDO runs queued or running (when the
        MDO is open) and the calculation of the scan app; the simulations and the DoE points are at /sim/jobs."""
        now = _time.time()
        tasks = [dict(t, t=(now - t["started"]) if t["state"] == "running" else t["seconds"]) for t in TASKS.values()
                 if t["state"] == "running" or now - t["started"] - (t["seconds"] or 0) < 30]
        try:                                              # a mesh study (fesolver/mesh_study.py, its own process): its percent and stage
            from fesolver import mesh_study as _ms
            from fesolver.mesh_study_page import _alive
            for q in _ms.listing():
                f = _ms.STUDIES / q["study"] / "status.json"
                st = json.loads(f.read_text()) if f.exists() else {}
                if st.get("state") == "running" and _alive(st.get("pid", 0)):
                    tasks.append(dict(id="meshstudy-" + q["study"], kind="meshstudy", label=f"mesh study {q['title']}", state="running",
                                      n=int(round(st.get("percent") or 0)), N=100, current=st.get("stage", ""), t=now - st.get("started", now)))
        except Exception:
            pass
        mdo = []
        if "m" in slab:
            try:
                mdo = [dict(id=r["id"], name=r["name"], method=r["method"], state=r["state"], n=r["n"], N=r["N"], t=r["t"])
                       for r in slab["m"].runs.listing() if r["state"] in ("queued", "running")]
            except Exception:
                mdo = []
        scan = None                                       # the calculation of the scan app (07_Scans), when it is up and running one
        try:
            import json as _j
            import urllib.request
            q = _j.loads(urllib.request.urlopen("http://127.0.0.1:8772/api/status", timeout=0.6).read())
            if q.get("state") in ("running", "starting"):
                sc = q.get("scans") or {}
                cur = next((k for k, v in sc.items() if v.get("state") == "running"), None)
                scan = dict(state=q["state"], progress=float(q.get("progress") or 0.0), N=len(sc),
                            n=sum(1 for v in sc.values() if v.get("state") in ("done", "cached", "failed")), current=cur,
                            step=(sc.get(cur) or {}).get("step") if cur else None, t=q.get("now", _time.time()) - q["started"] if q.get("started") else None)
        except Exception:
            scan = None
        return dict(tasks=tasks, mdo=mdo, scan=scan)

    from . import experiments as _exp

    def _ex(f, *a):
        try:
            return f(*a)
        except Exception as e:
            return JSONResponse({"error": f"{type(e).__name__}: {e}"}, 400)

    @app.get("/exp/list")
    def exp_list():
        return _ex(_exp.listing)

    @app.get("/exp/curve")
    def exp_curve(id: str):
        return _ex(_exp.curve, id)

    @app.post("/exp/parse")
    def exp_parse(body: dict = Body(...)):
        return _ex(_exp.parse, str(body.get("name", "")), str(body.get("b64", "")))

    @app.post("/exp/add")
    def exp_add(body: dict = Body(...)):
        return _ex(_exp.add, body)

    @app.post("/exp/remove")
    def exp_remove(body: dict = Body(...)):
        return _ex(_exp.remove, str(body.get("id", "")))

    @app.post("/exp/rename")
    def exp_rename(body: dict = Body(...)):
        return _ex(_exp.rename, str(body.get("id", "")), str(body.get("label", "")))

    @app.post("/scans/start")
    def scans_start():
        import subprocess
        import time as _t
        import urllib.request
        url = "http://127.0.0.1:8772/"
        def up():
            try:
                return urllib.request.urlopen(url, timeout=1.0).status == 200
            except Exception:
                return False
        if up():
            return dict(url=url, started=False)
        scans = SCANS
        log = open(run_dir / "scan_app.log", "w")
        subprocess.Popen([sys.executable, "-m", "scanapp.app", "--port", "8772", "--no-browser"], cwd=str(scans), stdout=log, stderr=subprocess.STDOUT,
                         start_new_session=True)
        for _ in range(60):
            if up():
                return dict(url=url, started=True)
            _t.sleep(0.5)
        return JSONResponse({"error": f"the scan app did not answer on 8772; see {run_dir / 'scan_app.log'}"}, 500)

    # the scan app served through this app (same origin, so the workflow's theme reaches it): its page, its files, its requests
    # through the page's own bridge (frameElement.__scan_comm, the one the notebook uses), passed on to its server on 8772
    SCAN = "http://127.0.0.1:8772"

    @app.get("/scans/", response_class=HTMLResponse)
    def scans_page():
        import urllib.request
        html = urllib.request.urlopen(SCAN + "/", timeout=10).read().decode("utf-8")
        return html.replace('src="/vendor/three.min.js"', 'src="/scans/raw/vendor/three.min.js"')

    @app.get("/scans/raw/{path:path}")
    def scans_raw(path: str):
        import urllib.request
        from fastapi.responses import Response as _R
        r = urllib.request.urlopen(f"{SCAN}/{path}", timeout=60)
        return _R(r.read(), media_type=r.headers.get("content-type", "application/octet-stream"))

    @app.post("/scans/bridge")
    def scans_bridge(req: dict = Body(...)):
        import base64
        import json as _j
        import urllib.error
        import urllib.request
        data, headers = None, {}
        if req.get("json") is not None:
            data, headers = _j.dumps(req["json"]).encode(), {"Content-Type": "application/json"}
        elif req.get("b64"):
            data, headers = base64.b64decode(req["b64"]), {"Content-Type": "application/octet-stream"}
        r = urllib.request.Request(SCAN + str(req.get("path", "/")), data=data, headers=headers, method=str(req.get("method", "GET")))
        try:
            resp = urllib.request.urlopen(r, timeout=600); status, reason = resp.status, resp.reason
        except urllib.error.HTTPError as e:
            resp, status, reason = e, e.code, e.reason
        body, kind = resp.read(), resp.headers.get("content-type", "")
        out = dict(status=status, statusText=str(reason), type=kind)
        if kind.startswith("application/octet-stream"):
            out["b64"] = base64.b64encode(body).decode()
        else:
            out["text"] = body.decode("utf-8", errors="replace")
        return out

    @app.get("/mdo_case/{i}")
    def mdo_case(i: int, what: str = "module", name: str = "MDO_design"):
        from . import mdo_fe
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,80}", name):
            return JSONResponse({"error": "a name of letters, digits, '.', '_' or '-'"}, 400)
        slab_app()
        try:
            with slab_lock:
                c = mdo_fe.mdo_case(i, "asm" if what == "asm" else "module", name)
        except Exception as e:
            return JSONResponse({"error": f"{type(e).__name__}: {e}"}, 400)
        if what == "test":                                 # the supports and the load of the WB2.0 test on the same facets (TMSE and TMSEB E alike)
            P = c["parameters"]; t = case_from(P["a"], P["b"], P["gamma"], P["e_x"], P["e_y"], P["h"], name)
            if isinstance(t, JSONResponse):
                return t
            c.update(supports=t["supports"], loads=t["loads"], **({"analysis": t["analysis"]} if t.get("analysis") else {}))
        return c

    @app.get("/")
    def page():
        f = web / "index.html"
        from .web import TEMPLATE, build_run
        if f.exists() and TEMPLATE.stat().st_mtime > f.stat().st_mtime:     # the template changed since the page was built: build it again
            build_run(cfg_of(), run_dir, incremental=True)
        return FileResponse(f) if f.exists() else JSONResponse({"error": f"no page {f}: run the pipeline with web.page true"}, 404)

    # the calibration of the solver app (tension and 3-point bending coupons, its projects): its own routes (/api/..., three.js, the
    # WB1.0 view) taken over, its page served at /cal/; its inner simulation server is NOT built again (one job list, the one at /sim)
    import fesolver.server as _fs
    from fastapi import FastAPI as _FA
    _real = _fs.create_app
    _fs.create_app = lambda *a, **k: _FA()
    try:
        from fesolver.app import create_app as _fe_app
        fe = _fe_app()
    finally:
        _fs.create_app = _real
    for r in fe.router.routes:
        if getattr(r, "path", "").startswith("/api/") or getattr(r, "path", "") in ("/vendor/three.min.js", "/wb10"):
            app.router.routes.append(r)

    def fe_page(hide, sub):
        page = (MODELING / "fesolver" / "app" / "index.html").read_text(encoding="utf-8")
        css = "<style>" + hide + "{display:none!important}.app{grid-template-columns:1fr!important}#tab-sim{position:absolute!important;left:-10000px!important;width:1200px;height:900px}</style>"
        return HTMLResponse(page.replace("</head>", css + "</head>", 1).replace("<title>", f"<title>{sub} · ", 1))

    @app.get("/cal/", response_class=HTMLResponse)
    def cal_page():
        """The solver app's page with its Calibration tab alone (experiments, specimens and concrete, settings, run, FE runs, results)."""
        return fe_page("aside,#tab-doe,#tab-post,#tab-wb10,#postbox,#simpill", "Calibration")

    @app.get("/doe/", response_class=HTMLResponse)
    def doe_page():
        """The solver app's page with its DOE tab alone: the side menu, the top bar and the other tabs hidden."""
        return fe_page("aside,.topbar,#tab-calibration,#tab-post,#tab-wb10", "DoE")

    if (run_dir / "mdo" / "surrogate.pkl").exists():
        from .api import create_app as surrogate
        app.mount("/surrogate", surrogate(run_dir))
    from fesolver.server import create_app as simulation
    pp = os.pathsep.join(x for x in (str(PROD), os.environ.get("PYTHONPATH", "")) if x)
    app.mount("/sim", simulation(out_dir=MODELING / "simulations", base="/sim", nl_module="wbpipe.record_nl", nl_env={"PYTHONPATH": pp}))
    from fesolver.mesh_study_page import create_app as mesh_study_app             # 5 · Modeling → mesh study (21 Nov 2026)
    app.mount("/meshstudy", mesh_study_app())
    app.mount("/designs", StaticFiles(directory=web / "designs"), name="designs")
    return app
