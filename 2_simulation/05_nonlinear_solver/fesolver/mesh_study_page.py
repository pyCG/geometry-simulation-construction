"""The page of the mesh studies (fesolver/mesh_study.py): convergence, run time and element quality of TET10, Hex20R and Hex20W on one
case, and the 3-D view of each mesh coloured by the scaled Jacobian with its poor elements (user, 21 Nov 2026). Mounted by the
workflow app (14_Production wbpipe/app.py) at /meshstudy/, as the subtab "mesh study" of 5 · Modeling.

    GET  /              the page
    GET  /list          the studies (state, percent)
    GET  /study/<s>     the summary of a study (every level: quality, run, status)
    GET  /quality/<s>/<element>/<l_e>   the view of one mesh (skin faces with quality, the edges of the elements below 0.5)
    POST /start         {study, title, elements, sizes, quality_sizes, runs, case: "current" | case}: a study in its own process
    POST /stop          {study}: its process and its run end; the finished levels stay
"""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
from pathlib import Path

from . import mesh_study as ms

HERE = Path(__file__).resolve().parent


def _alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except Exception:
        return False


def create_app(studies=ms.STUDIES, current_case=None):
    from fastapi import Body, FastAPI
    from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
    studies = Path(studies)
    current_case = Path(current_case) if current_case else ms.ROOT / "simulations" / "current_model.json"
    app = FastAPI()
    ok = re.compile(r"[A-Za-z0-9._-]+")

    @app.get("/", response_class=HTMLResponse)
    def page():
        return PAGE

    @app.get("/three.min.js")
    def three():
        return FileResponse(HERE / "vendor" / "three.min.js", media_type="application/javascript")

    @app.get("/list")
    def lst():
        L = ms.listing(studies)
        for s in L:                                          # a study whose process is gone is not running any more
            if s["state"] == "running":
                st = json.loads((studies / s["study"] / "status.json").read_text())
                if st.get("pid") and not _alive(st["pid"]):
                    s["state"] = "stopped"
        return dict(studies=L, current=current_case.exists())

    @app.get("/study/{study}")
    def study(study: str):
        if not ok.fullmatch(study) or not (studies / study / "study.json").exists():
            return JSONResponse({"error": "unknown study"}, 404)
        S = ms.summary(study, studies)
        if S["status"].get("state") == "running" and S["status"].get("pid") and not _alive(S["status"]["pid"]):
            S["status"]["state"] = "stopped"
        return S

    @app.get("/quality/{study}/{element}/{l_e}")
    def quality(study: str, element: str, l_e: float):
        f = studies / study / "quality" / f"{element}_le{l_e:g}.json"
        if not ok.fullmatch(study) or element not in ms.ELEMENTS or not f.exists():
            return JSONResponse({"error": "no quality record of this mesh"}, 404)
        return FileResponse(f, media_type="application/json")

    @app.post("/start")
    def start(body: dict = Body(...)):
        name = str(body.get("study") or "").strip()
        if not ok.fullmatch(name):
            return JSONResponse({"error": "a study name of letters, digits, . _ -"}, 400)
        for s in ms.listing(studies):
            st = json.loads((studies / s["study"] / "status.json").read_text()) if (studies / s["study"] / "status.json").exists() else {}
            if st.get("state") == "running" and st.get("pid") and _alive(st["pid"]):
                return JSONResponse({"error": f"the study {s['study']} is running: one at a time, so that the times are those of a run alone"}, 409)
        case = body.get("case", "current")
        if case == "current":
            if not current_case.exists():
                return JSONResponse({"error": "no case in pre-processing"}, 400)
            case = json.loads(current_case.read_text())
        if not isinstance(case, dict) or not case.get("parameters"):
            return JSONResponse({"error": "the case has no geometry"}, 400)
        if body.get("runs", True) and not [x for x in case.get("loads", []) if x.get("type") == "displacement"]:
            return JSONResponse({"error": "the runs need an imposed displacement in the case (Loads), or untick runs for the quality only"}, 400)
        els = [e for e in body.get("elements", list(ms.ELEMENTS)) if e in ms.ELEMENTS]
        sizes = [float(x) for x in body.get("sizes", [40, 30, 20, 15])]
        qs = [float(x) for x in body.get("quality_sizes", sizes)]
        if not els or not (sizes or qs):
            return JSONResponse({"error": "at least one element and one size"}, 400)
        folder = studies / name; folder.mkdir(parents=True, exist_ok=True)
        cf = folder / "case_input.json"; cf.write_text(json.dumps(case, indent=1))
        args = [sys.executable, "-m", "fesolver.mesh_study", "--case", str(cf), "--study", name, "--title", str(body.get("title") or name),
                "--model", str(body.get("model") or case.get("title") or case.get("name") or ""), "--elements", *els,
                "--sizes", *[f"{x:g}" for x in (sizes or qs)], "--quality-sizes", *[f"{x:g}" for x in (qs or sizes)]]
        if not body.get("runs", True):
            args.append("--no-runs")
        if body.get("recalculate"):
            args.append("--recalculate")
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(x for x in (str(ms.ROOT), os.environ.get("PYTHONPATH", "")) if x))
        p = subprocess.Popen(args, cwd=str(ms.ROOT), env=env, stdout=open(folder / "console.txt", "a"), stderr=subprocess.STDOUT, start_new_session=True)
        return dict(study=name, pid=p.pid)

    @app.post("/stop")
    def stop(body: dict = Body(...)):
        name = str(body.get("study") or "")
        f = studies / name / "status.json"
        if not ok.fullmatch(name) or not f.exists():
            return JSONResponse({"error": "unknown study"}, 404)
        st = json.loads(f.read_text())
        pid = st.get("pid")
        if not pid or not _alive(pid):
            return JSONResponse({"error": "the study is not running"}, 409)
        subprocess.run(["pkill", "-TERM", "-P", str(pid)])          # its run (nlrun) first, then the study
        try:
            os.kill(int(pid), signal.SIGTERM)
        except OSError:
            pass
        st.update(state="stopped", stage="stopped by the user"); f.write_text(json.dumps(st))
        return dict(stopped=pid)

    return app


PAGE = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>mesh study</title>
<style>
*{box-sizing:border-box} html,body{margin:0;height:100%;font:12.5px Inter,system-ui,sans-serif;color:#1d2733;background:#f4f6fa}
#top{display:flex;gap:10px;align-items:center;padding:6px 10px;background:#fff;border-bottom:1px solid #d5dde6;flex-wrap:wrap}
#top select,#top button,#top input{font:12.5px Inter,system-ui,sans-serif}
button{border:1px solid #9fb3cc;background:#fff;color:#00549f;border-radius:4px;padding:3px 10px;cursor:pointer} button.pri{background:#00549f;color:#fff;border-color:#00549f}
.bar{display:inline-block;width:160px;height:8px;background:#e3e8ef;border-radius:4px;overflow:hidden;vertical-align:middle} .bar>div{height:100%;background:#00549f}
#main{display:grid;grid-template-columns:minmax(380px,1fr) minmax(420px,1.1fr);gap:8px;padding:8px;height:calc(100% - 44px)}
.col{display:grid;gap:8px;min-height:0} #left{grid-template-rows:minmax(150px,38%) 1fr} #right{grid-template-rows:1fr 1fr}
.box{background:#fff;border:1px solid #dde3ea;border-radius:5px;display:flex;flex-direction:column;min-height:0;overflow:hidden}
.box h3{margin:0;padding:5px 9px;font:600 11px Inter,sans-serif;letter-spacing:.06em;text-transform:uppercase;color:#4a5a6c;border-bottom:1px solid #eef1f4;display:flex;gap:8px;align-items:center}
.box h3 .sp{flex:1} .box h3 select{font:11.5px Inter,sans-serif;text-transform:none;letter-spacing:0}
.body{flex:1;min-height:0;overflow:auto;position:relative}
table{border-collapse:collapse;width:100%;font-size:11.5px} th{position:sticky;top:0;background:#f4f6fa;font-weight:600;text-align:right;padding:3px 6px;white-space:nowrap;border-bottom:1px solid #dde3ea;z-index:1}
td{padding:2px 6px;text-align:right;white-space:nowrap;border-bottom:1px solid #f0f2f5} tr.r{cursor:pointer} tr.r:hover td{background:#f4f6fa} tr.r.sel td{background:#e3edf9}
th:first-child,td:first-child{text-align:left} td.na{color:#aab}
.tag{display:inline-block;padding:0 6px;border-radius:3px;font:600 10.5px Inter,sans-serif;color:#fff} .tag.f.rupture{background:#cc071e} .tag.f.crushing{background:#3b4cc0} .tag.f.none{background:#8899aa} .tag.f.n\/a{background:#bbb} .tag.TET10{background:#5b6b7f} .tag.Hex20R{background:#c26b1f} .tag.Hex20W{background:#7b3fa0} .tag.Hex20W1{background:#c77dcf}
#charts{display:grid;grid-template-columns:1fr 1fr;grid-template-rows:1fr 1fr;gap:8px;min-height:0;grid-row:1 / span 2}
.ch{position:relative;flex:1;min-height:0} .ch svg{position:absolute;inset:0;width:100%;height:100%} .ch .xl,.ch .yl{position:absolute;font-size:11.5px;color:#333;white-space:nowrap}
.ch .xl{bottom:2px;left:50%;transform:translateX(-50%)} .ch .yl{left:2px;top:50%;transform:translate(-45%,-50%) rotate(-90deg)}
.leg{display:flex;gap:10px;padding:2px 9px 4px;font-size:11px;flex-wrap:wrap} .leg b.sw{display:inline-block;width:14px;height:3px;vertical-align:middle;margin-right:4px}
#view{position:absolute;inset:0} #vtools{position:absolute;left:8px;top:6px;display:flex;gap:6px;align-items:center;flex-wrap:wrap;background:rgba(255,255,255,.85);padding:3px 6px;border-radius:4px;z-index:2}
#qleg{position:absolute;left:8px;bottom:6px;background:rgba(255,255,255,.9);padding:4px 7px;border-radius:4px;font-size:11px;z-index:2}
#qleg span.sw{display:inline-block;width:11px;height:11px;border:1px solid #888;vertical-align:-2px;margin:0 3px 0 7px}
#poor{position:absolute;right:6px;top:6px;bottom:6px;width:190px;background:rgba(255,255,255,.92);border:1px solid #e3e8ef;border-radius:4px;overflow:auto;font-size:11px;z-index:2}
#poor div{padding:1px 6px;cursor:pointer} #poor div:hover{background:#e3edf9} #poor .h{font-weight:600;cursor:default;position:sticky;top:0;background:#f4f6fa}
#vnote{position:absolute;left:50%;top:45%;transform:translateX(-50%);color:#667;z-index:1}
#dlg{position:fixed;top:48px;left:12px;background:#fff;border:1px solid #9fb3cc;border-radius:6px;padding:10px 12px;box-shadow:0 6px 24px rgba(0,0,0,.18);z-index:9;display:none;width:360px}
#dlg label{display:block;margin:5px 0} #dlg input[type=text]{width:100%} .err{color:#cc071e}
.tip{position:absolute;pointer-events:none;background:#fff;border:1px solid #9fb3cc;border-radius:3px;padding:2px 6px;font-size:11px;z-index:5;display:none;white-space:nowrap}
</style></head><body>
<div id="top"><b>Mesh study</b><select id="study" title="the study: one case on TET10, Hex20R and Hex20W at several element sizes"></select>
<span id="stinfo"></span><span class="bar" id="pbar" hidden><div></div></span><span id="pst"></span><button id="stop" hidden title="end the study; the finished levels stay">stop</button>
<span style="flex:1"></span><button class="pri" id="new" title="a new study on the case of pre-processing: any module, assembly or geometry">+ new study</button></div>
<div id="dlg"><b>New study on the case of pre-processing</b>
<label>name <input type="text" id="dname" value="study_1"></label>
<label>elements <label style="display:inline"><input type="checkbox" class="del" value="TET10" checked> TET10</label> <label style="display:inline"><input type="checkbox" class="del" value="Hex20R" checked> Hex20R</label> <label style="display:inline"><input type="checkbox" class="del" value="Hex20W" checked> Hex20W</label> <label style="display:inline"><input type="checkbox" class="del" value="Hex20W1" checked> Hex20W1</label></label>
<label title="the element sizes of the nonlinear runs, one after the other (the time of a run alone)">runs, $l_e$ [mm] <input type="text" id="dsz" value="40 30 20 15"></label>
<label title="the element sizes of the quality only (cheap)">quality, $l_e$ [mm] <input type="text" id="dqs" value="40 30 20 15 10"></label>
<label><input type="checkbox" id="druns" checked> nonlinear runs (else the quality only)</label>
<div style="display:flex;gap:6px;margin-top:8px"><button class="pri" id="dgo">start</button><button id="dno">cancel</button><span id="derr" class="err"></span></div></div>
<div id="main">
 <div class="col" id="left">
  <div class="box"><h3>levels <span class="sp"></span><span style="text-transform:none;letter-spacing:0;font-weight:400" id="model"></span></h3><div class="body"><table id="tab"></table></div></div>
  <div class="box"><h3>mesh quality: scaled Jacobian <span class="sp"></span><span id="vtitle" style="text-transform:none;letter-spacing:0;font-weight:400"></span></h3>
   <div class="body"><div id="view"></div><div id="vnote">click a level</div>
    <div id="vtools"><label title="the elements below this value are poor: their edges are drawn through the solid and listed">poor below <select id="thr"><option>0.1</option><option selected>0.2</option><option>0.3</option><option>0.5</option></select></label>
     <label><input type="checkbox" id="vsurf" checked> surface</label><label><input type="checkbox" id="vedge" checked> mesh</label><label><input type="checkbox" id="vpoor" checked> poor elements</label>
     <button id="vfit" title="the whole mesh in view">fit</button><button data-v="iso">iso</button><button data-v="top">top</button><button data-v="front">front</button></div>
    <div id="qleg"></div><div id="poor"></div></div></div>
 </div>
 <div class="col" id="right"><div id="charts">
  <div class="box"><h3>convergence <span class="sp"></span><select id="cq"></select><select id="cx"><option value="dofs">over the unknowns</option><option value="le">over $l_e$</option></select></h3><div class="leg" id="leg1"></div><div class="ch" id="c1"></div></div>
  <div class="box"><h3>run time <span class="sp"></span><select id="tq"><option value="solve">solver time</option><option value="seconds">run time (with the records)</option><option value="spi">time per iteration</option><option value="iters">Newton iterations</option><option value="total">mesh + set-up + run</option></select></h3><div class="leg" id="leg2"></div><div class="ch" id="c2"></div></div>
  <div class="box"><h3>quality against refinement <span class="sp"></span><select id="qq"><option value="share">share of poor elements</option><option value="mean">mean</option><option value="min">minimum</option><option value="p05">5th percentile</option></select></h3><div class="leg" id="leg3"></div><div class="ch" id="c3"></div></div>
  <div class="box"><h3>quality distribution <span class="sp"></span><select id="hl"></select></h3><div class="leg" id="leg4"></div><div class="ch" id="c4"></div></div>
 </div></div>
</div>
<div class="tip" id="tip"></div>
<script src="three.min.js"></script>
<script>
const $ = id => document.getElementById(id);
const COL = {TET10: "#5b6b7f", Hex20R: "#c26b1f", Hex20W: "#7b3fa0", Hex20W1: "#c77dcf"};
const QCOL = ["#a50026", "#f46d43", "#fdae61", "#fee08b", "#d9ef8b", "#eef1ec"], BINS = [0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0001];
const qBin = q => { for (let k = BINS.length - 2; k >= 0; k--) if (q >= BINS[k]) return k; return 0; };
const hms = s => { s = Math.round(s || 0); return `${Math.floor(s / 3600)}h${String(Math.floor(s % 3600 / 60)).padStart(2, "0")}m${String(s % 60).padStart(2, "0")}s`; };
const fx = (v, d = 2) => v == null || !isFinite(v) ? "–" : (+v).toFixed(d);
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
// the symbols in LaTeX: inside the workflow page through its KaTeX (KX), on its own as plain text
const PK = (() => { try { return parent !== window && parent.eval("typeof KX") === "function" ? parent.eval("KX") : null; } catch (e) { return null; } })();
const TT = h => String(h ?? "").replace(/\$([^$]+)\$/g, (m, x) => PK ? `<span class="tx">${PK(x)}</span>` : x);
const api = async (p, o) => { const r = await fetch(p, o); const j = await r.json(); if (!r.ok && j.error) throw new Error(j.error); return j; };
let S = null, SEL = null, VIEW = null;
// ---- studies and their summary -------------------------------------------------------------------------------------------------------
async function listStudies(keep) {
  const L = (await api("list")).studies; const cur = keep || $("study").value || (L.find(s => s.study === "wb10_module") || L[0] || {}).study;
  $("study").innerHTML = L.map(s => `<option value="${s.study}">${esc(s.title)}${s.state === "running" ? " (running)" : ""}</option>`).join("") || "<option>no study yet</option>";
  if (cur) $("study").value = cur; if (L.length) await load(); }
async function load() {
  S = await api("study/" + $("study").value); $("model").textContent = S.model || "";
  const w = S.w_targets; $("cq").innerHTML = [["Fmax", "largest force in equilibrium $F_\\mathrm{max}$"], ["wFmax", "deflection at $F_\\mathrm{max}$"], ["K0", `force at the first step, $w = ${w[0]}$ mm`], ...w.slice(1).map(x => [`F${x}`, `force at $w = ${x}$ mm`]), ["curves", "force–deflection curves"]].map(([k, t]) => `<option value="${k}">${t}</option>`).join("");
  const qs = [...new Set(S.levels.map(r => r.l_e))].sort((a, b) => b - a); const hv = $("hl").value;
  $("hl").innerHTML = qs.map(x => `<option value="${x}">$l_e = ${x}$ mm</option>`).join(""); if (hv) $("hl").value = hv; else $("hl").value = 20 in Object.fromEntries(qs.map(x => [x, 1])) ? 20 : qs[0];
  status(); table(); charts(); if (!SEL) { const r = S.levels.find(r => r.element === S.elements[0] && r.l_e === +$("hl").value && r.quality) || S.levels.find(r => r.quality); if (r) pick(r.element, r.l_e); } }
function status() { const st = S.status || {}; const run = st.state === "running";
  $("pbar").hidden = !run; $("stop").hidden = !run; $("pbar").firstChild.style.width = (st.percent || 0) + "%";
  $("pst").textContent = run ? `${fx(st.percent, 0)} % · ${st.stage} · ${hms(st.elapsed)}` : st.state ? `${st.state}${st.elapsed ? " in " + hms(st.elapsed) : ""}` : "";
  $("stinfo").innerHTML = S.elements.map(e => `<span class="tag ${e}" title="${esc(S.element_titles[e])}">${e}</span>`).join(" ") + ` · ${S.law === "m7" ? "M7" : S.law === "c2" ? "Cem2" : S.law || ""}`; }
const unk = r => (r.run && r.run.retained) || (r.quality && r.quality.info && r.quality.info.dofs);
function table() {
  const thr = $("thr").value, w = S.w_targets;
  const h = `<tr><th>element</th><th>$l_e$ [mm]</th><th>elements</th><th title="the unknowns the run solves for (after the ties); the dofs of the mesh where there is no run">unknowns</th><th>$q_\\mathrm{min}$</th><th>$\\bar q$</th><th>$q < ${thr}$</th><th>mesh</th><th title="the whole run, with the step hooks that write the fields, rovings and cracks">run</th><th title="the solver alone: the run without the step hooks">solver</th><th title="Newton iterations">iter.</th><th title="solver time per Newton iteration">s/iter.</th>${w.map(x => `<th>$F(${x})$ [kN]</th>`).join("")}<th>$F_\\mathrm{max}$ [kN]</th><th title="the deflection at the largest force in equilibrium">$w(F_\\mathrm{max})$ [mm]</th><th>failure</th><th>state</th><th></th></tr>`;
  $("tab").innerHTML = TT(h) + S.levels.map(r => { const q = (r.quality || {}).stats, R = r.run || {}, inf = (r.quality || {}).info || {};
    const state = R.done ? (R.F_max != null ? "done" : "done") : r.status ? `${fx(r.status.percent, 0)} %` : r.run_planned ? "queued" : "quality only";
    return `<tr class="r${SEL && SEL.element === r.element && SEL.l_e === r.l_e ? " sel" : ""}" data-e="${r.element}" data-l="${r.l_e}"><td><span class="tag ${r.element}">${r.element}</span></td><td>${r.l_e}</td>
      <td>${inf.elements ?? "–"}</td><td>${unk(r) ?? "–"}</td><td>${q ? fx(q.q_min, 3) : "–"}</td><td>${q ? fx(q.q_mean, 3) : "–"}</td><td>${q ? fx(100 * q.share_below[thr], 2) + " %" : "–"}</td>
      <td>${r.quality ? hms((r.quality.mesh_seconds || 0)) : "–"}</td><td>${R.seconds ? hms(R.seconds) : "–"}</td><td>${R.solve_seconds ? hms(R.solve_seconds) : "–"}</td><td>${R.iterations ?? "–"}</td><td>${fx(R.s_per_iteration, 2)}</td>
      ${w.map((x, i) => `<td>${fx(i === 0 ? (R.K0 != null ? R.K0 * x : null) : (R.F_at || {})[String(x)], 2)}</td>`).join("")}<td>${fx(R.F_max, 2)}</td><td>${fx(R.w_at_F_max, 1)}</td><td>${R.failure ? `<span class="tag f ${R.failure.mode}" title="${esc(R.failure.label)}">${R.failure.mode === "n/a" ? "–" : R.failure.mode}</span>` : ""}</td><td class="${R.done ? "" : "na"}">${state}</td><td>${R.done && R.name ? `<button class="res" data-u="sim-${R.name}" title="this run in results: fields, rovings, cracks, failure">results</button>` : ""}</td></tr>`; }).join("");
  $("tab").querySelectorAll("tr.r").forEach(t => t.onclick = e => { if (!e.target.dataset.u) pick(t.dataset.e, +t.dataset.l); });
  $("tab").querySelectorAll("button.res").forEach(b => b.onclick = () => parent.postMessage({wbpipe: "results", uid: b.dataset.u}, "*")); }
// ---- charts --------------------------------------------------------------------------------------------------------------------------
function nice(a, b, n = 5) { const s = (b - a) / n, p = Math.pow(10, Math.floor(Math.log10(s || 1))), m = [1, 2, 2.5, 5, 10].find(m => m * p >= s) * p; const out = []; for (let v = Math.ceil(a / m) * m; v <= b + 1e-9 * m; v += m) out.push(+v.toFixed(10)); return out; }
function chart(id, ser, o) { const host = $(id); host.innerHTML = ""; const W = host.clientWidth, H = host.clientHeight; if (W < 50 || H < 50) return;
  const L = 52, R = 10, T = 8, B = o.bars ? 50 : 34; const pts = ser.flatMap(s => s.pts); if (!pts.length && !o.bars) { host.innerHTML = `<div style="position:absolute;inset:0;display:flex;align-items:center;justify-content:center;color:#889">${o.empty || "no data yet"}</div>`; return; }
  let xs = pts.map(p => p[0]), ys = pts.map(p => p[1]); if (o.bars) { xs = [0, o.bars.length]; ys = [0, ...o.bars.flatMap(b => b.v)]; }
  const lx = !!o.xlog, tx = v => lx ? Math.log10(v) : v; let x0 = Math.min(...xs.map(tx)), x1 = Math.max(...xs.map(tx)); if (x0 === x1) { x0 -= 0.5; x1 += 0.5; } const dx = (x1 - x0) * 0.06; if (!o.bars) { x0 -= dx; x1 += dx; }
  let y0 = o.y0 != null ? o.y0 : Math.min(...ys), y1 = Math.max(...ys); if (y0 === y1) { y0 -= 1; y1 += 1; } const dy = (y1 - y0) * 0.08; if (o.y0 == null) y0 -= dy; y1 += dy;
  const X = v => L + (tx(v) - x0) / (x1 - x0) * (W - L - R), Y = v => T + (1 - (v - y0) / (y1 - y0)) * (H - T - B);
  let g = `<rect x="${L}" y="${T}" width="${W - L - R}" height="${H - T - B}" fill="none" stroke="#c9d2dc"/>`;
  for (const v of nice(y0, y1)) g += `<line x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}" stroke="#eef1f4"/><text x="${L - 4}" y="${Y(v) + 3.5}" text-anchor="end" font-size="10.5" fill="#445">${o.yfmt ? o.yfmt(v) : +v.toFixed(6)}</text>`;
  if (o.bars) { const nb = o.bars.length, k = o.bars[0].v.length, bw = (W - L - R) / nb;
    o.bars.forEach((b, i) => { b.v.forEach((v, j) => { const x = L + i * bw + bw * 0.12 + j * bw * 0.76 / k; g += `<rect x="${x}" y="${Y(v)}" width="${bw * 0.76 / k - 1}" height="${Y(y0 < 0 ? 0 : y0) - Y(v)}" fill="${o.colors[j]}" data-tip="${esc(b.tips[j])}"/>`; });
      g += `<rect x="${L + i * bw}" y="${H - B + 2}" width="${bw}" height="10" fill="${QCOL[i]}" stroke="#999" stroke-width=".5"/><text x="${L + (i + 0.5) * bw}" y="${H - B + 24}" text-anchor="middle" font-size="10.5" fill="#445">${b.label}</text>`; }); }
  else { const xt = lx ? [1, 2, 5].flatMap(m => [3, 4, 5, 6, 7].map(e => m * 10 ** e)).filter(v => tx(v) >= x0 && tx(v) <= x1) : nice(x0, x1);
    for (const v of xt) g += `<line x1="${X(v)}" x2="${X(v)}" y1="${T}" y2="${H - B}" stroke="#eef1f4"/><text x="${X(v)}" y="${H - B + 13}" text-anchor="middle" font-size="10.5" fill="#445">${o.xfmt ? o.xfmt(v) : +v.toFixed(6)}</text>`;
    for (const s of ser) { if (s.pts.length > 1) g += `<polyline fill="none" stroke="${s.color}" stroke-width="${s.width || 1.8}" ${s.dash ? `stroke-dasharray="${s.dash}"` : ""} points="${s.pts.map(p => X(p[0]) + "," + Y(p[1])).join(" ")}"/>`;
      if (s.marker !== false) for (const p of s.pts) { const sel = SEL && p[2] && p[2].element === SEL.element && p[2].l_e === SEL.l_e; g += `<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="${sel ? 5.5 : 3.6}" fill="${p[3] === false ? "#fff" : s.color}" stroke="${sel ? "#000" : s.color}" stroke-width="${sel ? 2 : 1.4}" data-tip="${esc(p[2] ? p[2].tip : "")}" ${p[2] && p[2].l_e ? `data-e="${p[2].element}" data-l="${p[2].l_e}" style="cursor:pointer"` : ""}/>`; } } }
  host.innerHTML = `<svg>${g}</svg><div class="xl">${TT(o.xlabel || "")}</div><div class="yl">${TT(o.ylabel || "")}</div>`;
  host.querySelectorAll("[data-tip]").forEach(el => { el.onmousemove = ev => { const t = $("tip"); t.textContent = el.dataset.tip; t.style.display = el.dataset.tip ? "block" : "none"; t.style.left = ev.clientX + 12 + "px"; t.style.top = ev.clientY + 10 + "px"; }; el.onmouseleave = () => $("tip").style.display = "none"; });
  host.querySelectorAll("circle[data-e]").forEach(el => el.onclick = () => pick(el.dataset.e, +el.dataset.l)); }
function legend(id, extra) { $(id).innerHTML = TT(S.elements.map(e => `<span><b class="sw" style="background:${COL[e]}"></b>${e}</span>`).join("") + (extra || "")); }
const byEl = e => S.levels.filter(r => r.element === e);
function charts() { if (!S) return;
  const cq = $("cq").value || "K0", byDofs = $("cx").value === "dofs", w = S.w_targets;
  if (cq === "curves") { legend("leg1", ` <span style="color:#667">solid: finest, lighter: coarser; hollow: no equilibrium</span>`);
    const ser = []; for (const e of S.elements) { const L = byEl(e).filter(r => r.run && r.run.curve).sort((a, b) => b.l_e - a.l_e);
      L.forEach((r, i) => { const c = r.run.curve, op = 0.35 + 0.65 * (i + 1) / L.length; ser.push({color: COL[e], width: 1 + (i === L.length - 1), dash: i === L.length - 1 ? "" : "4 3", marker: true,
        pts: c.w.map((x, k) => [x, c.F[k], {tip: `${e}, l_e ${r.l_e} mm: w ${x} mm, F ${fx(c.F[k], 2)} kN`}, c.resid[k] <= 0.1]).filter((p, k) => k < (r.run.steps_in_equilibrium_from_start || 0) + 1)}); }); }
    chart("c1", ser, {xlabel: "deflection $w$ [mm]", ylabel: "force $F$ [kN]", y0: 0}); }
  else { legend("leg1", ` <span style="color:#667">hover: the change to the next finer level${cq === "Fmax" || cq === "wFmax" ? "; hollow: the solver stopped before a limit (rupture, crushing), so the value is where it stopped, not the peak" : ""}</span>`);
    const val = r => { const R = r.run || {}; return cq === "K0" ? (R.K0 != null ? R.K0 * w[0] : null) : cq === "Fmax" ? R.F_max : cq === "wFmax" ? R.w_at_F_max : (R.F_at || {})[cq.slice(1)]; };
    const unit = cq === "wFmax" ? "mm" : "kN";
    const limit = r => { const f = (r.run || {}).failure; return !(cq === "Fmax" || cq === "wFmax") || (f && (f.mode === "rupture" || f.mode === "crushing")); };
    const ser = S.elements.map(e => { const L = byEl(e).filter(r => val(r) != null).sort((a, b) => b.l_e - a.l_e);
      return {color: COL[e], pts: L.map((r, i) => { const nx = L[i + 1]; const d = nx ? 100 * (val(r) - val(nx)) / val(nx) : null;
        return [byDofs ? unk(r) : r.l_e, val(r), {element: e, l_e: r.l_e, tip: `${e}, l_e ${r.l_e} mm, ${unk(r)} unknowns: ${fx(val(r), 3)} ${unit}${d != null ? `, ${d >= 0 ? "+" : ""}${fx(d, 2)} % to l_e ${nx.l_e}` : " (finest)"}${limit(r) ? "" : "; the solver stopped, no limit reached"}`}, limit(r)]; })}; });
    const lab = cq === "K0" ? `force at the first step $w = ${w[0]}$ mm [kN]` : cq === "Fmax" ? "largest force in equilibrium $F_\\mathrm{max}$ [kN]" : cq === "wFmax" ? "deflection at $F_\\mathrm{max}$, $w(F_\\mathrm{max})$ [mm]" : `force at $w = ${cq.slice(1)}$ mm [kN]`;
    chart("c1", ser, {xlog: byDofs, xlabel: byDofs ? "unknowns" : "element size $l_e$ [mm]", ylabel: lab, xfmt: byDofs ? v => v >= 1e6 ? v / 1e6 + "M" : v / 1e3 + "k" : null}); }
  // run time
  const tq = $("tq").value; legend("leg2");
  const tv = r => { const R = r.run || {}; if (!R.done) return null; return tq === "solve" ? R.solve_seconds : tq === "seconds" ? R.seconds : tq === "spi" ? R.s_per_iteration : tq === "iters" ? R.iterations : (R.seconds || 0) + (R.setup_seconds || 0) + ((r.quality || {}).mesh_seconds || 0); };
  chart("c2", S.elements.map(e => ({color: COL[e], pts: byEl(e).filter(r => tv(r) != null).sort((a, b) => unk(a) - unk(b)).map(r => [unk(r), tv(r), {element: e, l_e: r.l_e,
      tip: `${e}, l_e ${r.l_e} mm, ${unk(r)} unknowns: solver ${hms(r.run.solve_seconds)}, run ${hms(r.run.seconds)}, set-up ${hms(r.run.setup_seconds)}, ${r.run.iterations} iterations, ${fx(r.run.s_per_iteration, 2)} s each`}])})),
    {xlog: true, xlabel: "unknowns", ylabel: tq === "solve" ? "solver time" : tq === "seconds" ? "run time" : tq === "spi" ? "time per Newton iteration [s]" : tq === "iters" ? "Newton iterations" : "mesh + set-up + run", y0: 0,
     xfmt: v => v >= 1e6 ? v / 1e6 + "M" : v / 1e3 + "k", yfmt: (tq === "solve" || tq === "seconds" || tq === "total") ? v => hms(v).replace(/^0h/, "") : null});
  // quality against refinement
  const qq = $("qq").value, thr = $("thr").value; legend("leg3", qq === "share" ? ` <span style="color:#667">$q < ${thr}$</span>` : "");
  const qv = r => { const q = (r.quality || {}).stats; if (!q) return null; return qq === "share" ? 100 * q.share_below[thr] : qq === "mean" ? q.q_mean : qq === "min" ? q.q_min : q.q_p05; };
  chart("c3", S.elements.map(e => ({color: COL[e], pts: byEl(e).filter(r => qv(r) != null).sort((a, b) => b.l_e - a.l_e).map(r => [r.l_e, qv(r), {element: e, l_e: r.l_e,
      tip: `${e}, l_e ${r.l_e} mm, ${r.quality.stats.n} elements: q_min ${fx(r.quality.stats.q_min, 3)}, mean ${fx(r.quality.stats.q_mean, 3)}, below ${thr}: ${r.quality.stats.count_below[thr]} (${fx(100 * r.quality.stats.share_below[thr], 2)} %)`}])})),
    {xlabel: "element size $l_e$ [mm]", ylabel: qq === "share" ? `elements with $q < ${thr}$ [%]` : qq === "mean" ? "mean scaled Jacobian $\\bar q$" : qq === "min" ? "smallest scaled Jacobian $q_\\mathrm{min}$" : "5th percentile of $q$", y0: 0});
  // distribution at one size
  const le = +$("hl").value; legend("leg4");
  const rows = S.elements.map(e => S.levels.find(r => r.element === e && r.l_e === le && r.quality && r.quality.stats));
  const bars = BINS.slice(0, -1).map((b, i) => ({label: `${b}–${Math.min(1, BINS[i + 1])}`, v: rows.map(r => r ? 100 * r.quality.stats.hist[i] / r.quality.stats.n : 0),
    tips: rows.map((r, j) => r ? `${S.elements[j]}, l_e ${le} mm: ${r.quality.stats.hist[i]} of ${r.quality.stats.n} elements (${fx(100 * r.quality.stats.hist[i] / r.quality.stats.n, 2)} %) with q in ${b}–${Math.min(1, BINS[i + 1])}` : "")}));
  chart("c4", [], {bars, colors: S.elements.map(e => COL[e]), xlabel: "scaled Jacobian $q$", ylabel: "share of the elements [%]", y0: 0}); }
// ---- the 3-D view of one mesh ----------------------------------------------------------------------------------------------------------
const V = {};
function initView() { if (V.r) return; const el = $("view");
  V.r = new THREE.WebGLRenderer({antialias: true, preserveDrawingBuffer: true}); V.r.setPixelRatio(window.devicePixelRatio); V.r.setClearColor(0xffffff); el.appendChild(V.r.domElement);
  V.s = new THREE.Scene(); V.cam = new THREE.PerspectiveCamera(30, 1, 1, 1e6); V.s.add(new THREE.AmbientLight(0xffffff, 0.55));
  V.l1 = new THREE.DirectionalLight(0xffffff, 0.55); V.s.add(V.l1); V.l2 = new THREE.DirectionalLight(0xffffff, 0.25); V.l2.position.set(-1, -1, 0.5); V.s.add(V.l2);
  V.g = new THREE.Group(); V.s.add(V.g); V.theta = -0.9; V.phi = 0.9; V.dist = 2000; V.tgt = new THREE.Vector3();
  let drag = null; el.addEventListener("pointerdown", e => { if (e.target !== V.r.domElement) return; drag = {x: e.clientX, y: e.clientY, pan: e.shiftKey || e.button === 2}; el.setPointerCapture(e.pointerId); });
  el.addEventListener("pointermove", e => { if (!drag) return; const dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag.x = e.clientX; drag.y = e.clientY;
    if (drag.pan) { const k = V.dist / el.clientHeight * 0.55; const right = new THREE.Vector3().setFromMatrixColumn(V.cam.matrix, 0), up = new THREE.Vector3().setFromMatrixColumn(V.cam.matrix, 1); V.tgt.addScaledVector(right, -dx * k).addScaledVector(up, dy * k); }
    else { V.theta -= dx * 0.008; V.phi = Math.max(0.02, Math.min(Math.PI - 0.02, V.phi - dy * 0.008)); } draw(); });
  el.addEventListener("pointerup", () => drag = null); el.addEventListener("contextmenu", e => e.preventDefault());
  el.addEventListener("wheel", e => { e.preventDefault(); V.dist *= Math.exp(e.deltaY * 0.0012); draw(); }, {passive: false});
  new ResizeObserver(draw).observe(el); }
function draw() { if (!V.r) return; const el = $("view"), W = el.clientWidth, H = el.clientHeight; if (!W || !H) return; V.r.setSize(W, H); V.cam.aspect = W / H;
  const p = new THREE.Vector3(Math.sin(V.phi) * Math.cos(V.theta), Math.sin(V.phi) * Math.sin(V.theta), Math.cos(V.phi)).multiplyScalar(V.dist).add(V.tgt);
  V.cam.position.copy(p); V.cam.up.set(0, 0, 1); V.cam.lookAt(V.tgt); V.cam.near = V.dist / 200; V.cam.far = V.dist * 20; V.cam.updateProjectionMatrix(); V.l1.position.copy(p).sub(V.tgt).normalize();
  V.r.render(V.s, V.cam); }
function fit() { if (!V.box) return; V.tgt.copy(V.box.getCenter(new THREE.Vector3())); V.dist = V.box.getSize(new THREE.Vector3()).length() * 1.55; draw(); }
async function pick(e, le) { SEL = {element: e, l_e: le}; table(); charts(); $("vnote").textContent = "loading …"; $("vnote").style.display = "";
  try { const d = await api(`quality/${S.study}/${e}/${le}`); if (d.error) throw new Error(d.error); VIEW = d; build(); $("vnote").style.display = "none"; }
  catch (err) { $("vnote").textContent = err.message; } }
function build() { initView(); const d = VIEW, v = d.view, thr = +$("thr").value; while (V.g.children.length) { const c = V.g.children.pop(); c.geometry && c.geometry.dispose(); }
  const N = v.nodes; const pos = [], col = [], c = new THREE.Color();
  if ($("vsurf").checked) { v.faces.forEach((f, i) => { const q = v.face_q[i]; c.set(q >= 0 ? QCOL[qBin(q)] : "#bbbbbb"); if (q >= thr && $("vpoor").checked) c.lerp(new THREE.Color("#ffffff"), 0.25);
      for (let k = 1; k + 1 < f.length; k++) for (const j of [f[0], f[k], f[k + 1]]) { pos.push(...N[j]); col.push(c.r, c.g, c.b); } });
    const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute("color", new THREE.Float32BufferAttribute(col, 3)); g.computeVertexNormals();
    V.g.add(new THREE.Mesh(g, new THREE.MeshLambertMaterial({vertexColors: true, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1, transparent: $("vpoor").checked, opacity: $("vpoor").checked ? 0.55 : 1}))); }
  if ($("vedge").checked && v.edges.length) { const p = []; for (const [a, b] of v.edges) p.push(...N[a], ...N[b]); const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.Float32BufferAttribute(p, 3));
    V.g.add(new THREE.LineSegments(g, new THREE.LineBasicMaterial({color: 0x56606b, transparent: true, opacity: 0.45}))); }
  const poor = v.poor.filter(p => p.q < thr);
  const MULTI = new Set(v.poor.map(p => p.module)).size > 1;          // the module of a poor element only where there are several
  if ($("vpoor").checked && poor.length) { const p = []; for (const el of poor) for (const [a, b] of el.segs) p.push(...a, ...b); const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.Float32BufferAttribute(p, 3));
    V.g.add(new THREE.LineSegments(g, new THREE.LineBasicMaterial({color: 0xcc071e, depthTest: false, transparent: true}))); }
  if (V.hi) { const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.Float32BufferAttribute(V.hi, 3)); V.g.add(new THREE.LineSegments(g, new THREE.LineBasicMaterial({color: 0x000000, depthTest: false, linewidth: 2}))); }
  const first = !V.box; V.box = new THREE.Box3(); for (const n of N) V.box.expandByPoint(new THREE.Vector3(...n)); if (first) { V.theta = -0.9; V.phi = 0.95; fit(); } else draw();
  const st = d.stats, inf = d.info || {};
  $("vtitle").innerHTML = TT(`<span class="tag ${d.element}">${d.element}</span> $l_e = ${d.l_e}$ mm · ${st.n} elements · $q_\\mathrm{min} = ${fx(st.q_min, 3)}$, $\\bar q = ${fx(st.q_mean, 3)}$`);
  $("qleg").innerHTML = TT("$q$:") + st.hist.map((n, k) => `<span class="sw" style="background:${QCOL[k]}"></span>${BINS[k]}–${Math.min(1, BINS[k + 1])}: ${n}`).join("");
  $("poor").innerHTML = TT(`<div class="h">${poor.length} of ${st.n} below ${thr} (${fx(100 * poor.length / st.n, 2)} %)</div>` + poor.slice(0, 400).map((p, i) => `<div data-i="${i}" title="click: zoom to it">$q = ${fx(p.q, 3)}$${MULTI ? ` · module ${p.module ?? "–"}` : ""}</div>`).join("") + (poor.length > 400 ? `<div class="h">… ${poor.length - 400} more</div>` : ""));
  $("poor").querySelectorAll("[data-i]").forEach(t => t.onclick = () => { const el = poor[+t.dataset.i]; V.hi = el.segs.flatMap(([a, b]) => [...a, ...b]); const bb = new THREE.Box3(); el.segs.forEach(([a, b]) => { bb.expandByPoint(new THREE.Vector3(...a)); bb.expandByPoint(new THREE.Vector3(...b)); });
    V.tgt.copy(bb.getCenter(new THREE.Vector3())); V.dist = Math.max(80, bb.getSize(new THREE.Vector3()).length() * 6); build(); }); }
document.querySelectorAll("[data-v]").forEach(b => b.onclick = () => { const k = b.dataset.v; [V.theta, V.phi] = k === "top" ? [-Math.PI / 2, 0.02] : k === "front" ? [-Math.PI / 2, Math.PI / 2] : [-0.9, 0.95]; V.hi = null; fit(); });
$("vfit").onclick = () => { V.hi = null; if (VIEW) build(); fit(); };
["vsurf", "vedge", "vpoor"].forEach(k => $(k).onchange = () => VIEW && build());
$("thr").onchange = () => { table(); charts(); if (VIEW) build(); };
["cq", "cx", "tq", "qq", "hl"].forEach(k => $(k).onchange = charts); $("study").onchange = () => { SEL = null; VIEW = null; V.box = null; load(); };
new ResizeObserver(() => charts()).observe($("charts"));
// ---- a new study, stop ------------------------------------------------------------------------------------------------------------------
$("new").onclick = () => { $("dlg").style.display = "block"; $("derr").textContent = ""; };
$("dno").onclick = () => $("dlg").style.display = "none";
$("dgo").onclick = async () => { const nums = s => s.split(/[\s,;]+/).filter(Boolean).map(Number).filter(x => x > 0);
  try { await api("start", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({study: $("dname").value.trim(), title: $("dname").value.trim(),
      elements: [...document.querySelectorAll(".del:checked")].map(x => x.value), sizes: nums($("dsz").value), quality_sizes: nums($("dqs").value), runs: $("druns").checked, case: "current"})});
    $("dlg").style.display = "none"; setTimeout(() => listStudies($("dname").value.trim()), 1500); } catch (e) { $("derr").textContent = e.message; } };
$("stop").onclick = async () => { try { await api("stop", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({study: S.study})}); load(); } catch (e) { alert(e.message); } };
setInterval(async () => { if (S && S.status && S.status.state === "running") { try { const sel = SEL; S = await api("study/" + S.study); status(); table(); charts(); } catch (e) {} } }, 5000);
listStudies().catch(e => { document.body.insertAdjacentHTML("beforeend", `<div class="err" style="position:fixed;top:50px;left:20px">${esc(e.message)}</div>`); });
</script></body></html>"""
