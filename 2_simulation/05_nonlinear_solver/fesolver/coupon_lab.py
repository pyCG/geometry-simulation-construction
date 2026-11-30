"""The page of the coupons for a notebook: both coupons, both laws and the elements on one page, the material by hand, every run a job on the disk (fesolver/coupon_jobs.py).
It runs in an <iframe srcdoc> of an anywidget view and talks to the kernel over the comm channel, as fesolver/widget.py. The records come on demand, gzipped in parts, so
that the notebook stays small.

    from fesolver.coupon_lab import CouponLab
    CouponLab()
"""
from __future__ import annotations

import base64
import gzip
import json

import anywidget
import traitlets

from . import coupon_jobs as cj
from .explorer import EXPLORER_BODY, EXPLORER_CSS, EXPLORER_JS, COOLWARM

_ESM = r"""
export function render({ model, el }) {
  const pending = new Map(); let seq = 0;
  model.on("msg:custom", (msg) => {                              // an answer of the kernel: {id, status, json} or the parts of a record {id, part, parts, data}
    const p = pending.get(msg.id); if (!p) return;
    if (msg.parts !== undefined) { p.buf[msg.part] = msg.data; p.got += 1; if (p.got < msg.parts) return; pending.delete(msg.id); p.done({ status: 200, gz: p.buf.join("") }); return; }
    pending.delete(msg.id); p.done(msg);
  });
  window.__fe_comm = (req) => new Promise((resolve) => { const id = ++seq; pending.set(id, { done: resolve, buf: [], got: 0 }); model.send({ id, ...req }); });
  const frame = document.createElement("iframe");
  frame.setAttribute("width", "100%"); frame.setAttribute("height", String(model.get("height"))); frame.setAttribute("title", "The coupons");
  frame.style.cssText = "border:1px solid #e6e5e1;border-radius:4px;background:#fcfcfb;box-sizing:border-box;display:block";
  frame.srcdoc = model.get("page"); el.appendChild(frame);
}
"""

LAB_BODY = r"""<div id="lab">
 <div class="labrow">
  <span class="seg" id="l_kind"><button data-v="bending" class="on">bending coupon</button><button data-v="tension">tension coupon</button></span>
  <span class="seg" id="l_law"><button data-v="m7" class="on">M7</button><button data-v="c2">Cementitious2</button></span>
  <label class="lf">element <select id="l_element"></select></label>
  <label class="lf"><input type="checkbox" id="l_both" checked> curve of the other law</label>
  <details id="l_mat"><summary>Material and jobs</summary><div class="lpop">
  <div id="l_params" class="lparams"></div>
  <div class="labrow"><button id="l_run" class="go">Run job</button><button id="l_def" class="s">defaults</button><span id="l_state" class="note"></span></div>
  <table id="l_jobs"><thead><tr><th></th><th>law</th><th>element</th><th>f_t</th><th>m</th><th>G_F</th><th>c_ts</th><th>f_c</th><th>E_r</th><th>status</th><th>computed in</th><th>F max, bending</th><th>F max, tension</th><th>curve</th></tr></thead><tbody></tbody></table>
  </div></details>
  <span id="l_msg" class="note"></span>
 </div>
</div>
<div id="l_view">"""

LAB_CSS = r"""
#lab{padding:8px 16px;border-bottom:1px solid #e6e5e1;background:#fff;font-size:13px} .labrow{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin:4px 0} .lf{display:inline-flex;gap:5px;align-items:center}
.seg button{font:inherit;padding:3px 11px;border:1px solid #c9c8c3;background:#fff;cursor:pointer;margin-right:-1px} .seg button.on{background:#00549f;color:#fff;border-color:#00549f}
#lab{padding:2px 8px;flex:none} .labrow{flex-wrap:nowrap;margin:1px 0;font-size:12px;gap:8px} .seg button{padding:1px 8px;font-size:11px} #l_element{max-width:150px;font-size:11px} #l_msg{flex:1;min-width:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis} #l_mat{position:relative;white-space:nowrap} #l_mat summary{cursor:pointer}
.lpop{position:absolute;left:0;top:100%;z-index:20;width:min(1000px,88vw);max-height:78vh;overflow:auto;background:#fff;border:1px solid #c9c8c3;border-radius:4px;padding:8px 10px;box-shadow:0 4px 14px rgba(0,0,0,.18);white-space:normal} .lpop .labrow{flex-wrap:wrap}
body.compact #l_view{flex:1;min-height:0;display:flex;flex-direction:column} #l_view.busy{opacity:.35;pointer-events:none;transition:opacity .15s} .go{font:inherit;padding:4px 16px;background:#00549f;color:#fff;border:0;border-radius:3px;cursor:pointer} .lparams{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:3px 14px;margin:6px 0}
.lparams label{display:flex;justify-content:space-between;gap:8px;align-items:center} .lparams input{width:84px;font:inherit;text-align:right} #l_jobs{border-collapse:collapse;font-size:12px;margin-top:4px;width:100%} #l_jobs td,#l_jobs th{padding:2px 7px;border-bottom:1px solid #eeede9;text-align:right;white-space:nowrap} #l_jobs td:nth-child(2),#l_jobs td:nth-child(3),#l_jobs th:nth-child(2),#l_jobs th:nth-child(3){text-align:left} #l_jobs tr.sel{background:#eef3fa} #l_jobs tr{cursor:pointer} .note{color:#52514e} .bad{color:#c62828}
"""

LAB_JS = r"""
const L = {kind: "bending", law: "m7", element: "w12s9e", id: null, jobs: [], params: [], ticked: new Set(), loaded: null, last: 0, records: new Map()};
const $l = i => document.getElementById(i), COMM = window.parent.__fe_comm || window.__fe_comm;
const COLS = ["#ef6c00", "#2e7d32", "#7b1fa2", "#00838f", "#ad1457", "#5d4037"];
const hmsL = s => { if (s == null) return ""; s = Math.round(s); return `${Math.floor(s / 3600)}h${String(Math.floor(s % 3600 / 60)).padStart(2, "0")}m${String(s % 60).padStart(2, "0")}s`; };
async function api(path, body) {
  let timer; const late = new Promise((_, no) => { timer = setTimeout(() => no(new Error("no answer from the kernel in 60 s: is the notebook's kernel running and idle?")), 60000); });
  try { const r = await Promise.race([COMM({path, body: body || {}}), late]); if (r.status !== 200) throw new Error(r.statusText || "the kernel refused"); return r; } finally { clearTimeout(timer); }
}
async function unzip(b64) { const bin = Uint8Array.from(atob(b64), c => c.charCodeAt(0)); return new Response(new Blob([bin]).stream().pipeThrough(new DecompressionStream("gzip"))).text(); }
function values() { const q = {law: L.law, element: L.element}; for (const [k] of L.params) q[k] = +$l("p_" + k).value; return q; }
function setValues(p) { for (const [k] of L.params) if (k in p) $l("p_" + k).value = p[k]; }
function material(p) { const q = {}; for (const [k] of L.params) q[k] = p[k]; return JSON.stringify(q); }
function find(law, element, mat) { return L.jobs.find(j => j.params.law === law && j.params.element === element && material(j.params) === mat); }
function legend(j) { return `${j.params.law === "m7" ? "M7" : "Cementitious2"}, ${L.elements[j.params.element][0]}, f_t ${j.params.f_t}, G_F ${j.params.G_F}` + (j.params.m ? `, m ${j.params.m}` : ""); }
function others() {                                                 // the curves on the chart besides the one on show
  const cur = L.jobs.find(j => j.id === L.id); if (!cur) return []; const out = [], add = j => { const c = j.curves && j.curves[L.kind]; if (c && j.id !== L.id && !out.some(o => o.id === j.id)) out.push({id: j.id, name: legend(j), w: c.w, F: c.F, color: COLS[out.length % COLS.length]}); };
  if ($l("l_both").checked) { const o = find(cur.params.law === "m7" ? "c2" : "m7", cur.params.element, material(cur.params)); if (o) add(o); }
  for (const j of L.jobs) if (L.ticked.has(j.id)) add(j);
  return out;
}
function drawJobs() {
  $l("l_jobs").querySelector("tbody").innerHTML = L.jobs.map(j => { const s = j.status, p = j.params, c = j.curves || {}, mx = k => c[k] ? Math.max(...c[k].F).toFixed(0) + " N" : "";
    return `<tr data-id="${j.id}" class="${j.id === L.id ? "sel" : ""}"><td>${j.id === L.id ? "&#9654;" : ""}</td><td>${p.law === "m7" ? "M7" : "Cementitious2"}</td><td>${L.elements[p.element][0]}</td><td>${p.f_t}</td><td>${p.m}</td><td>${p.G_F}</td><td>${p.c_ts}</td><td>${p.f_c}</td><td>${p.E_r}</td><td class="${s.state === "failed" ? "bad" : ""}">${s.state === "done" ? "done" : s.state === "failed" ? "failed: " + (s.error || "") : s.percent.toFixed(0) + " %, " + s.stage}</td><td>${hmsL(s.seconds)}</td><td>${mx("bending")}</td><td>${mx("tension")}</td><td><input type="checkbox" data-c="${j.id}" ${L.ticked.has(j.id) ? "checked" : ""}></td></tr>`; }).join("");
  $l("l_jobs").querySelectorAll("tr[data-id]").forEach(tr => tr.onclick = e => { if (e.target.tagName === "INPUT") return; const j = L.jobs.find(q => q.id === tr.dataset.id); select(j); });
  $l("l_jobs").querySelectorAll("input[data-c]").forEach(b => b.onchange = () => { b.checked ? L.ticked.add(b.dataset.c) : L.ticked.delete(b.dataset.c); refreshCurves(); });
}
function refreshCurves() { const e = window.__explorer; if (e && e.R && e.R.meta.curve) { e.R.meta.curve.others = others(); e.nlPanel(); } }
function seg(id, v) { $l(id).querySelectorAll("button").forEach(b => b.classList.toggle("on", b.dataset.v === v)); }
async function select(j) { L.law = j.params.law; L.element = j.params.element; L.id = j.id; seg("l_law", L.law); $l("l_element").value = L.element; setValues(j.params); drawJobs(); await show(); }
async function show() {                                             // the record of the job on show and the coupon on show; the last click wins, the answer of an earlier one is dropped
  const me = ++L.last, j = L.jobs.find(q => q.id === L.id); $l("l_view").classList.remove("busy");
  if (!j) { $l("l_msg").textContent = "no job of this law and element with these parameters: Run job"; return; }
  if (j.status.state !== "done") { $l("l_msg").textContent = "the job is " + j.status.state; return; }
  const key = j.id + "|" + L.kind, done = () => { $l("l_msg").textContent = `${legend(j)}, ${L.kind} coupon, computed in ${hmsL(j.status.seconds)}`; };
  if (L.loaded === key) { refreshCurves(); done(); return; }
  $l("l_msg").textContent = `loading the ${L.kind} coupon ...`; $l("l_view").classList.add("busy");
  try {
    let text = L.records.get(key);                                  // a record is the same for good, the id of a job is the hash of its inputs: back on a coupon it needs no kernel
    if (!text) { const r = await api("/results", {id: j.id, kind: L.kind}); text = await unzip(r.gz); L.records.set(key, text); if (L.records.size > 8) L.records.delete(L.records.keys().next().value); }
    if (me !== L.last) return;
    await new Promise(go => setTimeout(go, 20));                    // the message on the screen before the mount holds the page
    if (me !== L.last) return;
    const R = JSON.parse(text); R.meta.curve.others = others(); $l("l_view").hidden = false; mountExplorer(R); L.loaded = key; $l("l_view").classList.remove("busy"); done();
  } catch (e) { if (me === L.last) { $l("l_view").classList.remove("busy"); $l("l_msg").textContent = e.message; } }
}
function changed() { L.id = (find(L.law, L.element, material(values())) || {}).id || null; L.loaded = L.loaded; drawJobs(); show(); }
async function poll() { try { const r = await api("/jobs"); L.jobs = r.json.jobs; drawJobs(); const j = L.jobs.find(q => q.id === L.wait); if (j && j.status.state === "done") { L.wait = null; $l("l_state").textContent = "job done"; L.id = j.id; show(); } else if (j && j.status.state === "failed") { L.wait = null; $l("l_state").innerHTML = '<span class="bad">the job failed: ' + (j.status.error || "") + "</span>"; } else if (j) { $l("l_state").textContent = `${j.status.percent.toFixed(0)} %, ${j.status.stage}`; } } catch (e) { $l("l_state").textContent = e.message; } }
(async () => {
  const r = await api("/jobs"); L.jobs = r.json.jobs; L.params = r.json.params; L.elements = r.json.elements;
  $l("l_params").innerHTML = L.params.map(([k, lab, unit, d]) => `<label>${lab} [${unit}]<input id="p_${k}" type="number" step="any" value="${d}"></label>`).join("");
  $l("l_element").innerHTML = Object.entries(L.elements).map(([k, v]) => `<option value="${k}">${v[0]}</option>`).join(""); $l("l_element").value = L.element;
  $l("l_kind").querySelectorAll("button").forEach(b => b.onclick = () => { L.kind = b.dataset.v; seg("l_kind", L.kind); show(); });
  $l("l_law").querySelectorAll("button").forEach(b => b.onclick = () => { L.law = b.dataset.v; seg("l_law", L.law); changed(); });
  $l("l_element").onchange = () => { L.element = $l("l_element").value; changed(); };
  $l("l_both").onchange = refreshCurves;
  $l("l_def").onclick = () => { for (const [k, , , d] of L.params) $l("p_" + k).value = d; changed(); };
  $l("l_run").onclick = async () => { const q = values(); const r2 = await api("/submit", q); L.wait = r2.json.id; L.id = r2.json.id; $l("l_state").textContent = "job " + L.wait; await poll(); };
  setInterval(() => { if (L.wait || L.jobs.some(j => j.status.state === "running" || j.status.state === "queued")) poll(); }, 4000);
  const j0 = find(L.law, L.element, material(values())) || L.jobs.find(j => j.status.state === "done");
  drawJobs(); if (j0) await select(j0); else $l("l_mat").open = true;
})().catch(e => { $l("l_msg").textContent = e.message; });
"""

PAGE = ("""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>The coupons</title>
<style>
body{font-family:Georgia,"Times New Roman",serif;margin:0;background:#fcfcfb;color:#0b0b0b;font-size:14px}
""" + EXPLORER_CSS + LAB_CSS + """</style></head><body>
""" + LAB_BODY + EXPLORER_BODY + """
</div>
<script>
""" + EXPLORER_JS + LAB_JS + """
</script></body></html>
""")


def page():
    return PAGE.replace("__CW__", json.dumps(COOLWARM))


def answer(path, body):
    """One request of the page -> what to send: a JSON answer, or a record as gzipped text."""
    if path == "/jobs":
        return dict(json=dict(jobs=cj.listing(), params=cj.PARAMS, elements=cj.ELEMENTS))
    if path == "/submit":
        return dict(json=dict(id=cj.submit(body)))
    if path == "/results":
        return dict(gz=base64.b64encode(gzip.compress(cj.results(body["id"], body["kind"]).encode("utf-8"), 6)).decode("ascii"))
    raise ValueError("unknown request %s" % path)


class CouponLab(anywidget.AnyWidget):
    """The page of the coupons, answered in this kernel."""
    _esm = _ESM
    page = traitlets.Unicode("").tag(sync=True)
    height = traitlets.Int(720).tag(sync=True)
    PART = 800_000

    def __init__(self, height=720, **kw):
        super().__init__(height=height, **kw)
        self.page = page()
        self.on_msg(self._handle)

    def _handle(self, widget, content, buffers):
        rid = content.get("id")
        try:
            a = answer(content.get("path", "/jobs"), content.get("body") or {})
            if "gz" in a:
                g = a["gz"]; n = max(1, -(-len(g) // self.PART))
                for k in range(n):
                    self.send(dict(id=rid, part=k, parts=n, data=g[k * self.PART:(k + 1) * self.PART]))
            else:
                self.send(dict(id=rid, status=200, json=a["json"]))
        except Exception as e:                                # the page shows the message
            self.send(dict(id=rid, status=500, statusText="%s: %s" % (type(e).__name__, e)))
