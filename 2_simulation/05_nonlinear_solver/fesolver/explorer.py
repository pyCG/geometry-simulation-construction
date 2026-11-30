"""Results explorer: one self-contained HTML page per results file.

Same idea as the assembly-finder explorer (01_Symmetric_Waterbomb/scripts) and the scan
section explorer (07_Scans): HTML, SVG and JavaScript only, no library, so
the page loads instantly, works offline and inside a notebook iframe.  The
page

* draws the deformed outer skin of the assembly in an orthographic SVG view
  (back-face culling, farthest-first painting), rotated with the mouse,
  zoomed with the wheel, panned with shift + drag, with the nodal field of the
  selected case coloured in the ``coolwarm`` map of PLOTTING_CONVENTIONS.md
  (signed fields centred on zero, magnitudes over their own range) and the
  facet edges drawn black, the undeformed outline grey;
* moves a cutting plane along x or along y with a slider and draws the
  section at that station, undeformed in black and deformed in the house red,
  the way the scan explorer draws analytical against scan;
* lists the scalars of the case (resultant, deflection, stiffness, cracking
  load estimate, reactions, residual), its supports and loads, the bolts of a
  bolted run (shank forces, stresses, bearing and head pressures) with the
  contact state of the interfaces, the modules, the interface pairs and a
  table of the variables; the bolts are drawn as shank cylinders with head
  discs, moved with the plates.

The URL hash presets the state, e.g. ``#case=1&field=sigma_1&k=50&cut=x&s=120``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

#: matplotlib coolwarm sampled at 64 points (PLOTTING_CONVENTIONS.md: one map for every mapped quantity)
COOLWARM = ['#3b4cc0', '#3f53c6', '#445acc', '#4961d2', '#4e68d8', '#536edd', '#5875e1', '#5d7ce6', '#6282ea',
            '#6788ee', '#6c8ff1', '#7295f4', '#779af7', '#7da0f9', '#82a6fb', '#88abfd', '#8fb1fe', '#94b6ff',
            '#9abbff', '#9fbfff', '#a5c3fe', '#aac7fd', '#afcafc', '#b5cdfa', '#bad0f8', '#bfd3f6', '#c4d5f3',
            '#c9d7f0', '#cdd9ec', '#d2dbe8', '#d6dce4', '#dadce0', '#dfdbd9', '#e3d9d3', '#e7d7ce', '#ead4c8',
            '#edd1c2', '#f0cdbb', '#f2cab5', '#f4c6af', '#f5c1a9', '#f6bda2', '#f7b89c', '#f7b396', '#f7ad90',
            '#f7a889', '#f6a283', '#f59c7d', '#f39475', '#f18d6f', '#ee8669', '#ec7f63', '#e9785d', '#e57058',
            '#e26952', '#de614d', '#d95847', '#d55042', '#d0473d', '#cb3e38', '#c53334', '#c0282f', '#ba162b',
            '#b40426']

EXPLORER_CSS = r"""
.xheader{padding:10px 16px;border-bottom:1px solid #e6e5e1;display:flex;flex-wrap:wrap;gap:10px 16px;align-items:flex-end}
.xheader h1{font-size:15px;margin:0 12px 4px 0;font-weight:normal;width:100%}
label.f{display:flex;flex-direction:column;font-size:11px;color:#52514e}
label.f>span{white-space:nowrap}
label.f select,label.f input[type=number]{font:inherit;font-size:13px;padding:2px 4px;border:1px solid #c9c8c3;border-radius:3px;background:#fff}
button{font:inherit;padding:4px 10px;border:1px solid #00549f;background:#fff;color:#00549f;border-radius:3px;cursor:pointer}
button:hover{background:#eef3fa} button.s{font-size:11px;padding:2px 7px} button.s.on{background:#00549f;color:#fff}
.xmain{display:grid;grid-template-columns:minmax(420px,1.4fr) minmax(320px,1fr);gap:12px;padding:12px 16px}
.panel{border:1px solid #e6e5e1;border-radius:4px;padding:8px 10px;background:#fff;margin-bottom:10px;overflow-x:auto}
h2{font-size:12px;margin:0 0 6px;color:#52514e;font-weight:normal;text-transform:uppercase;letter-spacing:.04em}
svg{width:100%;height:auto;display:block}
.v3wrap{display:grid;grid-template-columns:1fr 64px;gap:6px;align-items:stretch} .v3c{position:relative} #x_triad{position:absolute;left:6px;bottom:6px;width:80px;height:80px;pointer-events:none} .vbar{margin-bottom:4px}
.quad{display:grid;grid-template-columns:1fr 1fr;gap:8px 10px} .quad.three{grid-template-columns:1fr 1fr 1fr} table.cmp td,table.cmp th{text-align:right} table.cmp td:first-child,table.cmp th:first-child{text-align:left} .quad canvas{border:1px solid #eeede9;border-radius:3px;background:#fff;aspect-ratio:4/3;width:100%;height:auto;display:block}
.v3wrap canvas{border:1px solid #eeede9;border-radius:3px;background:#fff;aspect-ratio:4/3;width:100%;height:auto;display:block}
.quad .ql{font-size:11px;color:#52514e;display:flex;gap:6px;align-items:center;flex-wrap:wrap;margin-top:2px} .quad .ql svg{width:110px;height:8px;aspect-ratio:auto;border:1px solid #c9c8c3;border-radius:2px}
#v3{border:1px solid #eeede9;border-radius:3px;background:#fff;aspect-ratio:4/3}
#cbar{height:100%}
table{border-collapse:collapse;width:100%;font-size:12px}
th,td{padding:3px 5px;border-bottom:1px solid #e6e5e1;text-align:right;white-space:nowrap;vertical-align:top}
th{color:#52514e;font-weight:normal} td:first-child,th:first-child{text-align:left}
td.note{text-align:left;white-space:normal;color:#52514e;font-size:11px}
.sl{display:grid;grid-template-columns:110px 1fr 170px;gap:8px;align-items:center;font-size:12px;margin-top:6px}
input[type=range]{width:100%}
.note{font-size:11px;color:#52514e} .bad{color:#cc071e} .ok{color:#00549f}
.badge{display:inline-block;padding:1px 6px;border:1px solid #cc071e;color:#cc071e;border-radius:3px;font-size:11px;margin-left:8px}
.row{display:flex;flex-wrap:wrap;gap:6px 14px;align-items:center;font-size:12px;margin-top:4px}
.vars td{text-align:left;white-space:normal;font-size:11px;color:#52514e}
.vars td:first-child{white-space:nowrap;color:#0b0b0b}
@media(max-width:1000px){.xmain{grid-template-columns:1fr}}

body.compact{height:100vh;overflow:hidden;display:flex;flex-direction:column;font-size:12px}
body.compact .xheader{padding:3px 8px;gap:4px 10px;flex-wrap:nowrap;align-items:center;position:relative;flex:none}
body.compact .xheader h1{display:none}
body.compact .xheader label.f{flex-direction:row;gap:4px;align-items:center;min-width:0}
body.compact .xheader .row{margin:0;flex-wrap:nowrap;gap:2px 3px}
body.compact .xheader select{max-width:170px;font-size:11px;padding:1px 2px}
body.compact .xhead-go{margin-left:auto;white-space:nowrap}
#x_pop{position:absolute;right:6px;top:100%;z-index:9;background:#fff;border:1px solid #c9c8c3;border-radius:4px;padding:8px 10px;display:flex;flex-direction:column;align-items:flex-start;gap:7px;box-shadow:0 4px 14px rgba(0,0,0,.18);max-width:92vw}
#x_pop[hidden]{display:none} body.compact #x_pop .row{flex-wrap:wrap} body.compact #x_pop label.f>span:first-child{min-width:82px}
body.compact .xmain{flex:1;min-height:0;display:grid;grid-template-columns:repeat(22,minmax(0,1fr));grid-template-rows:minmax(0,1.25fr) minmax(0,1fr);gap:4px;padding:4px 6px}
body.compact .xmain>div{display:contents}
body.compact .c-more{display:none!important}
body.compact .panel{margin:0;padding:3px 6px;display:flex;flex-direction:column;min-height:0;min-width:0;overflow:hidden}
body.compact #x_crlab,body.compact #x_part{font-size:10px} body.compact #x_cmin{font-size:10px;padding:0 2px;width:46px!important}
body.compact .panel h2{text-transform:none;letter-spacing:0;font-size:11px;margin:0 0 2px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;flex:none}
body.compact .c-curve{grid-area:1/1/2/7} body.compact .c-case{grid-area:2/1/3/6;overflow:auto} body.compact .c-main{grid-area:1/7/2/15} body.compact .c-crack{grid-area:1/15/2/23} body.compact .c-sec{grid-area:2/18/3/23} body.compact .c-rov{grid-area:2/6/3/18;display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);grid-template-rows:auto minmax(0,1fr);gap:0 4px} body.compact .c-rov h2{grid-column:1/3}
body.compact .c-curve .row{margin:0;gap:2px 6px;flex:none;flex-wrap:nowrap} body.compact .c-curve .row>span:first-child{display:none} body.compact #x_nlstep{min-width:0!important} body.compact .c-curve .row{flex-wrap:wrap} body.compact #x_nlstep{flex:1 1 60%!important} body.compact #x_nlval{order:3;width:100%;font-size:10px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
body.compact #x_nlchart,body.compact #x_rovchart,body.compact #x_secchart{flex:1 1 0;min-height:0;height:0}
body.compact #x_secx{flex:1 1 auto;min-width:0}
body.compact #x_crchart,body.compact #x_stchart{flex:0 0 30%;min-height:0;height:30%}
body.compact .vbar{margin:0 0 2px;gap:2px 3px;flex:none} body.compact button.s{padding:1px 5px;font-size:10px}
body.compact .v3wrap{flex:1 1 0;min-height:0;grid-template-columns:minmax(0,1fr) 46px;grid-template-rows:minmax(0,1fr);gap:3px}
body.compact .c-rov .v3wrap{height:100%}
body.compact .c-rov #x_rovchart{height:100%}
body.compact .v3c{min-height:0;height:100%} body.compact .v3wrap canvas{position:absolute;inset:0;width:100%;height:100%;aspect-ratio:auto}
body.compact .v3wrap>svg{height:100%;min-height:0} body.compact #x_triad{width:54px;height:54px}
body.compact .c-case table{font-size:10.5px} body.compact #x_model th{white-space:nowrap} body.compact #x_model td{white-space:normal!important;text-align:left!important} body.compact .c-case th,body.compact .c-case td{padding:0 4px;line-height:1.3} body.compact .c-case th:nth-child(4),body.compact .c-case td:nth-child(4){display:none} body.compact #x_caseDesc{display:none}
"""

EXPLORER_BODY = r"""<div class="xheader">
 <h1 id="x_title">Waterbomb FE results explorer</h1>
 <label class="f"><span>load case</span><select id="x_case"></select></label>
 <label class="f"><span>field</span><span class="row"><select id="x_field"></select><button class="s" id="x_fux">u<sub>x</sub></button><button class="s" id="x_fuy">u<sub>y</sub></button><button class="s" id="x_fuz">u<sub>z</sub></button><button class="s" id="x_fu">|u|</button><button class="s" id="x_fs1">&sigma;<sub>1</sub></button><button class="s" id="x_fs3">&sigma;<sub>3</sub></button><button class="s" id="x_fvm">&sigma;<sub>vM</sub></button></span></label>
 <label class="f"><span>deformation &times; k</span><span class="row"><input id="x_k" type="range" min="-1" max="3" step="0.02" style="width:150px"><span id="x_kv"></span><button class="s" id="x_kauto">auto</button><button class="s" id="x_k1">&times;1</button></span></label>
 <label class="f"><span>iso</span><span class="row"><select id="x_bands"><option value="0">smooth</option><option value="8">8 bands</option><option value="12" selected>12 bands</option><option value="16">16 bands</option></select><label><input type="checkbox" id="x_iso" checked> iso-lines</label></span></label>
 <label class="f"><span>colour scale</span><span class="row"><select id="x_scale"><option value="1" selected>robust, 1 to 99 % of the nodes</option><option value="0.1">robust, 0.1 to 99.9 %</option><option value="0">full range</option><option value="m">manual</option></select><input id="x_smin" type="number" step="any" style="width:72px" disabled title="lower limit"><span>to</span><input id="x_smax" type="number" step="any" style="width:72px" disabled title="upper limit"><span class="note" id="x_snote"></span></span></label>
 <label class="f"><span>show</span><span class="row"><label><input type="checkbox" id="x_undef" checked> undeformed outline</label><label><input type="checkbox" id="x_edges" checked> facet edges</label><label><input type="checkbox" id="x_bc" checked> supports and loads</label><label><input type="checkbox" id="x_mesh" checked> mesh</label><label><input type="checkbox" id="x_bolts" checked> bolts</label></span></label>
 <span class="note" id="x_status"></span>
</div>
<div class="xmain">
 <div>
  <section class="panel" id="x_nlpanel" hidden>
   <h2 id="x_nltitle">Force against deflection</h2>
   <div class="row"><span>step</span><input id="x_nlstep" type="range" min="0" step="1" style="flex:1;min-width:220px"><span id="x_nlval" class="note"></span><button class="s" id="x_nlplay">play</button></div>
   <svg id="x_nlchart" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 260" style="width:100%;height:auto;cursor:pointer"></svg>
  </section>
  <section class="panel isomain">
   <h2 id="x_v3title">Deformed assembly</h2>
   <div class="row vbar"><button class="s" id="x_vCentre">centre</button><button class="s" id="x_vIso">iso</button><button class="s" id="x_vTop">xy top</button><button class="s" id="x_vBottom">xy bottom</button><button class="s" id="x_vFront">xz front</button><button class="s" id="x_vBack">xz back</button><button class="s" id="x_vSide">yz right</button><button class="s" id="x_vSideB">yz left</button><span class="row" id="x_part" hidden style="margin-left:6px;gap:2px"><button class="s" id="x_pc">concrete</button><button class="s" id="x_pk">composite</button></span></div>
   <div class="v3wrap" id="x_v3wrap"><div class="v3c"><canvas id="x_v3"></canvas><svg id="x_triad" xmlns="http://www.w3.org/2000/svg" viewBox="-40 -40 80 80"></svg></div><svg id="x_cbar" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 300" preserveAspectRatio="xMinYMid meet"></svg></div>
   <svg id="x_stchart" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 200" style="width:100%;height:auto;display:none"></svg>
  </section>
  <section class="panel" id="x_crpanel" hidden>
   <h2 id="x_crtitle">Cracks</h2>
   <div class="row vbar"><label id="x_crlab">wider than <input id="x_cmin" type="number" step="0.01" min="0" value="0.05" style="width:52px"> mm</label></div>
   <div class="v3wrap"><div class="v3c"><canvas id="x_cr3"></canvas></div><svg id="x_cbar3" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 300" preserveAspectRatio="xMinYMid meet"></svg></div>
   <svg id="x_crchart" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 200" style="width:100%;height:auto"></svg>
  </section>
  <section class="panel" id="x_secpanel" hidden>
   <h2 id="x_sectitle">Strain through the depth</h2>
   <div class="row vbar"><input id="x_secx" type="range" step="5"></div>
   <svg id="x_secchart" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 300" style="width:100%;height:auto"></svg>
  </section>
  <section class="panel" id="x_rovpanel" hidden>
   <h2 id="x_rovtitle">Reinforcement</h2>
   <div class="v3wrap"><div class="v3c"><canvas id="x_rv3"></canvas></div><svg id="x_cbar2" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 300" preserveAspectRatio="xMinYMid meet"></svg></div>
   <svg id="x_rovchart" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 240" style="width:100%;height:auto"></svg>
  </section>
  <section class="panel">
   <h2>Displacements u<sub>x</sub>, u<sub>y</sub>, u<sub>z</sub> and the total |u|</h2>
   <div class="row"><label><input type="checkbox" id="x_quad" checked> show the four fields side by side</label></div>
   <div class="quad" id="x_quadwrap">
    <div><canvas id="x_q0"></canvas><div class="ql" id="x_q0l"></div></div>
    <div><canvas id="x_q1"></canvas><div class="ql" id="x_q1l"></div></div>
    <div><canvas id="x_q2"></canvas><div class="ql" id="x_q2l"></div></div>
    <div><canvas id="x_q3"></canvas><div class="ql" id="x_q3l"></div></div>
   </div>
  </section>
  <section class="panel" id="x_cmpsec">
   <h2>Compare runs</h2>
   <div class="row">
    <label><input type="checkbox" id="x_cmpcommon" checked> common colour scale</label>
    <input type="file" id="x_cmpfiles" accept=".json" multiple title="results JSON files to compare"><button class="s" id="x_cmpclear">clear</button><span class="note" id="x_cmpnote"></span></div>
   <div class="quad three" id="x_cmpwrap">
    <div><canvas id="x_c0"></canvas><div class="ql" id="x_c0l"></div></div>
    <div><canvas id="x_c1"></canvas><div class="ql" id="x_c1l"></div></div>
    <div><canvas id="x_c2"></canvas><div class="ql" id="x_c2l"></div></div>
   </div>
   <table id="x_cmptab" class="cmp"><thead></thead><tbody></tbody></table>
  </section>
  <section class="panel">
   <h2>Section cut</h2>
   <div class="row"><label><input type="checkbox" id="x_cutOn"> cut</label>
    <label><input type="radio" name="x_ax" value="0" checked> plane x = s</label>
    <label><input type="radio" name="x_ax" value="1"> plane y = s</label>
: deformed section (&times; k), <span class="ok">blue</span> dashed in the 3D view: the cutting plane</span></div>
   <div class="sl"><span>station s [mm]</span><input id="x_s" type="range"><span id="x_sv"></span></div>
   <svg id="x_v2" xmlns="http://www.w3.org/2000/svg"></svg>
  </section>
 </div>
 <div>
  <section class="panel"><h2>Model and solver</h2><table id="x_model" class="kv"><tbody></tbody></table></section>
  <section class="panel"><h2>Case</h2><div id="x_caseDesc" class="note"></div><table id="x_scalars"><thead><tr><th>quantity</th><th>value</th><th>unit</th><th>meaning</th></tr></thead><tbody></tbody></table></section>
  <section class="panel"><h2>Load combination</h2>
   <div id="x_combo"></div><div class="row"><button class="s" id="x_comboApply">show the combination</button><span class="note" id="x_comboNote"></span></div></section>
  <section class="panel"><h2>Supports and loads</h2><div id="x_bcText" class="note"></div></section>
  <section class="panel" id="x_boltsec" hidden><h2>Bolts</h2><div id="x_boltText" class="note"></div><table id="x_bolts_t"><thead><tr><th>bolt</th><th>modules</th><th>N [kN]</th><th>V [kN]</th><th>M [kNmm]</th><th>&sigma;<sub>vM</sub> [MPa]</th><th>f<sub>yb</sub>/&sigma;<sub>vM</sub></th><th>p<sub>bear,max</sub> ref / new [MPa]</th><th>p<sub>head,max</sub> ref / new [MPa]</th><th>bearing nodes ref / new</th></tr></thead><tbody></tbody></table></section>
  <section class="panel" id="x_contsec" hidden><h2>Contact</h2><div id="x_contText" class="note"></div><table id="x_cont_t"><thead><tr><th>pair (i, f<sub>i</sub>, j, f<sub>j</sub>)</th><th>closed</th><th>open</th><th>p<sub>max</sub> [MPa]</th></tr></thead><tbody></tbody></table></section>
  <section class="panel"><h2>Assembly</h2><div id="x_asm" class="note"></div><table id="x_mods"><thead><tr><th>module</th><th>type</th><th>facets</th><th>volume [L]</th></tr></thead><tbody></tbody></table></section>
  <section class="panel"><h2>Material</h2><div id="x_mat" class="note"></div></section>
 </div>
</div>
"""

_EXPLORER_JS = r"""const CW = __CW__;
const CWF = CW.map(c => [parseInt(c.slice(1, 3), 16) / 255, parseInt(c.slice(3, 5), 16) / 255, parseInt(c.slice(5, 7), 16) / 255]);
function eig3(sig) {                                              // eigenvalues (ascending) of a symmetric 3x3 in Voigt order xx, yy, zz, xy, yz, zx
  const [a, b, c, d, e, f] = sig;
  const p1 = d * d + e * e + f * f;
  if (p1 < 1e-30) return [a, b, c].sort((x, y) => x - y);
  const q = (a + b + c) / 3, p2 = (a - q) ** 2 + (b - q) ** 2 + (c - q) ** 2 + 2 * p1, p = Math.sqrt(p2 / 6);
  const B = [(a - q) / p, d / p, f / p, d / p, (b - q) / p, e / p, f / p, e / p, (c - q) / p];
  const detB = B[0] * (B[4] * B[8] - B[5] * B[7]) - B[1] * (B[3] * B[8] - B[5] * B[6]) + B[2] * (B[3] * B[7] - B[4] * B[6]);
  const r = Math.max(-1, Math.min(1, detB / 2)), phi = Math.acos(r) / 3;
  const l1 = q + 2 * p * Math.cos(phi), l3 = q + 2 * p * Math.cos(phi + 2 * Math.PI / 3), l2 = 3 * q - l1 - l3;
  return [l3, l2, l1];
}
const FIELD = (values, unit, signed, label) => ({values, unit, signed, label});
function displacementFields(u) {                                  // the four displacement fields of a case from u alone
  return {u_x: FIELD(u.map(v => v[0]), "mm", true, "displacement u_x"), u_y: FIELD(u.map(v => v[1]), "mm", true, "displacement u_y"), u_z: FIELD(u.map(v => v[2]), "mm", true, "displacement u_z"),
    "|u|": FIELD(u.map(v => Math.hypot(v[0], v[1], v[2])), "mm", false, "total displacement |u|")};
}
function fieldsFromTensors(u, sig, eps) {                        // the nine nodal fields of a case from u and the two tensors (as results.fields_from in Python)
  const N = u.length, s1 = new Array(N), s3 = new Array(N), vm = new Array(N), e1 = new Array(N), e3 = new Array(N);
  for (let n = 0; n < N; n++) { const ev = eig3(sig[n]); s1[n] = ev[2]; s3[n] = ev[0]; const [a, b, c, d, e, f] = sig[n];
    vm[n] = Math.sqrt(0.5 * ((a - b) ** 2 + (b - c) ** 2 + (c - a) ** 2) + 3 * (d * d + e * e + f * f));
    const g = eps[n], ee = eig3([g[0], g[1], g[2], 0.5 * g[3], 0.5 * g[4], 0.5 * g[5]]); e1[n] = 1000 * ee[2]; e3[n] = 1000 * ee[0]; }
  return Object.assign(displacementFields(u), {
    sigma_1: FIELD(s1, "MPa", true, "largest principal stress σ₁"), sigma_3: FIELD(s3, "MPa", true, "smallest principal stress σ₃"), sigma_vM: FIELD(vm, "MPa", false, "von Mises stress σᵥᴹ"),
    eps_1: FIELD(e1, "‰", true, "largest principal strain ε₁"), eps_3: FIELD(e3, "‰", true, "smallest principal strain ε₃")});
}
function caseFields(c) {                                          // every case gets its fields: stored ones, derived from the tensors, or the displacements alone
  const hasT = c.tensors && c.tensors.sig && c.tensors.eps && c.tensors.sig.length === c.u.length && c.tensors.eps.length === c.u.length;
  if (c.fields && typeof c.fields === "object" && Object.keys(c.fields).length) { if (hasT && !("sigma_1" in c.fields)) Object.assign(c.fields, fieldsFromTensors(c.u, c.tensors.sig, c.tensors.eps)); if (!("u_x" in c.fields)) c.fields = Object.assign(displacementFields(c.u), c.fields); return; }
  c.fields = hasT ? fieldsFromTensors(c.u, c.tensors.sig, c.tensors.eps) : displacementFields(c.u);
  if (!hasT) c.noStress = true;                                  // the record carries neither stress fields nor tensors (older run): displacements only
}
window.__compare = window.__compare || {records: [], labels: []};   // the records under comparison, kept across re-mounts of the explorer
function mountExplorer(R, prefix = "x_") {
window.__unmount = window.__unmount || {}; if (window.__unmount[prefix]) window.__unmount[prefix]();   // the mount before: its observers would draw its scene on the same canvas
for (const c of R.cases) caseFields(c);                                                                   // records store u and the tensors, the fields derive from them
const $ = id => document.getElementById(prefix + id);

window.onerror = (msg) => { const el = $("status"); if (el) el.innerHTML = '<span class="bad">JS error: ' + msg + "</span>"; };
const X = R.nodes, TR = R.tris, ED = R.edges, N = X.length;
const EDGE = new Set(ED.map(([a, b]) => a < b ? a + "|" + b : b + "|" + a));   // facet polygon edges
const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
for (const p of X) for (let k = 0; k < 3; k++) { if (p[k] < lo[k]) lo[k] = p[k]; if (p[k] > hi[k]) hi[k] = p[k]; }
const diag = Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
const centre = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])];
const cmap = t => CW[Math.max(0, Math.min(63, Math.round(t * 63)))];
const cmapF = t => CWF[Math.max(0, Math.min(63, Math.round(t * 63)))];
const st = {c: 0, f: R.meta && R.meta.curve ? "w_cr" : null, k: 1, cut: false, ax: 0, s: 0.5 * (lo[0] + hi[0]), undef: true, edges: true, bc: true, mesh: true, bolts: true, rov: true, bands: 12, iso: true, clip: 1, range: null, kAuto: true, cmin: 0.05, sec: 0};   // clip: percent cut at each end of the colour scale (0 = full range, "m" = manual range); kAuto: the deformation factor follows the case
const view = {az: -35, el: 30, zoom: 1, pan: [0, 0], box: null};

// ---- state from the URL hash ------------------------------------------------------
(() => {
  if (R.meta && R.meta.open) { const o = R.meta.open; st.c = o.step; view.az = o.az; view.el = o.el; st.f = o.field || st.f; st.k = o.k || st.k; st.kAuto = false; }   // where the page of a coupon opens, unless the hash says otherwise
  const h = new URLSearchParams(location.hash.replace(/^#/, ""));
  if (h.has("case")) st.c = Math.max(0, Math.min(R.cases.length - 1, +h.get("case")));
  if (h.has("field")) st.f = h.get("field");
  if (h.has("k")) st.k = +h.get("k");
  if (h.has("cut")) { st.cut = true; st.ax = h.get("cut") === "y" ? 1 : 0; st.s = 0.5 * (lo[st.ax] + hi[st.ax]); }
  if (h.has("s")) st.s = +h.get("s");
  if (h.has("az")) view.az = +h.get("az"); if (h.has("el")) view.el = +h.get("el");
})();

// ---- helpers --------------------------------------------------------------------------
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const fmt = v => !isFinite(v) ? "&ndash;" : Math.abs(v) >= 1000 ? v.toFixed(0) : (+v.toPrecision(4)).toString();
function curCase() { return R.cases[st.c]; }
function curField() { const C = curCase(); if (!(st.f in C.fields)) st.f = Object.keys(C.fields)[0]; return C.fields[st.f]; }
function deformed() { const u = curCase().u, k = st.k; return X.map((p, i) => [p[0] + k * u[i][0], p[1] + k * u[i][1], p[2] + k * u[i][2]]); }
function percentiles(F, clip) {                                   // the clip-th and (100 - clip)-th percentile of a field, cached on the field
  F._pc = F._pc || {}; if (F._pc[clip]) return F._pc[clip];
  const a = Float64Array.from(F.values).sort(), n = a.length, at = q => a[Math.max(0, Math.min(n - 1, Math.round(q / 100 * (n - 1))))];
  return F._pc[clip] = [at(clip), at(100 - clip)];
}
function scale(vals, signed, F, own) {                                // colour scale of a field: TwoSlopeNorm for signed fields (white at zero), clipped at the
  let fmn = Infinity, fmx = -Infinity; for (const v of vals) { if (v < fmn) fmn = v; if (v > fmx) fmx = v; }   // percentiles of st.clip or set by hand
  let mn = fmn, mx = fmx;
  if (!own && st.clip === "m" && st.range) { mn = Math.min(...st.range); mx = Math.max(...st.range); }
  else if (st.clip > 0 && F) { [mn, mx] = percentiles(F, +st.clip); }
  const clipped = mn > fmn || mx < fmx;
  if (signed) { const a = Math.min(mn, 0), b = Math.max(mx, 0);
    return {mn: a, mx: b, fmn, fmx, clipped, signed, t: v => Math.max(0, Math.min(1, v < 0 ? (a < 0 ? 0.5 * (1 - v / a) : 0.5) : (b > 0 ? 0.5 + 0.5 * v / b : 0.5)))}; }
  const span = (mx - mn) || 1; return {mn, mx, fmn, fmx, clipped, signed, t: v => Math.max(0, Math.min(1, (v - mn) / span))};
}
function basis(az, el) {                                         // orthographic camera basis of the view: right, up, view direction (into the screen)
  const ca = Math.cos(az), sa = Math.sin(az), ce = Math.cos(el), se = Math.sin(el);
  return {right: [ca, -sa, 0], up: [se * sa, se * ca, ce], dir: [ce * sa, ce * ca, -se]};
}
const bandT = t => { const n = st.bands; return (Math.min(n - 1, Math.floor(t * n)) + 0.5) / n; };   // band centre of a scale value

// ---- WebGL viewers (three.js): the large view and the four small ones ------------------------------------------
const BLUE = 0x00549f, RED = 0xcc071e, DARKRED = 0x7a0010;
if (R.meta && R.meta.coupon && !document.getElementById("x_pop")) {   // a coupon on one screen with no scrolling: the curve and the case, the 3D view, the reinforcement; the rest behind two buttons
  document.body.classList.add("compact");
  $("nlpanel").classList.add("c-curve"); $("v3wrap").closest("section").classList.add("c-main"); $("crpanel").classList.add("c-crack"); $("secpanel").classList.add("c-sec"); $("rovpanel").classList.add("c-rov"); $("scalars").closest("section").classList.add("c-case");
  { const ms = $("model").closest("section"), cs = $("scalars").closest("section"), h = document.createElement("h2");   // the side table of the model and the solver goes under the case, which scrolls
    const box = document.createElement("div"); box.style.cssText = "flex:none;height:9.5em;overflow:auto;border-top:1px solid #dde2e8;margin-top:4px";
    h.textContent = "Model and solver"; box.append(h, $("model")); cs.append(box); ms.remove(); }
  document.querySelectorAll(".xmain section:not(.c-curve):not(.c-main):not(.c-crack):not(.c-sec):not(.c-rov):not(.c-case)").forEach(s => s.classList.add("c-more"));
  const head = document.querySelector(".xheader"), pop = document.createElement("div"), keep = [$("case").closest("label.f"), $("field").closest("label.f")]; pop.id = "x_pop"; pop.hidden = true;
  head.querySelectorAll(":scope > label.f").forEach(l => { if (!keep.includes(l)) pop.appendChild(l); }); pop.appendChild($("status"));
  const go = document.createElement("span"); go.className = "xhead-go row"; go.innerHTML = '<button class="s" id="x_more">options</button> <button class="s" id="x_full">all panels</button>'; head.append(go, pop);
  document.getElementById("x_more").onclick = () => { pop.hidden = !pop.hidden; };
  document.getElementById("x_full").onclick = e => { const c = document.body.classList.toggle("compact"); e.target.textContent = c ? "all panels" : "one screen"; if (window.__explorer) window.__explorer.nlPanel(); };
}
function gl() {                                                  // the one renderer of a page, its views copy the picture onto their own 2D canvases: a browser holds 16 WebGL contexts per page, past that it drops the oldest
  if (!window.__gl) {
    const r = window.__gl = new THREE.WebGLRenderer({antialias: true, alpha: false, preserveDrawingBuffer: true});
    r.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2)); r.setClearColor(0xffffff, 1);
    r.domElement.addEventListener("webglcontextlost", () => { const el = $("status"); if (el) el.innerHTML = '<span class="bad">the browser dropped the 3D views, too many views are open: run the cell again</span>'; });
  }
  return window.__gl;
}
function makeViewer(canvas, interactive) {
  const scene = new THREE.Scene(), camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.01, 100);
  const V = {canvas, scene, camera, box: null, objects: []};
  V.clear = () => { for (const o of V.objects) { scene.remove(o); if (o.geometry) o.geometry.dispose(); if (o.material) o.material.dispose(); } V.objects = []; };
  V.add = o => { scene.add(o); V.objects.push(o); return o; };
  V.size = () => { const pr = gl().getPixelRatio(), w = canvas.clientWidth || 600, h = canvas.clientHeight || Math.round(0.75 * w), Wd = Math.round(w * pr), Hd = Math.round(h * pr); if (canvas.width !== Wd || canvas.height !== Hd) { canvas.width = Wd; canvas.height = Hd; } return [w, h]; };
  V.frame = (box, zoom, pan) => {                                // box = [x0, x1, y0, y1] in screen units around the centre, zoom and pan as in the SVG view
    const [w, h] = V.size(), A = w / h, bw = (box[1] - box[0]) / zoom, bh = (box[3] - box[2]) / zoom;
    const cx = 0.5 * (box[0] + box[1]) + pan[0], cy = 0.5 * (box[2] + box[3]) + pan[1];
    const fw = bw / bh > A ? bw : bh * A, fh = fw / A;
    const B = basis(view.az * Math.PI / 180, view.el * Math.PI / 180), D = 4 * diag;
    camera.left = cx - fw / 2; camera.right = cx + fw / 2; camera.top = cy + fh / 2; camera.bottom = cy - fh / 2; camera.near = 0.01; camera.far = 2 * D + 2 * diag;
    camera.up.set(...B.up); camera.position.set(centre[0] - D * B.dir[0], centre[1] - D * B.dir[1], centre[2] - D * B.dir[2]); camera.lookAt(centre[0], centre[1], centre[2]);
    camera.updateProjectionMatrix(); V.frameW = fw; V.frameH = fh;
  };
  V.render = () => { const r = gl(), pr = r.getPixelRatio(), c = r.domElement, [w, h] = V.size();
    if (c.width < canvas.width || c.height < canvas.height) r.setSize(Math.max(c.width / pr, w), Math.max(c.height / pr, h), false);
    r.setViewport(0, 0, w, h); r.render(scene, camera);
    canvas.getContext("2d").drawImage(c, 0, c.height - canvas.height, canvas.width, canvas.height, 0, 0, canvas.width, canvas.height); };
  if (interactive) { canvas.style.cursor = "grab"; canvas.style.touchAction = "none"; }
  return V;
}
const main = makeViewer($("v3"), true);
const rvv = R.meta && R.meta.rovings ? makeViewer($("rv3"), true) : null;   // the rovings in a view of their own, the camera of the large view
const crv = R.meta && R.meta.cracks ? makeViewer($("cr3"), true) : null;   // the cracks in a view of their own, the same camera
const quads = [0, 1, 2, 3].map(i => $("q" + i) ? makeViewer($("q" + i), false) : null);
if (R.meta && R.meta.coupon && $("quad") && !$("quad").dataset.seen) { $("quad").checked = false; $("quad").dataset.seen = "1"; }   // the four small views only when asked for on a coupon

function screenBox(Xd) {                                         // bounds of the deformed skin in the screen plane, relative to the centre, 6 % margin
  const B = basis(view.az * Math.PI / 180, view.el * Math.PI / 180);
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const p of Xd) { const q = sub(p, centre), x = dot(q, B.right), y = dot(q, B.up); if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
  const m = 0.06 * Math.max(x1 - x0, y1 - y0); return [x0 - m, x1 + m, y0 - m, y1 + m];
}
const CMAP_TEX = (() => { const data = new Uint8Array(64 * 4); CWF.forEach((c, i) => { data[4 * i] = Math.round(255 * c[0]); data[4 * i + 1] = Math.round(255 * c[1]); data[4 * i + 2] = Math.round(255 * c[2]); data[4 * i + 3] = 255; });
  const tex = new THREE.DataTexture(data, 64, 1, THREE.RGBAFormat); tex.magFilter = tex.minFilter = THREE.LinearFilter; tex.needsUpdate = true; return tex; })();
const FIELD_SHADER = {                                             // the scalar t in 0..1 per vertex, interpolated over the face; bands and iso-lines cut per fragment
  vertexShader: `attribute float t; varying float vT; void main() { vT = t; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
  fragmentShader: `uniform sampler2D cmap; uniform float nBands; uniform float iso; varying float vT;
    void main() { float t = clamp(vT, 0.0, 1.0); float tb = t;
      if (nBands > 0.5) { tb = (min(nBands - 1.0, floor(t * nBands)) + 0.5) / nBands; }
      vec3 col = texture2D(cmap, vec2(tb, 0.5)).rgb;
      if (nBands > 0.5 && iso > 0.5) { float b = t * nBands; float f = min(fract(b), 1.0 - fract(b)); float w = fwidth(b); float line = 1.0 - smoothstep(0.0, 1.2 * w, f);
        if (b > 0.5 && b < nBands - 0.5) col = mix(col, vec3(0.1), 0.85 * line); }
      gl_FragColor = vec4(col, 1.0); }`,
};
function fieldMaterial() { return new THREE.ShaderMaterial({uniforms: {cmap: {value: CMAP_TEX}, nBands: {value: st.bands}, iso: {value: st.iso ? 1 : 0}}, vertexShader: FIELD_SHADER.vertexShader, fragmentShader: FIELD_SHADER.fragmentShader,
  side: THREE.FrontSide, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1}); }
function triangleMesh(Xd, F, sc, V, tris = TR) {                // the skin: one scalar per vertex, interpolated over the face, coloured per fragment
  const pos = new Float32Array(tris.length * 9), tt = new Float32Array(tris.length * 3);
  for (let t = 0; t < tris.length; t++) { const tri = tris[t]; let o = 9 * t;
    for (let k = 0; k < 3; k++) { const i = tri[k]; pos[o] = Xd[i][0]; pos[o + 1] = Xd[i][1]; pos[o + 2] = Xd[i][2]; o += 3; tt[3 * t + k] = sc.t(F.values[i]); } }
  const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.BufferAttribute(pos, 3)); g.setAttribute("t", new THREE.BufferAttribute(tt, 1));
  return V.add(new THREE.Mesh(g, fieldMaterial()));
}
function segments(V, pts, color, opt = {}) {                    // LineSegments from a list of 3D points (pairs) or a flat Float32Array
  if (!pts.length) return null;
  const arr = pts instanceof Float32Array ? pts : Float32Array.from(pts.flat());
  const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.BufferAttribute(arr, 3));
  const m = opt.dashed ? new THREE.LineDashedMaterial({color, dashSize: 0.012 * diag, gapSize: 0.008 * diag, transparent: true, opacity: opt.opacity ?? 1, depthTest: opt.depthTest ?? true})
                       : new THREE.LineBasicMaterial({color, transparent: opt.opacity !== undefined, opacity: opt.opacity ?? 1, depthTest: opt.depthTest ?? true});
  const ls = new THREE.LineSegments(g, m);
  if (opt.dashed) ls.computeLineDistances();                      // dash pattern needs the cumulative lengths, computed on the line object
  return V.add(ls);
}
function pairPositions(pairs, P) {                               // Float32Array of the end points of index pairs in the point set P
  const a = new Float32Array(6 * pairs.length); let o = 0;
  for (const [i, j] of pairs) { const p = P[i], q = P[j]; a[o] = p[0]; a[o + 1] = p[1]; a[o + 2] = p[2]; a[o + 3] = q[0]; a[o + 4] = q[1]; a[o + 5] = q[2]; o += 6; }
  return a;
}
function meshKind(meta) {                                           // the mesh of a record: "swept Hex20R (2x2x2), 2 layers", "swept Hex27 (3x3x3), 2 layers", or "Gmsh TET10"
  const m = (meta && meta.mesh) || {};
  if (m.element === "HEX27") { const n = m.n_gauss || 3; return `swept Hex27 (${n}x${n}x${n}), ${m.layers || 2} layers`; }
  if (m.element !== "HEX20") return "Gmsh TET10";
  const n = m.n_gauss || 2; return `swept Hex20${n === 2 ? "R" : ""} (${n}x${n}x${n}), ${m.layers || 2} layers`; }
const TRI_EDGES = (R.mesh_edges && R.mesh_edges.length) ? R.mesh_edges : (() => {   // the element edges of the mesh as it is; older records: the skin triangle edges
  const seen = new Set(), out = []; for (const [a, b, c] of TR) for (const [i, j] of [[a, b], [b, c], [c, a]]) { const k = i < j ? i + "|" + j : j + "|" + i; if (!seen.has(k)) { seen.add(k); out.push([i, j]); } } return out; })();
function isoSegments(Xd, F, sc) {                                 // marching triangles at the band limits, in 3D
  const n = st.bands, levels = [];
  for (let i = 1; i < n; i++) { const t = i / n; levels.push(sc.signed ? (t < 0.5 ? Math.min(sc.mn, 0) * (1 - 2 * t) : Math.max(sc.mx, 0) * (2 * t - 1)) : sc.mn + t * (sc.mx - sc.mn)); }
  const pts = [];
  for (const [a, b, c] of TR) { const v = [F.values[a], F.values[b], F.values[c]], q = [Xd[a], Xd[b], Xd[c]];
    for (const L of levels) { const hit = [];
      for (let e = 0; e < 3; e++) { const i = e, j = (e + 1) % 3; if ((v[i] - L) * (v[j] - L) < 0) { const w = (L - v[i]) / (v[j] - v[i]); hit.push([q[i][0] + w * (q[j][0] - q[i][0]), q[i][1] + w * (q[j][1] - q[i][1]), q[i][2] + w * (q[j][2] - q[i][2])]); } }
      if (hit.length === 2) pts.push(hit[0], hit[1]); } }
  return pts;
}
const facetTris = (() => { const map = new Map(); R.tri_module.forEach((m, t) => { const k = m + "|" + R.tri_facet[t]; if (!map.has(k)) map.set(k, []); map.get(k).push(t); }); return map; })();
function arrow(V, tip, dir, len, color) {                       // an arrow ending at ``tip`` along the unit direction ``dir``: a thin shaft and a slender head
  const d = new THREE.Vector3(...dir).normalize(), start = new THREE.Vector3(...tip).addScaledVector(d, -len);
  const h = new THREE.ArrowHelper(d, start, len, color, 0.28 * len, 0.09 * len);
  h.line.material.depthTest = true; h.cone.material.depthTest = true;
  return V.add(h);
}
function cylinder(V, a, b, radius, color, opt = {}) {           // a cylinder from a to b (supported edges, cone shafts)
  const A = new THREE.Vector3(...a), B = new THREE.Vector3(...b), L = A.distanceTo(B); if (L <= 0) return null;
  const g = new THREE.CylinderGeometry(radius, radius, L, 10), m = new THREE.MeshBasicMaterial({color, transparent: opt.opacity !== undefined, opacity: opt.opacity ?? 1, depthTest: opt.depthTest ?? true});
  const mesh = new THREE.Mesh(g, m); mesh.position.copy(A).add(B).multiplyScalar(0.5); mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), B.clone().sub(A).normalize());
  return V.add(mesh);
}
function cone(V, tip, dir, len, radius, color) {                 // a cone pointing at ``tip`` along ``dir`` (constraint glyph)
  const d = new THREE.Vector3(...dir).normalize(), g = new THREE.ConeGeometry(radius, len, 12), m = new THREE.MeshBasicMaterial({color});
  const mesh = new THREE.Mesh(g, m); mesh.position.set(...tip).addScaledVector(d, -0.5 * len); mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d);
  return V.add(mesh);
}
function bcObjects(C, Xd) {                                      // supports (blue overlays, edges, cones) and loads (red arrows) on the deformed skin
  const a = 0.07 * diag;
  for (const sp of C.supports || []) {
    if (!sp.edge) {                                                // the supported facet: blue overlay, faint through the model
      const pts = [];
      for (const t of facetTris.get(sp.module + "|" + sp.facet) || []) for (const i of TR[t]) pts.push(Xd[i]);
      if (pts.length) for (const [opacity, depthTest] of [[0.55, true], [0.12, false]]) {
        const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.Float32BufferAttribute(pts.flat(), 3));
        main.add(new THREE.Mesh(g, new THREE.MeshBasicMaterial({color: BLUE, transparent: true, opacity, depthTest, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1}))); }
    }
    for (const ed of sp.edge_points || []) cylinder(main, ed[0], ed[1], 0.004 * diag, BLUE);          // a supported edge (undeformed line)
    const n = sp.normal || [0, 0, 1], L = 0.55 * a, DIR = {x: [1, 0, 0], y: [0, 1, 0], z: [0, 0, 1], n};
    let pts = [];
    if (sp.corners && sp.corners.length) { pts = sp.corners.slice(); pts.push([0, 1, 2].map(k => sp.corners.reduce((t, p) => t + p[k], 0) / sp.corners.length)); }
    else if (sp.edge_points && sp.edge_points.length) { const [A, B] = sp.edge_points[0]; pts = [A, B, A.map((v, k) => 0.5 * (v + B[k]))]; }
    for (const d0 of sp.directions || ["x", "y", "n"]) { const d = typeof d0 === "string" ? DIR[d0] : d0; if (!d) continue;
      const sg = dot(d, n) >= 0 ? 1 : -1, dir = d.map(v => -sg * v);                                      // the cone sits on the outer side and points at the point
      for (const p of pts) { cone(main, p, dir, 0.45 * L, 0.14 * L, BLUE); cylinder(main, p.map((v, k) => v + sg * L * d[k]), p.map((v, k) => v + sg * 0.45 * L * d[k]), 0.0015 * diag, BLUE); } }   // slender cone, thin shaft
  }
  for (const Ld of C.loads || []) {
    const color = Ld.type === "displacement" ? DARKRED : RED;
    for (const [m, fi] of Ld.facets || []) { const ts = facetTris.get(m + "|" + fi) || []; if (!ts.length) continue;
      let c = [0, 0, 0], n = [0, 0, 0], cnt = 0;
      for (const t of ts) { const [i, j, k] = TR[t]; for (const v of [i, j, k]) { c[0] += Xd[v][0]; c[1] += Xd[v][1]; c[2] += Xd[v][2]; cnt++; }
        const nn = cross(sub(Xd[j], Xd[i]), sub(Xd[k], Xd[i])); n[0] += nn[0]; n[1] += nn[1]; n[2] += nn[2]; }
      c = c.map(v => v / cnt); const nl = Math.hypot(...n) || 1; n = n.map(v => v / nl);
      const d = Ld.type === "plan_load" ? [0, 0, -1] : Ld.type === "pressure" ? n.map(v => -v) : Ld.type === "displacement" ? (Ld.u || [0, 0, -1]) : (Ld.p || [0, 0, -1]);
      let area = 0; for (const t of ts) { const [i, j, k] = TR[t]; area += 0.5 * Math.hypot(...cross(sub(Xd[j], Xd[i]), sub(Xd[k], Xd[i]))); }
      arrow(main, c, d, Math.min(a, 0.9 * Math.sqrt(area)), color); }                              // one arrow per facet, no longer than the facet is wide
    for (const ed of Ld.edge_points || []) { let q = Ld.type === "displacement" ? (Ld.u || [0, 0, -1]) : (Ld.q || [0, 0, -1]); q = Array.isArray(q) ? q : [0, 0, -q];
      cylinder(main, ed[0], ed[1], 0.003 * diag, color);
      const Le = Math.hypot(...sub(ed[1], ed[0])), len = Math.min(a, 0.6 * Le);
      for (const f of [0.2, 0.5, 0.8]) arrow(main, ed[0].map((v, k) => v + f * (ed[1][k] - v)), q, len, color); }
  }
}

function boltObjects(C, Xd) {                                    // the bolts: shank cylinder through both plates, a head disc at each exit, moved with the nearest skin nodes
  const GREY = 0x555555, HEAD = 0x333333;
  for (const bt of R.bolts || []) {
    const near = p => { let best = -1, bd = Infinity; for (let i = 0; i < N; i++) { const d = Math.hypot(X[i][0] - p[0], X[i][1] - p[1], X[i][2] - p[2]); if (d < bd) { bd = d; best = i; } } return best; };
    const move = (p, i) => [p[0] + Xd[i][0] - X[i][0], p[1] + Xd[i][1] - X[i][1], p[2] + Xd[i][2] - X[i][2]];
    const ia = near(bt.exit_ref), ib = near(bt.exit_new), a = move(bt.exit_ref, ia), b = move(bt.exit_new, ib), u = bt.u, h = bt.h_head || 0.6 * bt.r_head;
    cylinder(main, a, b, bt.r_b, GREY);
    cylinder(main, a, a.map((v, k) => v - h * u[k]), bt.r_head, HEAD);
    cylinder(main, b, b.map((v, k) => v + h * u[k]), bt.r_head, HEAD);
  }
}

const rovT = (s, fru) => 0.5 + 0.5 * (0.1 + 0.9 * Math.max(0, Math.min(1, s / fru)));   // the red side of the map from zero to f_ru, starting off white to stay visible on the page
function rovingObjects(V) {                                      // the pieces of the rovings as cylinders of their area, coloured by their stress, black when broken
  const Rv = R.meta && R.meta.rovings; if (!Rv) return;
  const du = Rv.du[st.c], sg = Rv.sig[st.c], br = Rv.broken[st.c], k = st.k;
  const mesh = new THREE.InstancedMesh(new THREE.CylinderGeometry(1, 1, 1, 8), new THREE.MeshBasicMaterial({color: 0xffffff}), Rv.x0.length);
  const M = new THREE.Matrix4(), q = new THREE.Quaternion(), Y = new THREE.Vector3(0, 1, 0), a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Color();
  Rv.x0.forEach((p, i) => { const d = du[i]; a.set(p[0] + k * d[0], p[1] + k * d[1], p[2] + k * d[2]); b.set(p[3] + k * d[3], p[4] + k * d[4], p[5] + k * d[5]);
    q.setFromUnitVectors(Y, b.clone().sub(a).normalize()); M.compose(a.clone().add(b).multiplyScalar(0.5), q, new THREE.Vector3(Rv.r[i], a.distanceTo(b), Rv.r[i]));
    mesh.setMatrixAt(i, M); mesh.setColorAt(i, br[i] ? c.set(0x000000) : c.set(CW[Math.round(63 * rovT(sg[i], Rv.f_ru))])); });
  mesh.frustumCulled = false; V.add(mesh);
}
function drawRovings(Xd) {                                       // the view of the reinforcement, with the outline of the concrete for orientation
  if (!rvv) return;
  rvv.clear(); rovingObjects(rvv); segments(rvv, pairPositions(ED, Xd), 0x8899aa, {opacity: 0.7});
  rvv.frame(view.box, view.zoom, view.pan); rvv.render();
}
function drawRovBar() {                                          // the scale of the rovings
  const Rv = R.meta && R.meta.rovings; if (!Rv) return;
  const stops = [0, 0.25, 0.5, 0.75, 1].map(f => `<stop offset="${100 * f}%" stop-color="${CW[Math.round(63 * rovT(f, 1))]}"/>`).join(""), y = t => 280 - 260 * t;
  const lab = (v, t) => `<text x="22" y="${y(t) + 3}" font-size="9" font-family="Georgia,serif">${fmt(v)}</text><line x1="14" x2="18" y1="${y(t)}" y2="${y(t)}" stroke="#000" stroke-width="0.6"/>`;
  $("cbar2").innerHTML = `<defs><linearGradient id="x_g2" x1="0" y1="1" x2="0" y2="0">${stops}</linearGradient></defs><rect x="2" y="20" width="12" height="260" fill="url(#x_g2)" stroke="#000" stroke-width="0.5"/>` + lab(0, 0) + lab(0.5 * Rv.f_ru, 0.5) + lab(Rv.f_ru, 1)
    + `<text x="2" y="12" font-size="9" font-family="Georgia,serif">&sigma;r [MPa]</text><text x="2" y="293" font-size="7.5" font-family="Georgia,serif" fill="#555">black: broken</text>`;
}
function chartSize(el, w, h) {                                   // the units of a chart: its own pixels on a compact page, the text keeps its size
  const on = document.body.classList.contains("compact") && el.clientWidth > 120 && el.clientHeight > 60, W = on ? el.clientWidth : w, H = on ? el.clientHeight : h; el.setAttribute("viewBox", `0 0 ${W} ${H}`); return [W, H];
}
function rovPanel() {                                            // the stress along the warp lines at the step, on a scale that stays
  const Rv = R.meta && R.meta.rovings; if (!Rv || !$("rovpanel")) return; $("rovpanel").hidden = false;
  const [W, H] = chartSize($("rovchart"), 760, 240), L = 58, Rg = 16, T = 14, B = 42, sg = Rv.sig[st.c], br = Rv.broken[st.c], lines = {}; let x0 = Infinity, x1 = -Infinity, mx = 0, nb = 0;
  Rv.x0.forEach((p, i) => { if (br[i]) nb++; if (Rv.line[i] < 0) return; const x = 0.5 * (p[0] + p[3]); x0 = Math.min(x0, x); x1 = Math.max(x1, x); if (!br[i]) mx = Math.max(mx, sg[i]); (lines[Rv.line[i]] = lines[Rv.line[i]] || []).push([x, sg[i], br[i]]); });
  const ym = 1.08 * Rv.f_ru, sx = v => L + (W - L - Rg) * (v - x0) / (x1 - x0), sy = v => H - B - (H - T - B) * v / ym; let g = "";
  const dx = (x1 - x0) > 400 ? 100 : 50, dy = ym > 1000 ? 500 : 250;
  for (let v = Math.ceil(x0 / dx) * dx; v <= x1; v += dx) g += `<line x1="${sx(v)}" x2="${sx(v)}" y1="${T}" y2="${H - B}" stroke="#ececec"/><text x="${sx(v)}" y="${H - B + 16}" font-size="11" text-anchor="middle" fill="#555">${v}</text>`;
  for (let v = 0; v <= ym; v += dy) g += `<line x1="${L}" x2="${W - Rg}" y1="${sy(v)}" y2="${sy(v)}" stroke="#ececec"/><text x="${L - 7}" y="${sy(v) + 4}" font-size="11" text-anchor="end" fill="#555">${v}</text>`;
  g += `<text x="${(L + W - Rg) / 2}" y="${H - 8}" font-size="12" text-anchor="middle" fill="#222">x [mm]</text><text x="14" y="${(T + H - B) / 2}" font-size="12" text-anchor="middle" fill="#222" transform="rotate(-90 14 ${(T + H - B) / 2})">&sigma;r [MPa]</text>`;
  g += `<line x1="${L}" x2="${W - Rg}" y1="${sy(Rv.f_ru)}" y2="${sy(Rv.f_ru)}" stroke="#c62828" stroke-dasharray="5 4"/><text x="${W - Rg - 4}" y="${sy(Rv.f_ru) - 4}" font-size="11" text-anchor="end" fill="#c62828">f_ru ${fmt(Rv.f_ru)}</text>`;
  for (const k of Object.keys(lines)) { const P = lines[k].sort((a, b) => a[0] - b[0]);
    g += `<polyline fill="none" stroke="#0a6ebd" stroke-opacity="0.75" stroke-width="1.3" points="${P.map(p => sx(p[0]).toFixed(1) + "," + sy(p[1]).toFixed(1)).join(" ")}"/>`;
    for (const p of P) if (p[2]) g += `<text x="${sx(p[0]).toFixed(1)}" y="${sy(p[1]).toFixed(1)}" font-size="11" text-anchor="middle" fill="#000">✕</text>`; }
  $("rovchart").innerHTML = g; $("rovtitle").textContent = `Reinforcement, step ${st.c + 1}: stress along the warp, largest ${fmt(mx)} MPa, ${nb} pieces broken`;
}
function plainSkin(Xd, V) {                                      // the concrete behind the cracks
  const pos = new Float32Array(TR.length * 9); TR.forEach((tri, t) => tri.forEach((i, k) => { pos[9 * t + 3 * k] = Xd[i][0]; pos[9 * t + 3 * k + 1] = Xd[i][1]; pos[9 * t + 3 * k + 2] = Xd[i][2]; }));
  const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  return V.add(new THREE.Mesh(g, new THREE.MeshBasicMaterial({color: 0xdfe3e8, transparent: true, opacity: 0.35, depthWrite: false, side: THREE.DoubleSide})));
}
const crT = t => 0.62 + 0.38 * t;                                 // the cracks on the red side of the map only: the white of its middle is lost on the pale concrete
function crackObjects(V) {                                        // the cracks on the elements: a thin box per integration point, normal to the crack, past the filter, 1 mm + twice its opening thick so that it stays visible edge-on; returns its scale and field
  const Cr = R.meta.cracks, S = Cr.steps[st.c], k = st.k, keep = []; S.w.forEach((w, j) => { if (w >= st.cmin) keep.push(j); });
  const F = {unit: "mm", signed: false, label: "crack opening", values: keep.map(j => S.w[j])}, sc = scale([0, ...F.values], false, null, V !== main); sc.map = crT;
  if (keep.length) {
    const mesh = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshBasicMaterial({color: 0xffffff}), keep.length), M = new THREE.Matrix4(), c = new THREE.Color();
    keep.forEach((j, o) => { const g = S.i[j], n = Cr.n[g], p = Cr.x0[g], s = Cr.size[g], d = [S.du[3 * j], S.du[3 * j + 1], S.du[3 * j + 2]];
      let e1 = cross(n, [0, 0, 1]); const l = Math.hypot(...e1); e1 = l > 1e-3 ? e1.map(v => v / l) : [1, 0, 0]; const e2 = cross(n, e1);
      const th = 1 + 2 * S.w[j];
      M.set(e1[0] * s[0], e2[0] * s[1], n[0] * th, p[0] + k * d[0], e1[1] * s[0], e2[1] * s[1], n[1] * th, p[1] + k * d[1], e1[2] * s[0], e2[2] * s[1], n[2] * th, p[2] + k * d[2], 0, 0, 0, 1);
      mesh.setMatrixAt(o, M); const t = sc.t(S.w[j]); mesh.setColorAt(o, c.set(CW[Math.round(63 * crT(st.bands ? bandT(t) : t))])); });
    mesh.frustumCulled = false; V.add(mesh);
  }
  return [sc, F];
}
function crChart() {                                              // the largest opening along the coupon at the step, on a scale of its own: a line through the integration points, the bins between them are no gaps between cracks
  const Cr = R.meta.cracks, S = Cr.steps[st.c], [W, H] = chartSize($("crchart"), 760, 200), L = 40, Rg = 8, T = 6, B = 24, n = Math.max(1, Math.round((hi[0] - lo[0]) / 10)), dx = (hi[0] - lo[0]) / n, top = new Array(n).fill(0);
  S.w.forEach((w, j) => { const b = Math.min(n - 1, Math.floor((Cr.x0[S.i[j]][0] - lo[0]) / dx)); if (w > top[b]) top[b] = w; });
  const mx = Math.max(...top), p = mx > 0 ? 10 ** Math.floor(Math.log10(mx)) : 0.1, ym = Math.max(0.1, Math.ceil(1.02 * mx / p) * p), sx = v => L + (W - L - Rg) * (v - lo[0]) / (hi[0] - lo[0]), sy = v => H - B - (H - T - B) * v / ym;
  let g = ""; const tx = (hi[0] - lo[0]) > 400 ? 100 : 50;
  for (let v = Math.ceil(lo[0] / tx) * tx; v <= hi[0]; v += tx) g += `<line x1="${sx(v)}" x2="${sx(v)}" y1="${T}" y2="${H - B}" stroke="#ececec"/><text x="${sx(v)}" y="${H - B + 12}" font-size="10" text-anchor="middle" fill="#555">${v}</text>`;
  for (const v of [0, 0.5 * ym, ym]) g += `<line x1="${L}" x2="${W - Rg}" y1="${sy(v)}" y2="${sy(v)}" stroke="#ececec"/><text x="${L - 4}" y="${sy(v) + 3}" font-size="10" text-anchor="end" fill="#555">${+v.toFixed(3)}</text>`;
  g += `<text x="${W - Rg}" y="${H - 2}" font-size="10" text-anchor="end" fill="#222">x [mm]</text><text x="10" y="${(T + H - B) / 2}" font-size="10" text-anchor="middle" fill="#222" transform="rotate(-90 10 ${(T + H - B) / 2})">w [mm]</text>`;
  const pts = []; top.forEach((w, b) => { if (w > 0) pts.push([lo[0] + (b + 0.5) * dx, w]); }); const on = pts.filter(q => q[1] >= st.cmin).map(q => q[0]);
  if (st.cmin < ym) g += `<line x1="${L}" x2="${W - Rg}" y1="${sy(st.cmin)}" y2="${sy(st.cmin)}" stroke="#777" stroke-dasharray="4 3"/>`;
  if (pts.length) { const line = pts.map(q => sx(q[0]).toFixed(1) + "," + sy(q[1]).toFixed(1)).join(" ");
    g += `<polygon fill="${CW[Math.round(63 * crT(0.5))]}" fill-opacity="0.45" points="${sx(pts[0][0]).toFixed(1)},${sy(0)} ${line} ${sx(pts[pts.length - 1][0]).toFixed(1)},${sy(0)}"/><polyline fill="none" stroke="${CW[63]}" stroke-width="1.6" points="${line}"/>`; }
  $("crchart").innerHTML = g;
  $("crtitle").textContent = on.length ? `Cracks, step ${st.c + 1}: widest ${fmt(mx)} mm, wider than ${fmt(st.cmin)} mm from x ${fmt(Math.min(...on))} to ${fmt(Math.max(...on))} mm` : `Cracks, step ${st.c + 1}: none wider than ${fmt(st.cmin)} mm`;
}
function drawCracks(Xd) {                                         // the view of the cracks: the plates on the elements in the concrete, with the opening along the coupon below
  if (!crv) return;
  crv.clear(); plainSkin(Xd, crv); if (st.mesh) segments(crv, pairPositions(TRI_EDGES, Xd), 0x555555, {opacity: 0.2}); segments(crv, pairPositions(ED, Xd), 0x000000);
  const [sc, F] = crackObjects(crv); crv.frame(view.box, view.zoom, view.pan); crv.render(); drawBar(sc, F, "cbar3"); crChart();
}
const levelBins = z => { const bins = {}; X.forEach((p, i) => { if (Math.abs(p[2] - z) < 1e-6) (bins[Math.round(p[0] / 5)] = bins[Math.round(p[0] / 5)] || []).push(i); }); return Object.keys(bins).map(Number).sort((a, b) => a - b).map(k => [5 * k, bins[k]]); };   // the nodes of a height along x, in bins of 5 mm
const stLevels = [lo[2], 0.5 * (lo[2] + hi[2]), hi[2]].map(levelBins);
const stRanges = {};
function stRange(key) {                                           // the range of a field over the steps with equilibrium, the scale of its chart stays through the steps
  if (stRanges[key]) return stRanges[key]; const cv = R.meta.curve; let a = 0, b = 0;
  R.cases.forEach((C, i) => { if (!C.fields[key] || (cv && cv.resid[i] > (cv.converged || Infinity))) return; for (const v of C.fields[key].values) { if (v < a) a = v; if (v > b) b = v; } });
  return stRanges[key] = [a, b];
}
function stChart() {                                              // the field of the stress view along the coupon on the faces and at mid-depth, the mean across the width at every x, as the chart of the rovings
  if (!(R.meta && R.meta.coupon) || !$("stchart")) return; const el = $("stchart"); el.style.display = "";
  const F = curField(), [W, H] = chartSize(el, 760, 200), L = 40, Rg = 8, T = 6, B = 24, base = st.f.replace(/_comp$/, ""), M = R.material || {}, limits = /^sigma_(x|1|3)$/.test(st.f) ? [["f_t", M.f_t], ["-f_c", -M.f_c]].filter(q => isFinite(q[1])) : [];
  let [a, b] = stRange(st.f); for (const q of limits) { a = Math.min(a, q[1]); b = Math.max(b, q[1]); } a *= 1.05; b *= 1.05; if (b <= a) b = a + 1;
  const sx = v => L + (W - L - Rg) * (v - lo[0]) / (hi[0] - lo[0]), sy = v => H - B - (H - T - B) * (v - a) / (b - a), span = b - a, p = 10 ** Math.floor(Math.log10(span)), dy = (span / p < 2 ? 0.5 : span / p < 5 ? 1 : 2) * p, tx = (hi[0] - lo[0]) > 400 ? 100 : 50; let g = "";
  for (let v = Math.ceil(lo[0] / tx) * tx; v <= hi[0]; v += tx) g += `<line x1="${sx(v)}" x2="${sx(v)}" y1="${T}" y2="${H - B}" stroke="#ececec"/><text x="${sx(v)}" y="${H - B + 12}" font-size="10" text-anchor="middle" fill="#555">${v}</text>`;
  for (let v = Math.ceil(a / dy) * dy; v <= b; v += dy) g += `<line x1="${L}" x2="${W - Rg}" y1="${sy(v)}" y2="${sy(v)}" stroke="${Math.abs(v) < 1e-9 ? "#999" : "#ececec"}"/><text x="${L - 4}" y="${sy(v) + 3}" font-size="10" text-anchor="end" fill="#555">${+v.toFixed(4)}</text>`;
  const sym = {sigma_x: "σx", sigma_1: "σ1", sigma_3: "σ3", sigma_vM: "σvM", eps_x: "εx", eps_1: "ε1", eps_3: "ε3", w_cr: "w"}[base] || "";
  g += `<text x="${W - Rg}" y="${H - 2}" font-size="10" text-anchor="end" fill="#222">x [mm]</text><text x="10" y="${(T + H - B) / 2}" font-size="10" text-anchor="middle" fill="#222" transform="rotate(-90 10 ${(T + H - B) / 2})">${sym}${/^sigma_/.test(st.f) ? (st.f.endsWith("_comp") ? " comp" : " conc") : ""} [${F.unit}]</text>`;
  for (const [n, v] of limits) g += `<line x1="${L}" x2="${W - Rg}" y1="${sy(v)}" y2="${sy(v)}" stroke="#c62828" stroke-dasharray="5 4"/><text x="${W - Rg - 2}" y="${sy(v) + (v > 0 ? -3 : 10)}" font-size="10" text-anchor="end" fill="#c62828">${n} ${fmt(Math.abs(v))}</text>`;
  if ($("secpanel") && !$("secpanel").hidden) g += `<line x1="${sx(st.sec)}" x2="${sx(st.sec)}" y1="${T}" y2="${H - B}" stroke="#2e7d32" stroke-dasharray="3 3"/>`;   // the section of the strain window
  const cols = ["#c62828", "#777777", "#1565c0"], names = ["bottom", "mid-depth", "top"];
  stLevels.forEach((lev, k) => { if (!lev.length) return; const P = lev.map(([x, ids]) => { let m = 0; for (const i of ids) m += F.values[i]; return sx(x).toFixed(1) + "," + sy(m / ids.length).toFixed(1); });
    g += `<polyline fill="none" stroke="${cols[k]}" stroke-width="1.5" points="${P.join(" ")}"/><text x="${L + 62 * k}" y="${H - 2}" font-size="10" fill="${cols[k]}">${names[k]}</text>`; });
  el.innerHTML = g;
}
const secLevels = R.meta && R.meta.coupon ? [...new Set(X.map(p => +p[2].toFixed(3)))].sort((a, b) => a - b).map(z => [z, levelBins(z)]) : [];
function secChart() {                                             // the strain through the depth at the section x: the concrete at the heights of the integration points (of the skin without them), the mean across the width, and the warp rovings at their height
  const el = $("secchart"); if (!(R.meta && R.meta.coupon) || !el || $("secpanel").hidden) return; const F = curCase().fields.eps_x; if (!F) return; const x = st.sec, Rv = R.meta.rovings;
  const at = lev => { const m = q => { let v = 0; for (const i of q[1]) v += F.values[i]; return v / q[1].length; }; let a = null, b = null; for (const q of lev) { if (q[0] <= x) a = q; else { b = q; break; } } return !a ? m(b) : !b ? m(a) : m(a) + (m(b) - m(a)) * (x - a[0]) / (b[0] - a[0]); };
  const Sc = R.meta.section, interp = (xs, vs) => { if (x <= xs[0]) return vs[0]; for (let i = 1; i < xs.length; i++) if (x <= xs[i]) return vs[i - 1] + (vs[i] - vs[i - 1]) * (x - xs[i - 1]) / (xs[i] - xs[i - 1]); return vs[vs.length - 1]; };
  const P = Sc ? Sc.z.map((z, k) => [interp(Sc.x, Sc.eps[st.c][k]), z]) : secLevels.filter(q => q[1].length).map(q => [at(q[1]), q[0]]); let rv = null;
  if (Rv && Rv.eps) { let n = 0, v = 0, z = 0, br = 0; Rv.x0.forEach((p, i) => { if (Rv.line[i] < 0 || x < Math.min(p[0], p[3]) || x > Math.max(p[0], p[3])) return; n++; v += Rv.eps[st.c][i]; z += 0.5 * (p[2] + p[5]); br += Rv.broken[st.c][i]; }); if (n) rv = {e: v / n, z: z / n, br}; }
  const [W, H] = chartSize(el, 360, 300), L = 34, Rg = 10, T = 8, B = 30; let a = Math.min(0, ...P.map(q => q[0]), rv ? rv.e : 0), b = Math.max(0, ...P.map(q => q[0]), rv ? rv.e : 0); const pad = 0.1 * ((b - a) || 1); a -= pad; b += pad;
  const sx = v => L + (W - L - Rg) * (v - a) / (b - a), sy = z => H - B - (H - T - B) * (z - lo[2]) / (hi[2] - lo[2]), span = b - a, p = 10 ** Math.floor(Math.log10(span)), dx = (span / p < 2 ? 0.5 : span / p < 5 ? 1 : 2) * p; let g = "";
  for (let v = Math.ceil(a / dx) * dx; v <= b; v += dx) g += `<line x1="${sx(v)}" x2="${sx(v)}" y1="${T}" y2="${H - B}" stroke="${Math.abs(v) < 1e-9 ? "#999" : "#ececec"}"/><text x="${sx(v)}" y="${H - B + 11}" font-size="10" text-anchor="middle" fill="#555">${+v.toFixed(4)}</text>`;
  for (const z of [lo[2], 0.5 * (lo[2] + hi[2]), hi[2]]) g += `<line x1="${L}" x2="${W - Rg}" y1="${sy(z)}" y2="${sy(z)}" stroke="#ececec"/><text x="${L - 4}" y="${sy(z) + 3}" font-size="10" text-anchor="end" fill="#555">${+z.toFixed(2)}</text>`;
  g += `<text x="${(L + W - Rg) / 2}" y="${H - 6}" font-size="10" text-anchor="middle" fill="#222">strain [‰]</text><text x="10" y="${(T + H - B) / 2}" font-size="10" text-anchor="middle" fill="#222" transform="rotate(-90 10 ${(T + H - B) / 2})">z [mm]</text>`;
  for (let i = 1; i < P.length; i++) if (P[i - 1][0] * P[i][0] < 0) { const z0 = P[i - 1][1] + (P[i][1] - P[i - 1][1]) * P[i - 1][0] / (P[i - 1][0] - P[i][0]); g += `<line x1="${L}" x2="${W - Rg}" y1="${sy(z0)}" y2="${sy(z0)}" stroke="#777" stroke-dasharray="4 3"/><text x="${W - Rg - 2}" y="${sy(z0) - 3}" font-size="9" text-anchor="end" fill="#555">ε = 0 at z ${z0.toFixed(1)}</text>`; break; }
  g += `<polyline fill="none" stroke="#333" stroke-width="1.8" points="${P.map(q => sx(q[0]).toFixed(1) + "," + sy(q[1]).toFixed(1)).join(" ")}"/>` + P.map(q => `<circle cx="${sx(q[0]).toFixed(1)}" cy="${sy(q[1]).toFixed(1)}" r="2" fill="#333"/>`).join("");
  const end = q => `<text x="${sx(q[0]) + (sx(q[0]) > 0.6 * W ? -4 : 4)}" y="${sy(q[1]) + (q[1] > 0.5 * (lo[2] + hi[2]) ? 10 : -4)}" font-size="9" text-anchor="${sx(q[0]) > 0.6 * W ? "end" : "start"}" fill="#333">${fmt(q[0])}</text>`;
  if (P.length) g += end(P[0]) + end(P[P.length - 1]);
  if (rv) g += `<circle cx="${sx(rv.e).toFixed(1)}" cy="${sy(rv.z).toFixed(1)}" r="4.5" fill="${rv.br ? "#000" : "#c62828"}" stroke="#fff"/><text x="${sx(rv.e) + (sx(rv.e) > 0.6 * W ? -7 : 7)}" y="${sy(rv.z) - 6}" font-size="9" text-anchor="${sx(rv.e) > 0.6 * W ? "end" : "start"}" fill="#c62828">roving ${fmt(rv.e)}${rv.br ? ", broken" : ""}</text>`;
  g += `<text x="${L + 2}" y="${H - B - 4}" font-size="9" fill="#333">line: concrete</text>`;
  el.innerHTML = g; $("sectitle").textContent = `Strain through the depth, x = ${fmt(x)} mm, step ${st.c + 1}`;
}
function partBar() {                                              // concrete or composite: the same stress of the one or the other
  if (!$("part")) return; const on = "sigma_x_comp" in curCase().fields; $("part").hidden = !on; if (!on) return;
  $("pk").classList.toggle("on", st.f.endsWith("_comp")); $("pc").classList.toggle("on", /^sigma_/.test(st.f) && !st.f.endsWith("_comp"));
}
function drawTriad() {                                           // the axes of the view
  const B = basis(view.az * Math.PI / 180, view.el * Math.PI / 180), L = 24;
  $("triad").innerHTML = [["x", [1, 0, 0], "#c62828"], ["y", [0, 1, 0], "#2e7d32"], ["z", [0, 0, 1], "#1565c0"]].map(([n, e, c]) => { const x = L * dot(e, B.right), y = -L * dot(e, B.up);
    if (Math.hypot(x, y) < 3) return `<circle r="2.5" fill="${c}"/><text x="5" y="-5" font-size="11" fill="${c}" font-family="Georgia,serif">${n}</text>`;
    return `<line x1="0" y1="0" x2="${x.toFixed(1)}" y2="${y.toFixed(1)}" stroke="${c}" stroke-width="1.6"/><text x="${(1.3 * x).toFixed(1)}" y="${(1.3 * y + 4).toFixed(1)}" font-size="11" text-anchor="middle" fill="${c}" font-family="Georgia,serif">${n}</text>`; }).join("");
}

// ---- 3D view ----------------------------------------------------------------------------
let XdCache = null;                                               // the deformed nodes of the last rebuild, for camera-only updates
function frameBox() {                                             // the frame of a view holds the undeformed skin and the deformed skin of every case at the factor: a step moves the deformation, not the camera
  const key = `${view.az},${view.el},${st.k},${R.cases.length},${N}`; if (frameBox.key === key) return frameBox.box;
  const B = basis(view.az * Math.PI / 180, view.el * Math.PI / 180); let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  const add = (a, b, c) => { const q = [a - centre[0], b - centre[1], c - centre[2]], x = dot(q, B.right), y = dot(q, B.up); if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; };
  X.forEach(p => add(p[0], p[1], p[2]));
  for (const C of R.cases) C.u.forEach((u, i) => add(X[i][0] + st.k * u[0], X[i][1] + st.k * u[1], X[i][2] + st.k * u[2]));
  const m = 0.06 * Math.max(x1 - x0, y1 - y0); frameBox.key = key; return frameBox.box = [x0 - m, x1 + m, y0 - m, y1 + m];
}
function orbit() {                                                // a new view direction: the scene stays, the camera and the frame change
  if (!XdCache) return draw3d();
  view.box = frameBox(); reframe();
}
function draw3d() {
  const C = curCase(), F = curField(), sc = scale(F.values, F.signed, F), Xd = deformed(), crackView = st.f === "w_cr" && R.meta && R.meta.cracks; let bar = [sc, F];
  main.clear();
  if (crackView) { plainSkin(Xd, main); bar = crackObjects(main); }
  else triangleMesh(Xd, F, sc, main);
  if (st.mesh) segments(main, pairPositions(TRI_EDGES, Xd), 0x555555, {opacity: 0.45});
  if (st.edges) segments(main, pairPositions(ED, Xd), 0x000000);
  if (st.bc) bcObjects(C, Xd);
  if (st.bolts) boltObjects(C, Xd);
  if (st.undef && st.k !== 0) segments(main, pairPositions(ED, X), 0x8899aa, {dashed: true});
  if (st.cut) {                                                                       // the cutting plane as a dashed rectangle
    const o = [1, 2].map(k => (st.ax + k) % 3), cnr = [[lo[o[0]], lo[o[1]]], [hi[o[0]], lo[o[1]]], [hi[o[0]], hi[o[1]]], [lo[o[0]], hi[o[1]]]].map(([u, v]) => { const p = [0, 0, 0]; p[st.ax] = st.s; p[o[0]] = u; p[o[1]] = v; return p; });
    segments(main, [cnr[0], cnr[1], cnr[1], cnr[2], cnr[2], cnr[3], cnr[3], cnr[0]], BLUE, {dashed: true, depthTest: false});
    const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.Float32BufferAttribute([...cnr[0], ...cnr[1], ...cnr[2], ...cnr[0], ...cnr[2], ...cnr[3]], 3));
    main.add(new THREE.Mesh(g, new THREE.MeshBasicMaterial({color: BLUE, transparent: true, opacity: 0.06, side: THREE.DoubleSide, depthWrite: false})));
  }
  XdCache = Xd;
  view.box = frameBox(); main.frame(view.box, view.zoom, view.pan); main.render();
  $("v3title").textContent = R.meta && R.meta.coupon ? `${F.label[0].toUpperCase() + F.label.slice(1)} [${F.unit}], step ${st.c + 1}, displacements × ${fmt(st.k)}` : `Deformed assembly, ${C.name}: ${F.label} [${F.unit}], displacements × ${fmt(st.k)}`;
  drawBar(bar[0], bar[1]); drawRovBar(); drawTriad(); drawRovings(Xd); drawCracks(Xd); partBar(); stChart(); secChart();
  scheduleQuad();                                                                   // the four displacement fields follow the large view
  scheduleCompare();                                                                // and so do the records under comparison
}

// ---- the four displacement fields side by side (same view, deformation and bands) --------------------------
let quadTimer = null;
function scheduleQuad() { if (quadTimer) clearTimeout(quadTimer); quadTimer = setTimeout(() => { quadTimer = null; drawQuad(); }, 60); }
function drawQuad() {
  const on = $("quad") && $("quad").checked; if ($("quadwrap")) $("quadwrap").style.display = on ? "" : "none"; if (!on || !view.box) return;
  const C = curCase(), Xd = deformed(), keys = ["u_x", "u_y", "u_z", "|u|"].filter(k => k in C.fields);
  const stops = CW.map((c, i) => `<stop offset="${(100 * i / 63).toFixed(1)}%" stop-color="${c}"/>`).join("");
  for (let i = 0; i < 4; i++) { const V = quads[i], lab = $("q" + i + "l"); if (!V) continue;
    V.clear();
    if (i >= keys.length) { V.render(); lab.innerHTML = ""; continue; }
    const F = C.fields[keys[i]], sc = scale(F.values, F.signed, F);
    triangleMesh(Xd, F, sc, V); if (st.edges) segments(V, pairPositions(ED, Xd), 0x000000);
    V.frame(view.box, view.zoom, view.pan); V.render();
    lab.innerHTML = `<b>${F.label}</b> [${F.unit}] <span>${(sc.mn > sc.fmn ? "&le; " : "") + fmt(sc.mn)}</span><svg viewBox="0 0 100 6" preserveAspectRatio="none"><defs><linearGradient id="qg${i}" x1="0" x2="1" y1="0" y2="0">${stops}</linearGradient></defs><rect width="100" height="6" fill="url(#qg${i})"/></svg><span>${(sc.mx < sc.fmx ? "&ge; " : "") + fmt(sc.mx)}</span>` + (F.signed && sc.mn < 0 && sc.mx > 0 ? `<span class="note">(white at 0)</span>` : "") + (sc.clipped ? `<span class="note">(field ${fmt(sc.fmn)} to ${fmt(sc.fmx)})</span>` : "");
  }
}
function drawBar(sc, F, id = "cbar") {
  const stops = (sc.map ? [0, 0.25, 0.5, 0.75, 1].map(f => [100 * f, CW[Math.round(63 * sc.map(f))]]) : CW.map((c, i) => [100 * i / 63, c])).map(([o, c]) => `<stop offset="${o.toFixed(1)}%" stop-color="${c}"/>`).join("");
  const y = t => 280 - 260 * t, lab = (v, t) => `<text x="22" y="${(y(t) + 3).toFixed(1)}" font-size="9" font-family="Georgia,serif">${fmt(v)}</text><line x1="14" x2="18" y1="${y(t).toFixed(1)}" y2="${y(t).toFixed(1)}" stroke="#000" stroke-width="0.6"/>`;
  let s = `<defs><linearGradient id="x_g${id}" x1="0" y1="1" x2="0" y2="0">${stops}</linearGradient></defs><rect x="2" y="20" width="12" height="260" fill="url(#x_g${id})" stroke="#000" stroke-width="0.5"/>`;
  const labc = (v, t, pre) => `<text x="22" y="${(y(t) + 3).toFixed(1)}" font-size="9" font-family="Georgia,serif">${pre}${fmt(v)}</text><line x1="14" x2="18" y1="${y(t).toFixed(1)}" y2="${y(t).toFixed(1)}" stroke="#000" stroke-width="0.6"/>`;
  s += labc(sc.mn, 0, sc.mn > sc.fmn ? "&#8804; " : "") + labc(sc.mx, 1, sc.mx < sc.fmx ? "&#8805; " : "");
  if (sc.signed && sc.mn < 0 && sc.mx > 0) s += lab(0, 0.5); else s += lab(0.5 * (sc.mn + sc.mx), 0.5);
  if (st.bands) for (let i = 1; i < st.bands; i++) s += `<line x1="2" x2="14" y1="${y(i / st.bands).toFixed(1)}" y2="${y(i / st.bands).toFixed(1)}" stroke="#1a1a1a" stroke-width="0.4"/>`;
  s += `<text x="2" y="12" font-size="9" font-family="Georgia,serif">[${F.unit}]</text>`;
  if (sc.clipped) s += `<text x="2" y="293" font-size="7.5" font-family="Georgia,serif" fill="#555">field ${fmt(sc.fmn)} to ${fmt(sc.fmx)}</text>`;
  $(id).innerHTML = s; if (id !== "cbar") return;
  if ($("snote")) $("snote").textContent = sc.clipped ? `clipped, the field runs from ${fmt(sc.fmn)} to ${fmt(sc.fmx)} ${F.unit}` : "";
}

// ---- section cut --------------------------------------------------------------------------
function drawCut() {
  const svg = $("v2"); $("s").min = lo[st.ax]; $("s").max = hi[st.ax]; $("s").step = (hi[st.ax] - lo[st.ax]) / 400; $("s").value = st.s;
  $("s").disabled = !st.cut; $("sv").textContent = (st.cut ? (st.ax ? "y" : "x") + " = " : "") + fmt(st.s) + " mm";
  if (!st.cut) { svg.innerHTML = ""; svg.removeAttribute("viewBox"); return; }
  const Xd = deformed(), h = st.ax ? 0 : 1, eps = 1e-9 * diag, seg = [];           // horizontal plot axis: the other plan direction
  for (const tri of TR) {
    const p0 = [], p1 = [], keys = new Set();
    const add = (q0, q1, key) => { if (keys.has(key)) return; keys.add(key); p0.push(q0); p1.push(q1); };
    for (let e = 0; e < 3; e++) { const i = tri[e], j = tri[(e + 1) % 3], di = X[i][st.ax] - st.s, dj = X[j][st.ax] - st.s;
      if (Math.abs(di) < eps) add(X[i], Xd[i], "n" + i);
      else if (Math.abs(dj) >= eps && di * dj < 0) { const t = di / (di - dj);
        add([X[i][0] + t * (X[j][0] - X[i][0]), X[i][1] + t * (X[j][1] - X[i][1]), X[i][2] + t * (X[j][2] - X[i][2])],
            [Xd[i][0] + t * (Xd[j][0] - Xd[i][0]), Xd[i][1] + t * (Xd[j][1] - Xd[i][1]), Xd[i][2] + t * (Xd[j][2] - Xd[i][2])], "e" + Math.min(i, j) + "|" + Math.max(i, j)); } }
    if (p0.length === 2) seg.push([p0, p1]);
  }
  let u0 = Infinity, u1 = -Infinity, z0 = Infinity, z1 = -Infinity;
  for (const [a, b] of seg) for (const q of [...a, ...b]) { if (q[h] < u0) u0 = q[h]; if (q[h] > u1) u1 = q[h]; if (q[2] < z0) z0 = q[2]; if (q[2] > z1) z1 = q[2]; }
  if (!isFinite(u0)) { svg.innerHTML = `<text x="10" y="20" font-size="12" font-family="Georgia,serif">no section at this station</text>`; svg.setAttribute("viewBox", "0 0 400 40"); return; }
  const W = u1 - u0, H = z1 - z0, mg = 0.08 * Math.max(W, H, 1), fs = 0.035 * Math.max(W, H);
  svg.setAttribute("viewBox", `${u0 - 3 * mg} ${-(z1 + mg)} ${W + 5 * mg} ${H + 3.2 * mg}`);
  let s = `<rect x="${u0 - mg}" y="${-(z1 + mg)}" width="${W + 2 * mg}" height="${H + 2 * mg}" fill="#fff" stroke="#e6e5e1" stroke-width="0.5" vector-effect="non-scaling-stroke"/>`;
  const line = (S, col, w) => `<path d="${S.map(([a, b]) => `M${a[0][h].toFixed(3)},${(-a[0][2]).toFixed(3)}L${a[1][h].toFixed(3)},${(-a[1][2]).toFixed(3)}`).join("")}" fill="none" stroke="${col}" stroke-width="${w}" vector-effect="non-scaling-stroke" stroke-linecap="round"/>`;
  s += line(seg.map(([a]) => [a]), "#000", 1.2) + line(seg.map(([, b]) => [b]), "#cc071e", 1.4);
  const tick = (x, y, txt, anchor) => `<text x="${x}" y="${y}" font-size="${fs}" text-anchor="${anchor}" font-family="Georgia,serif">${txt}</text>`;
  s += tick(u0, -(z0 - 1.6 * mg), fmt(u0), "middle") + tick(u1, -(z0 - 1.6 * mg), fmt(u1), "middle") + tick(0.5 * (u0 + u1), -(z0 - 2.6 * mg), (h ? "y" : "x") + " [mm]", "middle");
  s += tick(u0 - 1.3 * mg, -z0 + 0.35 * fs, fmt(z0), "end") + tick(u0 - 1.3 * mg, -z1 + 0.35 * fs, fmt(z1), "end") + `<text transform="translate(${u0 - 2.4 * mg},${-0.5 * (z0 + z1)}) rotate(-90)" font-size="${fs}" text-anchor="middle" font-family="Georgia,serif">z [mm]</text>`;
  svg.innerHTML = s;
}

// ---- tables -----------------------------------------------------------------------------------
function tables() {
  const C = curCase();
  $("caseDesc").innerHTML = `<b>${C.name}</b>: ${C.description}`;
  $("scalars").querySelector("tbody").innerHTML = C.scalars.map(r => `<tr><td>${r.name}</td><td>${fmt(r.value)}</td><td>${r.unit}</td><td class="note">${r.note || ""}</td></tr>`).join("");
  const supText = sp => sp.name ? `${sp.name} in ${(sp.directions || []).join(", ")}` : `module ${sp.module} ${sp.edge ? "edge " + sp.edge.join("&ndash;") + (sp.facet !== undefined ? " (n of facet " + sp.facet + ")" : "") : "facet " + sp.facet} in ${(sp.directions || ["x", "y", "n"]).join(", ")}`;
  const nf = C.supports.filter(sp => !sp.edge).length, ne = C.supports.length - nf;
  let b = C.supports.length ? `<p>supports, ${nf} facet${nf === 1 ? "" : "s"} and ${ne} edge${ne === 1 ? "" : "s"}: ` + C.supports.map(supText).join("; ") + "</p>" : "<p>no supports listed</p>";
  b += "<p>loads: " + C.loads.map(l => Object.entries(l).filter(([k]) => !["type", "facets", "edges", "lines", "lines_rel", "edge_points"].includes(k)).map(([k, v]) => `${k} = ${Array.isArray(v) ? "(" + v.join(", ") + ")" : v}`).join(", ").replace(/^/, l.type + " (") + (l.facets ? `, ${l.facets.length} facets` : "") + (l.edges ? `, ${l.edges.length} edges` : "") + ")").join("; ") + "</p>";
  $("bcText").innerHTML = b;
  const contact = R.meta.tie === "contact";
  if ($("boltsec")) { const bl = C.bolts || []; $("boltsec").hidden = !bl.length;
    if (bl.length) { $("boltText").innerHTML = `${bl.length} bolts, d<sub>b</sub> = ${fmt(2 * (R.bolts[0] || {}).r_b)} mm; N tension positive; the bearing nodes are the wall and head nodes in compression (active) of the total`;
      $("bolts_t").querySelector("tbody").innerHTML = bl.map(x => { const pr = x.plates[String(x.ref)] || {}, pn = x.plates[String(x.new)] || {};
        return `<tr><td>${x.index}</td><td>${x.ref}&ndash;${x.new}</td><td>${fmt(x.N / 1000)}</td><td>${fmt(x.V / 1000)}</td><td>${fmt(x.M / 1000)}</td><td>${fmt(x.sigma_vM)}</td><td>${fmt(x.factor)}</td><td>${fmt(pr.p_bear_max)} / ${fmt(pn.p_bear_max)}</td><td>${fmt(pr.p_head_max)} / ${fmt(pn.p_head_max)}</td><td>${pr.wall_active}+${pr.head_active} of ${pr.wall_active + pr.wall_released}+${pr.head_active + pr.head_released} / ${pn.wall_active}+${pn.head_active} of ${pn.wall_active + pn.wall_released}+${pn.head_active + pn.head_released}</td></tr>`; }).join(""); } }
  if ($("contsec")) { const ct = C.contact || {}; $("contsec").hidden = !ct.pairs;
    if (ct.pairs) { $("contText").innerHTML = `frictionless unilateral contact on ${Object.keys(ct.pairs).length} pairs: ${ct.closed} slave nodes closed, ${ct.open} open; p<sub>max</sub> = ${fmt(ct.p_max)} MPa, largest opening ${fmt(ct.opening_max)} mm, ${ct.penalty ? "overlap" : "penetration"} left ${fmt(ct.gap_max)} mm, ${ct.penalty ? "" : `largest tangential slip ${fmt(ct.slip_max)} mm; `}${ct.penalty ? `one-sided springs, ${fmt(ct.penalty)} E/h per area` : ct.passes + " active-set passes"}${ct.unsettled ? ' <span class="bad">(' + ct.unsettled + " changes left, not settled)</span>" : ""}`;
      $("cont_t").querySelector("tbody").innerHTML = Object.entries(ct.pairs).map(([k, v]) => `<tr><td>${k}</td><td>${v.closed}</td><td>${v.open}</td><td>${fmt(v.p_max)}</td></tr>`).join(""); } }
  $("asm").innerHTML = R.meta.coupon ? `bending coupon, ${N} skin nodes, ${TR.length} triangles` : `${R.meta.kind || ""} assembly, ${R.modules.length} modules, ${meshKind(R.meta)}, ${N} skin nodes, ${TR.length} triangles, ${R.interfaces.length} ${contact ? "contact" : "bonded"} interface pairs` + (R.bolts && R.bolts.length ? `, ${R.bolts.length} bolts` : "") + (R.meta.instructions ? `<br>instructions ${JSON.stringify(R.meta.instructions)}` : "") + (R.meta.design ? `<br>design ${Object.entries(R.meta.design).map(([k, v]) => k + " = " + fmt(v)).join(", ")}` : "");
  $("mods").querySelector("tbody").innerHTML = R.modules.map(m => `<tr><td>${m.index}</td><td>${m.type}</td><td>${m.facets ?? ""}</td><td>${m.volume !== undefined ? fmt(m.volume / 1e6) : ""}</td></tr>`).join("");
  const matRows = (o, p) => Object.entries(o).flatMap(([k, v]) => k === "modules" ? [] : v && typeof v === "object" ? matRows(v, p + k + ".") : [`${p}${k} = ${typeof v === "number" ? fmt(v) : v}`]);
  let mh = matRows(R.material, "").join("<br>");
  if (R.material.modules && R.material.modules.length) mh += `<table style="margin-top:6px"><thead><tr><th>module</th><th>type</th><th>layers</th><th>L<sub>warp</sub> [m]</th><th>L<sub>weft</sub> [m]</th><th>V<sub>f</sub> [%]</th><th>E [MPa]</th></tr></thead><tbody>` +
    R.material.modules.map(m => `<tr><td>${m.module}</td><td>${m.type}</td><td>${m.layers}</td><td>${fmt(m.L_warp / 1000)}</td><td>${fmt(m.L_weft / 1000)}</td><td>${fmt(100 * m.V_f)}</td><td>${fmt(m.E)}</td></tr>`).join("") + "</tbody></table>";
  $("mat").innerHTML = mh;
  {                                                                   // the side table: what was modelled and how it was solved (meta.model of the run, a summary for older records)
    const M = R.meta.model || [["model", (R.meta.coupon ? "coupon" : (R.meta.kind || "") + " " + (Array.isArray(R.meta.assembly) && !R.meta.assembly.length ? "single module" : "assembly"))],
      ["analysis", R.meta.nonlinear ? "nonlinear, " + (R.meta.solver || "") : "linear static"], ["linear solver", R.meta.nonlinear ? "–" : (R.meta.solver || "–")],
      ["mesh", R.meta.mesh ? `${meshKind(R.meta)}, l_e ${fmt(R.meta.mesh.l_e)} mm, ${R.meta.mesh.nodes} nodes, ${R.meta.mesh.elements || R.meta.mesh.tets} elements` : "–"], ["note", R.meta.note || "–"]];
    $("model").querySelector("tbody").innerHTML = M.map(([k, v]) => `<tr><th style="text-align:left;vertical-align:top;white-space:nowrap;padding-right:8px">${k}</th><td style="white-space:normal;text-align:left">${v}</td></tr>`).join(""); }
}

// ---- comparison of up to three records: same case name, field, view, deformation; common or own colour scale ---------
const cmps = [0, 1, 2].map(i => $("c" + i) ? makeViewer($("c" + i), false) : null);
let cmpTimer = null;
function scheduleCompare() { if (cmpTimer) clearTimeout(cmpTimer); cmpTimer = setTimeout(() => { cmpTimer = null; drawCompare(); }, 80); }
function scaleFromRange(mn, mx, signed, fmn, fmx) {                // a colour scale with given limits (the common scale of a comparison)
  const clipped = mn > fmn || mx < fmx;
  if (signed) { const a = Math.min(mn, 0), b = Math.max(mx, 0); return {mn: a, mx: b, fmn, fmx, clipped, signed, t: v => Math.max(0, Math.min(1, v < 0 ? (a < 0 ? 0.5 * (1 - v / a) : 0.5) : (b > 0 ? 0.5 + 0.5 * v / b : 0.5)))}; }
  const span = (mx - mn) || 1; return {mn, mx, fmn, fmx, clipped, signed, t: v => Math.max(0, Math.min(1, (v - mn) / span))};
}
function drawCompare() {
  const S = window.__compare, recs = S.records; if (!$("cmpwrap")) return;
  $("cmpwrap").style.display = recs.length ? "" : "none"; $("cmptab").style.display = recs.length ? "" : "none";
  if (!recs.length) { $("cmpnote").textContent = $("cmpfiles") && !$("cmpfiles").hidden ? "no records yet: open up to three results files here" : "no records yet: tick up to three finished jobs in the job list and press compare"; return; }
  const name = curCase().name, stops = CW.map((c, i) => `<stop offset="${(100 * i / 63).toFixed(1)}%" stop-color="${c}"/>`).join("");
  const items = recs.map(Rk => { const c = Rk.cases.find(x => x.name === name) || Rk.cases[0]; const F = c.fields[st.f] || c.fields[Object.keys(c.fields)[0]];
    const Xd = Rk.nodes.map((p, i) => [p[0] + st.k * c.u[i][0], p[1] + st.k * c.u[i][1], p[2] + st.k * c.u[i][2]]);
    return {Rk, c, F, Xd, sc: scale(F.values, F.signed, F)}; });
  const common = $("cmpcommon").checked && items.every(it => it.F.signed === items[0].F.signed);
  if (common) { const mn = Math.min(...items.map(it => it.sc.mn)), mx = Math.max(...items.map(it => it.sc.mx)), fmn = Math.min(...items.map(it => it.sc.fmn)), fmx = Math.max(...items.map(it => it.sc.fmx));
    for (const it of items) it.sc = scaleFromRange(mn, mx, items[0].F.signed, fmn, fmx); }
  for (let i = 0; i < 3; i++) { const V = cmps[i], lab = $("c" + i + "l"); if (!V) continue;
    V.clear(); V.Xd = null; $("c" + i).parentElement.style.display = i < items.length ? "" : "none";
    if (i >= items.length) { V.render(); lab.innerHTML = ""; continue; }
    const it = items[i];
    triangleMesh(it.Xd, it.F, it.sc, V, it.Rk.tris); if (st.edges) segments(V, pairPositions(it.Rk.edges, it.Xd), 0x000000);
    V.Xd = it.Xd; V.frame(screenBox(it.Xd), view.zoom, view.pan); V.render();
    lab.innerHTML = `<b>${S.labels[i]}</b> &middot; ${it.c.name} &middot; ${it.F.label} [${it.F.unit}] <span>${(it.sc.mn > it.sc.fmn ? "&le; " : "") + fmt(it.sc.mn)}</span><svg viewBox="0 0 100 6" preserveAspectRatio="none"><defs><linearGradient id="cg${i}" x1="0" x2="1" y1="0" y2="0">${stops}</linearGradient></defs><rect width="100" height="6" fill="url(#cg${i})"/></svg><span>${(it.sc.mx < it.sc.fmx ? "&ge; " : "") + fmt(it.sc.mx)}</span>` + (it.sc.clipped ? `<span class="note">(field ${fmt(it.sc.fmn)} to ${fmt(it.sc.fmx)})</span>` : ""); }
  const names = []; for (const it of items) for (const x of it.c.scalars || []) if (!names.includes(x.name)) names.push(x.name);
  $("cmptab").querySelector("thead").innerHTML = "<tr><th>quantity</th>" + items.map((it, i) => `<th>${S.labels[i]}</th>`).join("") + "<th>unit</th></tr>";
  $("cmptab").querySelector("tbody").innerHTML = names.map(nm => { const vals = items.map(it => (it.c.scalars || []).find(x => x.name === nm)); const unit = (vals.find(v => v) || {}).unit || "";
    return `<tr><td>${nm}</td>` + vals.map(v => `<td>${v ? fmt(v.value) : "&ndash;"}</td>`).join("") + `<td class="note">${unit}</td></tr>`; }).join("") +
    `<tr><td class="note">mesh</td>` + items.map(it => `<td class="note">${it.Rk.meta && it.Rk.meta.mesh ? meshKind(it.Rk.meta) + ", l_e " + fmt(it.Rk.meta.mesh.l_e) + ", " + it.Rk.meta.mesh.dofs + " dofs" : ""}</td>`).join("") + "<td></td></tr>";
  $("cmpnote").textContent = `${items.length} record${items.length > 1 ? "s" : ""}, load case ${name}` + (common ? ", one colour scale for all of them" : ", each with its own scale");
}
const compare = {
  set(records, labels) { window.__compare = {records: records.slice(0, 3).map(Rk => { for (const c of Rk.cases) caseFields(c); return Rk; }), labels: labels.slice(0, 3)}; drawCompare(); },
  add(record, label) { const S = window.__compare; if (S.records.length >= 3) { $("cmpnote").textContent = "three records at most: clear first"; return false; } for (const c of record.cases) caseFields(c); S.records.push(record); S.labels.push(label); drawCompare(); return true; },
  clear() { window.__compare = {records: [], labels: []}; drawCompare(); }, draw: drawCompare };
if ($("cmpfiles")) $("cmpfiles").onchange = ev => { for (const f of ev.target.files) { const rd = new FileReader();
  rd.onload = () => { try { const d = JSON.parse(rd.result); compare.add(d, (d.meta && d.meta.name) || f.name.replace(/_results\.json$/, "")); } catch (e) { $("cmpnote").textContent = "not a results JSON: " + e.message; } };
  rd.readAsText(f); } ev.target.value = ""; };
if ($("cmpclear")) $("cmpclear").onclick = compare.clear;
if ($("cmpcommon")) $("cmpcommon").onchange = drawCompare;

// ---- wiring --------------------------------------------------------------------------------------
function fillSelects() {
  $("case").innerHTML = R.cases.map((c, i) => `<option value="${i}">${c.name}</option>`).join(""); $("case").value = st.c;
  const F = curCase().fields; curField();
  $("field").innerHTML = Object.keys(F).map(k => `<option value="${k}">${F[k].label} [${F[k].unit}]</option>`).join(""); $("field").value = st.f;
}
function setK(k) { st.k = k; $("k").value = Math.log10(Math.max(0.1, k)); $("kv").textContent = "× " + fmt(k) + (st.kAuto ? " (auto)" : ""); }
function autoK() { let um = 0; for (const C of (R.meta && R.meta.curve ? R.cases : [curCase()])) for (const u of C.u) um = Math.max(um, Math.hypot(...u)); return um > 0 ? 0.08 * diag / um : 1; }   // 8 % of the diagonal for the largest displacement; a run in steps: of all its steps, so one factor and one frame hold for every step
function all() { if (st.kAuto) setK(autoK()); fillSelects(); tables(); draw3d(); drawCut(); nlPanel(); }       // every change of case or record re-adjusts the deformation factor
const title = `Waterbomb FE results explorer — ${R.meta.kind || ""} ${R.meta.curve ? (R.meta.solver || "") + ", " + R.cases.length + " steps" : "assembly, " + R.cases.length + " load cases"}` + (R.meta.mock ? '<span class="badge">MOCK RESULTS, no FE solution (plate-bending shape on the real geometry)</span>' : "");
$("title").innerHTML = title;
$("status").textContent = (R.meta.date ? "results of " + R.meta.date : "") + (R.meta.note ? " · " + R.meta.note : "") + (R.cases.some(c => c.noStress) ? " · this record carries no stresses (older run), displacements only: re-run the case for stresses and strains" : "");
$("case").onchange = () => { st.c = +$("case").value; all(); };
function nlPanel() {                                               // a nonlinear run: the force against the deflection, one case per step
  const cv = R.meta && R.meta.curve; if (!cv || !$("nlpanel")) return;
  const lab = $("case").closest("label"); if (lab) lab.querySelector("span").textContent = "step";
  if (cv.title) $("nltitle").textContent = cv.title;
  $("nlpanel").hidden = false; const [W, H] = chartSize($("nlchart"), 760, 260), L = 58, Rg = 16, T = 14, B = 42, n = cv.w.length;
  const xm = Math.max(...cv.w, ...(cv.others || []).flatMap(c => c.w), 1e-9) * 1.03, ym = Math.max(...cv.F, ...(cv.others || []).flatMap(c => c.F), ...(cv.tests || []).flatMap(t => t.F), 1e-9) / 1e3 * 1.08;
  const X = v => L + (W - L - Rg) * v / xm, Y = v => H - B - (H - T - B) * v / ym;
  const nice = m => { const p = 10 ** Math.floor(Math.log10(m)), f = m / p; return (f < 2 ? 0.25 : f < 5 ? 0.5 : 1) * p; };
  let g = ""; const dx = nice(xm), dy = nice(ym);
  for (let v = 0; v <= xm + 1e-9; v += dx) g += `<line x1="${X(v)}" x2="${X(v)}" y1="${T}" y2="${H - B}" stroke="#ececec"/><text x="${X(v)}" y="${H - B + 16}" font-size="11" text-anchor="middle" fill="#555">${+v.toFixed(3)}</text>`;
  for (let v = 0; v <= ym + 1e-9; v += dy) g += `<line x1="${L}" x2="${W - Rg}" y1="${Y(v)}" y2="${Y(v)}" stroke="#ececec"/><text x="${L - 7}" y="${Y(v) + 4}" font-size="11" text-anchor="end" fill="#555">${+v.toFixed(3)}</text>`;
  g += `<text x="${(L + W - Rg) / 2}" y="${H - 8}" font-size="12" text-anchor="middle" fill="#222">${cv.xlabel || "deflection w [mm]"}</text><text x="14" y="${(T + H - B) / 2}" font-size="12" text-anchor="middle" fill="#222" transform="rotate(-90 14 ${(T + H - B) / 2})">force F [kN]</text>`;
  const pts = [[0, 0]].concat(cv.w.map((w, i) => [w, cv.F[i] / 1e3]).filter((p, i) => !(cv.resid[i] > (cv.converged || Infinity))));   // the line runs through the converged steps, the others stay open circles
  for (const t of cv.tests || []) g += `<polyline fill="none" stroke="${t.mean ? "#222" : "#a8a8a8"}" stroke-width="${t.mean ? 1.8 : 1}" points="${t.w.map((v, i) => X(v).toFixed(1) + "," + Y(t.F[i] / 1e3).toFixed(1)).join(" ")}"/>`;
  if (cv.tests) g += `<text x="${L + 8}" y="${T + 12}" font-size="11" fill="#222">blue: this run, grey: the tests, black: their mean</text>`;
  (cv.others || []).forEach((c, i) => { const col = c.color || "#ef6c00";
    g += `<polyline fill="none" stroke="${col}" stroke-width="1.6" stroke-dasharray="${c.dash || ""}" points="${[[0, 0]].concat(c.w.map((w, j) => [w, c.F[j] / 1e3])).map(p => X(p[0]).toFixed(1) + "," + Y(p[1]).toFixed(1)).join(" ")}"/><text x="${L + 8}" y="${T + 26 + 13 * i}" font-size="11" fill="${col}">${c.name}</text>`; });
  g += `<polyline fill="none" stroke="#0a6ebd" stroke-width="2" points="${pts.map(p => X(p[0]).toFixed(1) + "," + Y(p[1]).toFixed(1)).join(" ")}"/>`;
  cv.w.forEach((w, i) => { const bad = cv.resid[i] > (cv.converged || 0.0501); g += `<circle data-i="${i}" cx="${X(w).toFixed(1)}" cy="${Y(cv.F[i] / 1e3).toFixed(1)}" r="${i === st.c ? 6 : 3.2}" fill="${bad ? "#fff" : "#0a6ebd"}" stroke="${i === st.c ? "#c62828" : "#0a6ebd"}" stroke-width="${i === st.c ? 2.4 : 1.2}"/>`; });
  const first = cv.broken.findIndex(b => b > 0);
  if (first >= 0) g += `<text x="${X(cv.w[first])}" y="${Y(cv.F[first] / 1e3) - 12}" font-size="14" text-anchor="middle" fill="#c62828">✕</text>`;
  $("nlchart").innerHTML = g;
  $("nlchart").querySelectorAll("circle").forEach(c => c.onclick = () => { st.c = +c.dataset.i; $("case").value = st.c; all(); });
  const s = $("nlstep"); s.max = n - 1; s.value = st.c;
  $("nlval").textContent = `${st.c + 1} of ${n}: w ${cv.w[st.c].toFixed(2)} mm, F ${(cv.F[st.c] / 1e3).toFixed(2)} kN, residual ${(100 * cv.resid[st.c]).toFixed(1)} %, ${cv.broken[st.c]} pieces broken` + (first >= 0 ? `; first rupture ✕ at ${cv.w[first].toFixed(2)} mm` : "") + `; open circle: step without equilibrium, residual above ${Math.round(100 * (cv.converged || 0.05))} %`;
  s.oninput = () => { st.c = +s.value; $("case").value = st.c; all(); };
  rovPanel();
  $("nlplay").onclick = () => { if (window.__nlPlay) { clearInterval(window.__nlPlay); window.__nlPlay = null; $("nlplay").textContent = "play"; return; }
    $("nlplay").textContent = "stop"; window.__nlPlay = setInterval(() => { st.c = (st.c + 1) % n; $("case").value = st.c; all(); }, 450); };
}
$("field").onchange = () => { st.f = $("field").value; draw3d(); };
for (const [id, key] of [["fux", "u_x"], ["fuy", "u_y"], ["fuz", "u_z"], ["fu", "|u|"], ["fs1", "sigma_1"], ["fs3", "sigma_3"], ["fvm", "sigma_vM"]]) if ($(id)) $(id).onclick = () => { const F = curCase().fields, kc = key + "_comp", k = st.f.endsWith("_comp") && kc in F ? kc : key; if (k in F) { st.f = k; $("field").value = k; draw3d(); } };
if ($("pc")) for (const [id, comp] of [["pc", false], ["pk", true]]) $(id).onclick = () => { const base = /^sigma_/.test(st.f) ? st.f.replace(/_comp$/, "") : "sigma_x"; st.f = comp ? base + "_comp" : base; $("field").value = st.f; draw3d(); };
// ---- load combination: sum_i f_i of the stored tensors and displacements, principal values from the combined tensor ----------
const BASE_CASES = R.cases.filter(c => c.name !== "combination");
function comboPanel() {
  if (!$("combo")) return;
  if (R.meta && R.meta.curve) { $("combo").innerHTML = ""; $("comboNote").textContent = "no combinations: a nonlinear run is one load path, its steps do not superpose"; $("comboApply").hidden = true; return; }
  if (R.meta && R.meta.nonlinear) { $("combo").innerHTML = ""; $("comboNote").innerHTML = '<span class="bad">no combinations: the unilateral contact and bearing of this run make every case its own solution (not superposable); combine the loads in the case instead</span>'; $("comboApply").disabled = true; return; }
  const rows = BASE_CASES.map((c, i) => `<label style="display:flex;gap:8px;align-items:center;margin:2px 0"><input type="number" step="0.1" value="${c.name === "all" ? 0 : 1}" data-ci="${i}" class="combof" style="width:60px"> &times; <b>${c.name}</b> <span class="note">${(c.description || "").slice(0, 70)}</span></label>`);
  $("combo").innerHTML = rows.join("");
  $("comboApply").onclick = combine;
}
function combine() {
  const fs = [...$("combo").querySelectorAll(".combof")].map(el => +el.value);
  const have = BASE_CASES.every(c => c.tensors && c.tensors.sig && c.tensors.eps);
  if (!have) { $("comboNote").innerHTML = '<span class="bad">these results carry no stress tensors (older run): re-run the case</span>'; return; }
  const u = X.map(() => [0, 0, 0]), sig = X.map(() => [0, 0, 0, 0, 0, 0]), eps = X.map(() => [0, 0, 0, 0, 0, 0]);
  const used = [];
  BASE_CASES.forEach((c, i) => { const f = fs[i]; if (!f) return; used.push(`${f} × ${c.name}`);
    for (let n = 0; n < N; n++) { for (let k = 0; k < 3; k++) u[n][k] += f * c.u[n][k]; for (let k = 0; k < 6; k++) { sig[n][k] += f * c.tensors.sig[n][k]; eps[n][k] += f * c.tensors.eps[n][k]; } } });
  if (!used.length) { $("comboNote").innerHTML = '<span class="bad">all factors are zero</span>'; return; }
  const fields = fieldsFromTensors(u, sig, eps);
  const w = -Math.min(...u.map(v => v[2])), s1max = Math.max(...fields.sigma_1.values), vm = fields.sigma_vM.values;
  const cc = {name: "combination", description: "combination " + used.join(" + ") + " of the stored tensors; principal values and von Mises from the combined tensors", u, fields,
    scalars: [{name: "w", value: w, unit: "mm", note: "largest downward deflection of the combination"}, {name: "sigma_1,max", value: s1max, unit: "MPa", note: "largest principal stress of the combination"},
              {name: "sigma_vM,max", value: Math.max(...vm), unit: "MPa", note: "largest von Mises stress"}],
    supports: BASE_CASES[0].supports, loads: BASE_CASES.flatMap((c, i) => fs[i] ? c.loads : []), tensors: {sig, eps}};
  const k = R.cases.findIndex(c => c.name === "combination"); if (k >= 0) R.cases[k] = cc; else R.cases.push(cc);
  st.c = R.cases.findIndex(c => c.name === "combination"); $("comboNote").textContent = "shown: " + used.join(" + "); all();
}
comboPanel();
if ($("quad")) $("quad").onchange = drawQuad;
$("k").oninput = () => { st.kAuto = false; setK(Math.pow(10, +$("k").value)); draw3d(); drawCut(); };
$("kauto").onclick = () => { st.kAuto = true; setK(autoK()); draw3d(); drawCut(); };
$("k1").onclick = () => { st.kAuto = false; setK(1); draw3d(); drawCut(); };
$("undef").onchange = () => { st.undef = $("undef").checked; draw3d(); };
if ($("bolts")) $("bolts").onchange = () => { st.bolts = $("bolts").checked; draw3d(); };
$("edges").onchange = () => { st.edges = $("edges").checked; draw3d(); };
$("bc").onchange = () => { st.bc = $("bc").checked; draw3d(); };
$("mesh").onchange = () => { st.mesh = $("mesh").checked; draw3d(); };
$("cmin").onchange = () => { st.cmin = +$("cmin").value; draw3d(); };
$("crpanel").hidden = !(R.meta && R.meta.cracks);
$("secpanel").hidden = !(R.meta && R.meta.coupon);
if (!$("secpanel").hidden) { const q = $("secx"); q.min = lo[0]; q.max = hi[0]; q.value = st.sec; q.oninput = () => { st.sec = +q.value; secChart(); stChart(); }; }
$("bands").onchange = () => { st.bands = +$("bands").value; draw3d(); };
$("scale").onchange = () => { const v = $("scale").value; const manual = v === "m";
  if (manual) { const F = curField(), sc = scale(F.values, F.signed, F); st.range = [sc.mn, sc.mx]; $("smin").value = +sc.mn.toPrecision(4); $("smax").value = +sc.mx.toPrecision(4); }
  st.clip = manual ? "m" : +v; $("smin").disabled = $("smax").disabled = !manual; draw3d(); };
for (const id of ["smin", "smax"]) $(id).onchange = () => { st.range = [+$("smin").value, +$("smax").value]; if (st.clip === "m") draw3d(); };
$("iso").onchange = () => { st.iso = $("iso").checked; draw3d(); };
$("cutOn").onchange = () => { st.cut = $("cutOn").checked; draw3d(); drawCut(); };
document.querySelectorAll('input[name="x_ax"]').forEach(r => r.onchange = () => { st.ax = +r.value; st.s = 0.5 * (lo[st.ax] + hi[st.ax]); draw3d(); drawCut(); });
$("s").oninput = () => { st.s = +$("s").value; draw3d(); drawCut(); };
const setView = (az, el) => { view.az = az; view.el = el; view.zoom = 1; view.pan = [0, 0]; orbit(); };
$("vIso").onclick = () => setView(-35, 30); $("vTop").onclick = () => setView(0, 90); $("vBottom").onclick = () => setView(0, -90); $("vFront").onclick = () => setView(0, 0); $("vBack").onclick = () => setView(180, 0);
$("vSide").onclick = () => setView(-90, 0); $("vSideB").onclick = () => setView(90, 0); $("vCentre").onclick = () => { view.zoom = 1; view.pan = [0, 0]; orbit(); };
function reframe() { drawTriad(); main.frame(view.box, view.zoom, view.pan); main.render(); for (const V of [rvv, crv]) if (V) { V.frame(view.box, view.zoom, view.pan); V.render(); } for (const V of quads) if (V && $("quad") && $("quad").checked) { V.frame(view.box, view.zoom, view.pan); V.render(); }
  for (const V of cmps) if (V && V.Xd) { V.frame(screenBox(V.Xd), view.zoom, view.pan); V.render(); } }
const observers = [];
if (window.ResizeObserver && R.meta && R.meta.curve && document.body.classList.contains("compact")) { const ro = new ResizeObserver(() => { if (window.__explorer) { nlPanel(); stChart(); secChart(); } }); ro.observe($("nlchart")); observers.push(ro); }
window.__unmount[prefix] = () => {
  for (const ro of observers) ro.disconnect();
  if (window.__nlPlay) { clearInterval(window.__nlPlay); window.__nlPlay = null; } if ($("nlplay")) $("nlplay").textContent = "play";
  for (const V of [main, rvv, crv, ...quads, ...cmps]) if (V) V.clear();
  CMAP_TEX.dispose();
};
for (const V_ of [main, rvv, crv]) if (V_) (() => {             // mouse, on both views: orbit (rebuilds the camera), shift-pan and wheel-zoom (reframe only, no rebuild)
  const cv = V_.canvas; let drag = null;
  const perPixel = () => main.frameW / (cv.clientWidth || 600);                                   // world mm per CSS pixel
  cv.onpointerdown = e => { drag = {x: e.clientX, y: e.clientY, az: view.az, el: view.el, pan: view.pan.slice(), mode: e.shiftKey ? "pan" : "orbit"}; cv.setPointerCapture(e.pointerId); cv.style.cursor = "grabbing"; };
  cv.onpointermove = e => { if (!drag) return;
    if (drag.mode === "pan") { const s = perPixel(); view.pan = [drag.pan[0] - (e.clientX - drag.x) * s, drag.pan[1] + (e.clientY - drag.y) * s]; reframe(); return; }
    view.az = ((drag.az + 0.5 * (e.clientX - drag.x) + 540) % 360) - 180; view.el = Math.max(-90, Math.min(90, drag.el + 0.5 * (e.clientY - drag.y))); orbit(); };
  cv.onpointerup = cv.onpointercancel = () => { drag = null; cv.style.cursor = "grab"; };
  cv.onwheel = e => { if (!view.box) return; e.preventDefault();
    const r = cv.getBoundingClientRect(), fx = (e.clientX - r.left) / r.width - 0.5, fy = 0.5 - (e.clientY - r.top) / r.height;   // cursor in the frame, -0.5..0.5
    const w0 = main.frameW, h0 = main.frameH;
    view.zoom = Math.max(0.25, Math.min(40, view.zoom * Math.exp(-0.0015 * e.deltaY)));
    main.frame(view.box, view.zoom, view.pan);
    view.pan = [view.pan[0] + fx * (w0 - main.frameW), view.pan[1] + fy * (h0 - main.frameH)];            // keep the point under the cursor
    reframe(); };
  if (window.ResizeObserver) { const ro = new ResizeObserver(() => { if (view.box) reframe(); }); ro.observe(cv); observers.push(ro); }
})();
$("cutOn").checked = st.cut; document.querySelector(`input[name="x_ax"][value="${st.ax}"]`).checked = true;
$("bands").value = st.bands; $("iso").checked = st.iso;
if (location.hash.includes("k=") || (R.meta && R.meta.open)) st.kAuto = false;                                   // a factor given in the URL is kept, otherwise auto
setK(st.kAuto ? autoK() : st.k); all();
function profile() {                                              // milliseconds of every build step of the large view
  const T = (f) => { const t0 = performance.now(); const r = f(); return [performance.now() - t0, r]; };
  const C = curCase(), F = curField(), sc = scale(F.values, F.signed, F);
  const [tDef, Xd] = T(() => deformed());
  const [tClear] = T(() => main.clear());
  const [tTri] = T(() => triangleMesh(Xd, F, sc, main));
  const [tMesh] = T(() => segments(main, pairPositions(TRI_EDGES, Xd), 0x555555, {opacity: 0.45}));
  const [tEdges] = T(() => segments(main, pairPositions(ED, Xd), 0x000000));
  const [tBc] = T(() => bcObjects(C, Xd));
  const [tUndef] = T(() => segments(main, pairPositions(ED, X), 0x8899aa, {dashed: true}));
  const [tBox] = T(() => { view.box = frameBox(); main.frame(view.box, view.zoom, view.pan); });
  const [tRender] = T(() => main.render());
  return {deformed: tDef, clear: tClear, triangles: tTri, meshLines: tMesh, facetEdges: tEdges, bc: tBc, undeformed: tUndef, frame: tBox, render: tRender};
}
window.__explorer = {view, st, main, quads, cmps, draw3d, orbit, profile, compare, R, basis, reframe, nlPanel};                 // the state and viewers, for inspection and headless tests

}
"""

#: three.js (vendored UMD build, fesolver/vendor/three.min.js) inlined ahead of the explorer script so that
#: every page stays one self-contained file; the explorer renders its 3D views with WebGL since 2026-10-07
THREE_JS = (Path(__file__).parent / "vendor" / "three.min.js").read_text(encoding="utf-8")
EXPLORER_JS = THREE_JS + "\n" + _EXPLORER_JS

TEMPLATE = (r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Waterbomb FE results explorer</title>
<style>
body{font-family:Georgia,"Times New Roman",serif;margin:0;background:#fcfcfb;color:#0b0b0b;font-size:14px}
""" + EXPLORER_CSS + r"""</style></head><body>
""" + EXPLORER_BODY + r"""
<script>
""" + EXPLORER_JS + r"""
mountExplorer(__DATA__);
</script></body></html>
""")


def export_explorer(results, path=None):
    """Write the explorer page for ``results`` (a ``Results`` or its dict); returns the HTML."""
    data = results.to_dict() if hasattr(results, "to_dict") else results
    js = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    html = TEMPLATE.replace("__CW__", json.dumps(COOLWARM)).replace("__DATA__", js)
    if path is not None:
        Path(path).write_text(html, encoding="utf-8")
    return html


class _HtmlDisplay:
    """Object a notebook renders as HTML (``_repr_html_``), printed as a short note."""

    def __init__(self, html, note):
        self._html, self._note = html, note

    def _repr_html_(self):
        return self._html

    def __repr__(self):
        return self._note


def notebook_embed(results_or_html, height=1150):
    """The explorer page as an ``<iframe srcdoc>`` for a notebook cell, the way
    the assembly-finder notebook and the MDO dashboard embed their pages: the
    whole page sits in the attribute, so the output is stored in the .ipynb and
    works without the file; ``display(notebook_embed(results))``."""
    page = results_or_html if isinstance(results_or_html, str) else export_explorer(results_or_html)
    src = page.replace("&", "&amp;").replace("'", "&#39;")
    iframe = (f"<iframe srcdoc='{src}' width=\"100%\" height=\"{int(height)}\" title=\"FE results explorer\" "
              f"style=\"border:1px solid #e6e5e1;border-radius:4px;background:#fcfcfb;box-sizing:border-box;display:block\"></iframe>")
    return _HtmlDisplay(iframe, f"<FE results explorer embed, {len(iframe.encode()) / 1024:.0f} kB>")


def main(argv=None):
    ap = argparse.ArgumentParser(description="write the HTML results explorer of a results file")
    ap.add_argument("results", help="results JSON written by fesolver (Results.save)")
    ap.add_argument("-o", "--out", default=None, help="output HTML (default: next to the results file)")
    a = ap.parse_args(argv)
    from .results import Results
    res = Results.load(a.results)
    out = a.out or str(Path(a.results).with_suffix(".html"))
    export_explorer(res, out)
    print("wrote", out)


if __name__ == "__main__":
    main()
