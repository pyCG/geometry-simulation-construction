"""
Interactive explorer of the assembly finder: one self-contained HTML page.

``export_explorer(path, L, h, ...)`` writes a page with the closed forms of
``assembly_finder`` ported to JavaScript (no external library by default:
HTML, SVG and JavaScript only, so it loads instantly, works offline and
inside a notebook iframe).  The page

* takes the target assembly size ``L^A_x, L^A_y, L^A_z``, the plate
  thickness ``h``, the offset ``e_y``, the limits (offset minimum ``e_min``,
  mould ``L^M_x,max x L^M_y,max``) and,
  optionally, a prescribed offset ``e_x`` (then the fold angle is
  ``gamma_from_ex``) as inputs;
* scans every unit count ``(n_x, n_y)`` up to the given maxima, computes the
  admissible interval of the fold angle in closed form
  (``assembly_finder.admissible_gamma_interval``) and the admissible interval
  of ``e_y`` (``admissible_ey_interval``), and lists the admissible counts
  with their intervals, fewest pieces first, the way ``suggest_counts`` does
  (the rejected counts are only counted in the status line; their reasons are
  in ``enumerate_module_counts``);
* on a click draws the assembly in plan (full, half and quarter pieces on the
  lattice, target rectangle dashed) and the full module ``E`` in 3D as the
  package's ``TM`` or ``TMSE`` mesh (mirrored into the four quarters): an
  orthographic SVG view, back-face culling and painter's algorithm, rotated with the mouse, facets
  coloured by their normal thickness ``t_I .. t_VII`` with the values in a
  legend under the view (shown for the designer to judge, not a limit);
* lets the fold angle and ``e_y`` be moved inside the family with sliders,
  updating the parameters, the views, the violated limits and the
  ``WaterbombModule`` call to paste into Python.

Optionally the 3D view can be a k3d scene instead (``k3d="inline"`` embeds
the k3d standalone bundle of the installed package, a few MB; ``k3d="cdn"``
loads it from jsDelivr); the default ``k3d=None`` is the SVG page, which is
much faster and needs nothing.
"""
from __future__ import annotations

import base64
import json
import zlib
from pathlib import Path

from assembly_finder import DEFAULT_H, GAMMA_BOUNDS

K3D_VERSION = "2.17.0"      # bundle version used by the cdn variant when k3d is not importable

TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Waterbomb assembly explorer</title>
<style>
body{font-family:Georgia,"Times New Roman",serif;margin:0;background:#fcfcfb;color:#0b0b0b;font-size:14px}
header{padding:10px 16px;border-bottom:1px solid #e6e5e1;display:flex;flex-wrap:wrap;gap:10px;align-items:flex-end}
header h1{font-size:15px;margin:0 12px 4px 0;font-weight:normal;width:100%}
label.f{display:flex;flex-direction:column;font-size:11px;color:#52514e}
label.f>span{white-space:nowrap}
label.f input{width:74px;font:inherit;font-size:13px;padding:2px 4px;border:1px solid #c9c8c3;border-radius:3px}
button{font:inherit;padding:4px 10px;border:1px solid #00549f;background:#fff;color:#00549f;border-radius:3px;cursor:pointer}
button:hover{background:#eef3fa} button.s{font-size:11px;padding:2px 7px}
main{display:grid;grid-template-columns:minmax(360px,600px) 1fr;gap:12px;padding:12px 16px}
table{border-collapse:collapse;width:100%;font-size:12px}
th,td{padding:3px 5px;border-bottom:1px solid #e6e5e1;text-align:right;white-space:nowrap}
th{color:#52514e;font-weight:normal} td:first-child,th:first-child{text-align:left}
tr.cand{cursor:pointer} tr.cand:hover{background:#eef3fa} tr.sel{background:#dfe9f7}
.panel{border:1px solid #e6e5e1;border-radius:4px;padding:8px 10px;background:#fff;margin-bottom:10px;overflow-x:auto}
h2{font-size:12px;margin:0 0 6px;color:#52514e;font-weight:normal;text-transform:uppercase;letter-spacing:.04em}
.views{display:grid;grid-template-columns:1fr 1fr;gap:10px}
svg{width:100%;height:auto;display:block}
.k3d{position:relative;width:100%;height:440px;border:1px solid #e6e5e1;border-radius:3px;background:#fff}
.params{display:grid;grid-template-columns:repeat(auto-fill,minmax(130px,1fr));gap:3px 12px;font-size:12px}
.params b{font-weight:normal;color:#52514e}
.grp{margin:4px 0 8px} .grp h3{font-size:11px;margin:0 0 3px;color:#52514e;font-weight:normal;text-transform:uppercase;letter-spacing:.04em;border-bottom:1px solid #eeede9}
.legend{font-size:11px;margin-top:4px;display:flex;flex-wrap:wrap;gap:4px 12px;align-items:center}
.legend label{cursor:pointer}
.sl{display:grid;grid-template-columns:70px 1fr 200px;gap:8px;align-items:center;font-size:12px;margin-top:6px}
input[type=range]:disabled{opacity:.35}
label.f span.note{display:inline-flex;align-items:center;gap:2px}
input[type=range]{width:100%}
pre{background:#f4f4f2;padding:6px 8px;font-size:11px;overflow:auto;border-radius:3px;margin:6px 0 0}
.note{font-size:11px;color:#52514e} .bad{color:#cc071e} .ok{color:#00549f}
.vars{display:flex;flex-wrap:wrap;gap:4px 24px;margin-top:6px;align-items:flex-start} .vars table{width:auto} .vars th,.vars td{text-align:left;white-space:normal;font-size:11px;color:#52514e;vertical-align:top;padding:2px 6px} .vars td:first-child,.vars th:first-child{white-space:nowrap}
[hidden]{display:none!important}
@media(max-width:900px){main{grid-template-columns:1fr}.views{grid-template-columns:1fr}}
</style>
__K3D_HEAD__
</head><body>
<header>
 <h1>Waterbomb assembly explorer &mdash; which unit counts and module parameters give a flat assembly of the required size (L<sup>A</sup> = assembly, L<sup>M</sup> = one full module, t<sub>I</sub> &hellip; t<sub>VII</sub> = facet thicknesses in their normal direction)</h1>
 <label class="f"><span>L<sup>A</sup><sub>x</sub> [mm]</span><input id="Lx" type="number" step="10"></label>
 <label class="f"><span>L<sup>A</sup><sub>y</sub> [mm]</span><input id="Ly" type="number" step="10"></label>
 <label class="f"><span>L<sup>A</sup><sub>z</sub> [mm]</span><input id="Lz" type="number" step="1"></label>
 <label class="f"><span>h [mm]</span><input id="h" type="number" step="1"></label>
 <label class="f"><span>e<sub>y</sub> [mm]</span><input id="ey0" type="number" step="1"></label>
 <label class="f"><span>e<sub>x</sub> [mm] <span class="note"><input type="checkbox" id="fixEx"> fix</span></span><input id="ex" type="number" step="1"></label>
 <label class="f"><span>e<sub>min</sub> [mm]</span><input id="emin" type="number" step="1"></label>
 <label class="f"><span>L<sup>M</sup><sub>x,max</sub> [mm]</span><input id="Wmax" type="number" step="10"></label>
 <label class="f"><span>L<sup>M</sup><sub>y,max</sub> [mm]</span><input id="Dmax" type="number" step="10"></label>
 <label class="f"><span>t<sub>V,min</sub> [mm]</span><input id="tmin" type="number" step="0.5" min="0"></label>
 <label class="f"><span>textile layers</span><input id="nlay" type="number" step="1" min="0"></label>
 <label class="f"><span>formworks</span><input id="nform" type="number" step="1" min="1"></label>
 <label class="f"><span>n<sub>x</sub> &le;</span><input id="nxmax" type="number" step="1" min="1"></label>
 <label class="f"><span>n<sub>y</sub> &le;</span><input id="nymax" type="number" step="1" min="1"></label>
 <button id="run">list admissible n<sub>x</sub> &times; n<sub>y</sub></button>
 <span class="note" id="status"></span>
</header>
<main>
 <section class="panel">
  <h2>Admissible unit counts, fewest pieces first</h2>
  <table id="cands"><thead><tr><th>#</th><th>n<sub>x</sub>&times;n<sub>y</sub></th><th>pieces</th><th>modules</th><th>unit [mm]</th><th>e<sub>x</sub> admissible [mm]</th><th>e<sub>y</sub> admissible [mm]</th><th>e<sub>x</sub></th><th>&gamma; [rad]</th><th>t<sub>V</sub> = t<sub>VI</sub></th><th>L<sup>M</sup><sub>x</sub>&times;L<sup>M</sup><sub>y</sub> [mm]</th></tr></thead><tbody></tbody></table>
  <div class="vars">
   <table><thead><tr><th>variable</th><th>meaning</th></tr></thead><tbody>
    <tr><td>L<sup>A</sup><sub>x</sub></td><td>length of the assembly in the global x direction</td></tr>
    <tr><td>L<sup>A</sup><sub>y</sub></td><td>length of the assembly in the global y direction</td></tr>
    <tr><td>L<sup>A</sup><sub>z</sub></td><td>height of the assembly in the global z direction</td></tr>
    <tr><td>h</td><td>thickness of the plate, the height of the vertical extrusion of the facets</td></tr>
    <tr><td>&gamma;</td><td>folding angle of the central hinge of the crease pattern; a right angle is the unfolded sheet</td></tr>
    <tr><td>e<sub>x</sub></td><td>offset of the quarters along x, half the width of the central zone in x</td></tr>
    <tr><td>e<sub>y</sub></td><td>offset of the quarters along y, half the depth of the central zone in y</td></tr>
    <tr><td>L<sup>M</sup><sub>x</sub>, L<sup>M</sup><sub>y</sub></td><td>length of one full module in the x and in the y direction, measured on the package kind shown (TM is the plate envelope, TMSE adds the slit extensions)</td></tr>
    <tr><td>L<sup>M</sup><sub>x,max</sub>, L<sup>M</sup><sub>y,max</sub></td><td>largest module lengths the mould can take</td></tr>
    <tr><td>t<sub>V,min</sub></td><td>smallest ridge-facet thickness the design accepts; leave it at zero to report the thicknesses without limiting them</td></tr>
    <tr><td>textile layers</td><td>how many layers of reinforcement go into one module, which multiplies the flat pattern area</td></tr>
    <tr><td>formworks</td><td>how many moulds are available, which turns the number of pieces into the number of castings</td></tr>
    <tr><td>n<sub>x</sub>, n<sub>y</sub></td><td>number of periodic units along x and along y</td></tr>
   </tbody></table>
  </div>
 </section>
 <section>
  <div class="panel"><h2 id="selTitle">Selected assembly</h2>
   <div class="views">
    <div><svg id="plan"></svg></div>
    <div>
     <div id="k3d" class="k3d" hidden></div>
     <div id="fallback"><svg id="mod"></svg></div>
     <div class="legend" id="legend"></div>
     <div class="legend"><span>kind:</span><label><input type="radio" name="kind" value="TM" checked> TM</label><label><input type="radio" name="kind" value="TMS"> TMS</label><label><input type="radio" name="kind" value="TMSE"> TMSE</label>
      <button class="s" id="viewReset" hidden>reset view</button> <button class="s" id="viewTop" hidden>top view</button>
      <span class="note">drag: orbit &middot; wheel: zoom &middot; shift-drag: pan</span></div>
    </div>
   </div>
  </div>
  <div class="panel"><h2>Module parameters (move inside the family)</h2>
   <div id="params"></div>
   <div class="sl"><span>e<sub>x</sub> [mm]</span><input type="range" id="g" step="0.1"><span id="gv"></span></div>
   <div class="sl"><span>e<sub>y</sub> [mm]</span><input type="range" id="ey" step="0.5"><span id="eyv"></span></div>
   <div class="note" id="viol"></div>
   <p class="note">The sliders do not deform a fixed module: every position is a different design. The family is parametrised by the two slit widths and the fold angle &gamma; is an output of e<sub>x</sub>; &gamma; is the fold angle of the crease pattern of the package (&gamma; = &pi;/2 is the unfolded sheet). For each &gamma; the closed forms recompute a from L<sup>A</sup><sub>z</sub>, c from the flatness condition c = a(1 &minus; sin &gamma;)/cos&sup2;&gamma; (&theta; = 0 in <code>kinematics.py</code>), e<sub>x</sub> from L<sup>A</sup><sub>x</sub> and b from L<sup>A</sup><sub>y</sub>; the module is then built by <code>WaterbombModule</code> with exactly these arguments, so its kinematics (z<sup>&#8925;</sup>, y<sup>&#8925;</sup>, &theta;, R<sub>x</sub>, the coupling translation) are the package's own. The thick module is the vertical extrusion of the facets by h (<code>TM.py</code>), so a facet with unit normal n is t = h |n<sub>z</sub>| thick in its normal direction. For the seven facets of the quarter, numbered as in <code>I_ur_SURFACES_ZTM</code>: t<sub>I</sub> = t<sub>III</sub> = h (central panel and ridge strip, horizontal), t<sub>II</sub> = h sin &gamma; (strip from C up to V), t<sub>IV</sub> = t<sub>VII</sub> = h y<sup>&#8925;</sup>/b (fold facet C&ndash;U&ndash;H and outer facet V&ndash;M&ndash;Q&ndash;W), t<sub>V</sub> = t<sub>VI</sub> = h sin &gamma; y<sup>&#8925;</sup>/b (the two facets at the ridge V&ndash;U that carries the slit, the thinnest: they become vertical walls and their thickness vanishes for &gamma; &rarr; 0). h is an input; the thicknesses are computed and shown, not constrained.</p>
   <pre id="py"></pre>
  </div>
 </section>
</main>
<script>
const CFG = __CONFIG__;
const $ = id => document.getElementById(id);
const COL = {E: "#6f8fe0", V: "#e0e0e0", H: "#e0e0e0", Q: "#e8877a"};
const RED = "#cc071e", BLUE = "#00549f";
// facet classes by thickness: 0 = I, III (horizontal), 1 = II, 2 = IV, VII, 3 = V, VI (ridge facets, the thinnest), 4 = extrusion sides
const FACET_CLASS = [0, 1, 0, 2, 3, 3, 2], CLASS_HEX = [0x6f8fe0, 0xe8a06a, 0x7fbf9f, 0xe07070, 0xc8c8c8], CLASS_HSL = [[218, 55], [28, 70], [150, 45], [0, 65], [0, 0]];
const CLASS_NAME = ["t<sub>I</sub> = t<sub>III</sub>", "t<sub>II</sub>", "t<sub>IV</sub> = t<sub>VII</sub>", "t<sub>V</sub> = t<sub>VI</sub>"];
const SHORT = {"fold angle range": "fold angle range", "offset e_x >= e_min": "e<sub>x</sub> &ge; e<sub>min</sub>", "mould L^M_x": "mould L<sup>M</sup><sub>x</sub>",
               "a_max": "a<sub>max</sub>", "offset e_y >= e_min": "e<sub>y</sub> &ge; e<sub>min</sub>",
               "t_V >= t_min": "t<sub>V</sub> &ge; t<sub>V,min</sub>", "w > 0": "y<sup>&#8925;</sup> &gt; 0", "mould L^M_y": "mould L<sup>M</sup><sub>y</sub>", "e_x prescribed": "e<sub>x</sub> prescribed"};

// ---- closed forms of assembly_finder.py (the family, z_corner = L_z - h fixed) ---------------
function closedForm(L, g, ey, h, nx, ny) {
  const zf = L[2] - h; if (zf <= 0 || g <= 0 || g >= Math.PI / 2) return null;
  const sg = Math.sin(g), cg = Math.cos(g);
  const a = zf * (1 + sg) / cg, c = zf / cg, lam = h / zf;
  const ex = 0.5 * (L[0] / (2 * nx) - (L[2] + (L[2] + zf) * sg) / cg);
  const yf = (L[1] / (2 * ny) - 2 * ey) * zf / L[2]; if (yf <= 0) return null;
  const b = Math.hypot(yf, zf);
  const r = yf / b, t = {I: h, II: h * sg, III: h, IV: h * r, V: h * sg * r, VI: h * sg * r, VII: h * r};
  return {a, b, c, gamma: g, ex, ey, h, nx, ny, zf, yf, lam, sg, cg, t, tV: h * sg * r,
          Px: a * (1 + lam) + c * sg + 2 * ex, Py: yf * (1 + lam) + 2 * ey,
          W: 2 * (a + c * sg + 2 * ex), D: 2 * (yf + ey), Hb: zf + h};
}
const exSup = (L, h, nx) => 0.5 * (L[0] / (2 * nx) - L[2]);                 // e_x(gamma -> 0)
function gammaFromEx(L, ex, h, nx) {                                       // closed-form inverse of e_x(gamma)
  const zf = L[2] - h, Rp = L[0] / (2 * nx) - 2 * ex; if (Rp < L[2]) return null;
  const B = L[2] + zf; return Math.acos(L[2] / Math.hypot(Rp, B)) - Math.atan2(B, Rp);
}
function eyInterval(L, h, ny, lim) {                                       // limits that involve e_y alone
  const zf = L[2] - h; let lo = Math.max(lim.emin, 0), bl = "offset e_y >= e_min", hi = L[1] / (4 * ny), bh = "w > 0", hiOpen = true;
  const base = L[1] * zf / (ny * L[2]);                                    // L^M_y at e_y = 0
  if (zf > h) { const e = (base - lim.Dmax) * L[2] / (2 * (zf - h)); if (e > lo) { lo = e; bl = "mould L^M_y"; } }
  else if (zf < h) { const e = (lim.Dmax - base) * L[2] / (2 * (h - zf)); if (e < hi) { hi = e; bh = "mould L^M_y"; hiOpen = false; } }
  else if (base > lim.Dmax) return {lo, hi: -Infinity, hiOpen: false, bl, bh: "mould L^M_y", empty: true};
  return {lo, hi, hiOpen, bl, bh, empty: !(hiOpen ? lo < hi : lo <= hi)};
}
function gammaForTmin(tmin, yf, zf, h) {
  // af.gamma_for_t_min: the thinnest facets are the two at the ridge,
  // t_V = h sin(gamma) w / b with b = hypot(w, z_corner), so t_V >= t_min is
  // sin(gamma) >= t_min b / (h w) and inverts in one arcsine.  null = vacuous,
  // NaN = unreachable at this y-offset (only a smaller y-offset can help).
  if (!(tmin > 0)) return null;
  if (!(yf > 0)) return NaN;
  const S = tmin * Math.hypot(yf, zf) / (h * yf);
  return S > 1 ? NaN : Math.asin(S);
}
function gammaInterval(L, h, nx, ny, ey, lim) {                            // limits as bounds on gamma
  const zf = L[2] - h, ivy = eyInterval(L, h, ny, lim);
  const none = r => ({lo: Infinity, hi: -Infinity, bl: r, bh: r, empty: true});
  const above = ivy.hiOpen ? ey >= ivy.hi : ey > ivy.hi + 1e-9;
  if (ivy.empty) return none(ivy.bl === ivy.bh ? ivy.bh : `${ivy.bl} needs e_y >= ${ivy.lo.toFixed(1)}, ${ivy.bh} needs e_y ${ivy.hiOpen ? "<" : "<="} ${ivy.hi.toFixed(1)}`);
  if (above || ey < ivy.lo - 1e-9) return none(above ? ivy.bh : ivy.bl);
  const yf = (L[1] / (2 * ny) - 2 * ey) * zf / L[2], b = Math.hypot(yf, zf);
  let lo = lim.g[0], bl = "fold angle range", hi = lim.g[1], bh = "fold angle range";
  const elo = Math.max(lim.emin, 0); if (elo > exSup(L, h, nx)) return none("offset e_x >= e_min");
  const gex = gammaFromEx(L, elo, h, nx); if (gex < hi) { hi = gex; bh = "offset e_x >= e_min"; }
  const K = (L[0] / nx - lim.Wmax) / (2 * h);
  if (K > 1) { const gb = 2 * Math.atan(K) - Math.PI / 2; if (gb > lo) { lo = gb; bl = "mould L^M_x"; } }
  if (lim.tmin > 0) {                         // with e_y chosen, a floor on t_V is a floor on gamma
    const gT = gammaForTmin(lim.tmin, yf, zf, h);
    if (Number.isNaN(gT)) return none("t_V >= t_min");
    if (gT !== null && gT > lo) { lo = gT; bl = "t_V >= t_min"; }
  }
  return {lo, hi, bl, bh, empty: !(lo <= hi)};
}
const exOfGamma = (L, g, h, nx) => 0.5 * (L[0] / (2 * nx) - (L[2] * (1 + Math.sin(g)) + (L[2] - h) * Math.sin(g)) / Math.cos(g));
function exInterval(L, h, nx, lim, ny, ey) {  // x-chain limits as bounds on e_x; nx only, unless t_min couples the chains
  const zf = L[2] - h, gLo = lim.g[0], gHi = lim.g[1];
  let lo = Math.max(lim.emin, 0), bl = "offset e_x >= e_min";
  const eHi = exOfGamma(L, gHi, h, nx);       // gamma <= gHi  ->  e_x >= e_x(gHi)
  if (eHi > lo) { lo = eHi; bl = "fold angle range"; }
  let hi = exOfGamma(L, gLo, h, nx), bh = "fold angle range";
  const K = (L[0] / nx - lim.Wmax) / (2 * h); // mould: gamma >= gBox  ->  e_x <= e_x(gBox)
  if (K > 1) { const gBox = 2 * Math.atan(K) - Math.PI / 2;
    if (gBox > gLo) { const eBox = exOfGamma(L, gBox, h, nx); if (eBox < hi) { hi = eBox; bh = "mould L^M_x"; } } }
  if (lim.tmin > 0 && ny !== undefined) {     // t_V >= t_min  ->  gamma >= gT  ->  e_x <= e_x(gT)
    const yf = (L[1] / (2 * ny) - 2 * ey) * zf / L[2], gT = gammaForTmin(lim.tmin, yf, zf, h);
    if (Number.isNaN(gT)) return {lo, hi: -Infinity, bl, bh: "t_V >= t_min", empty: true};
    if (gT !== null) { const eT = exOfGamma(L, gT, h, nx); if (eT < hi) { hi = eT; bh = "t_V >= t_min"; } }
  }
  return {lo, hi, bl, bh, empty: !(lo <= hi)};
}
function violations(d, lim) {
  const v = [], tol = 1e-9;
  if (d.gamma < lim.g[0] - tol || d.gamma > lim.g[1] + tol) v.push("gamma outside the package range [" + lim.g[0] + ", " + lim.g[1] + "]");
  const lo = Math.max(lim.emin, 0);                       // offsets open the central zone: never negative
  if (d.ex < lo - tol) v.push("e_x = " + d.ex.toFixed(1) + (d.ex < 0 ? " < 0 (quarters would overlap)" : " < e_min"));
  if (d.ey < lo - tol) v.push("e_y = " + d.ey.toFixed(1) + (d.ey < 0 ? " < 0 (quarters would overlap)" : " < e_min"));
  if (d.W > lim.Wmax + tol) v.push("module width " + d.W.toFixed(0) + " > L^M_x,max");
  if (d.D > lim.Dmax + tol) v.push("module depth " + d.D.toFixed(0) + " > L^M_y,max");
  if (lim.tmin > 0 && d.t.V < lim.tmin - tol)
    v.push("t<sub>V</sub> = " + d.t.V.toFixed(2) + " < t<sub>V,min</sub>");
  return v;
}
function memberAt(L, g, ey, h, nx, ny, lim, fix) {          // one family member (gamma, or fixed e_x)
  if (fix.ex !== null) { const gg = gammaFromEx(L, fix.ex, h, nx); if (gg === null || gg <= 0) return null;
                         const d = closedForm(L, gg, ey, h, nx, ny); if (d) d.ex = fix.ex; return d; }
  return closedForm(L, g, ey, h, nx, ny);
}

// ---- state ------------------------------------------------------------------------
let lim, L, h, ey0, fix = {ex: null}, cands = [], rejected = [], sel = null, cur = null;
function readInputs() {
  L = [+$("Lx").value, +$("Ly").value, +$("Lz").value]; h = +$("h").value; ey0 = +$("ey0").value;
  lim = {emin: +$("emin").value, Wmax: +$("Wmax").value, Dmax: +$("Dmax").value,
         tmin: +$("tmin").value, g: CFG.gamma};
  fix = {ex: $("fixEx").checked ? +$("ex").value : null};
}
function suggest() {
  readInputs(); cands = []; rejected = [];
  for (let nx = 1; nx <= +$("nxmax").value; nx++) for (let ny = 1; ny <= +$("nymax").value; ny++) {
    const ivy = eyInterval(L, h, ny, lim), ivg = gammaInterval(L, h, nx, ny, ey0, lim), ivx = exInterval(L, h, nx, lim, ny, ey0);
    const row = {nx, ny, pieces: 2 * nx * ny + nx + ny + 1, modules: 2 * nx * ny, ivy, ivg, ivx};
    if (fix.ex !== null) {
      const d = memberAt(L, null, ey0, h, nx, ny, lim, fix);
      const v = d ? violations(d, lim) : ["no fold angle gives e_x = " + fix.ex + " (at most " + exSup(L, h, nx).toFixed(1) + ")"];
      if (v.length) { rejected.push({nx, ny, reason: v[0]}); continue; }
      row.best = d; row.ivx = {lo: d.ex, hi: d.ex, bl: "e_x prescribed", bh: "e_x prescribed", empty: false};
    } else {
      if (ivg.empty) {                                    // e_y outside E_y, or E_x empty: report in the failing coordinate
        const iv = ivx.empty ? ivx : ivy, sym = ivx.empty ? "e<sub>x</sub>" : "e<sub>y</sub>", nd = ivx.empty ? 2 : 1;
        rejected.push({nx, ny, reason: iv.bl === iv.bh || !isFinite(iv.lo) || !isFinite(iv.hi) ? (SHORT[iv.bh] || iv.bh) :
          `${SHORT[iv.bl] || iv.bl} needs ${sym} &ge; ${iv.lo.toFixed(nd)}, ${SHORT[iv.bh] || iv.bh} needs ${sym} &le; ${iv.hi.toFixed(nd)}`}); continue; }
      row.best = memberAt(L, null, ey0, h, nx, ny, lim, {ex: 0.5 * (ivx.lo + ivx.hi)});
    }
    cands.push(row);
  }
  cands.sort((p, q) => p.pieces - q.pieces || p.nx - q.nx || p.ny - q.ny);
  const tb = $("cands").querySelector("tbody"); tb.innerHTML = "";
  cands.forEach((c, k) => {
    const tr = document.createElement("tr"); tr.className = "cand";
    tr.innerHTML = `<td>${k + 1}</td><td>${c.nx}&times;${c.ny}</td><td>${c.pieces}</td><td>${c.modules}</td>` +
      `<td>${(L[0] / c.nx).toFixed(0)}&times;${(L[1] / c.ny).toFixed(0)}</td><td>${c.ivx.lo.toFixed(1)} &ndash; ${c.ivx.hi.toFixed(1)}</td>` +
      `<td>${c.ivy.lo.toFixed(1)} &ndash; ${c.ivy.hi.toFixed(1)}</td>` +
      `<td>${c.best.ex.toFixed(1)}</td><td>${c.best.gamma.toFixed(3)}</td><td>${c.best.tV.toFixed(2)}</td><td>${c.best.W.toFixed(0)}&times;${c.best.D.toFixed(0)}</td>`;
    tr.onclick = () => select(k); tb.appendChild(tr);
  });
  const mode = fix.ex !== null ? "; e_x prescribed, one member per count" : "";
  $("status").textContent = (cands.length ? cands.length + " admissible counts of " + ($("nxmax").value * $("nymax").value) :
    "no admissible count: relax e_min, the mould or the prescribed offset, or change L") + mode;
  if (cands.length) select(0); else { sel = null; cur = null; render(); }
}
function select(k) {
  sel = k; cur = cands[k].best;
  [...$("cands").querySelectorAll("tr.cand")].forEach((tr, i) => tr.classList.toggle("sel", i === k));
  const ivx = cands[k].ivx;
  $("g").min = Math.min(ivx.lo, cur.ex); $("g").max = Math.max(ivx.hi, cur.ex);
  $("g").step = 0.1; $("g").value = cur.ex; $("g").disabled = fix.ex !== null;
  $("ey").min = 0; $("ey").max = Math.max(0, L[1] / (4 * cands[k].ny) - 0.5); $("ey").value = cur.ey;
  render();
}
function moveInFamily() {
  if (!cands.length || sel === null) return;
  const c = cands[sel];
  const d = memberAt(L, null, +$("ey").value, h, c.nx, c.ny, lim, fix.ex !== null ? fix : {ex: +$("g").value});
  if (d) { cur = d; $("g").value = d.ex; } render();
}

// ---- plan view --------------------------------------------------------------------
function pieces(d) {
  const out = [];
  for (let i = 0; i <= 2 * d.nx; i++) for (let j = 0; j <= 2 * d.ny; j++) {
    if ((i + j) % 2) continue;
    const cx = i * d.Px, cy = j * d.Py, w = d.W / 2, dd = d.D / 2;
    const left = i === 0, right = i === 2 * d.nx, bot = j === 0, top = j === 2 * d.ny;
    let x0 = cx - w, x1 = cx + w, y0 = cy - dd, y1 = cy + dd, t = "E";
    if (left) { x0 = cx; t = "V_r"; } if (right) { x1 = cx; t = "V_l"; }
    if (bot) { y0 = cy; t = "H_u"; } if (top) { y1 = cy; t = "H_l"; }
    if ((left || right) && (bot || top)) t = "Q_" + (bot ? "u" : "l") + (left ? "r" : "l");
    out.push({x0, x1, y0, y1, cx, cy, t});
  }
  return out;
}
function drawPlan(d) {
  const svg = $("plan"); if (!d) { svg.innerHTML = ""; return; }
  const Lx = 2 * d.nx * d.Px, Ly = 2 * d.ny * d.Py, m = 0.06 * Math.max(Lx, Ly);
  svg.setAttribute("viewBox", `${-m} ${-m} ${Lx + 2 * m} ${Ly + 2 * m}`);
  const fs = Math.max(Lx, Ly) / 45;
  let s = `<g transform="translate(0,${Ly}) scale(1,-1)">`;
  for (const p of pieces(d))
    s += `<rect x="${p.x0}" y="${p.y0}" width="${p.x1 - p.x0}" height="${p.y1 - p.y0}" fill="${COL[p.t[0]]}" fill-opacity="0.55" stroke="#000" stroke-width="${fs / 10}"><title>${p.t} at site (${Math.round(p.cx / d.Px)}, ${Math.round(p.cy / d.Py)})</title></rect>`;
  for (const p of pieces(d)) s += `<circle cx="${p.cx}" cy="${p.cy}" r="${fs / 4}" fill="#000"/>`;
  s += `<rect x="0" y="0" width="${Lx}" height="${Ly}" fill="none" stroke="${RED}" stroke-width="${fs / 6}" stroke-dasharray="${fs} ${fs / 2}"/></g>`;
  for (const p of pieces(d)) s += `<text x="${p.cx + fs / 4}" y="${Ly - p.cy - fs / 4}" font-size="${fs * 0.8}" font-family="Georgia,serif">${p.t}</text>`;
  s += `<text x="${Lx / 2}" y="${Ly + m * 0.7}" font-size="${fs}" text-anchor="middle" font-family="Georgia,serif">L<tspan font-size="${fs * 0.7}" dy="${-fs * 0.4}">A</tspan><tspan font-size="${fs * 0.7}" dy="${fs * 0.7}">x</tspan><tspan dy="${-fs * 0.3}"> = ${Lx.toFixed(1)} mm</tspan></text>`;
  s += `<text transform="translate(${-m * 0.6},${Ly / 2}) rotate(-90)" font-size="${fs}" text-anchor="middle" font-family="Georgia,serif">L<tspan font-size="${fs * 0.7}" dy="${-fs * 0.4}">A</tspan><tspan font-size="${fs * 0.7}" dy="${fs * 0.7}">y</tspan><tspan dy="${-fs * 0.3}"> = ${Ly.toFixed(1)} mm</tspan></text>`;
  svg.innerHTML = s;
}

// ---- module in 3D: TM mesh of the package (ZTM nodes + extrusion, mirrored to E) ----------
// faces of TM.py: 0-6 lower faces of facets I-VII, 7-13 their upper faces, 14-23 the extrusion sides
const FACES_TM = [[7,8,4,3],[8,9,5,4],[9,10,6,5],[3,4,1,0],[4,5,1],[5,2,1],[5,6,11,2],
  [19,20,16,15],[20,21,17,16],[21,22,18,17],[15,16,13,12],[16,17,13],[17,14,13],[17,18,23,14],
  [7,8,20,19],[8,9,21,20],[9,10,22,21],[10,6,18,22],[6,11,23,18],[11,2,14,23],[2,1,13,14],[1,0,12,13],[0,3,15,12],[3,7,19,15]];
const faceClass = k => k < 14 ? FACET_CLASS[k % 7] : 4;
const sub3 = (p, q) => [p[0]-q[0], p[1]-q[1], p[2]-q[2]], add3 = (p, q) => [p[0]+q[0], p[1]+q[1], p[2]+q[2]];
function lineLine(p1, p2, p3, p4) {                        // TMSE.line_line_intersection: midpoint of the closest points
  const d1 = sub3(p2, p1), d2 = sub3(p4, p3), r = sub3(p1, p3), dot = (u, v) => u[0]*v[0] + u[1]*v[1] + u[2]*v[2];
  const a = dot(d1, d1), b = dot(d1, d2), c = dot(d2, d2), dd = dot(d1, r), e = dot(d2, r), den = a * c - b * b;
  const t = (b * e - c * dd) / den, u = (a * e - b * dd) / den;
  const c1 = add3(p1, d1.map(v => t * v)), c2 = add3(p3, d2.map(v => u * v));
  return [0.5 * (c1[0] + c2[0]), 0.5 * (c1[1] + c2[1]), 0.5 * (c1[2] + c2[2])];
}
function quarterMesh(d, kind) {
  // nodes X and faces F of the UR quarter as the package builds them: ZTM -> TM -> TMS -> TMSE (shifted by e)
  const {a, c, sg, cg, yf, zf, ex, ey, h, lam, Px, Py} = d;
  const C = [0,0,0], H = [0,yf,zf], U = [a,yf,zf], V = [c*sg,0,c*cg], M = [a+c*sg,0,c*cg];
  const W = [V[0]+a, V[1]+yf, V[2]-zf];                    // V - (U * s_ll) with R_x = I
  const X = [add3(H,[0,ey,0]), add3(U,[ex,ey,0]), add3(W,[ex,ey,0]), [0,ey,0], add3(C,[ex,ey,0]), add3(V,[ex,ey,0]),
             add3(M,[2*ex,ey,0]), [0,0,0], add3(C,[ex,0,0]), add3(V,[ex,0,0]), add3(M,[2*ex,0,0]), add3(W,[2*ex,ey,0])];
  X.push(...X.map(p => [p[0], p[1], p[2] + h]));           // TM.py: vertical extrusion, nodes 12..23
  const F = FACES_TM.map(f => f.slice());
  if (kind === "TM") return {X, F};
  // TMS.py: the slit is the intersection of the plate V-W-U with the same plate of the neighbour; under the flat rule it is
  // a parallelogram prism along the ridge V-U from U to the two-fold centre (y = w (1 + lam)/2), cross-section offsets:
  // A on the ridge, B = (D, 0, -h/2), C = (2D, 0, 0), Dp = (D, 0, h/2) with D = (h/2) tan(gamma); stacked as X_slit rows
  const D = 0.5 * h * sg / cg, ridge = y => [c*sg + c * y / yf + ex, y + ey, zf], st = [yf, 0.5 * yf * (1 + lam)];
  const S = o => st.map(y => add3(ridge(y), o));
  const B = S([D,0,-h/2]), A = S([0,0,0]), Cc = S([2*D,0,0]), Dp = S([D,0,h/2]);
  X.push(B[0], B[1], A[1], Cc[0], Cc[1], Dp[0], Dp[1]);     // nodes 24..30
  F[4] = [1,4,5,26]; F[5] = [2,5,26,25,24]; F[12] = [17,14,27,28,30,29,13]; F[20] = [14,2,24,27];
  F.push([27,24,25,28], [25,26,30,28], [26,1,29,30], [1,13,29]);
  if (kind === "TMS") return {X, F};
  // TMSE.py: extension of the nodes to the neighbour's slit; aux = the neighbour's copy (half turn + pitch)
  const aux = q => [Px - q[0], Py - q[1], q[2]], X0 = X.map(q => q.slice());
  X[23] = aux(X0[3]); X[11] = add3(X[23], [0,0,-h]);
  X[14] = aux(X0[4]); X[2] = add3(X[14], [0,0,-h]);
  X[24] = add3(X[24], sub3(aux(X0[5]), X[27])); X[27] = aux(X0[5]);
  X[18][0] = X[22][0] = X[10][0] = X[6][0] = X[23][0];
  X[0] = [X[0][0], aux(X0[18])[1], aux(X0[18])[2]]; X[12] = add3(X[0], [0,0,h]);
  X.push([X[1][0], aux(X0[18])[1], aux(X0[18])[2]]);          // 31
  X.push([X[1][0], aux(X0[18])[1], aux(X0[18])[2] + h]);      // 32
  X.push(add3(X[29], sub3(X[32], X[13])));                     // 33
  F[3] = [0,3,4,1,31]; F[10] = [12,15,16,13,32]; F[21] = [0,12,32,31]; F[27] = [31,32,33];
  F.push([33,32,13,29], [31,33,29,1]);
  X.push(aux(X[1]), aux(X[29]), aux(X[31]));                   // 34, 35, 36: compatibility at the mountain
  F[13] = [36,18,23,14,34]; F[12] = [34,14,27,28];
  F.push([17,36,34], [34,28,30,35], [17,34,35,30,29,13]);
  const pt = lineLine(X[24], X[25], aux(X[5]), aux(X[2]));     // 37: compatibility at the slit
  X.push(pt); F[24] = [37,25,28,27]; F.push([24,37,27]);
  X.push(aux(pt));                                             // 38
  F[5] = [2,38,25,37,24]; F.push([25,38,5,26]); F[9] = [21,22,18,36,17]; F[6] = [2,38,5,6,11];
  return {X, F};
}
function moduleMesh(d, kind) {
  const {X, F} = quarterMesh(d, kind || "TM"), polys = [];
  for (const [sx, sy] of [[1,1],[-1,1],[1,-1],[-1,-1]])
    F.forEach((f, k) => {
      if (f.every(i => Math.abs(X[i][0]) < 1e-9) || f.every(i => Math.abs(X[i][1]) < 1e-9)) return;  // interior mirror faces
      polys.push({P: f.map(i => [sx * X[i][0], sy * X[i][1], X[i][2]]), cls: faceClass(k)});
    });
  return polys;
}
const kindSel = () => document.querySelector('input[name="kind"]:checked').value;
function solidVolume(polys) {
  // divergence theorem over a closed shell; the faces must already be wound
  // outward, which orientOutward does, or cells cancel with the wrong sign
  let v = 0;
  for (const {P} of polys)
    for (let k = 1; k < P.length - 1; k++) {
      const A = P[0], B = P[k], C = P[k + 1];
      v += A[0] * (B[1] * C[2] - B[2] * C[1])
         - A[1] * (B[0] * C[2] - B[2] * C[0])
         + A[2] * (B[0] * C[1] - B[1] * C[0]);
    }
  return Math.abs(v) / 6;
}
function takeoff(d, kind) {
  // af.quantities: everything scales with the module equivalents, because a
  // half piece is exactly half a full module and a quarter exactly a quarter
  const eq = 2 * d.nx * d.ny, pieces = eq + d.nx + d.ny + 1;
  const conns = 4 * d.nx * d.ny, bolts = 4 * conns;
  // af.module_flat_area: unfolding is an isometry and the seven facets of a
  // quarter add to a rectangle, so the flat pattern is (a + c + 2 e_x)(b + e_y)
  const flat1 = 4 * (d.a + d.c + 2 * d.ex) * (d.b + d.ey);
  const vol1 = solidVolume(orientedMesh(d, kind));
  const lay = Math.max(0, +$("nlay").value || 0), forms = Math.max(0, +$("nform").value || 0);
  return {pieces, eq, conns, bolts, nuts: bolts, washers: 2 * bolts, inlays: bolts,
          layers: lay, forms, castings: forms ? Math.ceil(pieces / forms) : null,
          reinf1_m2: flat1 * lay / 1e6, reinf_m2: flat1 * eq * lay / 1e6, flat1_m2: flat1 / 1e6,
          vol_L: vol1 * eq / 1e6, vol1_L: vol1 / 1e6, mass_kg: vol1 * eq * 2400e-9};
}
function moduleBox(d, kind) {
  // closed form, af.module_box: TM is the plate envelope, set by M_mr in x,
  // U/H in y and the top plane in z.  The TMSE extensions reach into the
  // neighbour's slit, so they end exactly one pitch away and the module spans
  // the whole unit in x; in y the extension starts from a node that already
  // carries e_y, so one offset comes back off; in z they stand one plate
  // proud above and below.
  if (kind === "TMSE" || kind === "TMSEB") return {x: 2 * d.Px, y: 2 * (d.Py - d.ey), z: d.zf + 3 * d.h};
  return {x: 2 * (d.a + d.c * d.sg + 2 * d.ex), y: 2 * (d.yf + d.ey), z: d.zf + d.h};
}
function legendHTML(d) {
  return CLASS_NAME.map((n, c) => `<span><span style="color:#${CLASS_HEX[c].toString(16).padStart(6, "0")}">&#9632;</span> ${n} ${[d.t.I, d.t.II, d.t.IV, d.t.V][c].toFixed(2)}</span>`).join("") + "<span>mm</span>";
}

// ---- k3d view -----------------------------------------------------------------------
let K3DI = null, camSet = false;
const arr = (T, data, shape) => ({dtype: T === Float32Array ? "float32" : "uint32", shape, data: new T(data)});
const IDENT = () => arr(Float32Array, [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1], [4, 4]);
function meshObject(id, polys, color) {
  const V = [], I = []; let n = 0;
  for (const p of polys) {                                  // fan triangulation, unshared vertices (flat shading)
    for (const q of p) V.push(q[0], q[1], q[2]);
    for (let k = 1; k + 1 < p.length; k++) I.push(n, n + k, n + k + 1);
    n += p.length;
  }
  return {id, type: "Mesh", vertices: arr(Float32Array, V, [n, 3]), indices: arr(Uint32Array, I, [I.length / 3, 3]),
          color, flat_shading: true, opacity: 1.0, side: "double", wireframe: false, model_matrix: IDENT(), visible: true};
}
function edgesObject(id, polys, color) {
  const V = [], I = []; let n = 0;
  for (const p of polys) { for (const q of p) V.push(q[0], q[1], q[2]); for (let k = 0; k < p.length; k++) I.push(n + k, n + (k + 1) % p.length); n += p.length; }
  return {id, type: "Lines", vertices: arr(Float32Array, V, [n, 3]), indices: arr(Uint32Array, I, [I.length / 2, 2]),
          indices_type: "segment", shader: "simple", color, width: 1.0, model_matrix: IDENT(), visible: true};
}
const K3D_IDS = [1, 2, 3, 4, 5, 6];
function k3dObjects(d) {
  const polys = moduleMesh(d, kindSel());
  const meshes = CLASS_HEX.map((hex, c) => meshObject(c + 1, polys.filter(p => p.cls === c).map(p => p.P), hex));
  return meshes.concat([edgesObject(6, polys.map(p => p.P), 0x000000)]);
}
function k3dCamera(d, top) {
  const cz = d.Hb / 2, R = 0.5 * Math.max(d.W, d.D);
  return top ? [0, 0, cz + 2.6 * R, 0, 0, cz, 0, 1, 0] : [0.95 * R, -1.35 * R, cz + 0.95 * R, 0, 0, cz, 0, 0, 1];
}
function drawModuleK3D(d) {
  if (!d) { K3D_IDS.forEach(id => { try { K3DI.removeObject(id); } catch (e) {} }); return; }
  const objs = k3dObjects(d), world = K3DI.getWorld();
  const first = !world.ObjectsListJson[1];
  const p = first ? K3DI.load({objects: objs}) : Promise.all(objs.map(o => K3DI.reload(o, null)));
  p.then(() => { if (!camSet) { K3DI.setCamera(k3dCamera(d, false)); camSet = true; } K3DI.render(); });
  $("legend").innerHTML = legendHTML(d);
}
function initK3D(lib) {
  try {
    K3DI = new lib.K3D(lib.ThreeJsProvider, $("k3d"), {menuVisibility: true, gridVisible: true, gridAutoFit: true, cameraAutoFit: false,
                                                          antialias: 1, clearColor: 0xffffff, lighting: 1.5, axes: ["x [mm]", "y [mm]", "z [mm]"]});
  } catch (e) { console.warn("k3d could not start, keeping the SVG view", e); K3DI = null; return; }
  $("k3d").hidden = false; $("fallback").hidden = true; $("viewReset").hidden = false; $("viewTop").hidden = false;
  $("viewReset").onclick = () => { if (cur) { K3DI.setCamera(k3dCamera(cur, false)); K3DI.render(); } };
  $("viewTop").onclick = () => { if (cur) { K3DI.setCamera(k3dCamera(cur, true)); K3DI.render(); } };
  if (cur) drawModuleK3D(cur);
}
function bootK3D() {
  if (!CFG.k3d || typeof require === "undefined") return;
  try { require(["k3d"], initK3D, err => console.warn("k3d not available, keeping the SVG view", err)); }
  catch (e) { console.warn("k3d not available, keeping the SVG view", e); }
}

// ---- SVG fallback: orthographic projection, back-face culling + painter's algorithm ------
const view = {az: -35, el: 30, zoom: 1, pan: [0, 0], box: null};   // orbit angles, wheel zoom and pan of the SVG view
function applyViewBox(svg) {                                // the silhouette box of the last draw, scaled by the zoom about its centre + pan
  const [bx, by, bw, bh] = view.box, cx = bx + bw / 2 + view.pan[0], cy = by + bh / 2 + view.pan[1], w = bw / view.zoom, h = bh / view.zoom;
  svg.setAttribute("viewBox", `${cx - w / 2} ${cy - h / 2} ${w} ${h}`);
}
const polyNormal = P => {                                   // Newell's method: works for any planar polygon
  const n = [0, 0, 0];
  for (let i = 0; i < P.length; i++) { const p = P[i], q = P[(i + 1) % P.length];
    n[0] += (p[1] - q[1]) * (p[2] + q[2]); n[1] += (p[2] - q[2]) * (p[0] + q[0]); n[2] += (p[0] - q[0]) * (p[1] + q[1]); }
  return n;
};
function orientOutward(polys) {
  // The module is a closed solid (every edge of the mesh is shared by exactly two faces), but the face lists of the
  // package are not wound consistently. Propagate one winding across the shared edges, then fix the global sign so
  // that every normal points outward (positive signed volume): needed to drop the back faces before painting.
  const key = p => p.map(v => (Math.abs(v) < 5e-5 ? 0 : v).toFixed(4)).join(",");
  const edgeKey = (a, b) => a < b ? [a + "|" + b, 1] : [b + "|" + a, -1];
  const edges = new Map();                                  // edge -> [[face, direction in its original winding], ...]
  polys.forEach((pl, f) => pl.P.forEach((p, i) => {
    const a = key(p), b = key(pl.P[(i + 1) % pl.P.length]); if (a === b) return;
    const [k, dir] = edgeKey(a, b); if (!edges.has(k)) edges.set(k, []); edges.get(k).push([f, dir]);
  }));
  const done = new Array(polys.length).fill(false);
  for (let s = 0; s < polys.length; s++) {
    if (done[s]) continue; done[s] = true; const queue = [s];
    while (queue.length) {
      const f = queue.shift(), P = polys[f].P;
      for (let i = 0; i < P.length; i++) {
        const a = key(P[i]), b = key(P[(i + 1) % P.length]); if (a === b) continue;
        const [k, dir] = edgeKey(a, b);
        for (const [g, gdir] of edges.get(k)) {              // gdir is still valid: g has not been flipped yet
          if (g === f || done[g]) continue;
          if (gdir === dir) polys[g].P.reverse();            // a shared edge must be traversed in opposite directions
          done[g] = true; queue.push(g);
        }
      }
    }
  }
  let vol = 0;                                              // signed volume of the fan triangulation
  for (const {P} of polys) for (let i = 1; i + 1 < P.length; i++) {
    const [p, q, r] = [P[0], P[i], P[i + 1]];
    vol += p[0] * (q[1] * r[2] - q[2] * r[1]) - p[1] * (q[0] * r[2] - q[2] * r[0]) + p[2] * (q[0] * r[1] - q[1] * r[0]);
  }
  if (vol < 0) polys.forEach(pl => pl.P.reverse());
  return polys;
}
const meshCache = {key: null, polys: null};
function orientedMesh(d, kind) {                            // the outward-oriented mesh depends on the design and the kind only
  const k = kind + JSON.stringify([d.a, d.c, d.gamma, d.ex, d.ey, d.h, d.nx, d.ny, d.yf, d.zf]);
  if (meshCache.key !== k) { meshCache.key = k; meshCache.polys = orientOutward(moduleMesh(d, kind).filter(pl => Math.hypot(...polyNormal(pl.P)) > 1e-6)); }   // a facet collapsed to a line (e_x = 0 or e_y = 0) is not a face
  return meshCache.polys;
}
const inside2 = (pt, Q) => {                                 // point in a projected polygon (ray casting)
  let c = false;
  for (let i = 0, j = Q.length - 1; i < Q.length; j = i++) {
    const xi = Q[i][0], yi = Q[i][1], xj = Q[j][0], yj = Q[j][1];
    if (((yi > pt[1]) !== (yj > pt[1])) && (pt[0] < (xj - xi) * (pt[1] - yi) / (yj - yi) + xi)) c = !c;
  }
  return c;
};
const segCross = (p1, p2, p3, p4) => {                          // proper crossing of two screen segments, or null
  const d = (p2[0]-p1[0])*(p4[1]-p3[1]) - (p2[1]-p1[1])*(p4[0]-p3[0]); if (Math.abs(d) < 1e-12) return null;
  const t = ((p3[0]-p1[0])*(p4[1]-p3[1]) - (p3[1]-p1[1])*(p4[0]-p3[0])) / d,
        u = ((p3[0]-p1[0])*(p2[1]-p1[1]) - (p3[1]-p1[1])*(p2[0]-p1[0])) / d;
  if (t <= 1e-9 || t >= 1 - 1e-9 || u <= 1e-9 || u >= 1 - 1e-9) return null;
  return [p1[0] + t * (p2[0]-p1[0]), p1[1] + t * (p2[1]-p1[1])];
};
function overlapPoint(A, B) {                                   // a screen point inside both projections, or null
  const pts = [];
  for (const p of A) if (inside2(p, B)) pts.push(p);
  for (const p of B) if (inside2(p, A)) pts.push(p);
  for (let i = 0; i < A.length; i++) for (let j = 0; j < B.length; j++) {
    const x = segCross(A[i], A[(i + 1) % A.length], B[j], B[(j + 1) % B.length]); if (x) pts.push(x);
  }
  if (pts.length < 3) return null;
  const c = [pts.reduce((s, p) => s + p[0], 0) / pts.length, pts.reduce((s, p) => s + p[1], 0) / pts.length];
  return inside2(c, A) && inside2(c, B) ? c : null;
}
function depthAt(P, pt) {                                       // depth of the face plane at a screen point
  const p0 = P[0]; let best = null, bestA = 0;
  for (let i = 1; i < P.length; i++) for (let j = i + 1; j < P.length; j++) {
    const a = Math.abs((P[i][0]-p0[0])*(P[j][1]-p0[1]) - (P[i][1]-p0[1])*(P[j][0]-p0[0])); if (a > bestA) { bestA = a; best = [i, j]; }
  }
  if (!best || bestA < 1e-9) return null;                       // edge-on
  const [i, j] = best, u = [P[i][0]-p0[0], P[i][1]-p0[1], P[i][2]-p0[2]], v = [P[j][0]-p0[0], P[j][1]-p0[1], P[j][2]-p0[2]];
  const det = u[0]*v[1] - u[1]*v[0], dx = pt[0]-p0[0], dy = pt[1]-p0[1];
  const s = (dx*v[1] - dy*v[0]) / det, t = (u[0]*dy - u[1]*dx) / det;
  return p0[2] + s*u[2] + t*v[2];
}
function projectMesh(d, kind, az, el) {                         // the visible faces of the solid in screen coordinates
  const ca = Math.cos(az), sa = Math.sin(az), ce = Math.cos(el), se = Math.sin(el);
  const proj = p => { const x = ca * p[0] - sa * p[1], y = sa * p[0] + ca * p[1], z = p[2];
                      return [x, ce * z + se * y, ce * y - se * z]; };   // screen x, screen up, depth
  const viewDir = [ce * sa, ce * ca, -se];                      // the depth axis: a face is visible when its normal points against it
  const light = [0.3, -0.5, 0.8];
  return orientedMesh(d, kind).map(({P: poly, cls}) => {
    const n = polyNormal(poly), nn = Math.hypot(...n) || 1;
    if (n[0] * viewDir[0] + n[1] * viewDir[1] + n[2] * viewDir[2] >= 0) return null;   // back face of the solid: hidden
    const P = poly.map(proj), depth = P.reduce((s, q) => s + q[2], 0) / P.length;
    const sh = 0.5 + 0.5 * Math.abs((n[0]*light[0] + n[1]*light[1] + n[2]*light[2]) / nn / Math.hypot(...light));
    const xs = P.map(q => q[0]), ys = P.map(q => q[1]);
    return {P, depth, sh, cls, bb: [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)]};
  }).filter(Boolean);
}
function paintOrder(items) {
  // Painter's algorithm on the visible faces: a face is drawn after every face it hides. Faces whose projections
  // overlap are compared by the depth of their planes at a common point (the centroid depth alone misorders a long
  // facet next to a short one at grazing views); the comparisons are sorted topologically, farthest first, and a
  // cycle, should one occur, is broken at the farthest face.
  const n = items.length, after = Array.from({length: n}, () => []), indeg = new Array(n).fill(0);
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
    const a = items[i].bb, b = items[j].bb; if (a[1] < b[0] || b[1] < a[0] || a[3] < b[2] || b[3] < a[2]) continue;
    const pt = overlapPoint(items[i].P, items[j].P); if (!pt) continue;
    const di = depthAt(items[i].P, pt), dj = depthAt(items[j].P, pt); if (di === null || dj === null) continue;
    if (di > dj + 1e-6) { after[i].push(j); indeg[j]++; } else if (dj > di + 1e-6) { after[j].push(i); indeg[i]++; }
  }
  const order = [], left = new Set(items.map((_, i) => i));
  while (left.size) {
    let pick = -1, best = -Infinity;
    for (const i of left) if (indeg[i] === 0 && items[i].depth > best) { best = items[i].depth; pick = i; }
    if (pick < 0) for (const i of left) if (items[i].depth > best) { best = items[i].depth; pick = i; }
    left.delete(pick); order.push(items[pick]);
    for (const j of after[pick]) indeg[j]--;
  }
  return order;
}
function drawModuleSVG(d) {
  const svg = $("mod"); if (!d) { svg.innerHTML = ""; return; }
  const items = paintOrder(projectMesh(d, kindSel(), view.az * Math.PI / 180, view.el * Math.PI / 180));
  const xs = items.flatMap(it => it.P.map(q => q[0])), ys = items.flatMap(it => it.P.map(q => q[1]));
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys), m = 0.05 * Math.max(x1 - x0, y1 - y0);
  view.box = [x0 - m, -(y1 + m), x1 - x0 + 2 * m, y1 - y0 + 2 * m]; applyViewBox(svg);
  let s = "";
  for (const it of items)
    s += `<polygon points="${it.P.map(q => q[0].toFixed(2) + "," + (-q[1]).toFixed(2)).join(" ")}" fill="hsl(${CLASS_HSL[it.cls][0]},${CLASS_HSL[it.cls][1]}%,${(35 + 45 * it.sh).toFixed(0)}%)" stroke="#000" stroke-width="1.4" vector-effect="non-scaling-stroke" stroke-linejoin="round"/>`;
  svg.innerHTML = s;
  $("legend").innerHTML = legendHTML(d);
}
function drawModule(d) { if (!d) { $("legend").innerHTML = ""; } if (K3DI) drawModuleK3D(d); else drawModuleSVG(d); }

// ---- parameters and Python call ----------------------------------------------------
function render() {
  const d = cur; drawPlan(d); drawModule(d);
  if (!d) { $("params").innerHTML = ""; $("py").textContent = ""; $("viol").textContent = ""; $("selTitle").textContent = "Selected assembly"; return; }
  $("selTitle").textContent = `Selected assembly: ${d.nx} × ${d.ny} units, ${2*d.nx*d.ny + d.nx + d.ny + 1} pieces = ${2*d.nx*d.ny} module equivalents`;
  const dz = d.zf - d.c * d.cg, theta = 2 * Math.atan2(dz, d.yf);   // kinematics.py
  const groups = [
    ["Input parameters (WaterbombModule)", [["a", d.a, "mm"], ["b", d.b, "mm"], ["c = a(1 &minus; sin &gamma;)/cos&sup2;&gamma;", d.c, "mm"], ["e_x", d.ex, "mm"], ["e_y", d.ey, "mm"], ["&gamma;", d.gamma, "rad"], ["h", d.h, "mm"]]],
    ["Kinematics and coupling", [["z\u231d", d.zf, "mm"], ["y\u231d", d.yf, "mm"], ["&theta; (package formula)", theta, "rad"], ["&lambda; = h/z\u231d", d.lam, ""], ["P_x", d.Px, "mm"], ["P_y", d.Py, "mm"]]],
    ];
  // one group for what one module is and needs, one for what the whole
  // assembly is and needs; every entry is closed form, and the assembly
  // footprint is the pitch and does not depend on the kind, its height does
  const K = kindSel(), box = moduleBox(d, K), q = takeoff(d, K), M = `M,${K}`, A = `A,${K}`;
  groups.push(
    [`Module (${K})`, [
      [`L<sup>${M}</sup><sub>x</sub>`, box.x, "mm"],
      [`L<sup>${M}</sup><sub>y</sub>`, box.y, "mm"],
      [`L<sup>${M}</sup><sub>z</sub>`, box.z, "mm"],
      ["textile", q.reinf1_m2, "m&sup2;"],
      ["concrete", q.vol1_L, "L"]]],
    [`Assembly (${K})`, [
      [`L<sup>${A}</sup><sub>x</sub>`, 2 * d.nx * d.Px, "mm"],
      [`L<sup>${A}</sup><sub>y</sub>`, 2 * d.ny * d.Py, "mm"],
      [`L<sup>${A}</sup><sub>z</sub>`, box.z, "mm"],
      ["washers", q.washers, ""],
      ["rubber inlays", q.inlays, ""],
      ["castings", q.castings === null ? NaN : q.castings, ""],
      ["textile", q.reinf_m2, "m&sup2;"],
      ["concrete", q.vol_L, "L"]]]);
  $("params").innerHTML = groups.map(([title, rows]) => `<div class="grp"><h3>${title}</h3><div class="params">` +
    rows.map(([k, v, u]) => {
      const n = +v;
      const txt = !isFinite(n) ? "&ndash;"
                : Number.isInteger(n) && u !== "rad" ? String(n)
                : n.toFixed(u === "rad" || u === "" ? 4 : 2);
      return `<div><b>${k}</b> ${txt} ${u}</div>`;
    }).join("") + "</div></div>").join("");
  const ivg = gammaInterval(L, h, d.nx, d.ny, d.ey, lim), ivy = eyInterval(L, h, d.ny, lim);
  const ivx = exInterval(L, h, d.nx, lim, d.ny, d.ey);
  $("gv").innerHTML = (+$("g").value).toFixed(1) + " mm" + (ivx.empty ? " (no admissible e<sub>x</sub>)" : ` (admissible ${ivx.lo.toFixed(1)} &ndash; ${ivx.hi.toFixed(1)}); &gamma; = ${d.gamma.toFixed(3)} rad`);
  $("eyv").innerHTML = (+$("ey").value).toFixed(1) + " mm" + (ivy.empty ? "" : ` (admissible ${ivy.lo.toFixed(1)} &ndash; ${ivy.hi.toFixed(1)})`);
  const v = violations(d, lim); $("viol").innerHTML = v.length ? '<span class="bad">outside the limits: ' + v.join("; ") + "</span>" : '<span class="ok">inside every limit</span>';
  $("py").textContent = `from waterbomb import WaterbombModule\nimport assembly_finder as af\n\nwb = WaterbombModule(a=${d.a.toFixed(4)}, b=${d.b.toFixed(4)}, c=${d.c.toFixed(4)}, e_x=${d.ex.toFixed(4)}, e_y=${d.ey.toFixed(4)}, gamma=${d.gamma.toFixed(6)}, h=${d.h})\n` +
    `instructions, pieces = af.rectangle_instructions(${d.nx}, ${d.ny})   # ${2*d.nx*d.ny + d.nx + d.ny + 1} pieces\n` +
    `assembled = wb.assemble_instructions("TMSE", instructions)         # or wb.plot_instructions(...) / wb.create_atena_assembly_file(...)`;
}

// ---- wiring -----------------------------------------------------------------------
$("Lx").value = CFG.L[0]; $("Ly").value = CFG.L[1]; $("Lz").value = CFG.L[2]; $("h").value = CFG.h;
$("emin").value = CFG.e_min; $("Wmax").value = CFG.W_max; $("Dmax").value = CFG.D_max;
$("nxmax").value = CFG.nx_max; $("nymax").value = CFG.ny_max; $("ey0").value = CFG.e_y;
$("nlay").value = CFG.n_layers; $("nform").value = CFG.n_formworks; $("tmin").value = CFG.t_min;
$("ex").value = CFG.e_x === null ? 30 : CFG.e_x; $("fixEx").checked = CFG.e_x !== null;
$("run").onclick = suggest;
["fixEx", "ex", "ey0"].forEach(id => $(id).onchange = suggest);
["nlay", "nform"].forEach(id => $(id).oninput = () => render());
$("tmin").onchange = suggest;
["g", "ey"].forEach(id => $(id).oninput = moveInFamily);
document.querySelectorAll('input[name="kind"]').forEach(r => r.onchange = () => render());
(() => {                                                    // mouse drag on the SVG view rotates the module
  const svg = $("mod"); let drag = null; svg.style.cursor = "grab"; svg.style.touchAction = "none";
  const toWorld = (x, y) => { const pt = svg.createSVGPoint(); pt.x = x; pt.y = y; return pt.matrixTransform(svg.getScreenCTM().inverse()); };
  svg.onpointerdown = e => { drag = {x: e.clientX, y: e.clientY, az: view.az, el: view.el, pan: view.pan.slice(), mode: e.shiftKey ? "pan" : "orbit"};
    svg.setPointerCapture(e.pointerId); svg.style.cursor = "grabbing"; };
  svg.onpointermove = e => { if (!drag || !cur) return;
    if (drag.mode === "pan") { const m = svg.getScreenCTM();                                 // shift + drag: pan, in view units
      view.pan = [drag.pan[0] - (e.clientX - drag.x) / m.a, drag.pan[1] - (e.clientY - drag.y) / m.d]; applyViewBox(svg); return; }
    view.az = ((drag.az + 0.5 * (e.clientX - drag.x) + 540) % 360) - 180;
    view.el = Math.max(-90, Math.min(90, drag.el + 0.5 * (e.clientY - drag.y))); drawModuleSVG(cur); };   // full orbit, the underside included
  svg.onpointerup = svg.onpointercancel = () => { drag = null; svg.style.cursor = "grab"; };
  svg.addEventListener("wheel", e => {                                                        // wheel: zoom about the cursor
    if (!cur || !view.box) return; e.preventDefault();
    const w0 = toWorld(e.clientX, e.clientY);
    view.zoom = Math.max(0.25, Math.min(40, view.zoom * Math.exp(-0.0015 * e.deltaY))); applyViewBox(svg);
    const w1 = toWorld(e.clientX, e.clientY); view.pan[0] += w0.x - w1.x; view.pan[1] += w0.y - w1.y; applyViewBox(svg);
  }, {passive: false});
  $("viewReset").hidden = false; $("viewTop").hidden = false;             // k3d, when active, rebinds these two
  $("viewReset").onclick = () => { view.az = -35; view.el = 30; view.zoom = 1; view.pan = [0, 0]; drawModuleSVG(cur); };
  $("viewTop").onclick = () => { view.az = 0; view.el = 90; drawModuleSVG(cur); };
})();
suggest();
bootK3D();
</script></body></html>
"""

_INLINE_HEAD = r"""<script>__FFLATE__</script>
<script>
window.k3dCompressed = '__K3D_B64__';
function _k3dBytes(b64) { const s = window.atob(b64), out = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i); return out; }
var k3dSource = fflate.strFromU8(fflate.unzlibSync(_k3dBytes(window.k3dCompressed)));
window.k3dCompressed = null;
</script>
<script>__REQUIRE__</script>
<script>eval(k3dSource); k3dSource = null;</script>"""

_CDN_HEAD = ('<script src="https://cdnjs.cloudflare.com/ajax/libs/require.js/2.3.6/require.min.js"></script>\n'
             '<script src="https://cdn.jsdelivr.net/npm/k3d@__VERSION__/dist/standalone.js"></script>')


def _k3d_static():
    """Directory of the installed k3d package's static bundle, and its version."""
    import k3d
    return Path(k3d.__file__).resolve().parent / "static", getattr(k3d, "__version__", K3D_VERSION)


def k3d_head(k3d="inline"):
    """The <head> scripts that make ``require(['k3d'])`` available in the page.

    ``"inline"`` embeds fflate, the zlib-compressed standalone bundle (base64)
    and require.js of the installed k3d package, the way ``Plot.get_snapshot``
    does; ``"cdn"`` links require.js and the bundle from the CDNs;
    ``None`` returns an empty string (SVG-only page).
    """
    if k3d is None:
        return ""
    if k3d == "cdn":
        try:
            version = _k3d_static()[1]
        except ImportError:
            version = K3D_VERSION
        return _CDN_HEAD.replace("__VERSION__", version)
    if k3d == "inline":
        try:
            static, _ = _k3d_static()
        except ImportError as err:
            raise ImportError("k3d='inline' needs the k3d package installed; use k3d='cdn' or None") from err
        source = (static / "standalone.js").read_text(encoding="utf-8")
        b64 = base64.b64encode(zlib.compress(source.encode("utf-8"), 9)).decode("ascii")
        return (_INLINE_HEAD.replace("__FFLATE__", (static / "fflate.js").read_text(encoding="utf-8"))
                .replace("__REQUIRE__", (static / "require.js").read_text(encoding="utf-8"))
                .replace("__K3D_B64__", b64))
    raise ValueError(f"k3d must be 'inline', 'cdn' or None, not {k3d!r}")


def export_explorer(path, L=(2400.0, 3000.0, 100.0), h=DEFAULT_H, e_min=0.0, box_max=(750.0, 1000.0),
                    n_x_max=8, n_y_max=8, e_y=20.0, gamma_bounds=GAMMA_BOUNDS, e_x=None,
                    n_layers=3, n_formworks=6, t_min=0.0, k3d=None):
    """Write the explorer page with these inputs as its starting values; returns the HTML.

    ``L`` is the target assembly size L^A, ``box_max`` the mould limit on the
    module size (L^M_x, L^M_y), ``e_y`` the offset the counts are listed for;
    ``e_x`` given prescribes the offset (the page starts with its "fix" box
    ticked).  ``k3d=None`` (default) writes the pure HTML/SVG/JavaScript page;
    ``"inline"`` embeds the k3d bundle for a k3d 3D view (a few MB),
    ``"cdn"`` loads it from the network.  With ``path=None`` nothing is written.
    """
    config = dict(L=[float(v) for v in L], h=float(h), e_min=float(e_min), W_max=float(box_max[0]),
                  D_max=float(box_max[1]), nx_max=int(n_x_max), ny_max=int(n_y_max), e_y=float(e_y),
                  gamma=[float(gamma_bounds[0]), float(gamma_bounds[1])],
                  e_x=None if e_x is None else float(e_x), n_layers=int(n_layers),
                  n_formworks=int(n_formworks), t_min=float(t_min), k3d=k3d is not None)
    html = TEMPLATE.replace("__CONFIG__", json.dumps(config)).replace("__K3D_HEAD__", k3d_head(k3d))
    if path is not None:
        Path(path).write_text(html, encoding="utf-8")
    return html


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "assembly_explorer.html"
    export_explorer(out)
    print("wrote", out)
