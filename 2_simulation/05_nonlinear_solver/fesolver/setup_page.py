"""Setup page in two tabs, pre-processing (parameters, grid, materials, supports, loads, mesh, Solve,
job list) and post-processing (the solution of the run, of a job, or of any results JSON), on one page.

The page shows the solids of an assembly (facet polygons, orthographic SVG
view), takes the module parameters a, b, c, e_x, e_y, gamma, h, the kind
(TMSE, TMS, TMSEB, TMSB) and the grid n_x x n_y of units, the concrete and the textile
reinforcement (homogenised by the rule of mixtures), the mesh size and the
tie method.  Facets and edges are selected with clicks (no dialogue), Enter
puts the selection into the list with the definition on the right, a support
(fixed in a chosen set of x, y, z, n, editable afterwards in the Supports
table) or a load (plan load, pressure, traction, edge load, imposed
displacement, into the group with the same definition), Esc discards the
selection, Delete removes its boundary conditions; self-weight is a switch.
A line across a facet (at x or y across the selected facets, through two
points, or drawn with two clicks) is a support, an imposed displacement or an
edge load; the mesh gets element edges on it and it keeps its place on the
facet when the parameters change (``rel``).  The case is written live as JSON (download, copy,
or the Python call to run it).

With the local server of ``fesolver.server`` reachable, "build geometry"
rebuilds the solids for new parameters and the grid (POST /geometry), and
"Solve" starts the FE run (POST /solve), shows the status in percent while it
computes (GET /status), then switches to the post-processing tab with the
results explorer: the deformed mesh, the field in bands with iso-lines, the
section cut and the tables.  The Jobs panel on top of both tabs keeps a list of cases on
the server (POST /jobs, one per parameter value of a sweep), solves them all
(POST /jobs/run) or one at a time (POST /jobs/<id>/run), and a click on a job
puts its case into pre-processing and its solution into post-processing at
once; the post-processing tab also opens the results of an earlier run
(GET /runs lists the output folder) or a results JSON file.  Without the
server the geometry is the one the page was built with, and the JSON goes to
``run_case``.
"""
from __future__ import annotations

import json
from pathlib import Path

from .explorer import COOLWARM, EXPLORER_BODY, EXPLORER_CSS, EXPLORER_JS

TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Waterbomb FE</title>
<style>
body{font-family:Georgia,"Times New Roman",serif;margin:0;background:#fcfcfb;color:#0b0b0b;font-size:14px}
__EXPLORER_CSS__
header{padding:10px 16px;border-bottom:1px solid #e6e5e1;display:flex;flex-wrap:wrap;gap:8px 14px;align-items:flex-end}
header h1{font-size:15px;margin:0 12px 4px 0;font-weight:normal;width:100%}
input[type=number],input[type=text],select{font:inherit;font-size:13px;padding:2px 4px;border:1px solid #c9c8c3;border-radius:3px;background:#fff}
input[type=number]{width:64px}
button.red{border-color:#cc071e;color:#cc071e;font-weight:bold;padding:5px 16px} button.red:hover{background:#fbeeee}
main{display:grid;grid-template-columns:minmax(440px,1.5fr) minmax(360px,1fr);gap:12px;padding:12px 16px}
#page-pre main{grid-template-columns:minmax(360px,1fr) minmax(440px,1.5fr)} #page-pre main>div:first-child{order:2} #page-pre main>div:nth-child(2){order:1}    /* the menu and its panels on the left, the view on the right (user, 19 Nov 2026) */
main>div:first-child{position:sticky;top:8px;align-self:start}
main table th,main table td{text-align:left}
main table input[type=number]{width:54px;font-size:11px;padding:1px 3px} main table select.ldt{font-size:11px;padding:1px 2px}
main table td .note{white-space:normal;max-width:300px;display:inline-block}
.v3wrap.v3pre{display:flex;gap:8px;align-items:flex-start} .v3wrap #v3s{flex:1;min-width:0}   /* the page's own view only: the embedded explorer keeps its grid (canvas | colour bar) */
.bcpal{display:grid;grid-template-columns:repeat(auto-fill,minmax(86px,1fr));gap:5px;align-content:start}
.bcpal .ic .u{display:block;font:500 10px Inter,sans-serif;color:#5b6876;margin-top:1px} .bcpal .ic{font-size:10.5px!important;padding:2px 3px 3px!important}
.bcpal .ent svg{width:18px!important;height:13px!important;flex:none}
.bcpal .ents{display:flex;gap:4px;align-items:center;flex-wrap:wrap} .bcpal .ents button{font:600 11px Inter,sans-serif;padding:1px 7px 1px 4px;border:1px solid #9fb3cc;background:#fff;color:#00549f;border-radius:4px;cursor:pointer;display:inline-flex;flex-direction:row;align-items:center;gap:4px;height:22px}
.bcpal .ents button.on{background:#00549f;color:#fff;border-color:#00549f}
section.mmwin h2{display:flex;justify-content:space-between;align-items:center} section.mmwin button.mm{font:600 13px Inter,sans-serif;width:22px;height:20px;line-height:16px;padding:0;border:1px solid #9fb3cc;background:#fff;color:#00549f;border-radius:3px;cursor:pointer}
section.mmwin.min>:not(h2){display:none!important}
.bcpal .gh{grid-column:1/-1;font:600 11px Inter,sans-serif;color:#4b5a6b;text-transform:uppercase;letter-spacing:.05em;margin:4px 0 0}
.bcpal .ic{position:relative;border:1px solid #d5dde6;border-radius:5px;background:#fbfcfe;padding:3px 4px 4px;cursor:pointer;text-align:center;font-size:11px;color:#33465c;line-height:1.2}
.bcpal .ic:hover{border-color:#9fb3cc} .bcpal .ic.on{border:2px solid #00549f;padding:2px 3px 3px;background:#eef3fa}
.bcpal .ic svg{display:block;width:100%;height:auto;max-height:54px} .bcpal .ic .n{position:absolute;top:2px;right:4px;font:600 10px Inter,sans-serif;color:#fff;background:#00549f;border-radius:7px;padding:0 5px}
.bcpal .det{grid-column:1/-1;border:1px solid #00549f;border-radius:5px;background:#fff;padding:6px 8px;font-size:11.5px;line-height:1.4;color:#1d2b3a}
.bcpal .det>svg{display:block;width:100%;height:auto;max-height:120px} .bcpal .det .ent svg{display:inline-block;width:18px;height:13px;max-height:13px} .bcpal .det h3{margin:2px 0 4px;font-size:13px;color:#00549f} .bcpal .det p{margin:4px 0} .bcpal .det .how{color:#33465c}
.bcpal .det .pdirs{display:flex;gap:8px;align-items:center;padding:4px 6px;background:#eef3fa;border-radius:4px} .bcpal .det .pdirs label{display:flex;gap:3px;align-items:center}
.bcpal .det .use{color:#2e6b3f} .bcpal .det .warn{color:#cc071e}
.bcsk{display:flex;flex-wrap:wrap;gap:10px;margin-top:10px} .bcsk figure{margin:0;width:300px;border:1px solid #d5dde6;border-radius:5px;padding:6px 8px;background:#fbfcfe}
.bcsk figcaption{font-size:11.5px;color:#33465c;line-height:1.35;margin-top:3px} .bcsk figcaption b{color:#00549f} .bcsk svg{display:block;width:100%;height:auto}
.dirs label{margin-right:5px;font-size:11px;white-space:nowrap} .dirs select{font-size:11px;padding:1px 2px}
#v3s{border:1px solid #eeede9;border-radius:3px;background:#fff;width:100%;height:calc(100vh - 300px);min-height:360px;max-height:760px}
.badge{display:inline-block;padding:1px 6px;border:1px solid #00549f;color:#00549f;border-radius:3px;font-size:11px;margin-left:8px}
.badge.off{border-color:#cc071e;color:#cc071e}
textarea{width:100%;font:11px/1.35 Menlo,Consolas,monospace;border:1px solid #e6e5e1;border-radius:3px;padding:6px;box-sizing:border-box;background:#f8f8f6}
pre{background:#f4f4f2;padding:6px 8px;font-size:11px;overflow:auto;border-radius:3px;margin:6px 0 0}
polygon.f{cursor:pointer} polygon.f:hover{stroke:#00549f;stroke-width:2.5}
#asmpanel{position:relative}
#v3s:focus{outline:2px solid #00549f;outline-offset:-2px}
path.hit{cursor:pointer;stroke:transparent;stroke-width:9px;fill:none} path.hit:hover{stroke:rgba(0,84,159,.35)}
.bar{height:10px;background:#eef3fa;border:1px solid #c9c8c3;border-radius:5px;overflow:hidden;flex:1;min-width:160px}
.bar>div{height:100%;background:#00549f;width:0%;transition:width .4s}
.mat b{font-weight:normal;color:#52514e}
.chip{display:inline-block;border:1px solid #c9c8c3;border-radius:10px;padding:0 3px 0 7px;margin:1px 2px;font-size:11px;background:#f4f4f2;white-space:nowrap} .chip button.x{padding:0 4px;margin-left:2px;line-height:1.3;font-size:11px}
#runlist{position:sticky;top:0;z-index:20;background:#fcfcfb;border-bottom:1px solid #e6e5e1;padding:6px 16px 6px;box-shadow:0 1px 3px rgba(16,24,40,.06)}
#runlist .rlhead{display:flex;align-items:center;gap:10px;font-size:13px;margin-bottom:4px}
#rlwrap{max-height:170px;overflow:auto;border:1px solid #e3e8ef;border-radius:6px;background:#fff}
#rltable{border-collapse:collapse;width:100%;font-size:12px} #rltable th{position:sticky;top:0;background:#f4f6fa;text-align:left;font-weight:600;padding:3px 8px;border-bottom:1px solid #e3e8ef;white-space:nowrap}
#rltable td{padding:2px 8px;border-bottom:1px solid #f0f2f5;white-space:nowrap;text-align:left} #rltable tr.rl{cursor:pointer} #rltable tr.rl:hover td{background:#f4f6fa}
#rltable tr.rl.sel td{background:#e3edf9} #rltable tr.rl.sel td:first-child{font-weight:bold} #rltable td.num{text-align:right}
.sv{display:inline-block;padding:0 6px;border-radius:3px;font-weight:600;font-size:11px;color:#fff} .sv.TET10{background:#5b6b7f} .sv.Hex20R,.sv.Hex20,.sv.Hex27,.sv.Hex27W{background:#c26b1f} .svls{color:#556;margin-left:5px}
nav.tabs{display:flex;gap:4px;padding:8px 16px 0;border-bottom:1px solid #e6e5e1;background:#f4f4f2;align-items:flex-end}
nav.tabs button.tab{border:1px solid #e6e5e1;border-bottom:none;border-radius:4px 4px 0 0;background:#f4f4f2;color:#52514e;padding:7px 18px;margin-bottom:-1px;font-size:13px}
nav.tabs button.tab:hover{background:#eef3fa}
nav.tabs button.tab.active{background:#fcfcfb;color:#00549f;border-color:#c9c8c3;border-bottom:1px solid #fcfcfb;font-weight:bold}
nav.tabs .tabnote{margin-left:auto;align-self:center;padding-bottom:6px}
.tabpage[hidden]{display:none}
#postbar{display:flex;flex-wrap:wrap;gap:8px 18px;align-items:flex-end;padding:10px 16px 0}
#postbar input[type=file]{font-size:12px}
#postjobs,#prejobs{margin:10px 16px 0} #prejobs{margin-bottom:0}
.jobs tr.jobrow{cursor:pointer} .jobs tr.jobrow:hover td{background:#f4f6fa} .jobs tr.sel td{background:#eef3fa} .jobs tr.sel td:nth-child(2){font-weight:bold}
#results{margin:10px 16px 16px} #results .xheader h1{display:none}
a.jobname{color:#00549f;text-decoration:underline dotted;cursor:pointer}
.jobs td{white-space:normal} .jobs td.note{font-size:11px}
@media(max-width:1000px){main,#page-pre main{grid-template-columns:1fr} main>div:first-child{position:static}}
body{font-family:Inter,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;font-size:13px;background:#f3f5f8;color:#16202c}
.panel{background:#fff;border:1px solid #e3e8ef;border-radius:10px;box-shadow:0 1px 2px rgba(16,24,40,.05)}
.panel h2{font-size:13px;font-weight:600;color:#16202c}
button.red{background:#0b57d0;border:1px solid #0b57d0;color:#fff;border-radius:7px;font-weight:600;padding:7px 20px;cursor:pointer} button.red:hover{background:#0842a0}
button.red:disabled{opacity:.5;cursor:default}
button.s{border:1px solid #cfd7e2;background:#fff;border-radius:6px;cursor:pointer;color:#16202c} button.s:hover{background:#f3f5f8}
#subnav{display:flex;flex-wrap:wrap;gap:2px;background:#fff;border:1px solid #e3e8ef;border-radius:10px;padding:4px;margin-bottom:10px;position:sticky;top:8px;z-index:6;box-shadow:0 1px 2px rgba(16,24,40,.05)}
#subnav button{border:0;background:none;padding:7px 11px;border-radius:7px;font:inherit;font-weight:600;color:#5d6979;cursor:pointer;white-space:nowrap}
#subnav button:hover{background:#f3f5f8} #subnav button.active{background:#e9f1ff;color:#0b57d0}
#subnav .cnt{display:inline-block;margin-left:6px;min-width:17px;padding:0 5px;border-radius:9px;background:#e3e8ef;color:#16202c;font-size:11px;line-height:17px;text-align:center}
#subnav .cnt:empty{display:none}
[hidden]{display:none!important}
body.embed>header,body.embed>nav.tabs{display:none}
/* post-processing in two tabs: 2 plots (curves, charts, tables), 3 iso plots (the field on the deformed assembly, one screen) */
body:not(.post-iso) #results section.isomain{display:none}
body.post-iso #postbar>label,body.post-iso #postbar>a,body.post-iso #curvepanel,body.post-iso #postjobs,body.post-iso #cvmenu.cvwindow{display:none!important}
body.post-iso #results .xheader{padding:4px 16px} body.post-iso #results .xheader h1{display:none}
body.post-iso #results .xmain{grid-template-columns:minmax(0,1fr);padding:4px 16px;gap:4px}
body.post-iso #results .xmain>div:nth-child(2){display:none}
body.post-iso #results .xmain>div:first-child>section:not(#x_nlpanel):not(.isomain){display:none!important}
body.post-iso #x_nlpanel{padding:2px 10px} body.post-iso #x_nlpanel>h2,body.post-iso #x_nlchart,body.post-iso #x_stchart{display:none!important}
body.post-iso #x_nlpanel .row{margin:0}
body.post-iso #results section.isomain{padding:4px 10px} body.post-iso #results section.isomain>h2{display:none}
body.post-iso #results .isomain .v3wrap canvas{aspect-ratio:auto;height:var(--isoh,70vh)}
body.post-iso #rlwrap{max-height:96px} body.post-iso #restitle,body.post-iso #restitle .note,body.post-iso #x_status{display:none!important}
body.post-iso #postnote{display:block;max-width:100%;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
body.post-iso #postbar{padding-top:2px;padding-bottom:2px;margin:0}
body.post-iso #results .xheader{gap:4px 14px;align-items:center} body.post-iso #results .xheader label.f{flex-direction:row;align-items:center;gap:5px}
body.post-iso #results .xheader label.f>span:first-child{white-space:nowrap}
body.post-iso #results .isomain .vbar{margin:0 0 2px}
body.linear .nlonly,body.nonlin .lonly{display:none!important}
__LMFONT__
#cvchart text{font-family:"LM Roman",'Latin Modern Roman','CMU Serif',serif}
</style></head><body>
<header>
 <h1 id="title">Waterbomb FE &mdash; assembly, materials, supports, loads, solution</h1>
 <label class="f"><span>server</span><input id="server" type="text" style="width:190px"></label>
 <span class="note" id="status"></span>
</header>
<section id="runlist">
 <div class="rlhead"><b>Jobs</b><span class="note">every run of the output folder; click one: its case into pre-processing, its solution into post-processing</span>
  <span style="flex:1"></span><label class="note">campaign <select id="rlgroup"><option value="">all</option></select></label><button class="s" id="rlrefresh">refresh</button></div>
 <div id="rlwrap"><table id="rltable"><thead><tr><th>run</th><th>law</th><th>model</th><th title="element, mesher and linear solves of the run">solver</th><th>mesh</th><th>supports</th><th>load</th><th>steps</th><th>time</th><th>started</th><th>max F</th><th>state</th></tr></thead><tbody></tbody></table></div>
</section>
<nav class="tabs">
 <button class="tab active" id="tabpre">1 &middot; pre-processing</button>
 <button class="tab" id="tabpost" title="the curves, the charts and the tables of the run">2 &middot; plots<span class="badge off" id="postbadge">no solution</span></button>
 <button class="tab" id="tabiso" title="the field of the run on the deformed assembly, iso bands and lines, on one screen">3 &middot; iso plots</button>
</nav>
<div id="page-pre" class="tabpage">
 <main>
 <div>
  <section class="panel" id="asmpanel">
   <h2 id="v3stitle">Assembly</h2>
   <div class="row">
    <span class="note">click: select facets and edges &middot; <b>Enter</b>: into the list &middot; <b>Esc</b>: discard &middot; <b>Delete</b>: remove their boundary conditions</span>
    <span style="flex:1"></span>
    <button class="s" id="sIso">iso</button><button class="s" id="sTop">plan</button><button class="s" id="sFront">along y</button><button class="s" id="sSide">along x</button><button class="s" id="sBottom">underside</button>
   </div>
   <div class="v3wrap v3pre"><svg id="v3s" xmlns="http://www.w3.org/2000/svg" tabindex="0"></svg></div>
   <div class="note" id="hover"></div>
  </section>
 </div>
 <div>
  <nav id="subnav">
   <button data-sub="geometry" class="active">Geometry</button><button data-sub="material">Material</button><button data-sub="mesh">Mesh</button><button data-sub="bc">Boundary conditions<span class="cnt" id="cnt_bc"></span></button><button data-sub="analysis">Analysis</button><button data-sub="solver">Solver</button><button data-sub="run">Run</button>
  </nav>
  <section class="panel" id="palpanel" data-sub="material analysis" hidden><h2 id="paltitle">Choose</h2><div id="bcpal" class="bcpal"></div></section>
  <section class="panel" id="palsup" data-sub="bc" hidden><h2>Supports</h2><div id="bcpal_sup" class="bcpal"></div></section>
  <section class="panel" id="palload" data-sub="bc" hidden><h2>Loads</h2><div id="bcpal_load" class="bcpal"></div></section>
  <section class="panel" data-sub="geometry">
   <h2>Case</h2>
   <div class="row"><label class="f"><span>predefined simulation</span><select id="preset" data-notex style="min-width:300px"><option value="">none: set the case by hand</option></select></label></div>
   <div class="note" id="presetnote"></div>
   <div class="row"><span>case name</span><input id="name" type="text" style="width:260px"></div>
  </section>
  <section class="panel mat" data-sub="geometry">
   <h2>Modules</h2>
   <div class="row">
    <label class="f"><span>kind</span><select id="kind"><option>TMSE</option><option>TMS</option><option>TMSEB</option><option>TMSB</option></select></label>
    <label class="f"><span>a [mm]</span><input id="a" type="number" step="1"></label>
    <label class="f"><span>b [mm]</span><input id="b" type="number" step="1"></label>
    <label class="f"><span>c [mm] <button class="s" id="flatc" title="c of a flat assembly, a(1 - sin g)/cos^2 g">flat</button></span><input id="c" type="number" step="0.1"></label>
    <label class="f"><span>e<sub>x</sub> [mm]</span><input id="e_x" type="number" step="1"></label>
    <label class="f"><span>e<sub>y</sub> [mm]</span><input id="e_y" type="number" step="1"></label>
    <label class="f"><span>&gamma; [rad]</span><input id="gamma" type="number" step="0.01"></label>
    <label class="f"><span>h [mm]</span><input id="h" type="number" step="1"></label>
   </div>
   <div class="row">
    <label class="f"><span>model</span><select id="asmkind"><option value="grid">assembly, a grid of units</option><option value="single">single module</option></select></label>
    <label class="f"><span>n<sub>x</sub> units</span><input id="n_x" type="number" step="1" min="1"></label>
    <label class="f"><span>n<sub>y</sub> units</span><input id="n_y" type="number" step="1" min="1"></label>
    <label class="f"><span>&nbsp;</span><button id="build">build geometry</button></label>
    <span class="note" id="geomnote"></span>
   </div>
   <div class="row" title="a plate of concrete in the central valley of a single module, bonded to its upper facets (no rovings)">
    <label class="f"><span>web along x, t [mm]</span><input id="web_t" type="number" step="1" min="0" placeholder="none" style="width:72px"></label>
    <label class="f"><span>web top z [mm]</span><input id="web_z" type="number" step="0.1" placeholder="cap" style="width:72px"></label>
    <span class="note">single module only; empty top = the cap of the package</span>
   </div>
   <div class="row"><span>interface between the modules</span><select id="tie"><option value="nts">bonded, node to surface</option><option value="mortar">bonded, mortar</option><option value="contact">contact: frictionless, pressure only, no penetration (bolted kinds)</option></select></div>
  </section>
  <section class="panel mat" data-sub="material" hidden>
   <h2>Concrete model</h2>
   <div class="row">
    <label class="f"><span>model</span><select id="law"><option value="linear">Linear elastic, textile smeared</option><option value="c2">Cementitious2 with embedded textile</option><option value="m7">M7 microplane with embedded textile</option></select></label>
    <label class="f" id="matsetbox"><span>calibrated material</span><select id="matset" style="min-width:240px"><option value="">enter by hand</option></select></label>
   </div>
   <div class="note" id="lawnote"></div>
   <div class="note ok" id="xfernote"></div>
   <div class="row"><b>concrete</b>
    <label class="f"><span>E<sub>c</sub> [MPa]</span><input id="Ec" type="number" step="100" style="width:72px"></label>
    <label class="f"><span>&nu;<sub>c</sub></span><input id="nuc" type="number" step="0.01" style="width:52px"></label>
    <label class="f"><span>&rho;<sub>c</sub> [kg/mm&sup3;]</span><input id="rhoc" type="number" step="1e-7" style="width:90px"></label>
    <label class="f"><span id="fctlab">f<sub>ct</sub> [MPa]</span><input id="fct" type="number" step="0.05" style="width:60px"></label>
    <label class="f nlonly"><span>f<sub>c</sub> [MPa]</span><input id="matfc" type="number" step="0.5" style="width:60px"></label>
    <label class="f nlonly"><span>G<sub>F</sub> [N/mm]</span><input id="matGF" type="number" step="0.01" style="width:60px"></label></div>
  </section>
  <section class="panel mat" data-sub="material" hidden>
   <h2>Textile</h2>
   <div class="row"><label class="lonly"><input type="checkbox" id="rinc"> <b>textile reinforcement, smeared</b></label>
    <label class="f"><span>E<sub>r</sub> [MPa]</span><input id="Er" type="number" step="1000" style="width:80px"></label>
    <label class="f nlonly"><span>f<sub>ru</sub> [MPa]</span><input id="matfru" type="number" step="1" style="width:70px"></label>
    <label class="f"><span>&rho;<sub>r</sub> [kg/mm&sup3;]</span><input id="rhor" type="number" step="1e-7" style="width:90px"></label>
    <label class="f"><span>n<sub>L</sub> layers</span><input id="nL" type="number" step="1" min="0" style="width:48px"></label>
    <label class="f" title="Heights z of the textile layers above the underside of the plate, one per layer, separated by commas (e.g. 5, 10 for two layers in a 15 mm plate). Empty: the n_L layers evenly through h. The tailored mesh puts a node plane at every z (28 Nov 2026)."><span>z [mm]</span><input id="zL" type="text" placeholder="even" style="width:90px"></label></div>
   <div class="row"><span>warp rovings (x = x<sub>i</sub>, along y):</span>
    <label class="f"><span>A<sub>warp</sub> [mm&sup2;]</span><input id="Aw" type="number" step="0.01" style="width:60px"></label>
    <label class="f"><span>spacing l<sub>x</sub> [mm]</span><input id="lx" type="number" step="0.1" style="width:60px"></label>
    <span>weft rovings (y = y<sub>j</sub>, along x):</span>
    <label class="f"><span>A<sub>weft</sub> [mm&sup2;]</span><input id="Af" type="number" step="0.01" style="width:60px"></label>
    <label class="f"><span>spacing l<sub>y</sub> [mm]</span><input id="ly" type="number" step="0.1" style="width:60px"></label></div>
  </section>
  <section class="panel" data-sub="mesh" hidden>
   <h2>Mesh</h2>
   <div class="row" style="align-items:flex-start"><div style="display:flex;flex-direction:column;gap:6px"><label class="f" title="the element size in the plan of the plate (user, 29 Nov 2026: "just let a field where i can put the element size and how many elements along the thickness"); the tailored meshes snap it to a whole multiple of the roving spacing"><span>element size l<sub>e</sub> [mm]</span><input id="le" type="number" step="1" min="1"></label>
    <label class="f" id="meshlayersbox" title="elements through the thickness h of the plate, every element type (the reduced Hex20R needs at least 2; TET10: the swept columns of n layers cut into tetrahedra)"><span>elements through the thickness n</span><input id="meshlayers" type="number" step="1" min="1" max="8" style="width:60px"></label></div>
    <div id="meshsketch" style="flex:1;min-width:360px;max-width:620px"></div></div>
   <div class="row"><label class="f" title="the element of the mesh, as the tags of the results"><span>mesh</span><select id="mesher"><option value="tet10">TET10 (swept columns cut into tetrahedra)</option><option value="tet10t">TET10T tailored (the tailored columns cut into tetrahedra)</option><option value="hex20r">Hex20R (2x2x2 Gauss)</option><option value="hex20w">Hex20W (Hex20R, wedge tips)</option><option value="hex20">Hex20 (full 3x3x3 Gauss)</option><option value="hex27">Hex27 (Q2, 3x3x3 Gauss)</option><option value="hex27w">Hex27W (Hex27, wedge tips)</option><option value="hex27t">Hex27T tailored (l_e a multiple of the roving spacing)</option></select></label><label class="f" id="meshsweepbox" title="Direction of the Hex20 columns through the plate: vertical (along z, the default) or along the normal of the plate inside every facet, turning to the vertex columns at its edges (fewer sheared hexahedra on the steep flanks, a worse worst element at the turns)"><span>columns</span><select id="meshsweep"><option value="vertical">vertical</option><option value="normal">along the normal</option></select></label><button class="s" id="meshbtn">mesh the assembly</button><label><input type="checkbox" id="showmesh" checked> show the mesh on the solids</label><label title="Colour every surface face by the scaled Jacobian of its element (1 ideal, 0 flat; Hex20: min over the corners and the Gauss points, TET10: min over the corners) and draw the edges of the elements below the threshold through the solid, so that poor elements inside the module are seen too"><input type="checkbox" id="showq"> element quality</label><label class="f" id="qthrbox" title="Elements below this scaled Jacobian are drawn with their edges (at most 0.5)"><span>below</span><input id="qthr" type="number" step="0.05" min="0" max="0.5" value="0.2" style="width:52px"></label><span class="note" id="qlegend"></span><span class="note" id="meshinfo">no mesh yet: the button meshes the assembly on the server with the element size l<sub>e</sub> of the case</span></div>
   <div class="row"><span class="note" id="meshscope"></span></div>
   <div class="row"><label class="f" id="meshjointbox" title="the joint between the bodies. interface: each body meshed on its own, node-to-surface rows. matched (28 Nov 2026): the contact facets meshed node for node alike. conforming (29 Nov 2026): one module plan in every body. matched and conforming: Hex27, vertical columns"><span>joint</span><select id="meshjoint"><option value="conforming">conforming (node to node, the standard)</option><option value="matched">matched</option><option value="interface">interface (each body on its own, node to surface; old)</option></select></label><label class="f" id="meshholesbox" title="the mesh around the bolt holes of the conforming joint. graded (29 Nov 2026): triangles from the hole edge out, finest at the hole, no ring; the washer presses on the part of the faces inside its circle. tri: one ring of quads to the washer circle, then triangles. O-grid: the O-grid block"><span>holes</span><select id="meshholes"><option value="graded">graded (no ring, the standard)</option><option value="tri">tri (washer ring)</option><option value="ogrid">O-grid (old)</option></select></label><label class="f" id="meshbandbox" title="the mid-span band (29 Nov 2026, swept_mesh._band_lines/_band_columns): rows of l_e along the mid-span plane y = 0 of every module, its columns at right angles to it; swept meshes only"><span>mid-span band</span><select id="meshband"><option value="0">none</option><option value="1">1 row of l<sub>e</sub></option><option value="2">2 rows of l<sub>e</sub></option></select></label><label class="f" id="meshwebbox" title="conforming: the web meshed with its module, sharing the nodes of its footprint (its lines enter the plan of the module). tied: the web meshed on its own and bonded by the node-to-surface tie"><span>web</span><select id="meshweb"><option value="conforming">conforming</option><option value="tied">tied</option></select></label><span class="note">the button meshes and draws the mesh only; nothing runs</span></div>
   <div class="row"><span class="note" id="meshernote"></span></div>
  </section>
  <section class="panel" id="boltpanel" data-sub="geometry">
   <h2>Bolts</h2>
   <div class="note" id="boltnote"></div>
   <div class="row" id="boltrow"><b>bolts</b>
    <label class="f" title="discrete: the shank an elastic beam from the head to the nut, bearing on the hole wall and, by its head and nut, on the washer circle d_head (imprinted in the mesh), all one-sided interface rows; beam: a rigid section per plate coupled to the whole hole wall and head annulus (stiffer)"><span>model</span><select id="bmodel"><option value="discrete">discrete (interfaces)</option><option value="beam">beam on rigid sections</option></select></label>
    <label class="f" title="the bolt diameter, also the hole (no clearance)"><span>d<sub>b</sub> [mm]</span><input id="db" type="number" step="0.5" min="2" style="width:52px"></label>
    <label class="f" title="the circle under the head and the nut (the washer, ISO 7093: M10 30 mm), imprinted in the mesh"><span>d<sub>head</sub> [mm]</span><input id="dhead" type="number" step="0.5" min="2" style="width:52px"></label>
    <b>steel</b>
    <label class="f"><span>E<sub>b</sub> [MPa]</span><input id="Eb" type="number" step="1000" style="width:80px"></label>
    <label class="f"><span>&nu;<sub>b</sub></span><input id="nub" type="number" step="0.01" style="width:52px"></label>
    <label class="f"><span>f<sub>yb</sub> [MPa]</span><input id="fyb" type="number" step="10" style="width:60px"></label>
    <label class="f"><span>pretension F<sub>p</sub> [kN]</span><input id="Fp" type="number" step="0.5" min="0" style="width:60px"></label>
    <label class="f"><span>hole size l<sub>h</sub> [mm]</span><input id="lh" type="number" step="0.5" min="0" style="width:60px" placeholder="r_b"></label>
    <label><input type="checkbox" id="bear" checked> bearing compression-only</label></div>
  </section>
  <section class="panel" data-sub="bc" hidden>
   <h2 id="seltitle">Selection</h2>
   <div class="note" id="sellist">nothing selected</div>
   <div class="row"><span id="seladd">Enter adds the selection</span><span hidden><label><input type="radio" name="addkind" value="support" checked> support</label><label><input type="radio" name="addkind" value="load"> load</label></span>
    <button class="s" id="selfix" title="Enter">add to the list (Enter)</button><button class="s" id="selnone" title="Esc">discard the selection (Esc)</button><button class="s" id="selclear" title="Delete">remove its boundary conditions (Delete)</button></div>
   <div class="row" id="rowsup" data-sub="bc" hidden><span>support fixes:</span><label><input type="checkbox" id="sdx" checked> x</label><label><input type="checkbox" id="sdy" checked> y</label><label><input type="checkbox" id="sdz"> z</label><label><input type="checkbox" id="sdn" checked> n (facet normal)</label></div>
   <div class="row" id="rowload" data-sub="bc" hidden style="display:none"><span>load:</span><span id="slload"></span></div>
  </section>
  <section class="panel" data-sub="bc" hidden>
   <h2>Line on a facet</h2>
   <div class="row"><span>across the selected facets at</span><select id="lnaxis"><option value="x">x</option><option value="y">y</option></select><span>=</span><input id="lnval" type="number" step="1" value="0"><span>mm</span><button class="s" id="lnat">add</button></div>
   <div class="row"><span>from</span><input id="lnx0" type="number" step="1" placeholder="x"><input id="lny0" type="number" step="1" placeholder="y"><input id="lnz0" type="number" step="1" placeholder="z"><span>to</span><input id="lnx1" type="number" step="1" placeholder="x"><input id="lny1" type="number" step="1" placeholder="y"><input id="lnz1" type="number" step="1" placeholder="z"><button class="s" id="ln2p">add</button></div>
   <div class="row"><button class="s" id="lndraw">draw with two clicks</button><span class="note" id="lnnote"></span></div>
  </section>
  <section class="panel mmwin" data-sub="bc" hidden><h2>Supports<button class="mm" title="minimize or maximize the list">&minus;</button></h2><table id="sup"><thead><tr><th>module</th><th>facet / edge</th><th>fixed in</th><th>normal n</th><th></th></tr></thead><tbody></tbody></table><div class="note" id="supnote"></div></section>
  <section class="panel mmwin" data-sub="bc" hidden><h2>Loads<button class="mm" title="minimize or maximize the list">&minus;</button></h2><table id="lds"><thead><tr><th>#</th><th>type</th><th>value</th><th>on</th><th></th></tr></thead><tbody></tbody></table>
   <div class="row"><label><input type="checkbox" id="selfw" checked> self-weight, a permanent action of every case</label></div></section>
  <section class="panel" data-sub="analysis" hidden>
   <h2>Analysis</h2>
   <div class="row"><b id="antype"></b></div>
   <div class="note" id="annote"></div>
   <div class="row nlonly">
    <label class="f"><span>roving piece [mm]</span><input id="nlpiece" type="number" step="1" min="1"></label>
    <label class="f" id="nlpenbox" hidden title="stiffness of the one-sided springs of the contact and of the bearing per area, as a multiple of E/h"><span>contact stiffness [E/h]</span><input id="nlpen" type="number" step="1" min="0.1" value="10"></label>
    <label><input type="checkbox" id="rupt" checked> rovings break at f<sub>ru</sub></label>
    <label title="large displacements and rotations (Total Lagrangian: Green-Lagrange strain, second Piola-Kirchhoff stress); the rovings and the interface normals follow the deformation, the supports and loads act on the moving points in their global directions. Off: small displacements, as before"><input type="checkbox" id="gnl"> geometric nonlinearity</label>
   </div>
  </section>
  <section class="panel" data-sub="solver" hidden>
   <h2>Solver</h2>
   <div class="note" id="svnote"></div>
   <div class="row nlonly">
    <label class="f" title="full: the structural matrix again at every iteration (robust, the runs before); modified: once per substep (cheaper iterations, more of them)"><span>Newton&ndash;Raphson</span><select id="svmethod"><option value="full">full (matrix every iteration)</option><option value="modified">modified (matrix once per substep)</option></select></label>
    <label class="f" title="secant: the secant matrix of the laws (ATENA's choice, symmetric, the compiled fast path); consistent: the consistent tangent of the laws (fewer iterations near the peak, no compiled path, slower per iteration)"><span>matrix</span><select id="svtangent"><option value="secant">secant (fast, compiled)</option><option value="consistent">consistent tangent</option></select></label>
    <label class="f" title="implicit: the crack history at the iterate inside every iteration (ATENA); IMPLEX: the history frozen at its extrapolation for the substep (every substep linear, the damage one substep late)"><span>crack history</span><select id="svhist"><option value="implicit">implicit (ATENA)</option><option value="implex">IMPLEX</option></select></label>
    <label title="Crisfield's line search scales every correction (eta 0.1 to 1)"><input type="checkbox" id="svls" checked> line search</label>
   </div>
   <div class="row nlonly">
    <label class="f" title="residual: |r| / (|f_int| + |lam f_ext|) below the limit; ATENA: its four criteria (displacement, residual, absolute residual, energy) at 5 %, 5 %, 5 %, 5e-4"><span>convergence</span><select id="svcrit"><option value="residual">relative residual</option><option value="atena">ATENA's four criteria</option></select></label>
    <label class="f"><span>residual limit</span><input id="nltol" type="number" step="0.01" min="0" style="width:64px"></label>
    <label class="f"><span>iterations per substep</span><input id="nliter" type="number" step="1" min="1" style="width:56px"></label>
    <label class="f" title="a substep that does not converge is halved from the last converged state, up to this many times; 0: its best iterate is kept (ATENA's deck)"><span>bisections</span><input id="svbis" type="number" step="1" min="0" max="8" style="width:50px"></label>
    <label class="f" title="the run stops when this many substeps in a row hold no equilibrium (residual above 10 %), and says so in its log; 0: never"><span>stop after n without convergence</span><input id="nlstop" type="number" step="1" min="0" style="width:56px"></label>
   </div>
   <h3 class="nlonly" style="margin:10px 0 4px;font-size:13px">Computation</h3>
   <div class="row nlonly">
    <label class="f" title="the point laws of C2 and M7: Numba (compiled for the CPU, the reference); NVIDIA Warp on the CPU (the same kernels that run on a GPU, checked against Numba to 1e-11); Warp on an NVIDIA GPU (CLAIX H100, not on this Mac)"><span>material kernels</span><select id="svkern"><option value="numba">Numba, CPU (reference)</option><option value="warp">NVIDIA Warp, CPU</option><option value="warp-cuda">NVIDIA Warp, GPU (CUDA)</option></select></label>
    <label class="f" title="the principal directions of the strain and stress tensors (crack frames): NumPy eigh (the reference) or the closed-form 3x3 solution (Smith 1961, Kopp 2008), same values to 1e-10"><span>crack frames</span><select id="sveig"><option value="numpy">NumPy eigh (reference)</option><option value="closed">closed-form 3&times;3</option></select></label>
    <label class="f" title="the linear system of every iteration: direct (one Cholesky factorisation per iteration, the reference) or inexact Newton-Krylov (CG/GMRES with a smoothed-aggregation multigrid preconditioner kept over the iterations and rebuilt when interface pairs open or close or the cracking changes)"><span>linear solves</span><select id="svlin"><option value="direct">direct, Cholesky (reference)</option><option value="krylov">Newton&ndash;Krylov, AMG</option></select></label>
    <label class="f" title="chosen on the Mesh tab"><span>mesh</span><select id="svmesh" disabled><option value="tet10">TET10 (swept columns cut into tetrahedra)</option><option value="tet10t">TET10T tailored (the tailored columns cut into tetrahedra)</option><option value="hex20r">Hex20R (2x2x2 Gauss)</option><option value="hex20w">Hex20W (Hex20R, wedge tips)</option><option value="hex20">Hex20 (full 3x3x3 Gauss)</option><option value="hex27">Hex27 (Q2, 3x3x3 Gauss)</option><option value="hex27w">Hex27W (Hex27, wedge tips)</option><option value="hex27t">Hex27T tailored (l_e a multiple of the roving spacing)</option></select></label>
   </div>
   <h3 class="nlonly" style="margin:10px 0 4px;font-size:13px">Load steps</h3>
   <table id="lstab" class="nlonly"><thead><tr><th>#</th><th>ends at [% of the load]</th><th id="lsmmh">[mm]</th><th>substeps</th><th>increment</th><th></th></tr></thead><tbody></tbody></table>
   <div class="row nlonly"><button id="lsadd" title="split the last load step: a new one after it">+ load step</button><button id="lsuni" title="one load step of equal substeps">uniform</button>
    <span class="note" id="lssum"></span><input id="nsteps" type="hidden"></div>
   <svg id="lsplot" class="nlonly" width="100%" height="230" style="display:block;margin-top:6px"></svg>
  </section>
  <section class="panel" data-sub="geometry"><h2>Geometry</h2><div id="geom" class="note"></div></section>
  <section class="panel" data-sub="run" hidden>
   <h2>Solve</h2>
   <div class="row"><button id="solve" class="red">Solve</button><button id="stop" class="s" hidden>stop, keep the steps</button><div class="bar"><div id="barfill"></div></div><span id="pct" style="min-width:48px;text-align:right">&nbsp;</span></div>
   <div class="note" id="solvestat"></div>
  </section>
  <section class="panel" id="prejobs" data-sub="run" hidden>
  <h2>Jobs</h2>
  <div class="row"><button class="s" id="jobadd">add the current case as a job</button>
   <span>sweep</span><select id="sweepvar"><option value="h">h</option><option value="a">a</option><option value="b">b</option><option value="c">c</option><option value="e_x">e_x</option><option value="e_y">e_y</option><option value="gamma">&gamma;</option><option value="l_e">l_e</option><option value="n_L">n_L</option></select>
   <input id="sweepvals" type="text" placeholder="12, 15, 18" style="width:150px"><button class="s" id="jobsweep">one job per value</button>
   <span style="flex:1"></span><label class="f nlonly"><span>at once</span><input id="jobpar" type="number" min="1" max="12" value="4" style="width:48px"></label><button class="red" id="jobrun">solve all</button><button class="s" id="jobcompare" title="the ticked finished jobs side by side in post-processing">compare</button><button class="s" id="jobclear">remove the finished jobs</button><span class="note" id="jobnote"></span></div>
  <table id="jobs" class="jobs"><thead><tr><th>#</th><th>name</th><th>parameters</th><th>status</th><th></th><th title="tick up to three finished jobs and press compare">compare</th></tr></thead><tbody></tbody></table>
 </section>
  <section class="panel" data-sub="run" hidden>
   <h2>Case JSON</h2>
   <div class="row"><button class="s" id="dl">download case.json</button><button class="s" id="copy">copy</button></div>
   <textarea id="json" rows="10" readonly></textarea>
   <pre id="py"></pre>
  </section>
 </div>
</main>
</div>
<div id="page-post" class="tabpage" hidden>
 <div id="postbar">
  <span id="restitle"><b>no solution yet</b></span>
  <label class="f"><span>results file (<code>*_results.json</code> of run_case)</span><input type="file" id="resfile" accept=".json,application/json"></label>
  <label class="f"><span>runs in the output folder of the server</span><span class="row"><select id="runs" style="min-width:220px"><option value="">&ndash;</option></select><button class="s" id="runload">open</button><button class="s" id="runrefresh">refresh</button><button class="s" id="runremove" title="remove the selected run: its files go to simulations/_removed/ (click twice)">remove</button></span></label>
  <a id="reslink" class="note" href="#" target="_blank" hidden>standalone results page</a>
  <span class="note" id="postnote"></span>
 </div>
 <section class="panel" id="curvepanel"><h2>Compare curves: force against deflection of the simulations and the experiments</h2>
  <div class="row"><button class="s" id="cvrefresh">refresh</button><button class="s" id="cvclear">clear</button><span class="note" id="cvnote">tick simulations and experiments; a step above the residual limit is drawn hollow</span></div>
  <div id="cvwrap" style="display:grid;grid-template-columns:minmax(260px,330px) minmax(0,1fr);gap:10px;align-items:start">
   <div id="cvmenu"><div id="cvmhead" title="drag this bar to move the menu as a window" style="display:flex;align-items:center;gap:6px;margin:0 0 4px;cursor:move;user-select:none;background:#eef3fa;border:1px solid #d5dde6;border-radius:4px;padding:4px 6px"><span style="color:#7d93ad;letter-spacing:-2px;font-size:14px">&#8942;&#8942;</span><b style="flex:1;font-size:12px">Simulations and experiments</b><button class="s" id="cvwin" title="the menu as a window of its own: drag it by this bar, pull any edge or corner">open as window</button></div>
    <div id="cvlist" style="max-height:440px;overflow:auto;font-size:12px"></div></div>
   <div id="cvplot" style="min-width:0"><svg id="cvchart" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 400" style="width:100%;height:auto;background:#fff"></svg><div id="cvlegend" style="font-size:12px;display:flex;flex-wrap:wrap;gap:4px 14px"></div></div>
  </div></section>
 <section class="panel" id="postjobs"><h2>Jobs</h2><div class="row"><button class="red" id="jobcompare2" title="the ticked finished jobs side by side below the solution">compare</button></div>
  <table id="jobs2" class="jobs"><thead><tr><th>#</th><th>name</th><th>parameters</th><th>status</th><th></th><th title="tick up to three finished jobs and press compare">compare</th></tr></thead><tbody></tbody></table></section>
 <section class="panel" id="results" hidden>
  __EXPLORER_BODY__
 </section>
</div>
<script>
__EXPLORER_JS__
let G = __GEOM__;
let SERVER = __SERVER__;
const CASE0 = __CASE__;
const $ = id => document.getElementById(id);
window.addEventListener("error", e => { $("status").innerHTML = '<span class="bad">JS error: ' + e.message + "</span>"; });
function bridge() { try { return window.parent && window.parent !== window ? window.parent.__fe_comm || null : null; } catch (e) { return null; } }
async function api(path, init) {                                 // every request of the page: over HTTP to SERVER, or through the kernel bridge of a notebook widget
  const b = bridge();
  if (!b) return fetch(SERVER + path, init);
  const r = await b({method: (init && init.method) || "GET", path, body: init && init.body !== undefined ? JSON.parse(init.body) : null});
  return {ok: r.status < 400, status: r.status, statusText: r.statusText || "", json: async () => r.json, text: async () => typeof r.json === "string" ? r.json : JSON.stringify(r.json)};
}
const DEFS = `<defs><pattern id="hatch" patternUnits="userSpaceOnUse" width="6" height="6" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="6" stroke="#00549f" stroke-width="1.6"/></pattern>
<marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#cc071e"/></marker>
<marker id="cone" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#00549f"/></marker><marker id="conesym" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#a9bdd6"/></marker></defs>`;
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const fmt = v => !isFinite(v) ? "&ndash;" : Math.abs(v) >= 1000 ? v.toFixed(0) : (+v.toPrecision(4)).toString();

// ---- state --------------------------------------------------------------------------------
const RE0 = G.reinforcement || {};
const MAT0 = {E_c: 23800, nu_c: 0.2, rho_c: 2.4e-6, f_ct: 2.3, f_c: 68, include: false, E_r: 170000, rho_r: 1.8e-6, A_warp: 1.81, A_weft: 1.81,
              l_x: RE0.l_x || 12.7, l_y: RE0.l_y || 12.7, n_layers: RE0.layers ? RE0.layers.length : 1, E_b: 210000, nu_b: 0.3, f_yb: 640};
const BOLTED = ["TMSEB", "TMSB"];
const AN0 = {law: "linear", n_steps: 30, tol: 0.05, max_iter: 40, piece: 10, rupture: true, set: "", penalty: 10, stop_after: 8, geometry: "linear"};
const C = Object.assign({name: "case", kind: G.kind, parameters: G.parameters, assembly: G.assembly, mesh_size: 2 * G.parameters.h, tie: BOLTED.includes(G.kind) ? "contact" : "nts",
                         bearing: "unilateral", material: MAT0, supports: [], loads: []}, CASE0 || {});          // no preset: supports and loads are picked by hand
C._kindSeen = C.kind;                                            // the kind the interface select belongs to (readInputs resets the select when it changes)
C.loads = C.loads.filter(L => L.type !== "self_weight");         // the self-weight is a permanent action, not an entry (older cases carried one)
if (C.extra_solids && !G.extra) G.stale = true;                   // a case with added solids (an MDO design) opened on the plain geometry: build it again
C.material = Object.assign({G_F: 1.06, f_ru: 1636}, MAT0, C.material || {});
C.analysis = Object.assign({}, AN0, C.analysis || {});
const sel = {faces: new Set(), edges: new Set()};              // "m|f" and "m|a|b" keys of the selection
let MESH = null;                                                // surface mesh from the server: {nodes, tris, tri_module, tri_facet, info, byFacet, stale}
const QCOL = ["#a50026", "#f46d43", "#fdae61", "#fee08b", "#d9ef8b", "#eef1ec"];   // the bins of mesh_quality.BINS: 0, .1, .2, .3, .5, .7, 1
const qBin = q => { const B = (MESH && MESH.quality && MESH.quality.bins) || [0, .1, .2, .3, .5, .7, 1.0001]; for (let k = B.length - 2; k >= 0; k--) if (q >= B[k]) return k; return 0; };
const qColor = (q, sh) => { if (!(q >= 0)) return "#bbb"; const h = QCOL[qBin(q)], f = 0.78 + 0.22 * sh;
  return `rgb(${[1, 3, 5].map(i => Math.round(parseInt(h.substr(i, 2), 16) * f)).join(",")})`; };
const qThr = () => Math.min(0.5, Math.max(0, +$("qthr").value || 0));
function qLegend() {                                            // the histogram of the quality bins and the elements below the threshold
  const el = $("qlegend"), Q = MESH && MESH.quality;
  if (!Q || !$("showq").checked || MESH.stale) { el.innerHTML = ""; return; }
  if (Q.error) { el.innerHTML = '<span class="bad">quality: ' + Q.error + "</span>"; return; }
  const n = Q.poor.filter(e => e.q < qThr()).length;
  el.innerHTML = "scaled Jacobian: " + Q.hist.map((c, k) => `<span style="display:inline-block;width:10px;height:10px;background:${QCOL[k]};border:1px solid #888;vertical-align:-1px"></span> ${fmt(Q.bins[k])}–${fmt(Math.min(1, Q.bins[k + 1]))}: ${c}`).join(" &nbsp;")
    + ` &nbsp;· min ${fmt(Q.q_min)}, mean ${fmt(Q.q_mean)}, ${n} of ${Q.n} ${Q.kind === "HEX20" ? "hexahedra" : "tetrahedra"} below ${fmt(qThr())} (red edges)`;
}
const view = {az: -35, el: 30, zoom: 1, pan: [0, 0], box: null};
let lo = [0, 0, 0], hi = [1, 1, 1], diag = 1;
function bounds() { lo = [Infinity, Infinity, Infinity]; hi = [-Infinity, -Infinity, -Infinity];
  for (const s of G.solids) for (const p of s.X) for (let k = 0; k < 3; k++) { if (p[k] < lo[k]) lo[k] = p[k]; if (p[k] > hi[k]) hi[k] = p[k]; }
  diag = Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]); }
const supportAt = (m, fi) => C.supports.findIndex(s => s.module === m && s.facet === fi && !s.edge && !s.line);
const edgeSupportAt = (m, a, b) => C.supports.findIndex(s => s.edge && s.module === m && Math.min(...s.edge) === Math.min(a, b) && Math.max(...s.edge) === Math.max(a, b));
function edgeFacets(m, a, b) {                                   // the facets of module m that contain the polygon edge a-b (two on a closed solid)
  const s = G.solids.find(x => x.index === m), out = [];
  s.faces.forEach((f, fi) => { for (let k = 0; k < f.length; k++) { const i = f[k], j = f[(k + 1) % f.length];
    if (Math.min(i, j) === Math.min(a, b) && Math.max(i, j) === Math.max(a, b)) { out.push(fi); break; } } });
  return out; }
function edgeFacetLike(m, a, b, nRef) {                          // the facet of the edge whose normal is closest to nRef (the first one without a reference)
  const s = G.solids.find(x => x.index === m), fs = edgeFacets(m, a, b);
  return nRef ? fs.reduce((best, fi) => dot(s.normals[fi], nRef) > dot(s.normals[best], nRef) ? fi : best, fs[0]) : fs[0]; }
const edgeEntry = (m, a, b, directions, facet) => ({module: m, edge: [a, b], facet: facet !== undefined ? facet : edgeFacets(m, a, b)[0], directions});
function loadsOnFacet(m, fi) { const out = []; C.loads.forEach((L, k) => { if ((L.facets || []).some(([a, b]) => a === m && b === fi)) out.push(k); }); return out; }
function loadsOnEdge(m, a, b) { const out = []; C.loads.forEach((L, k) => { if ((L.edges || []).some(([mm, x, y]) => mm === m && Math.min(x, y) === Math.min(a, b) && Math.max(x, y) === Math.max(a, b))) out.push(k); }); return out; }
const dropFacet = (m, fi) => { for (const k of loadsOnFacet(m, fi)) C.loads[k].facets = C.loads[k].facets.filter(([a, b]) => !(a === m && b === fi)); };
const dropEdge = (m, a, b) => { for (const k of loadsOnEdge(m, a, b)) C.loads[k].edges = C.loads[k].edges.filter(([mm, x, y]) => !(mm === m && Math.min(x, y) === Math.min(a, b) && Math.max(x, y) === Math.max(a, b))); };

// ---- load groups: types, inputs, text -------------------------------------------------------------
// ---- sketches of the conditions (user, 19 Nov 2026: "sketch how the boundary condition works when we choose them"): one per kind in use,
// a section across the support or the loaded line; the model of each: fesolver.constraints (held nodes), fesolver.nlrun (hinge_plates, contact_load)
const SK = (() => {
  const W = 300, H = 140, BL = "#00549f", GR = "#8a96a3", RD = "#cc071e", GN = "#2e8b57";
  const svg = body => `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg"><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0L10,5L0,10z" fill="context-stroke"/></marker></defs>${body}</svg>`;
  const slab = (x0, y0, x1, y1, t = 14) => `<polygon points="${x0},${y0} ${x1},${y1} ${x1},${y1 + t} ${x0},${y0 + t}" fill="#e6e9ee" stroke="${GR}"/>`;
  const arrow = (x0, y0, x1, y1, c, w = 1.8, two = false) => `<line x1="${x0}" y1="${y0}" x2="${x1}" y2="${y1}" stroke="${c}" stroke-width="${w}" marker-end="url(#ah)"${two ? ' marker-start="url(#ah)"' : ""}/>`;
  const txt = (x, y, t, c = "#33465c", a = "middle") => `<text x="${x}" y="${y}" font-size="11" fill="${c}" text-anchor="${a}" font-family="Inter,sans-serif">${t}</text>`;
  const hatch = (x0, x1, y) => `<line x1="${x0}" y1="${y}" x2="${x1}" y2="${y}" stroke="${GR}" stroke-width="1.5"/>` + Array.from({length: Math.round((x1 - x0) / 8)}, (_, i) => `<line x1="${x0 + 8 * i + 6}" y1="${y}" x2="${x0 + 8 * i}" y2="${y + 6}" stroke="${GR}"/>`).join("");
  return {
    strip: (dirs) => svg(slab(40, 50, 260, 50) + [0, 1, 2, 3, 4].map(i => { const x = 110 + 20 * i;
        return `<circle cx="${x}" cy="64" r="2.6" fill="${BL}"/><polygon points="${x},66 ${x - 6},78 ${x + 6},78" fill="none" stroke="${BL}"/>`; }).join("") + hatch(98, 202, 80)
      + `<path d="M 70 30 A 40 40 0 0 1 120 22" fill="none" stroke="${RD}" stroke-width="1.6"/><line x1="96" y1="16" x2="104" y2="30" stroke="${RD}" stroke-width="2"/><line x1="104" y1="16" x2="96" y2="30" stroke="${RD}" stroke-width="2"/>`
      + txt(150, 108, "every node of the strip held in " + dirs.join(", ")) + txt(150, 124, "the facet cannot turn there: a clamp", RD)),
    hinge: () => svg(`<g transform="rotate(-12 150 70)">` + slab(40, 40, 260, 40) + `<rect x="96" y="54" width="108" height="6" fill="${BL}"/>` + arrow(150, 54, 150, 30, GN, 2.2)
        + arrow(110, 66, 190, 66, BL, 1.4, true) + `</g><circle cx="152" cy="${86}" r="9" fill="#fff" stroke="${BL}" stroke-width="1.8"/>`
      + `<path d="M 134 84 A 18 18 0 0 0 170 84" fill="none" stroke="${BL}" stroke-width="1.4" marker-end="url(#ah)"/><rect x="132" y="95" width="40" height="10" fill="#fff" stroke="${GR}"/>` + hatch(118, 186, 105)
      + txt(166, 16, "pushes only, along n", GN, "start") + txt(16, 98, "slides along the plate", BL, "start") + txt(150, 124, "a plate on a cylinder: it turns with the facet")),
    facet: (dirs) => svg(slab(40, 50, 260, 50) + [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10].map(i => { const x = 50 + 20 * i;
        return `<circle cx="${x}" cy="64" r="2.4" fill="${BL}"/><polygon points="${x},66 ${x - 5},76 ${x + 5},76" fill="none" stroke="${BL}"/>`; }).join("") + hatch(40, 262, 78)
      + txt(150, 108, "every node of the facet held in " + dirs.join(", ")) + txt(150, 124, dirs.length >= 3 ? "the facet is held still" : "free in the other directions (e.g. a symmetry plane)")),
    edge: (dirs) => svg(slab(40, 50, 260, 50) + `<circle cx="150" cy="64" r="3" fill="${BL}"/><polygon points="150,67 143,80 157,80" fill="none" stroke="${BL}"/>` + hatch(132, 170, 82)
      + txt(150, 108, "the nodes of the edge or line held in " + dirs.join(", ")) + txt(150, 124, "a line: the facet turns about it")),
    disp: () => svg(`<path d="M 40 40 Q 150 62 260 40 L 260 54 Q 150 76 40 54 Z" fill="#e6e9ee" stroke="${GR}"/>` + [60, 100, 150, 200, 240].map(x => arrow(x, 14, x, 36 + (x === 150 ? 10 : 2), RD)).join("")
      + arrow(250, 64, 250, 46, RD, 1.4) + txt(150, 100, "every loaded node moved by u") + txt(150, 116, "a node that would sag further is pulled back up", RD) + txt(150, 132, "(the facet held to the imposed line)")),
    law: (kind) => { const ax = `<line x1="40" y1="70" x2="270" y2="70" stroke="${GR}"/><line x1="150" y1="10" x2="150" y2="128" stroke="${GR}"/>` + txt(272, 66, "&#949;", GR, "end") + txt(156, 18, "&#963;", GR, "start");
      const c = kind === "linear" ? `<line x1="70" y1="118" x2="230" y2="22" stroke="${BL}" stroke-width="2.2"/>`
        : `<path d="M 150 70 L 166 44 C 172 40, 178 56, 190 62 S 230 68, 266 69" fill="none" stroke="${RD}" stroke-width="2.2"/><path d="M 150 70 C 132 96, 108 118, 92 120 C 78 121, 64 112, 46 104" fill="none" stroke="${BL}" stroke-width="2.2"/>`
          + txt(170, 38, "f<tspan font-size='8'>t</tspan>", RD, "start") + txt(92, 134, "f<tspan font-size='8'>c</tspan>", BL);
      const mp = kind === "m7" ? `<g transform="translate(232 112)">${[0, 30, 60, 90, 120, 150].map(a => `<line x1="${-14 * Math.cos(a * Math.PI / 180)}" y1="${-14 * Math.sin(a * Math.PI / 180)}" x2="${14 * Math.cos(a * Math.PI / 180)}" y2="${14 * Math.sin(a * Math.PI / 180)}" stroke="${GN}" stroke-width="1.4"/>`).join("")}<circle r="14" fill="none" stroke="${GN}"/></g>` + txt(200, 134, "37 microplanes", GN, "end") : "";
      return svg(ax + c + mp + (kind === "c2" ? txt(262, 104, "a crack band per element", GR, "end") : "") + (kind === "linear" ? txt(262, 104, "no cracking", GR, "end") : "")); },
    mesh: (le) => { const h = 15, sc = 4.2, T = h * sc, n = Math.max(1, Math.round(h / le)), L = 240, w = Math.min(L, le * sc);
      let tri = ""; for (let x = 0; x < L - 1e-6; x += w) { const x1 = Math.min(x + w, L);
        for (let j = 0; j < n; j++) { const y0 = 30 + j * T / n, y1 = 30 + (j + 1) * T / n;
          tri += `<polygon points="${30 + x},${y0} ${30 + x1},${y0} ${30 + x},${y1}" fill="#e6e9ee" stroke="${BL}" stroke-width="1"/><polygon points="${30 + x1},${y0} ${30 + x1},${y1} ${30 + x},${y1}" fill="#eef3fa" stroke="${BL}" stroke-width="1"/>`; } }
      return svg(tri + `<line x1="20" y1="30" x2="20" y2="${30 + T}" stroke="${GR}" marker-start="url(#ah)" marker-end="url(#ah)"/>` + txt(14, 30 + T / 2 + 4, "h", GR, "end")
        + txt(150, 112, `l<tspan font-size='8'>e</tspan> = ${le} mm: ${n === 1 ? "one element" : n + " elements"} through h = 15 mm`) + txt(150, 128, "TET10, 4 Gauss points each", GR)); },
    gnl: (on) => { const beam = on ? `<path d="M 40 40 Q 150 40 250 96" fill="none" stroke="#5a6470" stroke-width="7"/>` : `<path d="M 40 40 L 250 40" fill="none" stroke="#c9ced6" stroke-width="7"/><path d="M 40 40 Q 150 40 250 96" fill="none" stroke="#5a6470" stroke-width="7" stroke-dasharray="1 0"/>`;
      return svg(`<rect x="28" y="24" width="12" height="34" fill="${GR}"/>` + beam + (on ? arrow(232, 70, 262, 120, RD) + txt(150, 126, "strains from the deformed shape: a rotation strains nothing", "#33465c")
          + txt(150, 140, "") : arrow(250, 52, 250, 104, RD) + txt(150, 126, "strains of the undeformed shape: a rotation looks like strain", "#33465c")) + txt(270, 30, on ? "large displacements" : "small displacements", on ? GN : BL, "end")); },
    area: (kind) => { const sl = slab(40, 70, 260, 40);
      const ar = kind === "edge_load" ? [0, 1, 2].map(i => arrow(258, 4 + 0 * i, 258, 36, RD)).slice(0, 1).join("") + `<line x1="260" y1="40" x2="260" y2="54" stroke="${RD}" stroke-width="4"/>` + [0, 1, 2].map(i => arrow(244 + 8 * i, 8, 252 + 8 * i - 8 * i + 8 * i, 34, RD)).join("")
        : [60, 100, 140, 180, 220].map(x => { const y = 70 - (x - 40) * 30 / 220;
          return kind === "plan_load" ? arrow(x, y - 34, x, y - 3, RD) : kind === "pressure" ? arrow(x - 4, y - 30, x + 1, y - 2, RD) : arrow(x - 26, y - 22, x - 2, y - 4, RD); }).join("");
      const cap = {plan_load: ["q per plan area, always vertical", "(snow, live load, self-weight-like)"], pressure: ["p per area, normal to the facet", "turns with the facet's slope"],
                   traction: ["a stress vector per area", "in a fixed direction you give"], edge_load: ["q per length along an edge", "(a line load)"]}[kind];
      return svg(sl + ar + txt(150, 112, cap[0]) + txt(150, 128, cap[1], GR)); },
    push: () => svg(`<rect x="40" y="18" width="220" height="8" fill="#5a6470"/><rect x="146" y="10" width="8" height="24" fill="#5a6470"/><rect x="40" y="10" width="220" height="4" fill="#5a6470"/>`
      + `<path d="M 40 34 Q 120 34 170 34 Q 220 36 260 52 L 260 66 Q 220 50 170 48 Q 120 48 40 48 Z" fill="#e6e9ee" stroke="${GR}"/>` + [60, 90, 120, 150].map(x => arrow(x, 26, x, 34, RD)).join("")
      + `<line x1="220" y1="27" x2="220" y2="39" stroke="${GN}" stroke-dasharray="2 2"/>` + txt(232, 33, "gap", GN, "start")
      + txt(150, 92, "a rigid beam moved by u: it pushes, never pulls") + txt(150, 108, "where the facet sags below it the load stops", RD) + txt(150, 124, "and goes to the parts still in contact"))};
})();
function sketchBox(list) { return list.map(([svg, cap]) => `<figure>${svg}<figcaption>${cap}</figcaption></figure>`).join(""); }
function supSketches() { const seen = {}, out = [];
  for (const s of C.supports) { const d = s.directions || [];
    const k = s.hinge ? "hinge" : s.line ? "strip:" + d.join("") : s.edge ? "edge:" + d.join("") : "facet:" + d.join("");
    if (seen[k]) continue; seen[k] = 1;
    if (s.hinge) out.push([SK.hinge(), "<b>hinge</b> (the WB1.0 rig): the strip rests on a rigid plate welded on a cylinder; the facet presses on it along its normal and may lift off, slides along it freely, and the plate turns about the line. Lines on one axis share one plate. Nonlinear runs."]);
    else if (s.line) out.push([SK.strip(d), `<b>line support with a band</b>: every node within the band held in ${d.join(", ")}. Two rows of held nodes stop the facet from turning: a clamp the rig may not have (tick <b>hinge</b> for a plate on a cylinder).`]);
    else if (s.edge) out.push([SK.edge(d), `<b>edge</b>: the nodes on the edge held in ${d.join(", ")}; the facet turns about it.`]);
    else out.push([SK.facet(d), `<b>facet</b>: every node of the facet held in ${d.join(", ")}` + (s.symmetry ? ": a symmetry plane, the part beyond it mirrored." : ".")]); }
  return sketchBox(out); }
function ldSketches() { const out = [];
  if (C.loads.some(L => L.type === "displacement" && !L.unilateral)) out.push([SK.disp(), "<b>imposed displacement</b>: the loaded nodes follow u exactly, also where the structure would sag more (they are pulled back), so the force can include pulls the rig cannot apply."]);
  if (C.loads.some(L => L.type === "displacement" && L.unilateral)) out.push([SK.push(), "<b>push only</b>: a rigid beam moved by u on the loaded facets, lowered onto the assembly as it hangs; each node is pushed while it touches the beam and free when it sags below it. Nonlinear runs."]);
  return sketchBox(out); }
// ---- the palette of the conditions, left of the view (user, 19 Nov 2026: "bring the panel to the left side. I need to be able to select
// the boundary conditions, like an icon, then it expands and shows a bit deeper explanation"): a click selects the kind for what is added
// next (the selection with Enter, a line of "Line on a facet") and opens its card
const BCMODE = {k: null, hinge: false, push: false, ent: null};
const ENTSVG = {                                                     // the glyphs of the entities (user, 19 Nov 2026: "add icons to the point, line, volume")
  point: '<svg viewBox="0 0 40 28" width="34" height="24"><polygon points="4,20 24,24 36,10 16,6" fill="#e6e9ee" stroke="#8a96a3"/><circle cx="20" cy="15" r="4" fill="currentColor"/></svg>',
  line: '<svg viewBox="0 0 40 28" width="34" height="24"><polygon points="4,20 24,24 36,10 16,6" fill="#e6e9ee" stroke="#8a96a3"/><line x1="4" y1="20" x2="24" y2="24" stroke="currentColor" stroke-width="3.5"/></svg>',
  surface: '<svg viewBox="0 0 40 28" width="34" height="24"><polygon points="4,20 24,24 36,10 16,6" fill="currentColor" fill-opacity="0.55" stroke="currentColor" stroke-width="1.5"/></svg>',
  volume: '<svg viewBox="0 0 40 28" width="34" height="24"><polygon points="6,12 22,16 22,26 6,22" fill="currentColor" fill-opacity="0.35" stroke="currentColor"/><polygon points="22,16 34,8 34,18 22,26" fill="currentColor" fill-opacity="0.55" stroke="currentColor"/><polygon points="6,12 18,4 34,8 22,16" fill="currentColor" fill-opacity="0.2" stroke="currentColor"/></svg>'};
let CUR_SUB = "geometry";
const GROUPS = {concrete: "concrete model", mesh: "mesh", geometry: "kinematics", support: "supports", load: "loads"};
const SUBGROUPS = {material: ["concrete"], mesh: ["mesh"], bc: ["support", "load"], analysis: ["concrete", "geometry"]};
const BCT = [
  {k: "linear", unit: "E, &nu; [MPa]", g: "concrete", label: "linear elastic", law: "linear", sk: () => SK.law("linear"),
   what: "The concrete linear elastic (<i>E</i>, &nu;), the textile smeared into the plate; one solve.",
   how: "One linear system; the imposed load is scaled to first cracking, the load at which the largest principal stress reaches <i>f<sub>ct</sub></i> (<i>F<sub>cr</sub></i>). No cracks, no rovings as bars, no contact opening.",
   use: "Stiffness, the first crack, a quick check of the boundary conditions (seconds)."},
  {k: "c2", unit: "f<sub>t</sub>, f<sub>c</sub> [MPa], G<sub>F</sub> [N/mm]", g: "concrete", label: "Cementitious2", law: "c2", sk: () => SK.law("c2"),
   what: "ATENA's fracture-plastic concrete: smeared cracks and crushing, with the textile as embedded rovings.",
   how: "Tension: Rankine with exponential Hordijk softening, the fracture energy <i>G<sub>F</sub></i> spread over the crack band of the element (its size), fixed crack directions. Compression: hardening to <i>f<sub>c</sub></i> and softening; cracked concrete loses compressive capacity. The rovings are truss pieces tied to their host tetrahedra, tension only, they break at <i>f<sub>ru</sub></i>. The constants are fitted at the bands of this mesh so that it matches M7. Implicit steps with secant iterations.",
   use: "The modules and assemblies (the WB1.0 quarter in about 15 min)."},
  {k: "m7", unit: "f<sub>t</sub>, f<sub>c</sub> [MPa], G<sub>F</sub> [N/mm]", g: "concrete", label: "M7 microplane", law: "m7", sk: () => SK.law("m7"),
   what: "The microplane model M7 (Caner and Ba&#382;ant), with the same embedded rovings.",
   how: "The strain is projected on 37 microplanes; each plane carries normal, volumetric, deviatoric and shear boundaries, and the stress is their virtual-work sum. Cracking and crushing come out of the planes, there is no fixed crack. The constants (<i>k</i><sub>1</sub>, <i>c</i><sub>17</sub>, <i>h</i><sub>0</sub>) are fitted per element band to the same <i>f<sub>t</sub></i>, <i>G<sub>F</sub></i>, <i>f<sub>c</sub></i>. Secant iterations only.",
   use: "The coupon calibration and a second opinion on Cementitious2; slower.", warn: "More iterations per step than Cementitious2."},
  {k: "le40", unit: "l<sub>e</sub> = 40 [mm]", g: "mesh", label: "coarse, 40 mm", le: 40, sk: () => SK.mesh(40),
   what: "Element size <i>l<sub>e</sub></i> = 40 mm: one quadratic tetrahedron through the 15 mm plate, flat elements.",
   how: "TET10 elements (10 nodes, quadratic displacement, linear strain), 4 Gauss points each; the mesh refines itself around the bolt holes. Bending through the plate is carried by the linear strain of one element; the cracking through the depth is sampled at its 4 points. The skin stresses come from a patch fit of the strains and the law at the node (smooth).",
   use: "The assemblies (the WB1.0 quarter: 22,610 elements, about 15 min)."},
  {k: "le22", unit: "l<sub>e</sub> = 22.5 [mm]", g: "mesh", label: "module, 22.5 mm", le: 22.5, sk: () => SK.mesh(22.5),
   what: "<i>l<sub>e</sub></i> = 22.5 mm, the size of the module and coupon runs: still one element through the 15 mm plate.",
   how: "As the coarse mesh with elements closer to regular; about three times the elements of 40 mm on the same surface.",
   use: "Single modules and the coupons (the calibration was made at this size)."},
  {k: "le7", unit: "l<sub>e</sub> = 7.5 [mm]", g: "mesh", label: "fine, 7.5 mm", le: 7.5, sk: () => SK.mesh(7.5),
   what: "<i>l<sub>e</sub></i> = 7.5 mm: two elements through the 15 mm plate.",
   how: "The crack front can stop inside the depth, the bending stresses are resolved by two linear-strain layers. Many more elements: about (40/<i>l<sub>e</sub></i>)<sup>2</sup> times the coarse mesh per layer through the depth, here two layers, about 57 times.",
   use: "A convergence check on a single module.", warn: "Too large for assemblies."},
  {k: "small", unit: "&epsilon; small, linear", g: "geometry", label: "small displacements", gnl: false, sk: () => SK.gnl(false),
   what: "Geometrically linear: strains and equilibrium on the undeformed shape.",
   how: "The small-strain tensor of the displacements; the loads and supports keep their points and directions. Fast and robust; a rotation shows up as a strain, and a chain of cracked sections has no straightening stiffness from the tension.",
   use: "The assemblies (user, 19 Nov 2026: no geometric nonlinearity on the assembly), most modules."},
  {k: "large", unit: "Green-Lagrange", g: "geometry", label: "large displacements", gnl: true, sk: () => SK.gnl(true),
   what: "Geometrically nonlinear (Total Lagrangian): strains and equilibrium on the deformed shape.",
   how: "Green-Lagrange strain and second Piola-Kirchhoff stress with the initial-stress matrix; the rovings pull along their current chords; supports and loads act on the moving points in their global directions; the interface normals stay undeformed unless asked. A rigid rotation strains nothing, and a tension stiffens the bending out of its line.",
   use: "Slender parts and large rotations; the tension coupons (the pull keeps the cracked coupon straight).", warn: "Slower (the WB1.0 quarter: 26 instead of 15 min)."},
  {k: "fixed", unit: "u = 0 [mm]", g: "support", ents: ["point", "line", "surface"], label: "encastre", dirs: ["x", "y", "z"], pickdirs: true, sk: () => SK.facet(bcDirs()),
   what: "Every node of the selected facets, edges or lines held in the ticked directions; with x, y and z all held, <i>u</i> = 0: an encastre.",
   how: "Each held node loses its three degrees of freedom (rows of the constraint matrix). On a facet, or on a line with a band, two or more rows of held nodes also stop the facet from turning: a clamp.",
   use: "A support cast in or bolted to a stiff frame; one corner point to hold a rigid-body motion."},
  {k: "roller", unit: "u<sub>i</sub> = 0 [mm]", g: "support", ents: ["point", "line", "surface"], label: "roller", dirs: ["z"], pickdirs: true, sk: () => SK.edge(bcDirs()),
   what: "Every node held in the ticked directions only (z: <i>u<sub>z</sub></i> = 0), free to slide in the others.",
   how: "One row per node. On a single line the facet turns about it; on a facet, or a line with a band (a strip), the rows of nodes still hold the facet against turning, a clamp in rotation.",
   use: "A line bearing on a level support, a roller.", warn: "On a sloped facet the reaction stays vertical; tick <b>hinged plate</b> for a plate normal to the facet."},
  {k: "normal", unit: "u<sub>n</sub> = 0 [mm]", g: "support", ents: ["point", "line", "surface"], label: "held along n", dirs: ["n"], sk: () => SK.facet(["n"]),
   what: "Every node held along the outward normal <i>n</i> of its facet (<i>u</i>&middot;<i>n</i> = 0), free along the facet.",
   how: "One row per node, in the direction of the facet normal. It holds both ways: the facet can neither press in nor lift off.",
   use: "A frictionless plate that is glued on, or a symmetry plane (with x or y as the normal): the part beyond it is the mirror image and the force is multiplied by the symmetry factor."},
  {k: "hinge", unit: "u<sub>n</sub> &ge; 0, &theta; free", g: "support", ents: ["line"], label: "hinged plate", dirs: ["n"], hinge: true, sk: () => SK.hinge(),
   what: "The rig of the WB1.0 tests: the strip of a support line rests on one rigid plate welded on a cylinder along the line. For lines: select the facets and add a line in <b>Line on a facet</b>.",
   how: "The plate turns about the line, its only freedom &theta;. Each strip node P (band 50 mm) presses on it along the facet's outward normal <i>n</i> by a one-sided spring: overlap <i>p</i> = <i>u<sub>P</sub></i>&middot;<i>n</i> &minus; &theta; <i>n</i>&middot;(<i>t</i> &times; (P &minus; p<sub>0</sub>)), force &kappa; <i>A<sub>P</sub> p</i> while <i>p</i> &gt; 0, none when the facet lifts off. Nothing along the plate: the facet slides freely. &kappa; = K<sub>nn</sub> of the interface; the lines on one axis share one plate.",
   use: "A simply supported slab or assembly on bearing plates; no clamping moment, no spurious cracks at the support.", warn: "Nonlinear runs only (fesolver.nlrun.hinge_plates); a linear run holds the strip along n."},
  {k: "disp", unit: "u [mm]", g: "load", ltype: "displacement", ents: ["point", "line", "surface"], label: "imposed u", sk: () => SK.disp(),
   what: "Every loaded node moved by <i>u</i> in the chosen directions (x, y, z or n), free in the others; the force is the reaction of those nodes.",
   how: "The nodes are prescribed (their rows carry the value of the step). They are held to <i>u</i> both ways: where the structure would sag more they are pulled back up.",
   use: "Displacement control that can follow softening past the peak; a press head glued on.", warn: "A pull the rig cannot apply shows up as a stiffer response; tick <b>push only</b> for a beam that only pushes."},
  {k: "push", unit: "u<sub>z</sub> [mm], pushes only", g: "load", ltype: "displacement", ents: ["surface"], label: "push only", sk: () => SK.push(),
   what: "A rigid beam moved by <i>u</i> along z on the loaded facets, as the cylinders of the WB1.0 rig under displacement control.",
   how: "The beam is one node, lowered onto the assembly as it hangs under its weight and the pretension until it touches the highest loaded node. Each node P pushes with &kappa; <i>A<sub>P</sub> p</i>, <i>p</i> = <i>u<sub>P,z</sub></i> &minus; <i>u<sub>B,z</sub></i> &minus; <i>g</i><sub>0</sub> &gt; 0, and is free once it sags below the beam: the load moves to the parts still in contact. The force is the reaction of the beam.",
   use: "A load beam or a press platen that can lose contact.", warn: "Nonlinear runs only (fesolver.nlrun.contact_load)."},
  {k: "sw", unit: "&rho; g [kN/m&sup3;]", g: "load", ents: ["volume"], label: "self-weight", sk: () => SK.area("plan_load"),
   what: "The weight of the concrete, &rho; g on every element (a body force, the volume), switched on or off for the case.",
   how: "&rho; g times the volume of each element spread to its nodes; a permanent action applied in full from the first increment, not ramped with the steps.",
   use: "Every case of a real structure; off for a comparison with a test zeroed under its own weight."},
  {k: "plan", unit: "q [kN/m&sup2;]", g: "load", ltype: "plan_load", ents: ["surface"], label: "plan load q", sk: () => SK.area("plan_load"),
   what: "A load per plan area, q [kN/m&sup2;], vertical on the selected facets whatever their slope.",
   how: "Each facet gets q times its plan projection, spread over its nodes by the facet's shape functions; ramped with the steps in a nonlinear run (force control).",
   use: "Floor loads of the Eurocode (live load, finishes) on a slab of modules.", warn: "Force control cannot follow softening past the peak: use an imposed displacement for that."},
  {k: "pres", unit: "p [MPa]", g: "load", ltype: "pressure", ents: ["surface"], label: "pressure p", sk: () => SK.area("pressure"),
   what: "A pressure p [MPa] normal to each selected facet, pushing into it.",
   how: "The traction &minus;p<i>n</i> on the facet, integrated over its triangles to the nodes; it keeps the undeformed normal.",
   use: "Wind, water, a uniform contact pressure."},
  {k: "trac", unit: "p<sub>x,y,z</sub> [MPa]", g: "load", ltype: "traction", ents: ["surface"], label: "traction", sk: () => SK.area("traction"),
   what: "A stress vector <i>p</i> = (p<sub>x</sub>, p<sub>y</sub>, p<sub>z</sub>) [MPa] on the selected facets, in a fixed direction.",
   how: "The vector integrated over the facet triangles to the nodes, the same direction on every facet.",
   use: "A shear or an inclined surface load."},
  {k: "edge", unit: "q<sub>x,y,z</sub> [N/mm]", g: "load", ltype: "edge_load", ents: ["line"], label: "edge load q", sk: () => SK.area("edge_load"),
   what: "A line load <i>q</i> = (q<sub>x</sub>, q<sub>y</sub>, q<sub>z</sub>) [N/mm] along the selected edges.",
   how: "The vector per length integrated along the edge segments to their nodes.",
   use: "A wall or a beam bearing on an edge."}];
const bcIcon = (svg, full) => { svg = svg.replace(/<text[\s\S]*?<\/text>/g, ""); return full ? svg : svg.replace('viewBox="0 0 300 140"', 'viewBox="20 0 260 92"'); };   // the drawing alone, the captions are in the card
function bcKindOf(s) { const d = s.directions || []; if (s.hinge) return "hinge"; if (s.symmetry) return "normal";      // a symmetry plane is held along its normal
  if (["x", "y", "z"].every(q => d.includes(q))) return "fixed";            // held in x, y, z: u = 0 (on an edge the solid still turns about it); the check sat in the comment above until 28 Nov 2026
  return d.length === 1 && d[0] === "n" ? "normal" : d.length ? "roller" : null; }
function bcDirs() { return ["x", "y", "z", "n"].filter(d => $("sd" + d) && $("sd" + d).checked); }
function bcCounts() { const c = {}; for (const s of C.supports || []) { const k = bcKindOf(s); if (k) c[k] = (c[k] || 0) + 1; }
  const LK = {plan_load: "plan", pressure: "pres", traction: "trac", edge_load: "edge"}; if ($("selfw") && $("selfw").checked) c.sw = 1;
  for (const L of C.loads || []) { const k = L.type === "displacement" ? (L.unilateral ? "push" : "disp") : LK[L.type]; if (k) c[k] = (c[k] || 0) + 1; } return c; }
function bcActive(t) { return t.g === "concrete" ? $("law").value === t.law : t.g === "mesh" ? Math.abs(+$("le").value - t.le) < 1e-6 : t.g === "geometry" ? $("gnl").checked === t.gnl : false; }
function bcPalette() { const n = bcCounts();                            // supports and loads in their own windows (user, 19 Nov 2026), the others in one
  const boxOf = g => CUR_SUB === "bc" ? (g === "support" ? "bcpal_sup" : "bcpal_load") : "bcpal", html = {};
  for (const g of SUBGROUPS[CUR_SUB] || []) { const id = boxOf(g); let h = CUR_SUB === "bc" ? "" : `<div class="gh">${GROUPS[g]}</div>`;
    const items = BCT.filter(t => t.g === g), sel = items.findIndex(q => q.k === BCMODE.k);
    items.forEach((t, i) => { const on = BCMODE.k === t.k || bcActive(t);
      h += `<div class="ic${on ? " on" : ""}" data-k="${t.k}" title="${t.label}: click to use it and read how it works">${n[t.k] ? `<span class="n">${n[t.k]}</span>` : ""}${bcIcon(t.sk(), ["concrete", "mesh", "geometry"].includes(t.g))}${t.label}${t.unit ? `<span class="u">${t.unit}</span>` : ""}</div>`;
      if (sel >= 0 && i === items.length - 1) { const q = items[sel];           // the card once, after the icons of the group
        const pre = q.pickdirs ? "sd" : q.k === "disp" ? "sld" : null;
        const ents = q.ents ? `<p class="pdirs ents"><b>on</b> ${["point", "line", "surface", "volume"].filter(e => q.ents.includes(e)).map(e => `<button class="ent${BCMODE.ent === e ? " on" : ""}" data-e="${e}" title="${e}">${ENTSVG[e]}${e}</button>`).join("")}</p>
          <p class="note" style="margin:2px 0">${{point: "click a facet: the node nearest the point (corners and edges snap)", line: "click edges, or draw a line on a facet (Line on a facet)", surface: "click facets", volume: "every element of the model"}[BCMODE.ent] || ""}</p>` : "";
        const boxes = pre ? `<p class="pdirs"><b>${q.g === "load" ? "imposed in" : "holds"}</b> ${["x", "y", "z", "n"].map(d => `<label><input type="checkbox" class="pdir" data-p="${pre}" data-d="${d}"${$(pre + d) && $(pre + d).checked ? " checked" : ""}> ${d}</label>`).join(" ")}</p>`
          : q.k === "normal" || q.k === "hinge" ? `<p class="pdirs"><b>holds</b> n (the facet normal)</p>` : q.k === "push" ? `<p class="pdirs"><b>pushes in</b> z</p>` : "";
        const val = q.g === "load" && q.k !== "sw" ? `<p class="pdirs"><b>value</b> ${q.unit} <span class="note">&middot; set in Selection &rarr; load</span></p>` : q.unit && q.g === "support" ? `<p class="pdirs"><b>condition</b> ${q.unit}</p>` : "";
        h += `<div class="det"><h3>${q.label}</h3>${ents}${boxes}${val}${q.sk()}<p>${q.what}</p><p class="how"><b>In the solver.</b> ${q.how}</p><p class="use"><b>Use it for.</b> ${q.use}</p>${q.warn ? `<p class="warn">${q.warn}</p>` : ""}</div>`; } });
    html[id] = (html[id] || "") + h; }
  for (const id of ["bcpal", "bcpal_sup", "bcpal_load"]) { const box = $(id); if (!box) continue; box.innerHTML = html[id] || "";
    box.querySelectorAll(".ic").forEach(el => el.onclick = () => bcPick(el.dataset.k));
    box.querySelectorAll(".pdir").forEach(el => el.onchange = () => { const pre = el.dataset.p || "sd"; $(pre + el.dataset.d).checked = el.checked;
      if (pre === "sd" && !bcDirs().length) $("sdz").checked = true; bcPalette(); });   // the boxes of the selection
    box.querySelectorAll(".ent").forEach(el => el.onclick = () => { BCMODE.ent = el.dataset.e; setAddKind(addKind()); bcPalette(); }); }
  if ($("paltitle")) $("paltitle").textContent = {material: "Concrete model", mesh: "Mesh", analysis: "Model and kinematics"}[CUR_SUB] || ""; }
function bcSet(id, v) { const e = $(id); if (e.type === "checkbox") e.checked = v; else e.value = v; e.dispatchEvent(new Event("change", {bubbles: true})); e.dispatchEvent(new Event("input", {bubbles: true})); }
function bcPick(k) { const t = BCT.find(q => q.k === k); if (!t) return;
  if (BCMODE.k === k) { BCMODE.k = null; BCMODE.hinge = BCMODE.push = false; BCMODE.ent = null; setAddKind(addKind()); bcPalette(); return; }   // a second click closes the card
  BCMODE.k = k; BCMODE.hinge = !!t.hinge; BCMODE.push = k === "push";
  if (t.ents) BCMODE.ent = t.ents.includes(BCMODE.ent) ? BCMODE.ent : t.ents.includes("surface") ? "surface" : t.ents[0];
  if (t.g === "concrete") bcSet("law", t.law);
  else if (t.g === "mesh") bcSet("le", t.le);
  else if (t.g === "geometry") bcSet("gnl", t.gnl);
  else if (t.g === "support") { if (CUR_SUB !== "bc") showSub("bc"); for (const d of ["x", "y", "z", "n"]) $("sd" + d).checked = t.dirs.includes(d); setAddKind("support"); }      // then the boxes of its card
  else if (k === "sw") { if (CUR_SUB !== "bc") showSub("bc"); $("selfw").checked = !$("selfw").checked; $("selfw").dispatchEvent(new Event("change")); }      // the volume load: a switch
  else { if (CUR_SUB !== "bc") showSub("bc"); setAddKind("load"); if ($("sltype").value !== t.ltype) { $("sltype").value = t.ltype; $("sltype").dispatchEvent(new Event("change")); }
    if (k === "push") for (const d of ["x", "y", "z", "n"]) if ($("sld" + d)) $("sld" + d).checked = d === "z"; }
  bcPalette(); }
const LOADKINDS = {plan_load: "plan load q [kN/m²]", pressure: "pressure p [MPa]", traction: "traction p [MPa]", edge_load: "edge load q [N/mm]", displacement: "imposed displacement u [mm]"};
const ALLKINDS = Object.keys(LOADKINDS), FACETKINDS = ["plan_load", "pressure", "traction", "displacement"], EDGEKINDS = ["edge_load", "displacement"];
const takesFacets = L => L.facets !== undefined, takesEdges = L => L.edges !== undefined, takesLines = L => L.type === "displacement" || L.type === "edge_load";
const loadDir = (L, n) => L.type === "plan_load" ? [0, 0, -1] : L.type === "pressure" ? n.map(v => -v) : L.type === "displacement" ? (L.u || [0, 0, -1]) : L.type === "edge_load" ? (L.q || [0, 0, -1]) : (L.p || [0, 0, -1]);
function loadInputsHTML(pre, kinds, L) {                         // type select and the value inputs of a load group (L: an existing group to show, or null)
  const t = L ? L.type : kinds[0];
  const sc = L && L.type === "plan_load" ? L.q * 1000 : L && L.type === "pressure" ? L.p : 5;
  const vec = L ? (L.type === "traction" ? L.p : L.type === "edge_load" ? L.q : L.type === "displacement" ? L.u : null) : null;
  const v = vec || (t === "edge_load" ? [0, 0, -10] : t === "displacement" ? [0, 0, -1] : [0, 0, -0.01]);
  const dirs = L && L.directions ? L.directions : ["z"];
  return `<select id="${pre}type">${kinds.map(k => `<option value="${k}"${k === t ? " selected" : ""}>${LOADKINDS[k]}</option>`).join("")}</select>` +
    `<input id="${pre}q" type="number" step="0.1" value="${sc}">` +
    `<span id="${pre}vec"><input id="${pre}vx" type="number" step="0.01" value="${v[0]}"><input id="${pre}vy" type="number" step="0.01" value="${v[1]}"><input id="${pre}vz" type="number" step="0.01" value="${v[2]}"></span>` +
    `<span id="${pre}dsp"><span class="note">impose</span> ${["x", "y", "z", "n"].map(d => `<label><input type="checkbox" id="${pre}d${d}"${dirs.includes(d) ? " checked" : ""}> ${d}</label>`).join("")}` +
    `<label><input type="checkbox" id="${pre}fct"${!L || (L.scale || "f_ct") === "f_ct" ? " checked" : ""}> stop at &sigma;<sub>1,max</sub> = f<sub>ct</sub></label></span>`;
}
function loadInputsShow(pre) { const t = $(pre + "type").value, scalar = t === "plan_load" || t === "pressure";
  $(pre + "q").style.display = scalar ? "" : "none"; $(pre + "vec").style.display = scalar ? "none" : ""; $(pre + "dsp").style.display = t === "displacement" ? "" : "none"; }
const VEC_DEFAULT = {traction: [0, 0, -0.01], edge_load: [0, 0, -10], displacement: [0, 0, -1]};
function wireLoadInputs(pre, onchange) { $(pre + "type").onchange = () => { const t = $(pre + "type").value, v = VEC_DEFAULT[t];        // a new type starts from its own magnitude
    if (v) { $(pre + "vx").value = v[0]; $(pre + "vy").value = v[1]; $(pre + "vz").value = v[2]; } loadInputsShow(pre); if (onchange) onchange(); };
  [pre + "q", pre + "vx", pre + "vy", pre + "vz", pre + "dx", pre + "dy", pre + "dz", pre + "dn", pre + "fct"].forEach(id => { if ($(id) && onchange) $(id).onchange = onchange; }); loadInputsShow(pre); }
function readLoad(pre) {                                         // a new load group from the inputs (no facets or edges yet)
  const t = $(pre + "type").value, vec = [+$(pre + "vx").value, +$(pre + "vy").value, +$(pre + "vz").value], L = {type: t};
  if (t === "plan_load") { L.q = +$(pre + "q").value / 1000; L.facets = []; }
  else if (t === "pressure") { L.p = +$(pre + "q").value; L.facets = []; }
  else if (t === "traction") { L.p = vec; L.facets = []; }
  else if (t === "edge_load") { L.q = vec; L.edges = []; }
  else { L.u = vec; L.directions = ["x", "y", "z", "n"].filter(d => $(pre + "d" + d).checked); if (!L.directions.length) L.directions = ["z"]; L.scale = $(pre + "fct").checked ? "f_ct" : "none"; L.facets = []; L.edges = [];
    if (pre === "sl" && BCMODE.push) L.unilateral = true; }                 // the palette's "push only"
  return L;
}
const vecText = v => "(" + v.map(x => fmt(x)).join(", ") + ")";
function loadText(L) { return L.type === "plan_load" ? `q = ${fmt(L.q * 1000)} kN/m&sup2;` : L.type === "pressure" ? `p = ${fmt(L.p)} MPa` : L.type === "traction" ? `p = ${vecText(L.p)} MPa` :
  L.type === "edge_load" ? `q = ${vecText(L.q)} N/mm` : L.type === "displacement" ? `u = ${vecText(L.u)} mm in ${(L.directions || ["z"]).join(", ")}${(L.scale || "f_ct") === "f_ct" ? ", stop at f<sub>ct</sub>" : ""}${L.unilateral ? ", push only" : ""}` : "&rho; g"; }
function loadOn(L) { const p = []; if (L.facets) p.push(`${L.facets.length} facet${L.facets.length === 1 ? "" : "s"}`); if (L.edges) p.push(`${L.edges.length} edge${L.edges.length === 1 ? "" : "s"}`); if (L.lines && L.lines.length) p.push(`${L.lines.length} line${L.lines.length === 1 ? "" : "s"}`); if (L.points && L.points.length) p.push(`${L.points.length} point${L.points.length === 1 ? "" : "s"}`); return L.type === "pretension" ? "every bolt" : p.join(", "); }
const groupOptions = (acceptor, chosen) => C.loads.map((L, k) => acceptor(L) ? `<option value="${k}"${k === chosen ? " selected" : ""}>group ${k}: ${L.type.replace("_", " ")}, ${loadText(L).replace(/<[^>]+>/g, "")} (${loadOn(L)})</option>` : "").join("");

// ---- projection and drawing ----------------------------------------------------------------
function projector(az, el) { const ca = Math.cos(az), sa = Math.sin(az), ce = Math.cos(el), se = Math.sin(el);
  return {proj: p => { const x = ca * p[0] - sa * p[1], y = sa * p[0] + ca * p[1], z = p[2]; return [x, ce * z + se * y, ce * y - se * z]; }, viewDir: [ce * sa, ce * ca, -se]}; }
// painter's order of the assembly explorer: a face is drawn after every face it hides; overlapping projections
// are compared by the depth of their planes at a common point, sorted topologically, farthest first
const inside2 = (pt, Q) => { let c = false;
  for (let i = 0, j = Q.length - 1; i < Q.length; j = i++) { const xi = Q[i][0], yi = Q[i][1], xj = Q[j][0], yj = Q[j][1];
    if (((yi > pt[1]) !== (yj > pt[1])) && (pt[0] < (xj - xi) * (pt[1] - yi) / (yj - yi) + xi)) c = !c; }
  return c; };
const segCross = (p1, p2, p3, p4) => { const d = (p2[0]-p1[0])*(p4[1]-p3[1]) - (p2[1]-p1[1])*(p4[0]-p3[0]); if (Math.abs(d) < 1e-12) return null;
  const t = ((p3[0]-p1[0])*(p4[1]-p3[1]) - (p3[1]-p1[1])*(p4[0]-p3[0])) / d, u = ((p3[0]-p1[0])*(p2[1]-p1[1]) - (p3[1]-p1[1])*(p2[0]-p1[0])) / d;
  if (t <= 1e-9 || t >= 1 - 1e-9 || u <= 1e-9 || u >= 1 - 1e-9) return null; return [p1[0] + t * (p2[0]-p1[0]), p1[1] + t * (p2[1]-p1[1])]; };
function overlapPoint(A, B) { const pts = [];
  for (const p of A) if (inside2(p, B)) pts.push(p); for (const p of B) if (inside2(p, A)) pts.push(p);
  for (let i = 0; i < A.length; i++) for (let j = 0; j < B.length; j++) { const x = segCross(A[i], A[(i + 1) % A.length], B[j], B[(j + 1) % B.length]); if (x) pts.push(x); }
  if (pts.length < 3) return null; const c = [pts.reduce((t, p) => t + p[0], 0) / pts.length, pts.reduce((t, p) => t + p[1], 0) / pts.length];
  return inside2(c, A) && inside2(c, B) ? c : null; }
function depthAt(P, pt) { const p0 = P[0]; let best = null, bestA = 0;
  for (let i = 1; i < P.length; i++) for (let j = i + 1; j < P.length; j++) { const a = Math.abs((P[i][0]-p0[0])*(P[j][1]-p0[1]) - (P[i][1]-p0[1])*(P[j][0]-p0[0])); if (a > bestA) { bestA = a; best = [i, j]; } }
  if (!best || bestA < 1e-9) return null; const [i, j] = best, u = [P[i][0]-p0[0], P[i][1]-p0[1], P[i][2]-p0[2]], v = [P[j][0]-p0[0], P[j][1]-p0[1], P[j][2]-p0[2]];
  const det = u[0]*v[1] - u[1]*v[0], dx = pt[0]-p0[0], dy = pt[1]-p0[1]; const s_ = (dx*v[1] - dy*v[0]) / det, t = (u[0]*dy - u[1]*dx) / det; return p0[2] + s_*u[2] + t*v[2]; }
function paintOrder(items) { const n = items.length, after = Array.from({length: n}, () => []), indeg = new Array(n).fill(0);
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) { const a = items[i].bb, b = items[j].bb; if (a[1] < b[0] || b[1] < a[0] || a[3] < b[2] || b[3] < a[2]) continue;
    const pt = overlapPoint(items[i].Q, items[j].Q); if (!pt) continue; const di = depthAt(items[i].Q, pt), dj = depthAt(items[j].Q, pt); if (di === null || dj === null) continue;
    if (di > dj + 1e-6) { after[i].push(j); indeg[j]++; } else if (dj > di + 1e-6) { after[j].push(i); indeg[i]++; } }
  const order = [], left = new Set(items.map((_, i) => i));
  while (left.size) { let pick = -1, best = -Infinity;
    for (const i of left) if (indeg[i] === 0 && items[i].depth > best) { best = items[i].depth; pick = i; }
    if (pick < 0) for (const i of left) if (items[i].depth > best) { best = items[i].depth; pick = i; }
    left.delete(pick); order.push(items[pick]); for (const j of after[pick]) indeg[j]--; }
  return order; }
function applyViewBox(svg) { const [bx, by, bw, bh] = view.box, cx = bx + bw / 2 + view.pan[0], cy = by + bh / 2 + view.pan[1], w = bw / view.zoom, h = bh / view.zoom;
  svg.setAttribute("viewBox", `${cx - w / 2} ${cy - h / 2} ${w} ${h}`); }
function draw() {
  const svg = $("v3s"), {proj, viewDir} = projector(view.az * Math.PI / 180, view.el * Math.PI / 180);
  const light = [0.3, -0.5, 0.8], ll = Math.hypot(...light), a = 0.07 * diag;
  const items = [], edges = [], pts = [];
  const pt = q => q[0].toFixed(2) + "," + (-q[1]).toFixed(2);
  const arrow = (c, d, dashed) => { const dl = Math.hypot(...d) || 1; d = d.map(v => v / dl); const c1 = proj(c), c0 = proj(c.map((v, q) => v - a * d[q]));
    return `<line x1="${c0[0]}" y1="${-c0[1]}" x2="${c1[0]}" y2="${-c1[1]}" stroke="#cc071e" stroke-width="2"${dashed ? ' stroke-dasharray="6 3"' : ""} vector-effect="non-scaling-stroke" marker-end="url(#arrow)" pointer-events="none"/>`; };
  for (const s of G.solids) {
    const P = s.X.map(proj); P.forEach(q => pts.push(q));
    s.faces.forEach((f, fi) => {
      const n = s.normals[fi]; if (dot(n, viewDir) >= 0) return;
      const Q = f.map(i => P[i]), depth = Q.reduce((t, q) => t + q[2], 0) / Q.length;
      const xs = Q.map(q => q[0]), ys = Q.map(q => q[1]);
      items.push({m: s.index, fi, Q, depth, bb: [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)], sh: 0.5 + 0.5 * Math.abs(dot(n, light) / ll), n, c: s.centroids[fi]});
      for (let k = 0; k < f.length; k++) { const i = f[k], j = f[(k + 1) % f.length]; edges.push(i < j ? {m: s.index, a: i, b: j, p: P[i], q: P[j]} : {m: s.index, a: j, b: i, p: P[j], q: P[i]}); }
    });
  }
  const ordered = paintOrder(items);
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const q of pts) { if (q[0] < x0) x0 = q[0]; if (q[0] > x1) x1 = q[0]; if (q[1] < y0) y0 = q[1]; if (q[1] > y1) y1 = q[1]; }
  const mg = 0.06 * Math.max(x1 - x0, y1 - y0); view.box = [x0 - mg, -(y1 + mg), x1 - x0 + 2 * mg, y1 - y0 + 2 * mg]; applyViewBox(svg);
  let s = DEFS, arrows = "";
  const showMesh = MESH && !MESH.stale && $("showmesh").checked, PM = showMesh ? MESH.nodes.map(proj) : null;
  const QF = MESH && MESH.quality, showQ = showMesh && $("showq").checked && QF && !QF.error && MESH.qByFacet;
  for (const it of ordered) {
    const sup = supportAt(it.m, it.fi) >= 0, lds = loadsOnFacet(it.m, it.fi);
    const g = Math.round(235 - 60 * (1 - it.sh));
    const fill = lds.length ? `rgb(${Math.min(255, g + 20)},${Math.round(g * 0.72)},${Math.round(g * 0.7)})` : `rgb(${g},${g - 2},${g - 6})`;
    s += `<polygon class="f" data-m="${it.m}" data-f="${it.fi}" points="${it.Q.map(pt).join(" ")}" fill="${fill}" stroke="#000" stroke-width="1.1" vector-effect="non-scaling-stroke" stroke-linejoin="round"/>`;
    if (showQ) { const fs = MESH.qByFacet.get(it.m + "|" + it.fi); if (fs) for (const k of fs)                  // the faces coloured by the quality of their element
      s += `<polygon points="${QF.faces[k].map(i => pt(PM[i])).join(" ")}" fill="${qColor(QF.face_q[k], it.sh)}" stroke="none" pointer-events="none"/>`; }
    if (showMesh) { const es = MESH.byFacet.get(it.m + "|" + it.fi); if (es) { let d = "";                    // the facet's element edges, painted with the facet
      for (const k of es) { const [a, b] = MESH.edges[k]; d += `M${pt(PM[a])}L${pt(PM[b])}`; }
      s += `<path d="${d}" fill="none" stroke="#555" stroke-width="0.5" vector-effect="non-scaling-stroke" pointer-events="none"/>`; } }
    if (sup) s += `<polygon points="${it.Q.map(pt).join(" ")}" fill="url(#hatch)" fill-opacity="0.85" stroke="#00549f" stroke-width="1.2" vector-effect="non-scaling-stroke" pointer-events="none"/>`;
    if (sel.faces.has(it.m + "|" + it.fi)) s += `<polygon points="${it.Q.map(pt).join(" ")}" fill="#00549f" fill-opacity="0.12" stroke="#00549f" stroke-width="3" stroke-dasharray="7 4" vector-effect="non-scaling-stroke" pointer-events="none"/>`;
    for (const k of lds) { const L = C.loads[k]; arrows += arrow(it.c, loadDir(L, it.n), L.type === "displacement"); }
  }
  const vis = new Set(items.map(it => it.m + "|" + it.fi)), seen = new Set();
  for (const s_ of G.solids) s_.faces.forEach((f, fi) => { if (!vis.has(s_.index + "|" + fi)) return; for (let k = 0; k < f.length; k++) { const i = f[k], j = f[(k + 1) % f.length]; seen.add(s_.index + "|" + Math.min(i, j) + "|" + Math.max(i, j)); } });
  const done = new Set();
  for (const e of edges) { const key = e.m + "|" + e.a + "|" + e.b; if (done.has(key) || !seen.has(key)) continue; done.add(key);
    const lds = loadsOnEdge(e.m, e.a, e.b), sup = edgeSupportAt(e.m, e.a, e.b) >= 0;
    if (lds.length) { s += `<line x1="${e.p[0]}" y1="${-e.p[1]}" x2="${e.q[0]}" y2="${-e.q[1]}" stroke="#cc071e" stroke-width="3.5" vector-effect="non-scaling-stroke" pointer-events="none"/>`;
      const sol = G.solids.find(x => x.index === e.m), A = sol.X[e.a], B = sol.X[e.b];
      for (const k of lds) { const L = C.loads[k]; for (const f of [0.25, 0.5, 0.75]) arrows += arrow(A.map((v, i) => v + f * (B[i] - v)), loadDir(L, [0, 0, 1]), L.type === "displacement"); } }
    if (sup) s += `<line x1="${e.p[0]}" y1="${-e.p[1]}" x2="${e.q[0]}" y2="${-e.q[1]}" stroke="#00549f" stroke-width="4" vector-effect="non-scaling-stroke" pointer-events="none"/>`;
    if (sel.edges.has(key)) s += `<line x1="${e.p[0]}" y1="${-e.p[1]}" x2="${e.q[0]}" y2="${-e.q[1]}" stroke="#00549f" stroke-width="5" stroke-dasharray="7 4" vector-effect="non-scaling-stroke" pointer-events="none"/>`;
    s += `<path class="hit" data-m="${e.m}" data-a="${e.a}" data-b="${e.b}" d="M${e.p[0]},${-e.p[1]}L${e.q[0]},${-e.q[1]}" vector-effect="non-scaling-stroke"/>`;
  }
  const seg = (a, b, col, w) => { const p = proj(a), q = proj(b); return `<line x1="${p[0]}" y1="${-p[1]}" x2="${q[0]}" y2="${-q[1]}" stroke="${col}" stroke-width="${w}" stroke-linecap="round" vector-effect="non-scaling-stroke" pointer-events="none"/>`; };
  for (const L of C.loads) for (const [, , q] of L.points || []) { const c = proj(q); arrows += `<circle cx="${c[0]}" cy="${-c[1]}" r="5" fill="#cc071e" stroke="#fff" stroke-width="1.5" vector-effect="non-scaling-stroke" pointer-events="none" style="r:${0.006 * diag}px"/>` + arrow(q, loadDir(L, [0, 0, 1]), true); }
  for (const L of C.loads) for (const [, , a, b] of L.lines || []) { arrows += seg(a, b, "#cc071e", 3.5); for (const f of [0.25, 0.5, 0.75]) arrows += arrow(a.map((v, i) => v + f * (b[i] - v)), loadDir(L, [0, 0, 1]), L.type === "displacement"); }
  for (const sp of C.supports) if (sp.line) arrows += seg(sp.line[0], sp.line[1], "#00549f", 4);
  // a supported edge on top of everything, also where it lies under another piece (user, 28 Nov 2026, the L-profile edges of the last E
  // row under the boundary pieces: "it is not being shown"): a thick line, and a pin (triangle) at its ends and middle when held in x, y, z
  for (const sp of C.supports) { if (!sp.edge) continue; const sol = G.solids.find(x => x.index === sp.module); if (!sol) continue;
    const A = sol.X[sp.edge[0]], B = sol.X[sp.edge[1]]; arrows += seg(A, B, "#00549f", 6);
    if (["x", "y", "z"].every(d => (sp.directions || []).includes(d))) for (const f of [0, 0.5, 1]) { const c = proj(A.map((v, k) => v + f * (B[k] - v))), r = 0.012 * diag;
      arrows += `<path d="M${c[0]},${-c[1]} l${-r},${1.7 * r} l${2 * r},0 z" fill="#00549f" stroke="#fff" stroke-width="1" vector-effect="non-scaling-stroke" pointer-events="none"/>`; } }
  for (const q of lnDraw.pts) { const c = proj(q.p); arrows += `<circle cx="${c[0]}" cy="${-c[1]}" r="5" fill="#00549f" stroke="#fff" stroke-width="1.5" vector-effect="non-scaling-stroke" pointer-events="none" style="r:${0.006 * diag}px"/>`; }
  for (const sp of C.supports) {                               // constraint glyphs: one cone per fixed direction pointing at the fixed points
    const sol = G.solids.find(x => x.index === sp.module); if (!sol) continue;
    const fi = sp.edge ? (sp.facet !== undefined ? sp.facet : edgeFacets(sp.module, sp.edge[0], sp.edge[1])[0]) : sp.facet, n = sol.normals[fi];
    let pts;
    if (sp.point) pts = [sp.point];
    else if (sp.line) { const [A, B] = sp.line; pts = [A, B, A.map((v, k) => 0.5 * (v + B[k]))]; }
    else if (sp.edge) { const A = sol.X[sp.edge[0]], B = sol.X[sp.edge[1]]; pts = [A, B, A.map((v, k) => 0.5 * (v + B[k]))]; }
    else { pts = sol.faces[fi].map(i => sol.X[i]); pts.push(sol.centroids[fi]); }
    const DIR = {x: [1, 0, 0], y: [0, 1, 0], z: [0, 0, 1], n};
    for (const d0 of sp.directions) { const d = DIR[d0]; if (!d) continue; const sg = dot(d, n) >= 0 ? 1 : -1;      // the cone sits on the outer side
      for (const p of pts) { const q1 = proj(p), q0 = proj(p.map((v, k) => v + sg * 0.04 * diag * d[k]));
        arrows += sp.symmetry ? `<line x1="${q0[0]}" y1="${-q0[1]}" x2="${q1[0]}" y2="${-q1[1]}" stroke="#a9bdd6" stroke-width="1" vector-effect="non-scaling-stroke" marker-end="url(#conesym)" pointer-events="none"/>`     // a symmetry plane pale: the real supports stand out
          : `<line x1="${q0[0]}" y1="${-q0[1]}" x2="${q1[0]}" y2="${-q1[1]}" stroke="#00549f" stroke-width="1.6" vector-effect="non-scaling-stroke" marker-end="url(#cone)" pointer-events="none"/>`; } }
  }
  for (const bt of G.bolts || []) {                              // the bolts: axis through both plates, a disc at each head
    const p = proj(bt.exit_ref), q = proj(bt.exit_new), r = bt.r_head;
    arrows += `<line x1="${p[0]}" y1="${-p[1]}" x2="${q[0]}" y2="${-q[1]}" stroke="#555" stroke-width="${Math.max(1, 2 * bt.r_b)}" stroke-linecap="round" vector-effect="non-scaling-stroke" pointer-events="none" opacity="0.8"/>` +
      `<circle cx="${p[0]}" cy="${-p[1]}" r="${r}" fill="#777" fill-opacity="0.6" stroke="#333" stroke-width="0.8" vector-effect="non-scaling-stroke" pointer-events="none"/>` +
      `<circle cx="${q[0]}" cy="${-q[1]}" r="${r}" fill="#777" fill-opacity="0.6" stroke="#333" stroke-width="0.8" vector-effect="non-scaling-stroke" pointer-events="none"/>`; }
  if (showQ) { const thr = qThr(); let d = "";                 // the elements below the threshold: their edges through the solid
    for (const e of QF.poor) { if (e.q >= thr) break;
      let p = ""; for (const [a, b] of e.segs) { const A = proj(a), B = proj(b); p += `M${A[0].toFixed(2)},${(-A[1]).toFixed(2)}L${B[0].toFixed(2)},${(-B[1]).toFixed(2)}`; }
      d += `<path d="${p}" fill="none" stroke="${e.q < 0.1 ? "#a50026" : "#e0301e"}" stroke-width="${e.q < 0.1 ? 2 : 1.3}" vector-effect="non-scaling-stroke" pointer-events="none"><title>scaled Jacobian ${e.q}</title></path>`; }
    arrows = d + arrows; }
  qLegend();
  svg.innerHTML = s + arrows;                                  // clicks are resolved in the pointer handlers (pointer capture swallows click events)
  svg.querySelectorAll("polygon.f").forEach(p => { p.onmouseenter = () => hoverFacet(+p.dataset.m, +p.dataset.f); });
  svg.querySelectorAll("path.hit").forEach(p => { p.onmouseenter = () => hoverEdge(+p.dataset.m, +p.dataset.a, +p.dataset.b); });
}
function hitTarget(t) {                                          // the facet or edge under a pointer event
  while (t && t !== $("v3s")) { if (t.classList && (t.classList.contains("f") || t.classList.contains("hit"))) return t; t = t.parentNode; }
  return null;
}
function hoverFacet(m, fi) { const s = G.solids.find(x => x.index === m); const n = s.normals[fi];
  $("hover").innerHTML = `module ${m} (${s.type}), facet ${fi}: normal (${n.map(v => v.toFixed(2)).join(", ")}), area ${fmt(s.areas[fi])} mm&sup2;, centroid z = ${fmt(s.centroids[fi][2])} mm` + (supportAt(m, fi) >= 0 ? ' &middot; <span class="ok">support</span>' : "") + (loadsOnFacet(m, fi).length ? ' &middot; <span class="bad">loaded</span>' : ""); }
function hoverEdge(m, a, b) { const s = G.solids.find(x => x.index === m), A = s.X[a], B = s.X[b], si = edgeSupportAt(m, a, b);
  $("hover").innerHTML = `module ${m} (${s.type}), edge ${a}&ndash;${b}: length ${fmt(Math.hypot(A[0] - B[0], A[1] - B[1], A[2] - B[2]))} mm, on facets ${edgeFacets(m, a, b).join(" and ")}` + (si >= 0 ? ` &middot; <span class="ok">support ${C.supports[si].directions.join(", ")}</span>` : "") + (loadsOnEdge(m, a, b).length ? ' &middot; <span class="bad">loaded</span>' : ""); }

// ---- selection: a click toggles a facet or an edge, Enter adds the selection to the list, Esc discards it ---------------------
function clickFacet(m, fi) { const k = m + "|" + fi; if (sel.faces.has(k)) sel.faces.delete(k); else sel.faces.add(k); hoverFacet(m, fi); selection(); draw(); }
function clickEdge(m, a, b) { const k = m + "|" + a + "|" + b; if (sel.edges.has(k)) sel.edges.delete(k); else sel.edges.add(k); hoverEdge(m, a, b); selection(); draw(); }
const addKind = () => document.querySelector('input[name="addkind"]:checked').value;
document.querySelectorAll("section.mmwin button.mm").forEach(b => b.onclick = () => { const w = b.closest("section"); w.classList.toggle("min"); b.innerHTML = w.classList.contains("min") ? "+" : "&minus;"; });
function setAddKind(kind) {                                        // a support or a load: the row of its definition in the selection panel
  const r = document.querySelector(`input[name=addkind][value=${kind}]`); if (r) r.checked = true;
  if ($("rowsup")) $("rowsup").style.display = kind === "support" ? "" : "none"; if ($("rowload")) $("rowload").style.display = kind === "load" ? "" : "none";
  const what = {point: "points", line: "edges and lines", surface: "facets"}[BCMODE.ent] || "facets and edges";
  if ($("seltitle")) $("seltitle").textContent = `Select the ${what} of a ${kind}`;
  if ($("seladd")) $("seladd").textContent = BCMODE.ent === "point" ? `a click on a facet adds a point ${kind}` : `Enter adds the selection as this ${kind}`; }
function commitSelection() {                                       // Enter: the selection goes into the list with the definition of the block
  if (!sel.faces.size && !sel.edges.size) { $("status").innerHTML = '<span class="bad">nothing selected: click facets or edges in the view first</span>'; return; }
  const r = addKind() === "support" ? fixSelected() : loadSelected();
  if (r.ok) { sel.faces.clear(); sel.edges.clear(); }
  update(); $("status").innerHTML = r.msg;
}
function discardSelection() { sel.faces.clear(); sel.edges.clear(); selection(); draw(); $("status").textContent = ""; }   // Esc
function selection() {
  const f = [...sel.faces].map(k => k.split("|").map(Number)), e = [...sel.edges].map(k => k.split("|").map(Number));
  $("sellist").innerHTML = !f.length && !e.length ? "nothing selected: click facets and edges in the 3D view (mode \"pick\")" :
    (f.length ? `${f.length} facet${f.length > 1 ? "s" : ""}: ` + f.map(([m, fi]) => `module ${m} facet ${fi}` + (supportAt(m, fi) >= 0 ? ' <span class="ok">(support)</span>' : "") + (loadsOnFacet(m, fi).length ? ' <span class="bad">(loaded)</span>' : "")).join(", ") : "") +
    (f.length && e.length ? "<br>" : "") +
    (e.length ? `${e.length} edge${e.length > 1 ? "s" : ""}: ` + e.map(([m, a, b]) => `module ${m} edge ${a}&ndash;${b}` + (edgeSupportAt(m, a, b) >= 0 ? ' <span class="ok">(support)</span>' : "") + (loadsOnEdge(m, a, b).length ? ' <span class="bad">(loaded)</span>' : "")).join(", ") : "");
}
["sdx", "sdy", "sdz", "sdn"].forEach(id => { const e = document.getElementById(id); if (e) e.addEventListener("change", () => { if (typeof bcPalette === "function") bcPalette(); }); });
function selDirs() { const d = []; if ($("sdx").checked) d.push("x"); if ($("sdy").checked) d.push("y"); if ($("sdz").checked) d.push("z"); if ($("sdn").checked) d.push("n"); return d.length ? d : ["z"]; }
function fixSelected() { const d = selDirs(); let nf = 0, ne = 0;
  for (const k of sel.faces) { const [m, fi] = k.split("|").map(Number); const i = supportAt(m, fi); const entry = {module: m, facet: fi, directions: d}; if (i >= 0) C.supports[i] = entry; else C.supports.push(entry); nf++; }
  for (const k of sel.edges) { const [m, a, b] = k.split("|").map(Number); const i = edgeSupportAt(m, a, b); const entry = edgeEntry(m, a, b, d); if (i >= 0) C.supports[i] = entry; else C.supports.push(entry); ne++; }
  return {ok: true, msg: `${nf} facet${nf === 1 ? "" : "s"} and ${ne} edge${ne === 1 ? "" : "s"} fixed in ${d.join(", ")}`}; }
const defOf = L => JSON.stringify(Object.entries(L).filter(([k]) => !["facets", "edges", "lines", "lines_rel", "points", "_keep"].includes(k)).sort());   // a load group's definition without its items
function loadSelected() {
  const L = readLoad("sl");
  const F = takesFacets(L) ? [...sel.faces].map(k => k.split("|").map(Number)) : [], E = takesEdges(L) ? [...sel.edges].map(k => k.split("|").map(Number)) : [];
  if (!F.length && !E.length) return {ok: false, msg: '<span class="bad">the selection has no ' + (takesFacets(L) && takesEdges(L) ? "facets or edges" : takesFacets(L) ? "facets" : "edges") + " for this load type</span>"};
  let k = C.loads.findIndex(G => defOf(G) === defOf(L));             // the group with the same definition takes the items
  if (k < 0) { C.loads.push(L); k = C.loads.length - 1; }
  const G = C.loads[k]; let n = 0;
  for (const [m, fi] of F) { dropFacet(m, fi); G.facets.push([m, fi]); n++; }
  for (const [m, a, b] of E) { dropEdge(m, a, b); G.edges.push([m, a, b]); n++; }
  delete G._keep;
  return {ok: true, msg: `${n} item${n === 1 ? "" : "s"} added to load group ${k} (${L.type.replace("_", " ")})`};
}
function clearSelectedRoles() {                                      // Delete: the supports and loads of the selection go, then the selection
  let n = 0;
  for (const k of sel.faces) { const [m, fi] = k.split("|").map(Number); const i = supportAt(m, fi); if (i >= 0) { C.supports.splice(i, 1); n++; } n += loadsOnFacet(m, fi).length; dropFacet(m, fi); }
  for (const k of sel.edges) { const [m, a, b] = k.split("|").map(Number); const i = edgeSupportAt(m, a, b); if (i >= 0) { C.supports.splice(i, 1); n++; } n += loadsOnEdge(m, a, b).length; dropEdge(m, a, b); }
  sel.faces.clear(); sel.edges.clear(); update(); $("status").innerHTML = `${n} boundary condition${n === 1 ? "" : "s"} removed`;
}
function prune() { C.loads = C.loads.filter(L => L.type === "pretension" || (L.facets && L.facets.length) || (L.edges && L.edges.length) || (L.lines && L.lines.length) || (L.points && L.points.length) || L._keep); }

// ---- lines on facets: across the selected facets, through two points, drawn with two clicks ------------------
const lnDraw = {on: false, pts: []};
const vlen = v => Math.hypot(v[0], v[1], v[2]), near = (a, b, tol = 1e-6) => vlen(sub(a, b)) < tol;
function chordsAt(axis, v) {                                       // where the plane x = v or y = v crosses the selected facets
  const k = axis === "x" ? 0 : 1, o = 1 - k, out = [];
  for (const key of sel.faces) { const [m, fi] = key.split("|").map(Number), s = G.solids.find(x => x.index === m), f = s.faces[fi]; let pts = [];
    for (let i = 0; i < f.length; i++) { const A = s.X[f[i]], B = s.X[f[(i + 1) % f.length]], a = A[k] - v, b = B[k] - v;
      if (Math.abs(a) < 1e-9) pts.push(A.slice()); else if (a * b < 0 && Math.abs(b) >= 1e-9) { const t = a / (a - b); pts.push(A.map((q, j) => q + t * (B[j] - q))); } }
    pts = pts.filter((q, i) => pts.findIndex(r => near(q, r)) === i).sort((p, q) => p[o] - q[o] || p[2] - q[2]);
    for (let i = 0; i + 1 < pts.length; i += 2) out.push([m, fi, pts[i], pts[i + 1]]); }
  return out; }
function relOf(m, fi, q) {                                         // the place of a point on its facet, kept when the parameters change: on a polygon edge at t, else in the triangle of three corners
  const s = G.solids.find(x => x.index === m), f = s.faces[fi];
  for (let i = 0; i < f.length; i++) { const a = f[i], b = f[(i + 1) % f.length], d = sub(s.X[b], s.X[a]), t = dot(sub(q, s.X[a]), d) / dot(d, d);
    if (t > -1e-9 && t < 1 + 1e-9 && near(s.X[a].map((v, j) => v + t * d[j]), q, 1e-4)) return {edge: [a, b], t}; }
  let tri = null; const A = s.X[f[0]];
  for (let i = 1; i < f.length && !tri; i++) for (let j = i + 1; j < f.length && !tri; j++) if (vlen(cross(sub(s.X[f[i]], A), sub(s.X[f[j]], A))) > 1e-6) tri = [f[0], f[i], f[j]];
  const u = sub(s.X[tri[1]], A), v = sub(s.X[tri[2]], A), w = sub(q, A), uu = dot(u, u), uv = dot(u, v), vv = dot(v, v), uw = dot(u, w), vw = dot(v, w), D = uu * vv - uv * uv, b1 = (vv * uw - uv * vw) / D, b2 = (uu * vw - uv * uw) / D;
  return {tri, w: [1 - b1 - b2, b1, b2]}; }
function addLines(list) {                                          // into the supports or the load group of the block, the mesh follows at the next meshing
  if (!list.length) { $("lnnote").innerHTML = '<span class="bad">no line: select the facets it crosses</span>'; return false; }
  const rel = l => [relOf(l[0], l[1], l[2]), relOf(l[0], l[1], l[3])]; let msg;
  if (addKind() === "support") { const d = selDirs(), hg = BCMODE.hinge;
    for (const l of list) C.supports.push(Object.assign({module: l[0], facet: l[1], line: [l[2], l[3]], rel: rel(l), directions: hg ? ["n"] : d}, hg ? {hinge: true, band: 50.0} : {}));
    msg = hg ? `${list.length} hinged plate line${list.length === 1 ? "" : "s"} (strip 50 mm)` : `${list.length} line support${list.length === 1 ? "" : "s"}, fixed in ${d.join(", ")}`; }
  else { const L = readLoad("sl"); if (!takesLines(L)) { $("lnnote").innerHTML = '<span class="bad">a line takes an imposed displacement or an edge load</span>'; return false; }
    let k = C.loads.findIndex(g => defOf(g) === defOf(L)); if (k < 0) { C.loads.push(L); k = C.loads.length - 1; }
    const g = C.loads[k]; g.lines = (g.lines || []).concat(list.map(l => [l[0], l[1], l[2], l[3]])); g.lines_rel = (g.lines_rel || []).concat(list.map(rel)); delete g._keep; msg = `${list.length} line${list.length === 1 ? "" : "s"} in load group ${k}`; }
  $("lnnote").textContent = msg; meshStale(); update(); return true; }
async function linePieces(p0, p1) {                                 // the pieces of a line on the facets it runs over
  const r = await api("/line", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({kind: C.kind, parameters: C.parameters, assembly: C.assembly, web: C.web || null, p0, p1})});
  const d = await r.json(); if (!r.ok) throw new Error(d.error || r.statusText); return d.pieces; }
function pickOnFacet(m, fi, x, y) {                                 // the point of the facet under a click, snapped to a corner or an edge within 10 pixels, to the millimetre otherwise
  const svg = $("v3s"), pt = svg.createSVGPoint(); pt.x = x; pt.y = y; const c = pt.matrixTransform(svg.getScreenCTM().inverse()), sc = Math.abs(svg.getScreenCTM().a);
  const s = G.solids.find(q => q.index === m), f = s.faces[fi], n = s.normals[fi], {proj} = projector(view.az * Math.PI / 180, view.el * Math.PI / 180), P0 = s.X[f[0]];
  const e1 = sub(s.X[f[1]], P0).map(v => v / vlen(sub(s.X[f[1]], P0))), e2 = cross(n, e1), O = proj([0, 0, 0]), pr = v => { const q = proj(v); return [q[0] - O[0], q[1] - O[1]]; };
  const a = pr(e1), b = pr(e2), q0 = proj(P0), rx = c.x - q0[0], ry = -c.y - q0[1], D = a[0] * b[1] - a[1] * b[0]; if (Math.abs(D) < 1e-9) return null;
  const al = (rx * b[1] - ry * b[0]) / D, be = (a[0] * ry - a[1] * rx) / D; let p = P0.map((v, k) => v + al * e1[k] + be * e2[k]);
  const tol = 10 / sc; let best = null, bd = tol;
  for (const i of f) { const d = vlen(sub(s.X[i], p)); if (d < bd) { bd = d; best = s.X[i].slice(); } }
  if (!best) { bd = tol; for (let i = 0; i < f.length; i++) { const A = s.X[f[i]], B = s.X[f[(i + 1) % f.length]], d = sub(B, A), t = Math.max(0, Math.min(1, dot(sub(p, A), d) / dot(d, d))), q = A.map((v, k) => v + t * d[k]), dd = vlen(sub(q, p)); if (dd < bd) { bd = dd; best = q; } } }
  return {m, fi, p: best || p}; }
function pointClick(m, fi, x, y) {                                 // "on point": the node nearest the clicked point holds or takes the load
  const q = pickOnFacet(m, fi, x, y); if (!q) return; const p = q.p.map(v => Math.round(10 * v) / 10);
  if (addKind() === "support") { C.supports.push({module: m, facet: fi, point: p, directions: selDirs()}); $("status").textContent = `point support at (${p.map(fmt).join(", ")}) on facet ${fi} of module ${m}, fixed in ${selDirs().join(", ")}`; }
  else { const L = readLoad("sl"); if (L.type !== "displacement") { $("status").innerHTML = '<span class="bad">a point takes an imposed displacement</span>'; return; }
    let k = C.loads.findIndex(g => defOf(g) === defOf(L)); if (k < 0) { C.loads.push(L); k = C.loads.length - 1; }
    const g = C.loads[k]; g.points = (g.points || []).concat([[m, fi, p]]); delete g._keep; $("status").textContent = `point ${p.map(fmt).join(", ")} in load group ${k}`; }
  update(); }
function lineClick(m, fi, x, y) { const q = pickOnFacet(m, fi, x, y); if (!q) return; lnDraw.pts.push(q); draw();
  if (lnDraw.pts.length < 2) { $("lnnote").textContent = `first point (${q.p.map(v => fmt(v)).join(", ")}): click the second`; return; }
  const [a, b] = lnDraw.pts; lnDraw.pts = []; lnDraw.on = false; $("lndraw").textContent = "draw with two clicks";
  if (a.m === b.m && a.fi === b.fi) { addLines([[a.m, a.fi, a.p, b.p]]); return; }
  linePieces(a.p, b.p).then(addLines).catch(e => { $("lnnote").innerHTML = `<span class="bad">${e.message}</span>`; draw(); }); }

// ---- inputs, case JSON, tables ----------------------------------------------------------------
// the heights z [mm] of the textile layers typed in the z field (user, 28 Nov 2026: "define more than one layer along the thickness"):
// the numbers inside the plate 0 < z < h, sorted; an empty field = none (the n_L layers evenly through h)
function zLayers() { const h = +$("h").value; return ($("zL").value || "").split(/[,;\s]+/).map(Number).filter(z => isFinite(z) && z > 0 && z < h).sort((a, b) => a - b); }
function homog() { const M = C.material, h = C.parameters.h; const Vf = M.include ? M.n_layers * (M.A_warp / M.l_x + M.A_weft / M.l_y) / h : 0;
  return {Vf, E: (1 - Vf) * M.E_c + Vf * M.E_r, rho: (1 - Vf) * M.rho_c + Vf * M.rho_r, nu: M.nu_c, f_ct: M.f_ct, aw: 1000 * M.A_warp / M.l_x, af: 1000 * M.A_weft / M.l_y}; }
function readInputs() {
  C.kind = $("kind").value;
  if (C.kind !== C._kindSeen) {                                 // a new kind sets its own interface: bolted kinds get the contact, the bearing and the bolt row, the others the bonded tie
    const b = BOLTED.includes(C.kind); C._kindSeen = C.kind; $("tie").value = b ? "contact" : "nts"; $("bear").checked = true;
    $("status").innerHTML = b ? `${C.kind}: bolts, frictionless contact and compression-only bearing switched on, press build geometry` : `${C.kind}: bonded interface (no bolts)`; }
  C.parameters = Object.assign({}, C.parameters, {a: +$("a").value, b: +$("b").value, c: +$("c").value, e_x: +$("e_x").value, e_y: +$("e_y").value, gamma: +$("gamma").value, h: +$("h").value});   // other keys (the WB2.0 bolt layout) kept
  { const z = zLayers(); if (z.length) { C.parameters.layers = z; $("nL").value = z.length; } }   // the textile layers through the thickness (28 Nov 2026)
  const single = $("asmkind").value === "single"; $("n_x").disabled = $("n_y").disabled = single;
  const asmOwn = !C._asmEdited && (typeof C.assembly === "string" || (Array.isArray(C.assembly) && C.assembly.length > 0));   // a case's own layout ("unit",
  if (!asmOwn) C.assembly = single ? [] : {n_x: +$("n_x").value, n_y: +$("n_y").value};                                        // placed pieces) kept until the grid is changed (29 Nov 2026)
  C.web = single && +$("web_t").value > 0 ? Object.assign({t_xz: +$("web_t").value}, $("web_z").value !== "" ? {z_top: +$("web_z").value} : {}) : null; $("web_t").disabled = $("web_z").disabled = !single;
  C.mesh_size = +$("le").value; C.name = $("name").value || "case";
  meshFix(); { const T = MESHTYPE[$("mesher").value] || MESHTYPE.tet10; C.mesher = T.mesher; C.tips = T.tips; C.n_gauss = T.n_gauss; C.mesh_profile = T.profile || "default";
    C.element = T.mesher === "gmsh" ? (T.profile ? "TET10" : null) : C.element === "TET10" ? null : C.element; }
  C.layers = Math.max(1, Math.round(+$("meshlayers").value || 2)); C.sweep = $("meshsweep").value === "normal" ? "normal" : "vertical";
  C.joint = $("meshjoint").value; C.hole_mesh = $("meshholes").value; C.mid_band = +$("meshband").value || 0; C.web_mesh = $("meshweb").value === "tied" ? "tied" : "conforming"; mesherUI();
  if (C.tie && typeof C.tie === "object") C.tie = Object.assign({}, C.tie, {default: $("tie").value});   // per pair (an MDO design: its thickenings bonded): the menu sets the default only
  else C.tie = $("tie").value;
  const law = $("law").value;
  C.analysis = {law, n_steps: lsTotal(), load_steps: lsOf(), solver: svRead(), tol: +$("nltol").value, max_iter: +$("nliter").value, piece: +$("nlpiece").value, rupture: $("rupt").checked, set: $("matset").value ? $("matset").selectedOptions[0].text : (C.analysis.set || ""), penalty: +$("nlpen").value || 10, stop_after: $("nlstop").value === "" ? 8 : +$("nlstop").value, geometry: $("gnl").checked ? "nonlinear" : "linear"};
  C.self_weight = $("selfw").checked;
  C.material = {E_c: +$("Ec").value, nu_c: +$("nuc").value, rho_c: +$("rhoc").value, f_ct: +$("fct").value, f_c: +$("matfc").value, G_F: +$("matGF").value, f_ru: +$("matfru").value, include: law === "linear" ? $("rinc").checked : true, E_r: +$("Er").value, rho_r: +$("rhor").value,
                A_warp: +$("Aw").value, A_weft: +$("Af").value, l_x: +$("lx").value, l_y: +$("ly").value, n_layers: +$("nL").value,
                E_b: +$("Eb").value, nu_b: +$("nub").value, f_yb: +$("fyb").value};
  C.bearing = $("bear").checked ? "unilateral" : "bilateral"; if ($("lh").value) C.hole_size = +$("lh").value; else delete C.hole_size;
  C.bolt = {model: $("bmodel").value, d_b: +$("db").value || 10}; if ($("dhead").value) C.bolt.d_head = +$("dhead").value;
  const pi = C.loads.findIndex(L => L.type === "pretension"), Fp = +$("Fp").value;
  if (BOLTED.includes(C.kind) && Fp > 0) { if (pi < 0) C.loads.push({type: "pretension", F_p: 1000 * Fp}); else C.loads[pi].F_p = 1000 * Fp; } else if (pi >= 0) C.loads.splice(pi, 1);
  if (!BOLTED.includes(C.kind) && C.tie === "contact") { C.tie = "nts"; $("tie").value = "nts"; }
  if (!BOLTED.includes(C.kind) && C.tie && typeof C.tie === "object" && C.tie.default === "contact") { C.tie = Object.assign({}, C.tie, {default: "nts"}); $("tie").value = "nts"; }
  $("boltpanel").hidden = !BOLTED.includes(C.kind);
  $("boltnote").innerHTML = G.bolts && G.bolts.length ? `${G.bolts.length} bolts` : "";       // their d_b and d_head: the fields below (the run sets them)
}
function writeInputs() { $("kind").value = C.kind; for (const k of ["a", "b", "c", "e_x", "e_y", "gamma", "h"]) $(k).value = +(+C.parameters[k]).toPrecision(6);
  const g = C.assembly && C.assembly.n_x ? C.assembly : {n_x: 1, n_y: 1}; $("n_x").value = g.n_x; $("n_y").value = g.n_y; $("asmkind").value = Array.isArray(C.assembly) && !C.assembly.length ? "single" : "grid";
  $("web_t").value = C.web && C.web.t_xz ? C.web.t_xz : ""; $("web_z").value = C.web && C.web.z_top != null ? C.web.z_top : ""; $("le").value = C.mesh_size; $("mesher").value = meshTypeOf(C); $("meshjoint").value = C.joint || "interface"; $("meshholes").value = ["ogrid", "tri"].includes(C.hole_mesh) ? C.hole_mesh : "graded"; $("meshband").value = String(C.mid_band || 0); $("meshweb").value = C.web_mesh === "tied" ? "tied" : "conforming"; $("meshlayers").value = C.layers || 2; $("meshsweep").value = C.sweep === "normal" ? "normal" : "vertical"; $("tie").value = (C.tie && typeof C.tie === "object" ? C.tie.default : C.tie) || "nts"; $("name").value = C.name;
  const M = C.material; $("Ec").value = M.E_c; $("nuc").value = M.nu_c; $("rhoc").value = M.rho_c; $("fct").value = M.f_ct; $("rinc").checked = !!M.include; $("Er").value = M.E_r; $("rhor").value = M.rho_r;
  $("Aw").value = M.A_warp; $("Af").value = M.A_weft; $("lx").value = M.l_x; $("ly").value = M.l_y; $("nL").value = M.n_layers;
  $("zL").value = (C.parameters.layers || []).join(", ");
  $("Eb").value = M.E_b || 210000; $("nub").value = M.nu_b || 0.3; $("fyb").value = M.f_yb || 640; $("bear").checked = (C.bearing || "unilateral") === "unilateral"; $("lh").value = C.hole_size || "";
  { const B = C.bolt || {}; $("bmodel").value = B.model || "discrete"; $("db").value = B.d_b || 10; $("dhead").value = B.d_head || (B.model === "beam" ? "" : 30); }
  const pr = C.loads.find(L => L.type === "pretension"); $("Fp").value = pr ? pr.F_p / 1000 : 0;
  const A = C.analysis; $("law").value = A.law; $("nsteps").value = A.n_steps; svWrite(A.solver); $("nltol").value = A.tol; $("nliter").value = A.max_iter; $("nlpiece").value = A.piece; $("nlpen").value = A.penalty || 10; $("nlstop").value = A.stop_after ?? 8; $("rupt").checked = A.rupture !== false; $("gnl").checked = A.geometry === "nonlinear";
  $("matfc").value = M.f_c; $("matGF").value = M.G_F; $("matfru").value = M.f_ru; $("selfw").checked = C.self_weight !== false; lawUI(); mesherUI(); }
function solverCell(v) {     // the element as a coloured tag, then the linear solves; the tooltip says the mesher (21 Nov 2026)
  if (!v) return "&ndash;";
  return `<span class="sv ${v.element.split(" ")[0]}" title="${v.element}: ${v.mesher}">${v.element}</span><span class="svls" title="${v.recorded ? "" : "not in the record of this run: the default"}">${v.linsolve}${v.recorded ? "" : "*"}</span>`;
}
function hms(sec) { sec = Math.round(sec); return `${Math.floor(sec / 3600)}h${String(Math.floor(sec % 3600 / 60)).padStart(2, "0")}m${String(sec % 60).padStart(2, "0")}s`; }
function isNL() { return C.analysis && C.analysis.law !== "linear"; }
// the mesh list (user, 29 Nov 2026: "the diferent types of mesh should be available in the list in the WB-workflow"): every element
// of the solver as the tags of the results (fesolver/curves.solver_of), the mesher, tips, rule and profile of each
const MESHTYPE = {tet10: {mesher: "gmsh", tips: "split"}, tet10t: {mesher: "gmsh", tips: "wedge", profile: "tailored"},   // tet10t: user 29 Nov 2026, "can we also have the tailored version of the tet?" hex20r: {mesher: "swept", tips: "split", n_gauss: 2}, hex20w: {mesher: "swept", tips: "wedge", n_gauss: 2},
  hex20: {mesher: "swept", tips: "split", n_gauss: 3}, hex27: {mesher: "swept27", tips: "split", n_gauss: 3}, hex27w: {mesher: "swept27", tips: "wedge", n_gauss: 3},
  hex27t: {mesher: "swept27", tips: "wedge", n_gauss: 3, profile: "tailored"}};
function meshTypeOf(c) { if (c.mesh_profile === "tailored") return (c.element === "TET10" || c.mesher === "gmsh") ? "tet10t" : "hex27t"; const m = mesherOf(c), w = c.tips === "wedge";
  return m === "swept27" ? (w ? "hex27w" : "hex27") : m === "swept" ? (+c.n_gauss === 3 ? "hex20" : w ? "hex20w" : "hex20r") : "tet10"; }
function meshFix() {                                              // the joints matched/conforming need the Hex27 and vertical columns; the band the interface joint
  const T = MESHTYPE[$("mesher").value] || MESHTYPE.tet10, h27 = T.mesher === "swept27", tet = T.mesher === "gmsh";
  // conforming: Hex27, or TET10 cut from the conforming Hex27 (29 Nov 2026); matched: Hex27 only. The standard for an assembly is
  // conforming (user, 29 Nov 2026: "all meshs of the assemblies should be conforming"): chosen when the case names no joint
  [...$("meshjoint").options].forEach(o => o.disabled = o.value === "matched" ? !h27 : o.value === "conforming" ? !(h27 || tet) : false);
  if (!C.joint && isAssembly() && (h27 || tet)) $("meshjoint").value = "conforming";
  if ($("meshjoint").selectedOptions[0] && $("meshjoint").selectedOptions[0].disabled) $("meshjoint").value = "interface";
  const j = $("meshjoint").value; if (j !== "interface") $("meshsweep").value = "vertical";
  $("meshsweep").disabled = j !== "interface"; $("meshband").disabled = j !== "interface"; if (j !== "interface") $("meshband").value = "0";
  $("meshholesbox").hidden = j !== "conforming";
  // single module or assembly (user, 29 Nov 2026: "the mesh part needs to identify if i have an assembly or a single module, and make the
  // options for these two available"): the joint and its holes for an assembly only, the web where the geometry has one
  const asm = isAssembly(), web = (G.solids || []).some(q => q.type === "W"), quarter = !!(G.quarter || C.module_quarter || (C.real && C.real.quarter) || C.symmetry);
  const nb = (G.solids || []).filter(q => q.type !== "W").length, nbolt = (G.bolts || []).length;
  $("meshjointbox").hidden = !asm; if (!asm) { $("meshjoint").value = "interface"; $("meshholesbox").hidden = true; $("meshband").disabled = false; }
  $("meshwebbox").hidden = !web;
  $("meshscope").innerHTML = asm ? `<b>assembly</b>${quarter ? ", a quarter (symmetry planes)" : ""}: ${nb} bodies${nbolt ? `, ${nbolt} bolts` : ""}${web ? ", webs" : ""}; the joint${j === "conforming" ? ", the bolt holes" : ""} and the mid-span band (interface joint only)`
    : `<b>${quarter ? "module quarter" : "single module"}</b>${web ? " with its web" : ""}: the mid-span band${web ? " and the web" : ""}`; }
function designDiff() { const K = ["a", "b", "c", "e_x", "e_y", "gamma", "h"], P = C.parameters || {}, Q = G.parameters || {};   // the geometry is stale when a
  return K.some(k => Math.abs((+P[k] || 0) - (+Q[k] || 0)) > 1e-9); }                                                                      // design value differs (other keys: the case's)
function meshSketch() {                                          // the two numbers of the mesh drawn (user, 29 Nov 2026: "illustrate it"): a strip of the plate in
  const el = $("meshsketch"); if (!el) return;                    // section (thickness h, n elements) and in plan (l_e, the rovings at their spacing s)
  const h = +(C.parameters || {}).h || 15, n = Math.max(1, Math.round(+$("meshlayers").value || 1)), le0 = Math.max(1, +$("le").value || 20);
  const M = C.material || {}, s = Math.min(+M.l_x || 12.7, +M.l_y || 12.7), T = MESHTYPE[$("mesher").value] || MESHTYPE.tet10, tl = T.profile === "tailored";
  const k = Math.max(1, Math.round(le0 / s)), le = tl ? k * s : le0, tet = T.mesher === "gmsh", quad = T.mesher === "swept27";
  const W = 600, H = 230, x0 = 36, L = 540, ncol = Math.max(2, Math.min(5, Math.floor(L / Math.max(40, le * 4)))), sc = L / (ncol * le);
  const wE = le * sc, tH = Math.max(40, Math.min(80, h * sc)), y0 = 30;                       // section: the thickness drawn a bit taller to be read
  let g = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="font:13px system-ui;background:#fbfcfd;border:1px solid #dde3ea;border-radius:6px">`;
  g += `<text x="${x0}" y="16" fill="#33465c">section through the plate: n = ${n} element${n > 1 ? "s" : ""} through h = ${fmt(h)} mm${tet ? ", each column cut into tetrahedra" : ""}</text>`;
  for (let i = 0; i < ncol; i++) for (let j = 0; j < n; j++) { const x = x0 + i * wE, y = y0 + j * tH / n;
    g += `<rect x="${x}" y="${y}" width="${wE}" height="${tH / n}" fill="${i % 2 ? "#e9eef4" : "#f3f6f9"}" stroke="#5d6979" stroke-width="0.8"/>`;
    if (tet) g += `<line x1="${x}" y1="${y + tH / n}" x2="${x + wE}" y2="${y}" stroke="#7d8a99" stroke-width="1"/>`;
    if (quad) g += `<circle cx="${x + wE / 2}" cy="${y + tH / (2 * n)}" r="1.4" fill="#5d6979"/>`; }
  const rz = [y0 + tH * 0.5];                                      // the textile layer(s) in the section, as the package lays them
  const nL = Math.max(1, +M.n_layers || 1); rz.length = 0; for (let q = 1; q <= nL; q++) rz.push(y0 + tH * q / (nL + 1));
  rz.forEach(y => g += `<line x1="${x0}" y1="${y}" x2="${x0 + ncol * wE}" y2="${y}" stroke="#cc071e" stroke-width="1.2" stroke-dasharray="4 3"/>`);
  g += `<line x1="${x0 - 8}" y1="${y0}" x2="${x0 - 8}" y2="${y0 + tH}" stroke="#16202c"/><text x="${x0 - 12}" y="${y0 + tH / 2 + 4}" text-anchor="end">h</text>`;
  const yb = y0 + tH + 14; g += `<line x1="${x0}" y1="${yb}" x2="${x0 + wE}" y2="${yb}" stroke="#00549f" stroke-width="1.4"/><text x="${x0}" y="${yb + 15}" fill="#00549f">l_e = ${fmt(le)} mm${tl && Math.abs(le - le0) > 1e-9 ? ` (${fmt(le0)} snapped to ${k} × s = ${k} × ${fmt(s)})` : ""}</text>`;
  const yp = yb + 36; g += `<text x="${x0}" y="${yp}" fill="#33465c">plan: element columns every l_e, rovings (red) every s = ${fmt(s)} mm${tl ? ", a column every " + k + " rovings" : ""}</text>`;
  const yq = yp + 8, hq = Math.min(46, H - yq - 6);
  for (let i = 0; i < ncol; i++) g += `<rect x="${x0 + i * wE}" y="${yq}" width="${wE}" height="${hq}" fill="none" stroke="#5d6979" stroke-width="0.8"/>`;
  for (let x = 0; x <= ncol * le + 1e-6; x += s) g += `<line x1="${x0 + x * sc}" y1="${yq}" x2="${x0 + x * sc}" y2="${yq + hq}" stroke="#cc071e" stroke-width="0.5" opacity="0.7"/>`;
  el.innerHTML = g + "</svg>"; }
["le", "meshlayers"].forEach(id => $(id).addEventListener("input", () => { try { meshSketch(); } catch (e) {} }));
function isAssembly() { return (G.solids || []).filter(q => q.type !== "W").length > 1 || !!(C.real && C.real.unit) || (Array.isArray(C.assembly) ? C.assembly.length > 0 : !!(C.assembly && (C.assembly.n_x > 1 || C.assembly.n_y > 1))); }
function mesherUI() {                                             // the fields of the chosen mesh and its note
  const v = $("mesher").value, T = MESHTYPE[v] || MESHTYPE.tet10, sw = T.mesher !== "gmsh", tl = T.profile === "tailored", nl = $("law").value !== "linear", gnl = $("gnl") && $("gnl").checked;
  meshFix(); $("meshlayersbox").hidden = false; try { meshSketch(); } catch (e) {} $("meshsweepbox").hidden = !sw || tl; $("svmesh").value = v;
  const ly = Math.max(1, Math.round(+$("meshlayers").value || 2)), j = $("meshjoint").value;
  const jn = j === "matched" ? " Joint matched: the contact facets meshed node for node alike." : j === "conforming" ? ` Joint conforming: one module plan in every body, holes ${({graded: "graded triangles, no ring", tri: "washer ring + triangles", ogrid: "O-grid"})[$("meshholes").value]}.` : "";
  const what = {tet10: "TET10: the swept columns cut into ten-node tetrahedra.", tet10t: "TET10T tailored: the plan in isotropic graded triangles (Gmsh-like, finest at the bolt holes; l<sub>e</sub> snapped to a whole multiple of the roving spacing), one layer of prisms, each cut into ten-node tetrahedra.", hex20r: `Hex20R: twenty-node hexahedra, reduced 2&times;2&times;2 Gauss, ${ly} layers.`,
    hex20w: `Hex20W: Hex20R with wedges at the sharp tips, ${ly} layers.`, hex20: `Hex20: twenty-node hexahedra, full 3&times;3&times;3 Gauss, ${ly} layers.`,
    hex27: `Hex27: 27-node Lagrange hexahedra (Q2), 3&times;3&times;3 Gauss, ${ly} layers.`, hex27w: `Hex27W: Hex27 with wedges at the sharp tips, ${ly} layers.`,
    hex27t: "Hex27T tailored: Hex27, l<sub>e</sub> snapped to a whole multiple of the roving spacing, wedge tips, one element through the thickness."}[v] || "";
  $("meshernote").innerHTML = (sw && nl && gnl) ? '<span class="bad">The geometric nonlinearity is implemented for TET10 only: untick it on the Analysis tab or choose TET10 here; Solve refuses it on the hexahedra.</span>' : what + jn; }
function lawUI() {                                                // what the concrete model asks for: the fields, the texts of the material and analysis tabs
  const law = $("law").value, nl = law !== "linear", bolted = BOLTED.includes($("kind").value);
  document.body.classList.toggle("linear", !nl); document.body.classList.toggle("nonlin", nl);
  $("nlpenbox").hidden = !(bolted && nl);
  $("fctlab").innerHTML = nl ? "f<sub>t</sub> [MPa]" : "f<sub>ct</sub> [MPa]";
  $("lawnote").innerHTML = bolted && nl ? `Both laws are made equivalent at the bands of the mesh before the run, and the rovings the package lays are embedded as truss pieces. ${$("kind").value} keeps its bolts: the shanks stay elastic beams, the contact of the plates and the bearing of the shanks and heads are one-sided springs.` : nl ? "Both laws are made equivalent at the bands of the mesh before the run, and the rovings the package lays are embedded as truss pieces." : "Elastic concrete with the textile smeared over the volume by the rule of mixtures. f<sub>ct</sub> gives the cracking estimate.";
  const disp = (C.loads || []).filter(L => L.type === "displacement"), name = {linear: "Linear static", c2: "Nonlinear static, Cementitious2", m7: "Nonlinear static, M7"}[law];
  $("antype").textContent = name;
  const stepmm = disp.length === 1 ? Math.hypot(...disp[0].u) / Math.max(1, +$("nsteps").value) : 0;
  $("annote").innerHTML = !nl ? "One solution per load case. The concrete model on the Material tab selects the analysis." :
    disp.length > 1 ? '<span class="bad">A nonlinear run takes one imposed displacement.</span>' :
    disp.length === 1 ? `Displacement control: ${fmt(Math.hypot(...disp[0].u))} mm in ${lsTotal()} substeps over ${lsOf().length} load step${lsOf().length > 1 ? "s" : ""} (the Solver tab). A substep that does not converge keeps its best iterate (or is bisected, Solver tab) and is marked in the results.` :
    (C.loads || []).length ? "Force control: the loads are ramped over the steps. A force-controlled run cannot follow softening past the peak, an imposed displacement can." : '<span class="bad">No load yet: add an imposed displacement or a force load on the Loads tab.</span>';
  $("cnt_bc").textContent = ((C.supports || []).length + (C.loads || []).filter(L => L.type !== "pretension").length) || "";      // supports and loads, one tab
  lsRender();
  const sb = document.querySelector("#subnav button.active"); if (sb) showSub(sb.dataset.sub);
}
// ---- the Solver tab (user, 19 Nov 2026: "add a solver tab in the setup of the simulation, where i can choose the solver and load steps and
// substeps, add a plot to visualize it"): the options of nonlinear.solve and the load steps, each to a share of the load in equal substeps
const SV0 = {method: "full", tangent: "secant", line_search: true, history: "implicit", criteria: "residual", bisections: 0, kernels: "numba", eig: "numpy", linsolve: "direct", mesher: "gmsh"};
function svRead() { return {method: $("svmethod").value, tangent: $("svtangent").value, line_search: $("svls").checked, history: $("svhist").value, criteria: $("svcrit").value, bisections: Math.max(0, Math.round(+$("svbis").value || 0)), kernels: $("svkern").value, eig: $("sveig").value, linsolve: $("svlin").value, mesher: $("mesher").value === "swept" ? "swept" : "gmsh"}; }      // svmesh mirrors the Mesh tab; nlrun reads the case's "mesher"
function svWrite(o) { o = Object.assign({}, SV0, o || {}); $("svmethod").value = o.method; $("svtangent").value = o.tangent; $("svls").checked = !!o.line_search; $("svhist").value = o.history; $("svcrit").value = o.criteria; $("svbis").value = o.bisections; $("svkern").value = o.kernels; $("sveig").value = o.eig; $("svlin").value = o.linsolve; $("svmesh").value = $("mesher").value || "gmsh"; }
function lsOf() { const A = C.analysis; if (!A.load_steps || !A.load_steps.length) A.load_steps = [{end: 1, substeps: Math.max(1, Math.round(+A.n_steps || 30))}];
  A.load_steps[A.load_steps.length - 1].end = 1; return A.load_steps; }
function lsTotal() { return lsOf().reduce((t, q) => t + Math.max(1, Math.round(+q.substeps || 1)), 0); }
function lsW() { const d = (C.loads || []).filter(L => L.type === "displacement"); return d.length === 1 ? Math.hypot(...d[0].u) : 0; }
const LSCOL = ["#0b57d0", "#e8710a", "#188038", "#a142f4", "#d01884", "#00838f"];
function lsRender() { if (!$("lstab")) return; const L = lsOf(), W = lsW(), tb = $("lstab").querySelector("tbody"); let a = 0;
  $("lsmmh").style.display = W ? "" : "none"; $("nsteps").value = lsTotal();
  tb.innerHTML = L.map((q, k) => { const b = +q.end, m = Math.max(1, Math.round(+q.substeps || 1)), inc = (b - a) / m;
    const r = `<tr><td><span class="sw" style="display:inline-block;width:10px;height:10px;border-radius:2px;background:${LSCOL[k % LSCOL.length]}"></span> ${k + 1}</td>`
      + `<td><input data-k="${k}" data-f="end" type="number" step="1" min="0" max="100" value="${+(100 * b).toFixed(3)}" style="width:72px"${k === L.length - 1 ? ' disabled title="the last load step ends at the full load"' : ""}></td>`
      + (W ? `<td>${fmt(b * W)}</td>` : "") + `<td><input data-k="${k}" data-f="substeps" type="number" step="1" min="1" value="${m}" style="width:58px"></td>`
      + `<td>${W ? fmt(inc * W) + " mm" : fmt(100 * inc) + " %"}</td><td>${L.length > 1 ? `<button data-del="${k}" title="remove this load step">&times;</button>` : ""}</td></tr>`; a = b; return r; }).join("");
  tb.querySelectorAll("input").forEach(i => i.onchange = () => { const k = +i.dataset.k;
    if (i.dataset.f === "substeps") L[k].substeps = Math.max(1, Math.round(+i.value || 1));
    else { const lo = k ? +L[k - 1].end : 0, hi = k < L.length - 1 ? +L[k + 1].end : 1, v = (+i.value) / 100;
      L[k].end = Math.min(hi - 1e-6, Math.max(lo + 1e-6, isFinite(v) ? v : (lo + hi) / 2)); }
    update(); });
  tb.querySelectorAll("[data-del]").forEach(bt => bt.onclick = () => { L.splice(+bt.dataset.del, 1); update(); });
  const n = lsTotal();
  $("lssum").innerHTML = `${L.length} load step${L.length > 1 ? "s" : ""}, ${n} substeps in all` + (W ? `, to ${fmt(W)} mm` : "") + "; every substep is solved and recorded";
  $("svnote").innerHTML = isNL() ? "The nonlinear solution: each load step goes to its share of the load in equal substeps; every substep is iterated to the limit below, halved up to <i>bisections</i> times when it does not converge." : "A linear run: one solution per load case, no load stepping (the concrete model on the Material tab selects the analysis).";
  lsPlot(L, W); }
function lsPlot(L, W) { const svg = $("lsplot"); if (!svg) return; const Wd = Math.max(320, svg.clientWidth || 560), H = 230, ml = 52, mr = 14, mt = 22, mb = 38;
  const pts = [[0, 0]]; let a = 0, i = 0; const ends = [];
  L.forEach((q, k) => { const b = +q.end, m = Math.max(1, Math.round(+q.substeps || 1)); for (let j = 1; j <= m; j++) { i++; pts.push([i, a + (b - a) * j / m, k]); } ends.push([i, b, k]); a = b; });
  const N = Math.max(1, i), Y = W || 100, ys = v => (W ? v * W : 100 * v);
  const X = x => ml + (Wd - ml - mr) * x / N, Yp = y => H - mb - (H - mb - mt) * y / Y;
  let g = `<rect x="${ml}" y="${mt}" width="${Wd - ml - mr}" height="${H - mt - mb}" fill="#fff" stroke="#c9d3de"/>`;
  const yt = 5; for (let t = 0; t <= yt; t++) { const v = Y * t / yt, y = Yp(v); g += `<line x1="${ml}" x2="${Wd - mr}" y1="${y}" y2="${y}" stroke="#eef1f5"/><text x="${ml - 6}" y="${y + 4}" font-size="11" text-anchor="end">${fmt(v)}</text>`; }
  const xs = Math.max(1, Math.ceil(N / 10)); for (let t = 0; t <= N; t += xs) g += `<text x="${X(t)}" y="${H - mb + 15}" font-size="11" text-anchor="middle">${t}</text>`;
  let a0 = 0; ends.forEach(([ie, b, k], q) => { const x0 = X(a0), x1 = X(ie), c = LSCOL[k % LSCOL.length];
    g += `<rect x="${x0}" y="${mt}" width="${x1 - x0}" height="${H - mt - mb}" fill="${c}" opacity="0.06"/><line x1="${x1}" x2="${x1}" y1="${mt}" y2="${H - mb}" stroke="${c}" stroke-dasharray="4 3"/>`
       + `<text x="${(x0 + x1) / 2}" y="${mt - 7}" font-size="11" text-anchor="middle" fill="${c}" font-weight="600">load step ${k + 1}</text>`; a0 = ie; });
  g += `<polyline fill="none" stroke="#33465c" stroke-width="1.4" points="${pts.map(p => `${X(p[0])},${Yp(ys(p[1]))}`).join(" ")}"/>`;
  pts.slice(1).forEach(p => g += `<circle cx="${X(p[0])}" cy="${Yp(ys(p[1]))}" r="${N > 120 ? 1.6 : 2.8}" fill="${LSCOL[p[2] % LSCOL.length]}"><title>substep ${p[0]}: ${W ? fmt(ys(p[1])) + " mm" : fmt(100 * p[1]) + " %"}</title></circle>`);
  g += `<text x="${(ml + Wd - mr) / 2}" y="${H - 6}" font-size="12" text-anchor="middle">substep</text>`
     + `<text x="14" y="${(mt + H - mb) / 2}" font-size="12" text-anchor="middle" transform="rotate(-90 14 ${(mt + H - mb) / 2})">${W ? "imposed displacement w [mm]" : "load [% of the full load]"}</text>`;
  svg.setAttribute("viewBox", `0 0 ${Wd} ${H}`); svg.setAttribute("height", H); svg.innerHTML = g; }
function showSub(k) {                                             // one sub-tab of the simulation at a time; boundary conditions and loads share the selection
  if (k === "loads") k = "bc";                                     // the loads are in the boundary conditions (user, 19 Nov 2026)
  CUR_SUB = k; setTimeout(() => { if (typeof bcPalette === "function") bcPalette(); }, 0);
  document.querySelectorAll("#subnav button").forEach(b => b.classList.toggle("active", b.dataset.sub === k));
  document.querySelectorAll("#page-pre [data-sub]").forEach(e => { if (e.tagName === "BUTTON") return; const on = e.dataset.sub.split(" ").includes(k); e.hidden = !on || (e.id === "boltpanel" && !BOLTED.includes($("kind").value)); });
  setAddKind(addKind());
}
window.__openRun = async name => { const d = await (await api(`/outputs/${name}_results.json`)).json(); showSolution(d, name, SERVER + "/results/" + name); };
async function loadMaterials() {                                  // the material library of the app: the sets of the calibration projects
  try { const r = await fetch("/api/materials"); if (!r.ok) throw new Error(); const d = await r.json();
    window.__MATS = d.sets; const keep = $("matset").value;
    $("matset").innerHTML = '<option value="">enter by hand</option>' + d.sets.map(q => `<option value="${q.id}">${q.label}</option>`).join(""); $("matset").value = keep; }
  catch (e) { $("matsetbox").hidden = true; } }
function applyMaterial() { const q = (window.__MATS || []).find(x => x.id === $("matset").value); if (!q) return;
  if (q.law) $("law").value = q.law;
  $("Ec").value = q.E; $("nuc").value = q.nu; $("fct").value = q.f_t; $("matfc").value = q.f_c; $("matGF").value = q.G_F; $("Er").value = q.E_r; $("matfru").value = q.f_ru;
  if (q.A_warp) { $("Aw").value = q.A_warp; $("Af").value = q.A_weft; } if (q.l_x) { $("lx").value = q.l_x; $("ly").value = q.l_x; }
  update(); }
window.__applyTransfer = async q => {                               // one click on a job of the calibration: its material and its mesh into the model
  await loadMaterials();
  const has = q.id && [...$("matset").options].some(o => o.value === q.id);
  $("matset").value = has ? q.id : "";
  if (q.law) $("law").value = q.law;
  $("Ec").value = q.E; $("nuc").value = q.nu; $("fct").value = q.f_t; $("matfc").value = q.f_c; $("matGF").value = q.G_F; $("Er").value = q.E_r; $("matfru").value = q.f_ru;
  if (q.A_warp) { $("Aw").value = q.A_warp; $("Af").value = q.A_weft; } if (q.l_x) { $("lx").value = q.l_x; $("ly").value = q.l_x; }
  if (q.l_e) { $("le").value = q.l_e; meshStale(); }
  update(); showTab("pre", true); showSub("material");
  $("xfernote").innerHTML = `${q.label ? q.label + ": " : ""}f<sub>t</sub> ${fmt(q.f_t)}, G<sub>F</sub> ${fmt(q.G_F)}, E<sub>r</sub> ${fmt(q.E_r)}, f<sub>ru</sub> ${fmt(q.f_ru)}${q.l_e ? `, l<sub>e</sub> ${fmt(q.l_e)} mm` : ""}`; };
function mesherOf(c) { return ["swept", "swept27"].includes(c.mesher) ? c.mesher : (c.element === "HEX27" || (c.mesh_profile === "tailored" && !c.element)) ? "swept27" : c.element === "HEX20" ? "swept" : "gmsh"; }   // a case's mesher, also from its element (29 Nov 2026)
function meshKeys() {                                              // the mesh keys of the case (29 Nov 2026: the tailored profile, the band, the web, the quarter)
  const tl = C.mesh_profile === "tailored", sw = ["swept", "swept27"].includes(C.mesher), j = C.joint || "interface";
  return {layers: Math.max(1, C.layers || 1), ...(tl ? {mesh_profile: "tailored", ...(C.mesher === "gmsh" ? {element: "TET10"} : {})} : {mesher: sw ? C.mesher : "gmsh", ...(sw ? { ...(C.mesher === "swept27" ? {element: "HEX27", n_gauss: 3} : +C.n_gauss === 3 ? {element: "HEX20", n_gauss: 3} : {}), ...(C.sweep === "normal" ? {sweep: "normal"} : {}), ...(C.tips === "wedge" ? {tips: "wedge"} : {})} : {})}),
    ...(isAssembly() ? {joint: j} : {}), ...(j === "conforming" && ["ogrid", "tri"].includes(C.hole_mesh) ? {hole_mesh: C.hole_mesh} : {}),
    ...(C.mid_band ? {mid_band: C.mid_band} : {}), ...(C.web_mesh === "tied" ? {web_mesh: "tied"} : {}), ...(C.module_quarter ? {module_quarter: true} : {})}; }
function caseJSON() { const out = {name: C.name, kind: C.kind, parameters: C.parameters, assembly: C.assembly, web: C.web || null, real: C.real || null, symmetry: C.symmetry || null, mesh_size: C.mesh_size, ...meshKeys(),
  tie: C.tie, self_weight: C.self_weight !== false, material: C.material,
  ...(C.extra_solids ? {extra_solids: C.extra_solids} : {}), ...(C.bars_file ? {bars_file: C.bars_file, mdo: C.mdo || null} : {}),
  supports: C.supports, loads: C.loads.filter(L => L.type === "pretension" || (L.facets && L.facets.length) || (L.edges && L.edges.length) || (L.lines && L.lines.length) || (L.points && L.points.length)).map(L => { const o = Object.assign({}, L); delete o._keep; delete o.with_self_weight; return o; })};
  if (BOLTED.includes(C.kind)) { out.bearing = C.bearing || "unilateral"; if (C.hole_size) out.hole_size = C.hole_size; out.bolt = C.bolt || {model: "discrete", d_b: 10, d_head: 30}; }
  if (isNL()) { const M = C.material, A = C.analysis; out.analysis = {law: A.law, E: M.E_c, nu: M.nu_c, f_t: M.f_ct, f_c: M.f_c, G_F: M.G_F, E_r: M.E_r, f_ru: M.f_ru, A_warp: M.A_warp, A_weft: M.A_weft,
    n_steps: A.n_steps, load_steps: lsOf(), solver: Object.assign({}, SV0, A.solver || {}), tol: A.tol, max_iter: A.max_iter, piece: A.piece, rupture: A.rupture, set: A.set, stop_after: A.stop_after ?? 8}; if (BOLTED.includes(C.kind)) out.analysis.penalty = A.penalty || 10;
    if (A.geometry === "nonlinear") out.analysis.geometry = "nonlinear";
    for (const k of ["contact", "K_nn"]) if (A[k] != null) out.analysis[k] = A[k]; }
  return JSON.stringify(out, null, 1); }
function tables() {
  const by = {}; for (const s of G.solids) by[s.index] = s;
  const cb = (k, d, on) => `<label><input type="checkbox" class="supdir" data-k="${k}" data-d="${d}"${on ? " checked" : ""}> ${d}</label>`;
  $("sup").querySelector("tbody").innerHTML = C.supports.map((s, k) => { const sol = by[s.module];
    const fs = s.edge && sol ? edgeFacets(s.module, s.edge[0], s.edge[1]) : null;
    const fi = !sol ? undefined : s.edge ? (s.facet !== undefined ? s.facet : fs[0]) : s.facet;
    const n = fi === undefined || !sol.normals[fi] ? "" : sol.normals[fi].map(v => v.toFixed(2)).join(", ");   // a facet the shown geometry lacks: no normal
    const nsel = s.edge && fs ? ` <select class="supfacet" data-k="${k}" title="the facet whose normal is n">${fs.map(f => `<option value="${f}"${f === fi ? " selected" : ""}>of facet ${f}</option>`).join("")}</select>` : "";
    const ptx = q => "(" + q.map(v => +(+v).toFixed(1)).join(", ") + ")";
    return `<tr><td>${s.module}</td><td>${s.point ? `point ${ptx(s.point)} on facet ${s.facet}` : s.line ? `line ${ptx(s.line[0])}&ndash;${ptx(s.line[1])} on facet ${s.facet}` : s.edge ? "edge " + s.edge.join("&ndash;") : "facet " + s.facet}</td><td class="dirs">${["x", "y", "z", "n"].map(d => cb(k, d, s.directions.includes(d))).join("")}${s.line ? `<label title="the rig's support: a rigid plate against the facet on a cylinder along the line: the facet presses on it along its normal (one-sided), slides along it freely, and the plate turns freely about the line (nonlinear runs; fesolver.nlrun.hinge_plates). Off: every node of the strip fixed, which holds the facet against turning"><input type="checkbox" class="suphinge" data-k="${k}"${s.hinge ? " checked" : ""}> hinge</label>` : ""}</td><td>${n}${nsel}</td><td><button class="s" onclick="C.supports.splice(${k},1);update()">&times;</button></td></tr>`; }).join("");
  $("sup").querySelectorAll(".supdir").forEach(el => el.onchange = () => { const s = C.supports[+el.dataset.k]; s.directions = ["x", "y", "z", "n"].filter(d => d === el.dataset.d ? el.checked : s.directions.includes(d));
    if (!s.directions.length) C.supports.splice(+el.dataset.k, 1); update(); });
  $("sup").querySelectorAll(".supfacet").forEach(el => el.onchange = () => { C.supports[+el.dataset.k].facet = +el.value; update(); });
  $("sup").querySelectorAll(".suphinge").forEach(el => el.onchange = () => { const s = C.supports[+el.dataset.k]; if (el.checked) s.hinge = true; else delete s.hinge; update(); });
  $("supnote").innerHTML = C.supports.length ? "" : '<span class="bad">no supports yet</span>';
  bcPalette();                                                    // the counters of the palette follow the lists
  const num = (k, f, i, v, step) => `<input type="number" class="ldv" data-k="${k}" data-f="${f}" data-i="${i === null ? "" : i}" step="${step}" value="${+(+v).toPrecision(6)}">`;
  const vec3 = (k, f, v, step) => [0, 1, 2].map(i => num(k, f, i, v[i], step)).join("");
  $("lds").querySelector("tbody").innerHTML = C.loads.map((L, k) => { let val;
    if (L.type === "plan_load") val = `q = ${num(k, "q", null, L.q * 1000, 0.1)} kN/m&sup2;`;
    else if (L.type === "pressure") val = `p = ${num(k, "p", null, L.p, 0.01)} MPa`;
    else if (L.type === "traction") val = `p = ${vec3(k, "p", L.p, 0.01)} MPa`;
    else if (L.type === "edge_load") val = `q = ${vec3(k, "q", L.q, 1)} N/mm`;
    else if (L.type === "displacement") val = `u = ${vec3(k, "u", L.u, 0.01)} mm <span class="dirs">${["x", "y", "z", "n"].map(d => `<label><input type="checkbox" class="ldd" data-k="${k}" data-d="${d}"${(L.directions || []).includes(d) ? " checked" : ""}> ${d}</label>`).join("")}<label><input type="checkbox" class="ldf" data-k="${k}"${(L.scale || "f_ct") === "f_ct" ? " checked" : ""}> stop at f<sub>ct</sub></label><label title="the load of a rigid beam on the facets: a node is pushed only while it has not sagged below the beam, where the structure sags more the beam loses contact and the load goes to the rest (fesolver.nlrun.contact_load)"><input type="checkbox" class="ldu" data-k="${k}"${L.unilateral ? " checked" : ""}> push only</label></span>`;
    else if (L.type === "pretension") val = `F<sub>p</sub> = ${fmt(L.F_p / 1000)} kN per shank`;
    else val = "";
    const typeCell = L.type === "pretension" ? "pretension" : `<select class="ldt" data-k="${k}" title="change the type of this group; it keeps the facets or edges the new type takes">${ALLKINDS.map(t => `<option value="${t}"${t === L.type ? " selected" : ""}>${t.replace("_", " ")}</option>`).join("")}</select>`;
    const chips = (L.facets || []).map(([mm, fi]) => `<span class="chip">m${mm} facet ${fi}<button class="s x ldrm" data-k="${k}" data-m="${mm}" data-f="${fi}" title="remove this facet from the group">&times;</button></span>`).concat(
      (L.edges || []).map(([mm, a_, b_]) => `<span class="chip">m${mm} edge ${Math.min(a_, b_)}&ndash;${Math.max(a_, b_)}<button class="s x ldrm" data-k="${k}" data-m="${mm}" data-a="${a_}" data-b="${b_}" title="remove this edge from the group">&times;</button></span>`)).concat(
      (L.lines || []).map(([mm, fi, a_, b_], i) => `<span class="chip">m${mm} line on facet ${fi}: ${a_.map(v => +v.toFixed(0)).join(", ")} &ndash; ${b_.map(v => +v.toFixed(0)).join(", ")}<button class="s x ldrl" data-k="${k}" data-i="${i}" title="remove this line from the group">&times;</button></span>`)).join("");
    const tools = `<button class="s ldadd" data-k="${k}" title="add the facets and edges selected in the view to this group">+ selection</button><button class="s ldsel" data-k="${k}" title="select the items of this group in the view">select</button>`;
    const on = L.type === "pretension" ? "every bolt" : `${loadOn(L)} ${tools}<br>` + (chips || '<span class="bad">no items yet: select facets or edges and press Enter with this definition, or + selection</span>');
    return `<tr><td>${k}</td><td>${typeCell}</td><td>${val}</td><td>${on}</td><td><button class="s" onclick="C.loads.splice(${k},1);cur={group:null};update()">&times;</button></td></tr>`; }).join("");
  $("lds").querySelectorAll(".ldrm").forEach(el => el.onclick = () => {                         // the list of a group is edited item by item
    const L = C.loads[+el.dataset.k], m = +el.dataset.m;
    if (el.dataset.f !== undefined) L.facets = L.facets.filter(([mm, fi]) => !(mm === m && fi === +el.dataset.f));
    else { const a = +el.dataset.a, b = +el.dataset.b; L.edges = L.edges.filter(([mm, x, y]) => !(mm === m && Math.min(x, y) === Math.min(a, b) && Math.max(x, y) === Math.max(a, b))); }
    if (!(L.facets || []).length && !(L.edges || []).length) L._keep = true; update(); });
  $("lds").querySelectorAll(".ldrl").forEach(el => el.onclick = () => { const L = C.loads[+el.dataset.k], i = +el.dataset.i; L.lines.splice(i, 1); if (L.lines_rel) L.lines_rel.splice(i, 1);
    if (!(L.facets || []).length && !(L.edges || []).length && !L.lines.length) L._keep = true; meshStale(); update(); });
  $("lds").querySelectorAll(".ldadd").forEach(el => el.onclick = () => {
    const k = +el.dataset.k, L = C.loads[k]; let n = 0;
    if (takesFacets(L)) for (const key of sel.faces) { const [m, fi] = key.split("|").map(Number); dropFacet(m, fi); L.facets.push([m, fi]); n++; }
    if (takesEdges(L)) for (const key of sel.edges) { const [m, a, b] = key.split("|").map(Number); dropEdge(m, a, b); L.edges.push([m, a, b]); n++; }
    if (n) { delete L._keep; sel.faces.clear(); sel.edges.clear(); } update();
    $("status").innerHTML = n ? `${n} item${n === 1 ? "" : "s"} added to load group ${k}` : '<span class="bad">nothing selected that this load type takes</span>'; });
  $("lds").querySelectorAll(".ldsel").forEach(el => el.onclick = () => {
    const L = C.loads[+el.dataset.k]; sel.faces.clear(); sel.edges.clear();
    for (const [m, fi] of L.facets || []) sel.faces.add(m + "|" + fi);
    for (const [m, a, b] of L.edges || []) sel.edges.add(m + "|" + Math.min(a, b) + "|" + Math.max(a, b));
    selection(); draw(); $("status").innerHTML = `the items of load group ${el.dataset.k} are selected`; });
  $("lds").querySelectorAll(".ldt").forEach(el => el.onchange = () => {                       // a new type for the group: items the type takes stay, the value converts where the unit allows
    const k = +el.dataset.k, L = C.loads[k], t = el.value; if (t === L.type) return;
    const N = {type: t};
    const sc = L.type === "plan_load" ? L.q : L.type === "pressure" ? L.p : null;              // q [N/mm²] and p [MPa] are the same number
    if (t === "plan_load") N.q = sc !== null ? sc : 0.005; else if (t === "pressure") N.p = sc !== null ? sc : 0.01;
    else if (t === "traction") N.p = sc !== null ? [0, 0, -sc] : [0, 0, -0.01]; else if (t === "edge_load") N.q = [0, 0, -10];
    else { N.u = [0, 0, -1]; N.directions = ["z"]; N.scale = "f_ct"; }
    if (FACETKINDS.includes(t)) N.facets = (L.facets || []).slice(); if (EDGEKINDS.includes(t)) N.edges = (L.edges || []).slice();
    if (takesLines(N) && L.lines) { N.lines = L.lines.slice(); N.lines_rel = (L.lines_rel || []).slice(); }
    if (!(N.facets || []).length && !(N.edges || []).length && !(N.lines || []).length) N._keep = true; C.loads[k] = N; update(); });
  $("lds").querySelectorAll(".ldv").forEach(el => el.onchange = () => { const L = C.loads[+el.dataset.k], f = el.dataset.f, v = +el.value;
    if (el.dataset.i === "") L[f] = f === "q" && L.type === "plan_load" ? v / 1000 : v; else L[f][+el.dataset.i] = v; update(); });
  $("lds").querySelectorAll(".ldd").forEach(el => el.onchange = () => { const L = C.loads[+el.dataset.k]; L.directions = ["x", "y", "z", "n"].filter(d => d === el.dataset.d ? el.checked : (L.directions || []).includes(d)); if (!L.directions.length) L.directions = ["z"]; update(); });
  $("lds").querySelectorAll(".ldf").forEach(el => el.onchange = () => { C.loads[+el.dataset.k].scale = el.checked ? "f_ct" : "none"; update(); });
  $("lds").querySelectorAll(".ldu").forEach(el => el.onchange = () => { if (el.checked) C.loads[+el.dataset.k].unilateral = true; else delete C.loads[+el.dataset.k].unilateral; update(); });
  $("geom").innerHTML = `${G.kind} ${Array.isArray(G.assembly) && !G.assembly.length ? "single module" : "assembly"} of ${G.solids.length} modules (${G.assembly && G.assembly.n_x ? G.assembly.n_x + " &times; " + G.assembly.n_y + " units" : "instruction list"}), ${G.solids.reduce((t, s) => t + s.faces.length, 0)} facets, ${G.pairs.length} ${C.tie === "contact" ? "contact" : "bonded"} interface pairs${G.bolts && G.bolts.length ? ", " + G.bolts.length + " bolts" : ""}, volume ${fmt(G.solids.reduce((t, s) => t + s.volume, 0) / 1e6)} L<br>` +
    `design a = ${fmt(G.parameters.a)}, b = ${fmt(G.parameters.b)}, c = ${fmt(G.parameters.c)} (flat c = ${fmt(G.flat_c)}), e<sub>x</sub> = ${fmt(G.parameters.e_x)}, e<sub>y</sub> = ${fmt(G.parameters.e_y)}, &gamma; = ${fmt(G.parameters.gamma)}, h = ${fmt(G.parameters.h)}` +
    (G.stale ? '<br><span class="bad">the parameters differ from this geometry: press "build geometry" (server) or rebuild the page from the notebook</span>' : "");
  $("geomnote").innerHTML = G.stale ? '<span class="bad">' + (live ? "rebuilding …" : `no server at ${SERVER || location.origin}: run the first notebook cell or <code>python -m fesolver.server</code>, the page reconnects by itself`) + '</span>' : `${G.solids.length} modules, ${G.pairs.length} ${C.tie === "contact" ? "contact" : "bonded"} pairs${G.bolts && G.bolts.length ? ", " + G.bolts.length + " bolts" : ""}`;
  $("json").value = caseJSON();
  $("py").textContent = `from fesolver.run import run_case\ncase = ${caseJSON().replace(/\n */g, " ")}\nresults = run_case(case, "outputs")   # writes outputs/${C.name}_results.json and the explorer page`;
}
let saveTimer = null;
function update() { prune(); readInputs(); tables(); selection(); draw(); lawUI();
  if (live) { clearTimeout(saveTimer); saveTimer = setTimeout(() => api("/case", {method: "POST", headers: {"Content-Type": "application/json"}, body: caseJSON()}).catch(() => {}), 800); } }   // the model of the page survives a reload

// ---- tabs: pre-processing and post-processing ----------------------------------------------------
let POSTMODE = "post";                                           // the post-processing tab last shown: "post" (plots) or "iso"
function showTab(t, quiet, explicit) {                           // pre, post (plots) or iso; opening a run keeps the post tab in view
  if (t === "post" && !explicit) t = POSTMODE;
  if (t !== "pre") POSTMODE = t;
  $("page-pre").hidden = t !== "pre"; $("page-post").hidden = t === "pre";
  for (const k of ["pre", "post", "iso"]) $("tab" + k).classList.toggle("active", k === t);
  document.body.classList.toggle("post-iso", t === "iso");
  if (t === "iso") requestAnimationFrame(fitIso);
  if (!quiet && window.parent !== window && window.parent.__appTab) window.parent.__appTab(t === "pre" ? "pre" : "post"); }
function fitIso() {                                              // the 3D view of the iso tab fills the visible height (of the notebook output when in a widget)
  if (!document.body.classList.contains("post-iso")) return;
  const cv = document.getElementById("x_v3"); if (!cv) return;
  let vh = window.innerHeight; try { if (window.parent !== window && window.parent.innerHeight) vh = Math.min(vh, window.parent.innerHeight); } catch (e) {}
  const top = cv.getBoundingClientRect().top + window.scrollY;                 // from the top of the page; the title bar above the job list scrolls away
  const hd = document.querySelector("body>header"), skip = hd && !document.body.classList.contains("embed") ? hd.offsetHeight : 0;
  const h = Math.max(420, Math.round(vh - (top - skip) - 18));
  document.body.style.setProperty("--isoh", h + "px"); }
window.addEventListener("resize", () => requestAnimationFrame(fitIso));
function showSolution(data, label, link, switchTab = true) {      // mounts a results record in the post-processing tab (and opens it)
  $("results").hidden = false; mountExplorer(data);
  const fi = document.getElementById("x_cmpfiles"); if (fi) fi.hidden = true;            // here the comparison is filled from the job list, never from files
  if (window.__explorer && window.__explorer.compare) window.__explorer.compare.draw();
  const meta = data.meta || {};
  $("restitle").innerHTML = `<b>${label}</b>` + (meta.note ? ` <span class="note">${meta.note}</span>` : "") + (meta.date ? ` <span class="note">(${meta.date})</span>` : "");
  $("postbadge").textContent = label; $("postbadge").classList.remove("off");
  $("postnote").textContent = "";
  if (link) { $("reslink").href = link; $("reslink").hidden = false; } else $("reslink").hidden = true;
  if (switchTab) showTab("post");
  requestAnimationFrame(fitIso);
}
// ---- compare curves: the force against the deflection of runs, tests and references (fesolver/curves.py) ----------
const CV = {data: null, runs: new Set(), refs: new Set(), sel: new Set(), pending: []};   // sel: the curves whose maximum is shown (a click on the curve or its name)
const CVCOL = ["#00549f", "#cc071e", "#57ab27", "#f6a800", "#612158", "#0098a1", "#e30066", "#7a6f00", "#5f8fd0", "#a25b00"];
async function loadCurves() { if (!live) return; $("cvnote").textContent = "reading the curves …";
  try { const r = await api("/curves"); const d = await r.json(); if (!r.ok || d.error) throw new Error(d.error || r.statusText); CV.data = d; }
  catch (e) { $("cvnote").innerHTML = '<span class="bad">' + e.message + "</span>"; return; }
  $("cvnote").textContent = `${CV.data.runs.length} runs with a curve; click a curve or its line in the legend to show its maximum, a name or an axis title to rename it ($...$ in italic as in LaTeX); a step above the residual limit (${100 * CV.data.converged} %) is drawn hollow`;
  for (const n of CV.pending.splice(0)) tickCurve(n); renderCurves(); }
function tickCurve(name) {                                           // a run opened in post-processing: its curve, its tests and its references ticked
  if (!CV.data) { CV.pending.push(name); return; }
  const r = CV.data.runs.find(x => x.name === name); if (!r) return;
  if (!CV.runs.has(r.id)) { CV.runs.add(r.id); for (const x of CV.data.references[r.group] || []) if (["test", "mean", "atena"].includes(x.source)) CV.refs.add(x.id); }
  renderCurves(); }
async function editCurves(action, body) {                         // a change of the groups: the server saves it in curve_groups.json and answers the new listing
  try { const r = await api("/curves/edit", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(Object.assign({action}, body))});
    const d = await r.json(); if (!r.ok || d.error) throw new Error(d.error || r.statusText); CV.data = d; renderCurves(); return true; }
  catch (e) { $("cvnote").innerHTML = '<span class="bad">' + e.message + "</span>"; return false; } }
const esc = t => String(t).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
function renderCurves() {
  const D = CV.data; if (!D) return;
  const order = [...(D.order || Object.keys(D.groups)), ""], titles = Object.assign({"": "not grouped"}, D.groups);
  const sub = t => `<div class="note" style="margin-top:3px;font-weight:600">${t}</div>`;
  const opts = cur => order.map(g => `<option value="${g}"${g === (cur || "") ? " selected" : ""}>${esc(titles[g])}</option>`).join("");
  const box = (set, x, extra, tail) => `<div style="display:flex;align-items:center;gap:4px"><label style="flex:1;min-width:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis" title="${esc(x.label)}"><input type="checkbox" data-cv="${x.id}" data-set="${set}"${CV[set].has(x.id) ? " checked" : ""}> ${texHTML(x.label)}${extra || ""}</label>${tail || ""}</div>`;
  const html = order.map(g => {
    const runs = D.runs.filter(r => (r.group || "") === g), R = D.references[g] || [], exp = R.filter(x => ["test", "mean"].includes(x.source)), oth = R.filter(x => !["test", "mean"].includes(x.source));
    if (g === "" && !runs.length) return "";
    const empty = !runs.length && !R.length;
    const head = g === "" ? `<b>not grouped</b> <span class="note">choose a group for each run</span>` :
      `<div style="display:flex;gap:4px;align-items:center"><input class="cvtitle" data-g="${g}" value="${esc(titles[g])}" title="the title of the group: edit it and press Enter" style="flex:1;font-weight:700;border:1px solid transparent;background:transparent;padding:1px 2px">` +
      (empty ? `<button class="s" data-gdel="${g}" title="delete this empty group">&times;</button>` : "") + `</div>`;
    const rm = x => `<button class="s" data-rm="${x.id}" data-isimp="${x.imported ? 1 : ""}" title="${x.imported ? "remove this imported curve" : "remove from the list (its data stays, show it again below)"}">&times;</button>`;
    const nh = (D.hidden || {})[g] || [];
    return `<div style="margin:0 0 10px;padding-bottom:6px;border-bottom:1px solid #e3e7ec">${head}` +
      sub("simulations of this solver") + (runs.length ? runs.map(r => box("runs", r, ` <span class="note">${r.law || ""}${r.done ? "" : ", running"}${r.dropped ? `, ${r.dropped} points without equilibrium left out` : ""}${r.cut ? `, last ${r.cut.steps} steps cut` : ""}</span>`, `<select data-assign="${esc(r.name)}" title="move this run to another group" style="max-width:96px;font-size:11px">${opts(g)}</select><button class="s" data-rmrun="${esc(r.name)}" title="remove this run: its files go to simulations/_removed/">&times;</button>`)).join("") : '<div class="note">none yet: move a run here with its group selector</div>') +
      (g === "" ? "" : sub("experiments") + (exp.length ? exp.map(x => box("refs", x, "", rm(x))).join("") : '<div class="note">no experiments of this specimen yet</div>') +
        (oth.length ? sub("other simulations") + oth.map(x => box("refs", x, "", rm(x))).join("") : "") +
        (nh.length ? `<div class="note"><a href="#" data-unhide="${g}">show ${nh.length} removed</a></div>` : "") +
        `<div class="row" style="margin:3px 0 0;gap:4px"><button class="s" data-imp="${g}" data-kind="experiment">add experiment</button><button class="s" data-imp="${g}" data-kind="simulation">add simulation</button></div><div data-impbox="${g}"></div>`) + "</div>"; }).join("");
  $("cvlist").innerHTML = `<div class="row" style="margin:0 0 8px;gap:4px"><input id="cvnewg" type="text" placeholder="title of a new group, e.g. WB2.0 module" style="flex:1;min-width:0"><button class="s" id="cvaddg">new group</button></div>` + html +
    `<div class="note">saved in ${esc(D.config || "curve_groups.json")}</div>`;
  $("cvlist").querySelectorAll("input[data-cv]").forEach(el => el.onchange = () => { CV[el.dataset.set][el.checked ? "add" : "delete"](el.dataset.cv); drawCurves(); });
  $("cvlist").querySelectorAll("input.cvtitle").forEach(el => { el.onfocus = () => el.style.borderColor = "#9db7d6"; el.onblur = () => { el.style.borderColor = "transparent"; if (el.value.trim() && el.value !== titles[el.dataset.g]) editCurves("rename", {id: el.dataset.g, title: el.value.trim()}); };
    el.onkeydown = e => { if (e.key === "Enter") { el.style.borderColor = "transparent"; if (el.value.trim() && el.value !== titles[el.dataset.g]) editCurves("rename", {id: el.dataset.g, title: el.value.trim()}); }
      if (e.key === "Escape") { el.value = titles[el.dataset.g]; el.blur(); } }; });
  $("cvlist").querySelectorAll("[data-gdel]").forEach(b => b.onclick = () => editCurves("delete", {id: b.dataset.gdel}));
  const sure = (b, go) => { if (b.dataset.sure === "1") return go(); b.dataset.sure = "1"; b.textContent = "remove?"; b.classList.add("red");   // a second click within 4 s
    setTimeout(() => { if (b.isConnected) { b.dataset.sure = ""; b.innerHTML = "&times;"; b.classList.remove("red"); } }, 4000); };
  $("cvlist").querySelectorAll("[data-rm]").forEach(b => b.onclick = () => sure(b, () => { CV.refs.delete(b.dataset.rm); editCurves(b.dataset.isimp ? "remove" : "hide", {id: b.dataset.rm}); }));
  $("cvlist").querySelectorAll("[data-unhide]").forEach(a => a.onclick = ev => { ev.preventDefault(); editCurves("unhide", {group: a.dataset.unhide}); });
  $("cvlist").querySelectorAll("select[data-assign]").forEach(el => el.onchange = () => editCurves("assign", {run: el.dataset.assign, group: el.value}));
  $("cvlist").querySelectorAll("[data-rmrun]").forEach(b => b.onclick = () => sure(b, () => removeRun(b.dataset.rmrun)));
  $("cvlist").querySelectorAll("button[data-imp][data-kind]").forEach(b => b.onclick = () => importForm(b.dataset.imp, b.dataset.kind));
  const add = () => { const t = $("cvnewg").value.trim(); if (t) editCurves("add", {title: t}); };
  $("cvaddg").onclick = add; $("cvnewg").onkeydown = e => { if (e.key === "Enter") add(); };
  drawCurves(); }
function parseTable(text) {                                         // a measured curve from a text export: the separator, the decimal comma and the header found by themselves
  const lines = text.split(/\r?\n/).filter(l => l.trim());
  const score = sep => { const n = lines.slice(-30).map(l => l.trim().split(sep).length); return Math.min(...n) > 1 && n.every(k => k === n[0]) ? n[0] : 0; };
  const sep = ["\t", ";", /\s+/, ","].find(s_ => score(s_) > 1) || /\s+/, dec = sep !== "," && /\d,\d/.test(lines.slice(-10).join(" "));   // a comma separates columns only when nothing else does: else it is the decimal comma
  const num = v => { v = v.trim().replace(/^"|"$/g, ""); if (dec) v = v.replace(/\./g, "").replace(",", "."); const x = Number(v); return v !== "" && isFinite(x) ? x : NaN; };
  const rows = [], head = [];
  for (const l of lines) { const p = l.trim().split(sep), v = p.map(num); if (v.filter(isFinite).length >= 2 && v.filter(isFinite).length >= p.length - 1) rows.push(v); else if (!rows.length) head.push(p.map(x => x.trim().replace(/^"|"$/g, ""))); }
  const nc = rows.length ? Math.max(...rows.map(r => r.length)) : 0, names = Array.from({length: nc}, (_, k) => { const h = head.length ? head[head.length - 1][k] : ""; return h ? `${k + 1}: ${h}` : `column ${k + 1}`; });
  return {rows, names}; }
function importForm(g, kind) {                                      // under the group: a file, its two columns, the unit of the force; then the curve goes to curve_groups.json
  const box = document.querySelector(`[data-impbox="${g}"]`); if (!box) return;
  box.innerHTML = `<div style="margin:4px 0;padding:6px;border:1px solid #d5dde6;border-radius:4px;background:#f7f9fb">
    <div class="note">${kind === "experiment" ? "a measured curve" : "a curve of another simulation"} from a text file (csv, txt, catman or testXpert export)</div>
    <input type="file" class="impfile" accept=".csv,.txt,.dat,.tsv,text/plain" style="max-width:100%">
    <div class="impcols" hidden><label class="f"><span>name</span><input class="implabel" type="text" style="width:100%"></label>
     <div class="row" style="gap:4px"><label class="f"><span>deflection w [mm]</span><select class="impx" style="max-width:150px"></select></label><label class="f"><span>force F</span><select class="impy" style="max-width:150px"></select></label>
     <label class="f"><span>unit of F</span><select class="impu"><option value="1">N</option><option value="1000" selected>kN</option><option value="1000000">MN</option></select></label></div>
     <label><input type="checkbox" class="impabs" checked> absolute values (a machine that records compression as negative)</label>
     <div class="row" style="gap:4px"><button class="s impgo">add</button><button class="s impno">cancel</button><span class="note impinfo"></span></div></div></div>`;
  const q = c => box.querySelector("." + c); let T = null, file = "";
  q("impno").onclick = () => { box.innerHTML = ""; };
  q("impfile").onchange = ev => { const f = ev.target.files[0]; if (!f) return; file = f.name; const rd = new FileReader();
    rd.onload = () => { T = parseTable(rd.result); if (!T.rows.length) { q("impinfo").textContent = "no numbers found in this file"; q("impcols").hidden = false; return; }
      const o = T.names.map((n, k) => `<option value="${k}">${esc(n)}</option>`).join(""); q("impx").innerHTML = o; q("impy").innerHTML = o;
      const fi = T.names.findIndex(n => /kn|force|kraft|\bf\b|load/i.test(n)), wi = [/mitte|midspan|deflect|durchb|\bw\b/i, /weg|disp|mm/i].map(re => T.names.findIndex(n => re.test(n))).find(k => k >= 0) ?? -1;   // the deflection at midspan before any length
      q("impx").value = String(wi >= 0 ? wi : 0); q("impy").value = String(fi >= 0 ? fi : Math.min(1, T.names.length - 1)); if (fi >= 0 && !/kn/i.test(T.names[fi])) q("impu").value = "1";
      q("implabel").value = (kind === "experiment" ? "experiment " : "") + f.name.replace(/\.[^.]+$/, ""); q("impcols").hidden = false; q("impinfo").textContent = `${T.rows.length} rows, ${T.names.length} columns`; };
    rd.readAsText(f, "latin1"); };
  q("impgo").onclick = async () => { if (!T || !T.rows.length) return; const xi = +q("impx").value, yi = +q("impy").value, u = +q("impu").value, ab = q("impabs").checked;
    let P = T.rows.map(r => [r[xi], r[yi] * u]).filter(p => isFinite(p[0]) && isFinite(p[1])); if (ab) P = P.map(([w, F]) => [Math.abs(w), Math.abs(F)]);
    const k = Math.max(1, Math.floor(P.length / 400)); P = P.filter((_, i) => i % k === 0);
    if (await editCurves("import", {group: g, kind, label: q("implabel").value || file, file, w: P.map(p => p[0]), F: P.map(p => p[1])})) {
      const added = (CV.data.references[g] || []).filter(x => x.imported).pop(); if (added) { CV.refs.add(added.id); renderCurves(); } } }; }
function niceTicks(lo, hi) { const raw = (hi - lo) / 6, p = 10 ** Math.floor(Math.log10(raw || 1)), st = [1, 2, 2.5, 5, 10].map(k => k * p).find(k => k >= raw) || p; const t = []; for (let v = Math.ceil(lo / st) * st; v <= hi + 1e-9 * st; v += st) t.push(+v.toPrecision(10)); return t; }
const CVG = {W: 900, H: 400, L: 64, R: 16, T: 14, B: 46};             // the frame of the chart in its own units
const EXPDASH = ["", "7 3", "1.6 2.6", "9 3 2 3", "13 4", "4 2", "9 2 2 2 2 2"], EXPSYM = ["circle", "square", "triangle", "diamond", "tri-down", "cross", "plus"];
function symbol(kind, x, y, r, col, fill) {                         // the symbol of an experiment: open in the curve, filled at its maximum
  const f = fill ? col : "#fff", a = `fill="${f}" stroke="${col}" stroke-width="1.3"`;
  if (kind === "square") return `<rect x="${(x - r * 0.85).toFixed(1)}" y="${(y - r * 0.85).toFixed(1)}" width="${(1.7 * r).toFixed(1)}" height="${(1.7 * r).toFixed(1)}" ${a}/>`;
  if (kind === "triangle") return `<polygon points="${x},${(y - r * 1.1).toFixed(1)} ${(x + r).toFixed(1)},${(y + r * 0.75).toFixed(1)} ${(x - r).toFixed(1)},${(y + r * 0.75).toFixed(1)}" ${a}/>`;
  if (kind === "tri-down") return `<polygon points="${x},${(y + r * 1.1).toFixed(1)} ${(x + r).toFixed(1)},${(y - r * 0.75).toFixed(1)} ${(x - r).toFixed(1)},${(y - r * 0.75).toFixed(1)}" ${a}/>`;
  if (kind === "diamond") return `<polygon points="${x},${(y - r * 1.2).toFixed(1)} ${(x + r).toFixed(1)},${y} ${x},${(y + r * 1.2).toFixed(1)} ${(x - r).toFixed(1)},${y}" ${a}/>`;
  if (kind === "cross") return `<path d="M${x - r},${y - r}L${x + r},${y + r}M${x - r},${y + r}L${x + r},${y - r}" stroke="${col}" stroke-width="1.8"/>`;
  if (kind === "plus") return `<path d="M${x - r * 1.2},${y}L${x + r * 1.2},${y}M${x},${y - r * 1.2}L${x},${y + r * 1.2}" stroke="${col}" stroke-width="1.8"/>`;
  return `<circle cx="${x}" cy="${y}" r="${r}" ${a}/>`; }
const TEXSYM = {Delta: "Δ", delta: "δ", varepsilon: "ε", epsilon: "ϵ", sigma: "σ", tau: "τ", mu: "μ", gamma: "γ", alpha: "α", beta: "β", theta: "θ", kappa: "κ", lambda: "λ", phi: "φ", eta: "η", nu: "ν", rho: "ρ", omega: "ω", pm: "±", times: "×", cdot: "·", le: "≤", ge: "≥", infty: "∞", circ: "°"};
async function removeRun(n) {                                        // a run off every list: its files to simulations/_removed/
  try { const r = await api("/runs/remove", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({name: n})}); const d = await r.json(); if (!r.ok || d.error) throw new Error(d.error || r.statusText);
    CV.data = d; CV.runs.delete("run:" + n); CV.sel.delete("run:" + n); renderCurves(); await listRuns(); const msg = `${n} removed: its files are in simulations/_removed/`; $("cvnote").textContent = msg; $("postnote").textContent = msg; }
  catch (e) { $("cvnote").innerHTML = '<span class="bad">' + e.message + "</span>"; } }
function texRender(t, html) {                                         // a text in the notation of LaTeX: $...$ in italic, \Delta and the like as their letters, _x and ^x (or _{..}, ^{..}) lowered and raised; SVG for the chart, HTML for the menu
  const it = x => x ? (html ? `<i>${esc(x)}</i>` : `<tspan font-style="italic">${esc(x)}</tspan>`) : "", sh = (sub, x) => html ? (sub ? `<sub>${x}</sub>` : `<sup>${x}</sup>`) : `<tspan baseline-shift="${sub ? "sub" : "super"}" font-size="72%">${x}</tspan>`;
  const out = []; String(t).split("$").forEach((part, i) => {
    const p = part.replace(/\\([A-Za-z]+)/g, (m, n) => TEXSYM[n] !== undefined ? TEXSYM[n] : m).replace(/\\mathrm\{([^}]*)\}/g, "\u0001$1\u0002");
    if (i % 2 === 0) { out.push(esc(p.replace(/[\u0001\u0002]/g, ""))); return; }
    const run = x => x.split(/(\u0001[^\u0002]*\u0002)/).map(y => y.startsWith("\u0001") ? esc(y.slice(1, -1)) : it(y)).join("");
    const re = /([_^])(\{[^}]*\}|.)/g; let k = 0, m;
    while ((m = re.exec(p))) { out.push(run(p.slice(k, m.index))); out.push(sh(m[1] === "_", run(m[2].replace(/^\{|\}$/g, "")))); k = re.lastIndex; }
    out.push(run(p.slice(k))); });
  return out.join(""); }
const texSVG = t => texRender(t, false), texHTML = t => texRender(t, true);
function editInPlace(el, value, commit) {                            // a field over the text that was clicked: Enter keeps it, Esc leaves it, empty brings back the default
  const host = $("cvplot"); host.style.position = "relative"; const b = el.getBoundingClientRect(), h = host.getBoundingClientRect();
  const inp = document.createElement("input"); inp.type = "text"; inp.value = value; inp.title = "Enter: keep, Esc: cancel, empty: the default; $...$ in italic, _ and ^ for indices, \\Delta for Δ";
  const w = Math.max(220, Math.min(560, b.width + 80));
  Object.assign(inp.style, {position: "absolute", left: Math.max(0, Math.min(h.width - w, b.left - h.left + b.width / 2 - w / 2)) + "px", top: Math.max(0, b.top - h.top + b.height / 2 - 14) + "px",
    width: w + "px", zIndex: 20, font: '15px "LM Roman", serif', padding: "3px 6px", border: "1px solid #6a93c9", borderRadius: "3px", boxShadow: "0 2px 8px rgba(0,0,0,.18)"});
  host.appendChild(inp); inp.focus(); inp.select(); let done = false;
  const end = keep => { if (done) return; done = true; inp.remove(); if (keep && inp.value !== value) commit(inp.value); };
  inp.onkeydown = e => { if (e.key === "Enter") end(true); if (e.key === "Escape") end(false); }; inp.onblur = () => end(true); }
function drawCurves() {
  const D = CV.data, svg = $("cvchart"); if (!D) return;
  const all = [...D.runs.filter(r => CV.runs.has(r.id)), ...Object.values(D.references).flat().filter(x => CV.refs.has(x.id) && x.F.length)];
  // the style of every curve: simulations of this solver in colours with their steps, the experiments in grey, each its own line and symbol, the mean black, other simulations dashed
  let k = 0, e = 0;
  const S = all.map(c => { const run = c.source === "run", deck = c.source === "deckrun", exp = c.source === "test", mean = c.source === "mean";
    const st = {c, run, deck, exp, col: run || deck ? CVCOL[k++ % CVCOL.length] : exp ? ["#555c66", "#7d8590", "#3a4048", "#99a1ab"][Math.floor(e / EXPSYM.length) % 4] : "#222",
      dash: c.source === "atena" ? "8 4" : deck ? "5 3" : exp ? EXPDASH[e % EXPDASH.length] : "", wd: run || mean ? 2 : exp ? 1.3 : 1.6, sym: exp ? EXPSYM[e % EXPSYM.length] : run ? "circle" : null};
    if (exp) e++; return st; });
  // the legend in the plot: a column in the upper left corner; the chart grows with it and the force axis keeps the curves below it
  const rowH = 17, legH = S.length * rowH + 10, legW = Math.min(520, 52 + 6.6 * Math.max(...S.map(st => (st.c.label + (st.run && st.c.law ? " (" + st.c.law + ")" : "")).length)));
  const W = CVG.W, H = CVG.H + Math.max(0, legH - 90), L = CVG.L, R = CVG.R, T = CVG.T, B = CVG.B;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  if (!all.length) { svg.setAttribute("viewBox", `0 0 ${W} ${CVG.H}`); svg.innerHTML = `<text x="${W / 2}" y="${CVG.H / 2}" text-anchor="middle" fill="#8a94a0" font-size="14">tick a simulation or an experiment</text>`; $("cvlegend").innerHTML = ""; return; }
  const Fmax = Math.max(...all.map(c => Math.max(...c.F))), kN = Fmax > 3000, fs = kN ? 1e-3 : 1, unit = kN ? "kN" : "N", plotH = H - T - B;
  const v = {x0: 0, x1: Math.max(...all.map(c => Math.max(...c.w))) * 1.04 || 1, y0: 0, y1: Math.max(Fmax * fs * 1.08, Fmax * fs / Math.max(0.35, 1 - (legH + 18) / plotH)) || 1};
  const X = x => L + (W - L - R) * (x - v.x0) / (v.x1 - v.x0), Y = y => H - B - plotH * (y - v.y0) / (v.y1 - v.y0);
  let g = `<defs><clipPath id="cvclip"><rect x="${L}" y="${T}" width="${W - L - R}" height="${plotH}"/></clipPath></defs>`;
  for (const t of niceTicks(v.x0, v.x1)) g += `<line x1="${X(t)}" x2="${X(t)}" y1="${T}" y2="${H - B}" stroke="#eef1f4"/><text x="${X(t)}" y="${H - B + 16}" text-anchor="middle" font-size="14" fill="#222">${t}</text>`;
  for (const t of niceTicks(v.y0, v.y1)) g += `<line x1="${L}" x2="${W - R}" y1="${Y(t)}" y2="${Y(t)}" stroke="#eef1f4"/><text x="${L - 6}" y="${Y(t) + 4}" text-anchor="end" font-size="14" fill="#222">${t}</text>`;
  g += `<rect x="${L}" y="${T}" width="${W - L - R}" height="${plotH}" fill="none" stroke="#555"/>`;
  const groups = new Set(all.map(c => c.group)), coupT = [...groups].every(x => x === "coupon_tension");
  const axKey = [...groups].sort().join("+") || "default", AX = (D.axes || {})[axKey] || {};
  const axX = AX.x || (coupT ? "elongation $\\Delta l$ of the 300 mm gauge length [mm]" : "deflection $w$ [mm]"), axY = AX.y || `force $F$ [${unit}]`;
  CV.axes = {key: axKey, x: axX, y: axY, xDefault: !AX.x, yDefault: !AX.y};
  g += `<text data-axis="x" x="${(L + W - R) / 2}" y="${H - 8}" text-anchor="middle" font-size="15" style="cursor:text"><title>click to rename this axis</title>${texSVG(axX)}</text>` +
    `<text data-axis="y" transform="translate(16 ${(T + H - B) / 2}) rotate(-90)" text-anchor="middle" font-size="15" style="cursor:text"><title>click to rename this axis</title>${texSVG(axY)}</text><g clip-path="url(#cvclip)">`;
  const peaks = [];
  for (const st of S) { const c = st.c;
    const pts = (c.w[0] > 0 && (st.run || st.deck) ? `${X(0).toFixed(1)},${Y(0).toFixed(1)} ` : "") + c.w.map((w, i) => `${X(w).toFixed(1)},${Y(c.F[i] * fs).toFixed(1)}`).join(" ");
    const on = CV.sel.has(c.id);
    g += `<polyline points="${pts}" fill="none" stroke="${st.col}" stroke-width="${st.wd + (on ? 0.8 : 0)}"${st.dash ? ` stroke-dasharray="${st.dash}"` : ""} stroke-linejoin="round"/>` +
      `<polyline data-cvsel="${c.id}" points="${pts}" fill="none" stroke="transparent" stroke-width="12" style="pointer-events:stroke;cursor:pointer"><title>${esc(c.label)}: click to ${on ? "hide" : "show"} its maximum</title></polyline>`;
    if (st.run) c.w.forEach((w, i) => { const bad = (c.resid[i] || 0) > D.converged; g += `<circle data-cvsel="${c.id}" style="cursor:pointer" cx="${X(w).toFixed(1)}" cy="${Y(c.F[i] * fs).toFixed(1)}" r="3" fill="${bad ? "#fff" : st.col}" stroke="${st.col}" stroke-width="1.2"><title>${esc(c.label)}: w ${w.toFixed(2)} mm, F ${(c.F[i] * fs).toFixed(kN ? 2 : 0)} ${unit}, residual ${(100 * (c.resid[i] || 0)).toFixed(1)} %</title></circle>`; });
    if (st.exp) { const n = 7, wm = Math.max(...c.w);                // the symbol of an experiment every seventh of its deflection, so that two experiments differ also where their lines cross
      for (let j = 1; j <= n; j++) { const wt = wm * (j - 0.5) / n, i = c.w.findIndex(w => w >= wt); if (i >= 0) g += symbol(st.sym, +X(c.w[i]).toFixed(1), +Y(c.F[i] * fs).toFixed(1), 3.6, st.col, false); } }
    const ok = c.F.map((_, i) => !c.resid || (c.resid[i] || 0) <= D.converged), cand = c.F.map((f, i) => ok[i] ? f : -Infinity), pk = cand.indexOf(Math.max(...cand));   // a simulation: the largest force of a step in equilibrium
    if (pk >= 0 && isFinite(cand[pk]) && on) peaks.push({w: c.w[pk], F: c.F[pk] * fs, col: st.col, sym: st.sym || "circle"}); }
  g += "</g>";
  // the maxima of the clicked curves as in the WCCM figures: a marker, dashed guides to both axes, F above its guide at the left axis, w right of its guide at the bottom, stacked where they would overlap
  const fF = x => x.toFixed(kN ? 1 : 0) + " " + unit, fw = x => x.toFixed(1) + " mm", yl = [], rows = [], halo = `font-weight="600" stroke="#fff" stroke-width="3" paint-order="stroke"`;
  for (const p of peaks) { const px = X(p.w), py = Y(p.F); if (px < L || px > W - R || py < T || py > H - B) continue;
    g += `<line x1="${L}" x2="${px.toFixed(1)}" y1="${py.toFixed(1)}" y2="${py.toFixed(1)}" stroke="${p.col}" stroke-width="1" stroke-dasharray="4 3" opacity="0.85"/><line x1="${px.toFixed(1)}" x2="${px.toFixed(1)}" y1="${py.toFixed(1)}" y2="${H - B}" stroke="${p.col}" stroke-width="1" stroke-dasharray="4 3" opacity="0.85"/>`;
    g += symbol(p.sym, +px.toFixed(1), +py.toFixed(1), 4.8, p.col, true); }
  for (const p of [...peaks].sort((a, b) => b.F - a.F)) { const px = X(p.w); let y = Y(p.F) - 4; if (px < L || px > W - R || y < T || y > H - B) continue;
    for (const q of yl) if (Math.abs(q - y) < 13) y = q + 13;            // below the label above it
    yl.push(y); g += `<text x="${L + 4}" y="${y.toFixed(1)}" font-size="13.5" fill="${p.col}" ${halo}>${fF(p.F)}</text>`; }
  for (const p of [...peaks].sort((a, b) => a.w - b.w)) { const x = X(p.w) + 4, t = fw(p.w), tw = 7 * t.length; if (x - 4 < L || x > W - R) continue;
    let r = 0; while (rows[r] && rows[r].some(([a, b]) => x < b + 6 && x + tw > a - 6)) r++;   // the lowest row where it fits
    (rows[r] = rows[r] || []).push([x, x + tw]); g += `<text x="${x.toFixed(1)}" y="${(H - B - 5 - 13 * r).toFixed(1)}" font-size="13.5" fill="${p.col}" ${halo}>${t}</text>`; }
  // the legend: one row per curve, its line, its dash and its symbol
  const lx = L + 10, ly = T + 8;
  S.forEach((st, i) => { const y = ly + 5 + rowH * (i + 0.5), x0 = lx + 8, on = CV.sel.has(st.c.id);
    g += `<g data-cvsel="${st.c.id}" style="cursor:pointer"><title>click to ${on ? "hide" : "show"} the maximum of this curve</title><rect x="${x0 - 4}" y="${y - rowH / 2}" width="38" height="${rowH}" fill="transparent"/>` +
      `<line x1="${x0}" x2="${x0 + 30}" y1="${y}" y2="${y}" stroke="${st.col}" stroke-width="${Math.max(1.6, st.wd)}"${st.dash ? ` stroke-dasharray="${st.dash}"` : ""}/>` + (st.sym ? symbol(st.sym, x0 + 15, y, 3.6, st.col, st.run) : "") + `</g>` +
      `<text data-lab="${st.c.id}" x="${x0 + 38}" y="${y + 4.5}" font-size="14" fill="#222"${on ? ' font-weight="700"' : ""} stroke="#fff" stroke-width="3" paint-order="stroke" style="cursor:text"><title>click to rename this curve</title>${texSVG(st.c.label)}${st.run && st.c.law ? " (" + esc(st.c.law) + ")" : ""}</text>`; });
  svg.innerHTML = g;
  svg.querySelectorAll("[data-cvsel]").forEach(el => el.onclick = () => { const id = el.dataset.cvsel; CV.sel.has(id) ? CV.sel.delete(id) : CV.sel.add(id); drawCurves(); });
  svg.querySelectorAll("[data-lab]").forEach(el => el.onclick = () => { const c = all.find(x => x.id === el.dataset.lab); if (c) editInPlace(el, c.label, t => editCurves("label", {id: c.id, label: t})); });
  svg.querySelectorAll("[data-axis]").forEach(el => el.onclick = () => { const z = el.dataset.axis; editInPlace(el, CV.axes[z], t => editCurves("axis", {key: CV.axes.key, [z]: t})); });
  $("cvlegend").innerHTML = groups.size > 1 ? '<span class="bad">curves of different specimens on one chart</span>' : ""; }
(function menuWindow() {                                              // the menu of the comparison as a window of its own: moved by its bar, sized by any edge or corner, kept in this browser; the chart stays in the page
  const P = $("cvmenu"), wrap = $("cvwrap"), plot = $("cvplot"), KEY = "fesolver.cvmenu";
  const store = st => { try { localStorage.setItem(KEY, JSON.stringify(st)); } catch (e) {} };
  const load = () => { try { return JSON.parse(localStorage.getItem(KEY) || "null"); } catch (e) { return null; } };
  for (const d of ["n", "s", "e", "w", "ne", "nw", "se", "sw"]) { const h = document.createElement("div"); h.className = "cvgrip"; h.dataset.d = d; h.hidden = !["e", "s", "se"].includes(d); P.appendChild(h); }
  const DKEY = "fesolver.cvmenu.docked", list = $("cvlist");
  const dockSize = (w, h) => { w = Math.max(240, Math.min(w, wrap.getBoundingClientRect().width - 320)); h = Math.max(200, h);   // the docked menu: the width of its column, the height of its list
    wrap.style.gridTemplateColumns = `${Math.round(w)}px minmax(0,1fr)`; list.style.maxHeight = Math.round(h - $("cvmhead").getBoundingClientRect().height - 6) + "px"; P._dock = {w, h}; };
  try { const d0 = JSON.parse(localStorage.getItem(DKEY) || "null"); if (d0) setTimeout(() => dockSize(d0.w, d0.h), 0); } catch (e) {}
  const css = document.createElement("style"); css.textContent = `#cvmenu.cvwindow{position:fixed;z-index:50;margin:0;box-sizing:border-box;border-radius:6px;background:#fff;border:1px solid #c9d3de;padding:0 10px 10px;box-shadow:0 10px 36px rgba(0,0,0,.28);display:flex;flex-direction:column;overflow:hidden;min-width:260px;min-height:200px}
    #cvmenu.cvwindow #cvmhead{cursor:move;background:#eef3fa;margin:0 -10px 6px;padding:6px 10px;border:none;border-bottom:1px solid #d5dde6;border-radius:0;user-select:none}
    #cvmenu{position:relative;padding-right:6px;padding-bottom:8px} #cvmenu.cvwindow #cvlist{max-height:none!important;flex:1;min-height:0} #cvwrap.cvfree{grid-template-columns:minmax(0,1fr)!important}
    .cvgrip{position:absolute;z-index:5} .cvgrip[data-d=n],.cvgrip[data-d=s]{left:16px;right:16px;height:7px;cursor:ns-resize} .cvgrip[data-d=n]{top:0} .cvgrip[data-d=s]{bottom:0}
    .cvgrip[data-d=e],.cvgrip[data-d=w]{top:16px;bottom:16px;width:7px;cursor:ew-resize} .cvgrip[data-d=e]{right:0} .cvgrip[data-d=w]{left:0}
    .cvgrip[data-d=ne],.cvgrip[data-d=nw],.cvgrip[data-d=se],.cvgrip[data-d=sw]{width:16px;height:16px} .cvgrip[data-d=ne]{top:0;right:0;cursor:nesw-resize} .cvgrip[data-d=sw]{bottom:0;left:0;cursor:nesw-resize}
    .cvgrip[data-d=nw]{top:0;left:0;cursor:nwse-resize} .cvgrip[data-d=se]{bottom:0;right:0;cursor:nwse-resize;background:linear-gradient(135deg,transparent 55%,#9db7d6 55%,#9db7d6 62%,transparent 62%,transparent 72%,#9db7d6 72%,#9db7d6 79%,transparent 79%)}`;
  document.head.appendChild(css);
  const place = r => { const vw = innerWidth, vh = innerHeight, w = Math.min(Math.max(260, r.w), vw), h = Math.min(Math.max(200, r.h), vh);
    Object.assign(P.style, {left: Math.min(Math.max(0, r.x), vw - 80) + "px", top: Math.min(Math.max(0, r.y), vh - 40) + "px", width: w + "px", height: h + "px"}); };
  const rect = () => { const b = P.getBoundingClientRect(); return {x: b.left, y: b.top, w: b.width, h: b.height}; };
  function open(r) { document.body.appendChild(P); P.classList.add("cvwindow"); wrap.classList.add("cvfree"); P.querySelectorAll(".cvgrip").forEach(h => h.hidden = false);
    place(r || {x: 24, y: 80, w: 360, h: Math.min(620, innerHeight - 120)}); $("cvwin").textContent = "dock"; store(Object.assign({open: true}, rect())); }
  function dock() { P.classList.remove("cvwindow"); P.removeAttribute("style"); P.querySelectorAll(".cvgrip").forEach(h => h.hidden = !["e", "s", "se"].includes(h.dataset.d)); wrap.insertBefore(P, plot); wrap.classList.remove("cvfree");
    $("cvwin").textContent = "open as window"; store({open: false}); }
  $("cvwin").onclick = () => P.classList.contains("cvwindow") ? dock() : open(load() && load().w ? load() : null);
  let op = null;                                                       // a move by the bar or a resize by a grip
  const start = (ev, d) => { if (ev.button !== 0) return; if (!d && ev.target.closest("button,input,select")) return;
    if (!P.classList.contains("cvwindow") && d) { op = {d, docked: true, x: ev.clientX, y: ev.clientY, r: rect()}; ev.preventDefault(); document.body.style.userSelect = "none"; return; }   // in the page: wider and taller
    if (!P.classList.contains("cvwindow")) { const r0 = rect(); open({x: r0.x, y: r0.y, w: Math.max(300, r0.w), h: Math.max(360, Math.min(r0.h + 40, innerHeight - 40))}); }   // grabbed in the page: it becomes a window under the pointer
    op = {d, x: ev.clientX, y: ev.clientY, r: rect()}; ev.preventDefault(); document.body.style.userSelect = "none"; };
  $("cvmhead").addEventListener("pointerdown", ev => start(ev, ""));
  P.querySelectorAll(".cvgrip").forEach(h => h.addEventListener("pointerdown", ev => { ev.stopPropagation(); start(ev, h.dataset.d); }));
  addEventListener("pointermove", ev => { if (!op) return; const dx = ev.clientX - op.x, dy = ev.clientY - op.y, r = Object.assign({}, op.r), d = op.d;
    if (op.docked) { dockSize(r.w + (d.includes("e") ? dx : 0), r.h + (d.includes("s") ? dy : 0)); return; }
    if (!d) { r.x += dx; r.y += dy; }
    else { if (d.includes("e")) r.w += dx; if (d.includes("s")) r.h += dy; if (d.includes("w")) { const w = Math.max(260, r.w - dx); r.x += r.w - w; r.w = w; } if (d.includes("n")) { const h = Math.max(200, r.h - dy); r.y += r.h - h; r.h = h; } }
    place(r); });
  addEventListener("pointerup", () => { if (!op) return; const was = op; op = null; document.body.style.userSelect = "";
    if (was.docked) { try { localStorage.setItem(DKEY, JSON.stringify(P._dock)); } catch (e) {} return; } store(Object.assign({open: true}, rect())); });
  addEventListener("resize", () => { if (P.classList.contains("cvwindow")) place(rect()); });
  new MutationObserver(() => { P.style.visibility = P.classList.contains("cvwindow") && $("page-post").hidden ? "hidden" : ""; }).observe($("page-post"), {attributes: true, attributeFilter: ["hidden"]});   // the window belongs to post-processing
  const st = load(); if (st && st.open) { open(st); P.style.visibility = $("page-post").hidden ? "hidden" : ""; }
})();
let RUNS = [];                                                     // the runs the server lists: {name, date, size_mb, page}
async function listRuns() {
  if (!live) { $("runs").innerHTML = '<option value="">no server</option>'; return; }
  try { const r = await (await api("/runs")).json(); RUNS = r.runs;
    $("runs").innerHTML = r.runs.length ? r.runs.map(x => `<option value="${x.name}">${x.name} (${x.date}, ${x.size_mb} MB)</option>`).join("") : '<option value="">no runs in the output folder</option>'; }
  catch (e) { $("runs").innerHTML = '<option value="">' + e.message + "</option>"; }
}
async function openRun() { const n = $("runs").value; if (!n) return; $("postnote").textContent = "loading " + n + " …";
  try { const d = await (await api("/outputs/" + n + "_results.json")).json(); const run = RUNS.find(x => x.name === n);
    showSolution(d, n, run && run.page && !bridge() ? SERVER + "/results/" + n : null); tickCurve(n); }                      // the standalone page exists only for runs that wrote one
  catch (e) { $("postnote").innerHTML = '<span class="bad">' + e.message + "</span>"; } }
function openFile(ev) { const f = ev.target.files[0]; if (!f) return; const rd = new FileReader();
  rd.onload = () => { try { const d = JSON.parse(rd.result); showSolution(d, (d.meta && d.meta.name) || f.name.replace(/_results\.json$/, "")); }
    catch (err) { $("postnote").innerHTML = '<span class="bad">not a results JSON: ' + err.message + "</span>"; } };
  rd.readAsText(f); }

// ---- jobs: a list of cases on the server, run one after the other, opened with a click -------------------
let JOBS = [], runnerActive = false, jobTimer = null, selectedJob = null, shownJob = null;   // shownJob: the job whose solution post-processing shows
function jobParams(c) { const p = c.parameters || {}, g = c.assembly && c.assembly.n_x ? `${c.assembly.n_x} &times; ${c.assembly.n_y}` : Array.isArray(c.assembly) && !c.assembly.length ? "single module" : "unit";
  return `a ${fmt(p.a)}, b ${fmt(p.b)}, c ${fmt(p.c)}, e<sub>x</sub> ${fmt(p.e_x)}, e<sub>y</sub> ${fmt(p.e_y)}, &gamma; ${fmt(p.gamma)}, h ${fmt(p.h)} &middot; ${c.kind} ${g} &middot; l<sub>e</sub> ${fmt(c.mesh_size)}` +
    (c.material && c.material.include ? ` &middot; n<sub>L</sub> ${c.material.n_layers}` : "") + ` &middot; ${(c.supports || []).length} supports, ${(c.loads || []).length} loads`; }
function jobScalars(j) { if (!j.scalars || !j.scalars.length) return ""; const c = j.scalars[j.scalars.length - 1], pick = n => c.scalars.find(x => x.name === n);
  return ["w", "F", "F_cr"].map(n => pick(n) ? `${n} ${fmt(pick(n).value)} ${pick(n).unit}` : "").filter(Boolean).join(", "); }
function renderJobs() {
  const rows = JOBS.map((j, i) => { const st = j.status === "running" ? `<span class="ok">running ${fmt(j.percent)} %</span> <span class="note">${j.stage || ""}</span>`
      : j.status === "done" ? `<span class="ok">done</span> <span class="note">${fmt(j.seconds)} s${jobScalars(j) ? ", " + jobScalars(j) : ""}</span>`
      : j.status === "failed" ? `<span class="bad">failed</span> <span class="note">${j.error || ""}</span>` : "queued";
    const acts = j.status === "running" ? "" : `<button class="s" data-run="${j.id}" title="${j.status === "done" ? "compute it again" : "compute this job alone"}">solve</button><button class="s" data-del="${j.id}" title="remove from the list">&times;</button>`;
    const cmp = j.status === "done" ? `<input type="checkbox" class="cmpbox" data-id="${j.id}" title="compare this job" ${CMP.has(j.id) ? "checked" : ""}>` : "";
    return `<tr class="jobrow${j.id === selectedJob ? " sel" : ""}" data-id="${j.id}" title="click: the case into pre-processing, the solution into post-processing"><td>${i + 1}</td><td>${j.name}${j.id === shownJob ? ' <span class="badge">shown</span>' : ""}</td><td class="note">${jobParams(j.case)}</td><td>${st}</td><td>${acts}</td><td>${cmp}</td></tr>`; });
  for (const id of ["jobs", "jobs2"]) { const tb = $(id).querySelector("tbody");
    tb.innerHTML = rows.length ? rows.join("") : `<tr><td colspan="6" class="note">${live ? "no jobs yet: add the current case or a sweep" : "the job list needs the server"}</td></tr>`;
    tb.querySelectorAll("tr.jobrow").forEach(tr => tr.onclick = e => { if (e.target.closest("button") || e.target.closest("input")) return; selectJob(tr.dataset.id); });
    tb.querySelectorAll(".cmpbox").forEach(b => b.onchange = () => toggleCompare(b));
    tb.querySelectorAll("[data-run]").forEach(b => b.onclick = () => { selectedJob = b.dataset.run; jobAction("POST", "/jobs/" + b.dataset.run + "/run"); });
    tb.querySelectorAll("[data-del]").forEach(b => b.onclick = () => jobAction("DELETE", "/jobs/" + b.dataset.del)); }
  for (const id of CMP) if (!JOBS.some(j => j.id === id && j.status === "done")) CMP.delete(id);          // a removed or re-queued job leaves the comparison
  for (const id of ["jobcompare", "jobcompare2"]) if ($(id)) { $(id).textContent = CMP.size ? `compare (${CMP.size})` : "compare"; $(id).disabled = !CMP.size; }
  const queued = JOBS.filter(j => j.status === "queued").length, done = JOBS.filter(j => j.status === "done").length, running = JOBS.some(j => j.status === "running");
  $("jobnote").innerHTML = live ? `${JOBS.length} job${JOBS.length === 1 ? "" : "s"}, ${queued} queued, ${done} done` + (running ? ' &middot; <span class="ok">running</span>' : "") : "the job list needs the server";
  if ((running || (runnerActive && queued)) && !jobTimer) jobTimer = setTimeout(() => { jobTimer = null; fetchJobs(); }, 1500);
}
const jobStatus = {};                                              // status seen at the last fetch, to notice a selected job finishing
async function fetchJobs() { if (!live) { JOBS = []; renderJobs(); return; }
  try { const r = await (await api("/jobs")).json(); JOBS = r.jobs; runnerActive = r.running; } catch (e) { $("jobnote").innerHTML = '<span class="bad">' + e.message + "</span>"; }
  const sel_ = JOBS.find(j => j.id === selectedJob);
  if (sel_ && sel_.status === "done" && jobStatus[sel_.id] && jobStatus[sel_.id] !== "done") openJob(sel_.id, false);   // the selected job just finished: show it
  for (const j of JOBS) jobStatus[j.id] = j.status;
  renderJobs(); }
async function jobAction(method, path, body) {
  try { const r = await api(path, {method, headers: {"Content-Type": "application/json"}, body: body ? JSON.stringify(body) : undefined}); const d = await r.json(); if (!r.ok) throw new Error(d.error || r.statusText); }
  catch (e) { $("jobnote").innerHTML = '<span class="bad">' + e.message + "</span>"; }
  await fetchJobs(); }
async function addJobs(cases) { for (const c of cases) await jobAction("POST", "/jobs", {case: c}); }
function sweepCases() { const v = $("sweepvar").value, vals = $("sweepvals").value.split(/[\s,;]+/).filter(x => x !== "").map(Number).filter(x => isFinite(x));
  return vals.map(x => { const c = JSON.parse(caseJSON()); if (v === "l_e") c.mesh_size = x; else if (v === "n_L") c.material.n_layers = x; else c.parameters[v] = x;
    c.name = `${C.name}_${v}${String(x).replace("-", "m").replace(".", "p")}`; return c; }); }
async function openJob(id, switchTab = true) {                     // the solution of a finished job into post-processing
  const j = JOBS.find(x => x.id === id); if (!j || !j.data_url) return; if (switchTab) showTab("post"); $("postnote").textContent = "loading " + j.name + " …";
  try { const d = await (await api(j.data_url)).json(); shownJob = id; showSolution(d, j.name, bridge() ? null : SERVER + j.results_url, switchTab); renderJobs(); }
  catch (e) { $("postnote").innerHTML = '<span class="bad">' + e.message + "</span>"; } }
function loadJobCase(id) {                                          // the case of a job into pre-processing (geometry rebuilt when the parameters differ, roles kept)
  const j = JOBS.find(x => x.id === id); if (!j) return; loadCase(j.case); }
function loadCase(c0) {                                             // a case into pre-processing: the jobs of the session and the runs of the job list
  const c = JSON.parse(JSON.stringify(c0));
  Object.assign(C, {name: c.name, kind: c.kind, _kindSeen: c.kind, parameters: c.parameters, assembly: c.assembly, web: c.web || null, real: c.real || null, symmetry: c.symmetry || null, mesh_size: c.mesh_size, mesher: mesherOf(c), element: c.element || null, _asmEdited: false, layers: c.layers || (c.mesh_profile === "tailored" ? 1 : 2), tips: c.tips || "split", sweep: c.sweep || "vertical", n_gauss: c.n_gauss, joint: c.joint || null, hole_mesh: c.hole_mesh || "graded", mesh_profile: c.mesh_profile || "default", mid_band: c.mid_band || 0, web_mesh: c.web_mesh || "conforming", module_quarter: !!c.module_quarter, tie: c.tie || (BOLTED.includes(c.kind) ? "contact" : "nts"), bearing: c.bearing || "unilateral", hole_size: c.hole_size, bolt: c.bolt || null, material: Object.assign({}, MAT0, c.material || {}), supports: c.supports || [], loads: (c.loads || []).filter(L => L.type !== "self_weight")});
  C.extra_solids = c.extra_solids || null; C.bars_file = c.bars_file || null; C.mdo = c.mdo || null;   // an MDO design: its thickenings and its rovings
  sel.faces.clear(); sel.edges.clear(); writeInputs();
  G.stale = (!!C.extra_solids) !== (!!G.extra) || designDiff() || C.kind !== G.kind || JSON.stringify(C.assembly) !== JSON.stringify(G.assembly) || JSON.stringify(C.web || null) !== JSON.stringify(G.web || null) || JSON.stringify(C.real || null) !== JSON.stringify(G.real || null) || !!C.module_quarter !== !!G.quarter;
  if (G.stale && live) build("case"); else update(); }
// ---- the job list at the top: every run of the output folder, always visible ----------------------------------------
let RL = [], rlSel = null;
async function listRunsTop() {
  if (!live) { $("rltable").querySelector("tbody").innerHTML = '<tr><td colspan="12" class="note">no server</td></tr>'; return; }
  try { RL = (await (await api("/runlist")).json()).runs || []; } catch (e) { $("rltable").querySelector("tbody").innerHTML = `<tr><td colspan="11" class="bad">${e.message}</td></tr>`; return; }
  const groups = [...new Set(RL.map(r => r.group).filter(Boolean))], g0 = $("rlgroup").value;
  $("rlgroup").innerHTML = '<option value="">all</option>' + groups.map(g => `<option value="${g}"${g === g0 ? " selected" : ""}>${g}</option>`).join("");
  renderRunsTop();
  const m = /(?:^|[#&])run=([^&]+)/.exec(location.hash || "");         // a link #run=<name> opens that job once the list is in
  if (/(?:^|[#&])tab=iso/.test(location.hash || "")) POSTMODE = "iso";   // #run=<name>&tab=iso opens it in the iso plots
  if (m && !rlSel && RL.some(r => r.name === decodeURIComponent(m[1]))) openRunTop(decodeURIComponent(m[1])); }
function renderRunsTop() {
  const g = $("rlgroup").value, rows = RL.filter(r => !g || r.group === g);
  $("rltable").querySelector("tbody").innerHTML = rows.length ? rows.map(r => `<tr class="rl${r.name === rlSel ? " sel" : ""}" data-name="${r.name}" title="${r.name}"><td>${r.label}</td><td>${r.law}</td><td>${r.model}</td><td>${solverCell(r.solver)}</td><td class="num">${r.mesh_text || ((r.mesh ?? "&ndash;") + " mm")}</td><td>${r.supports || "&ndash;"}</td><td>${r.load}</td><td class="num">${r.steps}</td><td class="num">${r.seconds ? hms(r.seconds) : "&ndash;"}</td><td>${r.started || "&ndash;"}</td><td class="num">${r.F_max == null ? "&ndash;" : r.F_max.toFixed(1) + " kN" + (r.G ? " (+ G)" : "")}</td><td>${r.state !== "done" && r.state !== "stopped" && r.percent != null && r.percent < 100 ? `<div style="display:flex;align-items:center;gap:8px;min-width:260px"><div class="bar" style="min-width:90px;max-width:140px;height:8px"><div style="width:${r.percent}%"></div></div><span>${fmt(r.percent)} %${r.stale ? ` (no update for ${hms(r.stale)})` : ""}</span></div><div class="note" style="white-space:normal">${r.state}</div>` : r.state}</td></tr>`).join("")
    : '<tr><td colspan="11" class="note">no runs in the output folder</td></tr>';
  $("rltable").querySelectorAll("tr.rl").forEach(tr => tr.onclick = () => openRunTop(tr.dataset.name)); }
async function openRunTop(name) {                                   // one click: the case into pre-processing, the solution (steps of the light record) into post-processing
  const r = RL.find(x => x.name === name); if (!r) return; rlSel = name; renderRunsTop();
  if (r.case) { try { const c = await (await api(r.case_url || `/outputs/${name}_nl_case.json`)).json(); if (!c.error) loadCase(c); } catch (e) { /* the case stays as it is */ } }
  if (!r.results) { $("postnote").innerHTML = `<b>${r.label}</b> has no results record yet (${r.state})`; return; }
  showTab("post"); $("postnote").textContent = `loading ${r.label} …`;
  try { const d = await (await api(r.linear ? `/outputs/${name}_results.json` : `/results_lite/${name}`)).json(); if (d.error) throw new Error(d.error);   // a linear record: its load cases in full (u and tensors, a few MB)
    showSolution(d, r.label, bridge() ? null : SERVER + "/results/" + name); tickCurve(name);
    const lt = d.meta && d.meta.lite; $("postnote").innerHTML = `<b>${r.label}</b> &middot; ${solverCell(r.solver)}` + (lt ? ` &middot; ${lt.note} (steps ${lt.steps.join(", ")}); <a href="#" id="rlfull">all ${lt.of} steps</a>` : "");
    const a = $("rlfull"); if (a) a.onclick = ev => { ev.preventDefault(); $("runs").value = name; openRun(); }; }
  catch (e) { $("postnote").innerHTML = '<span class="bad">' + e.message + "</span>"; } }
$("rlrefresh").onclick = listRunsTop; $("rlgroup").onchange = renderRunsTop;
// ---- predefined simulations (fesolver.presets): the tested modules and assemblies, ready to solve ----------
let PRESETS = [];
async function listPresets() { if (!live || PRESETS.length) return;
  try { PRESETS = (await (await api("/presets")).json()).presets || []; } catch (e) { return; }
  $("preset").innerHTML = '<option value="">none: set the case by hand</option>' + PRESETS.map(p => `<option value="${p.name}">${p.title}</option>`).join("");
}
async function loadPreset(name) {                                   // the case of a preset into pre-processing: geometry, material, supports, loads, analysis
  if (!name) { $("presetnote").textContent = ""; return; }
  $("presetnote").textContent = "building the case …";
  let c; try { const r = await api("/presets/" + name); c = await r.json(); if (!r.ok || c.error) throw new Error(c.error || r.statusText); }
  catch (e) { $("presetnote").innerHTML = '<span class="bad">' + e.message + "</span>"; return; }
  if (c.coupon) {                                                   // a coupon is no module: the preset opens its finished run, Cementitious2 or M7 by the model of the Material tab
    const law = $("law").value === "m7" ? "m7" : "c2", run = c.runs[law], P = c.parameters;
    $("presetnote").innerHTML = `${c.note}<br>${law === "m7" ? "M7" : "Cementitious2"} (choose the other on Material and pick the preset again), ${c.element}; f<sub>t</sub> ${P.f_t}, G<sub>F</sub> ${P.G_F}, E<sub>r</sub> ${P.E_r}, f<sub>ru</sub> ${P.f_ru}, s<sub>T</sub> ${P.s_T} mm, G<sub>c</sub> ${P.G_c}<br><span class="note">source: ${c.source}</span>`;
    $("runs").value = run; if ($("runs").value !== run) { await listRuns(); $("runs").value = run; }
    await openRun(); return; }
  Object.assign(C, {name: c.name, kind: c.kind, _kindSeen: c.kind, parameters: c.parameters, assembly: c.assembly, web: c.web || null, real: c.real || null, symmetry: c.symmetry || null, mesh_size: c.mesh_size, mesher: mesherOf(c), element: c.element || null, _asmEdited: false, layers: c.layers || (c.mesh_profile === "tailored" ? 1 : 2), tips: c.tips || "split", sweep: c.sweep || "vertical", n_gauss: c.n_gauss, joint: c.joint || null, hole_mesh: c.hole_mesh || "graded", mesh_profile: c.mesh_profile || "default", mid_band: c.mid_band || 0, web_mesh: c.web_mesh || "conforming", module_quarter: !!c.module_quarter, tie: c.tie || (BOLTED.includes(c.kind) ? "contact" : "nts"), bearing: c.bearing || "unilateral", hole_size: c.hole_size, bolt: c.bolt || null,
    self_weight: c.self_weight !== false, material: Object.assign({}, MAT0, c.material || {}), supports: c.supports || [], loads: (c.loads || []).filter(L => L.type !== "self_weight"),
    analysis: Object.assign({}, AN0, c.analysis ? {law: c.analysis.law, n_steps: c.analysis.n_steps, load_steps: c.analysis.load_steps || null, solver: c.analysis.solver || null, stop_after: c.analysis.stop_after ?? 8, tol: c.analysis.tol, max_iter: c.analysis.max_iter, piece: c.analysis.piece, rupture: c.analysis.rupture, set: c.analysis.set} : {})});
  $("matset").value = ""; sel.faces.clear(); sel.edges.clear(); writeInputs();
  $("presetnote").innerHTML = `${c.note}<br><span class="note">source: ${c.source}</span>`;
  G.stale = designDiff() || C.kind !== G.kind || JSON.stringify(C.assembly) !== JSON.stringify(G.assembly) || JSON.stringify(C.web || null) !== JSON.stringify(G.web || null) || JSON.stringify(C.real || null) !== JSON.stringify(G.real || null) || !!C.module_quarter !== !!G.quarter;
  if (G.stale && live) build("case"); else update(); }
$("preset").onchange = () => loadPreset($("preset").value);
const CMP = new Set();                                              // the finished jobs ticked for the comparison (three at most)
function toggleCompare(box) {
  if (box.checked && CMP.size >= 3) { box.checked = false; $("jobnote").innerHTML = '<span class="bad">three jobs at most: untick one first</span>'; return; }
  if (box.checked) CMP.add(box.dataset.id); else CMP.delete(box.dataset.id); renderJobs(); }
async function compareJobs() {                                      // the ticked jobs side by side in post-processing, through the explorer's compare panel
  const picked = JOBS.filter(j => CMP.has(j.id) && j.data_url); if (!picked.length) return;
  $("postnote").textContent = "loading " + picked.map(j => j.name).join(", ") + " …"; showTab("post");
  try { const recs = []; for (const j of picked) recs.push(await (await api(j.data_url)).json());
    if ($("results").hidden || !window.__explorer) { shownJob = picked[0].id; showSolution(recs[0], picked[0].name, bridge() ? null : SERVER + picked[0].results_url, true); renderJobs(); }
    window.__explorer.compare.set(recs, picked.map(j => j.name));
    $("postnote").textContent = `comparing ${picked.map(j => j.name).join(", ")}`; const sec = document.getElementById("x_cmpsec"); if (sec) sec.scrollIntoView({behavior: "smooth", block: "start"}); }
  catch (e) { $("postnote").innerHTML = '<span class="bad">' + e.message + "</span>"; } }
for (const id of ["jobcompare", "jobcompare2"]) if ($(id)) $(id).onclick = compareJobs;
function selectJob(id) {                                            // one click: the whole interface follows the job, pre-processing and post-processing
  selectedJob = id; const j = JOBS.find(x => x.id === id); if (!j) return;
  loadJobCase(id);
  if (j.status === "done") openJob(id, false);
  else { $("postnote").innerHTML = `<b>${j.name}</b> is ${j.status}${j.status === "running" ? " (" + fmt(j.percent) + " %)" : ""}: its solution appears here when it is done`; }
  renderJobs(); }

// ---- server: geometry, Solve with progress, results in the post-processing tab ------------------------
let live = false, pollTimer = null;
async function ping() { const was = live; try { const r = await api("/ping"); live = r.ok; } catch (e) { live = false; }
  if (live && !was && G.stale) build(C.extra_solids ? "case" : true);     // a case with added solids keeps its supports and loads                       // the server appeared (or the page was opened before it): the pending geometry is built
  if (live) listPresets();
  if (live !== was) tables();
  $("title").innerHTML = "Waterbomb FE &mdash; assembly, materials, supports, loads, solution" + (live ? '<span class="badge">' + (bridge() ? "kernel connected" : "server connected") + '</span>' : '<span class="badge off">no server: geometry fixed, run the JSON with run_case</span>');
  ["build", "solve", "meshbtn", "runload", "runrefresh", "runremove", "jobadd", "jobsweep", "jobrun", "jobclear"].forEach(id => $(id).disabled = !live); listRuns(); listRunsTop(); fetchJobs(); if (live && !CV.data) loadCurves(); }
let buildSeq = 0;
async function build(keepRoles) {
  readInputs(); $("status").textContent = "building geometry …";
  const seq = ++buildSeq;                                        // several builds in flight (quick edits): only the last answer counts
  try { const r = await api("/geometry", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({kind: C.kind, parameters: C.parameters, assembly: C.assembly, web: C.web || null, real: C.real || null, extra_solids: C.extra_solids || null, tie: C.tie || null, module_quarter: !!C.module_quarter})});
    const g = await r.json(); if (!r.ok) throw new Error(g.error || r.statusText);
    if (seq !== buildSeq) return;
    const sameTopology = g.kind === G.kind && JSON.stringify(g.assembly) === JSON.stringify(G.assembly) && g.solids.length === G.solids.length;
    G = g; C.parameters = Object.assign({}, C.parameters, g.parameters);   // the design from the geometry, the case's other keys (the WB2.0 bolt layout: bolt_config, e_b, d_b) kept (29 Nov 2026)
   
    const keep = keepRoles === "case" || (keepRoles && sameTopology);   // "case": the supports and loads came with the case (a job, a preset), made for this geometry
    if (!keep) { C.supports = []; C.loads = C.loads.filter(L => L.type === "self_weight"); }       // facet indices survive a parameter change, not a new kind or grid
    sel.faces.clear(); sel.edges.clear(); MESH = null; $("meshinfo").textContent = "no mesh yet"; bounds(); writeInputs(); update();
    $("status").textContent = `geometry built: ${g.solids.length} modules, ${g.pairs.length} interface pairs` + (keep ? ", supports and loads kept" : ""); }
  catch (e) { $("status").innerHTML = '<span class="bad">' + e.message + "</span>"; }
}
async function meshNow() {
  readInputs(); $("meshinfo").textContent = "meshing …"; $("meshbtn").disabled = true;
  try { const r = await api("/mesh", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({kind: C.kind, parameters: C.parameters, assembly: C.assembly, web: C.web || null, real: C.real || null, extra_solids: C.extra_solids || null, mesh_size: C.mesh_size, supports: C.supports, loads: C.loads, ...meshKeys()})});   // the mesh keys as the run gets them (caseJSON)
    const d = await r.json(); if (!r.ok) throw new Error(d.error || r.statusText);
    d.byFacet = new Map(); d.edges.forEach((e, k) => { const key = d.edge_module[k] + "|" + d.edge_facet[k]; if (!d.byFacet.has(key)) d.byFacet.set(key, []); d.byFacet.get(key).push(k); });   // element edges per facet
    d.qByFacet = new Map(); if (d.quality && d.quality.faces) d.quality.faces.forEach((f, k) => { const key = d.quality.face_module[k] + "|" + d.quality.face_facet[k]; if (!d.qByFacet.has(key)) d.qByFacet.set(key, []); d.qByFacet.get(key).push(k); });
    d.stale = false; MESH = d;
    const tm = d.info.seconds != null ? `, meshed in ${hms(d.info.seconds)}` : "";
    $("meshinfo").innerHTML = (d.info.element === "HEX20" || d.info.element === "HEX27")
      ? `swept ${d.info.element === "HEX27" ? "Hex27 (Q2)" : "Hex20"}${d.info.profile === "tailored" ? " (tailored)" : ""}, l<sub>e</sub> = ${fmt(d.info.l_e)}${d.info.l_e_mesh && Math.abs(d.info.l_e_mesh - d.info.l_e) > 1e-9 ? ` &rarr; ${fmt(d.info.l_e_mesh)} mm (roving spacing)` : " mm"}${d.info.mid_band ? `, mid-span band ${d.info.mid_band} row${d.info.mid_band > 1 ? "s" : ""}` : ""}, ${d.info.layers} layers: ${d.info.nodes} nodes, ${d.info.elements} ${d.info.element === "HEX27" ? "twenty-seven-node Lagrange" : "twenty-node"} hexahedra, ${d.info.dofs} dofs, ${d.info.surface_faces} ${d.info.element === "HEX27" ? "nine-node" : "eight-node"} surface faces${tm}; columns ${Object.values(d.info.sweeps || {}).join("; ") || d.info.sweep || "vertical"}; tips ${d.info.tips || "split"}; scaled Jacobian min ${fmt(d.info.sj_min)}, mean ${fmt(d.info.sj_mean)}, ${d.info.n_collapsed} degenerate (wedges at the slits and the knife edges${d.info.tips === "wedge" ? ", at the sharp tips" : ""}). Linear and nonlinear runs solve on this mesh (${d.info.element === "HEX27" ? "Hex27, 3x3x3 Gauss" : "Hex20R, 2x2x2 Gauss"})`
      : `l<sub>e</sub> = ${fmt(d.info.l_e)} mm: ${d.info.nodes} nodes, ${d.info.tets} ten-node tetrahedra, ${d.info.dofs} dofs, ${d.info.surface_faces} six-node surface faces drawn with their element edges${tm}`;
    draw(); }
  catch (e) { $("meshinfo").innerHTML = '<span class="bad">' + e.message + "</span>"; }
  $("meshbtn").disabled = !live;
}
function meshStale() { if (MESH) { MESH.stale = true; $("meshinfo").innerHTML = '<span class="bad">the geometry or the element size changed: mesh again</span>'; draw(); } }
function setProgress(pct, text) { $("barfill").style.width = Math.max(0, Math.min(100, pct)) + "%"; $("pct").textContent = pct.toFixed(0) + " %"; $("solvestat").innerHTML = text; }
async function solve() {
  readInputs(); if (!C.supports.length) { $("solvestat").innerHTML = '<span class="bad">pick at least one support (facet or edge) first</span>'; return; }
  if (isNL() && !C.loads.some(L => L.type !== "pretension")) { $("solvestat").innerHTML = '<span class="bad">add an imposed displacement or a force load on the Loads tab first</span>'; return; }
  if (isNL() && ["swept", "swept27"].includes(C.mesher) && C.analysis.geometry === "nonlinear") { $("solvestat").innerHTML = '<span class="bad">the geometric nonlinearity is implemented for TET10 only: untick it on the Analysis tab, or choose TET10 on the Mesh tab</span>'; return; }
  $("solve").disabled = true; setProgress(0, "starting …"); $("stop").hidden = !isNL();
  try { const r = await api("/solve", {method: "POST", headers: {"Content-Type": "application/json"}, body: caseJSON()});
    const d = await r.json(); if (!r.ok) throw new Error(d.error || r.statusText);
    const job = d.job;
    await new Promise((resolve, reject) => { pollTimer = setInterval(async () => {
      try { const s = await (await api("/status/" + job)).json();
        if (s.error) { clearInterval(pollTimer); reject(new Error(s.error)); return; }
        setProgress(s.percent, `${s.stage} &middot; ${hms(s.elapsed)}`);
        if (s.done) { clearInterval(pollTimer); resolve(s); } }
      catch (e) { clearInterval(pollTimer); reject(e); } }, 600); })
    .then(async s => {
      const data = await (await api(s.data_url)).json();
      setProgress(100, `${s.stage === "stopped" ? "stopped, the finished steps are kept" : "done"} in ${hms(s.elapsed)}: ${s.mesh.nodes} nodes, ${s.mesh.element === "HEX27" ? `${s.mesh.elements} twenty-seven-node Lagrange hexahedra (swept Hex27, ${s.mesh.layers} layers)` : s.mesh.element === "HEX20" ? `${s.mesh.elements} twenty-node hexahedra (swept Hex20${s.mesh.n_gauss === 2 ? "R" : ""}, ${s.mesh.layers} layers)` : `${s.mesh.tets} ten-node tetrahedra`}, ${s.mesh.dofs} dofs (${s.mesh.retained} retained after the ${s.mesh.tie_rows} tie rows) &middot; the solution is in post-processing, <a href="${SERVER}${s.results_url}" target="_blank">standalone results page</a>`);
      showSolution(data, s.name, SERVER + s.results_url); listRuns(); listRunsTop(); }); }
  catch (e) { setProgress(0, '<span class="bad">' + e.message + "</span>"); }
  $("solve").disabled = !live; $("stop").hidden = true;
}

// ---- wiring -------------------------------------------------------------------------------
bounds(); writeInputs(); $("server").value = SERVER || "http://127.0.0.1:8765";
$("slload").innerHTML = loadInputsHTML("sl", ALLKINDS, null); wireLoadInputs("sl", null);
$("server").onchange = () => { SERVER = $("server").value.replace(/\/$/, ""); ping(); };
let buildTimer = null;
["n_x", "n_y", "asmkind"].forEach(id => $(id).addEventListener("input", () => { C._asmEdited = true; }));
["kind", "a", "b", "c", "e_x", "e_y", "gamma", "h", "n_x", "n_y", "asmkind", "web_t", "web_z"].forEach(id => $(id).onchange = () => { readInputs(); lawUI(); G.stale = designDiff() || C.kind !== G.kind || JSON.stringify(C.assembly) !== JSON.stringify(G.assembly) || JSON.stringify(C.web || null) !== JSON.stringify(G.web || null) || JSON.stringify(C.real || null) !== JSON.stringify(G.real || null) || !!C.module_quarter !== !!G.quarter; meshStale(); tables();
  if (G.stale && live) { if (buildTimer) clearTimeout(buildTimer); buildTimer = setTimeout(() => { buildTimer = null; build(true); }, 400); } });   // the geometry follows the inputs when the server answers (the button stays for a page without one)
["tie", "name", "Ec", "nuc", "rhoc", "fct", "rinc", "Er", "rhor", "Aw", "Af", "nL", "Eb", "nub", "fyb", "Fp", "lh", "bear", "matfc", "matGF", "matfru", "nsteps", "nltol", "nliter", "nlpiece", "nlpen", "rupt", "selfw", "gnl", "svmethod", "svtangent", "svhist", "svls", "svcrit", "svbis", "nlstop", "svkern", "sveig", "svlin", "svmesh"].forEach(id => $(id).onchange = update);
$("mesher").onchange = () => { update(); meshStale(); }; $("meshlayers").onchange = () => { update(); meshStale(); }; $("meshsweep").onchange = () => { update(); meshStale(); }; 
["meshjoint", "meshholes", "meshband", "meshweb"].forEach(id => $(id).onchange = () => { update(); meshStale(); });                                // the other mesher: mesh again
$("lsadd").onclick = () => { const L = lsOf(), k = L.length - 1, lo = k ? +L[k - 1].end : 0; L[k].end = (lo + 1) / 2; L.push({end: 1, substeps: L[k].substeps}); update(); };
$("lsuni").onclick = () => { C.analysis.load_steps = [{end: 1, substeps: lsTotal()}]; update(); };
$("law").onchange = () => { $("matset").value = "";                  // a name that ends in its law follows the law: WB1.0_module_Cem2 -> WB1.0_module_M7
  const m = $("name").value.match(/^(.*)_(Cem2|M7|linear)$/); if (m) $("name").value = m[1] + "_" + {c2: "Cem2", m7: "M7", linear: "linear"}[$("law").value]; update(); }; $("matset").onchange = applyMaterial;
document.querySelectorAll("#subnav button").forEach(b => b.onclick = () => showSub(b.dataset.sub));
$("stop").onclick = async () => { $("solvestat").innerHTML = "stopping, the finished steps are kept …"; try { await api("/stop", {method: "POST"}); } catch (e) {} };
["lx", "ly"].forEach(id => $(id).onchange = () => { update(); meshStale(); });
$("le").onchange = () => { update(); meshStale(); };
$("meshbtn").onclick = meshNow; $("showmesh").onchange = draw; $("showq").onchange = draw; $("qthr").oninput = draw;
$("lnat").onclick = () => addLines(chordsAt($("lnaxis").value, +$("lnval").value));
$("ln2p").onclick = async () => { const p0 = ["lnx0", "lny0", "lnz0"].map(i => +$(i).value), p1 = ["lnx1", "lny1", "lnz1"].map(i => +$(i).value); try { addLines(await linePieces(p0, p1)); } catch (e) { $("lnnote").innerHTML = `<span class="bad">${e.message}</span>`; } };
$("lndraw").onclick = () => { lnDraw.on = !lnDraw.on; lnDraw.pts = []; $("lndraw").textContent = lnDraw.on ? "cancel the drawing" : "draw with two clicks"; $("lnnote").textContent = lnDraw.on ? "click the first point on a facet" : ""; draw(); };
$("selfix").onclick = commitSelection; $("selnone").onclick = discardSelection; $("selclear").onclick = clearSelectedRoles;
document.addEventListener("keydown", e => {                       // Enter, Esc and Delete act on the selection when no field is being edited
  const t = e.target, tag = t && t.tagName;
  if (tag === "TEXTAREA" || tag === "SELECT" || tag === "BUTTON" || (tag === "INPUT" && !["checkbox", "radio"].includes(t.type)) || (t && t.isContentEditable)) return;
  if ($("page-pre").hidden) return;
  if (e.key === "Enter") { e.preventDefault(); commitSelection(); }
  else if (e.key === "Escape") { e.preventDefault(); discardSelection(); }
  else if (e.key === "Delete" || e.key === "Backspace") { e.preventDefault(); clearSelectedRoles(); }
});
$("flatc").onclick = () => { const a = +$("a").value, g = +$("gamma").value; $("c").value = +(a * (1 - Math.sin(g)) / Math.cos(g) ** 2).toPrecision(6); $("c").onchange(); };
$("dl").onclick = () => { const blob = new Blob([caseJSON()], {type: "application/json"}); const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = C.name + "_case.json"; a.click(); };
$("copy").onclick = () => navigator.clipboard && navigator.clipboard.writeText(caseJSON());
$("build").onclick = () => build(false); $("solve").onclick = solve;
$("tabpre").onclick = () => showTab("pre"); $("tabpost").onclick = () => showTab("post", false, true); $("tabiso").onclick = () => showTab("iso", false, true);
$("runremove").onclick = () => { const b = $("runremove"), n = $("runs").value; if (!n) return;
  if (b.dataset.sure !== "1") { b.dataset.sure = "1"; b.textContent = `remove ${n}?`; b.classList.add("red"); setTimeout(() => { b.dataset.sure = ""; b.textContent = "remove"; b.classList.remove("red"); }, 4000); return; }
  b.dataset.sure = ""; b.textContent = "remove"; b.classList.remove("red"); removeRun(n); };
$("resfile").onchange = openFile; $("runload").onclick = openRun; $("runrefresh").onclick = () => { listRuns(); listRunsTop(); loadCurves(); };
$("cvrefresh").onclick = loadCurves; $("cvclear").onclick = () => { CV.runs.clear(); CV.refs.clear(); CV.sel.clear(); renderCurves(); };
$("jobadd").onclick = () => { readInputs(); addJobs([JSON.parse(caseJSON())]); };
$("jobsweep").onclick = () => { readInputs(); const cs = sweepCases(); if (!cs.length) { $("jobnote").innerHTML = '<span class="bad">give the values of the sweep, e.g. 12, 15, 18</span>'; return; } addJobs(cs); };
$("jobrun").onclick = () => jobAction("POST", "/jobs/run", {parallel: +$("jobpar").value}); $("jobclear").onclick = () => jobAction("DELETE", "/jobs");
const setView = (az, el) => { view.az = az; view.el = el; view.zoom = 1; view.pan = [0, 0]; draw(); };
$("sIso").onclick = () => setView(-35, 30); $("sTop").onclick = () => setView(0, 90); $("sFront").onclick = () => setView(0, 0); $("sSide").onclick = () => setView(90, 0); $("sBottom").onclick = () => setView(-35, -90);
(() => { const svg = $("v3s"); let drag = null; svg.style.touchAction = "none";
  const toWorld = (x, y) => { const pt = svg.createSVGPoint(); pt.x = x; pt.y = y; return pt.matrixTransform(svg.getScreenCTM().inverse()); };
  svg.onpointerdown = e => { if (document.activeElement && document.activeElement !== document.body && document.activeElement !== svg) document.activeElement.blur();   // keys go to the selection after a click
    drag = {x: e.clientX, y: e.clientY, az: view.az, el: view.el, pan: view.pan.slice(), mode: e.shiftKey ? "pan" : "orbit", target: hitTarget(e.target), moved: false}; svg.setPointerCapture(e.pointerId); };
  svg.onpointermove = e => { if (!drag) return; const dx = e.clientX - drag.x, dy = e.clientY - drag.y; if (Math.abs(dx) + Math.abs(dy) < 4 && !drag.moved) return; drag.moved = true;
    if (drag.mode === "pan") { const m = svg.getScreenCTM(); view.pan = [drag.pan[0] - dx / m.a, drag.pan[1] - dy / m.d]; applyViewBox(svg); return; }
    view.az = ((drag.az + 0.5 * dx + 540) % 360) - 180; view.el = Math.max(-90, Math.min(90, drag.el + 0.5 * dy)); draw(); };
  svg.onpointerup = e => { if (drag && !drag.moved) {                                // a click: the facet or edge under the pointer at pointerdown
      const t = drag.target;
      if (lnDraw.on) { let h = t && t.classList.contains("f") ? t : null; if (!h) { const el = document.elementsFromPoint(e.clientX, e.clientY).find(x => x.classList && x.classList.contains("f")); h = el || null; } if (h) lineClick(+h.dataset.m, +h.dataset.f, e.clientX, e.clientY); }
      else if (BCMODE.ent === "point") { let h = t && t.classList.contains("f") ? t : null; if (!h) h = document.elementsFromPoint(e.clientX, e.clientY).find(x => x.classList && x.classList.contains("f")) || null;
        if (h) pointClick(+h.dataset.m, +h.dataset.f, e.clientX, e.clientY); }
      else if (t) { const isF = t.classList.contains("f");                  // the icon's "on": surfaces take facets, lines take edges
        if (isF && BCMODE.ent !== "line") clickFacet(+t.dataset.m, +t.dataset.f); else if (!isF && BCMODE.ent !== "surface") clickEdge(+t.dataset.m, +t.dataset.a, +t.dataset.b); } }
    drag = null; };
  svg.onpointercancel = () => { drag = null; };
  svg.onwheel = e => { if (!view.box) return; e.preventDefault(); const w0 = toWorld(e.clientX, e.clientY);
    view.zoom = Math.max(0.25, Math.min(40, view.zoom * Math.exp(-0.0015 * e.deltaY))); applyViewBox(svg);
    const w1 = toWorld(e.clientX, e.clientY); view.pan[0] += w0.x - w1.x; view.pan[1] += w0.y - w1.y; applyViewBox(svg); };
})();
if (new URLSearchParams(location.search).has("app")) document.body.classList.add("embed");
loadMaterials(); update(); ping(); showSub(new URLSearchParams(location.search).get("sub") || "geometry");
setInterval(() => { if (!live) ping(); }, 3000);                   // a page opened before its server (a stored notebook output, a kernel still starting) reconnects by itself
if (window.__RESULTS__) { const mt = window.__RESULTS__.meta || {}; showSolution(window.__RESULTS__, mt.name || (mt.mock ? "mock results" : "solution")); }   // a page built with a solution opens on post-processing
</script></body></html>
"""


def geometry_json(kind="TMSE", parameters=None, assembly=None, web=None, real=None, extra=None, tie=None, quarter=False):
    """Geometry record of the page (and of POST /geometry): solids, pairs, design, flat c; the bolts as the run builds them (a real
    assembly: fesolver.real_assembly.case_bolts, its bolts when the tie is contact or the kind is bolted)."""
    from .geometry import assembly_solids, build_module, touching_facets, flat_c, resolve_instructions, solids_json

    from .geometry import bolt_records, bolts_json, reinforcement_record
    mod = build_module(parameters)
    assembly = assembly if assembly is not None else {"n_x": 1, "n_y": 1}
    instructions = resolve_instructions(assembly)
    if real:                                                     # the assembly as tested (fesolver.real_assembly): through case_solids, the call of the run,
        from .real_assembly import case_solids as real_case_solids   # so the unit ("unit": true) and the package builder (WB2.0) are drawn as they run (29 Nov 2026)
        solids, mod = real_case_solids(dict(real=real, parameters=parameters, assembly=assembly), mod, kind, instructions)
    elif quarter:                                                # the module quarter x >= 0, y >= 0 (real_assembly.module_quarter_solids; 29 Nov 2026:
        from .real_assembly import module_quarter_solids         # its cases shown and meshed in pre-processing as they run)
        solids = module_quarter_solids(mod, kind, web)
    else:
        solids = assembly_solids(mod, kind, instructions, web=web)
        n_mod = len(solids)
        if extra:                                                # the bonded additions of the case (an MDO design's thickenings)
            from .geometry import extra_solids
            solids = solids + extra_solids(extra, n_mod)
    pairs = touching_facets(solids)
    if real:                                                     # the bolts of the tested stacking, as run_case and nlrun build them (user, 28 Nov 2026:
        from .real_assembly import case_bolts                    # "you need to add the bolts looks like the assembly has no bolts": the page drew none)
        bolts = case_bolts(dict(real=real, tie="contact" if (tie == "contact" or kind.endswith("B")) else tie), solids)
        for s_ in solids:
            s_.pop("package_bolts", None)                         # the bolt records live in ``bolts``, not in every solid of the page
    elif quarter:
        bolts = []
    else:
        bolts = bolt_records(mod, kind, instructions, solids[:len(solids) - len(extra or [])], [p for p in pairs if max(p[0], p[2]) < len(solids) - len(extra or [])])
    design = {k: float(getattr(mod, k)) for k in ("a", "b", "c", "e_x", "e_y", "gamma", "h")}
    return dict(kind=kind, parameters=design, assembly=assembly, web=web, real=real, extra=bool(extra), quarter=bool(quarter), instructions=instructions, solids=solids_json(solids),
                pairs=[list(map(int, p)) for p in pairs], flat_c=flat_c(design["a"], design["gamma"]),
                reinforcement=reinforcement_record(), bolts=bolts_json(bolts))


def lm_fonts():
    """@font-face of Latin Modern Roman (the OpenType Computer Modern of LaTeX, GUST Font License, vendor/fonts), regular, italic and
    bold, as data URLs: the charts are set like the figures of the papers, and the page loads no font from the network."""
    import base64
    from pathlib import Path
    d = Path(__file__).parent / "vendor" / "fonts"; out = []
    for f, style, weight in (("lmroman10-regular.otf", "normal", 400), ("lmroman10-italic.otf", "italic", 400), ("lmroman10-bold.otf", "normal", 700)):
        if (d / f).exists():
            out.append('@font-face{font-family:"LM Roman";src:url(data:font/otf;base64,%s) format("opentype");font-style:%s;font-weight:%d}' % (base64.b64encode((d / f).read_bytes()).decode(), style, weight))
    return "\n".join(out)


def build_setup_page(geom, case=None, server="", path=None, results=None):
    """The page for the geometry record ``geom`` (``geometry_json``).  By default
    it comes without supports and loads, which are picked on the page; ``case``
    presets them (the solved case of a results page).  ``server`` is the API base
    URL ("" when the server itself serves the page) and ``results`` (a ``Results``
    or its dict) is mounted in the post-processing tab from the start."""
    esc = lambda o: json.dumps(o, separators=(",", ":")).replace("</", "<\\/")
    html = (TEMPLATE.replace("__EXPLORER_CSS__", EXPLORER_CSS).replace("__EXPLORER_BODY__", EXPLORER_BODY)
            .replace("__EXPLORER_JS__", EXPLORER_JS.replace("__CW__", json.dumps(COOLWARM)))
            .replace("__GEOM__", esc(geom)).replace("__CASE__", esc(case)).replace("__SERVER__", json.dumps(server)).replace("__LMFONT__", lm_fonts()))
    if results is not None:
        data = results.to_dict() if hasattr(results, "to_dict") else results
        html = html.replace("<script>\n", "<script>\nwindow.__RESULTS__ = " + esc(data) + ";\n", 1)
    if path is not None:
        Path(path).write_text(html, encoding="utf-8")
    return html


def notebook_embed(html, height=1300):
    """The page for a notebook cell.  With a server in the page the cell shows the
    page the server serves, ``<iframe src="http://127.0.0.1:8765/">``, which is a
    document of the server's own origin: its requests are same-origin and no
    content-security policy of the notebook renderer (VS Code, JupyterLab) stands
    between the page and the server, where a ``srcdoc`` copy inside the renderer's
    document could not reach it.  Without a server the page is inlined as
    ``srcdoc`` (a static page).  The link above the frame opens the same page in a
    browser tab."""
    import re
    from .explorer import _HtmlDisplay
    m = re.search(r'let SERVER = "([^"]*)"', html)
    url = m.group(1) if m and m.group(1) else ""
    style = "border:1px solid #e6e5e1;border-radius:4px;background:#fcfcfb"
    if url:
        link = f'<div style="font:12px sans-serif;color:#52514e;margin:0 0 4px">served at <a href="{url}/" target="_blank">{url}/</a></div>'
        iframe = link + f'<iframe src="{url}/" width="100%" height="{int(height)}" title="FE setup" style="{style}"></iframe>'
        return _HtmlDisplay(iframe, f"<FE setup page, served at {url}/>")
    src = html.replace("&", "&amp;").replace("'", "&#39;")
    iframe = f"<iframe srcdoc='{src}' width=\"100%\" height=\"{int(height)}\" title=\"FE setup\" style=\"{style}\"></iframe>"
    return _HtmlDisplay(iframe, f"<FE setup page embed, {len(iframe.encode()) / 1024:.0f} kB>")


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="write the setup page for an assembly")
    ap.add_argument("-o", "--out", default="outputs/setup.html")
    ap.add_argument("--kind", default="TMSE")
    ap.add_argument("--nx", type=int, default=1)
    ap.add_argument("--ny", type=int, default=1)
    ap.add_argument("--server", default="http://127.0.0.1:8765")
    a = ap.parse_args(argv)
    geom = geometry_json(a.kind, None, {"n_x": a.nx, "n_y": a.ny})
    build_setup_page(geom, None, a.server, a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
