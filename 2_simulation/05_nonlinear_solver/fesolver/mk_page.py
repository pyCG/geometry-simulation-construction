"""mk_page - the page of the M-k tool in a notebook, answered in this kernel (moment_curvature.py is the model).

Section from the module inputs, as a rectangle or typed by hand; every curvature step of M(k) with its strain and stress over the
height, and within a step every iteration of the equilibrium search; first crack, roving rupture and concrete crushing marked."""
import functools
import json
import os
import sys
import time
import uuid

import anywidget
import numpy as np
import traitlets

from . import moment_curvature as mc

HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUTS = os.path.join(HERE, "..", "outputs")
SYMMETRIC = os.path.join(HERE, "..", "..", "..", "1_geometry", "01_differentiable_geometry")
_STATE = {}
_CUTS = {}
MATERIAL_KEYS = ("E_c", "f_c", "f_t", "G_F", "s", "eps_cu", "E_r", "f_ru", "A_warp")


def _presets():
    if SYMMETRIC not in sys.path:
        sys.path.insert(0, SYMMETRIC)
    from waterbomb.symmetric import module_page as mp
    return mp


def _sig(a, n=5):
    """A list for the page, n significant digits: a step goes through the widget channel at every tick of the slider."""
    return [float("%.*g" % (n, v)) for v in np.asarray(a, float).ravel()]


def _manual(p, m):
    """Concrete typed as rows z_0 z_1 b, rovings as rows z n."""
    layers = [[float(v) for v in row.split()] for row in p["layers"].strip().splitlines() if row.strip()]
    rows = [[float(v) for v in row.split()] for row in p["rovings"].strip().splitlines() if row.strip()]
    if not layers:
        raise ValueError("no concrete layer: rows z0 z1 b")
    lo, hi = min(r[0] for r in layers), max(r[1] for r in layers)
    n_z = 400
    dz = (hi - lo) / n_z
    z = lo + (np.arange(n_z) + 0.5) * dz
    b = np.array([sum(r[2] for r in layers if r[0] <= v < r[1]) for v in z])
    z_r = np.concatenate([np.full(int(r[1]), r[0]) for r in rows]) if rows else np.zeros(0)
    width = float(b.max())
    sec = mc.Section(z, b, dz, z_r, np.full(len(z_r), m["A_warp"]), np.ones(len(z_r)), width)
    sec.loops = [[[-r[2] / 2, r[0]], [r[2] / 2, r[0]], [r[2] / 2, r[1]], [-r[2] / 2, r[1]]] for r in layers]
    return sec


def _section(body, m):
    kind, p = body["type"], body["section"]
    if kind == "rectangle":
        n = int(p["n_r"])
        sec = mc.rectangle(float(p["b_s"]), float(p["h_s"]), np.full(n, float(p["z_r"])), m["A_warp"])
        w, h = sec.width / 2.0, float(p["h_s"])
        sec.loops = [[[-w, 0.0], [w, 0.0], [w, h], [-w, h]]]
        return sec
    if kind == "manual":
        return _manual(p, m)
    d = {k: float(p[k]) for k in ("a", "b", "c", "e_x", "e_y", "gamma", "h")}
    key = json.dumps([d, int(p["n_L"]), m["A_warp"]])
    if key not in _CUTS:
        _CUTS[key] = mc.folded(d, n_l=int(p["n_L"]), m=m)
    sec = _CUTS[key]
    sec.loops = [list(map(list, q.exterior.coords)) for q in getattr(sec.shape, "geoms", [sec.shape])]
    return sec


def tm_span(p):
    """The span of the thickened module TM along y, 2 (w + e_y) with b^2 = w^2 + z^2 and z the fold height."""
    a, b, g, e_y = float(p["a"]), float(p["b"]), float(p["gamma"]), float(p["e_y"])
    z = a * (1.0 - np.sin(g)) / np.cos(g)
    if b <= z:
        raise ValueError("no TM span: b = %.1f must exceed the fold height %.1f" % (b, z))
    return float(2.0 * (np.sqrt(b * b - z * z) + e_y))


def _events(sec, mk, m, tension):
    """First crack, the steps where rovings break, the first crushing; the cause of the fall after the peak."""
    e_cr, out, broken, crushed, cracked = m["f_t"] / m["E_c"], [], 0, False, False
    i_r = int(np.argmax(mk["M"]))
    failure = None
    for i in range(1, len(mk["M"])):
        _, _, e_c, e_r = sec.forces(mk["eps_0"][i], mk["kappa"][i], m, tension)
        kk, mm = float(mk["kappa"][i - 1]), float(mk["M"][i - 1])
        if not cracked and e_c.max() > e_cr:
            cracked = True
            out.append(dict(kind="crack", i=i - 1, k=kk, M=mm, n=0))
        n_b = int((e_r * m["E_r"] > m["f_ru"]).sum()) if len(e_r) else 0
        if n_b > broken:
            out.append(dict(kind="rovings", i=i - 1, k=kk, M=mm, n=n_b - broken))
            if failure is None and i - 1 >= i_r:
                failure = "reinforcement"
            broken = n_b
        if not crushed and -e_c.min() > m["eps_cu"]:
            crushed = True
            out.append(dict(kind="concrete", i=i - 1, k=kk, M=mm, n=0))
            if failure is None and i - 1 >= i_r:
                failure = "concrete"
    return out, failure


@functools.lru_cache(maxsize=1)
def _test_data():
    """The three bending tests and their mean, deflection [mm], force [N]."""
    if OUTPUTS not in sys.path:
        sys.path.insert(0, OUTPUTS)
    import coupon_study as cs
    tests = [(np.asarray(t["w_mm"], float), np.asarray(t["F_N"], float)) for t in cs.REF["bending"].values()]
    return tests, tuple(np.asarray(v, float) for v in cs._mean_bending())


def _tests():
    """The tests for the page, sent once with the presets."""
    tests, (w_m, f_m) = _test_data()
    return dict(tests=[dict(w=_sig(x[::12], 4), F=_sig(y[::12] * 1e-3, 4)) for x, y in tests], w=_sig(w_m[::6], 4), F=_sig(f_m[::6] * 1e-3, 4),
                F_lo=float(min(y.max() for _, y in tests)) * 1e-3, F_hi=float(max(y.max() for _, y in tests)) * 1e-3,
                w_lo=float(min(x[y.argmax()] for x, y in tests)), w_hi=float(max(x[y.argmax()] for x, y in tests)))


@functools.lru_cache(maxsize=1)
def _fe_runs():
    """The stored FE runs of the bending coupon with the calibrated common set, read from the disk and never started: converged steps up to the first failed roving."""
    from . import coupon_jobs as cj
    from .coupon_html import CONVERGED
    out = {}
    for law in ("c2", "m7"):
        d = cj.JOBS / cj.job_id(dict(law=law, element="w12s9e"))
        if not (d / "bending.json").exists() or json.load(open(d / "status.json")).get("state") != "done":
            continue
        r = json.load(open(d / "bending.json"))
        ok = np.asarray(r["relres"], float) <= CONVERGED
        w, f, br = (np.asarray(r[k], float)[ok] for k in ("w_mm", "F_N", "broken"))
        keep = br == 0
        w, f = w[keep], f[keep]
        out[law] = dict(w=_sig(np.r_[0.0, w]), F=_sig(np.r_[0.0, f * 1e-3]), F_max=float(f.max()) * 1e-3, w_max=float(w[f.argmax()]), n=int(ok.sum()), n_all=len(ok))
    return out


def _compare(w, f):
    """The coupon curve [kN, mm] against the mean of the tests."""
    _, (w_m, f_m) = _test_data()
    return [[x, float((np.interp(x, w, f) / np.interp(x, w_m, f_m * 1e-3) - 1.0) * 100.0)] for x in (2.0, 10.0, 20.0, 30.0) if x <= w[-1]]


def compute(body, state=_STATE):
    t0 = time.time()
    m = {k: float(body["material"][k]) for k in MATERIAL_KEYS}
    m["eps_cu"] *= 1e-3
    mat = mc.design_strengths(m) if body.get("strengths") == "design" else m
    tension = bool(body.get("tension", True))
    sec = _section(body, mat)
    mk = sec.moment_curvature(mat, n_k=240, tension=tension)
    if len(mk["M"]) < 3:
        raise ValueError("no equilibrium: check the section and the rovings")
    events, failure = _events(sec, mk, mat, tension)
    i_r = int(np.argmax(mk["M"]))
    L, load = (tm_span(body["section"]) if body.get("span_tm") and body["type"] == "module" else float(body["span"])), body["load"]
    frac = np.linspace(0.0, 1.0, 90)[1:]
    w = [mc.beam_deflection(mk, x * mk["M_R"], L, load) for x in frac]
    if load == "point":
        y = (frac * 4.0 * mk["M_R"] / L * 1e-3).tolist()      # kN
    else:
        y = (frac * 8.0 * mk["M_R"] / sec.width / L**2 * 1e3).tolist()
    state.update(sec=sec, mk=mk, m=mat, tension=tension)
    e_u = mat["f_ru"] / mat["E_r"]
    z_lo, z_hi = float(sec.z.min()), float(sec.z.max())
    e_bot = mk["eps_0"] + mk["kappa"] * (sec.z_0 - z_lo)                         # one strain and one stress axis for all the steps
    e_top = mk["eps_0"] + mk["kappa"] * (sec.z_0 - z_hi)
    strain_axis = [1.1 * min(float(e_top.min()), -mat["eps_cu"]), 1.1 * max(float(e_bot.max()), e_u)]
    s_c_max = 1.1 * abs(float(mc.sigma_c(e_top, mat, tension).min()))             # centred on zero, the rovings need the right half
    stress_axis = [-s_c_max, s_c_max]
    return dict(strain_axis=strain_axis, stress_axis=stress_axis, k=_sig(mk["kappa"], 6), M=_sig(mk["M"], 6), i_R=i_r, M_R=mk["M_R"], k_R=mk["kappa"][i_r], events=events, failure=failure,
                width=sec.width, z_0=sec.z_0, loops=sec.loops, x_r=np.asarray(sec.x_r).tolist(), z_r=sec.z_r.tolist(), zp=_sig(sec.z[::_stride(sec)], 6),
                beam=dict(w=_sig(w), y=_sig(y), load=load, L=L), limits=dict(f_c=mat["f_c"], f_t=mat["f_t"], f_ru=mat["f_ru"], eps_cu=mat["eps_cu"], e_ru=e_u),
                dev=_compare(w, y) if body.get("coupon") else None, seconds=time.time() - t0)


def _stride(sec):
    return max(1, len(sec.z) // 100)


def _profile(sec, mat, tension, k, e0):
    n, mom, e_c, e_r = sec.forces(e0, k, mat, tension)
    s_c = mc.sigma_c(e_c, mat, tension)
    s_r = mc.sigma_r(e_r, mat)
    crushed = sec.z[e_c < -mat["eps_cu"]]
    return dict(e0=float(e0), N=float(n), M=float(mom), z_n=float(sec.z_0 + e0 / k) if k > 0 else None, top=float(e_c[-1]), bot=float(e_c[0]),
                s_c=_sig(s_c[::_stride(sec)]), e_r=_sig(e_r), s_r=_sig(s_r),
                broken=np.flatnonzero(e_r * mat["E_r"] > mat["f_ru"]).tolist(), C=float(-(np.minimum(s_c, 0.0) * sec.b).sum() * sec.dz),
                T_c=float((np.maximum(s_c, 0.0) * sec.b).sum() * sec.dz), T_r=float((sec.a_r * sec.c_r * s_r).sum()),
                crushed=[float(crushed.min()), float(crushed.max())] if len(crushed) else None)


def step(body, state=_STATE):
    """Curvature step i: every iteration of the search for eps_0."""
    sec, mk, mat, tension = state["sec"], state["mk"], state["m"], state["tension"]
    i = int(body["i"])
    k = float(mk["kappa"][i])
    if i == 0:
        p = _profile(sec, mat, tension, 1e-12, 0.0)
        return dict(i=0, k=0.0, iterations=[p])
    trace = []
    root = sec._equilibrium(k, mat, tension, float(mk["eps_0"][i - 1]), trace)
    root = float(mk["eps_0"][i]) if root is None else root
    its = [_profile(sec, mat, tension, k, e) for e, _ in trace] + [_profile(sec, mat, tension, k, root)]
    return dict(i=i, k=k, iterations=its)


def answer(path, body, state=_STATE):
    if path == "/presets":
        mp = _presets()
        keys = ("a", "b", "c", "gamma", "e_x", "e_y", "h")
        out = dict(presets={n: {k: float(v[k]) for k in keys} for n, v in mp.presets().items()},
                   material={k: (mc.LC3[k] * 1e3 if k == "eps_cu" else mc.LC3[k]) for k in MATERIAL_KEYS})
        if body.get("coupon"):
            out.update(tests=_tests(), fe=_fe_runs())
        return out
    if path == "/compute":
        return compute(body, state)
    if path == "/step":
        return step(body, state)
    if path == "/flat_c":
        from .geometry import flat_c
        return dict(c=flat_c(float(body["a"]), float(body["gamma"])))
    if path == "/save":
        mp = _presets()
        return dict(saved=str(mp.save_preset(body["name"], dict(body["values"], name=body["name"]))))
    raise ValueError("unknown request %s" % path)


_ESM = r"""
export function render({ model, el }) {
  const pending = new Map(); let seq = 0;
  model.on("msg:custom", (msg) => { const p = pending.get(msg.id); if (!p) return; pending.delete(msg.id); p(msg); });
  window[model.get("channel")] = (req) => new Promise((resolve) => { const id = ++seq; pending.set(id, resolve); model.send({ id, ...req }); });
  const frame = document.createElement("iframe");
  frame.setAttribute("width", "100%"); frame.setAttribute("height", String(model.get("height"))); frame.setAttribute("title", "M-k");
  frame.style.cssText = "border:1px solid #e6e5e1;border-radius:4px;background:#fff;box-sizing:border-box;display:block";
  frame.srcdoc = model.get("page"); el.appendChild(frame);
}
"""

PAGE = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
*{box-sizing:border-box}html,body{height:100%;margin:0}body{font:11px Georgia,'Times New Roman',serif;color:#111;background:#fff;overflow:hidden}
#app{display:grid;grid-template-columns:minmax(0,1fr) 262px;grid-template-rows:auto minmax(0,1fr);height:100vh}
#side{grid-column:1/3;border-bottom:1px solid #ddd;padding:3px 6px;display:flex;flex-wrap:wrap;gap:2px 12px;align-items:flex-start}
.g{min-width:0}.g.mat{display:block}
#sec,#s_module,#s_rectangle,#s_manual{display:flex;gap:10px;align-items:flex-start}
.col{display:flex;flex-direction:column;gap:2px;width:128px}.col.sm{width:70px}.col.st{width:112px}.col.bm{width:104px}label.c{white-space:nowrap}
.cells{display:grid;gap:2px 8px}#f_module,#f_rectangle{grid-template-columns:repeat(4,96px)}#f_mat{grid-template-columns:repeat(5,114px)}#f_module label.i,#f_rectangle label.i{grid-template-columns:minmax(0,1fr) 44px}#f_mat label.i{grid-template-columns:minmax(0,1fr) 48px}
input[type=number]::-webkit-outer-spin-button,input[type=number]::-webkit-inner-spin-button{-webkit-appearance:none;margin:0}input[type=number]{-moz-appearance:textfield}
#main{display:grid;grid-template-rows:auto auto minmax(0,1fr) minmax(0,1.25fr);min-width:0;min-height:0}
#tm{padding:1px 3px}#tm.on{background:#00549f;color:#fff;border-color:#00549f}#span:read-only{background:#eee}#strip{padding:4px 8px;border-bottom:1px solid #ddd;display:flex;gap:14px;flex-wrap:wrap;align-items:baseline}
#fail{font-weight:bold}#fail.concrete{color:#00549f}#fail.reinforcement{color:#cc071e}
#ctl{padding:3px 8px;border-bottom:1px solid #ddd;display:grid;grid-template-columns:auto 1fr auto auto 150px auto;gap:6px;align-items:center}
.row{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));min-height:0}
.w{position:relative;min-width:0;min-height:0;border-right:1px solid #eee;border-bottom:1px solid #eee}
.w canvas{position:absolute;inset:0;width:100%;height:100%}
.row3{grid-template-columns:1.5fr 1fr 1fr}
#right{border-left:1px solid #ddd;display:flex;flex-direction:column;min-height:0}
#state{padding:3px 7px;font-size:10.5px;line-height:1.36;display:grid;grid-template-columns:auto 1fr auto 1fr;column-gap:6px;border-bottom:1px solid #ddd}#state b{font-weight:normal;color:#555}
#rh,.rv{display:grid;grid-template-columns:44px 1fr 42px 42px;gap:4px;align-items:center;padding:0 7px;font-size:10px}
#rh{color:#555;border-bottom:1px solid #ddd;padding-top:2px;padding-bottom:2px}#rh span:nth-child(n+3),.rv span:nth-child(n+3){text-align:right}
#rl{overflow-y:auto;flex:1;min-height:0}.rv{height:16px;cursor:pointer}.rv:hover{background:#f2f4f6}.rv.sel{background:#fbe9d9}
.pb{height:8px;background:#e8eaed;border-radius:1px;overflow:hidden;position:relative}.pb i{display:block;height:100%;background:#cc071e}.rv.br .pb{background:repeating-linear-gradient(45deg,#cc071e,#cc071e 2px,#fff 2px,#fff 4px)}.rv.br span{color:#cc071e}
#rs{border-top:1px solid #ddd;padding:2px 7px;font-size:10.5px}
.w h4{position:absolute;left:6px;top:2px;margin:0;font-weight:normal;font-size:10.5px;color:#333;z-index:1;background:#fffc}
h3{font-size:10.5px;margin:0 0 2px;border-bottom:1px solid #ddd;font-weight:bold}
label.i{display:grid;grid-template-columns:minmax(0,1fr) 52px;align-items:center;gap:3px;white-space:nowrap}.col label.i{grid-template-columns:auto minmax(0,1fr)}
input[type=number],select,input[type=text]{width:100%;font:11px Georgia,serif;padding:1px 2px;border:1px solid #bbb;border-radius:2px}
textarea{width:130px;height:44px;display:block;font:11px monospace;border:1px solid #bbb;padding:2px}
button{font:11px Georgia,serif;padding:1px 6px;cursor:pointer}.seg button.on{background:#00549f;color:#fff;border-color:#00549f}
.seg{display:flex;margin-bottom:2px}.seg button{flex:1;padding:1px 2px}
.err{color:#cc071e}label.c{display:block;margin:1px 0}
</style></head><body><div id="app"><div id="side">
<div class="g"><h3>section</h3><div id="sec"><div class="col" id="sec_a"><div class="seg" id="type"><button data-v="module" class="on">module</button><button data-v="rectangle">flat</button><button data-v="manual">manual</button></div><label class="i" id="w_preset">preset<select id="preset"></select></label></div>
<div id="s_module"><div id="f_module" class="cells"></div><div class="col sm"><button id="flat" title="c = a(1 - sin γ)/cos² γ">c flat</button><div style="display:flex;gap:2px"><input type="text" id="pname" placeholder="name"><button id="save">save</button></div></div></div>
<div id="s_rectangle"><div id="f_rectangle" class="cells"></div></div>
<div id="s_manual"><div>concrete: z₀ z₁ b<textarea id="layers">0 15 80
15 69 16
69 84 372</textarea></div><div>rovings: z n<textarea id="rovings">7.5 12
22 2
44 2
76.7 30</textarea></div></div></div></div>
<div class="g mat"><h3>materials</h3><div id="f_mat" class="cells"></div></div>
<div class="g col st" id="g_str"><h3>strength</h3><div class="seg" id="strengths"><button data-v="mean" class="on">mean</button><button data-v="design">design</button></div>
<label class="c"><input type="checkbox" id="tension" checked> concrete in tension</label></div>
<div class="g col bm"><h3>beam</h3><div style="display:flex;gap:3px;align-items:center;white-space:nowrap">L [mm]<input type="number" id="span" value="500" step="50" style="min-width:0"><button id="tm" title="L = span of the module TM, 2(w + e_y)">TM</button></div>
<div class="seg" id="load"><button data-v="point" class="on">point</button><button data-v="uniform">uniform</button></div></div>
</div><div id="main">
<div id="strip"><span id="fail"></span><span id="res"></span><span id="msg" class="err"></span><button id="reset" style="margin-left:auto" title="back to the opening section, materials and loading">reset</button></div>
<div id="ctl"><span>step</span><input type="range" id="st" min="0" max="1" value="0"><span><button id="sp">◀</button><button id="sn">▶</button> <button id="peak">peak</button></span><span>iteration</span><input type="range" id="it" min="0" max="0" value="0"><span id="itl"></span></div>
<div class="row"><div class="w"><h4>M(k)</h4><canvas id="c_mk"></canvas></div><div class="w"><h4 id="t_beam">beam</h4><canvas id="c_beam"></canvas></div></div>
<div class="row row3"><div class="w"><h4>cross-section</h4><canvas id="c_sec"></canvas></div><div class="w"><h4>strain ε(z): <span style="color:#000">concrete</span>, <span style="color:#cc071e">reinforcement</span></h4><canvas id="c_st"></canvas></div><div class="w"><h4>σ_c, <span style="color:#cc071e">σ_r of each roving</span></h4><canvas id="c_sc"></canvas></div></div>
</div><div id="right"><div id="state"></div><div id="rh"><span>z [mm]</span><span>ε/ε_ru</span><span>ε [‰]</span><span>σ [MPa]</span></div><div id="rl"></div><div id="rs"></div></div></div><script>
const $=i=>document.getElementById(i),RED="#cc071e",BLUE="#00549f",GREY="#8899aa",ORANGE="#d55e00";
const MOD=[["a","a [mm]",120],["b","b [mm]",330],["c","c [mm]",80],["e_x","eₓ [mm]",40],["e_y","e_y [mm]",20],["gamma","γ [rad]",0.524],["h","h [mm]",15],["n_L","layers",1]];
const REC=[["b_s","b [mm]",100],["h_s","h [mm]",15],["z_r","z_r [mm]",7.5],["n_r","rovings",7]];
const MAT=[["E_c","E_c [MPa]"],["f_c","f_c [MPa]"],["f_t","f_t [MPa]"],["G_F","G_F [N/mm]"],["s","s [mm]"],["eps_cu","ε_cu [‰]"],["E_r","E_r [MPa]"],["f_ru","f_ru [MPa]"],["A_warp","A_r [mm²]"]];
const COUPON=__COUPON__,COMM="__COMM__";let tm=false,TESTS=null,FE={},STEPS={},want=0,busy=false,gen=0,R=null,S=null,itn=0,type=COUPON?"rectangle":"module",seq=0,timer=null,PRE={},SEL=-1;
function api(path,body){return window.parent[COMM]({path,body}).then(m=>{if(m.status!==200)throw new Error(m.statusText);return m.json})}
function fields(id,list){$(id).innerHTML=list.map(([k,l,v])=>`<label class="i">${l}<input type="number" id="v_${k}" value="${v??""}" step="any"></label>`).join("")}
function seg(id,cb){$(id).addEventListener("click",e=>{if(!e.target.dataset.v)return;[...$(id).children].forEach(b=>b.classList.toggle("on",b===e.target));cb(e.target.dataset.v)})}
const val=id=>$(id).querySelector("button.on").dataset.v,num=k=>parseFloat($("v_"+k).value);
function nice(lo,hi,n){if(!isFinite(lo)||!isFinite(hi)||lo===hi){lo=(lo||0)-1;hi=(hi||0)+1}const s=(hi-lo)/n,p=Math.pow(10,Math.floor(Math.log10(s))),f=s/p,d=(f<1.5?1:f<3?2:f<7?5:10)*p,t=[];for(let v=Math.ceil(lo/d)*d;v<=hi+d*1e-6;v+=d)t.push(Math.abs(v)<d*1e-6?0:v);return t}
const fmt=v=>{const a=Math.abs(v);return a>=1e4||(a<1e-2&&a>0)?v.toExponential(0):+v.toPrecision(3)+""};
function plot(id,o){const c=$(id),r=c.getBoundingClientRect(),q=window.devicePixelRatio||1;c.width=Math.max(10,r.width*q);c.height=Math.max(10,r.height*q);const g=c.getContext("2d");g.scale(q,q);const W=r.width,H=r.height,L=38,Rr=8,T=16,B=26;
 const xs=[],ys=[];(o.s||[]).forEach(s=>{s.x.forEach(v=>isFinite(v)&&xs.push(v));s.y.forEach(v=>isFinite(v)&&ys.push(v))});(o.p||[]).forEach(p=>{if(isFinite(p.x))xs.push(p.x);if(isFinite(p.y))ys.push(p.y)});
 const mm=(a,d)=>a.length?[Math.min(...a.slice(0,50000)),Math.max(...a.slice(0,50000))]:d;let [x0,x1]=o.xl||mm(xs,[0,1]),[y0,y1]=o.yl||mm(ys,[0,1]);if(x0===x1){x0-=1;x1+=1}if(y0===y1){y0-=1;y1+=1}if(!o.xl){const d=(x1-x0)*.05;x0-=d;x1+=d}if(!o.yl){const d=(y1-y0)*.07;y0-=d;y1+=d}
 const X=v=>L+(v-x0)/(x1-x0)*(W-L-Rr),Y=v=>H-B-(v-y0)/(y1-y0)*(H-B-T);c._inv=(px)=>x0+(px-L)/(W-L-Rr)*(x1-x0);
 g.strokeStyle="#ccc";g.fillStyle="#333";g.font="9.5px Georgia,serif";g.lineWidth=.6;
 nice(x0,x1,W<190?3:4).forEach(v=>{g.beginPath();g.moveTo(X(v),H-B);g.lineTo(X(v),H-B+3);g.stroke();g.textAlign="center";g.fillText(fmt(v),X(v),H-B+12)});
 nice(y0,y1,4).forEach(v=>{g.beginPath();g.moveTo(L-3,Y(v));g.lineTo(L,Y(v));g.stroke();g.textAlign="right";g.fillText(fmt(v),L-5,Y(v)+3)});
 g.strokeStyle="#888";g.beginPath();g.moveTo(L,T);g.lineTo(L,H-B);g.lineTo(W-Rr,H-B);g.stroke();g.textAlign="center";g.fillText(o.xt||"",L+(W-L-Rr)/2,H-3);g.save();g.translate(9,T+(H-B-T)/2);g.rotate(-Math.PI/2);g.fillText(o.yt||"",0,0);g.restore();
 g.save();g.beginPath();g.rect(L,T-4,W-L-Rr,H-B-T+6);g.clip();
 (o.band||[]).forEach(b=>{g.fillStyle=b.c;g.fillRect(L,Math.min(Y(b.a),Y(b.b)),W-L-Rr,Math.abs(Y(b.b)-Y(b.a)))});
 (o.hl||[]).forEach(l=>{g.strokeStyle=l.c||GREY;g.setLineDash(l.d||[]);g.lineWidth=.7;g.beginPath();g.moveTo(L,Y(l.v));g.lineTo(W-Rr,Y(l.v));g.stroke();g.setLineDash([])});{const hs=(o.hl||[]).filter(l=>l.t).map(l=>({l,y:Y(l.v)-2})).sort((a,b)=>b.y-a.y);let prev=1e9;hs.forEach(e=>{e.y=Math.min(e.y,prev-12);prev=e.y});const up=Math.max(0,T+10-(hs.length?hs[hs.length-1].y:T+10));g.textAlign="right";hs.forEach(e=>{g.fillStyle=e.l.c||GREY;g.fillText(e.l.t,W-Rr-2,e.y+up)})}
 (o.vl||[]).forEach(l=>{g.strokeStyle=l.c||GREY;g.setLineDash(l.d||[]);g.lineWidth=.7;g.beginPath();g.moveTo(X(l.v),T);g.lineTo(X(l.v),H-B);g.stroke();g.setLineDash([]);if(l.t){g.fillStyle=l.c||GREY;const rt=X(l.v)>W-Rr-34;g.textAlign=rt?"right":"left";g.fillText(l.t,X(l.v)+(rt?-2:2),T+9)}});
 (o.s||[]).forEach(s=>{if(s.fill){g.fillStyle=s.fill;g.beginPath();s.x.forEach((v,i)=>{i?g.lineTo(X(v),Y(s.y[i])):g.moveTo(X(v),Y(s.y[i]))});if(s.base!==undefined){g.lineTo(X(s.base),Y(s.y[s.y.length-1]));g.lineTo(X(s.base),Y(s.y[0]))}g.closePath();g.fill()}
  if(s.w!==0){g.strokeStyle=s.c||"#000";g.lineWidth=s.w||1.2;g.setLineDash(s.d||[]);g.beginPath();s.x.forEach((v,i)=>{i?g.lineTo(X(v),Y(s.y[i])):g.moveTo(X(v),Y(s.y[i]))});g.stroke();g.setLineDash([])}});
 (o.p||[]).forEach(p=>{const x=X(p.x),y=Y(p.y),z=p.z||2;g.strokeStyle=g.fillStyle=p.c||"#000";g.lineWidth=p.lw||1.3;if(p.m==="x"){g.beginPath();g.moveTo(x-z,y-z);g.lineTo(x+z,y+z);g.moveTo(x+z,y-z);g.lineTo(x-z,y+z);g.stroke()}else if(p.m==="t"){g.beginPath();g.moveTo(x,y-z);g.lineTo(x+z,y+z);g.lineTo(x-z,y+z);g.closePath();g.fill()}else{g.beginPath();g.arc(x,y,z,0,7);g.fill()}if(p.t){g.font="9.5px Georgia,serif";g.textAlign=p.a||"left";g.fillText(p.t,x+(p.a==="right"?-4:4),y-4)}});
 if(o.arc){const a=o.arc,cx=X(0),cy=Y(a.z),dy=Math.min(30,H-B-cy-2);if(dy>6){const py=cy+dy,z2=y0+(H-B-py)/(H-B-T)*(y1-y0),px=X(a.k*(a.z-z2));g.strokeStyle="#111";g.lineWidth=.8;g.beginPath();g.arc(cx,cy,dy*.8,Math.atan2(py-cy,px-cx),Math.PI/2);g.stroke();g.fillStyle="#111";g.font="9.5px Georgia,serif";const fit=px+6+74<W-Rr;g.textAlign=fit?"left":"right";g.strokeStyle="#fff";g.lineWidth=3;g.strokeText(a.t,fit?px+6:cx-4,py-2);g.fillText(a.t,fit?px+6:cx-4,py-2)}}
 if(o.cursor){const a=o.cursor,px=X(a.x),py=Y(a.y);g.strokeStyle=ORANGE;g.lineWidth=.8;g.setLineDash([3,2]);g.beginPath();g.moveTo(px,H-B);g.lineTo(px,py);g.lineTo(L,py);g.stroke();g.setLineDash([]);g.fillStyle=ORANGE;g.beginPath();g.arc(px,py,3.5,0,7);g.fill();
  g.font="bold 10px Georgia,serif";const lf=px>L+130;g.textAlign=lf?"right":"left";const low=!lf||py<T+26,tx=lf?px-(low?12:7):px+7,ty=low?py+16:py-7;g.strokeStyle="#fff";g.lineWidth=3;g.strokeText(a.t,tx,ty);g.fillStyle="#111";g.fillText(a.t,tx,ty);g.font="9.5px Georgia,serif"}
 if(o.notes){g.font="9.5px Georgia,serif";g.textAlign="right";o.notes.forEach((t,n)=>{const y=H-B-5-(o.notes.length-1-n)*12;g.strokeStyle="#fff";g.lineWidth=3;g.strokeText(t,W-Rr-2,y);g.fillStyle="#111";g.fillText(t,W-Rr-2,y)})}
 g.restore();
 if(o.x2){const a=o.x2;g.strokeStyle=g.fillStyle=RED;g.lineWidth=.6;g.font="9.5px Georgia,serif";g.textAlign="center";nice(0,x1/a.f,3).filter(v=>v>=0&&v<=x1/a.f).forEach(v=>{g.beginPath();g.moveTo(X(v*a.f),T-4);g.lineTo(X(v*a.f),T-7);g.stroke();g.fillText(fmt(v),X(v*a.f),T-8)});}}
const MARK={crack:{c:"#000",m:"o",t:"first crack"},rovings:{c:RED,m:"x",t:"rovings rupture"},concrete:{c:BLUE,m:"t",t:"concrete crushed"}};
function draw(){if(!R)return;const keep=$("rl").scrollTop;requestAnimationFrame(()=>$("rl").scrollTop=keep);const i=+$("st").value,P=S?S.iterations[Math.min(itn,S.iterations.length-1)]:null;
 // section
 const sp=[];R.loops.forEach(l=>sp.push({x:l.map(q=>q[0]),y:l.map(q=>q[1]),c:"#000",w:.8,fill:"#d9d9d9"}));const br=new Set(P?P.broken:[]);
 const pts=R.z_r.map((z,n)=>br.has(n)?{x:R.x_r[n],y:z,c:RED,m:"x",z:4,lw:1.6}:{x:R.x_r[n],y:z,c:RED,z:2.8});if(SEL>=0&&SEL<R.z_r.length)pts.push({x:R.x_r[SEL],y:R.z_r[SEL],c:ORANGE,z:4.4});
 const xs=R.loops.flat().map(q=>q[0]),zs=[...R.loops.flat().map(q=>q[1])],pad=(Math.max(...zs)-Math.min(...zs))*.12;
 const hl=[];if(P&&P.z_n!==null&&P.z_n>Math.min(...zs)-pad&&P.z_n<Math.max(...zs)+pad)hl.push({v:P.z_n,c:BLUE,d:[4,2],t:"z_n"});hl.push({v:R.z_0,c:GREY,d:[1,2],t:"z₀"});
 const band=P&&P.crushed?[{a:P.crushed[0],b:P.crushed[1],c:"#00549f55"}]:[];
 const zl=[Math.min(...zs)-pad,Math.max(...zs)+pad];plot("c_sec",{s:sp,p:pts,hl,band,xt:"x [mm]",yt:"z [mm]",yl:zl});
 // M-k
 const seen={},mp=[];R.events.forEach(e=>{const lab=seen[e.kind]?null:MARK[e.kind].t;seen[e.kind]=1;mp.push({x:e.k*1e3,y:e.M*1e-6,c:MARK[e.kind].c,m:MARK[e.kind].m,z:e.kind==="crack"?2.5:4.5,lw:1.7,t:lab,a:e.k>0.5*R.k_R?"right":"left"})});
 plot("c_mk",{s:[{x:R.k.map(v=>v*1e3),y:R.M.map(v=>v*1e-6),c:RED,w:1.3}],p:mp,cursor:{x:R.k[i]*1e3,y:R.M[i]*1e-6,t:`M = ${(R.M[i]*1e-6).toPrecision(3)} kN m, k = ${(R.k[i]*1e3).toPrecision(3)} 1/m`},hl:[{v:R.M_R*1e-6,c:GREY,d:[3,2],t:"M_R"}],xt:"k [1/m]",yt:"M [kN m]"});
 // beam
 const bs=[{x:R.beam.w,y:R.beam.y,c:RED,w:1.3}];
 const n0=R.beam.w.length-1,yT=R.M[i]/R.M_R*R.beam.y[n0];let cur=null;if(i<=R.i_R){let j=0;while(j<n0&&R.beam.y[j]<yT)j++;const y0=j?R.beam.y[j-1]:0,w0=j?R.beam.w[j-1]:0,wT=R.beam.y[j]>y0?w0+(yT-y0)/(R.beam.y[j]-y0)*(R.beam.w[j]-w0):R.beam.w[j];cur={x:wT,y:yT,t:`${R.beam.load==="point"?`F = ${yT.toPrecision(3)} kN`:`q = ${yT.toPrecision(3)} kN/m²`}, w = ${wT.toPrecision(3)} mm`}}
 const be=[];const n=R.beam.w.length-1;be.push({x:R.beam.w[n],y:R.beam.y[n],c:R.failure==="concrete"?BLUE:RED,m:R.failure==="concrete"?"t":"x",z:4,lw:1.6});
 if(COUPON){// the tests and the stored FE runs of the bending coupon, under the curve of the fields
  const un=[],bn=[],FC={c2:"#ef6c00",m7:"#00838f"},FN={c2:"Cem2",m7:"M7"},fe=[];TESTS.tests.forEach(t=>un.push({x:t.w,y:t.F,c:"#7d8894",w:.8}));un.push({x:TESTS.w,y:TESTS.F,c:"#000",w:1.3});
  Object.entries(FE).forEach(([k,v])=>{un.push({x:v.w,y:v.F,c:FC[k],w:1.1});v.w.forEach((x,m)=>{if(m)be.push({x,y:v.F[m],c:FC[k],z:1.5})});fe.push(`${FN[k]} ${v.F_max.toFixed(3)} kN at ${v.w_max.toFixed(1)} mm`)});bs.unshift(...un);
  bn.push(`M-k: ${R.beam.y[n].toFixed(3)} kN at ${R.beam.w[n].toFixed(1)} mm, ${R.failure==="concrete"?"concrete crushed":R.failure==="reinforcement"?"rovings failed":"no failure"}`);
  bn.push(`tests: ${TESTS.F_lo.toFixed(3)} to ${TESTS.F_hi.toFixed(3)} kN at ${TESTS.w_lo.toFixed(1)} to ${TESTS.w_hi.toFixed(1)} mm`);if(R.dev&&R.dev.length)bn.push("to the mean: "+R.dev.map(d=>`${d[1]>0?"+":""}${d[1].toFixed(0)} % at ${d[0]}`).join(", ")+" mm");if(fe.length)bn.push("FE, stored: "+fe.join(", "));
  if(num("b_s")!==100||num("h_s")!==15||num("z_r")!==7.5||num("n_r")!==7||parseFloat($("span").value)!==500)bn.push("tests and FE: 100 x 15 mm, 7 rovings at 7.5 mm, L 500 mm");
  plot("c_beam",{s:bs,p:be,cursor:cur,notes:bn,xt:"w [mm]",yt:"F [kN]"})}
 else{$("t_beam").textContent=(R.beam.load==="point"?"beam, F at mid-span":"beam, uniform load")+(tm?`, L = ${R.beam.L.toFixed(1)} mm, TM span`:"");plot("c_beam",{s:bs,p:be,cursor:cur,xt:"w [mm]",yt:R.beam.load==="point"?"F [kN]":"q [kN/m²]"})}
 const l=R.limits,it=S?S.iterations:[];
 if(!P)return;
 // strain
 plot("c_st",{arc:P.z_n!==null?{z:P.z_n,k:S.k*1e3,t:`k = 1/r = ${(S.k*1e3).toPrecision(3)} 1/m`}:null,s:[{x:P.e_c.map(v=>Math.max(v,0)*1e3),y:P.z,w:0,fill:"#cc071e44",base:0},{x:P.e_c.map(v=>Math.min(v,0)*1e3),y:P.z,w:0,fill:"#00549f44",base:0},{x:P.e_c.map(v=>v*1e3),y:P.z,c:"#000",w:1.2}],p:[...R.z_r.map((z,n)=>br.has(n)?{x:P.e_r[n]*1e3,y:z,c:RED,m:"x",z:4}:{x:P.e_r[n]*1e3,y:z,c:RED,z:2.8}),{x:P.e0*1e3,y:R.z_0,c:BLUE,z:2.5,t:"ε₀"}],vl:[{v:0,c:"#bbb"},{v:-l.eps_cu*1e3,c:BLUE,d:[3,2],t:"−ε_cu"},{v:l.e_ru*1e3,c:RED,d:[3,2],t:"ε_ru"}],hl:P.z_n!==null?[{v:P.z_n,c:BLUE,d:[4,2],t:"z_n"}]:[],band,yl:zl,xl:R.strain_axis.map(v=>v*1e3),xt:"ε [‰]",yt:"z [mm]"});
 // concrete stress
 const fr=R.stress_axis[1]/(1.05*l.f_ru);
 plot("c_sc",{x2:{f:fr},s:[{x:P.s_c,y:P.z,c:"#000",w:1,fill:"#8899aa88",base:0},...R.z_r.map((z,n)=>({x:[0,P.s_r[n]*fr],y:[z,z],c:RED,w:1.8}))],p:R.z_r.flatMap((z,n)=>br.has(n)?[{x:0,y:z,c:RED,m:"x",z:3}]:[]),vl:[{v:0,c:"#bbb"},{v:-l.f_c,c:BLUE,d:[3,2],t:"−f_c"},{v:l.f_t,c:RED,d:[3,2],t:"f_t"}],hl:P.z_n!==null?[{v:P.z_n,c:BLUE,d:[4,2],t:"z_n"}]:[],band,yl:zl,xl:R.stress_axis,xt:"σ_c [MPa], upper axis σ_r [MPa]",yt:"z [mm]"});
 const f=(v,d=2)=>v===null?"–":v.toFixed(d);
 $("state").innerHTML=`<b>step</b><span>${i} / ${R.k.length-1}</span><b>iter.</b><span>${itn+1} / ${it.length}</span><b>k</b><span>${(S.k*1e3).toFixed(3)} 1/m</span><b>ε₀</b><span>${f(P.e0*1e3,3)} ‰</span><b>M</b><span>${f(P.M*1e-6,3)} kN m</span><b>N</b><span>${P.N.toExponential(1)} N</span><b>ε_top</b><span>${f(P.top*1e3,2)} ‰</span><b>ε_bot</b><span>${f(P.bot*1e3,2)} ‰</span><b>z_n</b><span>${f(P.z_n,1)} mm</span><b>C</b><span>${f(P.C*1e-3)} kN</span><b>T_c</b><span>${f(P.T_c*1e-3)} kN</span><b>T_r</b><span>${f(P.T_r*1e-3)} kN</span><b>failed</b><span style="color:${P.broken.length?RED:"#111"}">${P.broken.length} / ${R.z_r.length}</span><b>crushed</b><span style="color:${P.crushed?BLUE:"#111"}">${P.crushed?f(P.crushed[1]-P.crushed[0],1)+" mm":"no"}</span>`;
 const order=R.z_r.map((z,n)=>n).sort((a,b)=>R.z_r[a]-R.z_r[b]||R.x_r[a]-R.x_r[b]);
 $("rl").innerHTML=order.map(n=>{const u=Math.max(P.e_r[n],0)/l.e_ru,bk=br.has(n);return `<div class="rv${bk?" br":""}${n===SEL?" sel":""}" data-n="${n}" title="x = ${R.x_r[n].toFixed(1)} mm"><span>${R.z_r[n].toFixed(1)}</span><div class="pb"><i style="width:${bk?0:Math.min(u,1)*100}%"></i></div><span>${(P.e_r[n]*1e3).toFixed(2)}</span><span>${bk?"failed":P.s_r[n].toFixed(0)}</span></div>`}).join("");
 $("rs").textContent=`${R.z_r.length} rovings`;
 $("itl").textContent=`${itn+1} / ${it.length}`}
function useStep(r){S=r;$("it").max=r.iterations.length-1;itn=r.iterations.length-1;$("it").value=itn;draw()}
function setStep(i){i=Math.max(0,Math.min(R.k.length-1,i));$("st").value=i;want=i;if(STEPS[i]){useStep(STEPS[i]);return}if(busy)return;busy=true;const g=gen;
 api("/step",{i}).then(r=>{busy=false;if(g!==gen){setStep(want);return}r.iterations.forEach(P=>{P.z=R.zp;P.e_c=R.zp.map(z=>P.e0+r.k*(R.z_0-z))});STEPS[i]=r;if(want===i)useStep(r);else setStep(want)}).catch(e=>{busy=false;$("msg").textContent=e.message})}
function inputs(){const o={type,material:Object.fromEntries(MAT.map(([k])=>[k,num(k)])),strengths:val("strengths"),tension:$("tension").checked,span:parseFloat($("span").value),load:val("load"),coupon:COUPON,span_tm:tm};
 if(type==="module")o.section=Object.fromEntries(MOD.map(([k])=>[k,num(k)]));if(type==="rectangle")o.section=Object.fromEntries(REC.map(([k])=>[k,num(k)]));if(type==="manual")o.section={layers:$("layers").value,rovings:$("rovings").value};return o}
function run(){$("msg").textContent="";const my=++seq;api("/compute",inputs()).then(r=>{if(my!==seq)return;R=r;if(tm)$("span").value=+r.beam.L.toFixed(1);gen++;STEPS={};$("st").max=r.k.length-1;
 const F=r.failure==="concrete"?"failure: concrete crushed":r.failure==="reinforcement"?"failure: reinforcement rupture":"no failure in the curve";$("fail").textContent=F;$("fail").className=r.failure||"";
 const b=r.beam,top=b.y[b.y.length-1];$("res").textContent=`M_R = ${(r.M_R*1e-6).toFixed(3)} kN m · M_R/width = ${(r.M_R/r.width*1e-3).toFixed(2)} kN m/m · ${b.load==="point"?"F_R = "+top.toFixed(3)+" kN":"q_R = "+top.toFixed(2)+" kN/m²"} · w = ${b.w[b.w.length-1].toFixed(1)} mm · width ${r.width.toFixed(0)} mm · rovings ${r.z_r.length}`;
 setStep(r.i_R)}).catch(e=>{$("msg").textContent=e.message;$("fail").textContent="";$("res").textContent=""})}
const later=()=>{clearTimeout(timer);timer=setTimeout(run,200)};
function show(){["module","rectangle","manual"].forEach(t=>$("s_"+t).style.display=t===type?"":"none");$("w_preset").style.display=type==="module"?"":"none";$("tm").style.display=type==="module"?"":"none";if(type!=="module"&&typeof setTm==="function")setTm(false);if(type==="rectangle"&&!later._set){$("span").value=500}if(type==="module"){$("span").value=Math.max(+$("span").value,1500)}}
seg("type",v=>{type=v;$("load").querySelectorAll("button").forEach(b=>b.classList.toggle("on",b.dataset.v===(v==="rectangle"?"point":"uniform")));$("span").value=v==="rectangle"?500:1500;show();later()});seg("strengths",later);seg("load",later);
$("side").addEventListener("input",later);$("st").addEventListener("input",e=>setStep(+e.target.value));$("it").addEventListener("input",e=>{itn=+e.target.value;draw()});
$("rl").addEventListener("click",e=>{const q=e.target.closest(".rv");if(!q)return;SEL=+q.dataset.n===SEL?-1:+q.dataset.n;const t=$("rl").scrollTop;draw();$("rl").scrollTop=t});
$("sp").onclick=()=>setStep(+$("st").value-1);$("sn").onclick=()=>setStep(+$("st").value+1);$("peak").onclick=()=>setStep(R.i_R);
$("c_mk").addEventListener("click",e=>{const r=e.target.getBoundingClientRect(),k=e.target._inv(e.clientX-r.left)*1e-3;let b=0,d=1e9;R.k.forEach((v,n)=>{const q=Math.abs(v-k);if(q<d){d=q;b=n}});setStep(b)});
$("preset").addEventListener("change",()=>{const p=PRE[$("preset").value];if(p)Object.entries(p).forEach(([k,v])=>{const f=$("v_"+k);if(f)f.value=v});later()});
$("flat").onclick=()=>api("/flat_c",{a:num("a"),gamma:num("gamma")}).then(r=>{$("v_c").value=+r.c.toFixed(3);later()});
$("save").onclick=()=>{const n=$("pname").value.trim();if(!n){$("msg").textContent="name the preset";return}api("/save",{name:n,values:Object.fromEntries(MOD.filter(q=>q[0]!=="n_L").map(([k])=>[k,num(k)]))}).then(()=>api("/presets",{})).then(r=>{PRE=r.presets;fillPresets(n)}).catch(e=>$("msg").textContent=e.message)};
function fillPresets(c){$("preset").innerHTML=Object.keys(PRE).map(n=>`<option ${n===c?"selected":""}>${n}</option>`).join("")}
const TEXT={layers:$("layers").value,rovings:$("rovings").value};let MATD={};
function setTm(v){tm=v&&type==="module";$("tm").classList.toggle("on",tm);$("span").readOnly=tm}
function setSeg(id,v){[...$(id).children].forEach(b=>b.classList.toggle("on",b.dataset.v===v))}
function reset(){clearTimeout(timer);SEL=-1;setTm(false);if(!COUPON){type="module";setSeg("type","module")}MOD.forEach(([k,,v])=>$("v_"+k).value=v);REC.forEach(([k,,v])=>$("v_"+k).value=v);const p=PRE["WB2.0"];if(p){$("preset").value="WB2.0";Object.entries(p).forEach(([k,v])=>{const f=$("v_"+k);if(f)f.value=v})}
 MAT.forEach(([k])=>$("v_"+k).value=MATD[k]);Object.entries(TEXT).forEach(([k,v])=>$(k).value=v);$("pname").value="";setSeg("strengths","mean");$("tension").checked=true;setSeg("load",COUPON?"point":"uniform");show();$("span").value=COUPON?500:1500;run()}
$("reset").onclick=reset;$("tm").onclick=()=>{setTm(!tm);later()};
new ResizeObserver(()=>draw()).observe($("main"));
fields("f_module",MOD);fields("f_rectangle",REC);fields("f_mat",MAT);show();
if(COUPON){["sec_a","g_str","load"].forEach(i=>$(i).style.display="none");$("t_beam").innerHTML='bending coupon: <span style="color:#7d8894">tests</span>, mean, <span style="color:#cc071e">M-k</span>, <span style="color:#ef6c00">Cem2</span>, <span style="color:#00838f">M7</span>'}
api("/presets",{coupon:COUPON}).then(r=>{PRE=r.presets;TESTS=r.tests;FE=r.fe||{};fillPresets("WB2.0");MAT.forEach(([k])=>{MATD[k]=+(+r.material[k]).toPrecision(6);$("v_"+k).value=MATD[k]});$("load").querySelectorAll("button").forEach(b=>b.classList.toggle("on",b.dataset.v===(COUPON?"point":"uniform")));$("span").value=COUPON?500:1500;run()}).catch(e=>$("msg").textContent=e.message);
</script></body></html>"""


def page(coupon=False, comm="__mk_comm"):
    return PAGE.replace("__COUPON__", "true" if coupon else "false").replace("__COMM__", comm)


class MKPage(anywidget.AnyWidget):
    """The M-k page, answered in this kernel; coupon=True is the page of a rectangular section against the bending tests."""
    _esm = _ESM
    page = traitlets.Unicode("").tag(sync=True)
    height = traitlets.Int(720).tag(sync=True)
    channel = traitlets.Unicode("").tag(sync=True)

    def __init__(self, coupon=False, height=720, **kw):
        super().__init__(height=height, **kw)
        self.channel = "__mk_comm_" + uuid.uuid4().hex
        self.page = page(coupon, self.channel)
        self._state = {}
        self.on_msg(self._handle)

    def _handle(self, widget, content, buffers):
        rid = content.get("id")
        try:
            self.send(dict(id=rid, status=200, json=answer(content.get("path", "/presets"), content.get("body") or {}, self._state)))
        except Exception as e:                                # the page shows the message
            self.send(dict(id=rid, status=500, statusText="%s: %s" % (type(e).__name__, e)))
