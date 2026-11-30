"""
Interactive 3D viewer of the webs and the sandwich (web.py, sandwich.py): a
self-contained HTML page with three.js inlined (vendor/three.min.js, MIT), for
notebooks/wb_web_sandwich.ipynb and as a standalone file.

    page = viewer_page(wb, scope="assembly", modules=modules, **params)
    show(page)                     # iframe in the notebook, no kernel needed to orbit
    save(page, "viewer.html")      # standalone file

Scopes: "module" (module O with its parts and layer tiles), "patch" (module O and
its eight closest neighbours), "assembly" (the modules given, the whole design).
The page has toggles per part, an explode slider that moves the skins (layers,
pads, ribs, their bolts) apart along the normals of their modules, a section plane
in x, y or z, the views iso / top / bottom / front / side, and orbit (drag), zoom
(wheel) and pan (shift + drag).  The parameters are set in Python:
viewer_controls() rebuilds the module (a, b, c, gamma, e_x, e_y, h) and redraws
the page from ipywidgets sliders (thicknesses, x_w, scope), keeping the view.

Run as a script to write the three pages of a design (all thicknesses h, x_w in
the middle of the widest free interval):

    python -m waterbomb.symmetric.view3d [--design NAME] [--out DIR]   (default outputs/web_sandwich/NAME)
"""
import argparse
import base64
import html
import json
from pathlib import Path

import numpy as np

from . import sandwich as sw
from .web_figures import ear_clip

VENDOR = Path(__file__).resolve().parent / "vendor" / "three.min.js"

#: group: (label, colour, opacity, visible)
GROUPS = {
    "module": ("module O", "#e6e2db", 1.0, True),
    "modules": ("modules", "#ebe8e2", 1.0, True),
    "upper_web": ("upper webs (xz, yz)", "#9bd18f", 1.0, True),
    "lower_web": ("lower webs (x = ±x_w)", "#3f9a33", 1.0, True),
    "pad": ("pads", "#7f95bd", 1.0, True),
    "rib": ("ribs", "#7f95bd", 1.0, True),
    "lower_layer": ("lower layer", "#c3cde0", 1.0, True),
    "upper_layer": ("upper layer", "#d5ddeb", 0.3, True),
    "layer_bolts": ("bolts of the layers", "#3a3a3a", 1.0, True),
    "tmseb_bolts": ("bolts between modules (TMSEB)", "#a06a28", 1.0, True),
}


# ── scene ─────────────────────────────────────────────────────────────────────

def _b64(a, dtype):
    return base64.b64encode(np.ascontiguousarray(a, dtype=dtype).tobytes()).decode("ascii")


def _convex(P):
    """True when the planar polygon P (k x 3) is convex: every turn has the
    sense of its Newell normal (fans are exact there, ear clipping elsewhere)."""
    cross = lambda u, v: u[:, [1, 2, 0]] * v[:, [2, 0, 1]] - u[:, [2, 0, 1]] * v[:, [1, 2, 0]]
    Q = np.roll(P, -1, axis=0)
    n = cross(P, Q).sum(axis=0)
    e = Q - P
    turns = cross(e, np.roll(e, -1, axis=0)) @ n
    return bool(np.all(turns >= -1e-9 * (n @ n)))


class Scene:
    """Meshes stored once (local frame) and instances (mesh, group, 4x4 matrix,
    explode sign)."""

    def __init__(self):
        self.meshes, self.instances = {}, []

    def mesh(self, key, X, F):
        if key in self.meshes:
            return key
        X = np.asarray(X, float)
        tris = []
        for f in F:
            f = list(f)
            if len(f) < 3:
                continue
            P = X[f]
            if len(f) == 3 or _convex(P):
                tris += [[f[0], f[k], f[k + 1]] for k in range(1, len(f) - 1)]
                continue
            try:
                ears, _ = ear_clip(P)
            except (ValueError, ZeroDivisionError, FloatingPointError):
                ears = [(0, k, k + 1) for k in range(1, len(f) - 1)]
            tris += [[f[i] for i in t] for t in ears]
        if not tris:
            self.meshes[key] = None
            return key
        used = sorted({i for t in tris for i in t})
        remap = {i: k for k, i in enumerate(used)}
        self.meshes[key] = {"p": _b64(X[used].ravel(), np.float32),
                            "i": _b64([remap[i] for t in tris for i in t], np.uint32)}
        return key

    def add(self, key, group, A=np.eye(3), b=np.zeros(3), sign=0):
        if self.meshes.get(key) is None:
            return
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = A, b
        self.instances.append({"m": key, "g": group, "M": M.T.ravel().round(9).tolist(), "s": sign})

    def data(self, info="", groups=None):
        present = {inst["g"] for inst in self.instances}
        groups = [{"name": g, "label": l, "color": c, "opacity": o, "visible": v}
                  for g, (l, c, o, v) in GROUPS.items() if g in present]
        meshes = {k: v for k, v in self.meshes.items() if v is not None}
        return {"meshes": meshes, "instances": self.instances, "groups": groups, "info": info}


def _bolt_mesh(wb, points, z_head, z_nut, n_seg=14):
    """Bolts of a layer along z in the module frame: one solid per point."""
    X_all, F_all, off = [], [], 0
    for (x, y), zh, zn in zip(points, z_head, z_nut):
        d_b, d_head, h_head = wb.layer_bolt_size()
        X, F, _, _ = wb.bolt_solid(np.array([x, y, 0.5 * (zh + zn)]), np.array([x, y, zh]),
                                   d_b / 2, d_head / 2, h_head, n_seg, p_exit_new=np.array([x, y, zn]))
        X_all.append(X)
        F_all += [[i + off for i in f] for f in F]
        off += len(X)
    return (np.vstack(X_all), F_all) if X_all else (np.zeros((0, 3)), [])


def _layer_bolts(wb, part, t_lo, t_up, t_xz, t_yz, x_w, t_lw):
    """Bolts of the layers of one catalogue type, split into lower and upper."""
    bolts = wb.sandwich_bolts(t_lo, t_up, None, t_xz, t_yz, x_w, t_lw)
    _, quarters = wb._catalogue_signs(part)
    out = {}
    for layer in ("lower", "upper"):
        pts, zh, zn, seen = [], [], [], set()
        for bo in bolts:
            if bo["layer"] != layer:
                continue
            for sx, sy in quarters:
                p = (round(sx * bo["x"], 6), round(sy * bo["y"], 6))
                if p in seen:
                    continue
                seen.add(p)
                pts.append(p)
                zh.append(bo["z_head"])
                zn.append(bo["z_nut"])
        out[layer] = _bolt_mesh(wb, pts, zh, zn)
    return out


def _layer_tile(wb, which, t, Y, S_x):
    """The layer over module O alone, |x| <= S_x, |y| <= Y: its face follows the
    segments of layer_segments (faceted at the kinks), the outer face is offset
    by t and mitred at the kinks, the ends are normal to the layer."""
    sgn = 1.0 if which == "upper" else -1.0
    lines = [(c0, cy) for y0, _, (c0, _, cy) in wb.layer_segments(which) if y0 < Y]
    kinks = [y1 for y0, y1, _ in wb.layer_segments(which) if y0 < Y][:-1]
    inner = [(y, c0 + cy * y) for y, (c0, cy) in zip(kinks, lines)] + [(Y, lines[-1][0] + lines[-1][1] * Y)]
    off = [(c0 + sgn * t * np.hypot(1.0, cy), cy) for c0, cy in lines]
    outer = [((b0 - a0) / (ay - by), a0 + ay * (b0 - a0) / (ay - by)) for (a0, ay), (b0, by) in zip(off[:-1], off[1:])]
    c0, cy = lines[-1]
    outer.append(tuple(np.array(inner[-1]) + sgn * t * np.array([-cy, 1.0]) / np.hypot(1.0, cy)))
    full = lambda half: [(-y, z) for y, z in reversed(half)] + half
    S = np.array(full(inner) + full(outer)[::-1])
    n = len(S)
    X = np.vstack([np.c_[np.full(n, -S_x), S], np.c_[np.full(n, S_x), S]])
    F = [list(range(n))[::-1], list(range(n, 2 * n))] + [[k, (k + 1) % n, n + (k + 1) % n, n + k] for k in range(n)]
    return X, F


def build_scene(wb, scope="module", modules=None, t_xz=0.0, t_yz=0.0, x_w=None, t_lw=0.0, t_lo=None, t_up=None,
                tmseb=True, level=True):
    """Scene of the module, the patch or an assembly with all parts of the
    webs and the sandwich; level turns a curved assembly crown up."""
    t_lo = wb.h if t_lo is None else t_lo
    t_up = wb.h if t_up is None else t_up
    wb.check_sandwich(t_lo, t_up, t_xz, t_yz, x_w, t_lw)       # only valid sandwiches are drawn
    if scope == "module":
        modules = [{"index": 0, "type": "E", "transform": (np.eye(3), np.zeros(3))}]
    elif scope == "patch":
        modules = wb.assemble_instructions("TMSE", sw.PATCH)
    elif modules is None:
        raise ValueError("scope 'assembly' needs the modules")

    R = np.eye(3)
    if level and scope == "assembly":
        rows = sw.assembly_rows(wb, modules, wb.sandwich_levels()["z_lo"])
        phi = -np.mean([r[0] for r in rows])
        c, s = np.cos(phi), np.sin(phi)
        R = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

    S = Scene()
    if t_xz > 0 or t_yz > 0:
        uweb = wb.build_upper_web(t_xz, t_yz)
    if t_lw > 0:
        wb.build_lower_web(x_w, t_lw)
    pad, rib = wb.pad_quarter(), wb.rib_quarter()
    for m in modules:
        A, b = m["transform"]
        A, b = R @ A, R @ b
        part = m["type"]
        main = scope != "assembly" and m["index"] == 0
        S.add(S.mesh(f"TMSE:{part}", *wb.catalogue_surfaces("TMSE", part)), "module" if main else "modules", A, b)
        if t_xz > 0 or t_yz > 0:
            S.add(S.mesh(f"web:{part}", *wb.mirror_quarter(*uweb, part)), "upper_web", A, b)
        if t_lw > 0:
            S.add(S.mesh(f"lweb:{part}", *wb.mirror_quarter(wb.X_ur_LWEB, wb.I_ur_SURFACES_LWEB, part)), "lower_web", A, b)
        S.add(S.mesh(f"pad:{part}", *wb.mirror_quarter(*pad, part)), "pad", A, b, -1)
        S.add(S.mesh(f"rib:{part}", *wb.mirror_quarter(*rib, part)), "rib", A, b, +1)
        key_lo, key_up = f"blo:{part}", f"bup:{part}"
        if key_lo not in S.meshes:
            lb = _layer_bolts(wb, part, t_lo, t_up, t_xz, t_yz, x_w, t_lw)
            S.mesh(key_lo, *lb["lower"])
            S.mesh(key_up, *lb["upper"])
        S.add(key_lo, "layer_bolts", A, b, -1)
        S.add(key_up, "layer_bolts", A, b, +1)

    if scope == "module":
        Y = np.abs(wb.catalogue_surfaces("TMSE", 0)[0][:, 1]).max()
        for name, which, t, sign in (("lower_layer", "lower", t_lo, -1), ("upper_layer", "upper", t_up, +1)):
            S.add(S.mesh(name, *_layer_tile(wb, which, t, Y, wb.strip_end())), name, sign=sign)
    else:
        for name, which, t, sign in (("lower_layer", "lower", t_lo, -1), ("upper_layer", "upper", t_up, +1)):
            X, F = sw.layer_solid(wb, modules, which, t)
            S.add(S.mesh(name, X @ R.T, F), name, sign=sign)

    if tmseb:
        if scope == "module":
            patch = wb.assemble_instructions("TMSE", sw.PATCH)
            bolts = [bo for bo in wb.assembly_bolts(assembled=patch, n_seg=12) if 0 in (bo["ref"], bo["new"])]
        elif scope == "patch":
            bolts = wb.assembly_bolts(assembled=modules, n_seg=12)
        else:
            bolts = wb.assembly_bolts(assembled=modules, n_seg=12)
        X_all, F_all, off = [], [], 0
        for bo in bolts:
            X_all.append(bo["X"] @ R.T)
            F_all += [[i + off for i in f] for f in bo["I"]]
            off += len(bo["X"])
        if X_all:
            S.add(S.mesh("tmseb", np.vstack(X_all), F_all), "tmseb_bolts")
    return S


# ── page ──────────────────────────────────────────────────────────────────────

_PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>%(title)s</title>
<style>
 body{margin:0;font:12px system-ui,sans-serif;color:#222;background:#fff;display:flex;height:100vh}
 #panel{width:250px;padding:8px 10px;overflow:auto;border-right:1px solid #ddd;box-sizing:border-box}
 #panel h3{font-size:13px;margin:4px 0 6px} #panel .row{margin:3px 0;display:flex;align-items:center;gap:6px}
 .sw{width:12px;height:12px;border:1px solid #888;display:inline-block}
 #panel input[type=range]{width:150px} button{font-size:11px;margin:1px}
 #info{margin-top:8px;color:#444;white-space:pre-wrap;font-size:11px} #hint{color:#777;font-size:11px;margin-top:6px}
 canvas{flex:1;display:block;min-width:0}
</style></head><body>
<div id="panel"><h3>%(title)s</h3><div id="groups"></div>
<div class="row">explode <input id="explode" type="range" min="0" max="1" step="0.01" value="0"></div>
<div class="row">section <select id="cutax"><option>none</option><option>x</option><option>y</option><option>z</option></select>
 <input id="cut" type="range" min="0" max="1" step="0.001" value="1"></div>
<div class="row">opacity of the modules <input id="op" type="range" min="0.1" max="1" step="0.05" value="1"></div>
<div class="row"><button data-v="iso">iso</button><button data-v="top">top</button><button data-v="bottom">bottom</button>
 <button data-v="front">front</button><button data-v="side">side</button></div>
<div id="hint">drag: orbit &middot; wheel: zoom &middot; shift + drag: pan</div><div id="info"></div></div>
<canvas id="cv"></canvas>
<script>%(three)s</script>
<script>
const S = %(data)s;
const KEY = %(key)s;              // localStorage key that keeps the view across redraws, or null
const f32 = b => new Float32Array(Uint8Array.from(atob(b), c => c.charCodeAt(0)).buffer);
const u32 = b => new Uint32Array(Uint8Array.from(atob(b), c => c.charCodeAt(0)).buffer);
const cv = document.getElementById('cv');
const renderer = new THREE.WebGLRenderer({canvas: cv, antialias: true});
renderer.setPixelRatio(window.devicePixelRatio || 1); renderer.localClippingEnabled = true;
const scene = new THREE.Scene(); scene.background = new THREE.Color(0xffffff);
const camera = new THREE.PerspectiveCamera(30, 1, 1, 1e6);
scene.add(new THREE.HemisphereLight(0xffffff, 0xb4b4b4, 1.05));
const head = new THREE.DirectionalLight(0xffffff, 0.55); scene.add(head); scene.add(head.target);
const plane = new THREE.Plane(new THREE.Vector3(-1, 0, 0), 1e9);
const geo = {}, edges = {};
for (const [k, m] of Object.entries(S.meshes)) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(f32(m.p), 3)); g.setIndex(new THREE.BufferAttribute(u32(m.i), 1));
  g.computeVertexNormals(); g.computeBoundingBox(); geo[k] = g; edges[k] = new THREE.EdgesGeometry(g, 25);
}
const groups = {}, objs = [];
for (const G of S.groups) {
  const col = new THREE.Color(G.color);
  const mat = new THREE.MeshLambertMaterial({color: col, flatShading: true, side: THREE.DoubleSide, clippingPlanes: [plane],
    transparent: G.opacity < 1, opacity: G.opacity, depthWrite: G.opacity >= 1, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1});
  const lmat = new THREE.LineBasicMaterial({color: col.clone().multiplyScalar(0.55), clippingPlanes: [plane],
    transparent: G.opacity < 1, opacity: Math.min(1, G.opacity + 0.2)});
  const root = new THREE.Group(); root.visible = G.visible; scene.add(root); groups[G.name] = {root, mat, lmat, G};
}
const box = new THREE.Box3();
for (const I of S.instances) {
  const g = groups[I.g]; const M = new THREE.Matrix4().fromArray(I.M);
  const mesh = new THREE.Mesh(geo[I.m], g.mat); const line = new THREE.LineSegments(edges[I.m], g.lmat);
  for (const o of [mesh, line]) { o.matrixAutoUpdate = false; o.matrix.copy(M); g.root.add(o); }
  const n = new THREE.Vector3().setFromMatrixColumn(M, 2).normalize();
  objs.push({mesh, line, M, n, s: I.s});
  const bb = geo[I.m].boundingBox.clone().applyMatrix4(M); box.union(bb);
}
const size = box.getSize(new THREE.Vector3()), ctr = box.getCenter(new THREE.Vector3());
const R0 = size.length() * 1.75;
const view = {az: -58, el: 28, r: R0, t: ctr.clone()};
function place() {
  const a = THREE.MathUtils.degToRad(view.az), e = THREE.MathUtils.degToRad(view.el);
  camera.position.set(view.t.x + view.r * Math.cos(e) * Math.cos(a), view.t.y + view.r * Math.cos(e) * Math.sin(a),
                      view.t.z + view.r * Math.sin(e));
  camera.up.set(0, 0, 1); camera.lookAt(view.t); camera.near = view.r / 100; camera.far = view.r * 20;
  camera.updateProjectionMatrix(); head.position.copy(camera.position); head.target.position.copy(view.t);
}
function resize() { const w = cv.clientWidth, h = cv.clientHeight; renderer.setSize(w, h, false); camera.aspect = w / Math.max(h, 1); place(); }
function draw() { renderer.render(scene, camera); }
window.addEventListener('resize', () => { resize(); draw(); });
let drag = null;
cv.onpointerdown = e => { drag = {x: e.clientX, y: e.clientY, pan: e.shiftKey || e.button === 2}; cv.setPointerCapture(e.pointerId); };
cv.onpointerup = () => { drag = null; keep(); };
cv.oncontextmenu = e => e.preventDefault();
cv.onpointermove = e => { if (!drag) return; const dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag.x = e.clientX; drag.y = e.clientY;
  if (drag.pan) { const k = view.r * 0.0016; const rt = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 0);
    const up = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 1); view.t.addScaledVector(rt, -dx * k).addScaledVector(up, dy * k); }
  else { view.az -= dx * 0.4; view.el = Math.max(-89.9, Math.min(89.9, view.el + dy * 0.4)); }
  place(); draw(); };
cv.onwheel = e => { e.preventDefault(); view.r *= Math.pow(1.0015, e.deltaY); place(); draw(); keep(); };
const VIEWS = {iso: [-58, 28], top: [-90, 89.9], bottom: [-90, -89.9], front: [-90, 0], side: [0, 0]};
for (const b of document.querySelectorAll('button[data-v]')) b.onclick = () => { [view.az, view.el] = VIEWS[b.dataset.v];
  view.t.copy(ctr); view.r = R0; place(); draw(); keep(); };
const gdiv = document.getElementById('groups');
for (const G of S.groups) { const r = document.createElement('div'); r.className = 'row';
  r.innerHTML = `<input type="checkbox" ${G.visible ? 'checked' : ''}><span class="sw" style="background:${G.color}"></span>${G.label}`;
  const cb = r.querySelector('input'); groups[G.name].cb = cb;
  cb.onchange = ev => { groups[G.name].root.visible = ev.target.checked; draw(); keep(); }; gdiv.appendChild(r); }
const ex = document.getElementById('explode');
ex.oninput = () => { const d = parseFloat(ex.value) * size.z * 0.9;
  for (const o of objs) { const M = o.M.clone(); if (o.s) M.premultiply(new THREE.Matrix4().makeTranslation(o.n.x * o.s * d, o.n.y * o.s * d, o.n.z * o.s * d));
    o.mesh.matrix.copy(M); o.line.matrix.copy(M); } draw(); keep(); };
const cutax = document.getElementById('cutax'), cut = document.getElementById('cut');
function setcut() { const ax = cutax.value; if (ax === 'none') { plane.constant = 1e9; draw(); return; }
  const i = {x: 0, y: 1, z: 2}[ax]; const lo = box.min.getComponent(i), hi = box.max.getComponent(i); const v = lo + parseFloat(cut.value) * (hi - lo);
  plane.normal.set(i === 0 ? -1 : 0, i === 1 ? -1 : 0, i === 2 ? -1 : 0); plane.constant = v; draw(); keep(); }
cutax.onchange = setcut; cut.oninput = setcut;
const op = document.getElementById('op');
op.oninput = () => { for (const k of ['module', 'modules']) if (groups[k]) { const v = parseFloat(op.value);
  groups[k].mat.transparent = v < 1; groups[k].mat.opacity = v; groups[k].mat.depthWrite = v >= 1; groups[k].mat.needsUpdate = true; } draw(); keep(); };
// the view state (camera relative to the scene size, toggles, explode, section, opacity) survives a redraw
let restoring = false;
function keep() { if (!KEY || restoring) return;
  const vis = {}; for (const [k, g] of Object.entries(groups)) vis[k] = g.root.visible;
  try { localStorage.setItem(KEY, JSON.stringify({az: view.az, el: view.el, r: view.r / R0,
    t: view.t.clone().sub(ctr).divideScalar(R0).toArray(), ex: ex.value, ax: cutax.value, cut: cut.value, op: op.value, vis})); }
  catch (e) {} }
function restore() { if (!KEY) return; let st = null;
  try { st = JSON.parse(localStorage.getItem(KEY)); } catch (e) {}
  if (!st) return;
  restoring = true;
  view.az = st.az; view.el = st.el; view.r = st.r * R0; view.t.copy(ctr).addScaledVector(new THREE.Vector3().fromArray(st.t), R0);
  for (const [k, v] of Object.entries(st.vis || {})) if (groups[k]) { groups[k].root.visible = v; groups[k].cb.checked = v; }
  ex.value = st.ex; ex.oninput(); cutax.value = st.ax; cut.value = st.cut; setcut(); op.value = st.op; op.oninput();
  restoring = false; }
restore();
document.getElementById('info').textContent = S.info;
// initial state from the URL hash, e.g. #explode=0.5&cut=y:0.5&view=bottom
for (const kv of location.hash.slice(1).split('&')) { const [k, v] = kv.split('='); if (!v) continue;
  if (k === 'explode') { ex.value = v; ex.oninput(); }
  if (k === 'cut') { const [ax, f] = v.split(':'); cutax.value = ax; cut.value = f; setcut(); }
  if (k === 'view') { [view.az, view.el] = VIEWS[v]; } }
if (location.hash.length > 1) keep();
resize(); draw(); requestAnimationFrame(() => { resize(); draw(); });
</script></body></html>"""


def viewer_page(wb, scope="module", modules=None, title=None, info="", key=None, **params):
    """HTML page of the scene (see build_scene for the parameters); with a
    key the page keeps its view state in localStorage under that key, so that
    a redrawn page opens where the previous one was left."""
    S = build_scene(wb, scope, modules, **params)
    title = title or {"module": "module O", "patch": "module O and its neighbours", "assembly": "assembly"}.get(scope, scope)
    data = json.dumps(S.data(info), separators=(",", ":"))
    return _PAGE % {"title": html.escape(title), "three": VENDOR.read_text(encoding="utf-8"), "data": data,
                    "key": json.dumps(key)}


def show(page, height=620):
    """Display a page in the notebook as an iframe (orbit works without the kernel)."""
    from IPython.display import HTML, display
    display(HTML(f'<div><iframe srcdoc="{html.escape(page, quote=True)}" style="width:100%;height:{height}px;'
                 f'border:1px solid #ddd"></iframe></div>'))


def save(page, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
    return path


#: sliders of the module: (input, label, min, max, step), gamma in degrees
MODULE_SLIDERS = [
    ("a", "a [mm]", 60.0, 400.0, 1.0),
    ("b", "b [mm]", 150.0, 600.0, 1.0),
    ("c", "c [mm]", 20.0, 400.0, 1.0),
    ("gamma", "γ [°]", 10.0, 80.0, 0.1),
    ("e_x", "e_x [mm]", 5.0, 80.0, 1.0),
    ("e_y", "e_y [mm]", 5.0, 60.0, 1.0),
    ("h", "h [mm]", 5.0, 40.0, 0.5),
]


def viewer_controls(start=None, names=None, height=620, show=True):
    """ipywidgets panel over the viewer (kernel needed).  A preset of
    web_checks.DESIGNS (start, else the first of names) gives the start values,
    the sliders set the module (a, b, c, gamma, e_x, e_y, h, with c = a/(1 +
    sin gamma) while 'flat' is ticked), the units n_x x n_y of the assembly
    (rectangle_instructions, as in the Grasshopper model), the webs (t_xz,
    t_yz, t_lw, x_w), the layers (t_lo, t_up) and the scope.  Every change rebuilds the module and
    redraws the page, which keeps its camera, toggles and section.  A module
    that cannot be built is reported under the panel and the last view stays.
    Returns the panel; panel.controls holds the widgets by name."""
    import contextlib
    import io
    import uuid

    import ipywidgets as widgets
    from IPython.display import display

    from .constraints import valid_ranges, webs_fit
    from .sandwich_checks import design_assembly
    from .web_checks import DESIGNS, design, design_inputs, design_units

    names = list(DESIGNS) if names is None else list(names)
    key = "wb-viewer-" + uuid.uuid4().hex[:8]
    box_kw = dict(layout=widgets.Layout(width="330px"), style={"description_width": "120px"})
    lay = dict(continuous_update=False, **box_kw)
    C = {"design": widgets.Dropdown(options=names, value=start or names[0], description="preset", **box_kw),
         "scope": widgets.Dropdown(options=["module", "patch", "assembly"], value="module", description="scope", **box_kw),
         "flat": widgets.Checkbox(description="flat, c = a/(1 + sin γ)", indent=False,
                                  layout=widgets.Layout(width="330px"))}
    for name, label, lo, hi, step in MODULE_SLIDERS:
        C[name] = widgets.FloatSlider(min=lo, max=hi, step=step, description=label, readout_format=".1f", **lay)
    for name, label, lo, hi in (("t_xz", "t_xz upper web [mm]", 0, 200), ("t_yz", "t_yz upper web [mm]", 0, 200),
                                ("t_lw", "t_lw lower web [mm]", 0, 60), ("x_w", "x_w lower web [mm]", 0, 1000),
                                ("t_lo", "t_lo lower layer [mm]", 5, 60), ("t_up", "t_up upper layer [mm]", 5, 60)):
        C[name] = widgets.FloatSlider(min=lo, max=hi, step=0.5, description=label, readout_format=".1f", **lay)
    for name in ("n_x", "n_y"):
        C[name] = widgets.IntSlider(min=1, max=8, step=1, description=f"{name} units", **lay)
    # bolts between the modules (TMSEB, module inputs) and bolts of the layers (set_layer_bolts)
    for name, label, lo, hi, step in (("e_b", "e_b TMSEB [mm]", 5, 120, 0.5), ("d1", "d_1 TMSEB [mm]", -60, 120, 0.5),
                                      ("d2", "d_2 TMSEB [mm]", -60, 120, 0.5), ("d_b", "d_b TMSEB [mm]", 4, 24, 0.5),
                                      ("x_lo", "x lower bolt [mm]", 0, 100, 0.5), ("y_lo", "y lower bolt [mm]", 0, 60, 0.5),
                                      ("d_L", "d_b layers [mm]", 4, 24, 0.5)):
        C[name] = widgets.FloatSlider(min=lo, max=hi, step=step, description=label, readout_format=".1f", **lay)
    C["n_up"] = widgets.IntSlider(min=0, max=6, step=1, description="bolts per rib (centre line)", **lay)
    C["lower_on"] = widgets.Checkbox(description="lower bolt", indent=False, layout=widgets.Layout(width="330px"))
    reset = widgets.Button(description="reset to the preset", layout=widgets.Layout(width="330px"))
    view = widgets.HTML(layout=widgets.Layout(width="100%"))
    note = widgets.HTML()
    state = {"busy": False, "wb": None, "inputs": None, "modules": {}, "ranges": {}}
    range_names = ["a", "b", "c", "gamma", "e_x", "e_y", "h", "e_b", "d1", "d2", "d_b"]

    def set_range(name, lo, hi):
        """Slider range [lo, hi] rounded inward to its step, the current value kept."""
        w = C[name]
        lo = np.ceil(lo / w.step - 1e-9) * w.step
        hi = np.floor(hi / w.step + 1e-9) * w.step
        lo, hi = float(min(lo, w.value)), float(max(hi, w.value, lo))
        if isinstance(w, widgets.IntSlider):
            lo, hi = int(round(lo)), int(round(hi))
        if lo > w.max:
            w.max, w.min = hi, lo
        else:
            w.min, w.max = lo, hi

    def set_values(values):
        state["busy"] = True
        try:
            for k, v in values.items():
                w = C[k]
                if isinstance(w, (widgets.FloatSlider, widgets.IntSlider)):
                    w.max = max(w.max, v)
                    w.min = min(w.min, v)
                w.value = v
        finally:
            state["busy"] = False

    def load_preset(*_):
        params, _ = design_inputs(C["design"].value)
        wb = design(C["design"].value)[0]
        t = float(params["h"])
        values = {k: (np.degrees(params[k]) if k == "gamma" else float(params[k])) for k, *_ in MODULE_SLIDERS}
        n_x, n_y = design_units(C["design"].value)
        t_web = 2.0 * float(params["d_b"])                      # as wide as the washer, the centre bolt runs through
        values.update(flat=DESIGNS[C["design"].value][2], t_xz=t_web, t_yz=t_web, t_lw=t, t_lo=t, t_up=t, n_x=n_x, n_y=n_y,
                      e_b=float(params["e_b"]), d1=float(params["d1"]), d2=float(params["d2"]), d_b=float(params["d_b"]),
                      x_lo=0.0, y_lo=0.0, d_L=float(params["d_b"]), n_up=2, lower_on=True)
        free = wb.lower_web_free(t)
        x_V = wb.e_x + wb.c * wb.sg
        values["x_w"] = 0.5 * sum(max(free, key=lambda ab: ab[1] - ab[0])) if free else 0.5 * (x_V + wb.strip_end())
        set_values(values)
        redraw()

    def module():
        """Rebuild the module when its inputs changed (cached otherwise)."""
        ov = {k: C[k].value for k, *_ in MODULE_SLIDERS}
        ov.update(e_b=C["e_b"].value, d1=C["d1"].value, d2=C["d2"].value, d_b=C["d_b"].value)
        ov["gamma"] = np.radians(ov["gamma"])
        if C["flat"].value:
            ov["c"] = ov["a"] / (1.0 + np.sin(ov["gamma"]))
        sig = (C["design"].value, tuple(sorted(ov.items())))
        if state["inputs"] != sig:
            state["wb"], state["inputs"], state["modules"] = design(C["design"].value, **ov)[0], sig, {}
        webs = (C["t_xz"].value, C["t_yz"].value)
        if state.get("ranges_for") != (sig, webs):          # valid ranges with the current webs held as well
            params, _ = design_inputs(C["design"].value)
            params.update(ov)
            state["ranges"] = valid_ranges(params, range_names, flat=C["flat"].value, extra=webs_fit(*webs))
            state["ranges_for"] = (sig, webs)
        wb = state["wb"]
        cfg = dict(lower=(C["x_lo"].value, C["y_lo"].value) if C["lower_on"].value else None, n_upper=C["n_up"].value,
                   d_b=C["d_L"].value)
        if getattr(wb, "layer_bolt_config", None) != {**cfg, "d_head": None, "h_head": None}:
            wb.set_layer_bolts(**cfg)
        return wb, ov

    def redraw(*_):
        if state["busy"]:
            return
        try:
            wb, ov = module()
            C["c"].disabled = C["flat"].value
            # the slider ranges follow the module: web limits and the strip of facet III for x_w
            t_lw = C["t_lw"].value
            x_V, S_x = wb.e_x + wb.c * wb.sg, wb.strip_end()
            set_values({"c": ov["c"]} if C["flat"].value else {})
            state["busy"] = True
            moved = []
            try:
                # module and TMSEB bolts: valid ranges of constraints.valid_ranges, the others held
                d_L = C["d_L"].value
                lower_on, x_lo, y_lo, n_up = C["lower_on"].value, C["x_lo"].value, C["y_lo"].value, C["n_up"].value
                seat = {"e_x": x_lo + d_L if lower_on else 0.0,
                        "e_y": max(y_lo + d_L if lower_on else 0.0, d_L if n_up else 0.0)}
                for name, (lo, hi) in state["ranges"].items():
                    if name == "gamma":
                        lo, hi = np.degrees(lo), np.degrees(hi)
                    set_range(name, max(lo, seat.get(name, lo)), hi)
                # bolts of the layers: the washer (radius d_b) in the central zone and on the strip
                set_range("x_lo", 0.0, max(wb.e_x - d_L, 0.0))
                set_range("y_lo", 0.0, max(wb.e_y - d_L, 0.0))
                strip = S_x - x_V
                set_range("n_up", 0, max(int(np.floor(strip / (2 * d_L) - 1)), 0))
                d_max = [wb.e_y if n_up else np.inf, strip / (2 * (n_up + 1)) if n_up else np.inf]
                if lower_on:
                    d_max += [wb.e_x - x_lo, wb.e_y - y_lo]
                set_range("d_L", 2.0, min(min(d_max), 24.0))
                # webs: geometric limits and the TMSEB bolts along their length, the strip for x_w
                tb = wb.upper_web_t_bolts()
                set_range("t_xz", 0.0, min(wb.web_t_max("xz"), tb[0]))
                set_range("t_yz", 0.0, min(wb.web_t_max("yz"), tb[1]))
                C["x_w"].min, C["x_w"].max = 0.0, float(S_x)
                C["x_w"].min, C["x_w"].max = float(x_V + t_lw / 2), float(max(S_x - t_lw / 2, x_V + t_lw / 2))
                if t_lw > 0:                                   # x_w on a free position of the lower webs
                    free = wb.lower_web_free(t_lw)
                    if free and not any(a - 1e-9 <= C["x_w"].value <= b + 1e-9 for a, b in free):
                        v = C["x_w"].value
                        near = min((min(max(v, a), b) for a, b in free), key=lambda q: abs(q - v))
                        C["x_w"].value = float(near)
                        moved.append(f"x_w moved from {v:.1f} to the nearest free position {near:.1f} mm")
            finally:
                state["busy"] = False
            t_xz, t_yz, x_w = C["t_xz"].value, C["t_yz"].value, C["x_w"].value
            scope = C["scope"].value
            modules = None
            n_x, n_y = C["n_x"].value, C["n_y"].value
            if scope == "assembly":
                modules = state["modules"].get((n_x, n_y)) or design_assembly(wb, n_x, n_y)
                state["modules"][(n_x, n_y)] = modules
            free = wb.lower_web_free(t_lw) if t_lw > 0 else []
            clear = any(a - 1e-9 <= x_w <= b + 1e-9 for a, b in free)
            lines = [f"θ = {np.degrees(wb.theta):.2f}°, z^⌝ = {wb.z_folded:.1f} mm, c cos γ = {wb.c * wb.cg:.1f} mm, "
                     f"flat c = {wb.a / (1 + wb.sg):.1f} mm, c = {wb.c:.1f} mm",
                     f"upper webs t_xz ≤ {wb.web_t_max('xz'):.0f} mm (TMSEB bolts at {wb.upper_web_t_bolts()[0]:.0f}), "
                     f"t_yz ≤ {wb.web_t_max('yz'):.0f} mm (TMSEB bolts at {wb.upper_web_t_bolts()[1]:.0f}), "
                     f"V = {wb.upper_web_volume(t_xz, t_yz) / 1e6:.3f} L up to the upper layer"]
            if t_lw > 0:
                lines.append(f"lower webs x_w = {x_w:.1f} mm, {'clear of the bolts' if clear else 'ON AN OBSTACLE'}, "
                             "free " + (", ".join(f"[{a:.0f}, {b:.0f}]" for a, b in free) or "none")
                             + f", V = {wb.lower_web_volume(x_w, t_lw) / 1e6:.3f} L")
            if modules is not None:
                P = np.vstack([np.asarray(m["X"], float) for m in modules])
                L = np.ptp(P, axis=0)
                lines.append(f"assembly {n_x} x {n_y} units, {len(modules)} pieces, box {L[0]:.0f} x {L[1]:.0f} x "
                             f"{L[2]:.0f} mm (modules, without the layers)")
            seats = {b["seat"] for b in wb.sandwich_bolts(C["t_lo"].value, C["t_up"].value, None, t_xz, t_yz,
                                                          x_w if t_lw > 0 else None, t_lw)}
            d_L, d_H, _ = wb.layer_bolt_size()
            lay_b = wb.default_sandwich_bolts()
            n_lo = sum(len({(sx * x, sy * y) for sx in (1, -1) for sy in (1, -1)}) for x, y in lay_b["lower"])
            n_up = sum(len({(sx * x, sy * y) for sx in (1, -1) for sy in (1, -1)}) for x, y in lay_b["upper"])
            gap = (S_x - x_V) / (C["n_up"].value + 1) - d_H if C["n_up"].value else float("nan")
            lines.append(f"layer bolts d_b {d_L:.1f} mm, head {d_H:.1f} mm: {n_lo} lower and {n_up} upper per module, "
                         f"clear spacing on the strip {gap:.1f} mm; TMSEB e_b {wb.e_b:.1f}, d_1 {wb.d1:.1f}, "
                         f"d_2 {wb.d2:.1f}, d_b {wb.d_b:.1f} mm")
            lines.append("bolt seats: " + ", ".join(sorted(seats)))
            R = state["ranges"]
            lines.append("valid ranges, the others held: " + ", ".join(
                f"{n} [{np.degrees(lo):.1f}, {np.degrees(hi):.1f}]°" if n == "gamma" else f"{n} [{lo:.1f}, {hi:.1f}]"
                for n, (lo, hi) in R.items()) + " mm")
            lines += moved
            log = io.StringIO()
            with contextlib.redirect_stdout(log):          # messages of the TMSEB bolts go into the note
                page = viewer_page(wb, scope, modules, info="\n".join(lines[:1]), key=key, t_xz=t_xz, t_yz=t_yz,
                                   x_w=x_w, t_lw=t_lw, t_lo=C["t_lo"].value, t_up=C["t_up"].value)
            msgs = [m for m in log.getvalue().splitlines() if m.strip()]
            if msgs:
                lines.append(f"TMSEB bolts: {len(msgs)} message(s), first: {msgs[0]}")
            view.value = (f'<iframe srcdoc="{html.escape(page, quote=True)}" style="width:100%;height:{height}px;'
                          f'border:1px solid #ddd"></iframe>')
            note.value = "<pre style='margin:2px 0'>" + html.escape("\n".join(lines)) + "</pre>"
        except Exception as e:                             # a module that cannot be built keeps the last view
            note.value = (f"<pre style='margin:2px 0;color:#b00'>{html.escape(type(e).__name__)}: "
                          f"{html.escape(str(e))}\nthe view shows the last module that could be built</pre>")

    C["design"].observe(load_preset, "value")
    reset.on_click(load_preset)
    for k, w in C.items():
        if k != "design":
            w.observe(redraw, "value")
    load_preset()
    box = lambda keys: widgets.VBox([C[k] for k in keys])
    panel = widgets.VBox([
        widgets.HBox([widgets.VBox([C["design"], reset, C["scope"], C["n_x"], C["n_y"]]),
                      box(["flat", "a", "b", "c", "gamma"]), box(["e_x", "e_y", "h"])]),
        widgets.HBox([box(["t_xz", "t_yz"]), box(["t_lw", "x_w"]), box(["t_lo", "t_up"])]),
        widgets.HTML("<b>bolts</b> between the modules (TMSEB) and of the layers"),
        widgets.HBox([box(["e_b", "d1", "d2", "d_b"]), box(["lower_on", "x_lo", "y_lo"]), box(["n_up", "d_L"])]),
        note, view])
    panel.controls, panel.view, panel.note = C, view, note
    if show:
        display(panel)
    return panel


def main(argv=None):
    from .sandwich_checks import design_assembly
    from .sandwich_figures import default_x_w
    from .web_checks import DESIGNS, design, design_units
    from .web_figures import OUT

    p = argparse.ArgumentParser(description="3D viewer pages of the webs and the sandwich")
    p.add_argument("--design", choices=sorted(DESIGNS), default="vault")
    p.add_argument("--out", type=Path, default=None, help="default outputs/web_sandwich/<design>")
    p.add_argument("--n-x", type=int, default=None, help="units in x, default that of the design")
    p.add_argument("--n-y", type=int, default=None, help="units in y, default that of the design")
    a = p.parse_args(argv)
    out = a.out or OUT / a.design
    wb, _ = design(a.design)
    n_x, n_y = design_units(a.design)
    modules = design_assembly(wb, a.n_x or n_x, a.n_y or n_y)
    t, t_web = wb.h, wb.layer_bolt_size()[1]
    params = dict(t_xz=t_web, t_yz=t_web, x_w=default_x_w(wb, t), t_lw=t, t_lo=t, t_up=t)
    for scope in ("module", "patch", "assembly"):
        path = save(viewer_page(wb, scope, modules, info=f"{a.design}, {scope}", **params), out / f"viewer_{scope}.html")
        print(path)


if __name__ == "__main__":
    main()
