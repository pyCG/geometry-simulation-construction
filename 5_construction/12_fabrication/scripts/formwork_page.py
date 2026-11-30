"""
Page of the formwork (formwork.py): a self-contained HTML page with three.js inlined (the vendor copy of
the waterbomb package), for notebooks/formwork.ipynb and as a standalone file.

    p = page(F)            # F = formwork.build(...)
    show(p)                # iframe in the notebook, orbit without the kernel
    save(p, path)          # standalone file

The explode slider moves every part along the direction it comes off: the slit parts in their plates (pull t,
30 deg off z), the cast module, the side parts and the upper mould along +z, each by its own share, the lower mould
stays.  Toggles per part, a section plane in x, y or z, the opacity of the cast module, the views iso / top /
bottom / front / side, orbit (drag), zoom (wheel) and pan (shift + drag).  With a key (the panel of
formwork_panel.py) the page keeps its view across redraws.
"""
from __future__ import annotations

import base64
import html
import json
from pathlib import Path

import numpy as np

# public repository: the root of the repository and three.js of the waterbomb package (stage 01)
PHD = Path(__file__).resolve().parents[3]
GEOMETRY = PHD / "1_geometry" / "01_differentiable_geometry"
THREE_JS = GEOMETRY / "waterbomb" / "symmetric" / "vendor" / "three.min.js"

#: kind: (label, colour, opacity, share of the explode)
GROUPS = {
    "lower": ("lower mould", "#8c99ab", 1.0, 0.0),
    "concrete": ("cast module", "#cfcfc8", 1.0, 1.0),
    "side": ("side parts", "#d65f00", 1.0, 1.8),
    "slit": ("slit parts", "#cc071e", 1.0, 2.8),
    "upper": ("upper mould", "#00549f", 1.0, 3.8),
}


def _b64(a, dtype):
    return base64.b64encode(np.ascontiguousarray(a, dtype=dtype).tobytes()).decode("ascii")


def scene(F):
    """The data of the page: one mesh per part (positions and indices, base64) with its group and the direction
    it comes off in."""
    meshes = []
    for name, d in F.parts.items():
        m = d["mesh"]
        pull = d.get("pull", (0.0, 0.0, 1.0))
        meshes.append(dict(name=name, g=d["kind"], p=_b64(m.vertices, np.float32), i=_b64(m.faces, np.uint32),
                           d=[float(v) for v in pull]))
    meshes.append(dict(name="cast module", g="concrete", p=_b64(F.cast.vertices, np.float32),
                       i=_b64(F.cast.faces, np.uint32), d=[0.0, 0.0, 1.0]))
    groups = [dict(name=k, label=v[0], color=v[1], opacity=v[2], share=v[3]) for k, v in GROUPS.items()]
    return dict(meshes=meshes, groups=groups)


_PAGE = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>@TITLE@</title>
<style>
 html,body{margin:0;height:100%;font:12px sans-serif;color:#222;background:#fff}
 body{display:flex}
 #panel{width:230px;padding:10px;box-sizing:border-box;border-right:1px solid #ddd;overflow:auto}
 #panel h3{margin:0 0 8px;font-size:13px}
 .row{margin:5px 0;display:flex;align-items:center;gap:6px}
 .sw{display:inline-block;width:12px;height:12px;border:1px solid #888}
 #panel input[type=range]{width:100px} button{font-size:11px;margin:1px}
 canvas{flex:1;display:block;min-width:0}
</style></head><body>
<div id="panel"><h3>@TITLE@</h3><div id="groups"></div>
<div class="row">explode <input id="explode" type="range" min="0" max="1" step="0.01" value="0"></div>
<div class="row">section <select id="cutax"><option>none</option><option>x</option><option>y</option><option>z</option></select>
 <input id="cut" type="range" min="0" max="1" step="0.001" value="0.5"></div>
<div class="row">cast module <input id="op" type="range" min="0.1" max="1" step="0.05" value="1"></div>
<div class="row"><button data-v="iso">iso</button><button data-v="top">top</button><button data-v="bottom">bottom</button>
 <button data-v="front">front</button><button data-v="side">side</button></div>
</div>
<canvas id="cv"></canvas>
<script>@THREE@</script>
<script>
const S = @DATA@;
const KEY = @KEY@;                // localStorage key that keeps the view across redraws, or null
const f32 = b => new Float32Array(Uint8Array.from(atob(b), c => c.charCodeAt(0)).buffer);
const u32 = b => new Uint32Array(Uint8Array.from(atob(b), c => c.charCodeAt(0)).buffer);
const cv = document.getElementById('cv');
const renderer = new THREE.WebGLRenderer({canvas: cv, antialias: true, stencil: true});
renderer.setPixelRatio(window.devicePixelRatio || 1); renderer.localClippingEnabled = true;
const scene = new THREE.Scene(); scene.background = new THREE.Color(0xffffff);
const camera = new THREE.PerspectiveCamera(30, 1, 1, 1e6);
scene.add(new THREE.HemisphereLight(0xffffff, 0xb4b4b4, 1.05));
const head = new THREE.DirectionalLight(0xffffff, 0.55); scene.add(head); scene.add(head.target);
const plane = new THREE.Plane(new THREE.Vector3(-1, 0, 0), 1e9);
const groups = {};
// the slit parts lie flush on the faces of the module and of the molds: drawn with their own depth offset, so that
// faces in one plane do not flicker; a section shows the cut of every part as a cap of its colour (stencil buffer)
S.groups.forEach((G, gi) => {
  const col = new THREE.Color(G.color);
  const off = G.name === 'slit' ? -1 : 1;
  const mat = new THREE.MeshLambertMaterial({color: col, flatShading: true, side: THREE.DoubleSide, clippingPlanes: [plane],
    transparent: G.opacity < 1, opacity: G.opacity, polygonOffset: true, polygonOffsetFactor: off, polygonOffsetUnits: off});
  const lmat = new THREE.LineBasicMaterial({color: col.clone().multiplyScalar(0.5), clippingPlanes: [plane]});
  const st = {depthWrite: false, depthTest: false, colorWrite: false, stencilWrite: true, stencilFunc: THREE.AlwaysStencilFunc,
    clippingPlanes: [plane]};
  const inc = THREE.IncrementWrapStencilOp, dec = THREE.DecrementWrapStencilOp, rep = THREE.ReplaceStencilOp;
  const sback = new THREE.MeshBasicMaterial(Object.assign({side: THREE.BackSide, stencilFail: inc, stencilZFail: inc, stencilZPass: inc}, st));
  const sfront = new THREE.MeshBasicMaterial(Object.assign({side: THREE.FrontSide, stencilFail: dec, stencilZFail: dec, stencilZPass: dec}, st));
  const cmat = new THREE.MeshLambertMaterial({color: col.clone().multiplyScalar(0.8), side: THREE.DoubleSide, stencilWrite: true,
    stencilRef: 0, stencilFunc: THREE.NotEqualStencilFunc, stencilFail: rep, stencilZFail: rep, stencilZPass: rep});
  const cap = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), cmat); cap.renderOrder = 2 * gi + 1.1; cap.visible = false;
  cap.onAfterRender = r => r.clearStencil(); scene.add(cap);
  const root = new THREE.Group(); scene.add(root); groups[G.name] = {root, mat, lmat, G, sback, sfront, cap, order: 2 * gi + 1};
});
const box = new THREE.Box3(), objs = [];
for (const m of S.meshes) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(f32(m.p), 3)); g.setIndex(new THREE.BufferAttribute(u32(m.i), 1));
  g.computeVertexNormals(); g.computeBoundingBox(); box.union(g.boundingBox);
  const G = groups[m.g]; const mesh = new THREE.Mesh(g, G.mat); const line = new THREE.LineSegments(new THREE.EdgesGeometry(g, 25), G.lmat);
  for (const sm of [G.sback, G.sfront]) { const s = new THREE.Mesh(g, sm); s.renderOrder = G.order; mesh.add(s); }
  G.root.add(mesh); G.root.add(line); objs.push({mesh, line, d: new THREE.Vector3(...m.d), share: G.G.share});
}
const size = box.getSize(new THREE.Vector3()), ctr = box.getCenter(new THREE.Vector3());
const R0 = size.length() * 2.1;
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
  r.innerHTML = `<input type="checkbox" checked><span class="sw" style="background:${G.color}"></span>${G.label}`;
  groups[G.name].cb = r.querySelector('input');
  groups[G.name].cb.onchange = ev => { groups[G.name].root.visible = ev.target.checked; caps(); draw(); keep(); }; gdiv.appendChild(r); }
const ex = document.getElementById('explode');
ex.oninput = () => { const s = parseFloat(ex.value) * size.z * 0.8;
  for (const o of objs) { const v = o.d.clone().multiplyScalar(o.share * s); o.mesh.position.copy(v); o.line.position.copy(v); } draw(); keep(); };
const cutax = document.getElementById('cutax'), cut = document.getElementById('cut');
function caps() { const on = cutax.value !== 'none'; const p0 = new THREE.Vector3(); plane.coplanarPoint(p0);
  for (const g of Object.values(groups)) { g.cap.visible = on && g.root.visible; if (!on) continue;
    g.cap.position.copy(p0); g.cap.lookAt(p0.clone().sub(plane.normal)); g.cap.scale.set(size.length() * 3, size.length() * 3, 1); } }
function setcut() { const ax = cutax.value; if (ax === 'none') { plane.constant = 1e9; caps(); draw(); return; }
  const i = {x: 0, y: 1, z: 2}[ax]; const lo = box.min.getComponent(i), hi = box.max.getComponent(i);
  plane.normal.set(i === 0 ? -1 : 0, i === 1 ? -1 : 0, i === 2 ? -1 : 0); plane.constant = lo + parseFloat(cut.value) * (hi - lo); caps(); draw(); keep(); }
cutax.onchange = setcut; cut.oninput = setcut;
const op = document.getElementById('op');
op.oninput = () => { const g = groups['concrete'], v = parseFloat(op.value);
  g.mat.transparent = v < 1; g.mat.opacity = v; g.mat.depthWrite = v >= 1; g.mat.needsUpdate = true; draw(); keep(); };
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
// initial state from the URL hash, e.g. #explode=0.6&cut=y:0.5&view=top&show=upper,slit&cam=az,el,zoom,x,y,z
for (const kv of location.hash.slice(1).split('&')) { const [k, v] = kv.split('='); if (!v) continue;
  if (k === 'explode') { ex.value = v; ex.oninput(); }
  if (k === 'cut') { const [ax, f] = v.split(':'); cutax.value = ax; cut.value = f; setcut(); }
  if (k === 'view') { [view.az, view.el] = VIEWS[v]; }
  if (k === 'cam') { const c = v.split(',').map(parseFloat); [view.az, view.el] = [c[0], c[1]]; view.r = R0 / c[2];
    if (c.length > 5) view.t.set(c[3], c[4], c[5]); }
  if (k === 'show') { const on = v.split(','); gdiv.querySelectorAll('input').forEach((c, i) => {
    c.checked = on.includes(S.groups[i].name); groups[S.groups[i].name].root.visible = c.checked; }); caps(); } }
resize(); draw(); requestAnimationFrame(() => { resize(); draw(); });
</script></body></html>"""


def page(F, title="Formwork", key=None):
    """The page of a formwork; with key the page keeps its view (camera, toggles, explode, section, opacity) in
    localStorage under that key, so that a redraw from the panel keeps it."""
    data = json.dumps(scene(F), separators=(",", ":"))
    out = _PAGE.replace("@TITLE@", html.escape(title)).replace("@DATA@", data)
    out = out.replace("@KEY@", json.dumps(key))
    return out.replace("@THREE@", THREE_JS.read_text(encoding="utf-8"))


def show(p, height=640):
    """Display a page in the notebook as an iframe (orbit and explode work without the kernel)."""
    from IPython.display import HTML, display
    display(HTML(f'<div><iframe srcdoc="{html.escape(p, quote=True)}" style="width:100%;height:{height}px;'
                 f'border:1px solid #ddd"></iframe></div>'))


def save(p, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(p, encoding="utf-8")
    return path
