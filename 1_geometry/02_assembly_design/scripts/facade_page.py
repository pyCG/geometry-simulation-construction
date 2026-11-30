"""
Façade finder page: the interface of the assembly explorer for the façade.

One page as ``assembly_explorer.html``: the size of the façade, the plate, the
offsets, the mould and the largest counts in the header; the admissible unit
counts, fewest pieces first, with the rejected counts and the variables on the
left; the selected façade on the right as the 3D façade of ``facade_view`` (assembly slider, the modules and their screws, no brackets or bars); under it
the module parameters, each as a typed value and a slider, with the derived
quantities and the checks.

"keep L^A" holds the size of the façade: a, c and gamma are one degree of
freedom with e_x, and b one with e_y, through the closed forms of
``facade_finder`` (z = L_z - 2h, S_x = L_x / (2 n_x), S_y = L_y / (2 n_y))::

    a      ->  gamma = 2 arctan(a / z) - pi/2,   c = z / cos g,   e_x = (S_x - a (1 + h/z) - c sin g) / 2
    c      ->  gamma = arccos(z / c)
    e_x    ->  gamma = arccos((L_z - h) / hypot(S_x - 2 e_x, 2 L_z - 3h)) - arctan2(2 L_z - 3h, S_x - 2 e_x)
    b      ->  w = sqrt(b^2 - z^2),   e_y = (S_y - w (1 + h/z)) / 2
    e_y    ->  w = (S_y - 2 e_y) z / (z + h),   b = hypot(w, z)

Without it the parameters are free and the size of the façade follows; c and
gamma stay tied by the flat rule c = a / (1 + sin g).

The page sends its requests over HTTP to the FastAPI app of ``create_app``
(``serve``), or, as a notebook widget (``FacadePage``), through the bridge
``window.parent.__facade_comm`` into the same app, as the module page of 01.
"""
from __future__ import annotations

import json
import math
import threading

import numpy as np

import facade_finder as ff
from waterbomb.symmetric import facade_cut as fc
from waterbomb.symmetric import facade_view as fv

#: header of the page: the target and the limits of the listing
DEFAULTS = dict(L_x=3000.0, L_y=2400.0, L_z=100.0, h=15.0, e_x=0.0, e_y=0.0, M_x=750.0, M_y=1000.0, n_x=12, n_y=12)
#: rows of the module parameters: (name, label, min, max, step, group); the ranges of facade_view plus c
PARAMS = [("a", "a", 60.0, 300.0, 0.1, "module"), ("b", "b", 150.0, 600.0, 0.1, "module"),
          ("c", "c", 30.0, 300.0, 0.1, "module"), ("gamma", "&gamma; [&deg;]", 15.0, 60.0, 0.01, "module"),
          ("e_x", "e<sub>x</sub>", 0.0, 80.0, 0.5, "module"), ("e_y", "e<sub>y</sub>", 0.0, 60.0, 0.5, "module"),
          ("h", "h", 5.0, 30.0, 0.5, "module"),
          ("e_b", "e<sub>b</sub>", 5.0, 120.0, 0.5, "screw"), ("d1", "d<sub>1</sub>", -60.0, 120.0, 0.5, "screw"),
          ("d2", "d<sub>2</sub>", -60.0, 120.0, 0.5, "screw"), ("d_b", "d<sub>b</sub>", 4.0, 24.0, 0.5, "screw"),
          ("n_x", "n<sub>x</sub>", 1, 12, 1, "facade"), ("n_y", "n<sub>y</sub>", 1, 12, 1, "facade")]
GROUPS = {"module": "Module", "screw": "Countersunk screw on the half of facet VII, from node V", "facade": "Façade"}


def _num(v):
    v = float(v)
    return None if not math.isfinite(v) else v


# ─── requests ───────────────────────────────────────────────────────────────

def counts(body=None):
    """The admissible counts of the header values, fewest pieces first, and the
    rejected counts grouped by the first condition that fails."""
    p = dict(DEFAULTS, **(body or {}))
    L = (float(p["L_x"]), float(p["L_y"]), float(p["L_z"]))
    mould = (float(p["M_x"]), float(p["M_y"])) if float(p["M_x"]) > 0 and float(p["M_y"]) > 0 else None
    try:
        df = ff.enumerate_counts(L, float(p["h"]), range(1, int(p["n_x"]) + 1), range(1, int(p["n_y"]) + 1),
                                 float(p["e_x"]), float(p["e_y"]), mould)
    except ValueError as err:
        return dict(rows=[], rejected=[], n=0, error=str(err))
    ok = ff.ranked(df)
    cols = ["rank", "n_x", "n_y", "n_pieces", "n_modules", "LM_x", "LM_y", "gamma_deg", "a", "b", "c", "e_x", "e_y",
            "t_V", "t_VI", "t_VII", "clearance"]
    rows = [{k: (int(r[k]) if k in ("rank", "n_x", "n_y", "n_pieces", "n_modules") else _num(r[k])) for k in cols}
            for _, r in ok.iterrows()]
    rejected = []
    for lim, grp in df[~df["admissible"]].groupby("limit", sort=False):
        per_x = grp.groupby("n_x")["n_y"].apply(lambda s: ff._spans(sorted(s)))
        rejected.append(dict(limit=lim, counts="; ".join(f"{nx}&times;{ys}" for nx, ys in per_x.items())))
    return dict(rows=rows, rejected=rejected, n=len(df))


def values_of(body):
    """Slider values of facade_view (gamma in degrees) from the page values."""
    v = fv.start_values(ff.DESIGN)
    for k in v:
        if k in body and body[k] is not None:
            v[k] = int(round(float(body[k]))) if k in ("n_x", "n_y") else float(body[k])
    return v


def numbers(wb, v):
    """Derived quantities, the façade take-off and the checks of the module."""
    f = fc.closed_forms(wb)
    n_x, n_y = int(v["n_x"]), int(v["n_y"])
    W, H, D = fc.facade_size(wb, n_x, n_y)
    pieces = fv.facade_pieces(wb, n_x, n_y)
    n_q = sum(len(wb.CATALOGUE_QUARTERS[q["type"]]) for q in pieces)
    V_rm, V_full = fc.removed_volume(wb, step=2.0)
    V_mod = V_full - V_rm + fv.thick_volume(wb)
    V = V_mod * n_q / 4.0
    t = ff.af.facet_thickness(wb.a, wb.b, wb.gamma, wb.h)
    return dict(
        c=float(wb.c), gamma=float(wb.gamma), z=f["z"], w=f["w"], S_x=f["S_x"], S_y=f["S_y"], y_P=f["y_P"],
        e_r=f["e_r"], psi=math.degrees(fc.separation_fan(wb)), lam=wb.h / f["z"],
        LM=[2 * f["S_x"], 2 * (f["S_y"] - wb.e_y), f["z"] + 2 * wb.h], t_V=t["V"], t_VI=t["VI"], t_VII=t["VII"],
        V_mod=V_mod / 1e6, m_mod=V_mod * 2400e-9, LA=[W, H, D], thick=fc.facade_thick(wb),
        n_E=sum(q["type"] == "E" for q in pieces), n_half=sum(q["type"][0] in "VH" for q in pieces),
        n_Q=sum(q["type"][0] == "Q" for q in pieces), n_pieces=len(pieces), n_screws=n_q,
        screw=f"M{wb.d_b:g}", V=V / 1e6, m=V * 2400e-9, m_area=V * 2400e-9 / (W * H * 1e-6),
        clearance=min(fc.bolt_clearance(wb)), d2=fc.bolt_params(wb)["d2"], vertical=fc.bolt_params(wb)["vertical"])


#: facet classes of the module view by thickness, t = h |n_z| (the colours of assembly_explorer): 0 = I, III (h),
#: 1 = II (h sin g), 2 = IV, VII (h w/b), 3 = V, VI (h sin g w/b, VI is the slit facet), 4 = the faces that lie in no
#: facet plane: the vertical sides, the cut faces and the walls the slit leaves
CLASS_NAMES = ["I, III", "II", "IV, VII", "V, VI"]


def module_classes(wb):
    """The cut module E and its faces by facet class: ``(X, groups, t)``, groups[k]
    the faces of class k (CLASS_NAMES, then the class 4 of the other faces), t
    the thickness h |n_z| of the four facet classes."""
    f = fc.closed_forms(wb)
    sg, r = math.sin(wb.gamma), f["w"] / wb.b
    ref = np.array([1.0, sg, r, sg * r])
    X, F = fv.cut_module_mesh(wb)
    groups = [[] for _ in range(5)]
    for face in F:
        n = fv._newell(X[list(face)])
        if np.linalg.norm(n) < 1e-12:
            continue
        nz = abs(n[2]) / np.linalg.norm(n)
        k = int(np.argmin(np.abs(ref - nz)))
        groups[k if abs(ref[k] - nz) < 1e-6 else 4].append(face)
    return X, groups, (wb.h * ref).tolist()


def module_view(wb):
    """The cut module E on its own: one mesh per facet class, the thickness of
    every class, and the four screws placed on it."""
    from waterbomb.symmetric.view3d import Scene
    X, groups, t = module_classes(wb)
    S = Scene()
    for k, faces in enumerate(groups):
        if faces:
            S.mesh(f"class{k}", X, faces)
    mat = lambda A, b: np.vstack([np.column_stack([A, b]), [0.0, 0.0, 0.0, 1.0]]).T.ravel().round(9).tolist()
    bolts = fv.facade_bolts(wb, [dict(n=1, i=0, j=0, type="E", b=np.zeros(3))])
    return dict(meshes={k: v for k, v in S.meshes.items() if v is not None}, t=t,
                names=CLASS_NAMES, bolts=[mat(o["A"], o["c"]) for o in bolts])


def scene(body=None):
    """Scene of the 3D façade and the numbers of the page values, or the
    error of the check that fails."""
    v = values_of(body or {})
    try:
        wb = fv.build(v, fixing=False)
        data = fv.scene_data(wb, v["n_x"], v["n_y"], v, fixing=False, both=False)   # the option is asked again
        data.update(numbers=numbers(wb, v), values=v, module=module_view(wb))
        return data
    except Exception as err:                       # a check that fails, or a geometry the kernel cannot build
        return dict(error=str(err) if isinstance(err, ValueError) else f"{type(err).__name__}: {err}")


def export(body=None):
    """Design JSON and standalone 3D page of the page values (``facade_finder.export``)."""
    v = values_of(body or {})
    wb = fv.build(v)
    d = ff.af.Design(wb.a, wb.b, wb.gamma, wb.e_x, wb.e_y, wb.h, v["n_x"], v["n_y"], method="facade_page")
    j, p = ff.export(d, fc.facade_size(wb, v["n_x"], v["n_y"]), wb=wb)
    return dict(json=str(j), page=str(p))


#: PNG frames of the assembly GIF, sent by the page in parts and kept until the GIF is written
_FRAMES = []


def _durations(n, ms):
    """Times of the first n - 1 of n frames shown ``ms`` apart, in whole hundredths of
    a second (the unit of GIF): frame k ends at k ms rounded, so the GIF keeps the
    speed of the page; at least 20 ms each."""
    t = [10 * round(k * float(ms) / 10) for k in range(n)]
    return [max(20, b - a) for a, b in zip(t, t[1:])]


def write_gif(frames, path, ms, hold=2000):
    """The PNG frames (bytes) as a looping GIF, ``ms`` per frame (``_durations``)
    and the last one held ``hold`` ms; one palette for all frames, taken from four
    of them, so the colours do not flicker."""
    import io
    from PIL import Image
    load = lambda b: Image.open(io.BytesIO(b)).convert("RGB")
    idx = sorted({0, len(frames) // 3, 2 * len(frames) // 3, len(frames) - 1})
    first = load(frames[0])
    w, h = first.size
    sheet = Image.new("RGB", (w, h * len(idx)), "white")
    for k, i in enumerate(idx):
        sheet.paste(load(frames[i]).resize((w, h)), (0, k * h))
    pal = sheet.quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    q = [load(b).resize((w, h)).quantize(palette=pal, dither=Image.Dither.NONE) for b in frames]
    q[0].save(path, save_all=True, append_images=q[1:], duration=_durations(len(q), ms) + [int(hold)], loop=0,
              optimize=False, disposal=1)
    return path


def gif(body=None, out=None):
    """Assembly GIF of the page.  The page draws its 3D façade at every step of the
    assembly, at its view, and sends the frames (PNG data URLs) in parts:
    ``reset`` starts a new GIF, ``frames`` adds frames, ``write`` = {LA, n_x, n_y, ms}
    writes ``<file_stem>_assembly.gif`` to ``out`` (outputs/facade, next to the export)."""
    import base64
    from pathlib import Path
    body = body or {}
    if body.get("reset"):
        _FRAMES.clear()
    _FRAMES.extend(base64.b64decode(u.split(",", 1)[1]) for u in body.get("frames", []))
    w = body.get("write")
    if not w:
        return dict(frames=len(_FRAMES))
    if not _FRAMES:
        return dict(error="no frames")
    out = Path(out or ff.OUT)
    out.mkdir(parents=True, exist_ok=True)
    path = write_gif(_FRAMES, out / f"{ff.file_stem(w['LA'], w['n_x'], w['n_y'])}_assembly.gif", w["ms"])
    n = len(_FRAMES)
    _FRAMES.clear()
    return dict(gif=str(path), frames=n, seconds=(sum(_durations(n, w["ms"])) + 2000) / 1000)


# ─── page ───────────────────────────────────────────────────────────────────

def header(L=None, h=None, e_x=None, e_y=None, box_max=None, n_max=None):
    """Header values of the page from the inputs of the façade finder (None keeps the default)."""
    out = dict(DEFAULTS)
    if L is not None:
        out.update(L_x=float(L[0]), L_y=float(L[1]), L_z=float(L[2]))
    if box_max is not None:
        out.update(M_x=float(box_max[0]), M_y=float(box_max[1]))
    if n_max is not None:
        out.update(n_x=int(n_max[0]), n_y=int(n_max[1]))
    out.update({k: float(v) for k, v in dict(h=h, e_x=e_x, e_y=e_y).items() if v is not None})
    return out


def build_page(server="", thick=False, **inputs):
    """The page; requests go to ``server`` (empty: the same origin, or the widget
    bridge); ``inputs`` as ``header`` fill the header; thick starts with the
    facets V and VI as thick as VII where they have no contact."""
    start = values_of({})
    return (_PAGE.replace("__THREE__", fv.VENDOR.read_text(encoding="utf-8"))
            .replace("__CONFIG__", json.dumps(dict(server=server, defaults=header(**inputs), start=start, params=PARAMS,
                                                   groups=GROUPS, thick=bool(thick)))))


def create_app():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from fastapi import Body, FastAPI
        from fastapi.responses import HTMLResponse, JSONResponse

    app = FastAPI(title="façade finder")
    lock = threading.Lock()

    @app.get("/", response_class=HTMLResponse)
    def index():
        return build_page("")

    @app.post("/counts")
    def _counts(body: dict = Body(...)):
        with lock:
            return JSONResponse(counts(body))

    @app.post("/scene")
    def _scene(body: dict = Body(...)):
        with lock:
            return JSONResponse(scene(body))

    @app.post("/export")
    def _export(body: dict = Body(...)):
        with lock:
            try:
                return JSONResponse(export(body))
            except ValueError as err:
                return JSONResponse(dict(error=str(err)))

    @app.post("/gif")
    def _gif(body: dict = Body(...)):
        with lock:
            return JSONResponse(gif(body))

    return app


def serve(port=8768, open_browser=True, block=False):
    """The page at http://127.0.0.1:<port>/ (uvicorn in a thread unless block)."""
    import uvicorn
    server = uvicorn.Server(uvicorn.Config(create_app(), host="127.0.0.1", port=port, log_level="warning"))
    url = "http://127.0.0.1:%d/" % port
    if open_browser:
        import webbrowser
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    if block:
        server.run()
        return url
    threading.Thread(target=server.run, daemon=True, name="facade-page").start()
    return url


_ESM = r"""
export function render({ model, el }) {
  const pending = new Map(); let seq = 0;
  model.on("msg:custom", (msg) => { const p = pending.get(msg.id); if (!p) return; pending.delete(msg.id); p(msg); });
  window.__facade_comm = (req) => new Promise((resolve) => { const id = ++seq; pending.set(id, resolve); model.send({ id, ...req }); });
  const frame = document.createElement("iframe");
  frame.setAttribute("width", "100%"); frame.setAttribute("height", String(model.get("height"))); frame.setAttribute("title", "façade finder");
  frame.style.cssText = "border:1px solid #e6e5e1;border-radius:4px;background:#fcfcfb";
  frame.srcdoc = model.get("page");
  el.appendChild(frame);
}
"""


class FacadePage:
    """The page as a notebook widget: FacadePage(L, h, e_x, e_y, box_max, n_max,
    thick) in a cell, the header filled with these inputs.  Its requests go
    through the kernel into the FastAPI app (Starlette TestClient), no socket."""

    def __new__(cls, L=None, h=None, e_x=None, e_y=None, box_max=None, n_max=None, thick=False, height=1250):
        inputs = dict(L=L, h=h, e_x=e_x, e_y=e_y, box_max=box_max, n_max=n_max)
        import warnings
        import anywidget
        import traitlets
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from fastapi.testclient import TestClient

        class _Widget(anywidget.AnyWidget):
            _esm = _ESM
            page = traitlets.Unicode("").tag(sync=True)
            height = traitlets.Int(1250).tag(sync=True)

            def __init__(self, **kw):
                super().__init__(**kw)
                self.client = TestClient(create_app())
                self._lock = threading.Lock()
                self.page = build_page("", thick=thick, **inputs)
                self.on_msg(self._handle)

            def _handle(self, widget, content, buffers):
                rid, method, path, body = (content.get("id"), content.get("method", "POST"), content.get("path", "/"),
                                           content.get("body"))
                try:
                    with self._lock:
                        r = self.client.request(method, path, json=body) if body is not None else self.client.request(method, path)
                    try:
                        data = r.json()
                    except Exception:
                        data = r.text
                    self.send(dict(id=rid, status=r.status_code, statusText=r.reason_phrase, json=data))
                except Exception as e:
                    self.send(dict(id=rid, status=500, statusText="%s: %s" % (type(e).__name__, e), json=dict(error=str(e))))

        return _Widget(height=height)


_PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Façade finder</title>
<style>
body{font-family:Georgia,"Times New Roman",serif;margin:0;background:#fcfcfb;color:#0b0b0b;font-size:14px}
header{padding:10px 16px;border-bottom:1px solid #e6e5e1;display:flex;flex-wrap:wrap;gap:10px;align-items:flex-end}
header h1{font-size:15px;margin:0 12px 4px 0;font-weight:normal;width:100%}
label.f{display:flex;flex-direction:column;font-size:11px;color:#52514e}
label.f>span{white-space:nowrap}
label.f input{width:74px;font:inherit;font-size:13px;padding:2px 4px;border:1px solid #c9c8c3;border-radius:3px}
button{font:inherit;padding:4px 10px;border:1px solid #00549f;background:#fff;color:#00549f;border-radius:3px;cursor:pointer}
button:hover{background:#eef3fa} button.s{font-size:11px;padding:2px 7px}
main{display:grid;grid-template-columns:minmax(360px,640px) minmax(0,1fr);gap:12px;padding:12px 16px}
main>section{min-width:0}
.scroll{max-height:560px;overflow:auto} .scroll thead th{position:sticky;top:0;background:#fff}
table{border-collapse:collapse;width:100%;font-size:12px}
th,td{padding:3px 5px;border-bottom:1px solid #e6e5e1;text-align:right;white-space:nowrap}
th{color:#52514e;font-weight:normal} td:first-child,th:first-child{text-align:left}
tr.cand{cursor:pointer} tr.cand:hover{background:#eef3fa} tr.sel{background:#dfe9f7}
.panel{border:1px solid #e6e5e1;border-radius:4px;padding:8px 10px;background:#fff;margin-bottom:10px;overflow-x:auto}
h2{font-size:12px;margin:0 0 6px;color:#52514e;font-weight:normal;text-transform:uppercase;letter-spacing:.04em}
.tabs{display:flex;gap:4px;align-items:center;margin-bottom:6px} .tabs button.on{background:#dfe9f7}
#mv{width:100%;height:560px;display:block;border:1px solid #e6e5e1;border-radius:3px;background:#fff;touch-action:none}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:3px;vertical-align:-1px}
#cv{width:100%;height:560px;display:block;border:1px solid #e6e5e1;border-radius:3px;background:#fff;touch-action:none}
.params{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:3px 12px;font-size:12px}
.params b{font-weight:normal;color:#52514e}
.grp{margin:4px 0 8px} .grp h3{font-size:11px;margin:0 0 3px;color:#52514e;font-weight:normal;text-transform:uppercase;letter-spacing:.04em;border-bottom:1px solid #eeede9}
.legend{font-size:11px;margin-top:4px;display:flex;flex-wrap:wrap;gap:4px 12px;align-items:center}
.legend label{cursor:pointer}
.rows{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:2px 18px}
.sl{display:grid;grid-template-columns:62px 78px 1fr;gap:8px;align-items:center;font-size:12px;margin-top:3px}
.sl input[type=number]{width:72px;font:inherit;font-size:12px;padding:1px 4px;border:1px solid #c9c8c3;border-radius:3px}
.sl input.derived{background:#f4f4f2}
input[type=range]{width:100%}
pre{background:#f4f4f2;padding:6px 8px;font-size:11px;overflow:auto;border-radius:3px;margin:6px 0 0}
.note{font-size:11px;color:#52514e} .bad{color:#cc071e} .ok{color:#00549f}
.vars{display:flex;flex-wrap:wrap;gap:4px 24px;margin-top:6px;align-items:flex-start} .vars table{width:auto} .vars th,.vars td{text-align:left;white-space:normal;font-size:11px;color:#52514e;vertical-align:top;padding:2px 6px} .vars td:first-child,.vars th:first-child{white-space:nowrap}
.rej td{white-space:normal;text-align:left;font-size:11px;color:#52514e}
#busy{font-size:12px;color:#00549f;margin-left:8px}
.bar{display:flex;flex-wrap:wrap;gap:4px 10px;align-items:center;font-size:11px;margin-bottom:4px}
.bar input[type=range]{width:160px}
[hidden]{display:none!important}
@media(max-width:900px){main{grid-template-columns:1fr}}
</style>
</head><body>
<header>
 <h1>Façade finder &mdash; which unit counts and modules give a WB 2.0 façade of the required size (L<sup>A</sup> = façade, L<sup>M</sup> = one cut module, cut along x at the slit start and mounted along &minus;e<sub>x</sub>)</h1>
 <label class="f"><span>L<sup>A</sup><sub>x</sub> [mm]</span><input id="L_x" type="number" step="10"></label>
 <label class="f"><span>L<sup>A</sup><sub>y</sub> [mm]</span><input id="L_y" type="number" step="10"></label>
 <label class="f"><span>L<sup>A</sup><sub>z</sub> [mm]</span><input id="L_z" type="number" step="1"></label>
 <label class="f"><span>h [mm]</span><input id="h0" type="number" step="0.5"></label>
 <label class="f"><span>e<sub>x</sub> [mm]</span><input id="e_x0" type="number" step="1"></label>
 <label class="f"><span>e<sub>y</sub> [mm]</span><input id="e_y0" type="number" step="1"></label>
 <label class="f"><span>L<sup>M</sup><sub>x,max</sub> [mm]</span><input id="M_x" type="number" step="10"></label>
 <label class="f"><span>L<sup>M</sup><sub>y,max</sub> [mm]</span><input id="M_y" type="number" step="10"></label>
 <label class="f"><span>n<sub>x</sub> &le;</span><input id="n_x0" type="number" step="1" min="1"></label>
 <label class="f"><span>n<sub>y</sub> &le;</span><input id="n_y0" type="number" step="1" min="1"></label>
 <button id="run">list admissible n<sub>x</sub> &times; n<sub>y</sub></button>
 <span class="note" id="status"></span>
</header>
<main>
 <section class="panel">
  <h2>Admissible unit counts, fewest pieces first</h2>
  <div class="scroll"><table id="cands"><thead><tr><th>#</th><th>n<sub>x</sub>&times;n<sub>y</sub></th><th>pieces</th><th>modules</th><th>L<sup>M</sup><sub>x</sub>&times;L<sup>M</sup><sub>y</sub> [mm]</th><th>&gamma; [&deg;]</th><th>a</th><th>b</th><th>c</th><th>t<sub>V</sub></th><th>t<sub>VI</sub></th><th>t<sub>VII</sub></th><th>screw clearance</th></tr></thead><tbody></tbody></table></div>
  <h2 style="margin-top:10px">Counts without a module that passes</h2>
  <table class="rej"><thead><tr><th>first condition that fails</th><th>counts n<sub>x</sub>&times;n<sub>y</sub></th></tr></thead><tbody id="rej"></tbody></table>
  <div class="vars">
   <table><thead><tr><th>variable</th><th>meaning</th></tr></thead><tbody>
    <tr><td>L<sup>A</sup><sub>x</sub>, L<sup>A</sup><sub>y</sub></td><td>width and height of the façade, 2 n<sub>x</sub> S<sub>x</sub> and 2 n<sub>y</sub> S<sub>y</sub></td></tr>
    <tr><td>L<sup>A</sup><sub>z</sub></td><td>depth of the façade, from the central zone to the upper face of the extended facet IV, z<sup>&#8925;</sup> + 2h</td></tr>
    <tr><td>h</td><td>thickness of the plate, the height of the vertical extrusion of the facets</td></tr>
    <tr><td>a, b</td><td>panel half-length and panel half-width of the module</td></tr>
    <tr><td>c</td><td>crease line, a/(1 + sin &gamma;) for the flat assembly</td></tr>
    <tr><td>&gamma;</td><td>folding angle of the central hinge of the crease pattern; a right angle is the unfolded sheet</td></tr>
    <tr><td>e<sub>x</sub>, e<sub>y</sub></td><td>offsets of the quarters, half the width and half the depth of the central zone</td></tr>
    <tr><td>S<sub>x</sub>, S<sub>y</sub></td><td>spacing of the modules, the step to the diagonal neighbour</td></tr>
    <tr><td>L<sup>M</sup><sub>x</sub>, L<sup>M</sup><sub>y</sub></td><td>length of one cut module in x and in y, 2 S<sub>x</sub> and 2 (S<sub>y</sub> &minus; e<sub>y</sub>)</td></tr>
    <tr><td>L<sup>M</sup><sub>x,max</sub>, L<sup>M</sup><sub>y,max</sub></td><td>largest module lengths the mould can take</td></tr>
    <tr><td>t<sub>V</sub>, t<sub>VI</sub>, t<sub>VII</sub></td><td>normal thickness of the ridge facet V, of facet VI, through which the slit was cut, and of facet VII, which carries the screw</td></tr>
    <tr><td>e<sub>b</sub>, d<sub>1</sub>, d<sub>2</sub>, d<sub>b</sub></td><td>countersunk screw on the half of facet VII, placed from node V (the ridge node of facet VII): edge distance along the bisector of the corner at V, offsets along the edge to facet VI and along the ridge, diameter</td></tr>
    <tr><td>n<sub>x</sub>, n<sub>y</sub></td><td>number of periodic units along x and along y</td></tr>
   </tbody></table>
  </div>
 </section>
 <section>
  <div class="panel"><h2 id="selTitle">Selected façade</h2>
   <div class="tabs"><button class="s on" data-tab="asm">assembly</button><button class="s" data-tab="mod">module</button><span id="busy" hidden>building &hellip;</span></div>
   <div>
    <div id="tab_asm">
     <div class="bar"><span>assembly</span><input id="asm" type="range" min="0" max="1" step="0.01" value="1"><span id="asmv"></span>
      <button class="s" id="play">play</button><button class="s" id="first">start</button><button class="s" id="last">end</button>
      <span>speed</span><input id="speed" type="range" min="0.2" max="4" step="0.1" value="1" style="width:70px">
      <button class="s" id="gif">export GIF</button><span class="note" id="gifmsg"></span></div>
     <canvas id="cv"></canvas>
     <div class="legend"><label><input type="checkbox" id="pieces"> corner pieces of the cut</label><label><input type="checkbox" id="bolts" checked> screws</label>

      <label><input type="checkbox" id="edges" checked> edges</label><span>opacity</span><input id="op" type="range" min="0.15" max="1" step="0.05" value="1" style="width:70px"></div>
     <div class="legend"><button class="s" data-v="front">front</button><button class="s" data-v="iso">iso</button><button class="s" data-v="top">top</button>
      <button class="s" data-v="side">side</button><button class="s" data-v="back">back</button>
      <span class="note">drag: orbit &middot; wheel: zoom &middot; shift-drag: pan</span></div>
     <div class="note" id="step"></div>
    </div>
    <div id="tab_mod" hidden>
     <div class="bar"><span id="mtitle">module</span></div>
     <canvas id="mv"></canvas>
     <div class="legend" id="mlegend"></div>
     <div class="legend"><label><input type="checkbox" id="mscrews" checked> screws</label><label><input type="checkbox" id="mpieces"> corner pieces of the cut</label>
      <label><input type="checkbox" id="medges" checked> edges</label></div>
     <div class="legend"><button class="s" data-m="iso">iso</button><button class="s" data-m="top">top</button><button class="s" data-m="front">front</button>
      <button class="s" data-m="side">side</button><span class="note">drag: orbit &middot; wheel: zoom &middot; shift-drag: pan</span></div>
    </div>
   </div>
  </div>
  <div class="panel"><h2>Module parameters</h2>
   <div class="legend"><label><input type="checkbox" id="keep" checked> keep L<sup>A</sup>: a, c, &gamma; move with e<sub>x</sub> and b with e<sub>y</sub>, the size of the façade stays</label>
    <label><input type="checkbox" id="thick"> V and VI as thick as VII where free</label>
    <label><input type="checkbox" id="vertical" checked> screws on vertical lines x = (m + &frac12;) S<sub>x</sub> (d<sub>2</sub> follows)</label>
    <button class="s" id="export">export JSON and page</button><span class="note" id="exported"></span></div>
   <div id="sliders"></div>
   <div class="note" id="viol"></div>
   <div id="params"></div>
   <pre id="py"></pre>
  </div>
 </section>
</main>
<script>__THREE__</script>
<script>
const CFG = __CONFIG__;
const $ = id => document.getElementById(id);
const RED = "#cc071e", BLUE = "#00549f";
const rad = d => d * Math.PI / 180, deg = r => r * 180 / Math.PI;
const fx = (v, n = 1) => (v === null || v === undefined || !isFinite(v)) ? "&ndash;" : (+v).toFixed(n);

function bridge() { try { return window.parent && window.parent !== window ? window.parent.__facade_comm || null : null; } catch (e) { return null; } }
async function api(path, body) {
  const b = bridge();
  if (b) { const r = await Promise.race([b({method: "POST", path, body}), new Promise((_, no) => setTimeout(() =>
      no(new Error("no answer from the kernel: run the cell of the page again")), 60000))]);
    if (r.status >= 400) throw new Error(r.statusText); return r.json; }
  const r = await fetch(CFG.server + path, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
  if (!r.ok) throw new Error(await r.text()); return r.json();
}

// ---- header and the list of counts
const HEAD = {L_x: "L_x", L_y: "L_y", L_z: "L_z", h: "h0", e_x: "e_x0", e_y: "e_y0", M_x: "M_x", M_y: "M_y", n_x: "n_x0", n_y: "n_y0"};
for (const [k, id] of Object.entries(HEAD)) { $(id).value = CFG.defaults[k];
  $(id).addEventListener("keydown", e => { if (e.key === "Enter") list(); }); }
const pretty = t => t.replace(/L\^([AM])_([xyz])(,max)?/g, (m, a, b, c) => `L<sup>${a}</sup><sub>${b}${c || ""}</sub>`)
  .replace(/\b([eSnt])_([xyVb]|min)\b/g, "$1<sub>$2</sub>").replace(/<=/g, "&le;").replace(/>=/g, "&ge;");
const head = () => Object.fromEntries(Object.entries(HEAD).map(([k, id]) => [k, +$(id).value]));
let ROWS = [], selRow = -1;
async function list() {
  $("status").textContent = "listing ...";
  const d = await api("/counts", head());
  ROWS = d.rows;
  $("status").innerHTML = d.error ? `<span class="bad">${d.error}</span>` : `${d.rows.length} admissible counts of ${d.n}`;
  const tb = $("cands").querySelector("tbody"); tb.innerHTML = "";
  d.rows.forEach((r, i) => { const tr = document.createElement("tr"); tr.className = "cand";
    tr.innerHTML = `<td>${r.rank}</td><td>${r.n_x}&times;${r.n_y}</td><td>${r.n_pieces}</td><td>${r.n_modules}</td>` +
      `<td>${fx(r.LM_x, 0)}&times;${fx(r.LM_y, 0)}</td><td>${fx(r.gamma_deg)}</td><td>${fx(r.a)}</td><td>${fx(r.b)}</td><td>${fx(r.c)}</td>` +
      `<td>${fx(r.t_V)}</td><td>${fx(r.t_VI)}</td><td>${fx(r.t_VII)}</td><td>${fx(r.clearance)}</td>`;
    tr.onclick = () => choose(i); tb.appendChild(tr); });
  $("rej").innerHTML = d.rejected.map(r => `<tr><td>${pretty(r.limit)}</td><td>${r.counts}</td></tr>`).join("");
  if (d.rows.length) choose(0); else request();
}
$("run").onclick = list;
function choose(i) { selRow = i; const r = ROWS[i];
  [...$("cands").querySelectorAll("tbody tr")].forEach((tr, j) => tr.classList.toggle("sel", j === i));
  const H = head();
  Object.assign(vals, {a: r.a, b: r.b, gamma: r.gamma_deg, e_x: r.e_x, e_y: r.e_y, h: H.h, n_x: r.n_x, n_y: r.n_y});
  vals.c = vals.a / (1 + Math.sin(rad(vals.gamma)));
  target = {L_x: H.L_x, L_y: H.L_y, L_z: H.L_z}; showAll(); request(); }

// ---- module parameters: typed value and slider, coupled by the closed forms
const vals = Object.assign({}, CFG.start); vals.c = vals.a / (1 + Math.sin(rad(vals.gamma)));
let target = {L_x: CFG.defaults.L_x, L_y: CFG.defaults.L_y, L_z: CFG.defaults.L_z};
const MODULE = ["a", "b", "c", "gamma", "e_x", "e_y", "h", "n_x", "n_y"];
const ctl = {};
(function makeSliders() { let grp = null, box = null;
  for (const [name, label, lo, hi, step, g] of CFG.params) {
    if (g !== grp) { grp = g; const d = document.createElement("div"); d.className = "grp";
      d.innerHTML = `<h3>${CFG.groups[g]}</h3><div class="rows"></div>`; $("sliders").appendChild(d); box = d.querySelector(".rows"); }
    const r = document.createElement("div"); r.className = "sl";
    const unit = (name === "gamma" || name === "n_x" || name === "n_y") ? "" : " [mm]";
    r.innerHTML = `<span>${label}${unit}</span><input type="number" step="any"><input type="range" min="${lo}" max="${hi}" step="${step}">`;
    const num = r.querySelector("input[type=number]"), rng = r.querySelector("input[type=range]");
    num.addEventListener("keydown", e => { if (e.key === "Enter") commit(name, +num.value); });
    num.addEventListener("change", () => commit(name, +num.value));
    rng.addEventListener("input", () => commit(name, +rng.value));
    ctl[name] = {num, rng, lo, hi}; box.appendChild(r); } })();
function showAll() { for (const [k, c] of Object.entries(ctl)) { const v = vals[k];
    const intg = k === "n_x" || k === "n_y";
    c.num.value = intg ? Math.round(v) : (+v).toFixed(k === "gamma" ? 3 : 2);
    c.rng.min = Math.min(c.lo, v); c.rng.max = Math.max(c.hi, v); c.rng.value = v; }
  const keep = $("keep").checked;
  for (const k of ["c", "gamma", "e_x", "e_y"]) ctl[k].num.classList.toggle("derived", false);
  const vert = $("vertical").checked; ctl.d2.num.classList.toggle("derived", vert); ctl.d2.num.disabled = vert; ctl.d2.rng.disabled = vert;
  $("viol").innerHTML = ""; }
function geo(v) { // the forward closed forms of the flat module
  const g = rad(v.gamma), z = v.a * (1 - Math.sin(g)) / Math.cos(g), w = Math.sqrt(Math.max(v.b * v.b - z * z, 0));
  const c = v.a / (1 + Math.sin(g));
  return {z, w, c, S_x: v.a * (1 + v.h / z) + c * Math.sin(g) + 2 * v.e_x, S_y: w * (1 + v.h / z) + 2 * v.e_y}; }
function keepSize(v, name, x) { // the family of the target: returns the new values or an error
  const T = target, n = Object.assign({}, v, {[name]: x});
  const z = T.L_z - 2 * n.h; if (!(z > 0)) return "L^A_z must exceed 2h";
  const S_x = T.L_x / (2 * n.n_x), S_y = T.L_y / (2 * n.n_y);
  let g;
  if (name === "a") { if (!(x > z)) return `a must exceed z = ${z.toFixed(1)} mm at this depth`; g = 2 * Math.atan(x / z) - Math.PI / 2; }
  else if (name === "c") { if (!(x > z)) return `c must exceed z = ${z.toFixed(1)} mm at this depth`; g = Math.acos(z / x); }
  else if (name === "gamma") { g = rad(x); if (!(g > 0 && g < Math.PI / 2)) return "γ must lie between 0 and 90°"; }
  else { const Rp = S_x - 2 * n.e_x, B = 2 * T.L_z - 3 * n.h, Lp = T.L_z - n.h;
    if (!(Rp > Lp)) return `no fold angle gives e_x = ${n.e_x} mm: S_x − 2e_x must exceed L^A_z − h`;
    g = Math.acos(Lp / Math.hypot(Rp, B)) - Math.atan2(B, Rp); }
  n.gamma = deg(g); n.a = z * (1 + Math.sin(g)) / Math.cos(g); n.c = z / Math.cos(g);
  n.e_x = (S_x - n.a * (1 + n.h / z) - n.c * Math.sin(g)) / 2;
  if (name === "b") { if (!(x > z)) return `b must exceed z = ${z.toFixed(1)} mm at this depth`;
    n.e_y = (S_y - Math.sqrt(x * x - z * z) * (1 + n.h / z)) / 2; }
  else { if (!(S_y > 2 * n.e_y)) return "S_y must exceed 2 e_y"; const w = (S_y - 2 * n.e_y) * z / (z + n.h); n.b = Math.hypot(w, z); }
  if (n.e_x < -1e-9) return `e_x = ${n.e_x.toFixed(2)} mm < 0 for this façade`;
  if (n.e_y < -1e-9) return `e_y = ${n.e_y.toFixed(2)} mm < 0 for this façade`;
  n.e_x = Math.max(n.e_x, 0); n.e_y = Math.max(n.e_y, 0);
  return n; }
function free(v, name, x) { const n = Object.assign({}, v, {[name]: x});
  if (name === "c") { const s = n.a / x - 1; if (!(s > 0 && s < 1)) return "c must lie between a/2 and a (flat rule c = a/(1 + sin γ))";
    n.gamma = deg(Math.asin(s)); }
  n.c = n.a / (1 + Math.sin(rad(n.gamma))); return n; }
function commit(name, x) {
  if (!isFinite(x)) { showAll(); return; }
  if (name === "n_x" || name === "n_y") x = Math.max(1, Math.round(x));
  const n = ($("keep").checked && MODULE.includes(name)) ? keepSize(vals, name, x) : (MODULE.includes(name) ? free(vals, name, x) : Object.assign({}, vals, {[name]: x}));
  if (typeof n === "string") { showAll(); $("viol").innerHTML = `<span class="bad">${n}; the value is not taken</span>`; return; }
  Object.assign(vals, n); showAll(); request(); }
$("thick").onchange = () => request();
$("vertical").onchange = () => { showAll(); request(); };
$("keep").onchange = () => { if ($("keep").checked) { const g = geo(vals); target = {L_x: 2 * vals.n_x * g.S_x, L_y: 2 * vals.n_y * g.S_y, L_z: g.z + 2 * vals.h}; } };

// ---- scene requests
let seq = 0, timer = null, S = null;
function body() { const b = {}; for (const [k] of CFG.params) if (k !== "c") b[k] = vals[k]; b.thick = $("thick").checked ? 1 : 0; b.vertical = $("vertical").checked ? 1 : 0; return b; }
function busy(on) { $("busy").hidden = !on; if (on) $("selTitle").innerHTML = `Selected façade: ${vals.n_x} &times; ${vals.n_y} units, building &hellip;`; }
// while a slider is held and moved the façade follows: one request at a time, the next as soon as it returns, with the values of that
// moment (a throttle, not a debounce that waits for the slider to rest)
let asking = false, askAgain = false;
function request() { busy(true); if (asking) { askAgain = true; return; } clearTimeout(timer); timer = setTimeout(async () => { const my = ++seq; asking = true; askAgain = false;
  try { const d = await api("/scene", body()); if (my !== seq) return; busy(false);
    if (d.error) { $("viol").innerHTML = `<span class="bad">${d.error}</span><br><span class="note">the view shows the last façade that could be built</span>`;
      if (S) $("selTitle").innerHTML = `Selected façade: ${S.values.n_x} &times; ${S.values.n_y} units (last one built)`; return; }
    const same = S && S.values.n_x === d.values.n_x && S.values.n_y === d.values.n_y;
    S = d; Object.assign(vals, {c: d.numbers.c}); if (d.numbers.vertical) vals.d2 = d.numbers.d2; showAll(); show(d); build(same); MV.set(d); }
  catch (e) { if (my === seq) busy(false); $("viol").innerHTML = `<span class="bad">${e}</span>`; }
  finally { asking = false; if (askAgain) request(); } }, 16); }

function show(d) { const N = d.numbers, v = vals;
  $("selTitle").innerHTML = `Selected façade: ${v.n_x} &times; ${v.n_y} units, ${N.n_pieces} pieces = ${2 * v.n_x * v.n_y} module equivalents`;
  const dev = Math.max(Math.abs(N.LA[0] - target.L_x), Math.abs(N.LA[1] - target.L_y), Math.abs(N.LA[2] - target.L_z));
  $("viol").innerHTML = `<span class="ok">inside every check</span>: screw clearance ${fx(N.clearance)} mm` +
    (dev < 1e-6 ? `; the façade has the size of the target` : `; <span class="bad">${fx(dev, 1)} mm off the target ${target.L_x} &times; ${target.L_y} &times; ${target.L_z}</span>`);
  const P = (rows) => `<div class="params">${rows.map(([k, x]) => `<div><b>${k}</b> ${x}</div>`).join("")}</div>`;
  $("params").innerHTML =
    `<div class="grp"><h3>Kinematics and spacing</h3>${P([["c", fx(N.c, 2) + " mm"], ["&gamma;", fx(N.gamma, 4) + " rad"], ["z<sup>&#8925;</sup>", fx(N.z, 2) + " mm"],
      ["w<sup>&#8925;</sup>", fx(N.w, 2) + " mm"], ["&lambda; = h/z<sup>&#8925;</sup>", fx(N.lam, 4)], ["S<sub>x</sub>", fx(N.S_x, 2) + " mm"], ["S<sub>y</sub>", fx(N.S_y, 2) + " mm"],
      ["y<sub>P</sub> = S<sub>y</sub>/2", fx(N.y_P, 2) + " mm"], ["e<sub>r</sub> = h tan &gamma;", fx(N.e_r, 2) + " mm"], ["&psi;", fx(N.psi, 1) + "&deg;"]])}</div>` +
    `<div class="grp"><h3>Cut module</h3>${P([["L<sup>M</sup><sub>x</sub>", fx(N.LM[0]) + " mm"], ["L<sup>M</sup><sub>y</sub>", fx(N.LM[1]) + " mm"], ["L<sup>M</sup><sub>z</sub>", fx(N.LM[2]) + " mm"],
      ["t<sub>V</sub>", fx(N.t_V, 2) + (N.thick ? " &rarr; " + fx(N.t_VII, 2) : "") + " mm"],
      ["t<sub>VI</sub>, slit facet", fx(N.t_VI, 2) + (N.thick ? " &rarr; " + fx(N.t_VII, 2) + " where free" : "") + " mm"], ["t<sub>VII</sub>", fx(N.t_VII, 2) + " mm"], ["concrete", fx(N.V_mod, 2) + " L"], ["mass", fx(N.m_mod, 1) + " kg"]])}</div>` +
    `<div class="grp"><h3>Façade</h3>${P([["L<sup>A</sup><sub>x</sub>", fx(N.LA[0]) + " mm"], ["L<sup>A</sup><sub>y</sub>", fx(N.LA[1]) + " mm"], ["L<sup>A</sup><sub>z</sub>", fx(N.LA[2]) + " mm"],
      ["modules, halves, quarters", `${N.n_E}, ${N.n_half}, ${N.n_Q}`], ["screws", `${N.n_screws} ${N.screw}`], ["concrete", fx(N.V, 1) + " L"], ["mass", fx(N.m, 0) + " kg"],
      ["mass per area", fx(N.m_area, 0) + " kg/m&sup2;"]])}</div>`;
  $("py").textContent = `from waterbomb.symmetric import facade_cut as fc, facade_view as fv\n` +
    `wb = fc.design("WB_FASSADE", a=${v.a.toFixed(4)}, b=${v.b.toFixed(4)}, c=${N.c.toFixed(4)}, gamma=${N.gamma.toFixed(6)}, e_x=${v.e_x.toFixed(4)}, e_y=${v.e_y.toFixed(4)}, h=${v.h})\n` +
    `fv.controls("WB_FASSADE", values=${JSON.stringify(Object.fromEntries(Object.entries(body()).map(([k, x]) => [k, +(+x).toFixed(4)])))})   # the façade panel of WB_façade.ipynb`; }

// ---- 3D façade (the viewer of facade_view)
const f32 = b => new Float32Array(Uint8Array.from(atob(b), c => c.charCodeAt(0)).buffer);
const u32 = b => new Uint32Array(Uint8Array.from(atob(b), c => c.charCodeAt(0)).buffer);
const cv = $("cv");
const renderer = new THREE.WebGLRenderer({canvas: cv, antialias: true});
renderer.setPixelRatio(window.devicePixelRatio || 1);
const scene = new THREE.Scene(); scene.background = new THREE.Color(0xffffff);
const camera = new THREE.PerspectiveCamera(30, 1, 1, 1e6);
scene.add(new THREE.HemisphereLight(0xffffff, 0xb4b4b4, 1.0));
const headl = new THREE.DirectionalLight(0xffffff, 0.6); scene.add(headl); scene.add(headl.target);
const COL = [0xe3dfd8, 0xcfe3c4], MOVING = 0xf0a050, PIECE = 0xd62728;
const mat = c => new THREE.MeshLambertMaterial({color: c, flatShading: true, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1});
const mats = [mat(COL[0]), mat(COL[1])], mMoving = mat(MOVING);
const mPiece = new THREE.MeshLambertMaterial({color: PIECE, flatShading: true, side: THREE.DoubleSide, transparent: true, opacity: 0.35, depthWrite: false});
const lmat = new THREE.LineBasicMaterial({color: 0x555555});
const mBolt = new THREE.MeshLambertMaterial({color: 0x3a3a3a, flatShading: true});
let root = null, items = [], bolts = [], box = new THREE.Box3(), ctr = new THREE.Vector3(), R0 = 1, first = true;
const view = {az: 35, el: 25, r: 1, t: new THREE.Vector3()};
function geometry(m) { const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(f32(m.p), 3)); g.setIndex(new THREE.BufferAttribute(u32(m.i), 1));
  g.computeVertexNormals(); return g; }
function build(keepView) { if (!S) return; keepView = keepView && !first; first = false;
  const rel = {r: view.r / R0, t: view.t.clone().sub(ctr).divideScalar(R0)};
  if (root) { scene.remove(root); root.traverse(o => { if (o.geometry) o.geometry.dispose(); }); }
  root = new THREE.Group(); scene.add(root); items = [];
  const G = {}, E = {};
  for (const [k, m] of Object.entries(S.meshes)) { G[k] = geometry(m); if (k.startsWith("cut_")) E[k] = new THREE.EdgesGeometry(G[k], 25); }
  box = new THREE.Box3();
  for (const m of S.mods) { const M = new THREE.Matrix4().fromArray(m.M), base = mats[m.i % 2];
    const mesh = new THREE.Mesh(G[m.mesh], base), line = new THREE.LineSegments(E[m.mesh], lmat);
    const piece = G[m.pmesh] ? new THREE.Mesh(G[m.pmesh], mPiece) : null;
    for (const o of [mesh, line, piece]) if (o) { o.matrixAutoUpdate = false; o.matrix.copy(M); root.add(o); }
    G[m.mesh].computeBoundingBox(); box.union(G[m.mesh].boundingBox.clone().applyMatrix4(M)); items.push({m, M, mesh, line, piece, base}); }
  bolts = [];
  for (const b of (S.bolts || [])) { const o = new THREE.Mesh(G.bolt, mBolt); o.matrixAutoUpdate = false;
    const M = new THREE.Matrix4().fromArray(b.M); o.matrix.copy(M); root.add(o); bolts.push({b, o, M}); }
  ctr = box.getCenter(new THREE.Vector3()); R0 = box.getSize(new THREE.Vector3()).length() * 2.0;
  const asm = $("asm"), f = parseFloat(asm.value) / Math.max(parseFloat(asm.max), 1);
  asm.max = S.mods.length; asm.value = keepView ? (f * S.mods.length).toFixed(2) : S.mods.length;
  if (keepView) { view.r = rel.r * R0; view.t.copy(ctr).addScaledVector(rel.t, R0); } else { view.t.copy(ctr); view.r = R0; }
  setAssembly(); resize(); place(); draw(); }
function setAssembly() { if (!S) return;
  const s = parseFloat($("asm").value), show = $("pieces").checked, edges = $("edges").checked; let cur = null;
  for (const it of items) { const n = it.m.n; let vis = s > n - 1 + 1e-9, dx = 0, moving = false;
    if (vis && s < n) { dx = (n - s) * S.L; moving = true; cur = it.m; }
    const M = it.M.clone().premultiply(new THREE.Matrix4().makeTranslation(dx, 0, 0));
    for (const o of [it.mesh, it.line, it.piece]) if (o) o.matrix.copy(M);
    it.mesh.visible = vis; it.line.visible = vis && edges; if (it.piece) it.piece.visible = vis && show;
    it.mesh.material = moving ? mMoving : it.base; }
  const showB = $("bolts").checked;
  for (const B of bolts) { const n = B.b.n, vis = s > n - 1 + 1e-9, dx = vis && s < n ? (n - s) * S.L : 0;
    B.o.matrix.copy(B.M).premultiply(new THREE.Matrix4().makeTranslation(dx, 0, 0)); B.o.visible = showB && vis; }
  const N = S.mods.length; $("asmv").textContent = s.toFixed(1) + " / " + N;
  $("step").textContent = s <= 0 ? "no module placed" : (cur ? `piece ${cur.n} of ${N}, ${cur.name}, enters along -e_x (site ${cur.i}, ${cur.j})` :
    `${Math.floor(s)} of ${N} pieces placed with ${bolts.filter(B => s >= B.b.n - 1e-9).length} of ${bolts.length} screws`);
  draw(); }
function place() { const a = THREE.MathUtils.degToRad(view.az), e = THREE.MathUtils.degToRad(view.el);
  camera.position.set(view.t.x + view.r * Math.cos(e) * Math.sin(a), view.t.y + view.r * Math.sin(e), view.t.z + view.r * Math.cos(e) * Math.cos(a));
  camera.up.set(0, 1, 0); camera.lookAt(view.t); camera.near = view.r / 100; camera.far = view.r * 20;
  camera.updateProjectionMatrix(); headl.position.copy(camera.position); headl.target.position.copy(view.t); }
function resize() { const w = cv.clientWidth, h = cv.clientHeight; renderer.setSize(w, h, false); camera.aspect = w / Math.max(h, 1); place(); }
function draw() { renderer.render(scene, camera); }
window.addEventListener("resize", () => { resize(); draw(); MV.resize(); });
let drag = null;
cv.onpointerdown = e => { drag = {x: e.clientX, y: e.clientY, pan: e.shiftKey || e.button === 2}; cv.setPointerCapture(e.pointerId); };
cv.onpointerup = () => { drag = null; }; cv.oncontextmenu = e => e.preventDefault();
cv.onpointermove = e => { if (!drag) return; const dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag.x = e.clientX; drag.y = e.clientY;
  if (drag.pan) { const k = view.r * 0.0016; const rt = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 0);
    const up = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 1); view.t.addScaledVector(rt, -dx * k).addScaledVector(up, dy * k); }
  else { view.az -= dx * 0.4; view.el = Math.max(-89.9, Math.min(89.9, view.el + dy * 0.4)); }
  place(); draw(); };
cv.addEventListener("wheel", e => { e.preventDefault(); view.r *= Math.pow(1.0015, e.deltaY); place(); draw(); }, {passive: false});
const VIEWS = {front: [0, 0], iso: [35, 25], top: [0, 89.9], side: [90, 0], back: [180, 0]};
for (const b of document.querySelectorAll("button[data-v]")) b.onclick = () => { [view.az, view.el] = VIEWS[b.dataset.v]; view.t.copy(ctr); view.r = R0; place(); draw(); };
$("asm").oninput = setAssembly;
for (const id of ["pieces", "edges", "bolts"]) $(id).onchange = setAssembly;
$("op").oninput = () => { const v = parseFloat($("op").value); for (const m of [...mats, mMoving]) { m.transparent = v < 1; m.opacity = v; m.depthWrite = v >= 1; m.needsUpdate = true; } draw(); };
let playing = false, last = 0;
function tick(t) { if (!playing) return; const dt = last ? (t - last) / 1000 : 0; last = t; const asm = $("asm");
  const v = Math.min(parseFloat(asm.max), parseFloat(asm.value) + dt * parseFloat($("speed").value));
  asm.value = v; setAssembly(); if (v >= parseFloat(asm.max)) { playing = false; $("play").textContent = "play"; return; } requestAnimationFrame(tick); }
$("play").onclick = () => { playing = !playing; $("play").textContent = playing ? "pause" : "play";
  if (playing) { if (parseFloat($("asm").value) >= parseFloat($("asm").max)) $("asm").value = 0; last = 0; requestAnimationFrame(tick); } };
$("first").onclick = () => { $("asm").value = 0; setAssembly(); };
$("last").onclick = () => { $("asm").value = $("asm").max; setAssembly(); };
// GIF of the assembly: every step drawn at this view and these toggles, at the speed set (speed pieces a second, as play), sent in parts, written by the server
const GIF_W = 960, GIF_FRAMES = 160;
let recording = false;
$("gif").onclick = async () => { if (!S || recording) return; recording = true; playing = false; $("play").textContent = "play";
  const asm = $("asm"), was = asm.value, N = S.mods.length, per = Math.max(2, Math.min(12, Math.round(GIF_FRAMES / N)));
  const speed = parseFloat($("speed").value), ms = 1000 / (per * speed);
  const c2 = document.createElement("canvas"); c2.width = GIF_W; c2.height = Math.round(GIF_W * cv.height / cv.width);
  const ctx = c2.getContext("2d"); let part = [];
  try { await api("/gif", {reset: true});
    for (let k = 0; k <= N * per; k++) { asm.value = k / per; setAssembly();
      ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, c2.width, c2.height); ctx.drawImage(cv, 0, 0, c2.width, c2.height);
      part.push(c2.toDataURL("image/png"));
      if (part.length === 20 || k === N * per) { $("gifmsg").textContent = `frame ${k + 1} of ${N * per + 1} ...`;
        await api("/gif", {frames: part}); part = []; } }
    $("gifmsg").textContent = "writing ...";
    const d = await api("/gif", {write: {LA: S.numbers.LA, n_x: S.values.n_x, n_y: S.values.n_y, ms}});
    $("gifmsg").textContent = d.error ? d.error : `${d.gif.split("/").pop()}, ${d.frames} frames, ${fx(d.seconds, 0)} s at speed ${speed}`; }
  catch (e) { $("gifmsg").textContent = String(e); }
  asm.value = was; setAssembly(); recording = false; };
$("export").onclick = async () => { $("exported").textContent = "writing ...";
  try { const d = await api("/export", body()); $("exported").textContent = d.error ? d.error : `${d.json} and ${d.page.split("/").pop()}`; }
  catch (e) { $("exported").textContent = String(e); } };

// ---- the single module (as the module of assembly_explorer): facets coloured by thickness
const MV = (() => {
  const cv = $("mv"), renderer = new THREE.WebGLRenderer({canvas: cv, antialias: true});
  renderer.setPixelRatio(window.devicePixelRatio || 1);
  const scene = new THREE.Scene(); scene.background = new THREE.Color(0xffffff);
  const camera = new THREE.PerspectiveCamera(30, 1, 1, 1e6);
  scene.add(new THREE.HemisphereLight(0xffffff, 0xb4b4b4, 1.0));
  const light = new THREE.DirectionalLight(0xffffff, 0.6); scene.add(light); scene.add(light.target);
  const CLASS = [0x6f8fe0, 0xe8a06a, 0x7fbf9f, 0xe07070, 0xc8c8c8], CSS = ["#6f8fe0", "#e8a06a", "#7fbf9f", "#e07070", "#c8c8c8"];
  const LAB = ["t<sub>I</sub> = t<sub>III</sub>", "t<sub>II</sub>", "t<sub>IV</sub> = t<sub>VII</sub>", "t<sub>V</sub> = t<sub>VI</sub> (slit facet)"];
  const mats = CLASS.map(c => new THREE.MeshLambertMaterial({color: c, flatShading: true, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1}));
  const mPiece = new THREE.MeshLambertMaterial({color: 0xd62728, flatShading: true, side: THREE.DoubleSide, transparent: true, opacity: 0.35, depthWrite: false});
  const mBolt = new THREE.MeshLambertMaterial({color: 0x3a3a3a, flatShading: true}), lmat = new THREE.LineBasicMaterial({color: 0x444444});
  const view = {az: 35, el: 30, r: 1, t: new THREE.Vector3()};
  let root = null, lines = [], screws = [], piece = null, ctr = new THREE.Vector3(), R0 = 1, fitted = false;
  function place() { const a = THREE.MathUtils.degToRad(view.az), e = THREE.MathUtils.degToRad(view.el);
    camera.position.set(view.t.x + view.r * Math.cos(e) * Math.sin(a), view.t.y + view.r * Math.sin(e), view.t.z + view.r * Math.cos(e) * Math.cos(a));
    camera.up.set(0, 1, 0); camera.lookAt(view.t); camera.near = view.r / 100; camera.far = view.r * 20; camera.updateProjectionMatrix();
    light.position.copy(camera.position); light.target.position.copy(view.t); }
  function draw() { renderer.render(scene, camera); }
  function resize() { const w = cv.clientWidth, h = cv.clientHeight; renderer.setSize(w, h, false); camera.aspect = w / Math.max(h, 1); place(); draw(); }
  function toggles() { for (const l of lines) l.visible = $("medges").checked; for (const o of screws) o.visible = $("mscrews").checked;
    if (piece) piece.visible = $("mpieces").checked; draw(); }
  function set(d) { const M = d.module, rel = {r: view.r / R0, t: view.t.clone().sub(ctr).divideScalar(R0)};
    if (root) { scene.remove(root); root.traverse(o => { if (o.geometry) o.geometry.dispose(); }); }
    root = new THREE.Group(); scene.add(root); lines = []; screws = []; piece = null;
    const box = new THREE.Box3();
    for (let k = 0; k < 5; k++) { const m = M.meshes["class" + k]; if (!m) continue; const g = geometry(m);
      root.add(new THREE.Mesh(g, mats[k])); const l = new THREE.LineSegments(new THREE.EdgesGeometry(g, 25), lmat); root.add(l); lines.push(l);
      g.computeBoundingBox(); box.union(g.boundingBox); }
    if (d.meshes.pieces_E) { piece = new THREE.Mesh(geometry(d.meshes.pieces_E), mPiece); root.add(piece); }
    if (d.meshes.bolt) { const g = geometry(d.meshes.bolt);
      for (const B of M.bolts) { const o = new THREE.Mesh(g, mBolt); o.matrixAutoUpdate = false; o.matrix.fromArray(B); root.add(o); screws.push(o); } }
    ctr = box.getCenter(new THREE.Vector3()); R0 = box.getSize(new THREE.Vector3()).length() * 1.9;
    if (fitted) { view.r = rel.r * R0; view.t.copy(ctr).addScaledVector(rel.t, R0); } else { view.t.copy(ctr); view.r = R0; fitted = true; }
    const N = d.numbers;
    $("mtitle").innerHTML = `module E, cut: L<sup>M</sup> = ${fx(N.LM[0])} &times; ${fx(N.LM[1])} &times; ${fx(N.LM[2])} mm`;
    $("mlegend").innerHTML = M.t.map((t, k) => M.meshes["class" + k] ? `<span><span class="sw" style="background:${CSS[k]}"></span>${LAB[k]} ${fx(t, 2)}` +
      (k === 3 && N.thick ? ` &rarr; ${fx(M.t[2], 2)} where free` : "") + `</span>` : "").join("") +
      `<span>mm</span><span><span class="sw" style="background:${CSS[4]}"></span>sides, cut faces and slit walls</span>`;
    toggles(); resize(); }
  let drag = null;
  cv.onpointerdown = e => { drag = {x: e.clientX, y: e.clientY, pan: e.shiftKey || e.button === 2}; cv.setPointerCapture(e.pointerId); };
  cv.onpointerup = () => { drag = null; }; cv.oncontextmenu = e => e.preventDefault();
  cv.onpointermove = e => { if (!drag) return; const dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag.x = e.clientX; drag.y = e.clientY;
    if (drag.pan) { const k = view.r * 0.0016; const rt = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 0);
      const up = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 1); view.t.addScaledVector(rt, -dx * k).addScaledVector(up, dy * k); }
    else { view.az -= dx * 0.4; view.el = Math.max(-89.9, Math.min(89.9, view.el + dy * 0.4)); }
    place(); draw(); };
  cv.addEventListener("wheel", e => { e.preventDefault(); view.r *= Math.pow(1.0015, e.deltaY); place(); draw(); }, {passive: false});
  const VIEWS = {iso: [35, 30], top: [0, 89.9], front: [0, 0], side: [90, 0]};
  for (const b of document.querySelectorAll("button[data-m]")) b.onclick = () => { [view.az, view.el] = VIEWS[b.dataset.m]; view.t.copy(ctr); view.r = R0; place(); draw(); };
  for (const id of ["mscrews", "mpieces", "medges"]) $(id).onchange = toggles;
  return {set, resize};
})();
for (const b of document.querySelectorAll("button[data-tab]")) b.onclick = () => {
  for (const o of document.querySelectorAll("button[data-tab]")) o.classList.toggle("on", o === b);
  $("tab_asm").hidden = b.dataset.tab !== "asm"; $("tab_mod").hidden = b.dataset.tab !== "mod";
  if (b.dataset.tab === "asm") { resize(); draw(); } else MV.resize(); };

$("thick").checked = !!CFG.thick;
$("vertical").checked = CFG.start.vertical === undefined ? true : !!CFG.start.vertical;
showAll(); resize(); list();
</script></body></html>"""


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="serve the façade finder page")
    ap.add_argument("--port", type=int, default=8768)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    print("serving", serve(a.port, open_browser=not a.no_browser))
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
