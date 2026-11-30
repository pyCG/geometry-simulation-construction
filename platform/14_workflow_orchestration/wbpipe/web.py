"""The web page of a run: every design of the run, its geometry, its solver results and its fields, rendered by vtk.js (the
web renderer of VTK) under our own controls.

    runs/<run>/web/index.html          the page: designs table, geometry, design space, F-w of all designs, 3-D view(s)
    runs/<run>/web/designs/<id>.js     the fields of one design, loaded when it is chosen (so 12 or 1200 designs stay fast)

What it does (user, 2026-11-18):
* table of the designs (a, b, gamma, F_max, M_R, failure mode), sortable; a click shows the design; its geometry and its
  place in the design space beside it;
* 3-D view: load-step slider from w = 0 and play, field of the concrete (sigma_1, sigma_3, sigma_vM, eps_1, w_cr, eta_c,
  |u|), the FE mesh, the rovings coloured by their stress or strain (black when broken), the smeared cracks as plates at the
  integration points (opening as colour, transparency, smallest opening, size of the element or with the opening),
  deformation scale, views, PNG; one colour map, coolwarm (PLOTTING_CONVENTIONS.md), scale over all steps or this step;
* F-w of all designs in the style of the solver: curves shown or hidden per design, a click on a curve marks its maximum,
  the names (and the axis titles) renamed by a click and kept in the browser, x where crushing begins, triangle at the first
  broken roving, the ATENA run of WB2.0 dashed;
* compare 2x2: up to four designs side by side, one camera for all, one colour scale across them, each with its colour on
  the chart.
The page needs no server: from disk the designs come by <script src>, in a notebook (``RunViewer``) by the comm channel of
the widget, since VS Code allows no file access from the notebook.

    python -m wbpipe view runs/pilot_m7 [--design <id>]       # in the browser
    steps.viewer(cfg)                                          # in the notebook
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .failure import breaks_next, classify
from .timing import hms

HERE = Path(__file__).resolve().parent
VTKJS = HERE / "vendor" / "vtk.js"
TEMPLATE = HERE / "run_template.html"
REF_UID = None

#: concrete fields: key in steps.npz -> label, symmetric about zero
# max. and min. principal strain, signed on a scale symmetric about zero (user, 29 Nov 2026: "in the wb-workflow, you need to
# implement max and min principal strains")
FIELDS = {"sigma_1": ("σ_1 [MPa]", True), "sigma_3": ("σ_3 [MPa]", True), "sigma_vM": ("σ_vM [MPa]", False), "eps_1": ("max. principal strain $\\varepsilon_1$ [‰]", True),
          "eps_3": ("min. principal strain $\\varepsilon_3$ [‰]", True),
          "w_cr": ("crack opening w_cr [mm] (field)", False), "eta_c": ("compression ε_c/ε_c1 [-]", False)}
ROV = {"sigma": "roving stress σ_r [MPa]", "eps": "roving strain ε_r [‰]"}


def crack_traces(x0, n, nodes, tris):
    """The trace of each crack on the surface, as the ATENA post-processor draws it: the line where the crack plane (normal n
    through the integration point) cuts the plane of the nearest surface; returns the point on the surface, the direction of
    the trace and the surface normal (one per crack; the crack is fixed at its first opening)."""
    from scipy.spatial import cKDTree
    X = np.asarray(nodes, float); T = np.asarray(tris, int)
    fn = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]])                    # area-weighted vertex normals of the skin
    vn = np.zeros_like(X)
    for k in range(3):
        np.add.at(vn, T[:, k], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    x0 = np.asarray(x0, float); n = np.asarray(n, float)
    _, j = cKDTree(X).query(x0)
    sn = vn[j]
    t = np.cross(n, sn); L = np.linalg.norm(t, axis=1, keepdims=True)
    alt = np.cross(sn, np.where(np.abs(sn[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]]))     # a crack parallel to the surface: any line in it
    t = np.where(L > 0.2, t / np.maximum(L, 1e-12), alt / np.maximum(np.linalg.norm(alt, axis=1, keepdims=True), 1e-12))
    p = X[j] + 0.3 * sn                                                                     # on the surface, lifted a little out of it
    return p.astype(np.float32), t.astype(np.float32), sn.astype(np.float32)


def _b(a, t) -> str:
    return base64.b64encode(np.ascontiguousarray(a, t).tobytes()).decode()


def _z(a):
    """The unloaded state w = 0 before the first step."""
    a = np.asarray(a)
    return np.concatenate([np.zeros((1,) + a.shape[1:], a.dtype), a])


def _curve(r: dict) -> dict:
    c = r.get("curve") or dict(w=[r["w_mm"]], F_kN=[r["F_kN"]], resid=[0.0])
    return dict(w=[0.0] + list(map(float, c["w"])), F=[0.0] + list(map(float, c["F_kN"])), resid=[0.0] + list(map(float, c.get("resid") or [0.0] * len(c["w"]))))


def _chart(r: dict) -> dict:
    """The curve of the chart as the solver draws it: cut at the first streak of steps without equilibrium (fesolver.curves.trim)."""
    from .failure import converged
    return _curve(converged(r)[0])                           # the steps in equilibrium only


def is_wb20(row) -> bool:
    return abs(row["a"] - 120) < 1e-6 and abs(row["b"] - 330) < 1e-6 and abs(row["gamma"] - 0.524) < 1e-9


def _bc(cfg, row) -> dict:
    from .bcs import describe
    from .design import Design
    d = Design(a=float(row["a"]), b=float(row["b"]), gamma=float(row["gamma"]), e_x=float(row["e_x"]), e_y=float(row["e_y"]), h=float(row["h"]))
    return describe(d, cfg.solver)


def _bc_payload(b: dict) -> dict:
    """The drawing of the conditions: per group (its colour, faces, cones, lines) and per role."""
    groups = [dict(color=g["color"], poly=[_b(g["poly"][0], np.float32), _b(g["poly"][1], np.uint32)], cone=[_b(g["cone"][0], np.float32), _b(g["cone"][1], np.uint32)],
                   lines=_b(g["lines"], np.float32)) for g in b.get("groups", [])]
    return dict(groups=groups,sup_poly=[_b(b["sup_poly"][0], np.float32), _b(b["sup_poly"][1], np.uint32)], sup_cone=[_b(b["sup_cone"][0], np.float32), _b(b["sup_cone"][1], np.uint32)],
                sup_lines=_b(b["sup_lines"], np.float32), load_poly=[_b(b["load_poly"][0], np.float32), _b(b["load_poly"][1], np.uint32)],
                load_cone=[_b(b["load_cone"][0], np.float32), _b(b["load_cone"][1], np.uint32)], load_lines=_b(b["load_lines"], np.float32))


def design_payload(r: dict, bc: dict | None = None) -> dict:
    """The fields of one design, every series with the state w = 0 first; its boundary conditions drawn."""
    from .failure import converged
    r, idx = converged(r)                                    # the steps in equilibrium only
    sel = (lambda a: a) if not r.get("curve") else (lambda a: np.asarray(a)[np.asarray(idx, int)])   # noqa: E731
    fd = Path(r["fields"])
    sk = np.load(fd / "skin.npz"); st = {k: sel(v) for k, v in np.load(fd / "steps.npz").items()}
    c = _curve(r)
    n = len(c["w"])
    u = _z(st["u"])[:n]
    fields = {k: dict(label=v[0], sym=v[1], data=_b(_z(st[k])[:n], np.float16)) for k, v in FIELDS.items() if k in st}
    fields["u"] = dict(label="$|\\mathbf{u}|$ [mm]", sym=False, data=_b(np.linalg.norm(u, axis=2), np.float16))
    out = dict(uid=r["uid"], w=c["w"], F=c["F"], resid=c["resid"], nodes=_b(sk["nodes"], np.float32), tris=_b(sk["tris"], np.uint32),
               bc=_bc_payload(bc) if bc else None,
               edges=_b(sk["mesh_edges"] if "mesh_edges" in sk.files else np.zeros((0, 2)), np.uint32), u=_b(u, np.float16), fields=fields)
    L = r.get("limits")
    if L:
        out["limits"] = dict(eta_c=[0.0] + list(L["eta_c"]), u_r=[0.0] + list(L["u_r"]), broken=[0] + list(map(int, L["broken"])),
                             **{k: float(L[k]) for k in ("f_ru", "eps_c1") if L.get(k)})
    if (fd / "rovings.npz").exists():
        raw = np.load(fd / "rovings.npz")
        R = {k: (v if k in ("p0", "p1", "warp") else sel(v)) for k, v in raw.items()}
        out["rov"] = dict(p0=_b(R["p0"], np.float32), p1=_b(R["p1"], np.float32), u0=_b(_z(R["u0"])[:n], np.float16), u1=_b(_z(R["u1"])[:n], np.float16),
                          broken=_b(_z(R["broken"])[:n], np.int8), fields={k: dict(label=v, data=_b(_z(R[k])[:n], np.float16)) for k, v in ROV.items() if k in R},
                          breaks_next=breaks_next(raw["broken"], idx) if r.get("curve") else [])
    if (fd / "cracks.npz").exists():
        C = {k: (sel(v) if k in ("w", "du") else v) for k, v in np.load(fd / "cracks.npz").items()}
        out["cracks"] = dict(x0=_b(C["x0"], np.float32), normal=_b(C["normal"], np.float32), size=_b(C["size"], np.float32),
                             w=_b(_z(C["w"])[:n], np.float16), du=_b(_z(C["du"])[:n], np.float16),
                             direction=_b(C.get("direction", np.ones(len(C["x0"]), np.int8)), np.int8))   # crack direction 1, 2, 3
    return out


def run_payload(cfg, run_dir: Path, results: list[dict], mode: str = "file") -> dict:
    """The small data of the page: the designs with their geometry, results, failure and curve; bounds; run facts."""
    from .curves import atena_wb20
    df = pd.read_csv(run_dir / "mdo" / "dataset.csv").set_index("uid")
    byid = {r["uid"]: r for r in results}
    ref = atena_wb20()
    designs, start = [], None
    for uid, row in df.iterrows():
        r = byid.get(uid)
        if r is None or not r.get("ok") or not r.get("fields"):
            continue
        wb = is_wb20(row)
        start = start or (uid if wb else None)
        fail = classify(r)                                    # classify and the curves use the steps in equilibrium only
        nl = bool(r.get("curve"))
        geom = [["$a$, $b$", f"{row['a']:g}, {row['b']:g} mm"], ["$c$ (flat-dihedral)", f"{row['c']:.1f} mm"], ["γ", f"{row['gamma']:g} rad"],
                ["$e_x$, $e_y$, $h$", f"{row['e_x']:g}, {row['e_y']:g}, {row['h']:g} mm"], ["box L_x × L_y × L_z", f"{row['L_x']:.0f} × {row['L_y']:.0f} × {row['L_z']:.0f} mm"],
                ["span $L$ (support lines)", f"{1000 * row['span_m']:.0f} mm"], ["flat area", f"{row['area_m2']:.3f} m²"], ["concrete of the solid", f"{row['solid_volume_l']:.2f} l"],
                ["GWP, cost", f"{row['gwp']:.2f} kg CO₂-eq, {row['cost']:.1f} EUR"], ["FE mesh", f"{r.get('nodes', '–')} nodes, {r.get('tets', '–')} TET10"],
                ["FE time", hms(r.get("seconds", 0))]]
        from .design import design_name
        d = dict(uid=uid, name=design_name(float(row["a"]), float(row["b"]), float(row["gamma"])), a=float(row["a"]), b=float(row["b"]), gamma=float(row["gamma"]),
                 F_max=float(r["F_kN"]), M_R=None if pd.isna(row.get("M_R")) else float(row["M_R"]), curve=_chart(r), geom=geom,
                 mode=fail["mode"] if fail["mode"] != "n/a" else "n/a", mode_label=fail["label"], element="TET10", law=r.get("law"),
                 fail=dict(label=fail["label"], crush_step=fail.get("crush_step"), rupture_step=fail.get("rupture_step")) if fail["mode"] != "n/a" else None,
                 ref=dict(label="ATENA, WCCM run 000", w=[0.0] + list(ref["w"]), F=[0.0] + list(ref["F_kN"])) if (ref and wb and nl) else None)
        d["bc"] = [{k: v for k, v in it.items() if k != "directions"} | {"directions": it.get("directions")} for it in _bc(cfg, row)["items"]]
        if r.get("sensitivity"):                              # the design sensitivities (solver.sensitivity, 29 Nov 2026)
            d["sens"] = r["sensitivity"]
        d.update(group="run", group_label=f"designs of the run {cfg.name}", refs=[dict(d["ref"], source="atena")] if d["ref"] else [],
                 xlabel="deflection $w$ [mm]")
        designs.append(d)
    sp, s = cfg.design, cfg.solver
    fe = sum(r.get("seconds", 0) for r in results)
    info = [["run", cfg.name], ["solver", f"{ {'m7': 'M7', 'c2': 'Cementitious2', 'linear': 'linear elastic'}[s.law]}, l_e {s.mesh_size:g} mm"],
            ["load", f"{s.n_steps} steps to w = {s.w_imposed:g} mm" if s.law != "linear" else "scaled to first cracking"],
            ["designs", f"{len(designs)} solved of {len(df)}"], ["FE time (sum)", hms(fe)]]
    return dict(run=cfg.name, mode=mode, designs=designs, start=start or (designs[0]["uid"] if designs else None), info=info,
                bounds=dict(a=[sp.a.lo, sp.a.hi], b=[sp.b.lo, sp.b.hi], gamma=[sp.gamma.lo, sp.gamma.hi]))


def katex_inline() -> tuple[str, str]:
    """KaTeX (vendor/katex, MIT) for the page: its style with the woff2 fonts inside, and its script; the page stays one file."""
    import base64, re
    K = HERE / "vendor" / "katex"
    def font(m):
        f = K / "fonts" / m.group(1)
        return 'src:url(data:font/woff2;base64,' + base64.b64encode(f.read_bytes()).decode() + ') format("woff2")'
    css = re.sub(r'src:url\(fonts/([A-Za-z0-9_-]+\.woff2)\) format\("woff2"\)[^;}]*', font, (K / "katex.min.css").read_text())
    return css, (K / "katex.min.js").read_text()


def page_html(run: dict, title: str) -> str:
    kcss, kjs = katex_inline()
    html = TEMPLATE.read_text().replace("__TITLE__", title).replace("/*KATEXCSS*/", kcss).replace("/*KATEXJS*/", kjs)
    return html.replace("/*RUN*/", json.dumps(run, separators=(",", ":"))).replace("/*VTKJS*/", VTKJS.read_text())


def build_run(cfg, run_dir: Path, incremental: bool = False) -> Path:
    """index.html and one data file per design in runs/<run>/web/. ``incremental``: a data file newer than every file of
    its run is kept (its conditions from the side file <uid>.bc.json), so a refresh reads only the runs that are new."""
    run_dir = Path(run_dir)
    results = json.loads((run_dir / "solver" / "results.json").read_text())
    web = run_dir / "web"; (web / "designs").mkdir(parents=True, exist_ok=True)
    run = run_payload(cfg, run_dir, results)
    code_t = max((HERE / f).stat().st_mtime for f in ("web.py", "library.py", "failure.py"))   # a data file older than the code that writes it is written again
    if getattr(cfg.web, "library", False):                     # the runs the solver already holds, beside the designs
        from . import library as lib
        for e in lib.runs():
            js, side = web / "designs" / f"{e['uid']}.js", web / "designs" / f"{e['uid']}.bc.json"
            src = [f for f in lib.SIM.glob(f"{e['src']}_*") if f.is_file()]
            fresh = incremental and js.exists() and side.exists() and src and js.stat().st_mtime >= max([code_t] + [f.stat().st_mtime for f in src])
            try:
                d = lib.row(e); d.pop("_r", None)
                if fresh:
                    items = json.loads(side.read_text())
                else:
                    pay, items = lib.payload(e)
            except Exception as ex:                          # a run that cannot be read is left out, the page says nothing wrong
                print(f"library: {e['src']} left out ({type(ex).__name__}: {ex})")
                continue
            d["bc"] = items
            if not fresh:
                js.write_text("window.WBLOAD(" + json.dumps(pay, separators=(",", ":")) + ");\n"); side.write_text(json.dumps(items))
            run["designs"].append(d)
    for d in [x for x in run["designs"] if x.get("group") == "run"]:
        js = web / "designs" / f"{d['uid']}.js"
        if incremental and js.exists() and js.stat().st_mtime >= max(code_t, (run_dir / "solver" / "results.json").stat().st_mtime):
            continue
        r = next(x for x in results if x["uid"] == d["uid"])
        row = pd.read_csv(run_dir / "mdo" / "dataset.csv").set_index("uid").loc[d["uid"]]
        (web / "designs" / f"{d['uid']}.js").write_text("window.WBLOAD(" + json.dumps(design_payload(r, _bc(cfg, row)), separators=(",", ":")) + ");\n")
    if getattr(cfg.web, "library", False):                     # the experiments box: every test, shown on its own tick (26 Nov 2026)
        from . import library as lib
        try:
            run["experiments"] = lib.experiments()
        except Exception as ex:
            print(f"library: experiments left out ({type(ex).__name__}: {ex})")
    title = "WB - Workflow"
    (web / "index.html").write_text(page_html(run, title))
    return web / "index.html"


def RunViewer(cfg, run_dir: Path, height: int = 820):
    """The page of the run in a notebook: an iframe holding the page; a design is sent over the comm channel when the page
    asks for it (VS Code gives a notebook no access to files on disk)."""
    import anywidget
    import traitlets
    run_dir = Path(run_dir)
    results = json.loads((run_dir / "solver" / "results.json").read_text())
    run = run_payload(cfg, run_dir, results, mode="message")
    html = page_html(run, "WB - Workflow")
    files = run_dir / "web" / "designs"

    class _V(anywidget.AnyWidget):
        _esm = """
        export default { render({ model, el }) {
          const f = document.createElement("iframe");
          f.style.cssText = `width:100%;height:${model.get("height")}px;border:1px solid #d5dde6;border-radius:4px`;
          f.srcdoc = model.get("html"); el.appendChild(f);
          window.addEventListener("message", e => { if (e.source === f.contentWindow && e.data && e.data.wbpipe === "load") model.send({uid: e.data.uid}); });
          model.on("msg:custom", m => { if (m.uid) f.contentWindow.postMessage({wbpipe: "data", data: JSON.parse(m.json)}, "*"); });
        } }"""
        html = traitlets.Unicode().tag(sync=True)
        height = traitlets.Int(820).tag(sync=True)

    w = _V(html=html, height=height)

    def on_msg(widget, content, buffers):
        uid = content.get("uid")
        f = files / f"{uid}.js"
        if f.exists():
            t = f.read_text()
            widget.send({"uid": uid, "json": t[len("window.WBLOAD("):t.rindex(");")]})
    w.on_msg(on_msg)
    return w
