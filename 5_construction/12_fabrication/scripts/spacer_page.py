"""The spacers of a module on an HTML page.  The module is a preset of the module page
(1_geometry/01_differentiable_geometry/presets: WB2.0, WB1.0 and the saved ones) or the sliders a, b, c, gamma, e_x, e_y, h,
and its facets give the thickness of each spacer.  The spacer of a facet comes from the main inputs and
the click on sliders, every other length of TextileClip derived from them (derive), and with "auto click"
the click is the one of the standard spacers of WB 2.0 (PRESETS) that fits the facet (auto_click), so the
spacer works on any module.  The page shows its two pieces in a three.js view (clicked or exploded, on the
rovings of the textile), the section, the numbers and the checks, and the spacers the whole module needs
(spacer_set).  The geometry is built by textile_clip.py behind the page; notebooks/spacers.ipynb shows the
page, and clip_steps.py (the tables and figures of docs/spacers_derivation.md) and the Grasshopper
definition GH-Rhino/Spacers.gh build their spacers with the same functions, so they and the STL files agree.

    python scripts/spacer_page.py                 # serves http://127.0.0.1:8766/ and opens the browser
    from spacer_page import SpacerPage; SpacerPage()  # the page as a notebook widget (no socket: the
                                                      # requests go through the kernel, as fesolver.widget)

The page follows fesolver.setup_page: its requests go over HTTP to the server, or through the
bridge window.parent.__spacer_comm of the widget, which dispatches them into the same FastAPI app.
"""
from __future__ import annotations

import json
import math
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
FOLDER = HERE.parent
# public repository: the root of the repository, the waterbomb package (stage 01) and its three.js
PHD = FOLDER.parents[1]
GEOMETRY = PHD / "1_geometry" / "01_differentiable_geometry"
THREE_JS = GEOMETRY / "waterbomb" / "symmetric" / "vendor" / "three.min.js"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

#: the WB 2.0 module, the defaults of the module sliders (as in the module page and the Grasshopper definitions)
WB20 = json.loads((GEOMETRY / "WB2.0" / "wb20_parameters.json").read_text())["module"]
#: the sliders of the module (module_page.PARAMS) and the stages of the module page
MODULE = ("a", "b", "c", "gamma", "e_x", "e_y", "h")
STAGES = ("TM", "TMS", "TMSE", "TMSEB")
#: the inputs of the page, slider: name, label, min, max, step, default, group.  The module (a preset or the sliders a
#: to h), the facet (a select) and dz set the thickness, the six click lengths are set by hand or by auto_click, and
#: every other length of TextileClip follows from them (see derive); shape, "printable without support" and "marks"
#: are switches
PARAMS = [
    ("a", "a", 50, 600, 0.1, WB20["a"], "module"), ("b", "b", 100, 700, 0.1, WB20["b"], "module"),
    ("c", "c", 30, 400, 0.01, WB20["c"], "module"), ("gamma", "γ [rad]", 0.3, 1.3, 0.0001, WB20["gamma"], "module"),
    ("e_x", "e_x", 0, 150, 0.1, WB20["e_x"], "module"), ("e_y", "e_y", 0, 150, 0.1, WB20["e_y"], "module"),
    ("h", "module thickness h (vertical)", 4, 40, 0.1, WB20["h"], "module"),
    ("dz", "tolerance dz on VII", 0, 8, 0.1, 0, "thickness"),
    ("w_c", "base diameter w_c", 8, 40, 0.5, 17, "body"),
    ("d_p", "pin diameter d_p", 2, 8, 0.1, 4, "click"),
    ("u", "undercut u, the tooth", 0.1, 1.5, 0.05, 1.0, "click"),
    ("l_h", "lead-in l_h, the click triangle", 0.5, 6, 0.1, 1.8, "click"),
    ("t_l", "lip t_l, the hooks catch behind it", 0.4, 3, 0.1, 1.2, "click"),
    ("cl", "clearance c_l of the pin in the hole", 0.05, 0.5, 0.01, 0.15, "click"),
    ("p", "play p of the head in the cavity", 0, 1, 0.05, 0.3, "click"),
    ("explode", "explode the view by", 0, 30, 0.5, 0, "view"),
]
#: lengths that stay fixed: the textile grid height measured on WB 2.0, the frame members, the mark depth
FIXED = dict(t_x=1.3, w_e=1.2, w_b=3.4, l_c=0.0, mark_depth=0.5, mark_offset=1.0)
#: the WB 2.0 textile (warp 3200 tex, weft 800 tex, strand widths measured on 2026-10-12, grid 12.7 mm)
TEXTILE = dict(tex_warp=3200.0, tex_weft=800.0, w_warp=4.03, w_weft=2.07, l_x=12.7, l_y=12.7)
#: printable slope of the switch "printable without support" (TextileClip.a_p)
A_P = 30.0
#: the click of the thick spacer (IV and VII, 6.68 mm cones): undercut 1.0, lead-in 1.8, lip 1.2
_CLICK_THICK = dict(d_p=4, u=1.0, l_h=1.8, t_l=1.2, cl=0.15, p=0.3)
#: the standard spacers of WB 2.0, the first the default of the page: IV and VII without tolerance (14.67), V and VI
#: (7.34), and the two spacers when the upper formwork of VII is lowered by dz = 3 mm, IV alone (14.67) and VII
#: (11.73, upper cone 3.75 high, so a short head: undercut 0.8, lead-in 1.0, lip 1.0, play 0.2); the thin cones
#: (17.6 deg) cannot print without support
PRESETS = {
    "WB 2.0, IV and VII (t = 14.67)": dict(facet="VII", h=15, dz=0, printable=True, **_CLICK_THICK),
    "WB 2.0, V and VI (t = 7.34)": dict(facet="V", h=15, dz=0, printable=False, d_p=3, u=0.5, l_h=0.8, t_l=1.0, cl=0.15, p=0.15),
    "WB 2.0 with dz = 3 on VII, IV (t = 14.67)": dict(facet="IV", h=15, dz=3, printable=True, **_CLICK_THICK),
    "WB 2.0 with dz = 3 on VII, VII (t = 11.73)": dict(facet="VII", h=15, dz=3, printable=True,
                                                                d_p=4, u=0.8, l_h=1.0, t_l=1.0, cl=0.15, p=0.2),
}
#: VII carries the tolerance of the WB 2.0 formwork; the dz spacers of the set take SET_DZ while dz is 0
TOLERANCE_FACETS = ("VII",)
SET_DZ = 3.0
#: the click lengths and the inputs auto_click sets
CLICK = ("d_p", "u", "l_h", "t_l", "cl", "p")
#: the spacers of the set at every PITCH-th mesh opening of the grid (Sec. 7 of docs/spacers_derivation.md), on the
#: entire module (catalogue type E)
PITCH = 8
#: support threshold of the slicer profile the spacers print with (Bambu Studio, tree supports, 20 deg over the bed)
SUPPORT_ANGLE = 20.0
#: the lengths named in the section drawing: the inputs and the derived thickness and slot
LABELS = {"t", "z_t", "w_c", "d_p", "u", "l_h", "t_l", "cl", "p", "s_p", "l_s"}


_NZ = {}


def facet_normals(wb=None):
    """|n_z| of the seven facets I .. VII of the module wb (nan where a facet has no area, the strips of a module
    with e_y = 0), WB 2.0 (DP-SERIES) without it, so that t = (h - dz) |n_z| of a facet."""
    from textile_clip import facet_thickness
    if wb is not None:
        return {k: round(v / wb.h, 6) for k, v in facet_thickness(wb).items()}
    if not _NZ:
        try:
            from waterbomb import build_module
            _NZ.update(facet_normals(build_module("DP-SERIES")))
        except Exception:                                                 # the values of 13 Oct 2026
            _NZ.update({"I": 1.0, "II": 0.50035, "III": 1.0, "IV": 0.97773, "V": 0.48921, "VI": 0.48923, "VII": 0.97771})
    return dict(_NZ)


# ------------------------------------------------------------------- modules --
def _module_page():
    path = str(GEOMETRY)
    if path not in sys.path:
        sys.path.insert(0, path)
    from waterbomb.symmetric import module_page
    return module_page


def module_presets():
    """{name: {a .. h, stage}} of the module presets, the JSON files of 1_geometry/01_differentiable_geometry/presets (WB2.0, WB1.0
    first, then the saved ones), as the module page lists them."""
    return {name: dict({k: float(v[k]) for k in MODULE}, stage=v.get("stage", "TMSEB"))
            for name, v in _module_page().presets().items()}


def save_module(name, body):
    """Save the module of body (a .. h and the stage) as a preset of the module page; returns its name."""
    values = dict({k: float(body[k]) for k in MODULE}, stage=module_stage(body))
    values["z_m"] = values["h"] / 2
    return _module_page().save_preset(name, values).stem


def module_stage(body):
    return body.get("stage") if body.get("stage") in STAGES else "TMSEB"


def module_of(body):
    """The module of body, as the module page builds it (module_page.inputs and model, cached there): WB2.0 completed
    by a .. h and the stage of body, the textile layer at h/2."""
    mp = _module_page()
    vals = {k: float(body[k]) for k in MODULE if body.get(k) is not None}
    p = mp.inputs(dict(vals, stage=module_stage(body), z_m=vals.get("h", WB20["h"]) / 2, flat_rule=False))
    return mp.model(p)["wb"]


def normals_of(body):
    """|n_z| of the facets for derive: body["nz"] when given, else those of the module of body when it names
    one (a .. e_y), else WB 2.0."""
    if body.get("nz") is not None:
        return body["nz"]
    if any(body.get(k) is not None for k in MODULE if k != "h"):
        return facet_normals(module_of(body))
    return facet_normals()


# ------------------------------------------------------------------ geometry --
def _r1(x):
    return round(x + 1e-9, 1)


def derive(body):
    """Keyword arguments of TextileClip from the inputs of the page (facet, h, dz, w_c, the click d_p, u,
    l_h, t_l, cl, p and the switches); every other length depends on these:
        thickness  t = (h - dz) |n_z| of the facet, dz only on TOLERANCE_FACETS, and z_t = (h/2) |n_z|,
                   the textile at the layer; so h_1 = z_t - t_x/2 under the textile, h_2 = t - z_t - t_x/2 over it
        point      t_tip = w_a = min(1.5, h_1/3), the solid tip and the rounded point of the cone
        ring       b_z = min(0.8, h_1/5)
        wall       w_min = h_2/6 between 0.6 and 0.8
        slot       s_p = d_p/2, two hooks as thick as the slot is wide; l_s = h_1 - t_tip, down to 0.1 mm,
                   the hooks as long as the core allows
        marks      the facets of the same t, 3 mm high and 0.8 wide, 2.5 and 0.7 over a cone under 3.5 mm
        concavity  c_c = 0.03 where the socket cavity leaves room, else the straight cone
        a_p        A_P with the switch printable, else 0
    The facets are those of the module of body (a .. h, the stage), WB 2.0 when body names none, or body["nz"]
    ({facet: |n_z|}) when given."""
    from textile_clip import FACETS, TextileClip
    nz = normals_of(body)
    f = str(body.get("facet", "VII"))
    f = f if f in nz else "VII"
    h, dz = float(body.get("h", 15)), float(body.get("dz", 0))
    t_of = {k: round((h - (dz if k in TOLERANCE_FACETS else 0.0)) * n, 2) for k, n in nz.items()}
    t, z_t = t_of[f], round(h / 2 * nz[f], 2)
    if not math.isfinite(t):
        raise ValueError(f"facet {f} has no area on this module (e_y = 0 leaves no strips), choose another facet")
    t_x = FIXED["t_x"]
    h_1, h_2 = z_t - t_x / 2, t - z_t - t_x / 2
    t_tip = _r1(min(1.5, h_1 / 3))
    d_p = float(body.get("d_p", 4))
    kw = dict(FIXED, t=t, z_t=z_t, shape=str(body.get("shape", "cone")), frame=True,
              w_c=float(body.get("w_c", 17)), w_a=t_tip, t_tip=t_tip, b_z=_r1(min(0.8, h_1 / 5)),
              w_min=_r1(min(0.8, max(0.6, h_2 / 6))), d_p=d_p, s_p=_r1(d_p / 2),
              l_s=min(math.floor(10 * (h_1 - t_tip) + 1e-6) / 10, h_1 - t_tip),   # the 1e-6 must not pass the tip
              a_p=A_P if body.get("printable", True) else 0.0, c_c=0.03,
              mark_height=3.0 if h_2 >= 3.5 else 2.5, mark_stroke=0.8 if h_2 >= 3.5 else 0.7)
    for k in ("u", "l_h", "t_l", "cl", "p"):
        kw[k] = float(body.get(k, _CLICK_THICK[k]))
    kw["marks"] = tuple(k for k in FACETS if t_of.get(k) == t) if body.get("marks_on", True) else ()
    if kw["shape"] == "cone" and any("cavity" in v or "narrow" in v for v in TextileClip(**kw, strict=False).violations()):
        kw["c_c"] = 0.0
    return kw


def body_for(facet, dz=0.0, h=15.0, shape="cone"):
    """Request body of the spacer of a WB 2.0 facet, the same as on the page: the facet, h, dz (on VII only) and
    the shape, with the click and the printable switch of the preset of the nearest thickness."""
    t = derive(dict(facet=facet, h=h, dz=dz))["t"]
    p = min(PRESETS.values(), key=lambda q: abs(derive(dict(q, h=h))["t"] - t))
    return dict(facet=facet, h=h, dz=dz, shape=shape, printable=p["printable"], marks_on=True, w_c=17.0,
                **{k: p[k] for k in _CLICK_THICK})


def spacer_from(body):
    """TextileClip and Textile of a request body (the inputs and the switches, see derive)."""
    from textile_clip import Textile, TextileClip
    textile = Textile(t_x=FIXED["t_x"], **TEXTILE)
    return TextileClip(**derive(body)), textile


def auto_click(body):
    """The click (CLICK and printable) of the spacer of the facet of body that works: the click of the standard
    spacer of WB 2.0 (PRESETS) whose thickness is nearest to t and that builds at the module, dz, w_c, shape and
    marks of body, printable kept where the switch of body and the preset allow it, else switched off before the
    next preset is tried.  The thickness of a preset is that of its WB 2.0 facet at its own h, the thickness its
    click was made for, so on WB 2.0 at h = 15 these are the spacers of body_for, those of the STL files of the
    notebook.  {} when no preset fits (the upper cone too short for every click)."""
    t = derive(body)["t"]
    for q in sorted(PRESETS.values(), key=lambda q: abs(derive(q)["t"] - t)):
        for printable in ((True, False) if q["printable"] and body.get("printable", True) else (False,)):
            values = dict({k: float(q[k]) for k in CLICK}, printable=printable)
            try:
                spacer_from(dict(body, **values))
            except ValueError:
                continue
            return values
    return {}


_SETS = {}
_PLACED = {}


def _placements(body):
    """The spacers of the module of body at its mesh openings (textile_clip.place_clips at every PITCH-th opening, the
    base must lie on the facet), on the reinforcement of the stage of the module (TMSE for TMSE and TMSEB, else TMS):
    (counts, spots, messages), the number per facet on the entire module (catalogue type E) and the plan position
    (x, y, facet) of each in the upper-right quarter, cached by the module, the stage and w_c."""
    import types
    from textile_clip import FACETS, place_clips
    key = (tuple(round(float(body.get(k, WB20[k])), 6) for k in MODULE), module_stage(body), round(float(body.get("w_c", 17)), 6))
    if key in _PLACED:
        return _PLACED[key]
    counts, spots, messages = {}, [], []
    stub = types.SimpleNamespace(w_c=float(body.get("w_c", 17)))      # place_clips needs only the base of a spacer
    try:
        kind = "TMSE" if module_stage(body) in ("TMSE", "TMSEB") else "TMS"
        for pl in place_clips(module_of(body), lambda t: stub, pitch=PITCH, part=0, kind=kind):
            counts[pl["facet"]] = counts.get(pl["facet"], 0) + 1
            if tuple(pl["quarter"]) == (1, 1):
                spots.append([round(float(pl["q"][0]), 2), round(float(pl["q"][1]), 2), pl["facet"]])
    except Exception as e:                                              # no reinforcement grid on this module
        messages.append(f"placement: {e}, every facet taken")
        counts = {k: None for k in FACETS}
    while len(_PLACED) >= 8:
        _PLACED.pop(next(iter(_PLACED)))
    _PLACED[key] = counts, spots, messages
    return _PLACED[key]


def _centroid(P):
    """Area centroid of the plan polygon P (the mean of its vertices when it has no area)."""
    A = cx = cy = 0.0
    for (x0, y0), (x1, y1) in zip(P, P[1:] + P[:1]):
        w = x0 * y1 - x1 * y0
        A, cx, cy = A + w, cx + (x0 + x1) * w, cy + (y0 + y1) * w
    if abs(A) < 1e-9:
        return [sum(p[0] for p in P) / len(P), sum(p[1] for p in P) / len(P)]
    return [cx / (3 * A), cy / (3 * A)]


def module_plan(body):
    """The plan of the upper-right quarter of the module of body for the drawing of the page: the facets I .. VII of
    the textile layer on the reinforcement the spacers are placed on (the faces of place_clips, folded, TMSE for
    TMSE and TMSEB, else TMS; the zero-thickness facets when the module has no grid), coloured as
    textile_clip.FACET_COLOURS, with their t, the base circles of the spacers where place_clips puts them, and
    the bounding box."""
    from textile_clip import FACET_COLOURS, FACETS, _ensure_reinforcement
    wb, nz = module_of(body), normals_of(body)
    h, dz = float(body.get("h", WB20["h"])), float(body.get("dz", 0))
    try:
        kind = "TMSE" if module_stage(body) in ("TMSE", "TMSEB") else "TMS"
        _ensure_reinforcement(wb, kind)
        X, faces = getattr(wb, f"X_ur_{kind}_L")[wb.layers[0]], getattr(wb, f"I_ur_{kind}_L")
        named = [(FACETS[wb.LR_MAPPING[f]], face) for f, face in enumerate(faces)]
    except Exception:
        X, named = wb.X_ur_ZTM, list(zip(FACETS, wb.I_ur_SURFACES_ZTM))
    facets = []
    for name, face in named:
        P = [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in X[list(face)]]
        t = (h - (dz if name in TOLERANCE_FACETS else 0.0)) * nz[name]
        facets.append({"name": name, "poly": P, "t": round(t, 2) if math.isfinite(t) else None, "c": _centroid(P),
                       "colour": "#%02x%02x%02x" % tuple(int(255 * v) for v in FACET_COLOURS[name])})
    xs = [p[0] for f in facets for p in f["poly"]]
    ys = [p[1] for f in facets for p in f["poly"]]
    return {"facets": facets, "spots": _placements(body)[1], "w_c": float(body.get("w_c", 17)),
            "box": [min(xs), min(ys), max(xs), max(ys)]}


def spacer_set(body):
    """The spacers the module of body needs.  The facets that take spacers and their number on the entire module
    are those of _placements.  The set holds one spacer per thickness of these facets without
    the tolerance and the spacers of TOLERANCE_FACETS with their upper formwork dz lower (SET_DZ while dz is 0),
    each with the click of auto_click at the w_c, shape, printable and marks of body.  Returns (rows, without,
    messages), cached by these inputs: a row holds the facets, dz, t, the click (empty when no preset fits), the
    spacer (None then), the number on the module and the height h_2 of its upper cone; without lists the facets
    that take no spacer."""
    from textile_clip import FACETS
    dz = float(body.get("dz", 0)) or SET_DZ
    key = (tuple(round(float(body.get(k, WB20[k])), 6) for k in MODULE), module_stage(body), dz,
           round(float(body.get("w_c", 17)), 6), str(body.get("shape", "cone")), bool(body.get("printable", True)),
           bool(body.get("marks_on", True)), json.dumps(body.get("nz"), sort_keys=True))
    if key in _SETS:
        return _SETS[key]
    counts, _, messages = _placements(body)
    messages = list(messages)
    nz = normals_of(body)
    counts = {k: n for k, n in counts.items() if math.isfinite(nz.get(k, math.nan))}
    rows = []
    for dz_row, facets in ((0.0, [k for k in FACETS if k in counts]), (dz, [k for k in TOLERANCE_FACETS if k in counts])):
        by_t = {}
        for f in facets:
            by_t.setdefault(derive(dict(body, facet=f, dz=dz_row))["t"], []).append(f)
        for t, names in by_t.items():
            target = dict(body, facet=names[0], dz=dz_row)
            values = auto_click(target)
            spacer = spacer_from(dict(target, **values))[0] if values else None
            d = derive(target)
            rows.append(dict(facets=names, dz=dz_row, t=t, click=values, spacer=spacer,
                             count=None if any(counts[f] is None for f in names) else sum(counts[f] for f in names),
                             h_2=d["t"] - d["z_t"] - FIXED["t_x"] / 2))
    res = rows, [k for k in FACETS if k not in counts], messages
    while len(_SETS) >= 8:
        _SETS.pop(next(iter(_SETS)))
    _SETS[key] = res
    return res


def _mesh_json(m):
    import numpy as np
    return {"v": np.round(np.asarray(m.vertices, float), 4).ravel().tolist(),
            "f": np.asarray(m.faces, int).ravel().tolist()}


def _rings(poly):
    out = []
    for g in getattr(poly, "geoms", [poly]):
        if g.is_empty:
            continue
        out.append([[round(x, 3), round(y, 3)] for x, y in g.exterior.coords])
        for ring in g.interiors:
            out.append([[round(x, 3), round(y, 3)] for x, y in ring.coords])
    return out


def _set_json(body):
    """The spacers of the module of body for the page: one row per spacer (the facets, dz, t, the click, the number
    on the module, the hook strain), the facets without spacer and the messages."""
    rows, without, messages = spacer_set(body)
    out = []
    for r in rows:
        c, sp = r["click"], r["spacer"]
        out.append({"facets": " ".join(r["facets"]), "facet": r["facets"][0], "dz": r["dz"], "t": r["t"],
                    "ok": sp is not None, "count": r["count"], "h_2": round(r["h_2"], 2),
                    "click": ", ".join(f"{k} {c[k]:g}" for k in CLICK) if c else "",
                    "printable": bool(c.get("printable")) if c else False,
                    "strain": round(100 * sp.hook_strain, 2) if sp is not None else None})
    return {"rows": out, "without": without, "messages": messages}


def spacer_json(body):
    """Geometry, section, numbers and checks of one spacer, or the violations of an impossible one, with the
    thickness of every facet of the module and the spacers of the module (spacer_set).  With body["auto"] the
    click is that of auto_click, returned as "click" for the sliders of the page."""
    import trimesh
    from textile_clip import FACETS, RHO_PLA, roving_meshes
    body = dict(body)
    try:
        nz = normals_of(body)
    except Exception as e:                                              # the package refuses the module
        return {"ok": False, "violations": [f"module refused: {e}"]}
    h, dz_in = float(body.get("h", 15)), float(body.get("dz", 0))
    head = {"module_t": {k: (round((h - (dz_in if k in TOLERANCE_FACETS else 0.0)) * nz[k], 2) if math.isfinite(nz[k])
                             else None) for k in FACETS}}
    try:
        head["set"] = _set_json(body)
    except Exception as e:
        head["set"] = {"rows": [], "without": [], "messages": [f"spacers of the module: {e}"]}
    try:
        head["plan"] = module_plan(body)
    except Exception as e:
        head["set"]["messages"].append(f"plan of the module: {e}")
    notes = []
    if body.get("auto"):
        try:
            click = auto_click(body)
        except ValueError as e:
            click = {}
            notes.append(str(e))
        if click:
            body.update(click)
            head["click"] = click
        elif not notes:
            notes.append("no click of the standard spacers fits this facet, set the click by hand")
    try:
        spacer, textile = spacer_from(body)
    except ValueError as e:
        return dict(head, ok=False, violations=list(dict.fromkeys(notes + [str(e)])))
    meshes = spacer.meshes()
    out = dict(head, ok=True, pin=_mesh_json(meshes["pin"]), socket=_mesh_json(meshes["socket"]),
               section={"pin": _rings(spacer.section("pin")), "socket": _rings(spacer.section("socket"))},
               violations=[], warnings=notes + textile.clip_violations(spacer))
    if body.get("rovings", True):
        out["rovings"] = _mesh_json(trimesh.util.concatenate(roving_meshes(textile, n=1)))
    vol = {k: float(m.volume) for k, m in meshes.items()}
    f = str(body.get("facet", "VII"))
    dz = float(body.get("dz", 0)) if f in TOLERANCE_FACETS else 0.0
    out["geom"] = {"t": spacer.t, "t_x": spacer.t_x, "z_formwork": spacer.z_formwork, "z_free": spacer.z_free,
                   "l_x": textile.l_x, "l_y": textile.l_y}
    out["info"] = {
        "facet": f"{f}, " + (f"upper formwork {dz:g} mm lower, t = (h - dz) |n_z|, z_t = (h/2) |n_z|" if dz > 0
                             else "t = h |n_z|, textile at t/2"),
        "t, z_t": f"{spacer.t:.2f}, {spacer.z_t:.2f}",
        "h_1, h_2 (cone under and over the textile)": f"{spacer.h_1:.2f}, {spacer.h_2:.2f}",
        "slot s_p, l_s": f"{spacer.s_p:.2f}, {spacer.l_s:.2f}",
        "tip t_tip, ring b_z, wall w_min, concavity c_c": f"{spacer.t_tip:.1f}, {spacer.b_z:.1f}, {spacer.w_min:.1f}, {spacer.c_c:g}",
        "marks": " ".join(spacer.marks) or "none",
        "hook strain [%]": 100 * spacer.hook_strain,
        f"faces < {SUPPORT_ANGLE:g} deg towards the bed [mm2]": overhang_text(spacer, meshes),
        "pin, socket [mm3]": f"{vol['pin']:.0f}, {vol['socket']:.0f}", "PLA [g]": (vol["pin"] + vol["socket"]) * RHO_PLA}
    out["labels"] = [lab for lab in section_labels(spacer, textile) if lab["name"] in LABELS]
    out["textile"] = textile_section(textile)
    return out


def overhang_text(spacer, meshes):
    """Area of the faces that look down at the bed flatter than SUPPORT_ANGLE in the print orientation
    (pin tip down, socket base down), pin with its hook catch faces apart, and socket."""
    from textile_clip import bed_overhang, catch_faces
    pin, sock = meshes["pin"], meshes["socket"]
    d, c = bed_overhang(pin, SUPPORT_ANGLE), catch_faces(spacer, pin)
    return (f"pin {pin.area_faces[d & ~c].sum():.1f} (+ {pin.area_faces[d & c].sum():.1f} catch faces), "
            f"socket {sock.area_faces[bed_overhang(sock, SUPPORT_ANGLE)].sum():.1f}")


def section_labels(spacer, textile):
    """Where every slider parameter sits in the section x = 0, for the labels of the section drawing,
    all in (y, z) mm.  A "dim" is a dimension line from p0 to p1 with extension lines from the object
    points e0, e1 and the symbol on the side `at` (l, r, a above, b below) or at the text position `tp`
    with a connector; a "leader" points from the text at `to` (anchored start or end) to the object
    point `at`.  h_1, h_2 and the strand heights are results of the numbers table, not sliders, and get
    no label; the warp rovings run along y behind the plane, so l_x, the warp strand and the tex values
    have no place in this section."""
    c = spacer
    R, ra = c.w_c / 2, c.r_tip                                     # no rounded point on the pyramid
    zb, zs, zf, zu = -c.t_x / 2, c.t_x / 2, c.z_formwork, c.z_free
    rp, rh, rt = c.d_p / 2, c.d_p / 2 + c.u, c.r_top
    r_hole, r_cav, r_hs = rp + c.cl, rh + c.cl, c.r_housing
    zh, zl, zt, zc, zhs = c.z_h, c.z_land, c.z_top, c.z_cavity, c.z_housing
    h1, h2 = c.h_1, c.h_2
    L = []

    def dim(name, e0, e1, p0, p1, at, tp=None):
        d = dict(kind="dim", name=name, e0=list(map(float, e0)), e1=list(map(float, e1)),
                 p0=list(map(float, p0)), p1=list(map(float, p1)), at=at)
        if tp is not None:
            d["tp"] = list(map(float, tp))
        L.append(d)

    def leader(name, at, to, anchor="start"):
        L.append(dict(kind="leader", name=name, at=list(map(float, at)), to=list(map(float, to)), anchor=anchor))

    # thickness
    dim("t", (-R, zf), (-R, zu), (-R - 8, zf), (-R - 8, zu), "l")
    dim("z_t", (-R, zf), (-R, 0.0), (-R - 5, zf), (-R - 5, 0.0), "l")      # formwork face to the textile mid-plane
    dim("t_x", (R, zb), (R, zs), (R + 6, zb), (R + 6, zs), "r")
    # body
    dim("w_c", (-R, zb), (R, zb), (-R, zf - 4.2), (R, zf - 4.2), "b")
    if c.shape == "cone":
        dim("w_a", (-ra, zf + ra), (ra, zf + ra), (-ra, zf - 1.7), (ra, zf - 1.7), "b")  # the tip circle at its equator
    if c.shape == "cone" and c.c_c > 1e-9:
        mid = c.profile(h1, 16)[8]                                # (r, zeta) at mid-height of the arc
        leader("c_c", (-mid[0], zb - mid[1]), (-R - 2.5, zf + 0.2 * h1), "end")
    # pin and head
    z_core = zb - c.l_s - 0.8 if c.l_s + 0.8 < h1 - c.t_tip else (zf + c.t_tip + zb) / 2
    leader("d_p", (-rp, z_core), (-R - 2.5, zf + 0.45 * h1), "end")
    leader("u", (rh - 0.05, zh + 0.05), (R + 3, zh + 3.4))
    dim("l_h", (rh, zl), (rt, zt), (r_hs + 4, zl), (r_hs + 4, zt), "r")
    if c.l_c > 0.05:
        dim("l_c", (rh, zh), (rh, zl), (r_hs + 4, zh), (r_hs + 4, zl), "r")
    leader("d_t", (-rt, zt), (-r_hs - 3, zhs + 0.9), "end")
    dim("s_p", (-c.s_p / 2, zb - c.l_s), (c.s_p / 2, zb - c.l_s),
        (-c.s_p / 2, zb - c.l_s + 0.7), (c.s_p / 2, zb - c.l_s + 0.7), "r")
    dim("l_s", (c.s_p / 2, zb - c.l_s), (c.s_p / 2, zb), (R + 2, zb - c.l_s), (R + 2, zb), "r")
    leader("cl", (rp + c.cl / 2, (zs + zh) / 2), (R + 3, zs - 0.3))
    # socket
    dim("t_l", (r_hole, zs), (r_cav, zh), (R + 2, zs), (R + 2, zh), "r")
    leader("p", (0.5 * rt, (zt + zc) / 2), (r_hs + 4, zc + 1.4))
    if c.a_p > 0:                                                 # conical roof: the wall w_min beside the cavity
        dim("w_min", (-r_cav, c.z_roof), (-r_hs, c.z_roof), (-r_hs, zc + 1.0), (-r_cav, zc + 1.0), "a")
        leader("a_p", (0.5 * r_cav, (c.z_roof + zc) / 2), (r_hs + 4, zc + 2.6))
    else:
        dim("w_min", (-r_cav, zc), (-r_hs, zhs), (-r_hs - 1.5, zc), (-r_hs - 1.5, zhs), "l")
    # frame
    dim("w_b", (R - c.w_b, zb), (R, zb), (R - c.w_b, zb - 3), (R, zb - 3), "b")
    dim("b_z", (-c.radius_at(c.b_z, h1), zb - c.b_z), (-R, zb), (-R - 3, zb - c.b_z), (-R - 3, zb), "l")
    dim("t_tip", (ra, zf), (c.radius_at(c.t_tip, h1), zf + c.t_tip), (ra + 2.5, zf), (ra + 2.5, zf + c.t_tip), "r")
    mid2 = c.profile(h2, 16)[8]
    if c.marks:                                                   # the plate cut by the section
        leader("w_e", (-mid2[0] + 0.5 * c.w_e, zs + mid2[1]), (-R - 2.5, zu - 1.2), "end")
    elif c.shape == "cone":                                       # a rib behind the plane, at 45 deg
        leader("w_e", (-mid2[0] * 0.7071, zs + mid2[1]), (-R - 2.5, zu - 1.2), "end")
    else:
        leader("w_e", (-(R + ra) / 2 + 0.5 * c.w_e, zs + h2 / 2), (-R - 2.5, zu - 1.2), "end")
    # marks on the +y plate of the socket piece (the right side of the section)
    if c.marks:
        import numpy as np
        b0 = np.array([R, zs])
        e = np.array([ra - R, h2]); e = e / np.linalg.norm(e)      # along the slant, base edge to tip
        n = np.array([e[1], -e[0]])                                # outward
        p_off, p_top = b0 + e * c.mark_offset, b0 + e * (c.mark_offset + c.mark_height)
        dim("mark_offset", b0, p_off, b0 + 1.5 * n, p_off + 1.5 * n, "r", tp=(R + 7, zs + 0.4))
        dim("mark_height", p_off, p_top, p_off + 1.5 * n, p_top + 1.5 * n, "r",
            tp=(R + 7, float(((p_off + p_top) / 2)[1])))
        g = b0 + e * (c.mark_offset + c.mark_height / 2) - n * 0.5 * c.mark_depth
        leader("mark_depth", g, (R + 7, float(p_top[1]) + 1.0))
        leader("mark_stroke", g + e * 0.3, (R + 7, float(p_top[1]) + 2.3))
    # textile: the weft rovings cut by the plane
    tx = textile
    z_ly = zb - 1.9 if c.l_s > 3.6 else zb - c.l_s - 1.3           # clear of the s_p line at the slot floor
    dim("l_y", (-tx.l_y / 2, zs - tx.h_weft / 2), (tx.l_y / 2, zs - tx.h_weft / 2),
        (-tx.l_y / 2, z_ly), (tx.l_y / 2, z_ly), "b")
    leader("w_weft", (-tx.l_y / 2 - tx.w_weft / 2, zs - tx.h_weft / 2), (-R - 2.5, zs + 1.2), "end")
    return L


def textile_section(textile):
    """The rovings in the section x = 0: the weft rovings cut (rectangles w_weft x h_weft in the upper
    layer at y = +-l_y/2) and the warp band behind the plane (the lower layer, over the width)."""
    tx = textile
    cut = [[-tx.l_y / 2, tx.t_x / 2 - tx.h_weft, tx.w_weft, tx.h_weft], [tx.l_y / 2, tx.t_x / 2 - tx.h_weft, tx.w_weft, tx.h_weft]]
    return {"cut": cut, "behind": [-tx.t_x / 2, tx.h_warp], "t_x": tx.t_x}


def set_stl_files(body, name="module", folder=None):
    """Pin and socket STL of every spacer of the module of body (spacer_set) in outputs/stl/<name>/, named by the
    shape, the facets, dz and t, so that the cone and the pyramid stand side by side; returns {spacer: [paths]}."""
    import re
    rows, _, _ = spacer_set(body)
    folder = Path(folder) if folder else FOLDER / "outputs" / "stl" / (re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name)).strip("_.") or "module")
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for r in rows:
        if r["spacer"] is None:
            continue
        tag = r["spacer"].shape + "_" + "_".join(r["facets"]) + (f"_dz{r['dz']:g}" if r["dz"] > 0 else "")
        paths[tag] = []
        for piece, m in r["spacer"].meshes().items():
            p = folder / f"spacer_{tag}_{piece}_t{r['t']:.2f}.stl"
            m.export(p)
            paths[tag].append(str(p))
    return paths


def stl_files(body, folder=None):
    """Write page_<shape>_pin_t<t>.stl and page_<shape>_socket_t<t>.stl of the spacer of the body; returns their paths."""
    spacer, _ = spacer_from(body)
    folder = Path(folder) if folder else FOLDER / "outputs" / "stl"
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, m in spacer.meshes().items():
        p = folder / f"page_{spacer.shape}_{name}_t{spacer.t:.2f}.stl"
        m.export(p)
        paths[name] = str(p)
    return paths


# ---------------------------------------------------------------------- page --
CSS = """
body{font-family:Georgia,"Times New Roman",serif;margin:0;background:#fcfcfb;color:#0b0b0b;font-size:14px}
header{padding:10px 16px;border-bottom:1px solid #e6e5e1;display:flex;flex-wrap:wrap;gap:8px 14px;align-items:flex-end}
header h1{font-size:15px;margin:0 12px 4px 0;font-weight:normal;width:100%}
main{display:grid;grid-template-columns:minmax(330px,0.85fr) minmax(480px,1.9fr);gap:12px;padding:12px 16px}
.duo{display:grid;grid-template-columns:1fr 1fr;gap:0 10px} @media(max-width:1200px){.duo{grid-template-columns:1fr}}
section.panel{border:1px solid #e6e5e1;border-radius:4px;background:#fff;padding:8px 10px;margin-bottom:10px}
section.panel h2{font-size:13px;margin:0 0 6px;color:#00549f;font-weight:normal;text-transform:lowercase;letter-spacing:.02em}
.sl{display:grid;grid-template-columns:1fr 150px 58px;gap:6px;align-items:center;font-size:12px;margin:2px 0}
.sl label{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.sl input[type=range]{width:100%;margin:0;accent-color:#00549f}
.sl input[type=number]{font:inherit;font-size:11px;width:54px;padding:1px 3px;border:1px solid #c9c8c3;border-radius:3px}
.row{display:flex;flex-wrap:wrap;gap:6px 12px;align-items:center;font-size:12px;margin:4px 0}
select,input[type=text]{font:inherit;font-size:12px;padding:2px 4px;border:1px solid #c9c8c3;border-radius:3px;background:#fff}
button{font:inherit;font-size:12px;padding:3px 10px;border:1px solid #c9c8c3;border-radius:3px;background:#f4f4f2;cursor:pointer}
button:hover{background:#eef3fa} button.red{border-color:#cc071e;color:#cc071e}
canvas#v3{width:100%;height:300px;border:1px solid #eeede9;border-radius:3px;background:#fff;display:block;touch-action:none}
#sec{width:100%;height:300px;border:1px solid #eeede9;border-radius:3px;background:#fff;display:block}
#plan{width:100%;height:300px;border:1px solid #eeede9;border-radius:3px;background:#fff;display:block} #plan .fct{cursor:pointer}
table.set{border-collapse:collapse;font-size:12px;width:100%} table.set th{text-align:left;font-weight:normal;color:#52514e;padding:1px 6px 1px 0}
table.set td{padding:1px 6px 1px 0;border-bottom:1px solid #f0efeb;font-variant-numeric:tabular-nums} tr.pick{cursor:pointer} tr.pick:hover{background:#f4f6f9} tr.cur{background:#eef3fa}
table.info{border-collapse:collapse;font-size:12px;width:100%} table.info td{padding:1px 6px 1px 0;border-bottom:1px solid #f0efeb} table.info td:last-child{text-align:right;font-variant-numeric:tabular-nums}
.bad{color:#cc071e;font-size:12px} .warn{color:#b35c00;font-size:12px} .note{color:#52514e;font-size:12px}
#status{font-size:12px;color:#52514e}
@media(max-width:900px){main{grid-template-columns:1fr}}
"""

JS = r"""
const P = __PARAMS__, SERVER = __SERVER__, TOL = __TOL__, STAGES = __STAGES__, FACETS = ["I", "II", "III", "IV", "V", "VI", "VII"];
let MODULES = __MODULES__;
const MOD = ["a", "b", "c", "gamma", "e_x", "e_y", "h"], CLK = ["d_p", "u", "l_h", "t_l", "cl", "p"];
const $ = id => document.getElementById(id);
window.onerror = (m, s, l) => { $("status").textContent = "page error: " + m + " (line " + l + ")"; };
function bridge() { try { return window.parent && window.parent !== window ? window.parent.__spacer_comm || null : null; } catch (e) { return null; } }
async function api(path, body) {
  const b = bridge();
  if (b) { const r = await b({method: "POST", path, body}); if (r.status >= 400) throw new Error(r.statusText || ("HTTP " + r.status)); return r.json; }
  const r = await fetch(SERVER + path, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
  if (!r.ok) throw new Error("HTTP " + r.status); return r.json();
}
// ---- sliders ----------------------------------------------------------------------------
const groups = {};
for (const [name, label, lo, hi, step, val, group] of P) (groups[group] = groups[group] || []).push({name, label, lo, hi, step, val});
const left = $("sliders");
for (const g in groups) {
  const sec = document.createElement("section"); sec.className = "panel"; sec.innerHTML = `<h2>${g}</h2>`;
  if (g === "module") sec.innerHTML += `<div class="row"><label>preset <select id="preset"></select></label>
     <label>stage <select id="stage">${STAGES.map(k => `<option${k === "TMSEB" ? " selected" : ""}>${k}</option>`).join("")}</select></label>
     <input type="text" id="pname" size="10" placeholder="name"><button id="psave">save preset</button></div>`;
  if (g === "thickness") sec.innerHTML += `<div class="row"><label title="t = (h - dz) |n_z| of the facet (dz only on ${TOL.join(", ")}), z_t = (h/2) |n_z|">facet <select id="facet">${FACETS.map(k => `<option value="${k}"${k === "VII" ? " selected" : ""}>${k}</option>`).join("")}</select></label></div>`;
  if (g === "click") sec.innerHTML += `<div class="row"><label title="the click of the standard spacer of WB 2.0 that fits the facet"><input type="checkbox" id="auto" checked> auto click</label></div>`;
  if (g === "body") sec.innerHTML += `<div class="row"><label>shape <select id="shape"><option value="cone">concave cone</option><option value="pyramid">pyramid</option></select></label>
     <label title="no face looks down at the bed flatter than 30 deg: pin printed tip down, socket base down"><input type="checkbox" id="printable" checked> printable without support</label>
     <label title="the facets of the same thickness, engraved on both pieces"><input type="checkbox" id="marks_on" checked> marks</label></div>`;
  if (g === "view") sec.innerHTML += `<div class="row"><label><input type="checkbox" id="rovings" checked> rovings</label>
     <label><input type="checkbox" id="labels" checked> labels in the section</label>
     <button id="vIso">iso</button><button id="vTop">plan</button><button id="vFront">along y</button><button id="vSide">along x</button></div>`;
  for (const s of groups[g]) {
    const d = document.createElement("div"); d.className = "sl";
    d.innerHTML = `<label title="${s.name}">${s.label}</label><input type="range" id="r_${s.name}" min="${s.lo}" max="${s.hi}" step="${s.step}" value="${s.val}"><input type="number" id="n_${s.name}" min="${s.lo}" max="${s.hi}" step="${s.step}" value="${s.val}">`;
    sec.appendChild(d);
  }
  left.appendChild(sec);
}
const presetSel = $("preset");
function fillPresets(sel) {
  presetSel.innerHTML = Object.keys(MODULES).map(k => `<option value="${k}">${k}</option>`).join("") + `<option value="">custom</option>`;
  presetSel.value = sel in MODULES ? sel : "";
}
fillPresets(Object.keys(MODULES)[0]);                                  // WB2.0
function value(name) { return parseFloat($("n_" + name).value); }
function setValue(name, v) { $("r_" + name).value = v; $("n_" + name).value = v; }
let wantPrintable = true;                                              // the switch as set by hand, auto_click may turn it off
function body() {
  const b = {facet: $("facet").value, shape: $("shape").value, printable: $("auto").checked ? wantPrintable : $("printable").checked, marks_on: $("marks_on").checked,
             rovings: $("rovings").checked, stage: $("stage").value, auto: $("auto").checked};
  for (const [name] of P) b[name] = value(name);
  return b;
}
let timer = null, busy = false, again = false;
function schedule() { clearTimeout(timer); timer = setTimeout(update, 250); }
for (const [name] of P) {
  const r = $("r_" + name), n = $("n_" + name);
  const moved = () => { if (name === "explode") return place();
    if (MOD.includes(name)) presetSel.value = ""; if (CLK.includes(name)) $("auto").checked = false; schedule(); };
  r.oninput = () => { n.value = r.value; moved(); };
  n.onchange = () => { r.value = n.value; moved(); };
}
for (const id of ["shape", "marks_on", "rovings", "auto"]) $(id).onchange = schedule;
$("facet").onchange = () => { if (lastPlan) plan(lastPlan); schedule(); };
$("printable").onchange = () => { wantPrintable = $("printable").checked; schedule(); };
$("stage").onchange = () => { presetSel.value = ""; schedule(); };
window.choose = (facet, dz) => { $("facet").value = facet; setValue("dz", dz); schedule(); };   // a spacer of the module
let last = null;
$("labels").onchange = () => { if (last) section(last); };
presetSel.onchange = () => { const p = MODULES[presetSel.value]; if (!p) return;
  for (const k of MOD) setValue(k, p[k]); $("stage").value = p.stage; schedule(); };
$("psave").onclick = async () => { const name = $("pname").value.trim(); if (!name) { $("status").textContent = "name the preset first"; return; }
  try { const r = await api("/module_preset", dict(body(), {name})); MODULES = r.presets; fillPresets(r.name); $("status").textContent = "preset " + r.name + " saved"; }
  catch (e) { $("status").textContent = "saving failed: " + e.message; } };
function dict(a, b) { return Object.assign({}, a, b); }
$("stl").onclick = async () => { $("status").textContent = "writing STL ..."; try { const r = await api("/stl", body()); $("status").textContent = "STL written: " + Object.values(r).join(", "); } catch (e) { $("status").textContent = "STL failed: " + e.message; } };
$("stlset").onclick = async () => { $("status").textContent = "writing the STL of the spacers of the module ...";
  try { const r = await api("/stl_set", dict(body(), {name: presetSel.value || "custom"})); const n = Object.keys(r).length;
    $("status").textContent = n + " spacers written: " + (n ? Object.values(r)[0][0].replace(/[^/]*$/, "") : ""); }
  catch (e) { $("status").textContent = "STL failed: " + e.message; } };
// ---- three.js view --------------------------------------------------------------------
const cv = $("v3"), renderer = new THREE.WebGLRenderer({canvas: cv, antialias: true, preserveDrawingBuffer: true});
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
const scene = new THREE.Scene(); scene.background = new THREE.Color(0xffffff);
const camera = new THREE.PerspectiveCamera(28, 4 / 3, 0.5, 2000);
scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8a80, 0.75));
const key = new THREE.DirectionalLight(0xffffff, 0.9); key.position.set(-30, -40, 60); scene.add(key);
const fill = new THREE.DirectionalLight(0xffffff, 0.35); fill.position.set(50, 60, 20); scene.add(fill);
const view = {az: 55, el: 22, dist: 90, target: [0, 0, 0], pan: [0, 0]};
const parts = {pin: null, socket: null, rovings: null};
const MAT = {pin: 0xed8c26, socket: 0x4080cc, rovings: 0x2a2a2a};
function geometry(m) {
  const v = m.v, f = m.f, pos = new Float32Array(f.length * 3);
  for (let i = 0; i < f.length; i++) { const k = 3 * f[i]; pos[3 * i] = v[k]; pos[3 * i + 1] = v[k + 1]; pos[3 * i + 2] = v[k + 2]; }
  const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.BufferAttribute(pos, 3)); g.computeVertexNormals(); return g;
}
function setPart(name, m) {
  if (parts[name]) { scene.remove(parts[name]); parts[name].geometry.dispose(); parts[name] = null; }
  if (!m) return;
  const mesh = new THREE.Mesh(geometry(m), new THREE.MeshPhongMaterial({color: MAT[name], shininess: name === "rovings" ? 60 : 25, side: THREE.DoubleSide, flatShading: true}));
  parts[name] = mesh; scene.add(mesh);
}
let info = {z_formwork: -7, z_free: 7, t_x: 1.3, l_x: 12.7, l_y: 12.7};   // the geometry record of the last spacer
function place() {
  const e = value("explode");
  if (parts.socket) parts.socket.position.z = 2 * e;
  if (parts.rovings) parts.rovings.position.z = e;
  frame();
}
function frame() {
  const e = value("explode"), lo = info.z_formwork - 2, hi = info.z_free + 2 * e + 2, r = Math.max(1.5 * info.l_x, 1.5 * info.l_y, value("w_c"));
  view.target = [0, 0, (lo + hi) / 2]; view.dist = Math.max(3.0 * r, 2.6 * (hi - lo));
  draw();
}
function draw() {
  const w = cv.clientWidth, h = cv.clientHeight; if (cv.width !== w * renderer.getPixelRatio()) renderer.setSize(w, h, false);
  camera.aspect = w / h; camera.updateProjectionMatrix();
  const az = view.az * Math.PI / 180, el = view.el * Math.PI / 180;
  const t = view.target, d = view.dist;
  camera.position.set(t[0] + d * Math.cos(el) * Math.cos(az) + view.pan[0], t[1] + d * Math.cos(el) * Math.sin(az) + view.pan[1], t[2] + d * Math.sin(el));
  camera.up.set(0, 0, 1); camera.lookAt(t[0] + view.pan[0], t[1] + view.pan[1], t[2]);
  renderer.render(scene, camera);
}
(() => { let drag = null;
  cv.onpointerdown = e => { drag = {x: e.clientX, y: e.clientY, az: view.az, el: view.el, pan: view.pan.slice(), mode: e.shiftKey ? "pan" : "orbit"}; cv.setPointerCapture(e.pointerId); };
  cv.onpointermove = e => { if (!drag) return; const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    if (drag.mode === "orbit") { view.az = drag.az - 0.4 * dx; view.el = Math.max(-89, Math.min(89, drag.el + 0.4 * dy)); }
    else { const s = view.dist / 600; view.pan = [drag.pan[0] - s * dx * Math.sin(view.az * Math.PI / 180), drag.pan[1] + s * dx * Math.cos(view.az * Math.PI / 180)]; }
    draw(); };
  cv.onpointerup = () => { drag = null; };
  cv.onwheel = e => { e.preventDefault(); view.dist *= Math.exp(0.001 * e.deltaY); draw(); };
  $("vIso").onclick = () => { view.az = 55; view.el = 22; view.pan = [0, 0]; frame(); };
  $("vTop").onclick = () => { view.az = -90; view.el = 89; view.pan = [0, 0]; frame(); };
  $("vFront").onclick = () => { view.az = -90; view.el = 0; view.pan = [0, 0]; frame(); };
  $("vSide").onclick = () => { view.az = 0; view.el = 0; view.pan = [0, 0]; frame(); };
  window.addEventListener("resize", draw);
})();
// ---- section SVG ------------------------------------------------------------------------
// the symbol of a slider: a_b as a with the subscript b, the mark sliders in words
function sym(name) {
  const words = {mark_depth: "mark depth", mark_height: "mark height", mark_stroke: "mark stroke", mark_offset: "mark offset", cl: "c_l"};
  const n = words[name] || name;
  if (!n.includes("_")) return n;
  const [a, b] = n.split("_"); return `${a}<tspan dy="2.2" font-size="6.5">${b}</tspan>`;
}
const TXT = 'font-size="8.5" fill="#00549f" style="paint-order:stroke;stroke:#fff;stroke-width:3px;stroke-linejoin:round"';
function labels(L, X, Y) {
  let out = "";
  const line = (a, b, col, w) => `<line x1="${X(a[0]).toFixed(1)}" y1="${Y(a[1]).toFixed(1)}" x2="${X(b[0]).toFixed(1)}" y2="${Y(b[1]).toFixed(1)}" stroke="${col}" stroke-width="${w}"/>`;
  const text = (x, y, name, anchor) => `<text x="${x.toFixed(1)}" y="${y.toFixed(1)}" text-anchor="${anchor}" dominant-baseline="middle" ${TXT}>${sym(name)}</text>`;
  for (const l of L) {
    if (l.kind === "dim") {
      const [p0, p1] = [l.p0, l.p1], d = [p1[0] - p0[0], p1[1] - p0[1]], n = Math.hypot(d[0], d[1]) || 1, u = [d[0] / n, d[1] / n];
      for (const [e, p] of [[l.e0, p0], [l.e1, p1]]) {                     // extension lines, 0.7 mm past the line
        const v = [p[0] - e[0], p[1] - e[1]], m = Math.hypot(v[0], v[1]) || 1;
        out += line(e, [p[0] + 0.7 * v[0] / m, p[1] + 0.7 * v[1] / m], "#52514e", 0.45);
      }
      out += line(p0, p1, "#00549f", 0.7);
      for (const p of [p0, p1]) out += line([p[0] - 0.45 * (u[0] - u[1]), p[1] - 0.45 * (u[1] + u[0])], [p[0] + 0.45 * (u[0] - u[1]), p[1] + 0.45 * (u[1] + u[0])], "#00549f", 0.9);   // ticks
      const mid = [(p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2];
      if (l.tp) { out += line(mid, l.tp, "#9a9a96", 0.45); out += text(X(l.tp[0]) + 2, Y(l.tp[1]), l.name, "start"); }
      else if (l.at === "l") out += text(X(mid[0]) - 3, Y(mid[1]), l.name, "end");
      else if (l.at === "r") out += text(X(mid[0]) + 3, Y(mid[1]), l.name, "start");
      else if (l.at === "a") out += text(X(mid[0]), Y(mid[1]) - 6, l.name, "middle");
      else out += text(X(mid[0]), Y(mid[1]) + 7, l.name, "middle");
    } else {
      out += line(l.to, l.at, "#9a9a96", 0.5) + `<circle cx="${X(l.at[0]).toFixed(1)}" cy="${Y(l.at[1]).toFixed(1)}" r="1.3" fill="#00549f"/>`;
      out += text(X(l.to[0]) + (l.anchor === "end" ? -2 : 2), Y(l.to[1]), l.name, l.anchor);
    }
  }
  return out;
}
function section(r) {
  last = r;
  const sec = r.section, inf = r.geom, tx = r.textile;
  const svg = $("sec"), W = 480, H = 300; svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const all = [...sec.pin, ...sec.socket].flat();
  let ymin = Infinity, ymax = -Infinity; for (const [y] of all) { ymin = Math.min(ymin, y); ymax = Math.max(ymax, y); }
  const lab = $("labels").checked, mL = lab ? 13 : 3, mR = lab ? 15 : 3, mB = lab ? 7 : 3, mT = lab ? 3 : 3;
  const zlo = inf.z_formwork - mB, zhi = inf.z_free + mT, s = Math.min((W - 10) / (ymax - ymin + mL + mR), (H - 10) / (zhi - zlo));
  const yc = (ymin - mL + ymax + mR) / 2;
  const X = y => W / 2 + s * (y - yc), Y = z => H / 2 - s * (z - (zlo + zhi) / 2);
  const path = rings => rings.map(r => "M" + r.map(([y, z]) => `${X(y).toFixed(1)},${Y(z).toFixed(1)}`).join("L") + "Z").join(" ");
  const band = (z0, z1, fill) => `<rect x="${X(ymin - 3)}" y="${Y(z1)}" width="${s * (ymax - ymin + 6)}" height="${s * (z1 - z0)}" fill="${fill}"/>`;
  svg.innerHTML = `<defs><pattern id="hp" patternUnits="userSpaceOnUse" width="5" height="5" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="5" stroke="#ed8c26" stroke-width="1"/></pattern>
    <pattern id="hs" patternUnits="userSpaceOnUse" width="5" height="5" patternTransform="rotate(-45)"><line x1="0" y1="0" x2="0" y2="5" stroke="#4080cc" stroke-width="1"/></pattern></defs>
    ${band(zlo, inf.z_formwork, "#e4e4e0")}${band(inf.z_free, zhi, "#e4e4e0")}${band(-inf.t_x / 2, inf.t_x / 2, "#d6d6d2")}
    <path d="${path(sec.pin)}" fill="url(#hp)" stroke="#0b0b0b" stroke-width="1" fill-rule="evenodd"/>
    <path d="${path(sec.socket)}" fill="url(#hs)" stroke="#0b0b0b" stroke-width="1" fill-rule="evenodd"/>
    <line x1="${X(0)}" y1="${Y(zlo)}" x2="${X(0)}" y2="${Y(zhi)}" stroke="#52514e" stroke-width="0.6" stroke-dasharray="6 2 1 2"/>
    <text x="${X(ymin - 2.5)}" y="${Y(inf.z_formwork) - 3}" font-size="9" fill="#52514e">formwork face</text>
    <text x="${X(ymin - 2.5)}" y="${Y(inf.z_free) + 10}" font-size="9" fill="#52514e">upper formwork</text>`;
  if (tx) {                                                                 // the rovings: weft cut, warp behind
    svg.innerHTML += `<rect x="${X(ymin - 3)}" y="${Y(tx.behind[0] + tx.behind[1])}" width="${s * (ymax - ymin + 6)}" height="${s * tx.behind[1]}" fill="#b9b9b5"/>`
      + tx.cut.map(([y, z, w, h]) => `<rect x="${X(y - w / 2)}" y="${Y(z + h)}" width="${s * w}" height="${s * h}" fill="#2a2a2a"/>`).join("");
  }
  if (lab && r.labels) svg.innerHTML += labels(r.labels, X, Y);
}
// ---- the plan of the module ------------------------------------------------------------------
let lastPlan = null;
function plan(Q) {
  lastPlan = Q;
  const [x0, y0, x1, y1] = Q.box, L = Math.max(x1 - x0, y1 - y0), m = 0.12 * L, sel = $("facet").value;
  const svg = $("plan"); svg.setAttribute("viewBox", `${x0 - m} ${-(y1 + m)} ${x1 - x0 + 2 * m} ${y1 - y0 + 2 * m}`);
  const fs = 0.06 * L, P = poly => poly.map(([x, y]) => `${x.toFixed(2)},${(-y).toFixed(2)}`).join(" ");
  let out = "";
  for (const f of Q.facets) {
    if (f.t === null) continue;                                         // no area on this module
    const on = f.name === sel;
    out += `<polygon class="fct" data-f="${f.name}" points="${P(f.poly)}" fill="${f.colour}" fill-opacity="${on ? 0.95 : 0.55}"
      stroke="${on ? "#00549f" : "#0b0b0b"}" stroke-width="${on ? 0.012 * L : 0.003 * L}" stroke-linejoin="round"/>`;
  }
  for (const [x, y] of Q.spots) out += `<circle cx="${x}" cy="${-y}" r="${Q.w_c / 2}" fill="#fff" fill-opacity="0.85" stroke="#0b0b0b" stroke-width="${0.003 * L}" pointer-events="none"/>`;
  for (const f of Q.facets) {
    if (f.t === null) continue;
    const xs = f.poly.map(p => p[0]), ys = f.poly.map(p => p[1]);
    const narrow = Math.min(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)) < 2.2 * fs;
    const k = narrow ? 0.6 : 1, [cx, cy] = f.c;
    out += `<text x="${cx}" y="${-cy}" text-anchor="middle" dominant-baseline="middle" font-size="${k * fs}" fill="#0b0b0b"
      style="paint-order:stroke;stroke:#fff;stroke-width:${0.25 * k * fs}px;pointer-events:none">${f.name}</text>`;
    if (!narrow) out += `<text x="${cx}" y="${-cy + 0.95 * fs}" text-anchor="middle" dominant-baseline="middle" font-size="${0.7 * fs}" fill="#0b0b0b"
      style="paint-order:stroke;stroke:#fff;stroke-width:${0.2 * fs}px;pointer-events:none">t ${f.t.toFixed(2)}</text>`;
  }
  const a = 0.14 * L, w = 0.004 * L, ox = x0 - 0.07 * L, oy = -(y0 - 0.07 * L), hd = 0.02 * L;   // the axes beside the quarter
  out += `<g stroke="#52514e" stroke-width="${w}" fill="none"><path d="M${ox},${oy} H${ox + a} M${ox + a - hd},${oy - hd / 2} L${ox + a},${oy} L${ox + a - hd},${oy + hd / 2}"/>
    <path d="M${ox},${oy} V${oy - a} M${ox - hd / 2},${oy - a + hd} L${ox},${oy - a} L${ox + hd / 2},${oy - a + hd}"/></g>
    <text x="${ox + a + 0.25 * fs}" y="${oy}" font-size="${0.7 * fs}" fill="#52514e" dominant-baseline="middle">x</text>
    <text x="${ox}" y="${oy - a - 0.35 * fs}" font-size="${0.7 * fs}" fill="#52514e" text-anchor="middle">y</text>`;
  svg.innerHTML = out;
  for (const el of svg.querySelectorAll(".fct")) el.onclick = () => { $("facet").value = el.dataset.f; plan(lastPlan); schedule(); };
}
// ---- the spacers of the module ------------------------------------------------------------
function spacers(S) {
  const f = $("facet").value, dz = f === TOL[0] ? value("dz") : 0, tb = $("set");
  tb.innerHTML = "<tr><th>facets</th><th>dz</th><th>t</th><th>number</th><th>click</th><th>printable</th><th>strain</th></tr>";
  for (const r of S.rows) {
    const tr = document.createElement("tr"); tr.className = "pick" + (r.facets.split(" ").includes(f) && Math.abs(r.dz - dz) < 1e-6 ? " cur" : "");
    tr.innerHTML = `<td>${r.facets}</td><td>${r.dz}</td><td>${r.t.toFixed(2)}</td><td>${r.count === null ? "-" : r.count}</td>`
      + (r.ok ? `<td>${r.click}</td><td>${r.printable ? "yes" : "no"}</td><td>${r.strain.toFixed(2)} %</td>`
              : `<td colspan="3" class="bad">no click fits, upper cone ${r.h_2.toFixed(2)} mm</td>`);
    tr.onclick = () => window.choose(r.facet, r.dz);
    tb.appendChild(tr);
  }
  $("setmsg").innerHTML = (S.without.length ? `<div class="note">no spacer on ${S.without.join(" ")}, the base does not fit the facet</div>` : "")
    + S.messages.map(m => `<div class="warn">${m}</div>`).join("");
}
// ---- update -----------------------------------------------------------------------------
async function update() {
  if (busy) { again = true; return; }
  busy = true; $("status").textContent = "building ...";
  try {
    const r = await api("/spacer", body());
    const msgs = $("msgs"); msgs.innerHTML = "";
    if (r.module_t) for (const o of $("facet").options) { const t = r.module_t[o.value]; o.disabled = t === null; o.textContent = o.value + (t === null ? "" : "  " + t.toFixed(2)); }
    if (r.click) { for (const k of CLK) setValue(k, r.click[k]); $("printable").checked = !!r.click.printable; }
    if (r.set) spacers(r.set);
    if (r.plan) plan(r.plan);
    if (!r.ok) { msgs.innerHTML = r.violations.map(v => `<div class="bad">${v}</div>`).join(""); $("status").textContent = "refused, the view keeps the last valid spacer"; }
    else {
      info = r.geom; setPart("pin", r.pin); setPart("socket", r.socket); setPart("rovings", r.rovings || null); place();
      section(r);
      msgs.innerHTML = r.warnings.map(v => `<div class="warn">${v}</div>`).join("");
      const tbl = $("info"); tbl.innerHTML = "";
      for (const k in r.info) { const v = r.info[k]; const tr = document.createElement("tr"); tr.innerHTML = `<td>${k}</td><td>${typeof v === "number" ? (+v.toFixed(2)).toString() : v}</td>`; tbl.appendChild(tr); }
      $("status").textContent = "spacer of t = " + r.geom.t + " built";
    }
  } catch (e) { $("status").textContent = "request failed: " + e.message; }
  busy = false; if (again) { again = false; update(); }
}
update();
"""

HTML = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Spacers</title>
<meta name="viewport" content="width=device-width, initial-scale=1"><style>__CSS__</style></head><body>
<header><h1>Spacers</h1>
 <button id="stl">STL of the spacer</button><button id="stlset">STL of the spacers of the module</button><span id="status"></span></header>
<main>
 <div id="sliders"></div>
 <div>
  <section class="panel"><h2>spacers of the module</h2><table class="set" id="set"></table><div id="setmsg"></div></section>
  <div class="duo">
   <section class="panel"><h2>facets, plan of the upper-right quarter</h2><svg id="plan" xmlns="http://www.w3.org/2000/svg"></svg></section>
   <section class="panel"><h2>pieces</h2><canvas id="v3"></canvas></section>
  </div>
  <div class="duo">
   <section class="panel"><h2>section through the axis, x = 0</h2><svg id="sec" xmlns="http://www.w3.org/2000/svg"></svg></section>
   <section class="panel"><h2>numbers and checks</h2><div id="msgs"></div><table class="info" id="info"></table></section>
  </div>
 </div>
</main>
<script>__THREE__</script>
<script>__JS__</script>
</body></html>"""


def build_page(server=""):
    three = THREE_JS.read_text(encoding="utf-8") if THREE_JS.exists() else ""
    if not three:
        three = 'document.write(\'<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r160/three.min.js"><\\/script>\')'
    return (HTML.replace("__CSS__", CSS).replace("__THREE__", three)
            .replace("__JS__", JS.replace("__PARAMS__", json.dumps(PARAMS)).replace("__MODULES__", json.dumps(module_presets()))
                     .replace("__STAGES__", json.dumps(list(STAGES[1:]))).replace("__TOL__", json.dumps(list(TOLERANCE_FACETS)))
                     .replace("__SERVER__", json.dumps(server))))


# -------------------------------------------------------------------- server --
def create_app():
    from fastapi import Body, FastAPI
    from fastapi.responses import HTMLResponse, JSONResponse
    app = FastAPI(title="spacer")

    @app.get("/", response_class=HTMLResponse)
    def index():
        return build_page("")

    @app.post("/spacer")
    def spacer(body: dict = Body(...)):
        return JSONResponse(spacer_json(body))

    @app.post("/stl")
    def stl(body: dict = Body(...)):
        return JSONResponse(stl_files(dict(body, **(auto_click(body) if body.get("auto") else {}))))

    @app.post("/stl_set")
    def stl_set(body: dict = Body(...)):
        return JSONResponse(set_stl_files(body, body.get("name") or "module"))

    @app.post("/module_preset")
    def module_preset(body: dict = Body(...)):
        name = save_module(body.get("name") or "module", body)
        return JSONResponse({"name": name, "presets": module_presets()})

    return app


def serve(port=8766, open_browser=True, block=False):
    """The page at http://127.0.0.1:<port>/ (uvicorn in a thread unless block)."""
    import uvicorn
    config = uvicorn.Config(create_app(), host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    url = f"http://127.0.0.1:{port}/"
    if open_browser:
        import webbrowser
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    if block:
        server.run()
        return url
    threading.Thread(target=server.run, daemon=True, name="spacer-page").start()
    return url


_ESM = r"""
export function render({ model, el }) {
  const pending = new Map(); let seq = 0;
  model.on("msg:custom", (msg) => { const p = pending.get(msg.id); if (!p) return; pending.delete(msg.id); p(msg); });
  window.__spacer_comm = (req) => new Promise((resolve) => { const id = ++seq; pending.set(id, resolve); model.send({ id, ...req }); });
  const frame = document.createElement("iframe");
  frame.setAttribute("width", "100%"); frame.setAttribute("height", String(model.get("height"))); frame.setAttribute("title", "spacer");
  frame.style.cssText = "border:1px solid #e6e5e1;border-radius:4px;background:#fcfcfb";
  frame.srcdoc = model.get("page");
  el.appendChild(frame);
}
"""


class SpacerPage:
    """The page as a notebook widget: SpacerPage() in a cell.  Its requests go through the kernel
    into the FastAPI app (Starlette TestClient), no socket, as fesolver.widget.FEPage."""

    def __new__(cls, height=960):
        import warnings
        import anywidget
        import traitlets
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from fastapi.testclient import TestClient

        class _Widget(anywidget.AnyWidget):
            _esm = _ESM
            page = traitlets.Unicode("").tag(sync=True)
            height = traitlets.Int(960).tag(sync=True)

            def __init__(self, **kw):
                super().__init__(**kw)
                self.client = TestClient(create_app())
                self._lock = threading.Lock()
                self.page = build_page("")
                self.on_msg(self._handle)

            def _handle(self, widget, content, buffers):
                rid, method, path, body = content.get("id"), content.get("method", "POST"), content.get("path", "/"), content.get("body")
                try:
                    with self._lock:
                        r = self.client.request(method, path, json=body) if body is not None else self.client.request(method, path)
                    try:
                        data = r.json()
                    except Exception:
                        data = r.text
                    self.send(dict(id=rid, status=r.status_code, statusText=r.reason_phrase, json=data))
                except Exception as e:
                    self.send(dict(id=rid, status=500, statusText=f"{type(e).__name__}: {e}", json=dict(error=str(e))))

        return _Widget(height=height)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="serve the spacer page")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    print("serving", serve(a.port, open_browser=not a.no_browser, block=False))
    serve_block = True
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
