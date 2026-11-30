"""
Module page — the symmetric waterbomb module on an HTML page, the forward workflow of the Grasshopper definition
(GH-Rhino/gh_symmetric.forward) without Rhino: the design, the stage, the bolts, the mapping and the reinforcement on
sliders, the module E or the assembly in a three.js view with the flat state, the centroids C, C' and the midpoints M,
the rovings and the bolts, and buttons that write the folding table (PDF and CSV, folding_drawing.py), the module, its
flat state and the assembly (STL) and the inputs (JSON).  The presets are the JSON files of presets/ (seeded with
WB2.0 and WB1.0), and the page adds the current inputs as a new one.  The DoE of the page is a full factorial over
levels of the stage, a, b, gamma, c, e_x, e_y, h (and n_x, n_y for the assembly), by default the campaign of the
WCSMO-17 paper (wcsmo_doe); its button writes every valid module (or assembly) of the DoE with its warp and weft
rovings as STL, one folder a module (doe_export).

    python -m waterbomb.symmetric.module_page       serves http://127.0.0.1:8767/ and opens the browser
    ModulePage()                                    the page as a notebook widget, the requests go through the kernel

As the clip page of 06_Manufacturing, the page sends its requests over HTTP to the FastAPI app of create_app, or
through the bridge window.parent.__module_comm of the widget into the same app.  Files go to
outputs/module_page/<name>/, the valid modules of the DoE to outputs/DoE_modules/<name>/<point>/ (the
assemblies to outputs/DoE_assemblies/).
"""
from __future__ import annotations

import ast
import base64
import contextlib
import csv
import itertools
import json
import math
import re
import shutil
import struct
import sys
import threading
import warnings
from collections import OrderedDict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FOLDER = HERE.parents[1]                                   # 01_Symmetric_Waterbomb
PHD = FOLDER.parent
THREE_JS = HERE / "vendor" / "three.min.js"
OUT = FOLDER / "outputs" / "module_page"
PRESETS_DIR = FOLDER / "presets"                           # one JSON file per preset of the page
STAGES = ("TM", "TMS", "TMSB", "TMSE", "TMSEB")
BELOW = {"TMSEB": "TMSE", "TMSE": "TMS", "TMSB": "TMS", "TMS": "TM"}   # the stage shown when one is refused
DRILLED = ("TMSB", "TMSEB")                                # the stages with the bolt openings (TMSB: the slit module, WB1.0)
N_SEG = 32                                                 # sides of an opening
GAMMA_FLAT = math.pi / 2

#: sliders: name, label, min, max, step, group
PARAMS = [
    ("a", "a [mm]", 50, 600, 0.1, "module"), ("b", "b [mm]", 100, 700, 0.1, "module"), ("c", "c [mm]", 30, 400, 0.01, "module"),
    ("gamma", "γ [rad]", 0.3, 1.3, 0.0001, "module"), ("e_x", "e_x [mm]", 0, 150, 0.1, "module"),
    ("e_y", "e_y [mm]", 0, 150, 0.1, "module"), ("h", "h [mm]", 5, 40, 0.1, "module"),
    ("n_x", "n_x", 1, 8, 1, "assembly"), ("n_y", "n_y", 1, 8, 1, "assembly"),
    ("d_b", "d_b [mm]", 4, 30, 0.5, "bolts"), ("d_head", "d_head [mm]", 6, 90, 0.5, "bolts"), ("e_b", "e_b [mm]", 5, 80, 0.1, "bolts"), ("d1", "d_1 [mm]", -80, 150, 0.1, "bolts"),
    ("d2", "d_2 [mm]", -80, 150, 0.1, "bolts"),
    ("gamma_map", "γ' [rad]", 0.2, 1.5708, 0.0001, "mapping"),
    ("l_x", "l_warp [mm]", 5, 40, 0.1, "reinforcement"), ("l_y", "l_weft [mm]", 5, 40, 0.1, "reinforcement"),
    ("c_reinf", "c_reinf [mm]", 0, 10, 0.1, "reinforcement"), ("z_m", "z_m [mm]", 0.5, 40, 0.1, "reinforcement"),
]
#: switches and texts of the page with their start values
SWITCHES = dict(stage="TMSEB", scope="module", flat_rule=False, mapping=False, flat=True, centroids=True,
                rovings=False, bolts=False, bolt_config="", bolt="", name="WB2.0")
#: factors of the DoE: name, label, scope (n_x and n_y vary only the assembly)
DOE_FACTORS = [("stage", "stage", "module"), ("a", "a [mm]", "module"), ("b", "b [mm]", "module"), ("gamma", "γ [rad]", "module"),
               ("c", "c [mm]", "module"), ("e_x", "e_x [mm]", "module"), ("e_y", "e_y [mm]", "module"), ("h", "h [mm]", "module"),
               ("n_x", "n_x", "assembly"), ("n_y", "n_y", "assembly")]
DOE_METHODS = ("full factorial",)
DOE_MAX = 5000                                             # points of one DoE
DOE_ROOT = FOLDER / "outputs"                              # DoE_modules/, DoE_assemblies/
MDO_CONTROL = PHD / "12_MDO" / "scripts" / "0000_MAIN_CONTROL.py"
#: the ATENA campaign of 12_MDO (DATA/README.md): input decks FLAT_MODULE_run_<run>_a.._b.._c.._ex.._ey.._sx.._sy.._g.._t..
#: _cov.._nl...txt and their monitors FLAT_MODULE_<run>.csv; one run per geometry, runs 000 to 079 (duplicates_removed.csv)
CAMPAIGN = PHD / "12_MDO" / "input" / "FLAT_MODULE_runs"
#: the campaign of the WCSMO-17 paper when 12_MDO is missing (DOE_LEVELS and FIXED_PARAMETERS of MDO_CONTROL)
WCSMO_CAMPAIGN = (dict(a=[150, 200, 300, 400, 500, 600], b=[200, 300, 400, 500, 600], g=[0.5, 0.6, 0.7]),
                  dict(ex=40.0, ey=20.0, t=15.0))
#: cross-sections of the rovings [mm2], the STL draws each roving segment as a closed prism of ROVING_SIDES sides with
#: this area: warp (bars x = x_i along y, the span direction) and weft (along x), the textile of the FE campaign of
#: the WCSMO-17 paper (its Table 2, 04_Materials/WB1.0/material.yaml)
ROVING_AREA = dict(warp=1.85, weft=0.67)
ROVING_SIDES = 6


# ----------------------------------------------------------------- inputs --
def _keys():
    """The inputs a preset holds: the sliders, the switches and the texts."""
    return [n for n, *_ in PARAMS] + list(SWITCHES)


def _safe(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name or "").strip()).strip("_.") or "preset"


#: WB1.0: the module read off WB1.0/WB1.0.stp (WB1.0/wb10_parameters.json), 2 x 2 slit modules with their bolt openings
#: (TMSB, M10 in 12.3 mm openings). The two bolts of a quarter sit on the top trapezoid (facet 3, from node 4) at the
#: measured holes A and B (to 0.02 mm); their partners on the lateral quad follow from the package's neighbour, which
#: has no 8 mm pads, so they lie about 36 mm from the measured C and D of the padded WB1.0.
WB10 = dict(a=250.0, b=403.75, c=161.25, gamma=0.583, e_x=71.5, e_y=0.0, h=15.0, n_x=2, n_y=2, stage="TMSB",
            d_b=12.3, d_head=30.0, e_b=34.0, d1=0.62, d2=95.75, gamma_map=0.583, l_x=12.7, l_y=12.7, c_reinf=1.0, z_m=7.5,
            bolt_config="[[4, 3, 1, 34.0, 0.62, 95.75], [4, 3, 1, 34.0, 69.592, 376.087]]", bolt="M10", name="WB1.0")


def seeds():
    """The presets the folder starts with: WB2.0 (WB2.0/wb20_parameters.json, its bolt layout per bolt, 2 x 3 modules)
    and WB1.0 (WB10)."""
    res = OrderedDict()
    try:
        B = json.loads((FOLDER / "WB2.0" / "wb20_parameters.json").read_text())
        m, b, n = B["module"], B["bolt"], B["assembly"]
        cfg = b.get("bolt_config") or []
        res["WB2.0"] = dict({k: m[k] for k in ("a", "b", "c", "gamma", "e_x", "e_y", "h")}, n_x=n["n_x"], n_y=n["n_y"],
                            d_b=b["d_b"], d_head=b.get("d_head", head_diameter(b["d_b"])), e_b=b["e_b"], d1=b.get("d1", cfg[0][4] if cfg else 0.0),
                            d2=b.get("d2", cfg[0][5] if cfg else 0.0), bolt_config=json.dumps(cfg) if cfg else "",
                            bolt=b.get("size", ""), gamma_map=m["gamma"], l_x=12.7, l_y=12.7, c_reinf=1.0, z_m=7.5,
                            name="WB2.0")
    except (OSError, KeyError, ValueError):
        pass
    res["WB1.0"] = dict(WB10)
    return res


def seed_presets(folder=None):
    """Write the seeds that the folder lacks (a file of the same name is never overwritten); returns the folder."""
    folder = Path(folder or PRESETS_DIR)
    folder.mkdir(parents=True, exist_ok=True)
    for name, values in seeds().items():
        path = folder / ("%s.json" % _safe(name))
        if not path.exists():
            path.write_text(json.dumps({k: dict(SWITCHES, **values).get(k) for k in _keys()}, indent=1,
                                       ensure_ascii=False) + "\n")
    return folder


def presets(folder=None):
    """{name: inputs} of the JSON files of the presets folder, WB2.0 and WB1.0 first; the folder is seeded when it
    holds none."""
    folder = Path(folder or PRESETS_DIR)
    if not folder.is_dir() or not any(folder.glob("*.json")):
        seed_presets(folder)
    res = OrderedDict()
    for path in sorted(folder.glob("*.json"), key=lambda f: ({"WB2.0": 0, "WB1.0": 1}.get(f.stem, 2), f.stem.lower())):
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        res[path.stem] = {k: data[k] for k in _keys() if k in data}
    return res


def save_preset(name, values, folder=None):
    """Write the inputs values as the preset name (presets/<name>.json, replaced when it exists); returns the path."""
    folder = Path(folder or PRESETS_DIR)
    folder.mkdir(parents=True, exist_ok=True)
    name = _safe(name)
    p = inputs(values)
    keep = {k: p.get(k) for k in _keys()}
    keep["name"] = name
    path = folder / ("%s.json" % name)
    path.write_text(json.dumps(keep, indent=1, ensure_ascii=False) + "\n")
    return path


#: outer diameter of the large washer under the head and the nut, ISO 7093-1 [mm] (as fesolver.material.WASHER; user,
#: 19 Nov 2026: "the head diameter as an input parameter ... consider the diameter of the M10 as 30 mm as default")
WASHER = {5.0: 15.0, 6.0: 18.0, 8.0: 24.0, 10.0: 30.0, 12.0: 37.0, 14.0: 44.0, 16.0: 50.0, 20.0: 60.0, 24.0: 72.0}


def head_diameter(d_b):
    """The default head (washer) diameter of a bolt d_b: ISO 7093-1 large washer (M10: 30 mm), 3 d_b between the sizes."""
    return WASHER.get(round(float(d_b), 3), 3.0 * float(d_b))


def defaults():
    first = next(iter(presets().values()), {})
    return dict(SWITCHES, **first)


def _bolt_config(text):
    """Bolt layout per bolt from JSON text, None when empty (as gh_symmetric._bolt_config)."""
    if text is None or not str(text).strip():
        return None
    value = json.loads(text) if isinstance(text, str) else text
    res = []
    for e in value:
        e = list(e)
        if len(e) not in (3, 6):
            raise ValueError("each bolt takes 3 or 6 numbers, not %d" % len(e))
        res.append([int(v) for v in e[:3]] + [None if v is None else float(v) for v in e[3:]])
    return res


def inputs(body=None):
    """The page inputs completed by the defaults, numbers as floats (n_x, n_y as ints), c by the flat rule when
    flat_rule."""
    p = defaults()
    p.update({k: v for k, v in (body or {}).items() if v is not None})
    if p.get("d_head") is None:                                  # a preset saved before d_head: the washer of its bolt
        p["d_head"] = head_diameter(p["d_b"])
    for name, *_ in PARAMS:
        p[name] = float(p[name])
    p["n_x"], p["n_y"] = int(round(p["n_x"])), int(round(p["n_y"]))
    if p.get("flat_rule"):
        g = p["gamma"]
        p["c"] = p["a"] * (1.0 - math.sin(g)) / math.cos(g) ** 2
    p["stage"] = p["stage"] if p.get("stage") in STAGES else "TMSEB"
    return p


# ------------------------------------------------------------------ model --
_CACHE = OrderedDict()


def _packages():
    # the finders live in stage 02 of the public repository (1_geometry/02_assembly_design/scripts), in scripts/ of the PhD folder
    for path in (FOLDER, FOLDER / "scripts", FOLDER.parent / "02_assembly_design" / "scripts"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    from waterbomb import WaterbombModule
    import assembly_finder
    return WaterbombModule, assembly_finder


def model(p):
    """The module of the inputs and its cache of pieces, placements and meshes (as gh_symmetric._model): the bolt
    constraints are reported, not enforced, so that an invalid layout can be seen."""
    cfg = _bolt_config(p.get("bolt_config"))
    key = (tuple(round(p[k], 6) for k in ("a", "b", "c", "gamma", "e_x", "e_y", "h", "d_b", "d_head", "e_b", "d1", "d2", "l_x",
                                            "l_y", "c_reinf", "z_m")), json.dumps(cfg))
    if key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key]
    WaterbombModule, _ = _packages()
    z_m = p["z_m"] if 0.0 < p["z_m"] <= p["h"] else p["h"] / 2.0
    wb = WaterbombModule(a=p["a"], b=p["b"], c=p["c"], e_x=p["e_x"], e_y=p["e_y"], gamma=p["gamma"], h=p["h"],
                         d_b=p["d_b"], d_head=max(p["d_head"], 1.01 * p["d_b"]), e_b=p["e_b"], d1=p["d1"], d2=p["d2"], bolt_config=cfg, l_x=p["l_x"],
                         l_y=p["l_y"], c_reinf=p["c_reinf"], layers=[z_m])
    wb.check_bolts_package = wb.check_bolts
    wb.check_bolts = lambda *a, **k: None
    m = {"wb": wb, "geo": {}}
    _CACHE[key] = m
    while len(_CACHE) > 6:
        _CACHE.popitem(last=False)
    return m


def _cached(m, name, build):
    if name not in m["geo"]:
        m["geo"][name] = build()
    return m["geo"][name]


def _piece(wb, stage, kind):
    """(X, faces, tris, skipped) of one piece type of the stage, the openings of TMSB / TMSEB in its connectivity."""
    from .holes import drill, hole_axes, planar_faces, triangles
    X, I = wb.catalogue_surfaces(stage, kind)
    skipped = []
    if stage in DRILLED:
        X, faces, walls, _, skipped = drill(X, I, hole_axes(wb, kind, stage), wb.d_b / 2.0, n_seg=N_SEG, skip=True)
    else:
        X = np.asarray(X, float)
        faces, walls = planar_faces(X, I), []
    X, tris = triangles(X, faces, walls)
    return np.asarray(X, float), faces, np.asarray(tris, int), skipped


def violations(m, stage):
    """Every constraint the module breaks, one line per point (user, 19 Nov 2026: "more like a list with the points that are not
    valid"): the slit (one line per lambda off its edge), then for TMSEB every bolt that cannot be placed and every check of the
    others; on a copy of the module, so the cached one keeps its state."""
    import copy
    wb, out = copy.deepcopy(m["wb"]), []
    if hasattr(wb, "check_bolts_package"):                    # the page builds with the bolt check off (model): here it is on
        wb.check_bolts = wb.check_bolts_package
    try:
        if stage != "TM" and getattr(wb, "X_slit_points", None) is not None:
            wb.check_slit(collect=out)
        if not out and stage == "TMSEB" and getattr(wb, "X_ur_TMSE", None) is not None and hasattr(wb, "thick_module_slits_extended_bolts"):
            wb.thick_module_slits_extended_bolts(collect=out)
    except Exception as e:                                    # a check that cannot go on: its message
        out.append(str(e))
    return out


def pieces(m, stage, kinds=("E",)):
    """{kind: piece} of the highest stage up to stage that builds, the stage built and the messages."""
    msgs, shown = [], stage
    while True:
        try:
            if ("failed", shown) in m["geo"]:               # a stage that failed once fails again: its half-built state stays on the module
                raise ValueError(m["geo"][("failed", shown)])
            res = {k: _cached(m, ("piece", shown, k), lambda k=k: _piece(m["wb"], shown, k)) for k in kinds}
            break
        except Exception as e:                          # the package refuses the stage (the slit of TMS, ...)
            m["geo"][("failed", shown)] = str(e)
            if shown == "TM":
                raise
            failed = str(e)
            shown = BELOW[shown]
            msgs = ["%s not valid, %s shown: %s" % (stage, shown, failed)]
    for k, (_, _, _, skipped) in res.items():
        if skipped:
            msgs.append("%s: %d openings left out, %s" % (k, len(skipped), skipped[0]))
    if shown == "TMSEB" and hasattr(m["wb"], "check_bolts_package"):
        try:
            m["wb"].check_bolts_package()
        except ValueError as e:
            msgs.append("bolt constraint violated, TMSEB shown anyway: %s" % e)
    return res, shown, msgs


def assembly(m, n_x, n_y):
    """(instructions, placements) of the n_x x n_y rectangle, the placements of TM (the same for every stage)."""
    def build():
        _, af = _packages()
        instructions, _ = af.rectangle_instructions(n_x, n_y)
        return instructions, m["wb"].assemble_instructions("TM", instructions, 1e-6)
    return _cached(m, ("assembly", n_x, n_y), build)


# ----------------------------------------------------------------- scene --
def _b64(a, dtype):
    return base64.b64encode(np.ascontiguousarray(a, dtype=dtype).tobytes()).decode("ascii")


def _mesh(name, X, tris, color, opacity=1.0, instances=None, edges=True):
    return dict(name=name, pos=_b64(X, np.float32), idx=_b64(tris, np.uint32), color=color, opacity=opacity,
                edges=edges, instances=instances)


def _matrix(A, t):
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = np.asarray(A, float), np.asarray(t, float)
    return [float(v) for v in M.T.ravel()]                 # column-major, as THREE.Matrix4.fromArray


def _cylinders(segments, n=16):
    """One mesh of cylinders [(p0, p1, r)]."""
    X, T = [], []
    for p0, p1, r in segments:
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        d = p1 - p0
        L = np.linalg.norm(d)
        if L < 1e-9:
            continue
        d /= L
        u = np.cross(d, [0.0, 0.0, 1.0] if abs(d[2]) < 0.9 else [1.0, 0.0, 0.0])
        u /= np.linalg.norm(u)
        v = np.cross(d, u)
        k0 = len(X)
        for k in range(n):
            a = 2 * math.pi * k / n
            q = r * (math.cos(a) * u + math.sin(a) * v)
            X += [p0 + q, p1 + q]
        X += [p0, p1]
        c0, c1 = k0 + 2 * n, k0 + 2 * n + 1
        for k in range(n):
            i, j = k0 + 2 * k, k0 + 2 * ((k + 1) % n)
            T += [[i, j, i + 1], [i + 1, j, j + 1], [c0, j, i], [c1, i + 1, j + 1]]
    return np.asarray(X, float).reshape(-1, 3), np.asarray(T, int).reshape(-1, 3)


def _segments(R, maps=None):
    """Positions of the roving segments of catalogue_reinforcement, refolded by maps = (wb, gamma) when given."""
    from .refold import refold
    out = {"warp": [], "weft": []}
    for layer in R.values():
        for d in ("warp", "weft"):
            X, I = layer[d]
            X = np.asarray(X, float).reshape(-1, 3)
            if not len(X):
                continue
            if maps is not None:
                X = refold(maps[0], X, maps[1])
            out[d].append(X[np.asarray(I, int).reshape(-1, 2)].reshape(-1, 3))
    return {d: np.vstack(v) if v else np.zeros((0, 3)) for d, v in out.items()}


def solve(body=None):
    """The scene of the inputs: meshes (with instances for the assembly), lines, points, the box, and the design and
    checks texts."""
    from .refold import refold
    from . import folding_table as ft
    p = inputs(body)
    try:
        m = model(p)
    except (ValueError, ZeroDivisionError) as e:
        return dict(meshes=[], lines=[], points=[], box=None, design="", checks="no module: %s" % e, invalid=dict(stage="module", items=[str(e)]))
    wb = m["wb"]
    stage = p["stage"]
    meshes, lines, points = [], [], []
    try:
        if p["scope"] == "assembly":
            instructions, placed = assembly(m, p["n_x"], p["n_y"])
            kinds = [k for k in ("E", "V_l", "V_r", "H_l", "H_u", "Q_ll", "Q_lr", "Q_ul", "Q_ur")
                     if any(pl["type"] == k for pl in placed)]
            got, shown, msgs = pieces(m, stage, kinds)
            see = 0.35 if p.get("rovings") and shown != "TM" else 1.0          # the rovings shown: the concrete translucent, so they can be seen (user, 19 Nov 2026)
            for k in kinds:
                X, _, tris, _ = got[k]
                meshes.append(_mesh(k, X, tris, "#b9b4ab" if k == "E" else "#d8d4cc", opacity=see,
                                    instances=[_matrix(*pl["transform"]) for pl in placed if pl["type"] == k]))
            if p.get("rovings") and shown != "TM":                    # the rovings of every placed piece, in its place
                W = {"warp": [], "weft": []}
                for pl in placed:
                    A, t = (np.asarray(v, float) for v in pl["transform"])
                    S = _rovings(m, shown, pl["type"])
                    for d in W:
                        if len(S[d]):
                            W[d].append(np.asarray(S[d], float).reshape(-1, 3) @ A.T + t)
                lines += [dict(name=d, pos=_b64(np.vstack(W[d]) if W[d] else np.zeros((0, 3)), np.float32), color=c)
                          for d, c in (("warp", "#d97a00"), ("weft", "#1f8a4c"))]
            elif p.get("rovings"):
                msgs.append("TM has no reinforcement, it starts with TMS")
            if p.get("bolts") and shown in DRILLED:
                bolts = _cached(m, ("bolts", shown, p["n_x"], p["n_y"]),
                                lambda: wb.assembly_bolts(instructions=instructions, assembled=placed, kind=shown))
                segs = []
                for b in bolts:
                    ax = b["axis"]
                    segs += [(ax["cap_a"], ax["exit_ref"], b["r_head"]), (ax["exit_ref"], ax["exit_new"], b["r_shaft"]),
                             (ax["exit_new"], ax["cap_b"], b["r_head"])]
                X, T = _cylinders(segs)
                meshes.append(_mesh("bolts", X, T, "#3a3a3a", edges=False))
            elif p.get("bolts"):
                msgs.append("bolts only with TMSB or TMSEB")
            n_pieces = len(placed)
        else:
            got, shown, msgs = pieces(m, stage)
            X, faces, tris, _ = got["E"]
            gamma_shown = p["gamma_map"] if p.get("mapping") else p["gamma"]
            Y = X if abs(gamma_shown - p["gamma"]) < 1e-9 else refold(wb, X, gamma_shown)
            meshes.append(_mesh("module", Y, tris, "#d98f98", opacity=0.35 if p.get("rovings") and shown != "TM" else 1.0))   # translucent with the rovings
            if p.get("flat"):
                F = _cached(m, ("flat", shown), lambda: refold(wb, X, GAMMA_FLAT))
                meshes.append(_mesh("flat", F, tris, "#4f86c0", opacity=0.45))
            if p.get("centroids"):
                table = _cached(m, ("table", shown, round(gamma_shown, 8)),
                                lambda: ft.folding_table(wb, shown, gamma_shown, piece=(X, faces)))
                C = [r for r in table["rows"] if r["kind"] == "centroid"]
                points += [dict(name="C", pos=_b64([[r["x_flat"], r["y_flat"], 0.0] for r in C], np.float32),
                                color="#00549f"),
                           dict(name="C'", pos=_b64([[r["x_folded"], r["y_folded"], r["z_folded"]] for r in C], np.float32),
                                color="#cc071e"),
                           dict(name="M", pos=_b64([[r["x_mid"], r["y_mid"], 0.0] for r in C], np.float32),
                                color="#111111")]
                paths, plan, drop = [], [], []
                for r in C:                                   # the path while folding, C to the projection, C' down
                    P = r.get("path") or []
                    paths += [v for i in range(len(P) - 1) for v in (P[i], P[i + 1])]
                    plan += [[r["x_flat"], r["y_flat"], 0.0], [r["x_folded"], r["y_folded"], 0.0]]
                    drop += [[r["x_folded"], r["y_folded"], r["z_folded"]], [r["x_folded"], r["y_folded"], 0.0]]
                lines += [dict(name="centroid paths", pos=_b64(paths, np.float32), color="#111111"),
                          dict(name="C to the projection", pos=_b64(plan, np.float32), color="#8a8a8a"),
                          dict(name="C' to the table", pos=_b64(drop, np.float32), color="#cc071e")]
                points.append(dict(name="projection", pos=_b64([[r["x_folded"], r["y_folded"], 0.0] for r in C],
                                                               np.float32), color="#f08a96"))
            if p.get("rovings") and shown != "TM":
                R = _cached(m, ("rovings", shown), lambda: wb.catalogue_reinforcement(shown, "E", "folded"))
                S = _segments(R, None if abs(gamma_shown - p["gamma"]) < 1e-9 else (wb, gamma_shown))
                lines += [dict(name="warp", pos=_b64(S["warp"], np.float32), color="#d97a00"),
                          dict(name="weft", pos=_b64(S["weft"], np.float32), color="#1f8a4c")]
            elif p.get("rovings"):
                msgs.append("TM has no reinforcement, it starts with TMS")
            n_pieces = 1
    except Exception as e:
        return dict(meshes=[], lines=[], points=[], box=None, design=_design(p, wb, stage, None, 0),
                    checks="not built: %s" % e, invalid=dict(stage=stage, items=violations(m, stage) or [str(e)]))
    bad = [re.sub(r", \w+ shown(:| anyway:)", ":", q) for q in msgs if " not valid, " in q or q.startswith("bolt constraint violated") or "openings left out" in q]
    if bad:                                                   # a module that breaks a constraint is not shown (user, 19 Nov 2026): the view stays empty
        items = violations(m, stage) or [q.split(": ", 1)[-1] for q in bad]
        return dict(meshes=[], lines=[], points=[], box=None, design=_design(p, wb, stage, None, 0),
                    checks="not valid:\n" + "\n".join(items), invalid=dict(stage=stage, items=items))
    if p["scope"] == "assembly":                              # the extent of the placed pieces
        P = np.vstack([got[pl["type"]][0][::5] @ np.asarray(pl["transform"][0], float).T
                       + np.asarray(pl["transform"][1], float) for pl in placed])
    else:
        P = np.vstack([np.frombuffer(base64.b64decode(ms["pos"]), np.float32).reshape(-1, 3) for ms in meshes])
    box = [float(v) for v in np.r_[P.min(axis=0), P.max(axis=0)]]
    flat_c = p["a"] * (1.0 - math.sin(p["gamma"])) / math.cos(p["gamma"]) ** 2
    checks = ["c equals the flat rule, flat assembly" if abs(p["c"] - flat_c) < 1e-5 else
              "c differs from the flat rule by %.2f mm, curved assembly" % (p["c"] - flat_c)] + msgs
    return dict(meshes=meshes, lines=lines, points=points, box=box, design=_design(p, wb, shown, got, n_pieces),
                checks="\n".join(checks))


def _design(p, wb, stage, got, n_pieces):
    """The design text, as the design panel of the Grasshopper component."""
    from .holes import volume
    flat_c = p["a"] * (1.0 - math.sin(p["gamma"])) / math.cos(p["gamma"]) ** 2
    lines = ["stage           %s" % stage,
             "a, b            %.2f, %.2f mm" % (p["a"], p["b"]),
             "c               %.2f mm (flat rule %.2f mm)" % (p["c"], flat_c),
             "gamma           %.4f rad (%.2f deg)" % (p["gamma"], math.degrees(p["gamma"])),
             "theta           %.4f rad" % float(getattr(wb, "theta", 0.0)),
             "e_x, e_y, h     %.2f, %.2f, %.2f mm" % (p["e_x"], p["e_y"], p["h"])]
    if p["scope"] == "assembly":
        lines.append("n_x x n_y       %d x %d, %d pieces" % (p["n_x"], p["n_y"], n_pieces))
    if got and "E" in got:
        X, _, tris, _ = got["E"]
        lines.append("module E        %.0f cm3" % (volume(X, tris) / 1e3))
    cfg = _bolt_config(p.get("bolt_config"))
    if cfg and any(len(e) == 6 for e in cfg):
        lines.append("bolts           %sd_b %.1f, d_head %.1f, per bolt e_b / d_1 / d_2 %s" % (
            p["bolt"] + ", " if p.get("bolt") else "", p["d_b"], p["d_head"],
            ", ".join("%g / %g / %g" % tuple(e[3:6]) for e in cfg if len(e) == 6)))
    else:
        lines.append("bolts           %sd_b %.1f, d_head %.1f, e_b %.1f, d_1 %.1f, d_2 %.1f" % (
            p["bolt"] + ", " if p.get("bolt") else "", p["d_b"], p["d_head"], p["e_b"], p["d1"], p["d2"]))
    try:
        from assembly_finder import facet_thickness
        lines += ["t_%-4s          %.2f mm" % (k, v) for k, v in facet_thickness(p["a"], p["b"], p["gamma"], p["h"]).items()]
    except Exception:
        pass
    return "\n".join(lines)


# ----------------------------------------------------------------- export --
def write_stl(path, X, tris, name="waterbomb"):
    """Binary STL of the triangles."""
    X = np.asarray(X, np.float32)
    V = X[np.asarray(tris, np.int64)]
    n = np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    data = np.zeros(len(V), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    data["n"], data["v"] = n, V
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(name.encode("ascii", "replace")[:80].ljust(80, b" "))
        fh.write(struct.pack("<I", len(V)))
        fh.write(data.tobytes())
    return path


def export(body=None):
    """Write the files of the button what (drawings, stl, inputs or all) to outputs/module_page/<name>/ and return
    their paths."""
    from . import folding_drawing as fd, folding_table as ft
    from .refold import refold
    body = dict(body or {})
    what = body.pop("what", "all")
    p = inputs(body)
    name = _safe(p.get("name") or "module")
    folder = OUT / name
    m = model(p)
    wb = m["wb"]
    got, shown, msgs = pieces(m, p["stage"])
    X, faces, tris, _ = got["E"]
    files = []
    if what in ("drawings", "all"):
        table = ft.folding_table(wb, shown, p["gamma_map"] if p.get("mapping") else None, piece=(X, faces),
                                 bolt=p.get("bolt") or None)
        files += [fd.write_drawing(table, str(folder / "folding_table.pdf")),
                  fd.write_csv(table, str(folder / "folding_table.csv"))]
    if what in ("stl", "all"):
        files.append(str(write_stl(folder / ("module_E_%s.stl" % shown), X, tris, "module E %s" % shown)))
        files.append(str(write_stl(folder / ("module_E_%s_flat.stl" % shown), refold(wb, X, GAMMA_FLAT), tris,
                                   "module E %s flat" % shown)))
        _, placed = assembly(m, p["n_x"], p["n_y"])
        allp, _, _ = pieces(m, shown, sorted({pl["type"] for pl in placed}))
        XS, TS = _assembled(placed, {k: (v[0], v[2]) for k, v in allp.items()})
        files.append(str(write_stl(folder / ("assembly_%dx%d_%s.stl" % (p["n_x"], p["n_y"], shown)), XS, TS,
                                   "assembly %s" % shown)))
    if what in ("inputs", "all"):
        path = folder / "inputs.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        keep = {k: p[k] for k in [n for n, *_ in PARAMS] + list(SWITCHES)}
        path.write_text(json.dumps(keep, indent=1, ensure_ascii=False) + "\n")
        files.append(str(path))
    return dict(folder=str(folder), files=[str(f) for f in files], stage=shown, checks="\n".join(msgs))


def _assembled(placed, meshes):
    """(X, tris) of the placed pieces, meshes = {kind: (X, tris)} in the frame of the piece."""
    XS, TS, n0 = [], [], 0
    for pl in placed:
        Xk, Tk = meshes[pl["type"]]
        A, t = (np.asarray(v, float) for v in pl["transform"])
        XS.append(np.asarray(Xk, float) @ A.T + t)
        TS.append(np.asarray(Tk, int) + n0)
        n0 += len(Xk)
    return (np.vstack(XS), np.vstack(TS)) if XS else (np.zeros((0, 3)), np.zeros((0, 3), int))


def tubes(S, area, n=ROVING_SIDES):
    """(X, tris) of closed prisms of n sides around the segments S (pairs of points, 2k x 3), each of cross-section
    area (a regular n-gon), the faces turned outwards."""
    S = np.asarray(S, float).reshape(-1, 2, 3)
    d = S[:, 1] - S[:, 0]
    L = np.linalg.norm(d, axis=1)
    S, d = S[L > 1e-9], d[L > 1e-9] / L[L > 1e-9, None]
    if not len(S):
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    u = np.cross(d, np.where(np.abs(d[:, 2:3]) < 0.9, [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]]))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = np.cross(d, u)                                     # (u, v, d) right-handed
    R = math.sqrt(2.0 * area / (n * math.sin(2.0 * math.pi / n)))
    w = 2.0 * math.pi * np.arange(n) / n
    ring = R * (np.cos(w)[None, :, None] * u[:, None] + np.sin(w)[None, :, None] * v[:, None])
    X = np.concatenate([S[:, :1] + ring, S[:, 1:] + ring], axis=1)
    k, k1, f = np.arange(n), (np.arange(n) + 1) % n, np.arange(1, n - 1)
    local = np.vstack([np.c_[k, k1, n + k], np.c_[n + k, k1, n + k1],                       # sides
                       np.c_[np.zeros(n - 2, int), f + 1, f], np.c_[np.full(n - 2, n), n + f, n + f + 1]])   # caps
    return X.reshape(-1, 3), (local[None] + 2 * n * np.arange(len(S))[:, None, None]).reshape(-1, 3)


# -------------------------------------------------------------------- DoE --
def wcsmo_doe():
    """The DoE of the WCSMO-17 paper (CP_WCSMO2027_Surrogate_MDO, Table 1): full factorial over a, b and gamma at the
    levels of 12_MDO (DOE_LEVELS of MDO_CONTROL), c by the flat rule, e_x, e_y and h at FIXED_PARAMETERS, the module
    TMSE; 90 points, 80 of them modules."""
    levels, fixed = WCSMO_CAMPAIGN
    try:
        found = {t.id: ast.literal_eval(node.value) for node in ast.parse(MDO_CONTROL.read_text()).body
                 if isinstance(node, ast.Assign) for t in node.targets
                 if isinstance(t, ast.Name) and t.id in ("DOE_LEVELS", "FIXED_PARAMETERS")}
        levels, fixed = found.get("DOE_LEVELS", levels), found.get("FIXED_PARAMETERS", fixed)
    except (OSError, SyntaxError, ValueError):
        pass
    text = lambda v: ", ".join("%g" % x for x in v)
    return dict(method="full factorial", name="WCSMO2027", recalculate=False,
                levels=dict(stage="TMSE", a=text(levels["a"]), b=text(levels["b"]), gamma=text(levels["g"]), c="flat",
                            e_x=text([fixed["ex"]]), e_y=text([fixed["ey"]]), h=text([fixed["t"]]), n_x="", n_y=""))


def doe_levels(name, text):
    """The levels of the factor name in text: values split by commas or blanks, lo:hi:step a range with hi, flat (for
    c) the flat rule, the stages by name; an empty text has none (the factor keeps the value of the page)."""
    out = []
    for tok in re.split(r"[,;\s]+", str(text or "").strip()):
        if not tok:
            continue
        if name == "stage":
            if tok.upper() not in STAGES:
                raise ValueError("stage %s is none of %s" % (tok, ", ".join(STAGES)))
            out.append(tok.upper())
        elif name == "c" and tok.lower() == "flat":
            out.append("flat")
        elif ":" in tok:
            try:
                lo, hi, step = (float(v) for v in tok.split(":"))
            except ValueError:
                raise ValueError("%s: %s is not lo:hi:step" % (name, tok)) from None
            if step <= 0 or hi < lo:
                raise ValueError("%s: %s needs lo <= hi and step > 0" % (name, tok))
            out += [round(float(v), 9) for v in np.arange(lo, hi + step * 1e-6, step)]
        else:
            try:
                out.append(float(tok))
            except ValueError:
                raise ValueError("%s: %s is not a number" % (name, tok)) from None
    if name in ("n_x", "n_y"):
        out = [int(round(v)) for v in out]
        if any(v < 1 for v in out):
            raise ValueError("%s takes 1 or more modules" % name)
    return list(dict.fromkeys(out))


def _tag(name, value):
    short = dict(gamma="g", e_x="ex", e_y="ey", n_x="nx", n_y="ny").get(name, name)
    return str(value) if name == "stage" else "%s%s" % (short, value if value == "flat" else "%g" % value)


def doe_points(doe=None, scope="module"):
    """[(id, stem, values)] of the DoE (wcsmo_doe when None): the full factorial of the factors with levels, n_x and
    n_y only for the assembly; values holds the factors of the point (c by the flat rule as flat_rule), stem names its
    files by the factors of more than one level."""
    doe = dict(wcsmo_doe(), **(doe or {}))
    if doe.get("method", DOE_METHODS[0]) not in DOE_METHODS:
        raise ValueError("DoE method %s is none of %s" % (doe.get("method"), ", ".join(DOE_METHODS)))
    names, lv = [], []
    for name, _, where in DOE_FACTORS:
        got = doe_levels(name, (doe.get("levels") or {}).get(name))
        if got and (where == "module" or scope == "assembly"):
            names.append(name)
            lv.append(got)
    n = math.prod(len(v) for v in lv)
    if n > DOE_MAX:
        raise ValueError("%d points, more than %d" % (n, DOE_MAX))
    width = max(3, len(str(n)))
    res = []
    for i, combo in enumerate(itertools.product(*lv), 1):
        pid = "P%0*d" % (width, i)
        values = dict(zip(names, combo))
        if "c" in values:
            values["flat_rule"] = values["c"] == "flat"
            if values["flat_rule"]:
                del values["c"]
        stem = "_".join([pid] + [_tag(k, v) for k, v, L in zip(names, combo, lv) if len(L) > 1])
        res.append((pid, stem, values))
    return res


def _record(p):
    """The inputs of a DoE point that its files depend on."""
    keep = {k: p[k] for k in [n for n, *_ in PARAMS] + ["stage", "scope", "flat_rule", "bolt_config"]}
    return dict(keep, roving_area=ROVING_AREA, roving_sides=ROVING_SIDES)


def _rovings(m, stage, kind):
    """{warp, weft: segments} of the piece kind in its frame, the folded state of the stage."""
    return _cached(m, ("segments", stage, kind),
                   lambda: _segments(m["wb"].catalogue_reinforcement(stage, kind, "folded")))


def _doe_files(p):
    """The STL files of the folder of a valid point: the module (or the assembly) and, from TMS on, its rovings."""
    what = "assembly.stl" if p["scope"] == "assembly" else "module.stl"
    return [what] if p["stage"] == "TM" else [what, "warp.stl", "weft.stl"]


def _doe_point(p, stem, folder):
    """Write the folder of one point when its module is valid: (reason, files), reason empty for a valid module, no
    folder for an invalid one (the stage does not build, the base cell does not close, openings left out or the bolt
    constraints violated)."""
    a, b, g = p["a"], p["b"], p["gamma"]
    if b * math.cos(g) < a * (1.0 - math.sin(g)):          # b < z corner: the base cell does not close
        return "b < a (1 - sin γ) / cos γ = %.1f mm" % (a * (1.0 - math.sin(g)) / math.cos(g)), []
    m = model(p)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        if p["scope"] == "assembly":
            _, placed = assembly(m, p["n_x"], p["n_y"])
            kinds = sorted({pl["type"] for pl in placed})
        else:
            placed, kinds = [dict(type="E", transform=(np.eye(3), np.zeros(3)))], ["E"]
        got, shown, msgs = pieces(m, p["stage"], kinds)
        if msgs:
            return msgs[0], []
        files = _doe_files(p)
        X, T = _assembled(placed, {k: (v[0], v[2]) for k, v in got.items()})
        write_stl(folder / files[0], X, T, "%s %s" % (stem, shown))
        for d in ("warp", "weft")[:len(files) - 1]:
            S = {k: _rovings(m, shown, k)[d] for k in kinds}
            X, T = _assembled(placed, {k: tubes(s, ROVING_AREA[d]) for k, s in S.items()})
            write_stl(folder / ("%s.stl" % d), X, T, "%s %s %s" % (stem, d, shown))
    (folder / "inputs.json").write_text(json.dumps(_record(p), indent=1, ensure_ascii=False) + "\n")
    return "", files


def doe_folder(name, scope="module"):
    """outputs/DoE_modules/<name> (outputs/DoE_assemblies/<name> for the assembly)."""
    return DOE_ROOT / ("DoE_assemblies" if scope == "assembly" else "DoE_modules") / _safe(name or "doe")


def doe_export(body=None, recalculate=None, progress=None, lock=None):
    """Write the valid modules of the DoE body["doe"] (wcsmo_doe when missing) on the page inputs of body, one folder a
    module in doe_folder(name, scope): <id>_<factors>/ with module.stl (assembly.stl for the n_x x n_y assembly),
    warp.stl and weft.stl (its rovings) and inputs.json, and doe.csv (one row a valid module).  Points without a valid
    module get no folder.  A folder whose inputs.json and files are those of the point is kept unless recalculate
    (default the recalculate of the DoE); the folders of points that are gone or no longer valid are removed.  A module
    of the FE campaign of 12_MDO also gets its monitor FLAT_MODULE_<run>.csv (campaign_monitor).  progress(i, n, id) after
    every point, lock around the model of a point (the page shares the cache)."""
    body = dict(body or {})
    doe = dict(wcsmo_doe(), **(body.pop("doe", None) or {}))
    body.pop("what", None)
    recalculate = bool(doe.get("recalculate")) if recalculate is None else recalculate
    base = inputs(body)
    root = doe_folder(doe.get("name"), base["scope"])
    points = doe_points(doe, base["scope"])
    rows, count = [], dict(written=0, kept=0, not_valid=0, failed=0)
    for i, (pid, stem, values) in enumerate(points, 1):
        p = inputs(dict(body, **values))
        rec, folder = _record(p), root / stem
        try:
            old = json.loads((folder / "inputs.json").read_text())
        except (OSError, ValueError):
            old = None
        if not recalculate and old == rec and all((folder / f).exists() for f in _doe_files(p)):
            reason = ""
            count["kept"] += 1
        else:
            _clear(folder)
            folder.mkdir(parents=True, exist_ok=True)
            try:
                with lock or contextlib.nullcontext():
                    reason, _ = _doe_point(p, stem, folder)
                count["not_valid" if reason else "written"] += 1
            except Exception as err:                       # one point never stops the DoE
                reason = "%s: %s" % (type(err).__name__, err)
                count["failed"] += 1
            if reason:
                _clear(folder)
        if not reason:
            mon = campaign_monitor(p)
            if mon and not ((folder / mon.name).exists() and (folder / mon.name).stat().st_size == mon.stat().st_size):
                shutil.copy2(mon, folder / mon.name)
            rows.append((pid, stem, rec, mon.name if mon else ""))
        if progress:
            progress(i, len(points), pid)
    valid = {r[1] for r in rows}
    for folder in (root.iterdir() if root.is_dir() else []):   # folders of the last run that are gone
        if folder.is_dir() and folder.name not in valid:
            _clear(folder)
    cols = [n for n, *_ in DOE_FACTORS if n not in ("n_x", "n_y") or base["scope"] == "assembly"]
    root.mkdir(parents=True, exist_ok=True)
    with open(root / "doe.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "folder"] + cols + ["fe_monitor"])
        for pid, stem, rec, mon in rows:
            w.writerow([pid, stem] + [rec[k] for k in cols] + [mon])
    return dict(folder=str(root), table=str(root / "doe.csv"), points=len(points), valid=len(rows),
                fe_monitors=sum(bool(r[3]) for r in rows), **count)


def _clear(folder):
    """Remove the files a DoE point writes and the folder when it is then empty (nothing else is touched)."""
    for f in ["module.stl", "assembly.stl", "warp.stl", "weft.stl", "inputs.json"] + (
            [g.name for g in folder.glob("FLAT_MODULE_*.csv")] if folder.is_dir() else []):
        if (folder / f).is_file():
            (folder / f).unlink()
    if folder.is_dir() and not any(folder.iterdir()):
        folder.rmdir()


_CAMPAIGN_RUNS = {}


def campaign_runs(folder=None):
    """[(run, geometry)] of the input decks of the FE campaign, geometry = dict(a, b, c, e_x, e_y, l_x, l_y, gamma, h,
    cover, n_layers) read from the file names, by run."""
    folder = Path(folder or CAMPAIGN) / "ATENA_input_files"
    if folder not in _CAMPAIGN_RUNS:
        keys = ("a", "b", "c", "e_x", "e_y", "l_x", "l_y", "gamma", "h", "cover", "n_layers")
        pat = re.compile(r"run_(\d+)_a([\d.]+)_b([\d.]+)_c([\d.]+)_ex([\d.]+)_ey([\d.]+)_sx([\d.]+)_sy([\d.]+)"
                         r"_g([\d.]+)_t([\d.]+)_cov([\d.]+)_nl(\d+)\.txt$")
        runs = []
        for f in (folder.iterdir() if folder.is_dir() else []):
            hit = pat.search(f.name)
            if hit:
                runs.append((int(hit.group(1)), dict(zip(keys, (float(v) for v in hit.groups()[1:])))))
        _CAMPAIGN_RUNS[folder] = sorted(runs, key=lambda r: r[0])
    return _CAMPAIGN_RUNS[folder]


def campaign_monitor(p, folder=None):
    """The monitor CSV of the FE campaign for the module of the inputs p, None when the campaign did not analyse it:
    TMSE, the same a, b, gamma, e_x, e_y, h and roving spacings, c within the 3 decimals of the deck name and one layer
    at the mid-surface.  Should a geometry have several runs it is the first, as 12_MDO keeps it (Auswertung.py,
    drop_duplicates keep first)."""
    if p.get("scope", "module") != "module" or p["stage"] != "TMSE" or abs(p["z_m"] - p["h"] / 2.0) > 1e-6:
        return None
    for run, g in campaign_runs(folder):
        if (g["n_layers"] == 1 and abs(g["c"] - p["c"]) < 1.5e-3
                and all(abs(g[k] - p[k]) < 1e-6 for k in ("a", "b", "gamma", "e_x", "e_y", "h", "l_x", "l_y"))):
            mon = Path(folder or CAMPAIGN) / "ATENA_monitors" / ("FLAT_MODULE_%03d.csv" % run)
            if mon.is_file():
                return mon
    return None


# ------------------------------------------------------------------- page --
CSS = r"""
:root { --bg:#fcfcfb; --panel:#ffffff; --line:#e6e5e1; --ink:#1f1f1d; --mute:#76736c; --blue:#00549f; --red:#cc071e; }
* { box-sizing:border-box; }
body { margin:0; font:12px/1.35 -apple-system, "Helvetica Neue", Arial, sans-serif; color:var(--ink); background:var(--bg); }
#app { display:grid; grid-template-columns:300px 1fr; height:100vh; }
#side { border-right:1px solid var(--line); overflow-y:auto; padding:8px 10px; background:var(--panel); }
#main { display:grid; grid-template-rows:1fr 190px; min-width:0; }
#view { position:relative; min-height:0; }
#invalid ul { margin:3px 0 0; padding-left:16px; } #invalid li { margin:1px 0; }
#invalid { position:absolute; top:42px; left:10px; z-index:5; max-width:420px; max-height:45%; overflow:auto; padding:4px 8px; background:rgba(255,255,255,.92); border:1px solid #cc071e;
  border-left:4px solid #cc071e; border-radius:4px; font:12px Inter,system-ui,sans-serif; color:#8a0414; line-height:1.35; }
#view canvas { display:block; width:100%; height:100%; }
#views { position:absolute; top:8px; right:8px; display:flex; gap:4px; }
#scopebar { position:absolute; top:8px; left:10px; z-index:6; display:flex; gap:4px; }        /* assembly | module, as the backward page (user, 19 Nov 2026) */
#scopebar button { font:600 12px Inter,system-ui,sans-serif; padding:3px 12px; border:1px solid #9fb3cc; background:#fff; color:#00549f; border-radius:4px; cursor:pointer; }
#scopebar button.on { background:#00549f; color:#fff; border-color:#00549f; }
.row:has(#scope) { display:none !important; }
#status { position:absolute; left:8px; bottom:6px; color:var(--mute); }
#info { display:grid; grid-template-columns:1fr 1fr 1fr; gap:8px; border-top:1px solid var(--line); padding:6px 8px; overflow:hidden; }
pre { margin:0; font:11px/1.35 Menlo, Consolas, monospace; white-space:pre-wrap; overflow:auto; height:100%; }
h3 { font-size:11px; text-transform:uppercase; letter-spacing:.04em; color:var(--mute); margin:10px 0 4px; }
.row { display:grid; grid-template-columns:62px 1fr 64px; gap:6px; align-items:center; margin:2px 0; }
.row input[type=range] { width:100%; }
.row input[type=number] { width:64px; font-size:11px; }
.check { display:inline-flex; align-items:center; gap:3px; margin:2px 8px 2px 0; }
select, textarea, input[type=text] { width:100%; font-size:11px; }
textarea { height:38px; font-family:Menlo, Consolas, monospace; }
button { font-size:11px; padding:3px 7px; border:1px solid var(--line); background:#f4f3f0; border-radius:3px; cursor:pointer; }
button:hover { background:#ebe9e4; }
#exports button { margin:2px 4px 2px 0; }
button.main { background:var(--blue); border-color:var(--blue); color:#fff; font-weight:600; }
button.main:hover { background:#0a4683; }
.row button { width:auto; white-space:nowrap; }
.row:has(button) { grid-template-columns:62px 1fr auto; }
pre.msg { height:auto; margin-top:4px; color:var(--mute); }
summary { font-size:11px; text-transform:uppercase; letter-spacing:.04em; color:var(--mute); margin:10px 0 4px; cursor:pointer; }
.lv { display:grid; grid-template-columns:62px 1fr; gap:6px; align-items:center; margin:2px 0; }
#doe_run { display:flex; align-items:center; gap:8px; margin-top:4px; }
#doe_point { color:var(--mute); }
.legend span { display:inline-block; width:9px; height:9px; border-radius:50%; margin:0 3px 0 8px; vertical-align:-1px; }
"""

HTML = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Waterbomb module</title><style>__CSS__</style></head>
<body><div id="app"><div id="side">
<h3>Preset</h3><select id="preset"></select>
<div class="row"><label>new</label><input type="text" id="preset_name" placeholder="name of the preset"><button id="add_preset" title="save the current inputs as presets/name.json">add preset</button></div>
<pre id="preset_msg" class="msg"></pre>
<h3>Export</h3>
<div class="row"><label>name</label><input type="text" id="name" title="folder outputs/module_page/name"><span></span></div>
<div id="exports"><button data-what="all" class="main">Export all</button><button data-what="drawings">folding table PDF + CSV</button><button data-what="stl">STL</button><button data-what="inputs">inputs JSON</button></div>
<pre id="files" class="msg"></pre>
<details id="doe_box" open><summary>DoE</summary>
<div class="row"><label>method</label><select id="doe_method"></select><button id="doe_wcsmo" title="levels of the WCSMO-17 paper, Table 1">WCSMO CP</button></div>
<div id="doe_levels"></div>
<div class="row"><label>name</label><input type="text" id="doe_name" title="folder outputs/DoE_modules/name (DoE_assemblies for the assembly)"><span></span></div>
<div class="row"><label>point</label><span id="doe_point"></span><span><button id="doe_prev" title="previous point">◀</button><button id="doe_next" title="next point">▶</button></span></div>
<div id="doe_run"><button id="doe_stl" class="main" title="module or assembly of every point with its warp and weft rovings">STL of the DoE</button><label class="check"><input type="checkbox" id="doe_recalc">recalculate</label></div>
<pre id="doe_msg" class="msg"></pre>
</details>
<h3>Stage and view</h3>
<div class="row"><label>stage</label><select id="stage"><option>TM</option><option>TMS</option><option>TMSB</option><option>TMSE</option><option>TMSEB</option></select><span></span></div>
<div class="row"><label>scope</label><select id="scope"><option value="module">module E</option><option value="assembly">assembly</option></select><span></span></div>
<div id="checks"></div>
<div id="sliders"></div>
<div id="boltlayout"><label class="sub">bolt layout per bolt</label><textarea id="bolt_config" title="[[node, facet, sign, e_b, d_1, d_2], ...], empty = the sliders"></textarea>
<div class="row"><label>bolt</label><input type="text" id="bolt" title="the bolt of the openings, e.g. M10"><span></span></div></div>
</div>
<div id="main"><div id="view"><div id="invalid" hidden></div><div id="scopebar"><button data-s="assembly">assembly</button><button data-s="module">module</button></div><div id="views"><button id="export_top" class="main" title="Export all to outputs/module_page/name">Export</button><button data-v="iso">iso</button><button data-v="top">top</button><button data-v="front">front</button><button data-v="side">side</button></div><div id="status"></div></div>
<div id="info"><pre id="design"></pre><pre id="checktext"></pre><div><div class="legend"><span style="background:#d98f98"></span>folded<span style="background:#4f86c0"></span>flat<span style="background:#00549f"></span>C<span style="background:#cc071e"></span>C'<span style="background:#f08a96"></span>projection<span style="background:#111"></span>M</div></div></div></div></div>
<script>__THREE__</script><script>__JS__</script></body></html>"""

JS = r"""
const P = __PARAMS__, SERVER = __SERVER__, START = __START__, FACTORS = __FACTORS__, METHODS = __METHODS__, WCSMO = __DOE__;
let PRESETS = __PRESETS__;
let doe = JSON.parse(JSON.stringify(WCSMO)), points = [], ipoint = -1, doeTimer = null, poll = null;
const GROUPS = {module: "Module", assembly: "Assembly", bolts: "Bolts", mapping: "Mapping", reinforcement: "Reinforcement"};
const CHECKS = [["flat_rule", "c by the flat rule"], ["mapping", "refold to γ'"], ["flat", "flat state"], ["centroids", "C, C', M"], ["rovings", "show the rovings (the concrete translucent)"], ["bolts", "bolts (assembly)"]];
// every switch in its group (user, 19 Nov 2026: "separate what is module and what is mapping"): the module, the mapping between the flat and
// the folded state (refold to γ', flat state, the centroids C, C', M), the reinforcement, the bolts; one heading, one window, per group
const CHECK_GROUP = {flat_rule: "module", mapping: "mapping", flat: "mapping", centroids: "mapping", rovings: "reinforcement", bolts: "bolts"};
let values = Object.assign({}, START), seq = 0, timer = null, fitted = false;
const $ = (id) => document.getElementById(id);

function bridge() { try { return window.parent && window.parent !== window ? window.parent.__module_comm || null : null; } catch (e) { return null; } }
async function api(path, body) {
  const b = bridge();
  if (b) { const r = await b({method: "POST", path, body}); if (r.status >= 400) throw new Error(r.statusText); return r.json; }
  const r = await fetch(SERVER + path, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
  if (!r.ok) throw new Error(await r.text()); return r.json();
}

// ---- controls
function build() {
  const pre = $("preset");
  fillPresets(values.name);
  pre.onchange = () => { values = Object.assign({}, values, PRESETS[pre.value]); fitted = false; sync(); schedule(); };
  $("add_preset").onclick = addPreset;
  $("export_top").onclick = () => exportFiles("all");
  const box = $("checks"), side = $("checks").parentNode, sec = {};
  const groupBox = g => { if (!sec[g]) { const h = document.createElement("h3"); h.textContent = GROUPS[g] || g; const d = document.createElement("div"); d.className = "grp_" + g;
      const cb = document.createElement("div"); cb.className = "gchecks"; d.appendChild(cb); side.insertBefore(h, $("boltlayout")); side.insertBefore(d, $("boltlayout")); sec[g] = d; } return sec[g]; };
  ["module", "mapping", "reinforcement", "assembly", "bolts"].forEach(groupBox);           // the order of the windows
  CHECKS.forEach(([k, label]) => { const l = document.createElement("label"); l.className = "check";
    l.innerHTML = `<input type="checkbox" id="${k}">${label}`; (CHECK_GROUP[k] ? groupBox(CHECK_GROUP[k]).querySelector(".gchecks") : box).appendChild(l);
    l.firstChild.onchange = (e) => { values[k] = e.target.checked; schedule(); }; });
  P.forEach(([name, label, lo, hi, step, g]) => {
    const sl = groupBox(g);
    const row = document.createElement("div"); row.className = "row";
    row.innerHTML = `<label>${label}</label><input type="range" min="${lo}" max="${hi}" step="${step}" id="r_${name}"><input type="number" step="${step}" id="n_${name}">`;
    sl.appendChild(row);
    const r = row.children[1], n = row.children[2];
    r.oninput = () => { values[name] = +r.value; n.value = r.value; schedule(); };
    n.onchange = () => { values[name] = +n.value; r.value = n.value; schedule(); };
  });
  groupBox("bolts").appendChild($("boltlayout"));
  document.querySelectorAll("#scopebar button").forEach(b => b.onclick = () => { values.scope = b.dataset.s; $("scope").value = b.dataset.s; fitted = false;
    syncDoe(); refreshDoe(); sync(); schedule(); });
  ["stage", "scope"].forEach(k => $(k).onchange = (e) => { values[k] = e.target.value; fitted = values.scope === k ? fitted : false;
    if (k === "scope") { fitted = false; syncDoe(); refreshDoe(); } schedule(); });
  ["bolt_config", "bolt", "name"].forEach(k => $(k).onchange = (e) => { values[k] = e.target.value; if (k !== "name") schedule(); });
  document.querySelectorAll("#exports button").forEach(b => b.onclick = () => exportFiles(b.dataset.what));
  document.querySelectorAll("#views button").forEach(b => b.onclick = () => { setView(b.dataset.v); });
  sync(); buildDoe();
}

// ---- DoE
function buildDoe() {
  METHODS.forEach(m => { const o = document.createElement("option"); o.textContent = m; $("doe_method").appendChild(o); });
  FACTORS.forEach(([name, label, where]) => {
    const row = document.createElement("div"); row.className = "lv"; row.dataset.where = where;
    row.innerHTML = `<label>${label}</label><input type="text" id="lv_${name}" placeholder="page value" title="levels: 150, 200, 300 or 150:600:50${name === "c" ? ", flat = the flat rule" : ""}">`;
    $("doe_levels").appendChild(row);
    row.children[1].oninput = (e) => { doe.levels[name] = e.target.value; refreshDoe(); };
  });
  $("doe_method").onchange = (e) => { doe.method = e.target.value; refreshDoe(); };
  $("doe_name").onchange = (e) => { doe.name = e.target.value; };
  $("doe_recalc").onchange = (e) => { doe.recalculate = e.target.checked; };
  $("doe_wcsmo").onclick = () => { doe = JSON.parse(JSON.stringify(WCSMO)); syncDoe(); refreshDoe(); };
  $("doe_prev").onclick = () => showPoint(ipoint - 1);
  $("doe_next").onclick = () => showPoint(ipoint + 1);
  $("doe_stl").onclick = runDoe;
  syncDoe(); refreshDoe();
}
function syncDoe() {
  $("doe_method").value = doe.method; $("doe_name").value = doe.name || ""; $("doe_recalc").checked = !!doe.recalculate;
  FACTORS.forEach(([name]) => $("lv_" + name).value = doe.levels[name] || "");
  document.querySelectorAll("#doe_levels .lv").forEach(r => r.style.display = r.dataset.where === "assembly" && values.scope !== "assembly" ? "none" : "");
}
function pointText() {
  const n = points.length; $("doe_point").textContent = !n ? "no points" : ipoint < 0 ? n + " points" : points[ipoint].id + " / " + n;
  $("doe_point").title = ipoint < 0 || !n ? "" : points[ipoint].stem;
}
function refreshDoe() {
  clearTimeout(doeTimer);
  doeTimer = setTimeout(async () => {
    try { const res = await api("/doe", {doe, scope: values.scope}); points = res.points || []; $("doe_msg").textContent = res.error || ""; }
    catch (e) { points = []; $("doe_msg").textContent = "error: " + e.message; }
    ipoint = -1; pointText();
  }, 250);
}
function showPoint(i) {
  if (!points.length) return;
  ipoint = (i + points.length) % points.length; pointText();
  values = Object.assign({}, values, points[ipoint].values); fitted = false; sync(); schedule();
}
async function runDoe() {
  $("doe_msg").textContent = "starting ..."; $("doe_stl").disabled = true;
  try { await api("/doe_stl", Object.assign({}, values, {doe})); }
  catch (e) { $("doe_msg").textContent = "error: " + e.message; $("doe_stl").disabled = false; return; }
  clearInterval(poll);
  poll = setInterval(async () => {
    let s; try { s = await api("/doe_status", {}); } catch (e) { s = {state: "error", error: e.message}; }
    if (s.state === "running") { $("doe_msg").textContent = "writing " + s.done + " / " + s.n + " " + (s.current || ""); return; }
    clearInterval(poll); $("doe_stl").disabled = false;
    const r = s.result || {};
    $("doe_msg").textContent = s.state !== "done" ? "error: " + (s.error || s.state) : r.folder + "\n" + r.valid + " valid of " + r.points + " points: " + r.written + " written, "
      + r.kept + " kept" + (r.failed ? ", " + r.failed + " failed" : "") + ", " + r.fe_monitors + " FE monitors\n  doe.csv";
  }, 600);
}
function fillPresets(selected) {
  const pre = $("preset"); pre.innerHTML = "";
  Object.keys(PRESETS).forEach(k => { const o = document.createElement("option"); o.textContent = k; pre.appendChild(o); });
  if (selected && PRESETS[selected]) pre.value = selected;
}
async function addPreset() {
  const name = ($("preset_name").value || "").trim();
  if (!name) { $("preset_msg").textContent = "write the name of the preset first"; return; }
  try { const res = await api("/preset", {name, values});
    PRESETS = res.presets; values.name = res.name; fillPresets(res.name); sync();
    $("preset_msg").textContent = "saved " + res.saved.split("/").slice(-2).join("/"); }
  catch (e) { $("preset_msg").textContent = "error: " + e.message; }
}
function sync() {
  P.forEach(([name]) => { $("r_" + name).value = values[name]; $("n_" + name).value = values[name]; });
  CHECKS.forEach(([k]) => $(k).checked = !!values[k]);
  ["stage", "scope", "bolt_config", "bolt", "name"].forEach(k => $(k).value = values[k] == null ? "" : values[k]);
  $("r_c").disabled = $("n_c").disabled = !!values.flat_rule;
  document.querySelectorAll("#scopebar button").forEach(b => b.classList.toggle("on", b.dataset.s === values.scope));
}
// while a slider is held and moved the geometry follows: one solve at a time, the next one as soon as it returns, with the values of
// that moment (a throttle, not a debounce that would wait for the slider to rest)
let solving = false, again = false;
function schedule() { $("status").textContent = "computing ..."; if (solving) { again = true; return; } clearTimeout(timer); timer = setTimeout(solve, 16); }
async function solve() {
  solving = true; again = false;
  const id = ++seq; $("r_c").disabled = $("n_c").disabled = !!values.flat_rule;
  try { const res = await api("/solve", values); if (id === seq) { render(res); if (!again) $("status").textContent = ""; } }
  catch (e) { if (id === seq) $("status").textContent = "error: " + e.message; }
  finally { solving = false; if (again) solve(); }
}
async function exportFiles(what) {
  $("files").textContent = "writing ...";
  try { const res = await api("/export", Object.assign({}, values, {what}));
    $("files").textContent = res.folder + "\n" + res.files.map(f => "  " + f.split("/").pop()).join("\n") + (res.checks ? "\n" + res.checks : ""); }
  catch (e) { $("files").textContent = "error: " + e.message; }
}

// ---- three.js view, z up, orbit about the target
const view = $("view"), renderer = new THREE.WebGLRenderer({antialias: true});
renderer.setPixelRatio(window.devicePixelRatio || 1); renderer.setClearColor(0xfcfcfb); view.appendChild(renderer.domElement);
const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(35, 1, 1, 1e6); camera.up.set(0, 0, 1);
scene.add(new THREE.HemisphereLight(0xffffff, 0x9a968c, 0.95));
const sun = new THREE.DirectionalLight(0xffffff, 1.1); sun.position.set(0.6, -0.8, 1.4); scene.add(sun);
const group = new THREE.Group(); scene.add(group);
const orbit = {target: new THREE.Vector3(), r: 1500, az: -0.9, el: 0.65};
function place() {
  const t = orbit.target, c = Math.cos(orbit.el);
  camera.position.set(t.x + orbit.r * c * Math.cos(orbit.az), t.y + orbit.r * c * Math.sin(orbit.az), t.z + orbit.r * Math.sin(orbit.el));
  camera.lookAt(t); camera.near = orbit.r / 200; camera.far = orbit.r * 50; camera.updateProjectionMatrix();
}
function resize() { const w = view.clientWidth, h = view.clientHeight; renderer.setSize(w, h); camera.aspect = w / Math.max(h, 1); camera.updateProjectionMatrix(); draw(); }
function draw() { renderer.render(scene, camera); }
let drag = null;
renderer.domElement.onpointerdown = (e) => { drag = {x: e.clientX, y: e.clientY, pan: e.shiftKey || e.button === 2}; renderer.domElement.setPointerCapture(e.pointerId); };
renderer.domElement.onpointerup = () => { drag = null; };
renderer.domElement.oncontextmenu = (e) => e.preventDefault();
renderer.domElement.onpointermove = (e) => {
  if (!drag) return; const dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag.x = e.clientX; drag.y = e.clientY;
  if (drag.pan) { const s = orbit.r * 0.0012, right = new THREE.Vector3().subVectors(camera.position, orbit.target).cross(camera.up).normalize();
    const up = new THREE.Vector3().crossVectors(right, new THREE.Vector3().subVectors(orbit.target, camera.position)).normalize();
    orbit.target.addScaledVector(right, dx * s).addScaledVector(up, dy * s); }
  else { orbit.az -= dx * 0.008; orbit.el = Math.max(-1.5, Math.min(1.5, orbit.el + dy * 0.008)); }
  place(); draw();
};
renderer.domElement.onwheel = (e) => { e.preventDefault(); orbit.r *= Math.pow(1.0015, e.deltaY); place(); draw(); };
function setView(v) {
  if (v === "top") { orbit.az = -Math.PI / 2; orbit.el = 1.5; } else if (v === "front") { orbit.az = -Math.PI / 2; orbit.el = 0.0; }
  else if (v === "side") { orbit.az = 0.0; orbit.el = 0.0; } else { orbit.az = -0.9; orbit.el = 0.65; }
  place(); draw();
}
function decode(b64, Type) { const s = atob(b64), u = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i); return new Type(u.buffer); }
function render(res) {
  group.children.slice().forEach(o => { group.remove(o); if (o.geometry) o.geometry.dispose(); });
  const inv = $("invalid"), I = res.invalid, q = t => String(t).replace(/&/g, "&amp;").replace(/</g, "&lt;");
  inv.hidden = !I; inv.innerHTML = I ? `<b>${q(I.stage)} not valid, not shown</b><ul>${(I.items || []).map(t => `<li>${q(t)}</li>`).join("")}</ul>` : "";
  $("design").textContent = res.design || ""; $("checktext").textContent = res.checks || "";
  (res.meshes || []).forEach(m => {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(decode(m.pos, Float32Array), 3));
    g.setIndex(new THREE.BufferAttribute(decode(m.idx, Uint32Array), 1)); g.computeVertexNormals();
    const mat = new THREE.MeshStandardMaterial({color: m.color, flatShading: true, side: THREE.DoubleSide, roughness: 0.85, metalness: 0.0,
      transparent: m.opacity < 1, opacity: m.opacity, depthWrite: m.opacity >= 1, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1});
    const eg = m.edges ? new THREE.EdgesGeometry(g, 25) : null, emat = new THREE.LineBasicMaterial({color: 0x3c3a36, transparent: true, opacity: m.opacity < 1 ? 0.35 : 0.6});
    (m.instances || [null]).forEach(M => {
      const mesh = new THREE.Mesh(g, mat); if (M) { mesh.matrixAutoUpdate = false; mesh.matrix.fromArray(M); } group.add(mesh);
      if (eg) { const l = new THREE.LineSegments(eg, emat); if (M) { l.matrixAutoUpdate = false; l.matrix.fromArray(M); } group.add(l); }
    });
  });
  (res.lines || []).forEach(l => { const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.BufferAttribute(decode(l.pos, Float32Array), 3));
    const over = l.name !== "warp" && l.name !== "weft";          // the centroid lines over the solids
    const o = new THREE.LineSegments(g, new THREE.LineBasicMaterial({color: l.color, depthTest: !over, transparent: over}));
    if (over) o.renderOrder = 10; group.add(o); });
  const R = res.box ? Math.max(res.box[3] - res.box[0], res.box[4] - res.box[1], res.box[5] - res.box[2]) : 500;
  (res.points || []).forEach(p => { const pos = decode(p.pos, Float32Array), geo = new THREE.SphereGeometry(R * 0.009, 14, 10), mat = new THREE.MeshBasicMaterial({color: p.color, depthTest: false, transparent: true});
    for (let i = 0; i < pos.length; i += 3) { const s = new THREE.Mesh(geo, mat); s.position.set(pos[i], pos[i + 1], pos[i + 2]); s.renderOrder = 11; group.add(s); } });
  if (!fitted && res.box) { const b = res.box; orbit.target.set((b[0] + b[3]) / 2, (b[1] + b[4]) / 2, (b[2] + b[5]) / 2); orbit.r = R * 1.9; fitted = true; place(); }
  draw();
}
window.addEventListener("resize", resize);
build(); place(); resize(); solve();
"""


def build_page(server=""):
    """The page as one HTML text, three.js inlined (the vendored r160, the CDN when it is missing)."""
    three = THREE_JS.read_text(encoding="utf-8") if THREE_JS.exists() else ""
    if not three:
        three = 'document.write(\'<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r160/three.min.js"><\\/script>\')'
    pre = presets()
    js = (JS.replace("__PARAMS__", json.dumps(PARAMS)).replace("__PRESETS__", json.dumps(pre))
          .replace("__SERVER__", json.dumps(server)).replace("__START__", json.dumps(inputs(defaults())))
          .replace("__FACTORS__", json.dumps(DOE_FACTORS)).replace("__METHODS__", json.dumps(DOE_METHODS))
          .replace("__DOE__", json.dumps(wcsmo_doe())))
    return HTML.replace("__CSS__", CSS).replace("__THREE__", three).replace("__JS__", js)


# ----------------------------------------------------------------- server --
def create_app():
    from fastapi import Body, FastAPI
    from fastapi.responses import HTMLResponse, JSONResponse
    app = FastAPI(title="waterbomb module")
    lock = threading.Lock()

    @app.get("/", response_class=HTMLResponse)
    def index():
        return build_page("")

    @app.post("/solve")
    def _solve(body: dict = Body(...)):
        with lock:
            return JSONResponse(solve(body))

    @app.post("/export")
    def _export(body: dict = Body(...)):
        with lock:
            return JSONResponse(export(body))

    @app.post("/preset")
    def _preset(body: dict = Body(...)):
        with lock:
            path = save_preset(body.get("name"), body.get("values") or {})
            return JSONResponse(dict(saved=str(path), name=path.stem, presets=presets()))

    @app.post("/doe")
    def _doe(body: dict = Body(...)):
        try:
            pts = doe_points(body.get("doe"), body.get("scope", "module"))
        except ValueError as e:
            return JSONResponse(dict(points=[], error=str(e)))
        return JSONResponse(dict(points=[dict(id=i, stem=s, values=v) for i, s, v in pts]))

    job = dict(state="idle")

    @app.post("/doe_stl")
    def _doe_stl(body: dict = Body(...)):
        """Start doe_export in a thread, /doe_status reports its progress."""
        if job.get("state") == "running":
            return JSONResponse(dict(job))
        job.clear()
        job.update(state="running", done=0, n=0, current="")

        def run():
            try:
                job.update(state="done", result=doe_export(
                    body, progress=lambda i, n, pid: job.update(done=i, n=n, current=pid), lock=lock))
            except Exception as e:
                job.update(state="error", error="%s: %s" % (type(e).__name__, e))
        threading.Thread(target=run, daemon=True, name="module-page-doe").start()
        return JSONResponse(dict(job))

    @app.post("/doe_status")
    def _doe_status(body: dict = Body(None)):
        return JSONResponse(dict(job))

    return app


def serve(port=8767, open_browser=True, block=False):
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
    threading.Thread(target=server.run, daemon=True, name="module-page").start()
    return url


_ESM = r"""
export function render({ model, el }) {
  const pending = new Map(); let seq = 0;
  model.on("msg:custom", (msg) => { const p = pending.get(msg.id); if (!p) return; pending.delete(msg.id); p(msg); });
  window.__module_comm = (req) => new Promise((resolve) => { const id = ++seq; pending.set(id, resolve); model.send({ id, ...req }); });
  const frame = document.createElement("iframe");
  frame.setAttribute("width", "100%"); frame.setAttribute("height", String(model.get("height"))); frame.setAttribute("title", "waterbomb module");
  frame.style.cssText = "border:1px solid #e6e5e1;border-radius:4px;background:#fcfcfb";
  frame.srcdoc = model.get("page");
  el.appendChild(frame);
}
"""


class ModulePage:
    """The page as a notebook widget: ModulePage() in a cell.  Its requests go through the kernel into the FastAPI
    app (Starlette TestClient), no socket, as the clip page of 06_Manufacturing."""

    def __new__(cls, height=820):
        import warnings
        import anywidget
        import traitlets
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from fastapi.testclient import TestClient

        class _Widget(anywidget.AnyWidget):
            _esm = _ESM
            page = traitlets.Unicode("").tag(sync=True)
            height = traitlets.Int(820).tag(sync=True)

            def __init__(self, **kw):
                super().__init__(**kw)
                self.client = TestClient(create_app())
                self._lock = threading.Lock()
                self.page = build_page("")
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


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="serve the waterbomb module page")
    ap.add_argument("--port", type=int, default=8767)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args(argv)
    print("serving", serve(a.port, open_browser=not a.no_browser))
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
