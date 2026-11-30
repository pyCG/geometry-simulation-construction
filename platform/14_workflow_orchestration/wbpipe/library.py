"""The runs the solver already holds (10_Modeling/simulations), brought into the page of a run beside the designs of the
pipeline: the modules WB1.0 and WB2.0 (Cementitious2 and M7), the quarter of the WB1.0 assembly with its variants, and the
coupons in tension and bending; with the tests and the ATENA runs of each group (fesolver.curves.references).

Every run becomes a row of the page (group, name, law, F_max, failure, curve, references, facts of the model) and a data
file of the same keys as a pipeline design (wbpipe.web.design_payload): the surface fields of the steps in equilibrium,
from w = 0, the FE mesh, the boundary conditions; the coupons also with their rovings and cracks (their runs keep them).
Nothing is solved again.
"""
from __future__ import annotations

import base64
import importlib.util
import json
import re
from pathlib import Path

import numpy as np

from .bcs import from_entries
from .failure import CONVERGED, breaks_next, classify
from .paths import MODELING, add_thesis_packages
from .timing import hms

add_thesis_packages()

SIM = MODELING / "simulations"
#: name prefix -> (group of the page, curve group of the solver)
GROUPS = [("WB1.0_assembly", "WB1.0 assembly, quarter (tests WB_1, WB_2)", "wb10_assembly"),
          ("WB1.0_module", "WB1.0 module (tests FOLD-S-24)", "wb10_module"),
          ("WB1.0_unit", "WB1.0 periodic unit, module + 4 quarters (no test)", "wb10_unit"),
          ("WB2.0_module", "WB2.0 module", "wb20_module"),
          ("coupon_tension", "coupons, tension (LC3)", "coupon_tension"),
          ("coupon_bending", "coupons, bending (LC3)", "coupon_bending")]
# max. and min. principal strain, signed on a scale symmetric about zero (user, 29 Nov 2026: "in the wb-workflow, you need to
# implement max and min principal strains")
FIELDS_NL = {"sigma_1": ("σ_1 [MPa]", True), "sigma_3": ("σ_3 [MPa]", True), "sigma_vM": ("σ_vM [MPa]", False), "eps_1": ("max. principal strain $\\varepsilon_1$ [‰]", True),
             "eps_3": ("min. principal strain $\\varepsilon_3$ [‰]", True),
             "w_cr": ("crack opening w_cr [mm] (field)", False), "eta_c": ("compression ε_c/ε_c1 [-]", False)}
FIELDS_COUPON = {"sigma_1": ("σ_1 [MPa]", True), "sigma_x": ("σ_x [MPa]", True), "sigma_3": ("σ_3 [MPa]", True), "sigma_vM": ("σ_vM [MPa]", False),
                 "sigma_x_comp": ("composite σ_x [MPa]", True), "sigma_1_comp": ("composite σ_1 [MPa]", True), "eps_x": ("ε_x [‰]", False),
                 "eps_1": ("max. principal strain $\\varepsilon_1$ [‰]", True), "eps_3": ("min. principal strain $\\varepsilon_3$ [‰]", True), "w_cr": ("crack opening w_cr [mm] (field)", False)}


def _b(a, t) -> str:
    return base64.b64encode(np.ascontiguousarray(a, t).tobytes()).decode()


def _z(a):
    a = np.asarray(a)
    return np.concatenate([np.zeros((1,) + a.shape[1:], a.dtype), a])


# ---- the solver combination of a run (user, 23 Nov 2026: "the modules need to have at the beginning of their name which combination
# of solver they are, K1 D4 and so on"). The ids are those of 10_Modeling/outputs/gpu/combos.py: D1, D2 direct, K01-K64 Krylov,
# S1-S4 domain decomposition (Newton on the GPU), P1-P3 the placement runs on D1. A run of a combination is named
# <case>_<GPU>_<id>[_warm]; the runs before the combinations get their linear solve as the tag.
COMBO_RE = re.compile(r"_(H100|B200|A100|M1)_([DKSP]\d+)(_warm)?$")
PLACEMENT = {"P1": "D1, profiled (shadow timings every 10th call)", "P2": "D1, M7 law on the CPU", "P3": "D1, rovings on the GPU"}
_COMBOS: dict | None = None


def _combo_labels() -> dict:
    """id -> 'direct, assembled, fp64' from combos.py (read once; empty if it cannot be loaded)."""
    global _COMBOS
    if _COMBOS is None:
        _COMBOS = {}
        try:
            spec = importlib.util.spec_from_file_location("_wb_combos", MODELING / "outputs" / "gpu" / "combos.py")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            for r in mod.combos():
                _COMBOS[r["id"]] = r["label"]
        except Exception:
            pass
    return _COMBOS


def combo_of(src: str, meta: dict) -> tuple[str, str]:
    """(tag, words) of the solver of one run: ('D1', 'D1: direct, assembled, fp64, Newton on the H100'), ('cuDSS', ...), ('CPU', ...)."""
    m = COMBO_RE.search(src)
    if m:
        gpu, cid, warm = m.group(1), m.group(2), m.group(3)
        if cid in PLACEMENT:
            what = PLACEMENT[cid]
        else:
            what = _combo_labels().get(cid, "")
        tag = cid + (" warm" if warm else "")
        words = f"{tag}: {what}, Newton on the {gpu}" if what else f"{tag}, Newton on the {gpu}"
        if warm:
            words += ", second run (Warp and page cache warm)"
        return tag, words
    text = meta.get("solver_text") or ""
    warp = "Warp kernels on the GPU" in text
    if meta.get("linsolve") == "cudss":
        tag = "cuDSS + Warp" if warp else "cuDSS"
        where = "M7 law in NVIDIA Warp on the GPU" if warp else "M7 law in Numba on the CPU"
        return tag, f"{tag}: Newton on the CPU, linear solves cuDSS on the GPU, {where}"
    return "CPU", "CPU: Newton and direct Cholesky (CHOLMOD) on the CPU"


GPU_RE = re.compile(r"_(H100|H200|B200|A100|L40S)(_|$)")


def device_of(src: str, meta: dict) -> tuple[str, str]:
    """("GPU" | "CPU", words) of one run (user, 26 Nov 2026: "add the TAG GPU or CPU"): GPU when any part of the run ran on a GPU
    (a combination D/K/S/P on a GPU, or the linear solves on cuDSS), CPU when the whole run ran on the CPU (the M1 or a cluster
    node). The words are those of the solver combination (combo_of), with the GPU named when the run name carries it."""
    m = COMBO_RE.search(src)
    g = GPU_RE.search(src)
    words = combo_of(src, meta)[1]
    if (m and m.group(1) != "M1") or meta.get("linsolve") == "cudss":
        return "GPU", f"GPU ({g.group(1) if g else 'cluster GPU'}): {words}"
    return "CPU", f"CPU: {words}"


USER = ("user", "simulations defined in pre-processing", "")
#: the order of the groups on the page (user, 26 Nov 2026: "organize the list of runs"): the material, then the scales module ->
#: periodic unit -> assembly, WB2.0, then the studies; a group not listed (a category of the user) comes after, by name
GROUP_ORDER = ["coupon_tension", "coupon_bending", "WB1.0_module", "WB1.0_unit", "WB1.0_assembly", "WB2.0_module",
               "scale_study_wb10", "elstudy_wb10_mq", "gpustudy_wb10_module", "pu_study_wb10_h100", "symstudy_wb10_module", "convstudy_wb10_module", "tangentstudy_wb10_module",
               "meshstudy_wb10_module", "meshstudy_wb10_module_bisect", "meshstudy_wb10_module_1layer", "meshstudy_wb10_module_m7_Hex20R",
               "meshstudy_wb10_module_m7_layers", "meshstudy_wb10_assembly_c2_layers", "meshstudy_wb10_assembly_m7_layers"]
BY_NAME = ("convstudy_", "tangentstudy_")              # studies whose run names carry their order (R0, R1, ...)


#: the single modules of the MDO's designs, one group per round (user, 27 Nov 2026: "Create a design tag for them in WB-workflow and group
#: them for MDO_0, MDO_1, MDO_2"): runs named MDO_<k>_<design>_<uid> (12_MDO/scripts/mdo_fe_check.py), the groups after the WB2.0 module
MDO_RE = re.compile(r"^MDO_(\d+)_")
MDO_TITLE = "MDO_{k} · single modules of the MDO's designs (M-k check, round {k})"


def _rank(group: str) -> tuple:
    if group in GROUP_ORDER:
        return (GROUP_ORDER.index(group), "")
    m = re.fullmatch(r"MDO_(\d+)", group)
    if m:
        return (GROUP_ORDER.index("WB2.0_module"), f"{int(m.group(1)):06d}")
    return (len(GROUP_ORDER), group)


def group_of(name: str, recorded: bool = False):
    """The group by the name; a run recorded through the app (pre-processing) with another name: the user's group."""
    return next(((g, lab, cg) for g, lab, cg in GROUPS if name.startswith(g)), USER if recorded else None)


def _categories():
    """The category the user gave a run (10_Modeling/simulations/curve_groups.json): run name -> (group, title, curve group)."""
    from fesolver.curves import load_config
    try:
        c = load_config(SIM)
    except Exception:
        return {}
    T = {g["id"]: g["title"] for g in c["groups"]}; by_curve = {cg: (g, lab, cg) for g, lab, cg in GROUPS}
    R = {g["id"]: g.get("refs") for g in c["groups"]}                 # a group with the tests of another (a mesh study: those of its base case)
    return {n: by_curve.get(g, (g, T.get(g, g), R.get(g) or g)) for n, g in c["runs"].items() if g}


#: groups of curve_groups.json that take every run whose name starts with the prefix (27 Nov 2026: the element and scale studies)
PREFIX_GROUPS = {"elstudy_wb10_mq": "elstudy_wb10_mq", "scale_": "scale_study_wb10"}


def _prefix_group(name: str):
    """(group, title, refs) of a study run by its name prefix (PREFIX_GROUPS), from the groups of curve_groups.json; else None."""
    m = MDO_RE.match(name)
    if m:                                                  # an MDO round: its title from curve_groups.json if the user renamed it
        gid = f"MDO_{m.group(1)}"
        try:
            from fesolver.curves import load_config
            t = next((g["title"] for g in load_config(SIM)["groups"] if g["id"] == gid), None)
        except Exception:
            t = None
        return (gid, t or MDO_TITLE.format(k=m.group(1)), "")
    gid = next((g for pre, g in PREFIX_GROUPS.items() if name.startswith(pre)), None)
    if gid is None:
        return None
    from fesolver.curves import load_config
    try:
        G = {g["id"]: g for g in load_config(SIM)["groups"]}
    except Exception:
        return None
    g = G.get(gid)
    return (gid, g["title"], g.get("refs") or gid) if g else None


def _started(name: str) -> str:
    try:
        return json.loads((SIM / f"{name}_nl_meta.json").read_text()).get("started") or ""
    except Exception:
        return ""


def versions(entries: list[dict]) -> dict:
    """v1, v2, ... of the runs of every group in the order they were started (user, 19 Nov 2026: "order the modules with a v1, v2,
    v3"); kept in simulations/run_versions.json, so a number stays with its run when others come or go."""
    f = SIM / "run_versions.json"
    try:
        V = json.loads(f.read_text()) if f.exists() else {}
    except Exception:
        V = {}
    changed = False
    for g in sorted({e["group"] for e in entries}):
        have = V.setdefault(g, {})
        new = sorted((e for e in entries if e["group"] == g and e["src"] not in have), key=lambda e: (_started(e["src"]), e["src"]))
        for e in new:
            have[e["src"]] = max(have.values(), default=0) + 1; changed = True
    if changed:
        f.write_text(json.dumps(V, indent=1) + "\n")
    return {src: n for g in V.values() for src, n in g.items()}


def describe(case: dict, meta: dict | None = None) -> str:
    """What a run ran, in words (user, 19 Nov 2026: "be clear what did you run in the name"): the model, the supports, the
    interface and the bolts, the load, the kinematics and the law."""
    meta = meta or {}
    an = case.get("analysis") or meta.get("analysis") or {}
    asm = case.get("assembly")
    parts = [("quarter " if case.get("symmetry") else "") + ("assembly" if asm else "module")]
    sup = [q for q in case.get("supports", []) if not q.get("symmetry")]
    if any(q.get("hinge") for q in sup):
        parts.append("hinged plates")
    elif sup:
        q = sup[0]; d = "".join(q.get("directions", []))
        parts.append(("strip" if q.get("band") else "line" if "line" in q else "edge" if "edge" in q else "point" if "point" in q else "facet") + f" held in {d}")
    tie = case.get("tie")
    if asm:
        pads = (case.get("real") or {}).get("t_pad") or 0
        if tie == "nts" or tie == "mortar":
            parts.append("bonded, no bolts")
        else:
            B = meta.get("bolt") or case.get("bolt") or {}
            what = ("discrete bolts" + (f" (d_head {B['d_head']:g})" if B.get("d_head") else "")) if B.get("model") == "discrete" else "bolts"   # runs before 19 Nov 2026: the beam on rigid sections
            parts.append(what + " + " + ("frictionless interface" if an.get("contact") == "interface" else "penalty contact") + (", pads" if pads else ""))
            if not any(l.get("type") == "pretension" and l.get("F_p") for l in case.get("loads", [])):
                parts.append("no pretension")
    disp = [l for l in case.get("loads", []) if l.get("type") == "displacement"]
    if disp:
        on = [f"{len(disp[0][k])} {w}" for k, w in (("facets", "facets"), ("lines", "lines"), ("points", "points")) if disp[0].get(k)]
        parts.append(("push-only beam" if disp[0].get("unilateral") else "imposed u") + (" on " + " + ".join(on) if disp[0].get("lines") or disp[0].get("points") else ""))
    elif any(l.get("type") not in ("pretension", "self_weight") for l in case.get("loads", [])):
        parts.append("force load")
    if an.get("geometry") == "nonlinear":
        parts.append("large displacements")
    parts.append({"m7": "M7", "c2": "Cem2"}.get(an.get("law"), str(an.get("law", ""))))
    # the tailored mesh campaign (user, 28 Nov 2026: "add it to the WB-Workflow add it to a new campaign"): path following and band
    if an.get("control") in ("arclength", "indirect"):
        parts.append({"arclength": "arc-length control", "indirect": "indirect control (dissipated energy)"}[an["control"]])
    if an.get("band") == "point":
        parts.append("crack band per Gauss point")
    if case.get("mesh_size"):
        le, lm = float(case["mesh_size"]), meta.get("l_e_mesh")        # the tailored profile snaps l_e to the roving spacing
        parts.append(f"l_e {le:g} mm" if not lm or abs(float(lm) - le) < 1e-9 else f"l_e {le:g} → {float(lm):.4g} mm (roving spacing)")
    return " · ".join(p for p in parts if p)


def runs() -> list[dict]:
    """The finished runs of the solver with a curve: nonlinear module and assembly runs, and the coupons."""
    out = []; cat = _categories()
    for f in sorted(SIM.glob("*_nl_meta.json")):
        name = f.name[: -len("_nl_meta.json")]
        g = cat.get(name) or _prefix_group(name) or group_of(name, recorded=(SIM / f"{name}_rec_rovings.npz").exists() or (SIM / f"{name}_rec_cracks.npz").exists())
        if g is None or not (SIM / f"{name}_nl_steps.npz").exists() or not (SIM / f"{name}_nl_skin.npz").exists():
            continue
        out.append(dict(uid="sim-" + name, src=name, kind="nl", group=g[0], group_label=g[1], curve_group=g[2]))
    for f in sorted(SIM.glob("coupon_*_results.json")):
        name = f.name[: -len("_results.json")]
        g = group_of(name)
        if g:
            out.append(dict(uid="sim-" + name, src=name, kind="coupon", group=g[0], group_label=g[1], curve_group=g[2]))
    V = versions([e for e in out if e["kind"] == "nl"])
    for e in out:
        e["version"] = V.get(e["src"])
    out.sort(key=lambda e: (_rank(e["group"]), 0 if e["group"].startswith(BY_NAME) else (e.get("version") or 0), e["src"]))   # groups in GROUP_ORDER, runs by version
    return out


def _refs(curve_group: str) -> list[dict]:
    from fesolver.curves import references
    out = []
    if not curve_group:
        return out
    try:
        R = references(curve_group)
    except Exception:                                   # a category of the user: no experiments of its own
        R = []
    try:                                                # the experiments added in the Experiment tab (wbpipe.experiments)
        from fesolver.curves import load_config
        C = load_config(SIM)
        R = list(R) + [dict(label=C["labels"].get(x["id"], x["label"]), source="test", w=x["w"], F=x["F"]) for x in C["curves"]
                       if x["group"] == curve_group and x["kind"] == "experiment"]
    except Exception:
        pass
    for x in R:
        if x.get("source") in ("test", "atena", "mean") and x.get("F"):
            out.append(dict(label=x["label"], source=x["source"], w=[0.0] + list(map(float, x["w"])), F=[0.0] + [f / 1000.0 for f in x["F"]]))
    return out


EXPERIMENT_SETS = (("wb10_module", "WB1.0 module, tests FOLD-S-24"), ("wb10_assembly", "WB1.0 assembly, tests WB_1 and WB_2 (F with G)"),
                   ("coupon_tension", "coupons in tension"), ("coupon_bending", "coupons in bending"))
#: reference simulations shown in the same box, on their own tick, for a campaign without FE runs of its own yet (user, 29 Nov 2026: "add the
#: curve of the WB2.0 PU from atena"): fesolver.curves.references of the set, source "atena"
REFERENCE_SETS = (("wb20_unit", "WB2.0 periodic unit, ATENA simulation"),)


def experiments() -> list[dict]:
    """Every experiment for the experiments box of the page, independent of the runs (user, 26 Nov 2026: "I need to have this option
    from the experiments, independent of the simulations, so I can activate them"): the built-in tests of each set
    (fesolver.curves.references, source test or mean) and the curves added in the Experiment tab (kind experiment) under the title of
    their group. id, set, set title, label (as the run rows name them, so a box ticks the same curve), w [mm], F [kN] from (0, 0)."""
    from fesolver.curves import load_config, references
    try:
        C = load_config(SIM)
    except Exception:
        C = {"groups": [], "curves": [], "labels": {}}
    titles = dict(EXPERIMENT_SETS); titles.update(REFERENCE_SETS); titles.update({g["id"]: g["title"] for g in C["groups"] if g["id"] not in titles})
    out = []

    def add(gid, x, label):
        w, F = list(map(float, x["w"])), [f / 1000.0 for f in map(float, x["F"])]
        if not w:
            return
        if w[0] > 0:                                                  # the curve from the origin, as the run rows draw it
            w, F = [0.0] + w, [0.0] + F
        out.append(dict(id=x.get("id") or f"test:{gid}:{label}", set=gid, set_title=titles.get(gid, gid), label=label, source=x.get("source", "test"), w=w, F=F))
    for gid, _ in EXPERIMENT_SETS:
        try:
            R = references(gid)
        except Exception:
            R = []
        for x in R:
            if x.get("source") in ("test", "mean") and x.get("F"):
                add(gid, x, x["label"])
    for gid, _ in REFERENCE_SETS:
        try:
            R = references(gid)
        except Exception:
            R = []
        for x in R:
            if x.get("source") == "atena" and x.get("F"):
                add(gid, x, x["label"])
    for x in C["curves"]:
        if x.get("kind") == "experiment":
            add(x["group"], dict(x, source="test"), C["labels"].get(x["id"], x["label"]))
    return out


def _nl(e: dict):
    """result-like dict, meta, skin, steps of a nonlinear run (the steps in equilibrium only)."""
    m = json.loads((SIM / f"{e['src']}_nl_meta.json").read_text())
    c, an = m["curve"], m.get("analysis", {})
    k = float((m.get("case", {}).get("symmetry") or {}).get("factor", 1))      # a symmetric part: its reaction times the parts, as the solver
    idx = [i for i, v in enumerate(c["resid"]) if v <= CONVERGED]
    pick = lambda a: list(a)                                                   # noqa: E731  (all steps: classify() and converged() select)
    r = dict(uid=e["uid"], law={"m7": "m7", "c2": "c2"}.get(an.get("law"), an.get("law")), ok=True,
             curve=dict(w=pick(c["w"]), F_kN=[k * f / 1000.0 for f in pick(c["F"])], resid=pick(c["resid"])),
             limits=dict(eta_c=[x / m["eps_c1"] for x in pick(c.get("eps_c", [0.0] * len(c["F"])))] if m.get("eps_c1") else [0.0] * len(c["F"]),
                         u_r=[x * float(an.get("E_r", 1)) / float(an.get("f_ru", 1)) for x in pick(c.get("eps_r", [0.0] * len(c["F"])))],
                         broken=pick(c.get("broken", [0] * len(c["F"])))), seconds=m.get("seconds", 0))
    return r, m, idx, k


def _element(m: dict) -> dict:
    """The element, mesher and linear solves of a solver run (fesolver.curves.solver_of; user, 21 Nov 2026: "which ones are
    TET10, and HEX, you need to add a tag in the left panel")."""
    from fesolver.curves import solver_of
    return solver_of(m)


def _mesh_fact(m: dict) -> str:
    sv = _element(m)
    n = m.get("elements") or m.get("tets") or "–"
    what = {"Hex20R": "Hex20R (swept)", "Hex20W": "Hex20R (swept, wedge tips)", "Hex20": "Hex20 (swept)", "Hex27": "Hex27 (swept, Q2 3x3x3)", "Hex27W": "Hex27 (swept, Q2, wedge tips)",
            "Hex27T": "Hex27 tailored (Q2, one layer through the thickness, wedge tips, l_e = k x roving spacing)"}.get(sv["element"], "TET10 (Gmsh)")
    return f"{m.get('nodes', '–')} nodes, {n} {what}, l_e {m.get('l_e', 0):g} mm; linear solves {sv['linsolve']}{'' if sv['recorded'] else ' (the default; not in the record)'}"


def _material_facts(m: dict) -> list:
    """The material of a run as the solver used it (user, 29 Nov 2026: "the material parameters should be shown in right side"): the
    analysis record of the meta (its law's values), else the case's material; concrete, then rovings."""
    an, mt = m.get("analysis", {}) or {}, (m.get("case", {}) or {}).get("material", {}) or {}
    g = lambda ka, km=None: an.get(ka, mt.get(km or ka))                      # noqa: E731
    E, nu, ft, fc, GF = g("E", "E_c"), mt.get("nu_c", an.get("nu")), g("f_t", "f_ct"), g("f_c"), g("G_F")
    Er, fru, Aw, Af = g("E_r"), g("f_ru"), g("A_warp"), g("A_weft")
    lx, ly, nL = mt.get("l_x"), mt.get("l_y"), mt.get("n_layers")
    f = lambda v: "–" if v is None else f"{float(v):g}"                        # noqa: E731
    out = []
    if E is not None:
        out += [["concrete $E_c$, $\\nu_c$", f"{f(E)} MPa, {f(nu)}"], ["$f_t$, $f_c$", f"{f(ft)}, {f(fc)} MPa"], ["$G_F$", f"{f(GF)} N/mm"]]
    if Er is not None:
        out += [["rovings $E_r$, $f_{ru}$", f"{f(Er)}, {f(fru)} MPa"], ["$A_\\mathrm{warp}$, $A_\\mathrm{weft}$", f"{f(Aw)}, {f(Af)} mm²"]]
    if lx is not None:
        out += [["$l_x$, $l_y$, $n_L$", f"{f(lx)}, {f(ly)} mm, {f(nL)} layer{'s' if nL and int(nL) > 1 else ''}"]]
    return out


def row(e: dict) -> dict:
    """The row of the page for one solver run."""
    refs = _refs(e["curve_group"])
    if e["kind"] == "nl":
        r, m, idx, k = _nl(e)
        case = m.get("case", {}); p = case.get("parameters", {})
        facts = [["model", f"{case.get('kind', '')}, " + (f"assembly {case.get('assembly')}" if case.get("assembly") else "one module")],
                 ["$a$, $b$, $c$", ", ".join(f"{p.get(q, 0):g}" for q in ("a", "b", "c")) + " mm"], ["γ", f"{p.get('gamma', 0):g} rad"],
                 ["$e_x$, $e_y$, $h$", ", ".join(f"{p.get(q, 0):g}" for q in ("e_x", "e_y", "h")) + " mm"],
                 ["law", f"{ {'m7': 'M7', 'c2': 'Cementitious2'}.get(r['law'], r['law'])}, {m.get('analysis', {}).get('set', '')}"],
                 *_material_facts(m),
                 ["FE mesh", _mesh_fact(m)],
                 ["steps", f"{len(idx)} in equilibrium of {len(m['curve']['F'])}, to w = {m.get('w_imposed', 0):g} mm"],
                 ["FE time", hms(m.get("seconds", 0))]] + ([["symmetry", f"a quarter, force × {k:g}"]] if k != 1 else [])
        if case.get("bolts") or m.get("bolt"):
            facts.append(["bolts", f"{len(m.get('bolts') or [])} bolts, pretension {((m.get('bolt') or {}).get('F_p') or 0) / 1000:g} kN"])
        xlabel = "deflection $w$ [mm]"
        p_ab = (p.get("a"), p.get("b"), p.get("gamma"))
    else:
        R = json.loads((SIM / f"{e['src']}_results.json").read_text()); M = R["meta"]; c = M["curve"]
        idx = [i for i, v in enumerate(c["resid"]) if v <= float(c.get("converged", CONVERGED))]
        pick = lambda a: list(a)                                               # noqa: E731  (all steps: classify() and converged() select)
        rov = M.get("rovings") or {}
        u_r = [max(s) / float(rov.get("f_ru", 1)) for s in pick(rov.get("sig", [[0.0]] * len(c["F"])))] if rov else [0.0] * len(idx)
        r = dict(uid=e["uid"], law=M.get("solver"), ok=True, curve=dict(w=pick(c["w"]), F_kN=[f / 1000.0 for f in pick(c["F"])], resid=pick(c["resid"])),
                 limits=dict(eta_c=[0.0] * len(c["F"]), u_r=u_r, broken=pick(c.get("broken", [0] * len(c["F"])))), seconds=M.get("seconds", 0))
        facts = [["model", f"coupon, {M.get('kind', '')}"], ["law", str(M.get("solver", ""))], ["FE mesh", f"{len(R['nodes'])} surface nodes"],
                 ["steps", f"{len(idx)} in equilibrium of {len(c['F'])}"], ["FE time", hms(M.get("seconds", 0))]]
        xlabel = c.get("xlabel", "deflection $w$ [mm]")
        p_ab = (None, None, None)
        refs = refs or [dict(label=t["name"], source="test", w=[0.0] + list(t["w"]), F=[0.0] + [f / 1000.0 for f in t["F"]]) for t in c.get("tests", [])]
    f = classify(r)
    from .failure import converged
    r = converged(r)[0]                                                        # the chart: the steps in equilibrium only
    law = {"m7": "M7", "c2": "Cem2"}.get(r["law"], str(r["law"]))
    if e["kind"] == "nl":                                                     # its version and what it ran (describe), the file name in the facts
        element = _element(m)["element"]
        what = describe(case, m).split(" · ", 1)                             # the model is in the title of its group: the name starts with what sets it apart
        tag, words = combo_of(e["src"], m)                                   # the solver combination first (D1, K03, cuDSS, CPU)
        name = f"{tag} · " + (f"v{e['version']} · " if e.get("version") else "") + (f"{element} · " if element == "Hex27" else "") + (what[1] if len(what) > 1 else what[0])
        if e["group"].startswith("meshstudy_"):                              # a mesh study: its runs differ only by the element (its tag) and the size
            name = f"$l_e$ {float(case.get('mesh_size', m.get('l_e', 0))):g} mm" + (f", {case.get('layers', 2)} layers" if element != "TET10" else "")
        facts.insert(0, ["run", e["src"]])
        facts.insert(1, ["solver", words])
        device, device_tip = device_of(e["src"], m)
        mdo = case.get("mdo")
        if mdo:                                            # an MDO design (12_MDO mdo_fe_check): its design, its slab, the M-k force of this test
            from .design import design_name
            name = f"{tag} · " + design_name(p.get("a", 0), p.get("b", 0), p.get("gamma", 0)) + f" · GWP {mdo['gwp']:.2f}"
            facts[2:2] = [["MDO", f"round {mdo['round']}, BO run {mdo['trial']}, evaluation {mdo['evaluation']}"],
                          ["slab", f"{mdo['n_x']} × {mdo['n_y']} units, $L_z$ {mdo['L_z']:g} mm, GWP {mdo['gwp']:.2f} kg/m², $u$ = {mdo['u']:.3f}"
                           + ("" if mdo.get("feasible") else " (outside the band)")],
                          ["M-k", f"$F_{{MK}}$ = {mdo['F_MK_kN']:.2f} kN on the span {mdo['span_mm']:.0f} mm"]]
    else:
        mdo = None
        rest = e["src"][len(e["group"]):].strip("_")
        short = {"coupon_tension": "coupon tension", "coupon_bending": "coupon bending"}.get(e["group"], e["group"])
        name = f"{short} {rest.replace('_', ' ') or law}".strip()
        element = "coupon"
        device, device_tip = "CPU", "CPU: the coupon solver on the CPU"
    cv = r["curve"]
    sens = None
    sf = SIM / f"{e['src']}_sensitivity.json"                 # the design sensitivities of a run (fesolver/sensitivity.py, 29 Nov 2026)
    if sf.exists():
        try:
            sens = json.loads(sf.read_text())
        except Exception:
            sens = None
    return dict(uid=e["uid"], name=name, sens=sens, group=e["group"], group_label=e["group_label"], a=p_ab[0], b=p_ab[1], gamma=p_ab[2],
                F_max=float(max(cv["F_kN"])) if cv["F_kN"] else None, M_R=None,
                curve=dict(w=[0.0] + cv["w"], F=[0.0] + cv["F_kN"], resid=[0.0] + cv["resid"]), geom=facts, xlabel=xlabel,
                mode=f["mode"], mode_label=f["label"], law=law, element=element, device=device, device_tip=device_tip,
                fail=dict(label=f["label"], crush_step=f.get("crush_step"), rupture_step=f.get("rupture_step")) if f["mode"] != "n/a" else None,
                refs=refs, ref=None, _r=r,
                mdo=dict(round=int(mdo["round"]), gwp=float(mdo["gwp"]), u=float(mdo["u"]), F_MK=float(mdo["F_MK_kN"]), feasible=bool(mdo.get("feasible", True))) if mdo else None)


def payload(e: dict) -> tuple[dict, list]:
    """The data file of one solver run, in the keys of a pipeline design; and its named boundary conditions."""
    if e["kind"] == "nl":
        r, m, idx, k = _nl(e)
        sk, st = np.load(SIM / f"{e['src']}_nl_skin.npz"), np.load(SIM / f"{e['src']}_nl_steps.npz")
        I = np.asarray(idx, int)
        I = I[I < st["u"].shape[0]]
        u = _z(st["u"][I])
        fields = {key: dict(label=lab, sym=sym, data=_b(_z(st[key][I]), np.float16)) for key, (lab, sym) in FIELDS_NL.items() if key in st.files}
        fields["u"] = dict(label="$|\\mathbf{u}|$ [mm]", sym=False, data=_b(np.linalg.norm(u, axis=2), np.float16))
        nodes, tris, edges = sk["nodes"], sk["tris"], sk["mesh_edges"] if "mesh_edges" in sk.files else np.zeros((0, 2))
        bc = from_entries(m.get("supports", []), m.get("loads", []), sk["nodes"], sk["tris"], sk["tri_module"], sk["tri_facet"])
        rec = {k: SIM / f"{e['src']}_rec_{k}.npz" for k in ("rovings", "cracks", "contact")}     # a run made through wbpipe record
        from .failure import converged
        r = converged(r)[0]; cv = r["curve"]; n = len(I)
        out = dict(uid=e["uid"], w=[0.0] + cv["w"][:n], F=[0.0] + cv["F_kN"][:n], resid=[0.0] + cv["resid"][:n], nodes=_b(nodes, np.float32), tris=_b(tris, np.uint32),
                   edges=_b(edges, np.uint32), u=_b(u, np.float16), fields=fields,
                   limits=dict(eta_c=[0.0] + r["limits"]["eta_c"][:n], u_r=[0.0] + r["limits"]["u_r"][:n], broken=[0] + list(map(int, r["limits"]["broken"][:n])),
                               **{q: float(v) for q, v in (("f_ru", m.get("analysis", {}).get("f_ru")), ("eps_c1", m.get("eps_c1"))) if v}))
        sym = (m.get("case") or {}).get("symmetry")
        if sym and sym.get("x") is not None and sym.get("y") is not None:   # a quarter: its symmetry planes, for the mirror of the view (26 Nov 2026)
            out["symmetry"] = dict(x=float(sym["x"]), y=float(sym["y"]))
        J = np.asarray(I, int)
        sel = lambda a: a[J[J < a.shape[0]]]                                                    # noqa: E731  (the steps in equilibrium)
        if rec["rovings"].exists():
            R = np.load(rec["rovings"])
            out["rov"] = dict(p0=_b(R["p0"], np.float32), p1=_b(R["p1"], np.float32), u0=_b(_z(sel(R["u0"])), np.float16), u1=_b(_z(sel(R["u1"])), np.float16),
                              broken=_b(_z(sel(R["broken"])), np.int8), fields=dict(sigma=dict(label="roving stress σ_r [MPa]", data=_b(_z(sel(R["sigma"])), np.float16)),
                                                                                   eps=dict(label="roving strain ε_r [‰]", data=_b(_z(sel(R["eps"])), np.float16))),
                              breaks_next=breaks_next(R["broken"], I))
        if rec["cracks"].exists():
            C = np.load(rec["cracks"])
            out["cracks"] = dict(x0=_b(C["x0"], np.float32), normal=_b(C["normal"], np.float32), size=_b(C["size"], np.float32),
                                 w=_b(_z(sel(C["w"])), np.float16), du=_b(_z(sel(C["du"])), np.float16),
                                 direction=_b(C["direction"] if "direction" in C.files else np.ones(len(C["x0"]), np.int8), np.int8))
        if rec["contact"].exists():                                                                # the interface: pressure and overlap of every element per step
            K = np.load(rec["contact"])
            from scipy.spatial import cKDTree
            dd, nn = cKDTree(sk["nodes"]).query(K["x"], k=2)                                      # both coincident skin nodes of every interface element
            d, sn = dd[:, 0], nn[:, 0]; sn2 = np.where(dd[:, 1] < 1e-3, nn[:, 1], nn[:, 0])
            T = np.asarray(sk["tris"])
            def tris_of(kind):                                                                    # the skin triangles whose three nodes carry it
                on = np.zeros(len(sk["nodes"]), bool); m = (K["kind"] == kind) & (d < 1e-3); on[sn[m]] = True; on[sn2[m]] = True
                return T[on[T].all(axis=1)]
            out["contact"] = dict(sn=_b(sn, np.uint32), sn2=_b(sn2, np.uint32), kind=_b(K["kind"], np.int8), tris=_b(tris_of(0), np.uint32), btris=_b(tris_of(1), np.uint32),
                                  p=_b(_z(sel(K["p"])), np.float16), ov=_b(_z(sel(K["ov"])), np.float16))
    else:
        R = json.loads((SIM / f"{e['src']}_results.json").read_text()); M = R["meta"]; c = M["curve"]
        idx = [i for i, v in enumerate(c["resid"]) if v <= float(c.get("converged", CONVERGED)) and i < len(R["cases"])]
        cases = [R["cases"][i] for i in idx]
        u = _z(np.array([cs["u"] for cs in cases], np.float32))
        fields = {}
        for key, (lab, sym) in FIELDS_COUPON.items():
            if key in cases[0]["fields"]:
                vals = [cs["fields"][key]["values"] if isinstance(cs["fields"][key], dict) else cs["fields"][key] for cs in cases]
                fields[key] = dict(label=lab, sym=sym, data=_b(_z(np.array(vals, np.float32)), np.float16))
        fields["u"] = dict(label="$|\\mathbf{u}|$ [mm]", sym=False, data=_b(np.linalg.norm(u, axis=2), np.float16))
        out = dict(uid=e["uid"], w=[0.0] + [c["w"][i] for i in idx], F=[0.0] + [c["F"][i] / 1000.0 for i in idx], resid=[0.0] + [c["resid"][i] for i in idx],
                   nodes=_b(R["nodes"], np.float32), tris=_b(R["tris"], np.uint32), edges=_b(R.get("mesh_edges") or np.zeros((0, 2)), np.uint32),
                   u=_b(u, np.float16), fields=fields)
        rv = M.get("rovings")
        if rv:                                                                   # the pieces: end points and their displacements per step
            x0 = np.asarray(rv["x0"], float); du = np.asarray([rv["du"][i] for i in idx], float)
            sig = np.asarray([rv["sig"][i] for i in idx], float); eps = np.asarray([rv["eps"][i] for i in idx], float)
            br = np.asarray([rv["broken"][i] for i in idx], np.int8)
            out["rov"] = dict(p0=_b(x0[:, :3], np.float32), p1=_b(x0[:, 3:], np.float32), u0=_b(_z(du[:, :, :3]), np.float16), u1=_b(_z(du[:, :, 3:]), np.float16),
                              broken=_b(_z(br), np.int8), fields=dict(sigma=dict(label="roving stress σ_r [MPa]", data=_b(_z(sig), np.float16)),
                                                                      eps=dict(label="roving strain ε_r [‰]", data=_b(_z(eps), np.float16))),
                              breaks_next=breaks_next(rv["broken"], idx))
            out["limits"] = dict(eta_c=[0.0] * (len(idx) + 1), u_r=[0.0] + [float(s.max()) / float(rv["f_ru"]) for s in sig], broken=[0] + [int(b.sum()) for b in br],
                                 f_ru=float(rv["f_ru"]))
        cr = M.get("cracks")
        if cr:                                                                   # the plates: dense opening and displacement per step
            P = len(cr["x0"]); W = np.zeros((len(idx), P), np.float32); DU = np.zeros((len(idx), P, 3), np.float32)
            for q, i in enumerate(idx):
                s = cr["steps"][i]; ii = np.asarray(s["i"], int)
                if len(ii):
                    W[q, ii] = s["w"]; DU[q, ii] = np.asarray(s["du"], float).reshape(-1, 3)
            out["cracks"] = dict(x0=_b(cr["x0"], np.float32), normal=_b(cr["n"], np.float32), size=_b(np.asarray(cr["size"], float).max(axis=1), np.float32),
                                 w=_b(_z(W), np.float16), du=_b(_z(DU), np.float16), direction=_b(np.ones(P, np.int8), np.int8))   # the coupons keep direction 1
        c0 = R["cases"][idx[0]] if idx else R["cases"][0]
        bc = from_entries(c0.get("supports", []), c0.get("loads", []), R["nodes"], R["tris"], R["tri_module"], R["tri_facet"])
    from .web import _bc_payload
    out["bc"] = _bc_payload(bc)
    return out, bc["items"]
