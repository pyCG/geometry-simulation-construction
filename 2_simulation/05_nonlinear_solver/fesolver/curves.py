"""Force against deflection of the runs and of what they are compared with, for the panel *Compare curves* of the
post-processing (user, 16 Nov 2026: "we should be able to compare the curves from different runs and also with the
experimental if its available").

Every curve is {id, label, group, source, w [mm], F [N]} and, for a run, the residual of each step (a step above
``CONVERGED`` holds no equilibrium and is drawn hollow). The group says what the curve belongs to, so that a run is shown
with its own tests:

  wb10_module     tests WB1, WB2, WB3 of FOLD-S-24 (KMD1 against the LVDT at midspan, unloading cycles removed,
                  outputs/wb10_module.tests), the ATENA run of the deck WB1.0/wb_module.gid (its monitors), and the runs of
                  this solver on the deck's own mesh (outputs/wb10_module/<law>.json)
  wb20_module     the ATENA run 000 of the WCCM campaign (the WB2.0 module, its monitor); no tests of a WB2.0 module yet
  coupon_tension  the tension tests LC3-2 to LC3-5 and their mean, the elongation of the 300 mm gauge length
  coupon_bending  the three-point bending tests LC3-1, LC3-3, LC3-5 and their mean

These four are the default groups. The user defines the groups on the page (edit(): add, rename, delete, assign a run,
import an experiment or a simulation from a file, remove it), kept in <out_dir>/curve_groups.json.

listing(out_dir): the groups in their order with their titles, the runs of the folder that have a curve (nonlinear runs of
nlrun, the coupon runs) with their group, and the experiments and simulations of every group. The curve of a coupon run is
read once from its results record and kept as <name>_curve.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CONVERGED = 0.10                    # as coupon_html: past this residual the force of a step is not in equilibrium
STOP_AFTER = 8                      # as nlrun: a streak of this many steps without equilibrium ends the curve (the run stops there since 16 Nov 2026)


def trim(rec, n=STOP_AFTER, lim=CONVERGED):
    """The curve up to the first streak of n steps in a row without equilibrium: those steps and the rest are dropped, and
    rec["cut"] says how many and why; then every step without equilibrium that a step in equilibrium follows (rec["dropped"]) (user, 16 Nov 2026: "remove the last part of the curve when you have many steps that does
    not converge")."""
    r = rec.get("resid") or []
    for i in range(len(r) - n + 1):
        if all(x > lim for x in r[i:i + n]):
            k = len(r) - i
            rec.update(w=rec["w"][:i], F=rec["F"][:i], resid=r[:i], cut=dict(steps=k, after=i, reason=f"the last {k} steps without equilibrium (residual above {100 * lim:g} %, {n} or more in a row) are not drawn"))
            break
    # a step without equilibrium that a later step in equilibrium follows is not drawn either (user, 16 Nov 2026: "remove the points that did not
    # converge, if you find later equilibrium"); those at the end, with no equilibrium after them, stay and are drawn hollow
    r = rec.get("resid") or []
    if r:
        last_ok = max((j for j, x in enumerate(r) if x <= lim), default=-1)
        keep = [j for j, x in enumerate(r) if x <= lim or j > last_ok]
        if len(keep) < len(r):
            rec["dropped"] = len(r) - len(keep)
            for key in ("w", "F", "resid"):
                rec[key] = [rec[key][j] for j in keep]
    return rec
GROUPS = {"wb10_module": "WB1.0 module", "wb10_assembly": "WB1.0 assembly", "wb20_module": "WB2.0 module", "coupon_tension": "tension coupon", "coupon_bending": "bending coupon"}
LAWS = {"c2": "Cementitious2", "m7": "M7"}


def solver_of(meta):
    """The element, mesher and linear solves of a nonlinear run from its meta (user, 21 Nov 2026: "you need to show clearly which
    solver it uses"). A record without "element" (every run before the swept Hex20 path) is Gmsh TET10; a record without "linsolve"
    (every run before 21 Nov 2026) ran the default, the direct Cholesky factorisation, as no stored case set analysis.solver.linsolve.
    Returns dict(element: the short tag of the legends, mesher, linsolve, recorded: whether the linear solves are in the record)."""
    meta = meta or {}
    el = meta.get("element") or "TET10"
    tag = {"HEX27": "Hex27", "HEX20": "Hex20R" if int(meta.get("n_gauss") or 2) == 2 else "Hex20"}.get(el, "TET10")
    if el in ("HEX20", "HEX27") and meta.get("tips") == "wedge":        # the sharp tips as wedges (swept_mesh TIPS, 22 Nov 2026)
        tag = f"{tag}W" if el == "HEX27" else "Hex20W"
    if el == "HEX27" and meta.get("mesh_profile") == "tailored":      # the tailored mesh (fesolver/tailored_mesh.py, 28 Nov 2026)
        tag = "Hex27T"
    mesher = {"HEX27": "swept Lagrange hexahedra (Q2)", "HEX20": "swept hexahedra"}.get(el, "Gmsh tetrahedra")
    case_ls = (((meta.get("case") or {}).get("analysis") or {}).get("solver") or {}).get("linsolve")
    ls = meta.get("linsolve") or case_ls or "direct"
    return dict(element=tag, mesher=mesher, linsolve="Newton-Krylov (AMG)" if ls == "krylov" else "direct Cholesky",
                recorded=bool(meta.get("linsolve") or case_ls))


def _thin(w, F, n=200):
    w, F = np.asarray(w, float), np.asarray(F, float); k = max(1, len(w) // n)
    return dict(w=np.round(w[::k], 4).tolist(), F=np.round(F[::k], 2).tolist())


def _group_of(name, case=None, kind=None):
    if case and case.get("preset") in GROUPS:
        return case["preset"]
    if kind and "coupon" in kind:
        return "coupon_" + kind.split()[0]
    for g in GROUPS:
        if name.lower().startswith(g.replace("_module", "").replace("wb10", "wb1.0").replace("wb20", "wb2.0")) or name.startswith(g):
            return g
    return None


def run_curve(out_dir, name):
    """The curve of a run of the folder, or None for a run without one (a linear run)."""
    out = Path(out_dir)
    nl = out / f"{name}_nl_meta.json"
    if nl.exists():
        m = json.loads(nl.read_text()); c = m.get("curve") or {}
        if not c.get("F"):
            return None
        an, case = m.get("analysis", {}), m.get("case", {})
        k = float((case.get("symmetry") or {}).get("factor", 1))              # a symmetric part (the quarter of an assembly): its reaction times the parts
        return dict(id="run:" + name, name=name, label=name, group=_group_of(name, case), source="run", law=LAWS.get(an.get("law"), an.get("law")), seconds=m.get("seconds"),
                    w=list(map(float, c["w"])), F=[k * float(f) for f in c["F"]], resid=list(map(float, c.get("resid", []))),
                    done=bool(m.get("done")), steps=int(m.get("n_steps", len(c["F"]))), solver=solver_of(m), **({"symmetry_factor": k} if k != 1 else {}))
    cf, rf = out / f"{name}_curve.json", out / f"{name}_results.json"
    if cf.exists() and (not rf.exists() or cf.stat().st_mtime >= rf.stat().st_mtime):
        return json.loads(cf.read_text())
    if not rf.exists():
        return None
    meta = json.loads(rf.read_text()).get("meta", {})
    c = meta.get("curve")
    if not meta.get("coupon") or not c:
        return None
    rec = dict(id="run:" + name, name=name, label=name, group=_group_of(name, kind=meta.get("kind")), source="run", law=meta.get("solver"),
               w=list(map(float, c["w"])), F=list(map(float, c["F"])), resid=list(map(float, c.get("resid", []))), done=True, steps=len(c["F"]))
    cf.write_text(json.dumps(rec))
    return rec


def atena_monitor(path, disp="DISP-Z", force="REACTION"):
    """(w [mm], F [N]) of an ATENA monitor file (csv export of AtenaStudio): the blocks ``disp`` [m] and ``force`` [MN] of its
    monitor set, both negative downward, step 0 without a reaction (0); w = -1000 x, F = -1e6 R."""
    import re
    out, cur = {}, None
    for line in Path(path).read_text(errors="ignore").splitlines():
        m = re.search(r"Data for the monitored output: (.*?) at Monitor", line)
        if m:
            cur = m.group(1).strip(); out[cur] = []; continue
        p = [x.strip() for x in line.split(";")]
        if cur in (disp, force) and len(p) >= 4 and re.match(r"^\d+$", p[0]):
            out[cur].append(0.0 if p[3] in ("NaN", "") else float(p[3]))
    n = min(len(out[disp]), len(out[force]))
    return (-1000.0 * np.asarray(out[disp][:n])).tolist(), (-1.0e6 * np.asarray(out[force][:n])).tolist()


def references(group):
    """The tests and the reference runs of a group."""
    out = []
    if group == "wb10_module":
        sys.path.insert(0, str(ROOT / "outputs"))
        try:
            import wb10_module as W
            for k, (w, F, _) in W.tests().items():
                out.append(dict(id=f"test:{group}:{k}", label=f"experiment {k} (FOLD-S-24)", group=group, source="test", **_thin(w, 1e3 * np.asarray(F))))
            a = W.atena()
            out.append(dict(id=f"atena:{group}", label="ATENA simulation, deck wb_module.gid", group=group, source="atena", **_thin(a["w"], 1e3 * np.asarray(a["F"]))))
            for law in ("c2", "m7"):
                f = ROOT / "outputs" / "wb10_module" / f"{law}.json"
                if f.exists():
                    d = json.loads(f.read_text())
                    out.append(dict(id=f"deck:{group}:{law}", label=f"{LAWS[law]} simulation on the ATENA mesh (wb10_module.py)", group=group, source="deckrun",
                                    resid=list(map(float, d.get("resid", []))), w=list(map(float, d["w"])), F=(1e3 * np.asarray(d["F"], float)).tolist()))
        except Exception as e:                                    # the test files live outside 10_Modeling
            out.append(dict(id=f"err:{group}", label=f"experiments not readable: {e}", group=group, source="error", w=[], F=[]))
    elif group == "wb10_assembly":
        f = ROOT.parent / "09_Experimental" / "WB1.0" / "Assembly" / "Output" / "assembly_tests_Fw.json"
        if f.exists():
            T = json.loads(f.read_text())
            for k in ("WB_1", "WB_2"):
                out.append(dict(id=f"test:{group}:{k}", label=f"experiment {k} (F with G, midspan)", group=group, source="test", w=T[k]["w"], F=(1e3 * np.asarray(T[k]["F"])).tolist()))
        else:
            out.append(dict(id=f"err:{group}", label="experiments not found: run the cells of WB_1_assembly_test.ipynb", group=group, source="error", w=[], F=[]))
    elif group == "wb20_module":
        sys.path.insert(0, str(ROOT / "legacy_fea" / "scripts"))
        try:
            import damage_steps as ds
            R = ds.atena_run("000", ROOT / "atena" / "WCCM2026_runs", "WCCM")
            out.append(dict(id=f"atena:{group}", label="ATENA simulation, WCCM run 000", group=group, source="atena", **_thin(R["w"], 1e3 * np.asarray(R["F"]))))
        except Exception as e:
            out.append(dict(id=f"err:{group}", label=f"ATENA run 000 not readable: {e}", group=group, source="error", w=[], F=[]))
    elif group == "wb20_unit":                                    # the WB2.0 periodic unit in ATENA (user, 29 Nov 2026: "add the curve of the WB2.0 PU from
        f = ROOT / "atena" / "WCCM2026_runs" / "ATENA_monitors" / "WCCM_Assembly_Unit.csv"   # atena"): its monitors DISP-Z [m] and REACTION [MN]
        try:                                                     # at monitor set 2, both negative downward, read as the WCCM notebook reads them
            w, F = atena_monitor(f, "DISP-Z", "REACTION")         # (01_plot_read_atena_monitors.ipynb: x -1000, the reaction as it is, no factor)
            out.append(dict(id=f"atena:{group}", label="ATENA simulation, WB2.0 periodic unit (WCCM_Assembly_Unit, NL 1, t 15 mm)", group=group,
                            source="atena", w=w, F=F))
        except Exception as e:
            out.append(dict(id=f"err:{group}", label=f"ATENA periodic unit not readable: {e}", group=group, source="error", w=[], F=[]))
        f = ROOT / "atena" / "WCCM2026_runs" / "ATENA_monitors" / "WCCM_000.csv"   # the module of the same unit, WCCM run 000 (NL 1, t 15 mm), as the
        try:                                                     # WCCM notebook draws it beside the unit (user, 29 Nov 2026: "did you also add the
            w, F = atena_monitor(f, "DISP", "REACTION")           # WCCM_000? not the 010")
            out.append(dict(id=f"atena:{group}:wccm000", label="ATENA simulation, WB2.0 module (WCCM run 000, NL 1, t 15 mm)", group=group,
                            source="atena", w=w, F=F))
        except Exception as e:
            out.append(dict(id=f"err:{group}:wccm000", label=f"WCCM run 000 not readable: {e}", group=group, source="error", w=[], F=[]))
    elif group in ("coupon_tension", "coupon_bending"):
        from .coupon_html import tests
        for t in tests(group.split("_")[1], 300.0):
            out.append(dict(id=f"test:{group}:{t['name']}", label=("mean of the experiments" if t.get("mean") else f"experiment {t['name']}"), group=group,
                            source="mean" if t.get("mean") else "test", w=t["w"], F=t["F"]))
    return out


# ---- the groups the user defines: simulations/curve_groups.json ---------------------------------------------------------
# {"groups": [{"id", "title"}], "runs": {run name: group id or ""}, "curves": [{"id", "group", "kind": "experiment" | "simulation",
#  "label", "w", "F" [N], "file"}]}. The built-in groups (GROUPS) are the defaults: their titles can be changed, their
# experiments and simulations come with them. A run goes to the group the file names, else to the group of its preset, else
# to no group ("").

def config_path(out_dir):
    return Path(out_dir) / "curve_groups.json"


def load_config(out_dir):
    f = config_path(out_dir); c = json.loads(f.read_text()) if f.exists() else {}
    c.setdefault("groups", [dict(id=k, title=t) for k, t in GROUPS.items()]); c.setdefault("runs", {}); c.setdefault("curves", [])
    c.setdefault("labels", {}); c.setdefault("axes", {}); c.setdefault("hidden", [])   # hidden: built-in curves taken off the list (their data stays)                   # the names the user gives the curves, the titles of the axes per set of groups
    return c


def save_config(out_dir, c):
    f = config_path(out_dir); tmp = f.with_suffix(".tmp"); tmp.write_text(json.dumps(c, indent=1)); tmp.replace(f)


def _slug(title, taken):
    import re
    base = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_") or "group"; k, s = base, 2
    while k in taken:
        k, s = f"{base}_{s}", s + 1
    return k


def edit(out_dir, action, **a):
    """One change of the groups: add (title), rename (id, title), delete (id, an empty group only), assign (run, group),
    import (group, kind, label, w, F, file), remove (id of an imported curve), label (id, label: the name of a curve),
    axis (key, x and/or y: the titles of the axes of a set of groups; $...$ is set in italic as in LaTeX). Returns the listing."""
    c = load_config(out_dir); G = {g["id"]: g for g in c["groups"]}
    if action == "add":
        t = str(a.get("title", "")).strip()
        if not t:
            raise ValueError("give the group a title")
        c["groups"].append(dict(id=_slug(t, set(G)), title=t))
    elif action == "rename":
        t = str(a.get("title", "")).strip()
        if a.get("id") not in G or not t:
            raise ValueError("no such group, or an empty title")
        G[a["id"]]["title"] = t
    elif action == "delete":
        g = a.get("id"); L = listing(out_dir)
        if any(r["group"] == g for r in L["runs"]) or any(x["group"] == g for x in c["curves"]) or (g in GROUPS and references(g)):
            raise ValueError("the group still holds curves: move or remove them first")
        c["groups"] = [x for x in c["groups"] if x["id"] != g]
    elif action == "assign":
        g = a.get("group") or ""
        if g and g not in G:
            raise ValueError(f"no group {g!r}")
        c["runs"][str(a["run"])] = g
    elif action == "import":
        g, w, F = a.get("group"), list(map(float, a.get("w") or [])), list(map(float, a.get("F") or []))
        if g not in G or len(w) != len(F) or len(w) < 2:
            raise ValueError("an imported curve needs a group and at least two points of w and F")
        kind = "experiment" if a.get("kind") == "experiment" else "simulation"
        cid = "imp:" + _slug(f"{g}_{a.get('label') or 'curve'}", {x["id"][4:] for x in c["curves"]})
        c["curves"].append(dict(id=cid, group=g, kind=kind, label=str(a.get("label") or a.get("file") or "curve"), w=w, F=F, file=a.get("file", ""),
                                **{k: a[k] for k in ("object", "note", "added") if a.get(k)}))        # object: module | assembly | specimen (the Experiment tab)
    elif action == "label":                                               # the name of a curve in the legend and the menu; empty: its own name again
        t = str(a.get("label", "")).strip()
        if t:
            c["labels"][str(a["id"])] = t
        else:
            c["labels"].pop(str(a["id"]), None)
    elif action == "axis":                                                # the title of an axis for the groups on the chart; empty: the default
        ax = c["axes"].setdefault(str(a.get("key") or "default"), {})
        for z in ("x", "y"):
            if z in a:
                t = str(a[z]).strip()
                ax.update({z: t}) if t else ax.pop(z, None)
    elif action == "remove":
        c["curves"] = [x for x in c["curves"] if x["id"] != a.get("id")]
    elif action == "hide":                                                # a built-in experiment or simulation off the list
        if a.get("id") and a["id"] not in c["hidden"]:
            c["hidden"].append(str(a["id"]))
    elif action == "unhide":                                              # back on the list: one id, or every hidden curve of a group
        g = a.get("group"); c["hidden"] = [i for i in c["hidden"] if i != a.get("id") and not (g and i.split(":")[1:2] == [g])]
    else:
        raise ValueError(f"unknown action {action!r}")
    save_config(out_dir, c)
    return listing(out_dir)


def listing(out_dir):
    out = Path(out_dir); runs = []; c = load_config(out)
    names = sorted({p.name[: -len("_nl_meta.json")] for p in out.glob("*_nl_meta.json")} | {p.name[: -len("_results.json")] for p in out.glob("*_results.json")})
    for n in names:
        try:
            r = run_curve(out, n)
        except Exception:
            r = None
        if r:
            trim(r)
            r["label"] = c["labels"].get(r["id"], r["label"])
            tag = (r.get("solver") or {}).get("element")
            if tag:                                                               # every run's legend starts with its element (21 Nov 2026)
                import re
                r["label"] = f"[{tag}] " + re.sub(rf"\b{re.escape(tag.split()[0])}(\s*p\s*=\s*2)?\b\s*", "", r["label"], count=1, flags=re.I).strip()
            if r.get("seconds"):                                                  # how long the run took, in every legend (user, 17 Nov 2026)
                sec = int(round(float(r["seconds"])))
                t = "%dh%02dm%02ds" % (sec // 3600, sec % 3600 // 60, sec % 60)
                if t not in r["label"]:                                           # a label renamed on the page may carry it already
                    r["label"] += ", " + t
            if n in c["runs"]:
                r["group"] = c["runs"][n] or None
            if r["group"] == "wb10_assembly" and not r.get("plus_G"):                # the tests of the assembly plot F with G (the weights at w = 0): the run as F + G
                G = 1e3 * float(json.loads((ROOT.parent / "09_Experimental" / "WB1.0" / "Assembly" / "Output" / "assembly_tests_Fw.json").read_text()).get("G", 0.0))
                r.update(w=[0.0] + list(r["w"]), F=[G] + [f + G for f in r["F"]], resid=[0.0] + list(r.get("resid") or []), plus_G=G, label=r["label"] + " (+ G)")
            runs.append(r)
    ids = [g["id"] for g in c["groups"]]
    refs = {g: (references(g) if g in GROUPS else []) for g in ids}
    hidden = {}
    for g in refs:
        hidden[g] = [x["id"] for x in refs[g] if x["id"] in c["hidden"]]
        refs[g] = [x for x in refs[g] if x["id"] not in c["hidden"]]
    for x in c["curves"]:
        if x["group"] in refs:
            refs[x["group"]].append(dict(x, source="test" if x["kind"] == "experiment" else "imported", imported=True))
    for R in refs.values():
        for x in R:
            x["label"] = c["labels"].get(x["id"], x["label"])
            if x.get("resid"):
                trim(x)
    return dict(runs=runs, references=refs, groups={g["id"]: g["title"] for g in c["groups"]}, order=ids, converged=CONVERGED, config=str(config_path(out)),
                axes=c["axes"], hidden=hidden)


RUN_FILES = ("_results.json", "_explorer.html", "_nl_meta.json", "_nl_steps.npz", "_nl_skin.npz", "_nl_case.json", "_nl_input.json",
             "_nl.log", "_nl_joints.json", "_status.json", "_curve.json")


def remove_run(out_dir, name):
    """A run out of the folder: its files (exactly these suffixes, so that WB1_Cem2 never takes WB1_Cem2_app with it) moved to
    <out_dir>/_removed/<name>_<time>/, where they can be taken back; its group entry dropped. Returns the listing."""
    import shutil, time
    out = Path(out_dir); files = [out / (name + s) for s in RUN_FILES if (out / (name + s)).exists()]
    if not files:
        raise ValueError(f"no run {name!r} in {out}")
    dest = out / "_removed" / f"{name}_{time.strftime('%Y%m%d-%H%M%S')}"; dest.mkdir(parents=True, exist_ok=True)
    for f in files:
        shutil.move(str(f), dest / f.name)
    c = load_config(out); c["runs"].pop(name, None); save_config(out, c)
    return listing(out)
