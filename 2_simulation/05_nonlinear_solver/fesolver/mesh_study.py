"""Mesh convergence, run time and element quality of one case on the elements (user, 21 Nov 2026: "Add a mesh convergence
and runtime analysis ... we should be able to visualize also the mesh quality, and which
elements are with low quality. The quality should also compare the 3 meshs and their refinement level"; "Do this for the WB1.0 - Module
only calculating, but it should be possible for all other geometries, assemblies and so on").

A study is one case (any module, assembly or geometry the pre-processing defines) meshed with

    TET10   ten-node tetrahedra: the swept Hex20 columns cut into tetrahedra (case "element": "TET10"; Gmsh until 26 Nov 2026)
    Hex20R  twenty-node hexahedra of the swept mesher, 2x2x2     ("element": "HEX20")
    Hex20W  Hex20R with the sharp triangle tips as wedges           ("HEX20", tips "wedge", 22 Nov 2026)
    Hex27   twenty-seven-node Lagrange hexahedra, 3x3x3            ("HEX27")

at the same element sizes l_e (and the same layers through the thickness for the Hex20 elements); everything else of the case is kept.
For every element and size it keeps

    quality   the scaled Jacobian of every element (fesolver/mesh_quality.py): min, mean, the shares below 0.1 / 0.2 / 0.3, the
              histogram, and the view (skin faces coloured by their element, the edges of the elements below 0.5); cheap, every size;
    run       the full nonlinear run of the case, one after the other in its own process so that the times are those of a run alone:
              through the recorder of the workflow (14_Production wbpipe.record_nl: fields, rovings, cracks, failure; user, 21 Nov 2026:
              "in all runs, you need to save the cracks, the reinforcement, it is the full package"), into simulations/ like every run,
              in the results group "mesh study · <title>" with the tests of the base case. Kept: unknowns, set-up time, the run time and
              the solver time (the run without the step hooks that write the fields and records), Newton iterations, time per
              iteration, the force at the first step and at w_imp/6 and w_imp/3 (in equilibrium), the largest force in equilibrium.

Files: simulations/mesh_studies/<study>/  study.json (the spec and the base case), status.json (percent, stage), quality/<EL>_le<l_e>.json,
runs/<name>_study_case.json, log.txt;
the runs themselves in simulations/meshstudy_<study>_<EL>_le<l_e>_*. Everything is cached: a level is computed again only with --recalculate
or when its case changed.

    python -m fesolver.mesh_study --case simulations/WB1.0_module_Hex20R_Cem2_nl_case.json --study wb10_module \\
        --elements TET10 Hex20R Hex20W --sizes 40 30 20 15 --quality-sizes 40 30 20 15 10
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SIM = ROOT / "simulations"
STUDIES = SIM / "mesh_studies"
PROD = ROOT.parent / "14_Production"                  # the workflow: its recorder (wbpipe.record_nl) keeps rovings, cracks and interface
ELEMENTS = {"TET10": "swept", "Hex20R": "swept", "Hex27": "swept27", "Hex20W": "swept", "Hex20W1": "swept"}    # one mesher since 27 Nov 2026
#: the case keys of an element besides its mesher: Hex20W is Hex20R with the sharp triangle tips as wedges and the cut lines
#: across the tips and the thin crease strips (swept_mesh TIPS, user 22 Nov 2026: "wedge at the 19.4 deg tip")
#: Hex20W1 is Hex20W with ONE element through the thickness (user, 22 Nov 2026: "it would half the dof and calculate faster")
ELEMENT_KEYS = {"TET10": {"element": "TET10"}, "Hex20R": {"element": "HEX20"}, "Hex27": {"element": "HEX27", "n_gauss": 3},
                "Hex20W": {"element": "HEX20", "tips": "wedge"}, "Hex20W1": {"element": "HEX20", "tips": "wedge", "layers": 1}}
TITLES = {"TET10": "ten-node tetrahedra, the swept Hex20 columns cut into tetrahedra", "Hex20R": "twenty-node hexahedra, swept, 2x2x2 Gauss points",
          "Hex27": "twenty-seven-node Lagrange hexahedra (Q2), swept, 3x3x3 Gauss points, true-quadratic hole walls",
          "Hex20W": "twenty-node hexahedra, swept, the sharp tips as wedges and cut lines across the thin cells, 2x2x2 Gauss points",
          "Hex20W1": "Hex20W with one element through the thickness (2 Gauss points through the plate)"}
CONVERGED = 0.10                                     # as fesolver.curves: past this residual a step holds no equilibrium


def hms(s):
    s = int(round(float(s or 0)))
    return "%dh%02dm%02ds" % (s // 3600, s % 3600 // 60, s % 60)


def _tag(l_e):
    return f"le{float(l_e):g}"


def level_name(study, element, l_e):
    return f"meshstudy_{study}_{element}_{_tag(l_e)}"


def group_id(study):
    return f"meshstudy_{study}"


def ensure_group(study, title, refs):
    """The results group of the study (curve_groups.json, the categories of the workflow): "mesh study · <title>", shown with the
    tests and references of ``refs`` (the group of the base case, e.g. wb10_module)."""
    from .curves import load_config, save_config
    c = load_config(SIM)
    g = next((x for x in c["groups"] if x["id"] == group_id(study)), None)
    if g is None:
        g = dict(id=group_id(study)); c["groups"].append(g)
    g["title"] = f"mesh study · {title}"
    if refs:
        g["refs"] = refs
    save_config(SIM, c)


def assign(study, name):
    from .curves import load_config, save_config
    c = load_config(SIM); c["runs"][name] = group_id(study); save_config(SIM, c)


# ---- the mesh of a case (as the Mesh tab of pre-processing: fesolver.server POST /mesh) -----------------------------------------
def case_solids(case):
    from .geometry import apply_lines, assembly_solids, bolt_records, build_module, resolve_instructions   # noqa: F401
    from .real_assembly import case_solids as _cs
    mod = build_module(case.get("parameters"))
    instructions = resolve_instructions(case.get("assembly"))
    solids = apply_lines(_cs(case, mod, case.get("kind", "TMSE"), instructions)[0], case)
    if not case.get("real"):
        bolt_records(mod, case.get("kind", "TMSE"), instructions, solids)
    return mod, solids


def case_mesh(case, lock=None):
    """(mesh, skin, info) of the case with its "mesher" and "mesh_size": the mesh the run builds and the skin the page draws."""
    from .run import mesh_tol, skin_of
    mod, solids = case_solids(case)
    l_e = float(case.get("mesh_size", mod.h))
    from .run import mesh_case, mesh_info
    t0 = time.perf_counter()
    m = mesh_case(case, solids, l_e)                          # the swept mesh with the case's element (Gmsh removed 27 Nov 2026)
    t_mesh = time.perf_counter() - t0
    sk, info = mesh_info(m, case, l_e, t_mesh, {s["index"]: s for s in solids})
    return m, sk, info


# ---- one level: its quality, its run ---------------------------------------------------------------------------------------------
def level_case(base, study, element, l_e):
    c = json.loads(json.dumps(base))
    c.update(name=level_name(study, element, l_e), mesher=ELEMENTS[element], mesh_size=float(l_e))
    c.update(ELEMENT_KEYS.get(element, {}))
    c.setdefault("layers", 2)
    c["analysis"] = dict(c.get("analysis") or {}, light=False)
    for k in ("preset", "title", "note", "source"):
        c.pop(k, None)
    return c


def _hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def quality_level(base, study, element, l_e, folder, recalculate=False):
    """The quality record of one element and size (cached in quality/<EL>_le<l_e>.json)."""
    from .mesh_quality import BINS, quality_view
    f = folder / "quality" / f"{element}_{_tag(l_e)}.json"
    c = level_case(base, study, element, l_e)
    key = _hash({k: v for k, v in c.items() if k not in ("analysis", "name", "loads", "supports")})      # the mesh only
    if f.exists() and not recalculate:
        try:
            r = json.loads(f.read_text())
            if r.get("key") == key:
                return r
        except Exception:
            pass
    t0 = time.perf_counter()
    try:
        m, sk, info = case_mesh(c)
        t1 = time.perf_counter()
        qv = quality_view(m, sk["index"])
        t_q = time.perf_counter() - t1
    except Exception as e:
        r = dict(key=key, element=element, l_e=float(l_e), error=f"{type(e).__name__}: {e}", seconds=time.perf_counter() - t0)
        f.parent.mkdir(parents=True, exist_ok=True); f.write_text(json.dumps(r))
        return r
    # the shares are recomputed from the histogram edges of the full list (the view sends only the elements below 0.5)
    q_all = _quality_values(m)
    ok = np.isfinite(q_all)
    share = {f"{t:g}": float((q_all[ok] < t).mean()) for t in (0.1, 0.2, 0.3, 0.5)}
    count = {f"{t:g}": int((q_all[ok] < t).sum()) for t in (0.1, 0.2, 0.3, 0.5)}
    stats = dict(n=int(ok.sum()), q_min=float(q_all[ok].min()), q_mean=float(q_all[ok].mean()), q_p05=float(np.percentile(q_all[ok], 5)),
                 share_below=share, count_below=count, hist=np.histogram(q_all[ok], BINS)[0].tolist(), bins=BINS)
    view = dict(nodes=np.round(sk["nodes"], 2).tolist(), faces=qv["faces"], face_q=qv["face_q"], poor=qv["poor"],
                edges=np.asarray(sk["mesh_edges"]).tolist() if "mesh_edges" in sk else [])
    r = dict(key=key, element=element, l_e=float(l_e), info=info, stats=stats, view=view, mesh_seconds=float(info.get("seconds", 0.0)),
             quality_seconds=t_q, seconds=time.perf_counter() - t0, computed=time.strftime("%Y-%m-%d %H:%M"))
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(r))
    return r


def _quality_values(m):
    from .mesh_quality import element_quality
    return np.asarray(element_quality(m)[1], float)


def run_level(base, study, element, l_e, folder, recalculate=False, on_progress=None):
    """The full run of one element and size in its own process, through the workflow's recorder (rovings, cracks, interface) when
    14_Production is there, else nlrun; into simulations/ (cached: again only with recalculate or a changed case). Its meta path."""
    runs = folder / "runs"; runs.mkdir(parents=True, exist_ok=True)
    c = level_case(base, study, element, l_e)
    name = c["name"]
    meta, cf = SIM / f"{name}_nl_meta.json", runs / f"{name}_study_case.json"
    assign(study, name)
    if meta.exists() and cf.exists() and not recalculate:
        try:
            if json.loads(cf.read_text()) == c and json.loads(meta.read_text()).get("done"):
                return meta
        except Exception:
            pass
    cf.write_text(json.dumps(c, indent=1))
    for p in SIM.glob(f"{name}_*"):                          # a run again: its old records go
        if p.is_file():
            p.unlink()
    pp = [str(ROOT)] + ([str(PROD)] if (PROD / "wbpipe" / "record_nl.py").exists() else []) + [os.environ.get("PYTHONPATH", "")]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(x for x in pp if x))
    mod = "wbpipe.record_nl" if (PROD / "wbpipe" / "record_nl.py").exists() else "fesolver.nlrun"
    log = open(folder / "log.txt", "a")
    log.write(f"\n==== {time.strftime('%Y-%m-%d %H:%M:%S')} {name} ({mod})\n"); log.flush()
    p = subprocess.Popen([sys.executable, "-m", mod, str(cf), "--out", str(SIM)], cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT)
    st = SIM / f"{name}_status.json"
    while p.poll() is None:
        time.sleep(2.0)
        if on_progress and st.exists():
            try:
                on_progress(float(json.loads(st.read_text()).get("percent", 0.0)))
            except Exception:
                pass
    log.close()
    return meta if meta.exists() else None


# ---- the summary of a study (read from its files; the page asks for it) -------------------------------------------------------------
def _interp(w, F, x):
    w, F = np.asarray(w, float), np.asarray(F, float)
    if len(w) < 1 or x > w[-1] + 1e-9 or x < 0:
        return None
    return float(np.interp(x, np.r_[0.0, w], np.r_[0.0, F]))


def run_summary(meta_path, w_targets):
    m = json.loads(Path(meta_path).read_text())
    c = m.get("curve") or {}
    k = float(((m.get("case") or {}).get("symmetry") or {}).get("factor", 1.0))
    w = np.asarray(c.get("w", []), float); F = k * np.asarray(c.get("F", []), float) / 1e3; res = np.asarray(c.get("resid", []), float)
    it = np.asarray(c.get("iters", []), float)
    ok = res <= CONVERGED
    # the steps in equilibrium, as the results page (wbpipe.failure.converged): a step without is left out, a later one in equilibrium kept
    n_ok = int(np.argmin(ok)) if (~ok).any() else len(ok)          # (and how far the run holds equilibrium without a break)
    wc, Fc = w[ok], F[ok]
    iters = float(it.sum()) if len(it) else None
    total = float(m.get("seconds") or 0.0)
    solve = total - float(m.get("hook_seconds") or 0.0)              # the solver alone: without the step hooks (fields, rovings, cracks)
    return dict(dofs=m.get("dofs"), retained=m.get("retained"), nodes=m.get("nodes"), elements=m.get("elements") or m.get("tets"),
                setup_seconds=m.get("setup_seconds"), seconds=total, solve_seconds=solve, hook_seconds=m.get("hook_seconds"),
                iterations=iters, s_per_iteration=(solve / iters) if iters else None, name=Path(meta_path).name[: -len("_nl_meta.json")],
                steps=len(F), steps_ok=int(ok.sum()), steps_in_equilibrium_from_start=n_ok, w_last_ok=float(wc[-1]) if len(wc) else None,
                K0=float(Fc[0] / wc[0]) if len(wc) and wc[0] > 0 else None,
                F_at={f"{x:g}": _interp(wc, Fc, x) for x in w_targets}, F_max=float(Fc.max()) if len(wc) else None,
                w_at_F_max=float(wc[int(np.argmax(Fc))]) if len(wc) else None, done=bool(m.get("done")), started=m.get("started"),
                linsolve=m.get("linsolve") or "direct", failure=failure_of(m), curve=dict(w=w.round(4).tolist(), F=F.round(4).tolist(), resid=res.round(4).tolist()))


def failure_of(meta):
    """The failure of a run as the results page names it (14_Production wbpipe.failure.classify): rupture, crushing or none, with its label."""
    try:
        if str(PROD) not in sys.path:
            sys.path.insert(0, str(PROD))
        from wbpipe.failure import classify
        m = meta; c, an = m["curve"], m.get("analysis", {})
        k = float(((m.get("case") or {}).get("symmetry") or {}).get("factor", 1))
        n = len(c["F"])
        r = dict(law=an.get("law"), ok=True, curve=dict(w=list(c["w"]), F_kN=[k * f / 1000.0 for f in c["F"]], resid=list(c["resid"])),
                 limits=dict(eta_c=[x / m["eps_c1"] for x in c.get("eps_c", [0.0] * n)] if m.get("eps_c1") else [0.0] * n,
                             u_r=[x * float(an.get("E_r", 1)) / float(an.get("f_ru", 1)) for x in c.get("eps_r", [0.0] * n)],
                             broken=list(c.get("broken", [0] * n))))
        f = classify(r)
        return dict(mode=f["mode"], label=f["label"])
    except Exception as e:
        return dict(mode="n/a", label=f"{type(e).__name__}: {e}")


def w_targets_of(base, spec):
    if spec.get("w_targets"):
        return [float(x) for x in spec["w_targets"]]
    L = [x for x in base.get("loads", []) if x.get("type") == "displacement"]
    w_imp = float((base.get("analysis") or {}).get("w_max") or (np.abs(np.asarray(L[0].get("u", L[0].get("value", [0, 0, 0])), float)).max() if L else 0.0) or 12.0)
    n = int((base.get("analysis") or {}).get("n_steps", 30))
    return [round(w_imp / n, 4), round(w_imp / 6, 4), round(w_imp / 3, 4)]


def summary(study, studies=STUDIES):
    folder = Path(studies) / study
    spec = json.loads((folder / "study.json").read_text())
    base = spec["case"]
    wt = spec.get("w_targets_used") or w_targets_of(base, spec)
    levels = []
    for el in spec["elements"]:
        for l_e in sorted(set(spec.get("quality_sizes", []) + spec.get("sizes", [])), reverse=True):
            q = folder / "quality" / f"{el}_{_tag(l_e)}.json"
            meta = SIM / f"{level_name(study, el, l_e)}_nl_meta.json"
            row = dict(element=el, l_e=float(l_e), run_planned=float(l_e) in [float(x) for x in spec.get("sizes", [])])
            if q.exists():
                try:
                    r = json.loads(q.read_text())
                    row["quality"] = {k: r.get(k) for k in ("stats", "info", "mesh_seconds", "quality_seconds", "error", "computed")}
                except Exception as e:
                    row["quality"] = dict(error=str(e))
            if meta.exists():
                try:
                    row["run"] = run_summary(meta, wt)
                except Exception as e:
                    row["run"] = dict(error=str(e))
            st = SIM / f"{level_name(study, el, l_e)}_status.json"
            if st.exists() and not (row.get("run") or {}).get("done"):
                try:
                    row["status"] = json.loads(st.read_text())
                except Exception:
                    pass
            levels.append(row)
    status = {}
    if (folder / "status.json").exists():
        try:
            status = json.loads((folder / "status.json").read_text())
        except Exception:
            pass
    return dict(study=study, title=spec.get("title", study), elements=spec["elements"], sizes=spec.get("sizes", []), quality_sizes=spec.get("quality_sizes", []),
                w_targets=wt, levels=levels, status=status, created=spec.get("created"), law=(base.get("analysis") or {}).get("law"),
                model=spec.get("model", ""), element_titles=TITLES)


def listing(studies=STUDIES):
    out = []
    for f in sorted(Path(studies).glob("*/study.json")):
        try:
            s = json.loads(f.read_text())
            st = json.loads((f.parent / "status.json").read_text()) if (f.parent / "status.json").exists() else {}
            out.append(dict(study=f.parent.name, title=s.get("title", f.parent.name), created=s.get("created"), state=st.get("state", "?"),
                            percent=st.get("percent"), stage=st.get("stage"), elements=s["elements"], sizes=s.get("sizes", []), quality_sizes=s.get("quality_sizes", [])))
        except Exception:
            continue
    return out


# ---- the study: quality of every level first (cheap), then the runs one after the other ---------------------------------------------
def run_study(base, study, elements=("TET10", "Hex20R"), sizes=(40, 30, 20, 15), quality_sizes=None, runs=True, recalculate=False,
              title=None, model=None, w_targets=None, studies=STUDIES):
    folder = Path(studies) / study; folder.mkdir(parents=True, exist_ok=True)
    quality_sizes = list(quality_sizes or sizes)
    base = {k: v for k, v in base.items() if k not in ("mesher", "mesh_size")}
    spec = dict(study=study, title=title or study, model=model or "", elements=list(elements), sizes=[float(x) for x in sizes] if runs else [],
                quality_sizes=[float(x) for x in quality_sizes], case=base, created=time.strftime("%Y-%m-%d %H:%M"))
    if w_targets:
        spec["w_targets"] = list(w_targets)
    spec["w_targets_used"] = w_targets_of(base, spec)
    (folder / "study.json").write_text(json.dumps(spec, indent=1))
    if runs:
        from .curves import GROUPS
        ensure_group(study, spec["title"], base.get("preset") if base.get("preset") in GROUPS else None)
    t0 = time.time()
    status = dict(state="running", percent=0.0, stage="", started=t0, pid=os.getpid())
    qjobs = [(el, s) for el in elements for s in sorted(quality_sizes, reverse=True)]
    rjobs = [(el, s) for s in sorted(spec["sizes"], reverse=True) for el in elements] if runs else []   # coarse to fine, the elements side by side
    W_Q, W_R = 1.0, 20.0                                                   # the weight of a quality level against a run in the percent
    total = W_Q * len(qjobs) + W_R * len(rjobs)
    done = 0.0

    def put(**kw):
        status.update(kw, elapsed=time.time() - t0)
        (folder / "status.json").write_text(json.dumps(status))

    try:
        for el, s in qjobs:
            put(stage=f"quality: {el}, l_e = {s:g} mm", percent=100 * done / total)
            r = quality_level(base, study, el, s, folder, recalculate)
            print(f"quality {el:6s} l_e {s:5g}: " + (r.get("error") or f"{r['stats']['n']} elements, q_min {r['stats']['q_min']:.3f}, mean {r['stats']['q_mean']:.3f}, "
                                                     f"below 0.2 {100 * r['stats']['share_below']['0.2']:.2f} %, {hms(r['seconds'])}"), flush=True)
            done += W_Q
        for el, s in rjobs:
            lab = f"run: {el}, l_e = {s:g} mm"
            put(stage=lab, percent=100 * done / total)
            d0 = done
            mp = run_level(base, study, el, s, folder, recalculate,
                           on_progress=lambda p, lab=lab, d0=d0: put(stage=f"{lab} ({p:.0f} %)", percent=100 * (d0 + W_R * p / 100) / total))
            done += W_R
            if mp:
                r = run_summary(mp, spec["w_targets_used"])
                print(f"run {el:6s} l_e {s:5g}: {r['retained']} unknowns, run {hms(r['seconds'])}, solver {hms(r['solve_seconds'])}, {r['iterations']:.0f} iterations, "
                      f"F_max {r['F_max']} kN", flush=True)
            else:
                print(f"run {el:6s} l_e {s:5g}: failed, see log.txt", flush=True)
        put(state="done", stage="done", percent=100.0)
    except BaseException as e:
        put(state="failed" if not isinstance(e, KeyboardInterrupt) else "stopped", stage=f"{type(e).__name__}: {e}")
        raise
    return summary(study, studies)


def main(argv=None):
    ap = argparse.ArgumentParser(description="mesh convergence, run time and element quality on TET10, Hex20R, Hex20W and Hex27")
    ap.add_argument("--case", required=True, help="the case (a <name>_nl_case.json, current_model.json, any case of pre-processing)")
    ap.add_argument("--study", required=True)
    ap.add_argument("--title")
    ap.add_argument("--model", default="")
    ap.add_argument("--elements", nargs="+", default=list(ELEMENTS))
    ap.add_argument("--sizes", nargs="+", type=float, default=[40, 30, 20, 15])
    ap.add_argument("--quality-sizes", nargs="+", type=float)
    ap.add_argument("--w-targets", nargs="+", type=float)
    ap.add_argument("--no-runs", action="store_true", help="the quality only")
    ap.add_argument("--recalculate", action="store_true", help="every level again, not from the cache")
    a = ap.parse_args(argv)
    base = json.loads(Path(a.case).read_text())
    for el in a.elements:
        if el not in ELEMENTS:
            raise SystemExit(f"element {el}: one of {', '.join(ELEMENTS)}")
    run_study(base, a.study, a.elements, a.sizes, a.quality_sizes, runs=not a.no_runs, recalculate=a.recalculate, title=a.title, model=a.model,
              w_targets=a.w_targets)


if __name__ == "__main__":
    main()
