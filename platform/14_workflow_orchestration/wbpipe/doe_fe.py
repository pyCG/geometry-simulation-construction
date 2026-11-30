"""The FE campaign of the module surrogate: every row of the DoE (wbpipe.doe) solved with the model of the run WB1.0_module_Hex20R_M7_fast
(version 10 of the WB1.0 module runs, 10_Modeling/simulations: M7 on the swept Hex20R mesh, support lines held in z, imposed displacement,
peak 28.56 kN over its converged steps against 29.9-31.1 kN in the tests FOLD-S-24). User, 19 Nov 2026: "run the DoE for the modules for
the first GP Surrogate"; 22 Nov 2026: "the best one is the Hex20R M7 v10 line held in z imposed with the max F 28.56, run the DOE on it".
The campaigns before it are kept aside: runs/surrogate/fe_Cem2_Hex20W1 (Cem2, Hex20W, one layer); the M7 TET10 one was deleted.

A row is the module E with the reinforcement and the thickenings of 12_MDO (wbpipe.mdo_fe.build_case: n_L full layers on s_W, the strip
on s_F with n_E extra layers, e_h = h_e, h_t), kind TMSE (one module, no bolt holes), and the supports and the load band of the WB2.0
test of the pipeline (wbpipe.geometry.case_of on its geometry) with the supports of v10: the support lines held in z only, the valley
bottom (the edges between the vertices (-e_x, 0, 0), (0, 0, 0), (e_x, 0, 0)) held in x and y. The steps are those of the pilot
(config/pilot_m7.yaml: 0.6 mm steps to 36 mm, stopped at failure); the law LAW, the mesh MESH_KEYS and the size MESH_SIZE are those of v10;
the mesh size times the row's mesh_factor (the noise set).

The sets run in the order the first GP needs them: reference, screening, validation, then fill, test, noise. Every result is one JSON
per row (runs/surrogate/fe/results/<uid>_<key>.json, key = solver settings + fesolver source), so a stopped campaign goes on where it
was. No fields (24 GB free on the disk: about 74 MB per design would fill it): the curve, the limits and the failure only.

    python -m wbpipe doe [--sets reference,screening,validation] [--processes 4] [--threads 2] [--tag A] [--law m7|elastic]
    python -m wbpipe.doe_guard            # the campaign on this Mac: instances added and removed with the free memory
"""
from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path

import pandas as pd

from .paths import PROD
from .timing import hms

ORDER = ("reference", "screening", "validation", "fill", "test", "noise")
#: a thickening thinner than this is left out of the FE model: its solid would be a sliver the mesh of l_e 22.5 mm fills with
#: degenerate elements (band ~0, the M7 fit fails), and it adds next to nothing; the case records the h_e, h_t it built
T_MIN_FE = 2.0
#: the material law of the campaign: M7, as v10
LAW = "m7"
#: the mesh of the campaign, as v10: swept Hex20R, the tips split as before the wedges, two elements through the thickness
MESH_KEYS = {"mesher": "swept", "tips": "split", "layers": 2}
#: the element size of v10, mm
MESH_SIZE = 20.0
#: the name of the model, in the log
MODEL = "M7 Hex20R (v10)"
STAGE = PROD / "runs" / "surrogate" / "fe"
#: the linear DoE (user, 23 Nov 2026: "add the option to run the DOE with concrete linear, everything linear", then "the roving should
#: rupture"): the same rows, mesh, supports, load band and rovings, the concrete linear elastic, the rovings elastic up to f_ru and
#: then broken, small displacements (wbpipe.elastic): k, F_cr, the first rupture F_ru, and the run past it to F_max. Its own folder,
#: so it never mixes with the M7 results.
STAGES = {"m7": STAGE, "elastic": PROD / "runs" / "surrogate" / "fe_elastic"}
MODELS = {"m7": MODEL, "elastic": "linear elastic concrete, Hex20R (v10 mesh), rovings with rupture"}


class _Row:
    """What wbpipe.solver.run_design reads of a design: its uid."""

    def __init__(self, uid: str):
        self.uid = uid


def doe_case(row: dict, solver, name: str, folder: str | None = None, self_weight: bool = True) -> dict:
    """The FE case of one DoE row (see the module docstring). self_weight False: no gravity load (user, 23 Nov 2026, geometry DoE
    "without self-weight", wbpipe.doe_geo)."""
    from .paths import add_thesis_packages
    add_thesis_packages()
    from fesolver.presets import _analysis, wb20_material
    from .design import Design
    from .geometry import case_of
    from .mdo_fe import build_case
    P = dict(a=float(row["a"]), b=float(row["b"]), c=float(row["c"]), gamma=float(row["gamma"]), e_x=float(row["e_x"]), e_y=float(row["e_y"]), h=float(row["h"]))
    s_F, n_E = float(row["s_F"]), int(row["n_E"])
    h_e, h_t = (float(row[k]) if float(row[k]) >= T_MIN_FE else 0.0 for k in ("h_e", "h_t"))
    case = build_case(P, 1, 1, float(row["s_W"]), h_t, float(row["A_f"]), int(row["n_L"]), float(row["L_z"]), "module", name,
                      lambda k: (s_F, n_E, h_e), kind="TMSE", folder=folder or str(STAGE / "cases"))
    design = Design(a=P["a"], b=P["b"], gamma=P["gamma"], e_x=P["e_x"], e_y=P["e_y"], h=P["h"])
    t = case_of(design, solver, name)                         # the WB2.0 test: supports, load band
    f = float(row.get("mesh_factor", 1.0) or 1.0)
    case.update(supports=t["supports"], loads=t["loads"], self_weight=bool(self_weight), mesh_size=round(float(solver.mesh_size) * f, 3))
    case.update(MESH_KEYS)                                    # Hex20R instead of the TET10 of Gmsh
    case["supports"] = v10_supports(case["supports"], design)
    if solver.law != "linear":
        mat = case["material"]
        case["analysis"] = dict(_analysis(mat, solver.law, solver.n_steps, wb20_material()[1]), light=not solver.fields, max_iter=solver.max_iter)
    if solver.law == "elastic":
        case["analysis"]["geometry"] = "linear"               # the rovings rupture at f_ru as in the M7 runs ("rupture": true)
    case["doe"] = {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in row.items() if k in
                   ("set", "seq", "uid", "a", "b", "gamma", "h", "e_x", "e_y", "n_L", "n_E", "A_f", "s_W", "s_F", "h_e", "h_t", "mesh_factor")}
    case["doe"].update(h_e_fe=h_e, h_t_fe=h_t)               # what the FE model holds (T_MIN_FE): the inputs of the surrogate
    return case


def v10_supports(lines: list, design) -> list:
    """The supports of v10 on a DoE module: the support lines of case_of held in z only, and the valley bottom held in x and y (the two
    edges between the vertices at x = -e_x, 0, e_x on y = 0, z = 0), as fesolver.presets.wb10_module holds the WB1.0 module."""
    from fesolver.presets import _vertex
    from .geometry import solid_of
    supports = []
    for line in lines:
        held_in_z = dict(line)
        held_in_z["directions"] = ["z"]
        supports.append(held_in_z)
    module, solid = solid_of(design)                         # the solid whose vertex and facet numbers the case uses
    left = _vertex(solid, (-design.e_x, 0.0, 0.0))
    middle = _vertex(solid, (0.0, 0.0, 0.0))
    right = _vertex(solid, (design.e_x, 0.0, 0.0))
    supports.append(dict(module=0, edge=[left, middle], directions=["x", "y"]))
    supports.append(dict(module=0, edge=[middle, right], directions=["x", "y"]))
    return supports


def solver_settings(processes: int = 4, law: str = LAW):
    """The pilot's solver (config/pilot_m7.yaml) without fields, with the law of the campaign (LAW). The law "elastic": two steps
    of 1 mm (linear up to the first rupture, so two states define every load before it), no growth of w; the run past the
    rupture (wbpipe.elastic.POST_STEPS) stops at the pilot's drop."""
    from .config import load_config
    s = load_config(PROD / "config" / "pilot_m7.yaml").solver
    s = s.model_copy(update=dict(law=law, mesh_size=MESH_SIZE, fields=False, processes=int(processes)))
    if law == "elastic":
        s = s.model_copy(update=dict(n_steps=2, w_imposed=2.0, w_max=0.0))
    return s


def result_key(uid: str, solver, code: str, self_weight: bool = True) -> str:
    s = dict(solver.model_dump()); s.pop("processes"); s.pop("w_max")
    key = dict(uid=uid, solver=s, code=code, case="doe_fe v4 (v10 supports)", mesh=MESH_KEYS, t_min=T_MIN_FE)
    if not self_weight:                                        # the keys of the runs with self-weight stay as they were
        key["self_weight"] = False
    if solver.law == "elastic":                                # the M7 keys stay as they were
        from .elastic import POST_FACTOR, POST_STEPS, PRE_SHARE
        key["elastic"] = dict(version=3, rupture=True, post_steps=POST_STEPS, post_factor=POST_FACTOR, pre_share=PRE_SHARE)
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]


def _slurm_job_running(job: str) -> bool:
    """True while the Slurm job ``job`` is RUNNING (a pending, requeued, preempted or finished job holds nothing)."""
    import subprocess
    try:
        out = subprocess.run(["squeue", "-h", "-j", job, "-o", "%T"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return True                                                  # cannot ask Slurm: keep the claim, never solve a case twice
    state = out.stdout.strip()
    return state == "RUNNING"


def _claim_is_held(text: str) -> bool:
    """Is the claim ``text`` held by a living solver? Claim formats: "host pid job" (since 24 Nov 2026) or "pid" (older)."""
    import os
    import socket
    parts = text.split()
    if len(parts) == 1:                                              # old format: a pid on this machine
        pid = int(parts[0])
        os.kill(pid, 0)                                              # raises ProcessLookupError when the process is gone
        return True
    host = parts[0]
    pid = int(parts[1])
    job = parts[2] if len(parts) > 2 else ""
    my_job = os.environ.get("SLURM_JOB_ID", "")
    if host == socket.gethostname():                                 # this node: the process itself answers
        os.kill(pid, 0)
        return True
    if job == "":                                                    # another machine without Slurm: cannot be checked, keep it
        return True
    if job == my_job:                                                # my own job, but another node: an earlier run of a requeued job
        return False
    return _slurm_job_running(job)                                   # another job on another node: held while that job runs


def _claim(path: Path) -> bool:
    """Take the case for this process (an O_EXCL file "host pid job"), unless a living solver holds it: several DoE instances share
    one campaign, on one machine (wbpipe.doe_guard) or on several cluster nodes (Slurm jobs), and never solve a case twice. A claim
    of another node counts as held while its Slurm job runs; the pid alone cannot be checked there."""
    import os
    import socket
    me = f"{socket.gethostname()} {os.getpid()} {os.environ.get('SLURM_JOB_ID', '')}"
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, me.encode()); os.close(fd)
            return True
        except FileExistsError:
            try:
                if _claim_is_held(path.read_text()):
                    return False                                     # someone else solves it
                path.unlink(missing_ok=True)                         # stale: its process or job is gone, take it over
            except (ValueError, ProcessLookupError, FileNotFoundError):
                path.unlink(missing_ok=True)                         # stale: its process was killed, take it over
            except PermissionError:
                return False
    return False


def _solve_claimed(result: str, claim: str, *args):
    """One case in a worker: None when it is on disk already or another instance holds it, else run_design's result."""
    from .solver import run_design
    if Path(result).exists() or not _claim(Path(claim)):
        return None
    try:
        return run_design(*args)
    except BaseException:
        Path(claim).unlink(missing_ok=True)                          # a crash frees the case for the next instance
        raise


def run_doe(sets=ORDER, processes: int = 4, stage_dir: Path | None = None, doe_csv: Path | None = None, log=print,
            threads: int | None = None, tag: str = "", law: str = LAW, limit: int = 0, self_weight: bool = True) -> pd.DataFrame:
    """Solve the rows of the given sets that are not on disk yet, in the order of ORDER; returns one row per result. Several instances
    may run on one stage at the same time (work/claims): each skips the cases the others hold. ``law`` "m7" (the campaign) or
    "elastic" (everything linear, its own folder STAGES["elastic"]); ``limit`` > 0 runs only that many of the rows still to do."""
    from .doe import load_or_build
    from .solver import solver_code_hash
    if law not in STAGES:
        raise ValueError(f"law {law!r}: one of {', '.join(STAGES)}")
    stage_dir = stage_dir or STAGES[law]
    df = load_or_build(doe_csv or PROD / "runs" / "surrogate" / "doe.csv")
    sets = [s for s in ORDER if s in set(sets)]
    rows = pd.concat([df[df["set"] == s] for s in sets]).to_dict("records")
    solver = solver_settings(processes, law); code = solver_code_hash()
    res_dir = stage_dir / "results"; res_dir.mkdir(parents=True, exist_ok=True)
    work = stage_dir / "work"; work.mkdir(exist_ok=True)
    claims = work / "claims"; claims.mkdir(exist_ok=True)
    big = (work / "too_big.txt").read_text().split() if (work / "too_big.txt").exists() else []
    skip = {u for u in big if big.count(u) >= 2}                   # stopped twice by wbpipe.doe_guard for its memory: left out
    todo, done = [], []
    for r in rows:
        if r["uid"] in skip:
            continue
        f = res_dir / f"{r['uid']}_{result_key(r['uid'], solver, code, self_weight)}.json"
        (done if f.exists() else todo).append((r, f))
    if limit > 0:
        todo = todo[:limit]
    pre = f"[{tag}] " if tag else ""
    log(f"{pre}doe: {len(rows)} rows of {', '.join(sets)}; {len(done)} on disk, {len(todo)} to run ({MODELS[law]}"
        f"{'' if self_weight else ', no self-weight'}, l_e {solver.mesh_size} mm, "
        f"{solver.n_steps} steps to {solver.w_imposed} mm, {processes} processes, fesolver {code})"
        + (f"; left out for their memory: {', '.join(sorted(skip))}" if skip else ""))
    t0 = time.time(); n = 0
    if todo:
        threads = threads or max(1, 10 // processes)
        # a fresh worker per case: a worker that solved ~24 cases held 20 GB (22 Nov 2026, swap at 41 GB of 41)
        with ProcessPoolExecutor(max_workers=processes, max_tasks_per_child=1) as pool:
            futs = {pool.submit(_solve_claimed, str(f), str(claims / r["uid"]), _Row(r["uid"]), solver, str(work), threads, None,
                                partial(doe_case, {k: v for k, v in r.items() if pd.notna(v)}, self_weight=self_weight)): (r, f) for r, f in todo}
            for fut in as_completed(futs):
                r, f = futs[fut]
                res = fut.result()
                if res is None:
                    continue
                n += 1
                out = dict(res, key=f.stem.split("_", 1)[1], fesolver=code, set=r["set"], seq=int(r["seq"]),
                           design=dict({k: r[k] for k in ("a", "b", "gamma", "h", "e_x", "e_y", "n_L", "n_E", "A_f", "s_W", "s_F", "h_e", "h_t", "mesh_factor") if k in r},
                                       **{f"{k}_fe": (float(r[k]) if float(r[k]) >= T_MIN_FE else 0.0) for k in ("h_e", "h_t")}))
                f.write_text(json.dumps(out, indent=1, default=float))
                (claims / r["uid"]).unlink(missing_ok=True)
                if not out["ok"]:
                    state = f"FAILED ({out.get('error', '')[:90]})"
                elif law == "elastic":
                    state = (f"k {out['k_kN_mm']:.3f} kN/mm, F_cr {out['F_cr_kN']:.3f} kN at {out['w_cr_mm']:.3f} mm, first rupture "
                             f"{out['F_ru_kN']:.1f} kN at {out['w_ru_mm']:.1f} mm, F_max {out['F_kN']:.1f} kN at {out['w_mm']:.1f} mm")
                else:
                    state = f"F_max {out['F_kN']:.2f} kN at w {out['w_mm']:.1f} mm"
                left = sum(not g.exists() for _, g in todo)
                log(f"  {pre}[{hms(time.time() - t0)}] {r['set']} {r['uid']}: {state}, {hms(out['seconds'])}; "
                    f"{len(done) + len(todo) - left}/{len(rows)} on disk", flush=True)
    return collect(stage_dir)


def collect(stage_dir: Path = STAGE) -> pd.DataFrame:
    """Every result on disk as a table: set, uid, ok, F_max (F_cr for the law "elastic"), w at it, failed, seconds; k for "elastic"."""
    out = []
    for f in sorted((stage_dir / "results").glob("*.json")):
        r = json.loads(f.read_text())
        row = dict(set=r.get("set"), uid=r["uid"], ok=r["ok"], F_kN=r.get("F_kN"), w_mm=r.get("w_mm"), failed=r.get("failed"), seconds=r.get("seconds"),
                   error=r.get("error", "")[:120])
        if r.get("law") == "elastic":
            row.update(k_kN_mm=r.get("k_kN_mm"), F_cr_kN=r.get("F_cr_kN"), w_cr_mm=r.get("w_cr_mm"), F_ru_kN=r.get("F_ru_kN"), w_ru_mm=r.get("w_ru_mm"))
        out.append(row)
    return pd.DataFrame(out)


def dataset(stage_dir: Path = STAGE, doe_csv: Path | None = None) -> pd.DataFrame:
    """The curve GP's dataset of the campaign (wbpipe.curve_gp.dataset): every DoE row with a result on disk, its h_e and h_t as the FE
    model built them (T_MIN_FE), joined with the numbers of its curve."""
    from .curve_gp import dataset as cg_dataset
    from .doe import load_or_build
    designs = load_or_build(doe_csv or PROD / "runs" / "surrogate" / "doe.csv").copy()
    for k in ("h_e", "h_t"):
        designs[k] = designs[k].where(designs[k] >= T_MIN_FE, 0.0)
    results = [json.loads(f.read_text()) for f in sorted((stage_dir / "results").glob("*.json"))]
    return cg_dataset(designs, results)
