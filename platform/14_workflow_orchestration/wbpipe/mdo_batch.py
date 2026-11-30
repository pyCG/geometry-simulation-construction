"""The MDO's designs as full FE simulations of the single module, in rounds MDO_0, MDO_1, ... (the WB-Workflow's MDO tab: "simulate designs").

User, 27 Nov 2026: "We could run all the simulations in FE for the single module, just to verify the relation between the M-K and the
single module capacity ... Then we just simulate the pareto designs", "run it on Engaging", "extract all fields cracks, rovings, failures,
everything, as it I was running them on the WB-Workflow", "Create a design tag for them in WB-workflow and group them for MDO_0, MDO_1,
MDO_2", "use M7 Hex27", "run the m7 30mm hex27", and "You should use the WB-workflow app for that, not the tokens" -> this module behind
the MDO tab's dialog (wbpipe/app.py /mdo_batch/*), the CLI in 12_MDO/scripts/mdo_fe_check.py.

A round: a source of designs (a surrogate run of 12_MDO/scripts/mdo_surrogate.py, or the genetic algorithm's passing designs within a share
of the best GWP) -> one case per buildable design: the module E with the MDO's reinforcement as it is built (the common extra layers k of the
uniform reinforcement on their strip thickening e_h_of(k), the web thickening h_t, the tuned s_F, s_W, A_f, one full layer), on the WB2.0
module test of the DoE (wbpipe.doe_fe.doe_case), M7 on the swept Hex27 mesh, all fields, the M-k force of the same test beside it (F_MK)
-> the setup of every case checked here (dry: run_nl up to the solve) -> the cluster (mdo_sync.sh up, sharded sbatch on a preemptable
partition, a row in the jobs ledger) -> the finished runs fetched into the solver's simulations/, where the results page groups them as MDO_<round>.
Files: <stage 08>/output/MDO_FE/MDO_<round>/{state.json, designs.csv, dry.csv, cases/, runs/, logs/}.
In this repository the MDO scripts (12_MDO of the thesis) belong to stage 08; without them this module is not used. The cluster is set by
WBPIPE_CLUSTER_HOST (an ~/.ssh/config alias, placeholder cluster-login) and WBPIPE_REMOTE_TREE (the tree there, relative to home).
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import MDO, MODELING, PHD, PROD, PROD_REL, RUNS
from .timing import hms

OUT = MDO / "output" / "MDO_FE"
ELEMENT = dict(mesher="swept27", element="HEX27", layers=2)   # as WB1.0_module_Hex27_M7_fast (user: "use M7 Hex27")
MESH = 30.0                                                   # [mm] (user: "run the m7 30mm hex27")
BAND_MIN = 1.0                                                # [mm] fesolver.nlrun.laws_of: sliver cells (band ~0 at the h_t prisms) get the M7 law of 1 mm
MESH_TOL = 0.02                                               # [mm] fesolver.run.mesh_tol: overlaps up to 0.2 mm pass (h_t prisms touch the module to ~0.16 mm)
BO, GA = "Bayesian optimisation (GP)", "MDO optimiser on M-k"
LEDGER = RUNS / "jobs_ledger.md"                               # the thesis keeps one ledger of every cluster job; here beside the runs
HOST = __import__("os").environ.get("WBPIPE_CLUSTER_HOST", "cluster-login")
REMOTE = __import__("os").environ.get("WBPIPE_REMOTE_TREE", "wbpipe_mdo")    # the tree on the cluster, relative to home
MDO_REL = MDO.relative_to(PHD).as_posix()


def _ms():
    """12_MDO's mdo_surrogate (the runs of the surrogate and of the genetic algorithm)."""
    p = str(MDO / "scripts")
    if p not in sys.path:
        sys.path.insert(0, p)
    import mdo_surrogate as ms
    return ms


def round_dir(rnd: int) -> Path:
    return OUT / f"MDO_{rnd}"


def state(rnd: int) -> dict:
    f = round_dir(rnd) / "state.json"
    return json.loads(f.read_text()) if f.exists() else {}


def _save_state(rnd: int, **kw) -> dict:
    s = dict(state(rnd), round=rnd, **kw)
    round_dir(rnd).mkdir(parents=True, exist_ok=True)
    (round_dir(rnd) / "state.json").write_text(json.dumps(s, indent=1, default=str))
    return s


def rounds() -> list[dict]:
    """The rounds made so far, with what they hold."""
    out = []
    for d in sorted(OUT.glob("MDO_*"), key=lambda p: int(p.name.split("_")[1]) if p.name.split("_")[1].isdigit() else 0):
        if d.name.split("_")[1].isdigit():
            k = int(d.name.split("_")[1])
            out.append(dict(state(k), round=k, cases=len([p for p in (d / "cases").glob("MDO_*.json")]) if (d / "cases").exists() else 0))
    return out


def next_round() -> int:
    R = [r["round"] for r in rounds()]
    return max(R) + 1 if R else 0


# --------------------------------------------------------------------------------------------------------- the sources of designs
def sources() -> list[dict]:
    """What can be simulated: each surrogate run (its buildable designs), and the genetic algorithm's passing designs within 1, 5, 10 %."""
    ms = _ms()
    f = ms.OUT / "runs.csv"
    if not f.exists():
        return []
    runs = pd.read_csv(f)
    best = float(runs.loc[runs["feasible"], "gwp"].min())
    out = []
    for t, g in runs[runs["method"] == BO].groupby("trial"):
        b = g[g["built"]]
        out.append(dict(id=f"bo{int(t)}", kind="bo", trial=int(t), n=int(b["x"].nunique()), label=f"surrogate run {int(t)}: its {b['x'].nunique()} buildable "
                        f"designs ({int(g['feasible'].sum())} pass), best GWP {g.loc[g['feasible'], 'gwp'].min():.2f}"))
    ga = runs[(runs["method"] == GA) & runs["feasible"]].copy()
    ga["slab"] = ms.slab_ids(ga)                          # designs that differ only in the limits n_E, h_e are the same slab: simulated once
    for w in (0.01, 0.05, 0.10):
        q = ga[ga["gwp"] <= best * (1 + w)]
        out.append(dict(id=f"ga{int(w * 100)}", kind="ga", within=w, n=int(q["slab"].nunique()), label=f"genetic algorithm: its {q['slab'].nunique()} "
                        f"different passing slabs within {w * 100:g} % of the best GWP {best:.2f} ({q['x'].nunique()} designs)"))
    return out


def _rows(src: dict) -> pd.DataFrame:
    ms = _ms()
    runs = pd.read_csv(ms.OUT / "runs.csv")
    if src["kind"] == "bo":
        t = runs[(runs["method"] == BO) & (runs["trial"] == int(src["trial"])) & runs["built"]]
    elif src["kind"] == "ga":
        best = float(runs.loc[runs["feasible"], "gwp"].min())
        t = runs[(runs["method"] == GA) & runs["feasible"] & (runs["gwp"] <= best * (1 + float(src["within"])))].copy()
        t["slab"] = ms.slab_ids(t)
        t = t.sort_values("evaluation").drop_duplicates("slab")            # one design per different slab
    else:
        raise ValueError(f"unknown source {src}")
    return t.sort_values("evaluation").drop_duplicates("x")


def designs(src: dict) -> pd.DataFrame:
    """The designs of a source with everything the FE case needs, from the MDO evaluation of each design again (the stored runs keep only
    part of it): geometry, the common extra layers k, their strip thickening, h_t, s_F, s_W, A_f, and the MDO's M-k of the full module's
    cut (M_R) with that reinforcement."""
    ms = _ms()
    sc, sp = ms.mdo()
    rows = []
    for rec in _rows(src).to_dict("records"):
        x = np.array([int(v) for v in rec["x"].split(",")])
        r = sp.decode(x)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            row = sc.evaluate(dict(r))
        if row.get("status") != "ok":
            continue
        n_mods = [int(v) for v in str(row["n_mods"]).split(";")]
        s_mods = [float(v) for v in str(row["s_mods"]).split(";")]
        n = int(row["n_y"])
        if len(set(n_mods)) != 1 or len(set(s_mods)) != 1:
            raise RuntimeError(f"design {rec['x']}: modules differ ({n_mods}, {s_mods}); the MDO is not on the uniform reinforcement")
        k, s_F = n_mods[n], s_mods[n]
        d = dict(x=rec["x"], evaluation=int(rec["evaluation"]), feasible=bool(rec["feasible"]), gwp=float(row["gwp"]), u=float(rec["util"]),
                 a=float(row["a"]), b=float(row["b"]), c=float(row["c"]), gamma=float(row["gamma"]), e_x=float(row["e_x"]), e_y=float(row["e_y"]),
                 h=float(row["h"]), L_z=float(row["L_z"]), n_x=int(row["n_x"]), n_y=n, n_L=1, n_E=int(k), A_f=float(sc.area_factor(row)),
                 s_W=float(sc.web_spacing(row)), s_F=float(s_F), h_e=float(sc.e_h_of(r, k)), h_t=float(sc.facet_thickening(row)),
                 module_kg=float(row["module_kg"]))
        sec, m = sc.module_section(dict(r), True, k)                       # M_R of the full module's cut, as the MDO computes it
        mk = sc.with_spacing(sec, r, s_F, s_e=s_F).moment_curvature(m, n_k=100)
        d.update(M_R_Nmm=float(mk["M_R"]), width_mm=float(sec.width))
        rows.append(d)
    return pd.DataFrame(rows)


def f_mk(d: dict, L: float) -> float:
    """The M-k force of the module test: the module a simply supported beam of span L = 2|y_H| under two loads F/2 at y = +-e_y,
    M = F a / 2 + G L / 8 at mid-span, a = L/2 - e_y (wbpipe.mk_features.mk_design) -> F = 2 (M_R - M_g) / a [kN]."""
    a = L / 2.0 - d["e_y"]
    return 2.0 * (d["M_R_Nmm"] - d["module_kg"] * 9.81 * L / 8.0) / a * 1e-3


# --------------------------------------------------------------------------------------------------------- the cases
def run_name(rnd: int, d: dict) -> str:
    """MDO_<round>_a…-b…-g…_<uid6>: the WB-Workflow design name (γ written g in a file name) and the DoE uid of the 13 inputs."""
    from .design import design_name
    from .doe import uid
    return f"MDO_{rnd}_" + design_name(d["a"], d["b"], d["gamma"]).replace("γ", "g") + "_" + uid(d)[:6]


def make_case(d: dict, rnd: int, src: dict, mesh: float, folder: Path) -> dict:
    """The full-field WB-Workflow case of one design (see the module text); its bars beside it, named relative to the case."""
    from . import mdo_fe
    from .design import Design
    from .doe_fe import doe_case, solver_settings
    from .mk_features import span_of
    mdo_fe.HT_CONVEX = True                                # the h_t of a non-convex face as one prism per triangle; loose pieces dropped
    solver = solver_settings(processes=1, law="m7").model_copy(update=dict(mesh_size=float(mesh), fields=True))
    name = run_name(rnd, d)
    case = doe_case(dict(d, set=f"MDO_{rnd}", seq=int(d["evaluation"]), mesh_factor=1.0), solver, name, folder=str(folder))
    case.pop("tips", None)
    case.update(ELEMENT)
    case.update(mesh_size=float(mesh), mesh_tol=MESH_TOL)
    case["analysis"].update(light=False, device="cpu", band_min=BAND_MIN)      # as a WB-Workflow run (record_case): all fields, every step
    case["bars_file"] = Path(case["bars_file"]).name     # resolved next to the case (the job runs in the case folder)
    L = span_of(Design(a=d["a"], b=d["b"], gamma=d["gamma"], e_x=d["e_x"], e_y=d["e_y"], h=d["h"]))
    case["mdo"] = dict(round=rnd, source=src.get("id"), trial=src.get("trial"), x=d["x"], evaluation=int(d["evaluation"]), feasible=bool(d["feasible"]),
                       gwp=d["gwp"], u=d["u"], n_x=int(d["n_x"]), n_y=int(d["n_y"]), L_z=d["L_z"], M_R_Nmm=d["M_R_Nmm"], span_mm=L,
                       F_MK_kN=f_mk(d, L), element=ELEMENT["element"], mesh_size=float(mesh))
    case.pop("doe", None)
    return case


class _SetupDone(Exception):
    pass


def dry(name: str, rnd: int) -> dict:
    """The whole setup of fesolver.nlrun.run_nl for one case (geometry, mesh, M7 fit, supports, ties, contact), stopped where the nonlinear
    solve would start: what would fail on the cluster at setup is caught here, in seconds."""
    import tempfile
    from .paths import add_thesis_packages
    add_thesis_packages()
    from fesolver import nonlinear as nl
    from fesolver.nlrun import run_nl
    folder = round_dir(rnd) / "cases"
    case = json.loads((folder / f"{name}.json").read_text())
    case["bars_file"] = str(folder / case["bars_file"])
    orig = nl.solve

    def stop(*a, **k):
        raise _SetupDone()
    nl.solve = stop
    t0 = time.time()
    try:
        with warnings.catch_warnings(), tempfile.TemporaryDirectory() as tmp:
            warnings.simplefilter("ignore")
            run_nl(case, tmp, verbose=False)
        return dict(name=name, ok=False, error="run_nl ended without reaching the solve", seconds=time.time() - t0)
    except _SetupDone:
        return dict(name=name, ok=True, seconds=time.time() - t0)
    except Exception as e:
        return dict(name=name, ok=False, error=f"{type(e).__name__}: {e}"[:300], seconds=time.time() - t0)
    finally:
        nl.solve = orig


def _dry_worker(a):
    return dry(*a)


def build(rnd: int, src: dict, mesh: float = MESH, processes: int = 4, progress=lambda n, N, msg: None) -> dict:
    """A round: the designs of src -> the cases (round_dir/cases), every case's setup checked (dry); a case whose build or setup fails is
    removed (designs.csv keeps its error). Returns the summary, also in state.json."""
    import multiprocessing as mp
    from .paths import add_thesis_packages
    add_thesis_packages()
    t0 = time.time()
    progress(0, 1, "the designs of the source, evaluated again by the MDO")
    D = designs(src)
    folder = round_dir(rnd) / "cases"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, d in enumerate(D.to_dict("records")):
        progress(i, 2 * len(D), f"case {i + 1} of {len(D)}")
        r = dict(d)
        try:
            case = make_case(d, rnd, src, mesh, folder)
            (folder / f"{case['name']}.json").write_text(json.dumps(case))
            r.update(name=case["name"], F_MK_kN=case["mdo"]["F_MK_kN"], span_mm=case["mdo"]["span_mm"], built=True)
        except Exception as e:
            r.update(built=False, error=f"{type(e).__name__}: {e}"[:300])
        rows.append(r)
    T = pd.DataFrame(rows)
    names = list(T.loc[T["built"], "name"])
    progress(len(D), 2 * len(D), f"checking the setup of {len(names)} cases ({processes} at a time)")
    with mp.get_context("spawn").Pool(processes) as pool:
        Dr = pd.DataFrame(pool.map(_dry_worker, [(n, rnd) for n in names], chunksize=1))
    Dr.to_csv(round_dir(rnd) / "dry.csv", index=False)
    bad = set(Dr.loc[~Dr["ok"], "name"]) if len(Dr) else set()
    for n in bad:
        for f in (folder / f"{n}.json", folder / f"{n}_bars.npz"):
            f.unlink(missing_ok=True)
    T["setup_ok"] = T["name"].isin(set(Dr.loc[Dr["ok"], "name"])) if len(Dr) else False
    T.to_csv(round_dir(rnd) / "designs.csv", index=False)
    s = _save_state(rnd, source=src, mesh=float(mesh), element=ELEMENT["element"], law="M7", built_at=time.strftime("%Y-%m-%d %H:%M"),
                    designs=len(T), built=int(T["built"].sum()), ready=int(T["setup_ok"].sum()), seconds=time.time() - t0,
                    failed=T.loc[~T["setup_ok"], ["x", "gwp", "error"]].fillna("").to_dict("records") if "error" in T else [])
    return s


# --------------------------------------------------------------------------------------------------------- the cluster
def _run(cmd, timeout=600, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, **kw)


def engaging_ok() -> bool:
    """True when this machine can reach the cluster without a password (the ControlMaster of an ssh login with two factors)."""
    try:
        return _run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", HOST, "true"], timeout=30).returncode == 0
    except Exception:
        return False


LOGIN = f"The cluster needs your login first: run  ssh {HOST}  in a terminal (the ControlMaster connection then holds)."


def submit(rnd: int, shards: int = 4, par: int = 16, partition: str = "preemptable", hours: int = 8) -> dict:
    """The ready cases of a round to the cluster: the tree and the cases synced (mdo_sync.sh up), the runs that failed before cleared, one job
    per shard (every shards-th case, par runs at a time, requeued when preempted; finished runs are skipped), a row in the jobs ledger."""
    if not engaging_ok():
        raise RuntimeError(LOGIN)
    r = _run(["bash", str(PROD / "cluster" / "mdo_sync.sh"), "up"], timeout=3600, cwd=str(PHD), env=dict(__import__("os").environ, ROUND=str(rnd), HOST=HOST, REMOTE=REMOTE))
    if r.returncode != 0:
        raise RuntimeError("sync to the cluster failed: " + (r.stderr or r.stdout)[-400:])
    Rr = f"~/{REMOTE}/{MDO_REL}/output/MDO_FE/MDO_{rnd}/runs"
    cmd = (f"mkdir -p {Rr}; for f in {Rr}/*/done.txt; do [ -f $f ] && ! grep -q '^0 ' $f && rm -rf $(dirname $f); done; "
           f"cd ~/{REMOTE}/{PROD_REL}/cluster; for k in $(seq 0 {shards - 1}); do sbatch --parsable -p {partition} --requeue -c 64 --mem=240G "
           f"-t {hours:02d}:00:00 --export=ALL,ROUND={rnd},SHARD=$k,NSHARD={shards},PAR={par} mdo_record.sh; done")
    r = _run(["ssh", HOST, cmd], timeout=120)
    jobs = re.findall(r"^(\d+)$", r.stdout, re.M)
    if not jobs:
        raise RuntimeError("sbatch failed: " + (r.stderr or r.stdout)[-400:])
    st = state(rnd)
    with open(LEDGER, "a") as fh:
        fh.write(f"| {', '.join(jobs)} | WB-Workflow MDO tab (wbpipe.mdo_batch) | MDO_{rnd}: {st.get('ready')} single modules of {st.get('source', {}).get('id')} "
                 f"as full WB-Workflow runs, M7 {st.get('element')} l_e {st.get('mesh')}, CPU, {shards} shards x {par} runs; tree ~/{REMOTE} | "
                 f"{partition} 64 cores, --requeue, {hours} h | submitted {time.strftime('%d %b %Y %H:%M')} |\n")
    return _save_state(rnd, jobs=jobs, submitted=time.strftime("%Y-%m-%d %H:%M"), partition=partition)


def status(rnd: int) -> dict:
    """The round on the cluster: its jobs (state) and its runs (started, finished, finished well); and the runs fetched here."""
    st = state(rnd)
    here = len(list((MODELING / "simulations").glob(f"MDO_{rnd}_*_nl_steps.npz")))
    out = dict(round=rnd, state=st, fetched=here, engaging=None)
    if not engaging_ok():
        out["engaging"] = dict(login=False, note=LOGIN)
        return out
    Rr = f"~/{REMOTE}/{MDO_REL}/output/MDO_FE/MDO_{rnd}/runs"
    jobs = ",".join(st.get("jobs") or []) or "0"
    cmd = (f"echo JOBS; squeue -h -j {jobs} -o '%i %T %M' 2>/dev/null; echo RUNS; ls {Rr} 2>/dev/null | wc -l; ls {Rr}/*/done.txt 2>/dev/null | wc -l; "
           f"grep -l '^0 ' {Rr}/*/done.txt 2>/dev/null | wc -l")
    r = _run(["ssh", HOST, cmd], timeout=60).stdout
    j, rest = r.split("RUNS")
    nums = [int(v) for v in rest.split()[:3]] + [0, 0, 0]
    out["engaging"] = dict(login=True, jobs=[ln.split() for ln in j.replace("JOBS", "").strip().splitlines() if ln.strip()],
                           started=nums[0], finished=nums[1], ok=nums[2])
    return out


def fetch(rnd: int) -> dict:
    """The finished runs of a round from the cluster into the solver's simulations/ (mdo_sync.sh down: hard links, no second copy)."""
    if not engaging_ok():
        raise RuntimeError(LOGIN)
    r = _run(["bash", str(PROD / "cluster" / "mdo_sync.sh"), "down"], timeout=7200, cwd=str(PHD), env=dict(__import__("os").environ, ROUND=str(rnd), HOST=HOST, REMOTE=REMOTE))
    if r.returncode != 0:
        raise RuntimeError("sync from the cluster failed: " + (r.stderr or r.stdout)[-400:])
    n = len(list((MODELING / "simulations").glob(f"MDO_{rnd}_*_nl_steps.npz")))
    return _save_state(rnd, fetched=n, fetched_at=time.strftime("%Y-%m-%d %H:%M"))
