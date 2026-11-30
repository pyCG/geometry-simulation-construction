"""Stage 2 on a Slurm cluster (plan J1; RWTH CLAIX-2023 by default, MIT Engaging by config/pilot_m7_engaging.yaml): the designs not on disk yet become one Slurm array job, one task per design.

Every array task runs what the local executor runs for one design (solver.run_design, then solver.record) and writes the result file
of that design into the batch (runs/<run>/slurm/<batch>/out/<uid>_<key>.json), its fields where the local executor puts them
(runs/<run>/solver/fields/<uid>/). collect copies the result files into runs/<run>/solver/results/ under the same names, so the next
`python -m wbpipe run` finds every design on disk and MDO, web page and report run as after a local solve.

The cache is the one of the local executor (solver.plan: key = design, solver settings, fesolver hash; stamps of geometry, mesh,
solver and material): a design on disk is never submitted, nor one that waits in a submitted batch without its result yet.
A task checks that the code it runs has the fesolver hash and case rule of the submit; if not, it stops without a result (the tree
on the cluster, or the image, is another version).

    python -m wbpipe submit config/pilot_m7_claix.yaml              # writes runs/<run>/slurm/<batch>/, prints sbatch and rsync lines
    python -m wbpipe submit config/smoke.yaml --fake                # the array tasks here, one after the other (SLURM_ARRAY_TASK_ID set)
    python -m wbpipe submit config/pilot_m7_claix.yaml --no-dry-run # on the login node: sbatch it
    python -m wbpipe task runs/<run>/slurm/<batch>/tasks.json       # one array task (what the job script calls)
    python -m wbpipe collect runs/<run> [--finish]                  # results into solver/results/ [and the rest of the chain]

Layout of a batch: tasks.json (designs, keys, stamps, solver settings), job.sh (the sbatch script), transfer.sh (rsync lines for
the copy node), logs/%A_%a.out (one per task), out/ (one result per task), job.json (the submission: job id, time).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .config import PipelineConfig, Solver
from .design import Design
from .paths import PHD, PROD, RUNS

#: what the job needs of the tree (the Dockerfile's COPY list): the packages the stages call and the pipeline
TREE = ("01_Symmetric_Waterbomb/pyproject.toml", "01_Symmetric_Waterbomb/waterbomb", "10_Modeling/fesolver",
        "10_Modeling/outputs/module_calibration.py", "10_Modeling/outputs/material_equivalence.json",
        "10_Modeling/outputs/module_calibration_m7.json", "10_Modeling/outputs/point_identification.json",
        "12_MDO/scripts/0000_MAIN_CONTROL.py", "14_Production/pyproject.toml", "14_Production/wbpipe", "14_Production/config")


class SolverPending(RuntimeError):
    """The solver stage waits for a Slurm batch: collect its results, then run again."""

    def __init__(self, batch: Path, n: int):
        super().__init__(f"{n} designs in Slurm batch {batch}")
        self.batch, self.n = batch, n


def valid_designs(run_dir: Path) -> list[Design]:
    """The valid designs of the geometry stage, in its order (as pipeline.stage_solver reads them)."""
    import pandas as pd
    df = pd.read_csv(run_dir / "geometry" / "designs.csv")
    return [Design(a=r.a, b=r.b, gamma=r.gamma, e_x=r.e_x, e_y=r.e_y, h=r.h) for r in df[df["valid"]].itertuples()]


def _batches(run_dir: Path) -> list[Path]:
    return sorted(p.parent for p in (run_dir / "slurm").glob("*/tasks.json"))


def in_flight(run_dir: Path) -> set[tuple[str, str]]:
    """(uid, key) of the tasks of submitted batches (job.json) that have no result yet: still queued or running."""
    out = set()
    for b in _batches(run_dir):
        if not (b / "job.json").exists():
            continue
        for t in json.loads((b / "tasks.json").read_text())["tasks"]:
            if not (b / "out" / f"{t['uid']}_{t['key']}.json").exists():
                out.add((t["uid"], t["key"]))
    return out


def _rel(run_dir: Path) -> str:
    return f"runs/{run_dir.name}"


def job_script(cfg: PipelineConfig, run_dir: Path, batch: str, n: int, local: bool = False) -> str:
    """The sbatch script of a batch of n designs. local: the same script for this machine (fake mode): the tree here, this
    interpreter, no image, no setup lines."""
    s = cfg.executor.slurm
    bdir = run_dir / "slurm" / batch
    if local:
        root, base = str(PHD), str(bdir)                            # absolute: the run may live outside 14_Production/runs
    else:
        root, base = s.root.rstrip("/"), f"{_rel(run_dir)}/slurm/{batch}"
    L = [f"#!{s.shell}",
         f"### wbpipe solver stage: run {cfg.name}, batch {batch}, {n} designs, one array task each (law {cfg.solver.law}, "
         f"l_e {cfg.solver.mesh_size:g} mm). Written by python -m wbpipe submit; submit from {root}/14_Production.",
         f"#SBATCH --job-name=wbpipe-{cfg.name}-{batch}",
         f"#SBATCH --array=0-{n - 1}" + (f"%{s.max_parallel}" if s.max_parallel else ""),
         f"#SBATCH --partition={s.partition}"]
    if s.account:
        L.append(f"#SBATCH --account={s.account}")
    if s.gpus:
        L.append(f"#SBATCH --gres=gpu:{s.gpu_type + ':' if s.gpu_type else ''}{s.gpus}")
    L += [f"#SBATCH --cpus-per-task={s.cpus_per_task}", "#SBATCH --ntasks=1", f"#SBATCH --time={s.time}"]
    if s.mem:
        L.append(f"#SBATCH --mem={s.mem}")
    L += [f"#SBATCH --output={base}/logs/%A_%a.out", "",
          "set -e",
          'TASK=${SLURM_ARRAY_TASK_ID:?not a Slurm array task}',
          f"NT=${{SLURM_CPUS_PER_TASK:-{s.cpus_per_task}}}",
          "export NUMBA_NUM_THREADS=$NT OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT MKL_NUM_THREADS=$NT MPLBACKEND=Agg"]
    if not local:
        L += [f'mkdir -p "{root}/.numba_cache"']
        for m in s.modules:
            L.append(f"module load {m}")
        L += list(s.setup)
    L += [f'cd "{root}/14_Production"',
          f'echo "wbpipe {cfg.name} batch {batch}: task $TASK of {n} on $(hostname), $NT threads, $(date)"']
    tasks = f"{base}/tasks.json"
    if local:
        L.append(f'"{sys.executable}" -m wbpipe task "{tasks}"')
    elif s.image:
        binds = f'--bind "{root}:/phd"' if s.bind_tree else f'--bind "{root}/14_Production/runs:/phd/14_Production/runs"'
        L += ["export APPTAINERENV_NUMBA_CACHE_DIR=/numba_cache",
              f'apptainer run{" --nv" if s.gpus else ""} {binds} --bind "{root}/.numba_cache:/numba_cache" --pwd /phd/14_Production '
              f'"{s.image}" task "{tasks}"']
    else:
        L += [f'export NUMBA_CACHE_DIR="{root}/.numba_cache"', f'{s.python} -m wbpipe task "{tasks}"']
    return "\n".join(L) + "\n"


def transfer_lines(cfg: PipelineConfig, run_dir: Path, batch: str) -> str:
    """rsync lines for the copy node: the tree and the batch up, the results and fields down."""
    s = cfg.executor.slurm
    rel = _rel(run_dir)
    up = " ".join(TREE) + f" 14_Production/{rel}/slurm/{batch}"
    L = ["#!/bin/sh",
         f"# run {cfg.name}, batch {batch}: rsync over {s.copy_host}"
         + (" (copy23-1.hpc.itc.rwth-aachen.de)" if s.copy_host == "claix-copy" else "") + f". Run from {PHD}.",
         f"R=$(ssh {s.copy_host} 'echo {s.root}')        # PhD/ on the cluster, its variables expanded there",
         f'ssh {s.copy_host} "mkdir -p $R"',
         "# 1. the code and the batch up (the job runs this tree; with an image and bind_tree the image gives only the environment)",
         f'cd "{PHD}" && rsync -azR --exclude __pycache__ --exclude "*.pyc" {up} {s.copy_host}:"$R"/',
         "# 2. submit on the login node; the job id kept here (job.json: the batch counts as in flight, its designs are not sent again)",
         f"J=$(ssh {s.ssh_host} 'cd {s.root}/14_Production && sbatch --parsable {rel}/slurm/{batch}/job.sh') && "
         f"echo \"{{\\\"job_id\\\": \\\"$J\\\"}}\" > \"{PROD}/{rel}/slurm/{batch}/job.json\" && echo \"job $J\"",
         f"ssh {s.ssh_host} 'squeue --me'                     # its state; sacct -j <jobid> once it ran",
         "# 3. the results back (the batch: logs and result files; the fields of the designs)",
         f'cd "{PROD}" && rsync -az {s.copy_host}:"$R"/14_Production/{rel}/slurm/{batch}/ {rel}/slurm/{batch}/']
    if cfg.solver.fields:
        L.append(f'cd "{PROD}" && rsync -az {s.copy_host}:"$R"/14_Production/{rel}/solver/fields/ {rel}/solver/fields/')
    L += ["# 4. here: the results into solver/results/, then the rest of the chain",
          f'cd "{PROD}" && python -m wbpipe collect {rel} --finish']
    return "\n".join(L) + "\n"


def write_batch(cfg: PipelineConfig, run_dir: Path, todo: list, code: str, local: bool = False) -> Path:
    """tasks.json, job.sh, transfer.sh of the designs in todo (solver.plan); the batch id is the hash of its tasks."""
    tasks = [dict(index=i, uid=d.uid, key=f.stem.split("_", 1)[1], design=dict(a=d.a, b=d.b, gamma=d.gamma, e_x=d.e_x, e_y=d.e_y, h=d.h),
                  stamps=st) for i, (d, f, st) in enumerate(todo)]
    solver = cfg.solver.model_dump()
    batch = hashlib.sha256(json.dumps([[t["uid"], t["key"]] for t in tasks], sort_keys=True).encode()).hexdigest()[:8]
    bdir = run_dir / "slurm" / batch
    (bdir / "logs").mkdir(parents=True, exist_ok=True); (bdir / "out").mkdir(exist_ok=True)
    (bdir / "logs" / ".keep").touch()                                   # Slurm does not create the log folder
    (bdir / "tasks.json").write_text(json.dumps(dict(run=cfg.name, batch=batch, written=time.strftime("%Y-%m-%d %H:%M:%S"), fesolver=code,
                                                     material=cfg.material.preset, solver=solver, cpus=cfg.executor.slurm.cpus_per_task,
                                                     tasks=tasks), indent=1))
    (bdir / "job.sh").write_text(job_script(cfg, run_dir, batch, len(tasks), local))
    if not local:
        (bdir / "transfer.sh").write_text(transfer_lines(cfg, run_dir, batch))
    return bdir


def run_task(tasks_file: str | Path, index: int | None = None) -> int:
    """One array task: the design of SLURM_ARRAY_TASK_ID solved as the local executor solves it, its result into out/."""
    from .solver import case_rule_hash, design_stamps, record, result_key, run_design, solver_code_hash
    tf = Path(tasks_file).absolute()
    T = json.loads(tf.read_text())
    i = int(os.environ["SLURM_ARRAY_TASK_ID"]) if index is None else int(index)
    t = T["tasks"][i]
    bdir = tf.parent
    run_dir = bdir.parent.parent
    stage = run_dir / "solver"
    solver = Solver.model_validate(T["solver"])
    d = Design(**t["design"])
    code = solver_code_hash()
    problems = []
    if d.uid != t["uid"]:
        problems.append(f"design id {d.uid} is not the submitted {t['uid']}")
    if code != T["fesolver"]:
        problems.append(f"fesolver here is {code}, the submit had {T['fesolver']}: sync the tree (transfer.sh) or rebuild the image")
    st = design_stamps(d, solver, code, T["material"], case_rule_hash())
    if not problems and (result_key(d, solver, code) != t["key"] or st != t["stamps"]):
        problems.append("key or stamps differ from the submit (case rule wbpipe/geometry.py changed): sync the tree")
    if problems:
        print(f"task {i}, design {t['uid']}: not run: " + "; ".join(problems), file=sys.stderr, flush=True)
        return 3
    if not (bdir / "job.json").exists() and os.environ.get("SLURM_ARRAY_JOB_ID"):     # sbatched by hand: the batch is in flight
        (bdir / "job.json").write_text(json.dumps(dict(job_id=os.environ["SLURM_ARRAY_JOB_ID"], submitted=time.strftime("%Y-%m-%d %H:%M:%S"))))
    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", T.get("cpus", 1)))
    (stage / "work").mkdir(parents=True, exist_ok=True)
    print(f"task {i}: design {d.uid} (a {d.a:g}, b {d.b:g}, gamma {d.gamma:g}), law {solver.law}, {threads} threads", flush=True)
    raw = run_design(d, solver, str(stage / "work"), threads, str(stage / "fields" / d.uid))
    fe = sys.modules.get("fesolver")
    print(f"task {i}: fesolver {code} from {Path(fe.__file__).parent if fe else '?'}", flush=True)   # image copy or bound tree
    r = record(raw, t["key"], code, t["stamps"])
    out = bdir / "out" / f"{t['uid']}_{t['key']}.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(r, indent=1)); os.replace(tmp, out)
    print(f"task {i}: " + (f"F = {r['F_kN']:.4g} kN" if r["ok"] else f"FAILED ({r.get('error', '')[:200]})") + f", {r['seconds']} s", flush=True)
    return 0


def _local_run_dir(run_dir: Path) -> Path:
    """The run folder as the local executor names it (RUNS/<name> when it is that folder), so the fields paths are the same."""
    run_dir = Path(run_dir).absolute()
    alt = RUNS / run_dir.name
    try:
        if alt.exists() and alt.samefile(run_dir):
            return alt
    except OSError:
        pass
    return run_dir


def collect(run_dir: str | Path, log=print) -> dict:
    """The result files of every batch into solver/results/ (same names as the local executor), the fields path set to this
    machine. A result already there and equal is left; a newer one replaces it. Tasks without a result are listed with their log."""
    run_dir = _local_run_dir(Path(run_dir))
    stage = run_dir / "solver"
    res = stage / "results"; res.mkdir(parents=True, exist_ok=True)
    n = dict(batches=0, tasks=0, collected=0, unchanged=0, missing=0, failed=0)
    for b in _batches(run_dir):
        T = json.loads((b / "tasks.json").read_text())
        n["batches"] += 1
        miss = []
        for t in T["tasks"]:
            n["tasks"] += 1
            name = f"{t['uid']}_{t['key']}.json"
            src, dst = b / "out" / name, res / name
            if not src.exists():
                n["missing"] += 1
                logs = sorted((b / "logs").glob(f"*_{t['index']}.out"))
                miss.append(f"task {t['index']} ({t['uid']})" + (f", log {logs[-1]}" if logs else ", no log yet"))
                continue
            r = json.loads(src.read_text())
            if r.get("fields"):
                r["fields"] = str(stage / "fields" / t["uid"])
            n["failed"] += not r.get("ok", False)
            text = json.dumps(r, indent=1)
            if dst.exists() and (dst.read_text() == text or dst.stat().st_mtime > src.stat().st_mtime):
                n["unchanged"] += 1
                continue
            dst.write_text(text)
            n["collected"] += 1
        log(f"collect: batch {b.name}: {len(T['tasks'])} tasks, {len(T['tasks']) - len(miss)} with a result")
        for m in miss[:20]:
            log(f"  no result: {m}")
    log(f"collect {run_dir.name}: {n['collected']} results new in solver/results, {n['unchanged']} already there, {n['missing']} missing, "
        f"{n['failed']} failed designs (error recorded)")
    return n


def fake_sbatch(job: Path, cpus: int | None = None, log=print) -> list[int]:
    """sbatch without Slurm: the array tasks of the script one after the other on this machine, SLURM_ARRAY_TASK_ID set, the
    output in its log file (%A = fake). For the equivalence test and a dry run of the scripts."""
    text = job.read_text()
    m = re.search(r"^#SBATCH --array=(\d+)-(\d+)", text, re.M)
    c = re.search(r"^#SBATCH --cpus-per-task=(\d+)", text, re.M)
    o = re.search(r"^#SBATCH --output=(\S+)", text, re.M)
    shell = shutil.which("zsh") or shutil.which("bash") or "sh"
    codes = []
    for i in range(int(m.group(1)), int(m.group(2)) + 1):
        env = dict(os.environ, SLURM_ARRAY_TASK_ID=str(i), SLURM_ARRAY_JOB_ID="fake", SLURM_JOB_ID=f"fake{i}",
                   SLURM_CPUS_PER_TASK=str(cpus or int(c.group(1))), SLURM_ARRAY_TASK_COUNT=str(int(m.group(2)) + 1))
        out = Path(o.group(1).replace("%A", "fake").replace("%a", str(i)))
        out = out if out.is_absolute() else PROD / out
        t0 = time.time()
        with open(out, "w") as fh:
            p = subprocess.run([shell, str(job)], env=env, stdout=fh, stderr=subprocess.STDOUT, cwd=str(PROD))
        codes.append(p.returncode)
        log(f"  fake sbatch: task {i} exit {p.returncode} in {time.time() - t0:.1f} s ({out.name})")
    return codes


def prepare(cfg: PipelineConfig, run_dir: Path, resubmit: bool = False, local: bool = False, log=print):
    """The results of finished tasks collected, and a batch of the designs still to solve (geometry stage done).
    Returns (batch folder or None, number of designs in it)."""
    from .solver import plan
    if _batches(run_dir):
        collect(run_dir, log=log)
    designs = valid_designs(run_dir)
    code, todo, _ = plan(designs, cfg.solver, run_dir / "solver", cfg.material.preset)
    if not resubmit:
        flying = in_flight(run_dir)
        held = [t for t in todo if (t[0].uid, t[1].stem.split("_", 1)[1]) in flying]
        if held:
            log(f"submit: {len(held)} designs wait in submitted batches without a result (queued or running); --resubmit sends them again")
        todo = [t for t in todo if t not in held]
    log(f"submit: {len(designs)} designs, {len(designs) - len(todo)} on disk or in flight, {len(todo)} to submit "
        f"(law {cfg.solver.law}, fesolver {code})")
    if not todo:
        return None, 0
    return write_batch(cfg, run_dir, todo, code, local), len(todo)


def submit(cfg: PipelineConfig, out_root: Path = RUNS, mode: str = "dry", resubmit: bool = False, log=print) -> dict:
    """mode dry: write the batch and print the commands; fake: run its tasks here and collect; sbatch: submit it (on the cluster)."""
    from .pipeline import run
    run(cfg, out_root, until="geometry", log=log)                       # from disk when unchanged
    run_dir = Path(out_root) / cfg.name
    bdir, n = prepare(cfg, run_dir, resubmit, local=(mode == "fake"), log=log)
    if bdir is None:
        log("submit: nothing to submit, every design is on disk (python -m wbpipe run finishes the chain)")
        return dict(run_dir=str(run_dir), batch=None, n=0)
    job = bdir / "job.sh"
    rel = job.absolute().relative_to(PROD) if job.absolute().is_relative_to(PROD) else job.absolute()
    out = dict(run_dir=str(run_dir), batch=str(bdir), n=n, job=str(job))
    if mode == "fake":
        codes = fake_sbatch(job, log=log)
        (bdir / "job.json").write_text(json.dumps(dict(job_id="fake", submitted=time.strftime("%Y-%m-%d %H:%M:%S"), exit=codes), indent=1))
        out.update(exit=codes, collect=collect(run_dir, log=log))
    elif mode == "sbatch":
        if shutil.which("sbatch") is None:
            raise SystemExit("sbatch not found: submit on the cluster login node (or --fake to run the tasks here)")
        if not (run_dir.absolute() == (RUNS / cfg.name).absolute()):
            raise SystemExit(f"the job script expects the run in {RUNS / cfg.name}")
        p = subprocess.run(["sbatch", str(rel)], cwd=str(PROD), capture_output=True, text=True)
        log(p.stdout.strip() or p.stderr.strip())
        if p.returncode:
            raise SystemExit(f"sbatch failed ({p.returncode}): {p.stderr.strip()}")
        jid = re.search(r"(\d+)", p.stdout).group(1)
        (bdir / "job.json").write_text(json.dumps(dict(job_id=jid, submitted=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1))
        out.update(job_id=jid)
    else:
        s = cfg.executor.slurm
        remote = f"{_rel(run_dir)}/slurm/{bdir.name}/job.sh"                 # where the job script lies on the cluster
        here = run_dir.absolute().relative_to(PROD) if run_dir.absolute().is_relative_to(PROD) else run_dir
        log(f"submit (dry run): batch {bdir.name}, {n} designs = one array job 0-{n - 1}, written to {bdir}")
        log(f"  on the login node:  cd {s.root}/14_Production && sbatch {remote}")
        log(f"  from here:          ssh {s.ssh_host} 'cd {s.root}/14_Production && sbatch {remote}'")
        log(f"  copy up and back:   {bdir / 'transfer.sh'} (rsync over {s.copy_host})")
        log(f"  afterwards:         python -m wbpipe collect {here} --finish")
    return out


def finish(run_dir: str | Path, log=print) -> dict:
    """The rest of the chain after a collect, with the configuration the run recorded (manifest.json)."""
    from .pipeline import run
    run_dir = _local_run_dir(Path(run_dir))
    cfg = PipelineConfig.model_validate(json.loads((run_dir / "manifest.json").read_text())["config"])
    return run(cfg, run_dir.parent, log=log)
