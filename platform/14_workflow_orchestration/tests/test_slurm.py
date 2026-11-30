"""The Slurm executor (wbpipe.slurm, plan J1) and the per-design stamps (J2).

The equivalence test runs config/smoke.yaml twice: with the local executor, and as a Slurm array job whose tasks run here one after
the other (fake sbatch, SLURM_ARRAY_TASK_ID set, the generated job script itself). The result files must be the same files with the
same numbers to round-off, the fields too. About 2 minutes.

fesolver is edited by others while the tests run (its hash changed five times in one afternoon), and every change gives every design a
new key. The tests therefore run on a frozen copy of fesolver (WBPIPE_MODELING, frozen_fesolver): the hash is still computed from the
code that runs, in this process, in the pool workers and in the fake array tasks, but neither can change during the module.
"""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from conftest import REPO, ROOT
from wbpipe.config import PipelineConfig, load_config
from wbpipe.pipeline import run
from wbpipe.slurm import collect, job_script, run_task, submit

SMOKE = REPO / "config" / "smoke.yaml"


@pytest.fixture(scope="module", autouse=True)
def frozen_fesolver(tmp_path_factory):
    """10_Modeling with fesolver and the .py of outputs/ copied (frozen), everything else linked; WBPIPE_MODELING points at it."""
    from wbpipe.paths import MODELING, add_thesis_packages
    from wbpipe.solver import solver_code_hash
    root = tmp_path_factory.mktemp("frozen") / "10_Modeling"
    root.mkdir()
    for e in MODELING.iterdir():
        if e.name not in ("fesolver", "outputs"):
            (root / e.name).symlink_to(e)
    shutil.copytree(MODELING / "fesolver", root / "fesolver", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (root / "outputs").mkdir()
    for e in (MODELING / "outputs").iterdir():
        if e.suffix == ".py":
            shutil.copy2(e, root / "outputs" / e.name)
        else:
            (root / "outputs" / e.name).symlink_to(e)
    old = os.environ.get("WBPIPE_MODELING")
    os.environ["WBPIPE_MODELING"] = str(root)
    add_thesis_packages()                                                # the copy first on the path (workers inherit it)
    code = solver_code_hash()
    yield root
    assert solver_code_hash() == code                                    # frozen: the copy did not change during the module
    if old is None:
        os.environ.pop("WBPIPE_MODELING", None)
    else:
        os.environ["WBPIPE_MODELING"] = old
    sys.path[:] = [q for q in sys.path if not q.startswith(str(root))]


def slurm_cfg(cfg: PipelineConfig, **slurm) -> PipelineConfig:
    data = cfg.model_dump()
    data["executor"] = dict(kind="slurm", slurm={**data["executor"]["slurm"], **slurm})
    return PipelineConfig.model_validate(data)


def test_executor_config():
    cfg = load_config(SMOKE)
    assert cfg.executor.kind == "local" and cfg.executor.slurm.partition == "gpu"          # local stays the default
    assert slurm_cfg(cfg, time="7-00:00:00").executor.slurm.time == "7-00:00:00"
    for bad in (dict(time="8-00:00:00"), dict(time="90 min"), dict(gpus=-1), dict(queue="x")):
        with pytest.raises(ValidationError):
            slurm_cfg(cfg, **bad)
    c = load_config(ROOT / "config" / "pilot_m7_slurm_gpu.yaml")                              # the example: the pilot's run, same stamps
    p = load_config(ROOT / "config" / "pilot_m7.yaml")
    assert c.executor.kind == "slurm" and c.name == p.name and c.section_hash("solver", "material") == p.section_hash("solver", "material")
    e = load_config(ROOT / "config" / "pilot_m7_slurm_cpu.yaml")                              # the CPU partition: same run, same stamps
    assert e.executor.kind == "slurm" and e.name == p.name and e.section_hash("solver", "material") == p.section_hash("solver", "material")
    assert e.executor.slurm.shell == "/bin/bash" and e.executor.slurm.gpus == 0 and e.executor.slurm.copy_host == "cluster-login"
    with pytest.raises(ValidationError):
        slurm_cfg(cfg, gpu_type="B200:1")                                                     # a type name only, the count is gpus


def test_job_script():
    cfg = slurm_cfg(load_config(SMOKE), account="project1234", max_parallel=4, image="$WORK/wbpipe/wbpipe_0.1.0.sif", modules=("CUDA",))
    s = job_script(cfg, Path("runs/smoke"), "abcd1234", 6)
    for line in ("#!/usr/bin/zsh", "#SBATCH --array=0-5%4", "#SBATCH --partition=gpu", "#SBATCH --account=project1234", "#SBATCH --gres=gpu:1",
                 "#SBATCH --cpus-per-task=24", "#SBATCH --time=01:00:00", "#SBATCH --output=runs/smoke/slurm/abcd1234/logs/%A_%a.out",
                 "module load CUDA", 'cd "$WORK/geometry-simulation-construction/platform/14_workflow_orchestration"'):
        assert line in s.splitlines(), line
    assert 'apptainer run --nv --bind "$WORK/geometry-simulation-construction:/phd"' in s and 'task "runs/smoke/slurm/abcd1234/tasks.json"' in s
    s = job_script(slurm_cfg(load_config(SMOKE), gpus=0, partition="cpu", bind_tree=False, image="/work/x/w.sif"), Path("runs/smoke"), "b", 1)
    assert "--account" not in s and "--gres" not in s and "--nv" not in s and "#SBATCH --array=0-0" in s
    assert '--bind "$WORK/geometry-simulation-construction/platform/14_workflow_orchestration/runs:/phd/platform/14_workflow_orchestration/runs"' in s
    s = job_script(slurm_cfg(load_config(SMOKE), partition="gpu", gpu_type="h100", shell="/bin/bash"), Path("runs/smoke"), "b", 2)
    assert "#!/bin/bash" in s.splitlines() and "#SBATCH --gres=gpu:h100:1" in s.splitlines()     # a typed GPU, bash
    s = job_script(load_config(SMOKE), Path("runs/smoke"), "b", 2)                           # no image: the tree's Python
    assert "apptainer" not in s and 'python -m wbpipe task "runs/smoke/slurm/b/tasks.json"' in s


def _close(a, b, path=""):
    """Equal JSON values, numbers to round-off; returns the largest relative difference."""
    if isinstance(a, dict):
        assert set(a) == set(b), (path, set(a) ^ set(b))
        return max([_close(a[k], b[k], f"{path}.{k}") for k in a] + [0.0])
    if isinstance(a, list):
        assert len(a) == len(b), path
        return max([_close(x, y, f"{path}[{i}]") for i, (x, y) in enumerate(zip(a, b))] + [0.0])
    if isinstance(a, float) or isinstance(b, float):
        assert np.isclose(a, b, rtol=1e-7, atol=1e-12), (path, a, b)
        return abs(a - b) / max(abs(a), abs(b), 1e-300)
    assert a == b, (path, a, b)
    return 0.0


@pytest.fixture(scope="module")
def both(tmp_path_factory, frozen_fesolver):
    """smoke.yaml solved by the local executor and by the fake Slurm array, each in its own runs folder."""
    cfg = load_config(SMOKE)
    loc, slm = tmp_path_factory.mktemp("local"), tmp_path_factory.mktemp("slurm")
    run(cfg, loc, until="solver", log=lambda *x: None)
    cs = slurm_cfg(cfg, cpus_per_task=2)
    logs = []
    out = submit(cs, slm, mode="fake", log=logs.append)
    run(cs, slm, until="solver", log=logs.append)                     # every design on disk now: results.json and the stamp
    return cfg, cs, loc / cfg.name, slm / cfg.name, out, logs


def test_fake_slurm_equals_local(both, frozen_fesolver):
    cfg, _, L, S, out, logs = both
    assert out["n"] == 6 and out["exit"] == [0] * 6, logs
    for f in (Path(out["batch"]) / "logs").glob("fake_*.out"):                           # the tasks ran the frozen copy
        assert f"from {frozen_fesolver / 'fesolver'}" in f.read_text(), f.read_text()[-2000:]
    fl, fs = sorted((L / "solver" / "results").glob("*.json")), sorted((S / "solver" / "results").glob("*.json"))
    assert [f.name for f in fl] == [f.name for f in fs] and len(fl) == 6               # the same files: same uid, same key
    worst = 0.0
    for a, b in zip(fl, fs):
        ra, rb = json.loads(a.read_text()), json.loads(b.read_text())
        assert ra["fesolver"] == rb["fesolver"]
        for r in (ra, rb):
            r.pop("seconds")                                           # computing time
        assert ra["fields"] == str(L / "solver" / "fields" / ra["uid"]) and rb["fields"] == str(S / "solver" / "fields" / rb["uid"])
        ra["fields"] = rb["fields"] = "<fields>"
        assert ra["stamps"]["geometry"]["uid"] == ra["uid"] and ra["stamps"]["solver"]["fesolver"] == ra["fesolver"]
        worst = max(worst, _close(ra, rb))
        for npz in ("skin.npz", "steps.npz"):                          # the raw fields of the views
            za, zb = np.load(L / "solver" / "fields" / ra["uid"] / npz), np.load(S / "solver" / "fields" / ra["uid"] / npz)
            assert set(za.files) == set(zb.files)
            for k in za.files:
                assert za[k].shape == zb[k].shape and np.allclose(za[k], zb[k], rtol=1e-5, atol=1e-6 * max(1.0, float(np.abs(za[k]).max()))), (npz, k)
    ja, jb = json.loads((L / "solver" / "results.json").read_text()), json.loads((S / "solver" / "results.json").read_text())
    for r in ja + jb:
        r.pop("seconds"); r["fields"] = "<fields>"
    _close(ja, jb)
    print(f"largest relative difference of a number: {worst:.2e}")


@pytest.fixture
def no_new_batches(both):
    """Every batch a test writes is removed after it, so a failing test leaves the fake batch alone for the next ones."""
    S = both[3]
    before = {p.name for p in (S / "slurm").iterdir()}
    yield
    for p in (S / "slurm").iterdir():
        if p.name not in before:
            shutil.rmtree(p)


def test_cached_designs_are_never_resubmitted(both, no_new_batches):
    cfg, cs, _, S, _, _ = both
    out_root = S.parent
    logs = []
    assert submit(cs, out_root, mode="dry", log=logs.append)["batch"] is None, logs         # all six on disk
    more = slurm_cfg(PipelineConfig.model_validate(dict(cfg.model_dump(), design=dict(cfg.design.model_dump(), n_designs=7))), cpus_per_task=2)
    logs = []
    o = submit(more, out_root, mode="dry", log=logs.append)
    assert o["n"] == 1, logs                                                               # only the new design
    b = Path(o["batch"])
    T = json.loads((b / "tasks.json").read_text())
    assert len(T["tasks"]) == 1 and "#SBATCH --array=0-0" in (b / "job.sh").read_text() and (b / "transfer.sh").exists()
    assert "rsync" in (b / "transfer.sh").read_text() and "cluster-copy" in (b / "transfer.sh").read_text()
    # run with executor slurm: the chain stops at the solver stage and says why
    logs = []
    m = run(more, out_root, log=logs.append)
    assert m["pending"]["stage"] == "solver" and m["pending"]["designs"] == 1 and "mdo" not in m["stages"], logs
    # submitted (job.json) and not finished: not sent again, unless --resubmit
    (b / "job.json").write_text(json.dumps(dict(job_id="123")))
    assert submit(more, out_root, mode="dry", log=lambda *x: None)["batch"] is None
    assert submit(more, out_root, mode="dry", resubmit=True, log=lambda *x: None)["n"] == 1


def test_task_refuses_another_fesolver(both, tmp_path):
    _, _, _, S, out, _ = both
    b = Path(out["batch"])
    T = json.loads((b / "tasks.json").read_text())
    T["fesolver"] = "0000000000000000"
    (b / "other").mkdir(exist_ok=True)
    f = b / "other" / "tasks.json"
    f.write_text(json.dumps(T))
    assert run_task(f, 0) == 3 and not (b / "other" / "out").exists()
    shutil.rmtree(b / "other")


def test_collect_twice_changes_nothing(both):
    _, _, _, S, _, _ = both
    before = {f.name: f.read_text() for f in (S / "solver" / "results").glob("*.json")}
    n = collect(S, log=lambda *x: None)
    assert n["collected"] == 0 and n["unchanged"] == 6 and n["missing"] == 0
    assert before == {f.name: f.read_text() for f in (S / "solver" / "results").glob("*.json")}


def test_stamps_rerun_a_changed_case_rule(tmp_path):
    """J2: a result whose recorded case rule or material differs is solved again; one without stamps is kept on its key."""
    from wbpipe.design import Design
    from wbpipe.solver import design_stamps, plan, result_key, solver_code_hash
    sv = load_config(SMOKE).solver.model_copy(update=dict(fields=False))
    d = Design(a=120.0, b=330.0, gamma=0.524, e_x=40.0, e_y=20.0, h=15.0)
    code = solver_code_hash()
    f = tmp_path / "solver" / "results" / f"{d.uid}_{result_key(d, sv, code)}.json"
    f.parent.mkdir(parents=True)
    st = design_stamps(d, sv, code)
    for stamps, todo in ((st, 0), (None, 0), (dict(st, geometry=dict(st["geometry"], case_rule="old")), 1), (dict(st, material=dict(preset="x")), 1)):
        f.write_text(json.dumps(dict(uid=d.uid, ok=False, error="x", **({"stamps": stamps} if stamps else {}))))
        assert len(plan([d], sv, tmp_path / "solver")[1]) == todo, stamps


def test_apptainer_def_has_the_files_of_the_dockerfile():
    """apptainer/wbpipe.def installs the environment of the Dockerfile: same base, same files; the rsync list of a batch is the same."""
    import re
    from wbpipe.slurm import TREE
    dock = (ROOT / "Dockerfile").read_text()
    deff = (ROOT / "apptainer" / "wbpipe.def").read_text()
    srcs = set()                                                        # the sources of every COPY (the last word is the target)
    for m in re.finditer(r"^COPY (.+)$", dock.replace("\\\n", " "), re.M):
        srcs |= set(m.group(1).split()[:-1])
    files = set(re.findall(r"^\s{4}(\S+) /phd/(\S+)$", deff.split("\n%files\n")[1].split("\n%post\n")[0], re.M))
    assert all(src == dst for src, dst in files)                       # the same place under /phd as under WORKDIR /phd
    assert {src for src, _ in files} == srcs, {src for src, _ in files} ^ srcs
    assert set(TREE) == srcs - {"platform/14_workflow_orchestration/tests"}
    assert re.search(r"^FROM (\S+)", dock, re.M).group(1) == re.search(r"^From: (\S+)", deff, re.M).group(1)
    for pkg in ("libglu1-mesa", "latexmk", "pip install --no-cache-dir -e /phd/1_geometry/01_differentiable_geometry", '"/phd/platform/14_workflow_orchestration[serve,dev]"'):
        assert pkg in deff
