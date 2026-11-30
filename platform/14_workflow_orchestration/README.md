# 14 Workflow orchestration

**Status: Available**, the package `wbpipe` (the WB-Workflow of the thesis) and its tests.

**Geometry → Solver → MDO → web page → report.** One configuration file declares a run; one command runs it. Each stage is
cached by a stamp, the hash of its section of the configuration, its own source, the source of the package it calls
(waterbomb, fesolver) and the stamp of the stage before: an unchanged stage is skipped, a changed one reruns with every stage
after it, and a single FE result is keyed by design, solver settings and the fesolver hash, so a new design or a changed
solver reruns only what is affected.

| Part | Where |
|---|---|
| Stage runner: stamps, cache, `--recalculate`, `--until`, run manifest (git commit, package versions, timings) | `wbpipe/pipeline.py` |
| Configuration, validated (unknown keys and wrong bounds refused) | `wbpipe/config.py`, `config/*.yaml`, `../../config/smoke.yaml` |
| Geometry stage: scrambled Sobol designs in (a, b, γ), WB2.0 first; the FE case as a rule on the module's corner points | `wbpipe/design.py`, `wbpipe/geometry.py`, `wbpipe/bcs.py` |
| Solver stage: one process per design, linear (F_cr) or nonlinear M7/Cementitious2 (F_max), the fields of every step recorded from the solver's step hook | `wbpipe/solver.py`, `wbpipe/record_nl.py` |
| MDO stage: Gaussian process on log M_R, k-fold cross-validation, split-conformal interval, NSGA-II on capacity, GWP and cost | `wbpipe/mdo.py` |
| Failure mode at the peak (roving rupture, concrete crushing, none) | `wbpipe/failure.py` |
| Web stage and report (LaTeX, latexmk) | `wbpipe/page.py`, `wbpipe/web.py`, `wbpipe/report.py` (viewer: stage 15) |
| Slurm executor: the designs not on disk as one array job, one task per design; `submit`, `collect`, `task`; fake mode runs the array here | `wbpipe/slurm.py` |
| Container: Docker image and the same environment for Apptainer on a cluster | `Dockerfile`, `apptainer/wbpipe.def`, `apptainer/build.sh` |
| Cluster jobs: FE DoE of the surrogate, CHOLMOD vs cuDSS check, MDO rounds (partitions, hosts and trees are placeholders) | `cluster/*.sh` |
| App: the tabs Geometry, DoE, Experiment, MDO, Modeling, Surrogate, 3D Scans over one FastAPI server | `wbpipe/app.py` |
| Surrogate API (FastAPI: `/predict`, `/front`) | `wbpipe/api.py` |
| Module surrogates on the FE DoE: F–w curve GP, Bayesian optimisation, M–κ features | `wbpipe/doe*.py`, `wbpipe/curve_gp.py`, `wbpipe/fw_surrogate.py`, `wbpipe/cr_surrogate.py`, `wbpipe/mk_*.py`, `wbpipe/surrogate_opt.py` |

## Run it

From the repository root, with stages 01 and 05 importable (`wbpipe/paths.py` puts them on the path from this tree):

```bash
pip install -e "1_geometry/01_differentiable_geometry" -e "platform/14_workflow_orchestration[serve,dev]"
python -m wbpipe run config/smoke.yaml               # the whole chain, linear solver, 6 designs
python -m wbpipe run config/smoke.yaml --recalculate mdo   # force a stage (and the ones after it)
python -m wbpipe serve platform/14_workflow_orchestration/runs/smoke   # the app, http://127.0.0.1:8790/
python -m wbpipe submit config/smoke.yaml --fake     # the solver stage as a Slurm array, its tasks run here, then collect
cd platform/14_workflow_orchestration && pytest      # the tests (about 10 min; slow golden runs: pytest -m slow)
```

A run writes `platform/14_workflow_orchestration/runs/<name>/` (not tracked): `geometry/designs.csv`, `solver/results/` (one
JSON per design and solver version) and `solver/fields/`, `mdo/` (dataset, cross-validation, surrogate, front), `web/index.html`
with one data file per design, `report/report.pdf`, `manifest.json`.

Smoke run (`config/smoke.yaml`, Apple M1 Pro, 3 processes, cold start, measured 29 Nov 2026): 0h00m37s on a quiet machine
(solver 0h00m28s) and 0h01m00s under a load average of 40 (geometry 0h00m02s, solver 0h00m49s, MDO 0h00m01s, web 0h00m03s,
report 0h00m02s); a second run finds every stamp up to date and computes nothing (0h00m02s). 6 of 6 designs solved, F_cr
0.310–0.458 kN, the same values to the last digit as in the thesis tree.

Tests (`pytest` in this folder, 0h04m16s): `49 passed, 3 skipped, 2 deselected`. Skipped: the GWP/cost coefficients against
the MDO scripts of the thesis (not in this repository yet) and the two headless-Chrome renders of the page (no Chrome on the
machine); deselected: the two slow golden runs (`pytest -m slow`).

**Not in this repository:** the runs of the thesis (`runs/`, 27 GB) and the solver's finished simulations, so the page of a run
shows its own designs only; the MDO scripts of the thesis (12_MDO, coming with stage 08): the MDO tab and the MDO-to-FE cases of
the app need them, and the GWP/cost coefficient test is skipped without them; the notebooks of the pipeline.

**Takes from:** 01 (geometry), 02 (assembly finder and façade pages), 05 (FE solver), 08 (MDO, optional), 11 (scan app,
optional). **Hands on to:** 15 (the page of every run), 07 and 08 (the FE results of the designs).
