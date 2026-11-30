# 14 Workflow orchestration

`wbpipe` runs the whole chain (geometry, solver, design optimization, web page and report) from one configuration file
with one command. Each stage is cached, so an unchanged stage is skipped and a changed one reruns with every stage after
it. A single FE result is only recomputed when its design, its solver settings or the solver code change.

## What's in here

| File | What it does |
|---|---|
| `wbpipe/pipeline.py` | Runs the stages, handles the cache, `--recalculate` and `--until`, writes a run manifest (git commit, package versions, timings) |
| `wbpipe/config.py`, `config/*.yaml` | Validated configuration; unknown keys and wrong bounds are refused |
| `wbpipe/geometry.py`, `wbpipe/design.py` | Geometry stage: Sobol designs and the FE case of each |
| `wbpipe/solver.py` | Solver stage: one process per design, linear (first cracking) or nonlinear (M7 or Cementitious2) |
| `wbpipe/mdo.py` | Optimization stage: Gaussian process with cross-validation, NSGA-II on capacity, GWP and cost |
| `wbpipe/slurm.py` | Sends the missing designs to a Slurm cluster as one array job |
| `wbpipe/app.py` | The app: tabs for Geometry, DoE, Experiment, MDO, Modeling, Surrogate and 3D Scans on one FastAPI server |
| `Dockerfile`, `apptainer/` | The same environment as a Docker or Apptainer image |

The web page itself is described in [stage 15](../15_visualization).

## Run it

From the repository root (`wbpipe/paths.py` finds stages 01 and 05 in this tree):

```bash
pip install -e "1_geometry/01_differentiable_geometry" -e "platform/14_workflow_orchestration[serve,dev]"
python -m wbpipe run config/smoke.yaml               # the whole chain, linear solver, 6 designs
python -m wbpipe run config/smoke.yaml --recalculate mdo   # force a stage (and the ones after it)
python -m wbpipe serve platform/14_workflow_orchestration/runs/smoke   # the app, http://127.0.0.1:8790/
python -m wbpipe submit config/smoke.yaml --fake     # the solver stage as a Slurm array, its tasks run here, then collect
cd platform/14_workflow_orchestration && pytest      # the tests (slow golden runs: pytest -m slow)
```

A run writes to `platform/14_workflow_orchestration/runs/<name>/` (not tracked), including `web/index.html` and
`report/report.pdf`.

## Notes

- The smoke run on an Apple M1 Pro (3 processes, cold start) takes 0h00m37s on a quiet machine, of which the solver takes
  0h00m28s. A second run finds every stage up to date and finishes in 0h00m02s. All 6 designs solve, with F_cr from
  0.310 to 0.458 kN, the same values to the last digit as in the thesis tree.
- The tests take 0h04m16s: `49 passed, 3 skipped, 2 deselected`. One skipped test compares the GWP and cost coefficients
  with an MDO script of the thesis that is not in this repository. The other two render the page in headless Chrome and
  skip without it. The two deselected tests are the slow golden runs.
- The runs of the thesis (27 GB) and the solver's finished simulations are not published, so the page of a run only shows
  its own designs.
- The scripts in `cluster/` use placeholder partitions, hosts and paths.
