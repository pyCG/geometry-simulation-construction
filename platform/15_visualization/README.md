# 15 Visualization

**Status: Available**, as part of the package of stage 14 (`platform/14_workflow_orchestration/wbpipe`); its tests run there.

The web page of a run and the app around it. Built from the raw fields the solver stage keeps (`skin.npz`, `steps.npz`,
`rovings.npz`, `cracks.npz`), so a change of the page never needs a new FE run. One self-contained `index.html` (vtk.js and
KaTeX inlined) with one data file per design, loaded when chosen; it opens from disk or through the app.

| Part | Where (in `platform/14_workflow_orchestration/`) |
|---|---|
| Page builder: one `web/designs/<id>.js` per design or solver run, rebuilt when the builder changes | `wbpipe/web.py`, `wbpipe/page.py` |
| The page: three columns of boxes around one WebGL window, one viewport per design (up to four, one camera), compare 2×2 | `wbpipe/run_template.html` |
| 3-D fields on the deformed mesh, load steps from w = 0, boundary conditions in groups, rovings by σ_r or ε_r, smeared cracks as plates at the integration points | `wbpipe/run_template.html` (vtk.js 38.1.0) |
| Failure at a step: broken rovings and crushed concrete (η_c ≥ 1), grouped into flagged clusters | `wbpipe/failure.py`, `wbpipe/run_template.html` |
| F–w curves in the solver's style: full dots for steps in equilibrium, open dots for the others, maxima from converged steps | `wbpipe/curves.py`, `wbpipe/run_template.html` |
| The solver's finished runs beside the designs, grouped, with their tests and reference curves | `wbpipe/library.py`, `wbpipe/experiments.py` |
| App: page server, `POST /refresh` (incremental rebuild), geometry pages, pre-processing, DoE, calibration, STL/STEP export | `wbpipe/app.py`, `wbpipe/geo_export.py`, `wbpipe/geo_presets.py` |
| Vendored libraries | `wbpipe/vendor/` (vtk.js 38.1.0, BSD-3-Clause, 2.5 MB; KaTeX 0.16.11, MIT) |

```bash
python -m wbpipe run config/smoke.yaml                                   # from the repository root: writes the page too
python -m wbpipe view platform/14_workflow_orchestration/runs/smoke      # the page in the browser
python -m wbpipe serve platform/14_workflow_orchestration/runs/smoke     # the app, http://127.0.0.1:8790/
```

Tests (in stage 14): `tests/test_web.py` builds the page of a run, checks that it is self-contained with one data file per
design starting at w = 0, and, where Chrome is installed, renders it headless in one view and in 2×2 and checks the 3-D view
is not blank.

**Takes from:** 14 (the stage outputs of a run), 05 (the solver's finished runs, its pages). **Hands on to:** the reader.
