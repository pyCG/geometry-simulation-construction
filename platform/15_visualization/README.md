# 15 Visualization

The web page of a pipeline run and the app around it. The code is part of `wbpipe` in
[stage 14](../14_workflow_orchestration), and its tests run there.

The page is one self-contained `index.html` (vtk.js and KaTeX inlined) plus one data file per design. It shows the 3-D
fields on the deformed mesh for every load step, rovings, cracks, failure at a step, and force-deflection curves (full dots
for converged steps, open dots for the rest), for up to four designs side by side. It is built from the raw fields the
solver keeps (`skin.npz`, `steps.npz`, `rovings.npz`, `cracks.npz`), so changing the page never needs a new FE run.

## What's in here

All paths are in `platform/14_workflow_orchestration/`.

| File | What it does |
|---|---|
| `wbpipe/web.py`, `wbpipe/page.py` | Build the page and one `web/designs/<id>.js` per design |
| `wbpipe/run_template.html` | The page itself |
| `wbpipe/failure.py`, `wbpipe/curves.py` | Broken rovings and crushed concrete, F-w curves |
| `wbpipe/library.py` | Adds the solver's finished runs, with their tests and reference curves |
| `wbpipe/app.py` | Page server, with `POST /refresh` for an incremental rebuild |
| `wbpipe/vendor/` | vtk.js 38.1.0 (BSD-3-Clause) and KaTeX 0.16.11 (MIT) |

## Run it

From the repository root:

```bash
python -m wbpipe run config/smoke.yaml                                   # writes the page too
python -m wbpipe view platform/14_workflow_orchestration/runs/smoke      # the page in the browser
python -m wbpipe serve platform/14_workflow_orchestration/runs/smoke     # the app, http://127.0.0.1:8790/
```

`tests/test_web.py` in stage 14 checks that the page is self-contained, with one data file per design starting at w = 0.
Where Chrome is installed, it also renders the page headless and checks that the 3-D view is not blank.
