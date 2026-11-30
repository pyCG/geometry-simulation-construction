# 11 Scan-to-simulation

Compares 3-D scans of the cast modules with the designed module of stage 01, and fits the seven design parameters back to
each scan. The result is an as-built version of the same parametric model, which the mesher and the solver can take like
any other design. The scans themselves are not published.

Each scan is a structured-light STL with 2 to 3 million triangles. The pipeline:

1. **Clean** the mesh, keep the largest connected piece, and remove the floor plane.
2. **Register** the scan onto the design: principal axes for a first guess, then ICP with rotation and translation only
   (no scaling).
3. **Measure** by assigning every point to its facet: surface deviation, wall thickness, facet placement and bolt holes.
4. **Refit** the seven parameters by nonlinear least squares, with exact derivatives from stage 01.
5. **Rebuild** the as-built surface from the fitted facet planes, with a Poisson reconstruction as an independent check,
   and export it for the FE model.

The reference can be the plain design or the module as the formwork of stage 12 casts it (`CAST = True`). That formwork is
3 mm lower over the tolerance facets and has wider slots and bolt openings.

## What's in here

| File | What it does |
|---|---|
| [`waterbomb/symmetric/scan.py`](../../1_geometry/01_differentiable_geometry/waterbomb/symmetric/scan.py) (stage 01) | Cleaning, registration, measurements and refit, next to the geometry they fit |
| `WB2-LC3/scripts/scan_pipeline.py` | Runs the steps for each scan of a campaign, with a cache for every step |
| `WB2-LC3/scripts/scan_stats.py` | Statistics of a campaign (variograms, variance components, bootstrap, tests) |
| `WB2-LC3/scripts/scan_assembly.py` | Places two scanned modules as neighbours and measures the gap of every joint |
| `WB2-LC3/scripts/scan_plots.py`, `scan_explorer.py` | Heatmaps and sections |
| [`scanapp/`](scanapp/README.md) | A page for a whole campaign, in a notebook or a browser |
| `notebooks/scan_app.ipynb`, `notebooks/scan_explorer.ipynb` | Notebooks for the app and the section explorer |

## Run it

```bash
cd 4_experiments/11_scan_to_simulation
pip install -e "../../1_geometry/01_differentiable_geometry[viz,scan,atena]"
pip install pandas manifold3d rtree fastapi httpx uvicorn anywidget ipywidgets jupyter_client ipykernel pytest
pytest tests/                      # 53 tests, about 50 s
python -m scanapp.app              # the scan app, http://127.0.0.1:8772/
```

A campaign is a folder `data/<campaign>/` with the scanner STLs in `raw/`. The app and the pipeline write their caches next
to it. None of this is in the repository.

## Notes

- Since the scans are not published, the tests run on synthetic point clouds with 0.1 mm noise and on a temporary campaign
  folder. On the synthetic clouds they check that the floor is found and removed, that ICP recovers the applied rigid motion
  (up to the module's half-turn about z) at the noise level, and that the refit recovers a 6 mm change of a to within 0.5 mm.
- Nothing yet passes the fitted parameters to the mesher automatically.
