# 11 Scan-to-simulation

**Status: Available**, code and 53 tests in this folder. The scans themselves are not published. The tests run on
synthetic point clouds and on a temporary campaign folder.

Structured-light scans of the cast modules (STL, 2 to 3 million triangles each) are compared with the closed-form
module of stage 01. A scan is cleaned, registered rigidly onto the design, measured (surface deviation, wall
thickness, facet placement, bolt holes) and fitted back to the seven parameters. This gives an as-built instance of the
same parametric model, so the cast module can go back into the mesh and the solver. The reference can be the plain
design or the module as the formwork of stage 12 casts it (`CAST = True`): the formwork is 3 mm lower over the
tolerance facets and has wider slots and bolt openings.

## The pipeline

| Step | What it does | Where |
|---|---|---|
| Cleaning | Coincident vertices merged; the largest connected component kept, which drops scanner debris | `waterbomb/symmetric/scan.py`: `clean_scan_mesh`, `largest_component` (stage 01) |
| Floor removal | Convex hull: the hull face with the most vertices near its plane, refined by total least squares until the inlier set stops changing. Former path: RANSAC on a subsample + total least squares | `remove_floor_hull`, `_tls_plane`; `remove_floor_plane` |
| Coarse registration | Principal axes of scan and design; the floor normal fixes one sign, the other sign is tried both ways | `floor_start_poses`, `_pca_axes` |
| Fine registration | ICP: closest points on the design surface, then rotation and translation by SVD (no scale, no reflection). A refinement anchored on the flat hub (sequential RANSAC planes); a similarity fit gives the scale as a diagnostic | `icp_to_mesh`, `register_scan`, `_ransac_planes`, `find_hub_plane`, `refine_registration_to_hub_plane`, `register_scan_similarity` |
| Segmentation | Every scan point assigned to its facet of the design; per-facet planes by total least squares | `assign_points_to_facets`, `fit_facet_planes` |
| Deviation maps | Signed point-to-surface distance, Hausdorff distance, wall thickness along z and along the normal, mid-surface shift, per-face polynomial decomposition, facet placement, bolt-hole positions | `deviation_field`, `hausdorff_distance`, `compute_z_thickness_field`, `mid_surface_deviation`, `facet_pair_decomposition`, `facet_placement_deviation`, `bolt_hole_deviation` |
| As-built parameter refit (Method 1) | Nonlinear least squares of the seven parameters on the aligned points, with exact Jacobians from the dual-number derivatives of stage 01 (envelope theorem on the point-to-surface distance) | `fit_parameters`, `fit_jacobian` |
| As-built surface (Methods 2, 3) | Method 2: vertices moved to the intersections of the fitted facet planes, same topology as the design. Method 3: Poisson reconstruction (open3d) as an independent check | `reconstruct_from_planes`, `poisson_reconstruct`, `compare_reconstructions` |
| Export to the FE model | The as-built outer surface, same topology as the design, written as an FE geometry script | `export_fe_surfaces`; `scan_pipeline.fe_export_paths` |
| Orchestration and cache | The steps per scan, the cast reference, the thickness columns, tables; every step cached, heavy steps in a separate process | `WB2-LC3/scripts/scan_pipeline.py` |
| Change between scans | Two scans of one specimen aligned onto each other: surface, thickness and parameter change per facet | `scan_pipeline.epoch_change`, `epoch_theme_table` |
| Statistics of a campaign | Variograms, spatial-HAC standard errors, PCA of the fields, variance components, ICC, cluster bootstrap, permutation tests with Benjamini–Hochberg, TOST, control charts | `WB2-LC3/scripts/scan_stats.py`, `stats_plots.py` |
| Virtual assembly of scanned modules | Two aligned scans placed as neighbours: gap of every joint, split into position and thickness of the two facets; slabs of scanned modules | `WB2-LC3/scripts/scan_assembly.py`, `assembly_report.py` |
| Figures, sections | Heatmaps, sections, section sweeps | `WB2-LC3/scripts/scan_plots.py`, `scan_explorer.py`, `section_gif.py` |
| Scan app | Page for a campaign: watches a folder of STLs, runs the pipeline per scan in a separate process, compares up to three scans (sections, heatmaps, 3-D view, results table). Runs in a notebook (anywidget) or as a FastAPI server | `scanapp/` (see `scanapp/README.md`), `notebooks/scan_app.ipynb`, `notebooks/scan_explorer.ipynb` |
| Full-resolution thickness | h along vertical lines through the raw scan | `WB2-LC3/raw_hz_check.py` |

The registration and fitting functions are in stage 01 (`1_geometry/01_differentiable_geometry/waterbomb/symmetric/scan.py`),
next to the geometry they fit. This folder runs them on a campaign.

## Run it

```bash
pip install -e "../../1_geometry/01_differentiable_geometry[viz,scan,atena]"
pip install pandas manifold3d rtree fastapi httpx uvicorn anywidget ipywidgets jupyter_client ipykernel pytest
pytest tests/                      # 53 tests, about 50 s
python -m scanapp.app              # the scan app, http://127.0.0.1:8772/
```

A campaign is a folder `data/<campaign>/` with the scanner STLs in `raw/`. The app and the pipeline write their caches
next to it (`data/<campaign>/cache/`, `app/`, `output/`; `WB2-LC3/Output/` for the default campaign). None of this
is in the repository.

Tests: scan ids from file names; the module the campaign is compared with; caches written atomically; the fast
wall measurement against the reference implementation; the stored cuts; the page without a server; the widget's
requests and a real Jupyter kernel answering over the comm channel; and, on synthetic clouds with 0.1 mm noise
(`tests/test_synthetic_scans.py`):

- the floor plane is found and removed;
- ICP returns the applied rigid motion (up to the module's half-turn about z) at the noise level;
- Method 1 recovers a 6 mm change of a to within 0.5 mm.

**Takes from:** 01 (closed-form geometry, its derivatives, the registration and fitting functions), 12 (the cast
module of the formwork as the reference). **Hands on to:** 04 (the as-built module as seven fitted parameters, which
the mesher meshes like any design), 13 (joint gaps of scanned modules). Nothing yet passes the fitted parameters to
the mesher automatically.
