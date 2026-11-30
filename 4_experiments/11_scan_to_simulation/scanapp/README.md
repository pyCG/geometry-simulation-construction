# Scan app

Page for the scan campaigns: the STL files of a folder against the
analytical module, calculated once and stored.

`../notebooks/scan_app.ipynb`: run the two cells, the page opens in the
output of the second one. `ScanPage()` opens the campaign of the last
session, another one with `ScanPage(campaign="...")` or on the page. VS Code's webview allows no request to
127.0.0.1, so the page talks to the kernel over the widget's comm channel
(`widget.py`), as the module, spacer and FE pages do. The kernel answers
in worker threads and stays free. A calculation is its own process,
detached from the kernel: it goes on through a kernel restart or
interrupt, and the next `ScanPage()` finds it again.

A kernel shows one page, `scan_pipeline` is configured for one campaign
and one module per process: a new `ScanPage()` closes the one before.
Separate from `WB2-LC3/scan_comparison.ipynb` for the same reason, a
change of module on the page would clear the scans that notebook has
loaded.

The same page in a browser tab, on a server of its own:

    cd 4_experiments/11_scan_to_simulation
    python -m scanapp.app          # http://127.0.0.1:8772/

## Folders

A campaign is a folder `data/<campaign>/`:

| folder | content |
|---|---|
| `raw/` | the scanner STLs, watched by the page (new files show up within 3 s; files chosen on the page are copied here in pieces, never overwritten; in a browser tab a drop does the same, VS Code takes a dropped file for itself and opens it in a tab) |
| `cache/` | the pipeline caches of `WB2-LC3/scripts/scan_pipeline.py`, the same files the notebook reads |
| `scan_registry.json` | scans the code registry does not list, entered by the app from the file name |
| `app/module.json`, `ui.json` | the module of the comparison, the choices of the page (tab, compared scans, cut, scales) |
| `app/status.json`, `engine.log`, `progress.json` | the last calculation |
| `app/views/<kind><tag>/<scan>/` | what the page draws: `summary.json`, `heat.json`, `mesh.bin`, `timing.json`, `sections_<x/y/z>_v1.json` |
| `app/views/<kind><tag>/_design/` | the cuts of the analytical module |

The per-scan results (h arrays, as-built surfaces) go to
`WB2-LC3/Output/` for WB2-LC3, as from the notebook, and to
`data/<campaign>/output/` for any other campaign. So the 15 scans
of WB2-LC3 the notebook computed are ready in the app without a
calculation, and a scan calculated in the app is ready in the notebook.

## Scan ids from file names

The registry in `scan_pipeline.py` wins. A file it does not know gets
`<specimen>_<yyyymmdd>`: specimen = last word of letters and a number
(`WB2-LC3-M5.stl` → M5, no project, mix, version or age and nothing of
the campaign name), `E0x-K` → EK0x, date = last 8 digits (yyyymmdd or ddmmyyyy). `ausschalen` in the name = scanned
at demoulding; `8Tage` = 8 days after demoulding; otherwise the
demoulding date of an earlier scan of the same specimen. Corrections go
into `scan_registry.json` by hand and reach the open page; an entry that
does not read is left out with a line on the page, the file stays as it
is until it reads again. An added scan gets its label, its age
and the half-turn of its specimen but no group: the sets of the notebook
stay the lines of `SCAN_REGISTRY`, a new scan enters them by one more
line there. In another campaign those lines do not count.

## Module

Presets of `1_geometry/01_differentiable_geometry/presets` (WB2.0, WB1.0, saved ones),
type TMSEB / TMSE / TMS and the seven parameters (the slit follows from
the facets, `s_width` and `s_depth` change nothing in the geometry). Every
module has its own stored results, also its own alignment, h columns
and as-built surfaces (`scan_pipeline.configure` cache tag; WB2.0 TMSEB =
the untagged campaign files, which no other module touches). A parameter
set to 0 stays 0 in Method 1 (e_y of WB1.0). A module saved as a preset
also opens in the module page; an existing preset is replaced only after
asking.

## Calculation

`python -m scanapp.engine <campaign> <scan> ...` runs as its own
process, scan by scan: pipeline (alignment, Methods 1–3, thickness,
bolt holes), aligned mesh, positioning fields and full-resolution h,
views. Each step reads its cache when there, so only missing steps
compute; Recalculate deletes the scan's caches first, as Calculate does
after asking for a scan marked changed (its STL differs from the stored
results, by date or size). A file that does not read as an STL fails
before anything stored is deleted. Earlier scans of a specimen run first. About 0h05m00s per
new scan. The status bar follows `app/status.json` and the stage the
pipeline writes to `app/progress.json` (`scan_pipeline._progress`).

## Analysis

Up to three scans compared at a time (red, blue, orange; design black):

- Sections: cut at x, y or z = const, slider over the whole module with
  a fixed window, sweep; thickness across the wall at the marks of
  `scan_explorer` (design over scan), top view with Δh and the cut. Drawn
  in true proportions (×1); ×2/×5/×10 exaggerate z and the axis says so.
  Every cut is stored as a ladder per scan and direction (2 mm in x and
  y, 1 mm in z, about 1 MB per scan, 3 s per direction to build; the
  server builds them in the background and the engine after a
  calculation), so the page moves the cut from memory at screen rate.
  The wall measurement is `scan_explorer._wall_at` vectorised (same
  numbers, about 40 times faster).
- Heatmap: Δh = h_scan − h (bands, white within ±0.5 mm), h_scan, d_pos,
  one scale for the compared scans.
- 3D view: the aligned meshes side by side with one camera, coloured by
  Δh or d_pos, design outline on top.
- Results: alignment, surface rms per method, fitted parameters, h,
  d_pos, bolt holes, computing time per scan; CSV into the results
  folder (`scan_results_<kind><tag>.csv`).

## Checks

`tests/test_scanapp.py` runs in a temporary campaign: scan ids, the wall
measurement against `scan_explorer`, the stored cuts, the page without a
server, the widget's requests (pieces, base64, campaign switch) and a real
kernel answering over the comm channel. `run_all_checks.py` runs them,
imports `scanapp.widget` and executes the notebook.
