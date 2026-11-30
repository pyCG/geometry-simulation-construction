# Scan app

A page for a scan campaign. It watches a folder of STL files, compares each scan with the designed module, computes the
results once and stores them.

## Run it

In a notebook: open `../notebooks/scan_app.ipynb` and run the two cells. The page opens in the output of the second one.
`ScanPage()` reopens the campaign of the last session, `ScanPage(campaign="...")` opens another. VS Code's webview blocks
requests to 127.0.0.1, so the page talks to the kernel over the widget's comm channel (`widget.py`).

In a browser tab, on its own server:

```bash
cd 4_experiments/11_scan_to_simulation
python -m scanapp.app          # http://127.0.0.1:8772/
```

One kernel shows one page, because `scan_pipeline` is set up for one campaign and one module per process. A new
`ScanPage()` closes the previous one.

## Campaign folder

| Folder | Content |
|---|---|
| `data/<campaign>/raw/` | The scanner STLs. New files show up on the page within 3 s; files added from the page are copied here, never overwritten |
| `data/<campaign>/cache/` | Pipeline caches of `WB2-LC3/scripts/scan_pipeline.py`, the same files the notebook reads |
| `data/<campaign>/scan_registry.json` | Scans the code registry does not list, added from their file names |
| `data/<campaign>/app/` | The chosen module, page settings, status of the last calculation, and the views the page draws |

Per-scan results go to `data/<campaign>/output/`, or to `WB2-LC3/Output/` for the WB2-LC3 campaign. So the 15 WB2-LC3 scans
the notebook computed open in the app without a new calculation, and the other way round.

## Scan names

The registry in `scan_pipeline.py` wins. Any other file gets the id `<specimen>_<yyyymmdd>`: the specimen is the last word
made of letters and a number (`WB2-LC3-M5.stl` gives M5), and the date is the last 8 digits. `ausschalen` in the name means
scanned at demoulding, `8Tage` means 8 days after demoulding. Corrections go into `scan_registry.json` by hand.

## Module

Choose a preset from `1_geometry/01_differentiable_geometry/presets` (WB2.0, WB1.0 or a saved one), the type (TMSEB, TMSE,
TMS) and the seven parameters. Each module keeps its own stored results. A parameter set to 0 stays 0 in the refit (e_y of
WB1.0).

## Calculation

`python -m scanapp.engine <campaign> <scan> ...` runs as its own process, scan by scan, so it survives a kernel restart and
the next `ScanPage()` finds it again. Each step reads its cache when it exists, so only missing steps run. Recalculate
deletes a scan's caches first. A new scan takes about 0h05m00s. The status bar follows `app/status.json` and
`app/progress.json`.

## Analysis

Up to three scans at a time (red, blue, orange; design in black):

- **Sections** at x, y or z = const, with a slider and sweep, in true proportions or with z exaggerated (×2, ×5, ×10).
  Cuts are stored every 2 mm in x and y and every 1 mm in z (about 1 MB per scan), so the slider moves without
  recomputing. The wall measurement is a vectorised version of `scan_explorer._wall_at`, same numbers, about 40 times faster.
- **Heatmap** of the thickness deviation Δh = h_scan - h (white within ±0.5 mm), the scanned thickness, or the position
  deviation d_pos, on one scale for all compared scans.
- **3-D view** of the aligned meshes side by side, coloured by Δh or d_pos.
- **Results**: alignment, surface error, fitted parameters, thickness, bolt holes and computing time per scan, with a CSV
  export.

## Tests

`tests/test_scanapp.py` runs in a temporary campaign: scan ids, the wall measurement against `scan_explorer`, the stored
cuts, the page without a server, the widget's requests and a real kernel answering over the comm channel.
