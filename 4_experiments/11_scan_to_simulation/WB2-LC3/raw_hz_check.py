"""h_scan vs h_analytical, both MEASURED, at full resolution.

For each module the ORIGINAL raw scan mesh (2-3 M triangles, no
decimation) is floor-stripped, aligned with the archived pose (drift
asserted to reproduce the cached ICP residual), and cut by vertical
lines. Two fields are extracted on the same lines:

- h_scan: on a plan grid of vertical lines (spacing h/2), the vertical
  extent of every wall of the scan (an upward-facing crossing followed
  directly by a downward-facing one) that overlaps a wall of the
  analytical solid (scan_pipeline.vertical_line_thickness).
- h_analytical: at the same (x,y) column, all crossings of the
  ANALYTICAL solid are paired into material intervals and the interval
  nearest the scan point's own z is taken -- the design's distance from
  the lower facet to the upper facet of the same wall. Columns through
  openings (no crossings) or grazing an exactly-vertical analytical
  side wall (odd crossing count) are NaN.

Outputs (Output/): M*_hz_raw_points.npy (upper crossings of the scan walls),
M*_hz_raw_values.npy (h_scan), M*_h_analytical.npy (paired reference,
NaN where invalid), hz_scan_vs_analytical.json (summary).

Rerun after any alignment change. Run with the project venv from the
repo root:  ./Parametrization/bin/python 3D-Scans/WB2-LC3/raw_hz_check.py
"""
import gc
import json
import os
import pickle
import sys

import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# public repository: the waterbomb package of stage 01, first on the path
REPO = os.path.abspath(os.path.join(BASE_DIR, "..", "..", "..", "1_geometry", "01_differentiable_geometry"))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from waterbomb.symmetric.scan import build_nominal_mesh, load_scan, register_scan

sys.path.insert(0, os.path.join(BASE_DIR, "scripts"))
import scan_pipeline as sp                      # noqa: E402  (same OUT / cache as the pipeline)

OUT = sp.OUT
CACHE = sp.CACHE_DIR                            # data/WB2-LC3/cache, written by scan_comparison.ipynb
BASE_KWARGS = dict(a=120, b=330, c=80, e_x=40, e_y=20, gamma=0.524, h=15)
MODULES = sys.argv[1:] or ["M1", "M2", "M3", "M4"]
SEED = 0
# Mould-face trust bound: the underside is cast AGAINST the formwork, so
# it cannot deviate from the design underside by more than a small sag.
# A column whose scan bottom face violates this is scan-inconsistent
# (sweep drift / attached formwork / fill) and its shell-to-shell
# thickness must not enter the statistics.
TRUST_TOL = 2.0

nominal_mesh, _, _, _ = build_nominal_mesh(BASE_KWARGS, kind="TMSEB", part=0)
Z_TOP = nominal_mesh.bounds[1, 2] + 50.0


def h_scan_field(mesh):
    """Thickness along z on the plan grid of vertical lines of
    sp.vertical_line_thickness (the walls of the scan paired with the walls
    of the design they overlap). Returns the upper crossings, the vertical
    extents h_scan and the two face elevations (z_top, z_bot)."""
    pts, hz, _ = sp.vertical_line_thickness(mesh, nominal_mesh, BASE_KWARGS["h"])
    return pts, hz, pts[:, 2], pts[:, 2] - hz


def h_analytical_field(points):
    """Paired analytical reference at each scan sample's column: the
    interval extent AND its two face elevations (ana_top, ana_bot)."""
    origins = np.column_stack([points[:, 0], points[:, 1],
                               np.full(len(points), Z_TOP)])
    dirs = np.tile([0.0, 0.0, -1.0], (len(points), 1))
    loc, iray, _ = nominal_mesh.ray.intersects_location(origins, dirs,
                                                        multiple_hits=True)
    h_ana = np.full(len(points), np.nan)
    ana_top = np.full(len(points), np.nan)
    ana_bot = np.full(len(points), np.nan)
    order = np.argsort(iray, kind="stable")
    iray_s, z_s = iray[order], loc[order][:, 2]
    bounds = np.searchsorted(iray_s, np.arange(len(points) + 1))
    for r_idx in range(len(points)):
        zs = np.sort(z_s[bounds[r_idx]:bounds[r_idx + 1]])[::-1]
        if len(zs) == 0:
            continue                       # opening / off-footprint
        zs = zs[np.concatenate([[True], np.diff(zs) < -1e-6])]
        if len(zs) % 2 == 1:
            continue                       # grazing a vertical side wall
        ivals = zs.reshape(-1, 2)          # rows: (z_hi, z_lo), descending
        pz = points[r_idx, 2]
        d = np.where(pz > ivals[:, 0], pz - ivals[:, 0],
                     np.where(pz < ivals[:, 1], ivals[:, 1] - pz, 0.0))
        k = int(np.argmin(d))
        h_ana[r_idx] = ivals[k, 0] - ivals[k, 1]
        ana_top[r_idx], ana_bot[r_idx] = ivals[k, 0], ivals[k, 1]
    return h_ana, ana_top, ana_bot


summary_path = os.path.join(OUT, "hz_scan_vs_analytical.json")
summary = {}
if os.path.exists(summary_path):
    with open(summary_path) as f:
        summary = json.load(f)
for name in MODULES:
    with open(os.path.join(CACHE, f"{name}_seed{SEED}.pkl"), "rb") as f:
        r = pickle.load(f)
    mesh, points, _ = load_scan(sp.SCAN_PATHS[name],          # data/WB2-LC3/raw/
                                cache=True, seed=SEED, force_mesh=True)
    pts_clean = points
    if r["floor_info"].get("floor_detected", True):
        cF = np.asarray(r["floor_info"]["floor_centroid"], float)
        nF = np.asarray(r["floor_info"]["floor_normal"], float)
        keep = np.abs((mesh.triangles_center - cF) @ nF) > 12.0
        mesh.update_faces(keep)
        mesh.remove_unreferenced_vertices()
        pts_clean = points[np.abs((points - cF) @ nF) > 12.0]
    # the former method only (untagged pickles): four sign patterns + half-turn
    matrix, _, icp_rms, _ = register_scan(pts_clean, nominal_mesh, seed=SEED, coarse="signs4")
    drift = abs(icp_rms - r["icp_rms"])
    print(f"{name}: FULL-RES {len(mesh.faces):,} tri | icp drift {drift:.2e}",
          flush=True)
    assert drift < 1e-3
    mesh.apply_transform(sp.oriented(matrix, r))    # the half-turn the pipeline chose

    pts_ok, hz, z_top, z_bot = h_scan_field(mesh)
    h_ana, ana_top, ana_bot = h_analytical_field(pts_ok)
    d_top = z_top - ana_top          # open (screeded) face: overfill lives here
    d_bot = z_bot - ana_bot          # mould face: physically bounded near zero
    trust = np.isfinite(h_ana) & (np.abs(d_bot) <= TRUST_TOL)
    np.save(os.path.join(OUT, f"{name}_hz_raw_points.npy"), pts_ok)
    np.save(os.path.join(OUT, f"{name}_hz_raw_values.npy"), hz)
    np.save(os.path.join(OUT, f"{name}_h_analytical.npy"), h_ana)
    np.save(os.path.join(OUT, f"{name}_d_top.npy"), d_top)
    np.save(os.path.join(OUT, f"{name}_d_bot.npy"), d_bot)
    np.save(os.path.join(OUT, f"{name}_h_trust.npy"), trust)

    ok = np.isfinite(h_ana)
    dev = hz[ok] - h_ana[ok]
    dev_t = hz[trust] - h_ana[trust]
    summary[name] = {
        "n_columns": int(len(hz)), "n_valid_pairs": int(ok.sum()),
        "trusted_frac_of_pairs": round(float(trust.sum() / max(ok.sum(), 1)), 4),
        "h_scan_mean_all": round(float(hz.mean()), 3),
        "h_scan_mean_trusted": round(float(hz[trust].mean()), 3),
        "h_analytical_frac_exactly_15": round(float(np.mean(np.abs(h_ana[ok] - 15) < 1e-3)), 4),
        "dev_mean_trusted": round(float(dev_t.mean()), 3),
        "dev_p95_trusted": round(float(np.percentile(dev_t, 95)), 3),
        "dev_max_trusted": round(float(dev_t.max()), 3),
        "dev_mean_all_pairs": round(float(dev.mean()), 3),
        "frac_above_8mm_all_pairs": round(float(np.mean(dev > 8)), 4),
        "d_top_mean_trusted": round(float(d_top[trust].mean()), 3),
        "d_bot_mean_untrusted": round(float(np.nanmean(np.where(ok & ~trust, d_bot, np.nan)), )
                                      if (ok & ~trust).sum() else 0.0, 3),
    }
    print(f"   h_scan mean all {hz.mean():.2f} | trusted columns "
          f"{100*trust.sum()/max(ok.sum(),1):.1f}%: h_scan {hz[trust].mean():.2f}, "
          f"dev {dev_t.mean():+.2f} (p95 {np.percentile(dev_t,95):+.2f}, "
          f"max {dev_t.max():+.2f}) | d_top trusted {d_top[trust].mean():+.2f} | "
          f"untrusted d_bot mean "
          f"{np.nanmean(np.where(ok & ~trust, d_bot, np.nan)) if (ok & ~trust).sum() else 0:+.2f}",
          flush=True)
    del mesh, points, pts_clean
    gc.collect()

with open(summary_path, "w") as f:
    json.dump(summary, f, indent=1)
print("done", flush=True)
