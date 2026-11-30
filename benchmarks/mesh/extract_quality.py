"""Scaled-Jacobian summary of the swept meshes of a mesh study (fesolver.mesh_study), without the per-element view data.

    python extract_quality.py <study folder> [--out quality_wb10_module.csv]

<study folder> is simulations/mesh_studies/<study>/ of a solver checkout (quality/<EL>_le<l_e>.json, written by
mesh_study.quality_level). One row per element and size: the counts and the scaled Jacobian of every element (smallest value over
its corners, fesolver/mesh_quality.py), the shares below 0.1 / 0.2 / 0.3 / 0.5, and the date the record was computed.
Only the swept hexahedra (Hex20R, Hex20W, Hex27) are kept: the TET10 records of studies before 27 Nov 2026 come from Gmsh,
which the solver no longer uses.
"""
import argparse
import csv
import json
from pathlib import Path

KEEP = ("Hex20R", "Hex20W", "Hex27")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "quality_wb10_module.csv")
    a = ap.parse_args()
    rows = []
    for f in sorted((a.folder / "quality").glob("*.json")):
        d = json.loads(f.read_text())
        if d["element"] not in KEEP:
            continue
        i, s = d["info"], d["stats"]
        rows.append(dict(element=d["element"], l_e=d["l_e"], elements=s["n"], nodes=i.get("nodes"), dofs=i.get("dofs"),
                         layers=i.get("layers"), collapsed_corners=i.get("n_collapsed"),
                         sj_min=s["q_min"], sj_mean=s["q_mean"], sj_p05=s["q_p05"],
                         **{f"share_below_{k}": v for k, v in s["share_below"].items()},
                         **{f"count_below_{k}": v for k, v in s["count_below"].items()},
                         mesh_seconds=d.get("mesh_seconds"), quality_seconds=d.get("quality_seconds"), computed=d.get("computed")))
    rows.sort(key=lambda r: (KEEP.index(r["element"]), -r["l_e"]))
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {a.out.name}: {len(rows)} rows")


if __name__ == "__main__":
    main()
