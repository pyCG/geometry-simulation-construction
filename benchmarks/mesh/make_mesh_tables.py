"""Rebuild the mesh benchmark tables from the result files of this folder (no number is typed by hand).

    python benchmarks/mesh/make_mesh_tables.py

Sources (relative to this folder):
  element_study/linear.json                    linear WB1.0 module quarter, 5 elements x 5 sizes: k, unknowns, times, quality
  element_study/solvers.json                   linear solvers on the reduced system of the quarter, l_e 20 mm
  element_study/nonlinear.json                 nonlinear element study of the quarter (Cementitious2, M7)
  element_verification/element_verification.json   single elements, patches, cantilever, gates
  quality_wb10_module.csv                      scaled Jacobian of the full module meshes (extract_quality.py)
"""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
ES = HERE / "element_study"
EL = ("TET10", "Hex20R", "Hex20", "Hex20W", "Hex27")


def js(path):
    return json.loads(Path(path).read_text())


def gci(h, f):
    """Observed order p, Richardson value and fine-grid GCI (Celik et al. 2008, non-uniform ratios) of three levels, finest first.
    The same formula as element_study/report.py."""
    (h1, h2, h3), (f1, f2, f3) = h, f
    r21, r32 = h2 / h1, h3 / h2
    e21, e32 = f2 - f1, f3 - f2
    s = np.sign(e32 / e21)
    g = lambda p: p - abs(np.log(abs(e32 / e21)) + np.log((r21 ** p - s) / (r32 ** p - s))) / np.log(r21)   # noqa: E731
    try:
        p = brentq(g, 0.05, 20)
    except ValueError:
        p = float("nan")
    return p, (r21 ** p * f1 - f2) / (r21 ** p - 1), 1.25 * abs(e21 / f1) / (r21 ** p - 1)


def quality():
    lin = js(ES / "linear.json")
    sizes = sorted({v["l_e"] for v in lin.values()}, reverse=True)
    print("## 1 Scaled Jacobian per element and size (module quarter, min / mean over the elements)\n")
    print("| element | " + " | ".join(f"l_e {s:g}" for s in sizes) + " |")
    print("|---|" + "---|" * len(sizes))
    for el in EL:
        cells = []
        for s in sizes:
            q = lin[f"{el}_le{s:g}"]["quality"]
            if el == "TET10":   # the tetrahedra themselves; sj_min/sj_mean of a TET10 record are those of the hex columns it is cut from
                cells.append(f"{q['tet_sj_min']:.3f} / {q['tet_sj_mean']:.3f}")
            else:
                cells.append(f"{q['sj_min']:.3f} / {q['sj_mean']:.3f}")
        print(f"| {el} | " + " | ".join(cells) + " |")
    print("\nTET10: tetrahedron scaled Jacobian (mesh_quality.tet_scaled_jacobian, normalised to 1 for the regular tetrahedron; the right-angled reference tetrahedron scores 0.707), "
          "share below 0.2: " + ", ".join(f"l_e {s:g} {100 * lin[f'TET10_le{s:g}']['quality']['tet_sj_below_0p2']:.1f} %"
                                          for s in sizes) + ".")
    rows = list(csv.DictReader(open(HERE / "quality_wb10_module.csv")))
    print("\n## 2 Wedge tips (Hex20R -> Hex20W), full WB1.0 module\n")
    print("| l_e [mm] | Hex20R elements | Hex20R SJ min | Hex20R share < 0.2 | Hex20W elements | Hex20W SJ min | Hex20W share < 0.2 |")
    print("|---|---|---|---|---|---|---|")
    by = {(r["element"], float(r["l_e"])): r for r in rows}
    for s in sorted({float(r["l_e"]) for r in rows}, reverse=True):
        a, b = by[("Hex20R", s)], by[("Hex20W", s)]
        print(f"| {s:g} | {a['elements']} | {float(a['sj_min']):.3f} | {100 * float(a['share_below_0.2']):.1f} % | "
              f"{b['elements']} | {float(b['sj_min']):.3f} | {100 * float(b['share_below_0.2']):.1f} % |")
    print()


def verification():
    d = js(HERE / "element_verification" / "element_verification.json")
    print(f"## 3 Element verification ({d['meta']['date']})\n")
    print("| element | spurious modes, one element | spurious modes, patches (max) | patch test error, straight patches (max) | "
          "cantilever w / w_ref, nu 0.2 | nu 0.49 |")
    print("|---|---|---|---|---|---|")
    kinds = []
    for e in d["elements"]:
        if e["kind"] not in kinds:
            kinds.append(e["kind"])
    for k in kinds:
        single = max(e["K"]["spurious"] for e in d["elements"] if e["kind"] == k and "K" in e) \
            if any("K" in e for e in d["elements"]) else None
        pats = [p for p in d["patches"] if p["kind"] == k]
        spur = max(p["K"]["spurious"] for p in pats)
        errs = [max(p["patch"][x] for x in ("disp_u_err", "disp_sig_err", "force_u_err", "force_sig_err"))
                for p in pats if "curved" not in p["name"] and p["K"]["spurious"] == 0 and "patch" in p]
        cant = {c["nu"]: c["ratio_ref"] for c in d["cantilever"] if c["kind"] == k and c["mesh"] == "20x4x2"}
        print(f"| {k} | {single} | {spur} | {max(errs):.1e} | {cant.get(0.2, float('nan')):.4f} | {cant.get(0.49, float('nan')):.4f} |")
    print("\nGates failed:")
    for g in d["gates_failed"]:
        print("  - " + g)
    print()


def convergence():
    lin = js(ES / "linear.json")
    rows = {}
    for el in EL:
        L = sorted((v for v in lin.values() if v["element"] == el), key=lambda v: -v["l_e"])
        h = [v["l_e"] for v in L]
        k = [v["k"] / 1e3 for v in L]
        p, kx, G = gci(h[-1:-4:-1], k[-1:-4:-1])
        rows[el] = (L, p, kx, G)
    ref = float(np.mean([rows[e][2] for e in ("Hex20", "Hex27")]))
    print(f"## 4 Linear convergence (module quarter, w = 1 mm), reference k = {ref:.4f} kN/mm "
          "(mean of the Richardson values of Hex20 and Hex27)\n")
    print("| element | unknowns l_e 40 -> 10 | error l_e 40 | error l_e 10 | observed order | Richardson k [kN/mm] | GCI fine |")
    print("|---|---|---|---|---|---|---|")
    for el, (L, p, kx, G) in rows.items():
        e40, e10 = (abs(L[0]["k"] / 1e3 - ref) / ref, abs(L[-1]["k"] / 1e3 - ref) / ref)
        print(f"| {el} | {L[0]['dofs']} -> {L[-1]['dofs']} | {100 * e40:.2f} % | {100 * e10:.2f} % | {p:.2f} | {kx:.4f} | {100 * G:.2f} % |")
    print()


def solver_impact():
    sv = js(ES / "solvers.json")
    lin = js(ES / "linear.json")
    print("## 5 Downstream solver impact (module quarter, l_e 20 mm, M1 CPU)\n")
    print("| element | retained unknowns | nnz(K_r) | nnz(L) | CHOLMOD supernodal METIS | PCG + SA-AMG | PCG + Jacobi |")
    print("|---|---|---|---|---|---|---|")
    for el in EL:
        s = sv[el]["solvers"]
        a, j = s["PCG + SA-AMG (rigid-body modes)"], s["PCG + Jacobi"]
        print(f"| {el} | {sv[el]['retained']} | {sv[el]['nnz_Kr']} | {lin[f'{el}_le20']['nnz_L']} | "
              f"{s['CHOLMOD supernodal metis']['seconds']:.2f} s | {a['iterations']} it, {a['seconds']:.2f} s | "
              f"{j['iterations']} it, {j['seconds']:.2f} s |")
    bench = js(ES / "solver_bench.json")
    print(f"\nRepeated timing ({bench['machine']['cpu']}; warm-up discarded, median and min-max of the repeats, solver_bench.py):\n")
    print("| element | CHOLMOD supernodal METIS factor | solve | flops of the factorisation |")
    print("|---|---|---|---|")
    for el in EL:
        v = bench["bench"][f"{el}_le20_chol_sn_metis"]
        f, so = v["factor"], v["solve"]
        print(f"| {el} | {f['median']:.3f} s ({f['min']:.3f}-{f['max']:.3f}, n {f['n']}) | {so['median'] * 1e3:.1f} ms | "
              f"{v['flops_factor']:.3g} |")
    nl = js(ES / "nonlinear.json")
    print("\nNonlinear runs of the quarter (same machine, one after the other):\n")
    print("| element | law | l_e [mm] | unknowns | steps in equilibrium | F_max [kN] | run time |")
    print("|---|---|---|---|---|---|---|")
    for k, v in sorted(nl.items(), key=lambda kv: (kv[1]["law"], -kv[1]["l_e"], EL.index(kv[1]["element"]))):
        if not v.get("F_max"):
            continue
        s = int(round(v["seconds"]))
        print(f"| {v['element']} | {v['law']} | {v['l_e']:g} | {v['dofs']} | {v['converged']} / {v['steps']} | {v['F_max']:.2f} | "
              f"{s // 3600}h{s % 3600 // 60:02d}m{s % 60:02d}s |")
    print()


def end_to_end():
    lin = js(ES / "linear.json")
    print("## 6 Geometry -> mesh -> solution, linear quarter, l_e 20 mm (M1 CPU, one process)\n")
    print("| element | unknowns | geometry | mesh | assembly | constraints | factor | solve | total |")
    print("|---|---|---|---|---|---|---|---|---|")
    parts = ("geometry", "mesh", "assembly", "constraints", "factor", "solve")
    for el in EL:
        v = lin[f"{el}_le20"]
        t = v["times"]
        print(f"| {el} | {v['dofs']} | " + " | ".join(f"{t[p]:.3f} s" for p in parts) + f" | {sum(t[p] for p in parts):.2f} s |")
    print()


if __name__ == "__main__":
    quality()
    verification()
    convergence()
    solver_impact()
    end_to_end()
