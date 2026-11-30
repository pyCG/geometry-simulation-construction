"""Rebuild the benchmark tables of stage 06 from the stored result files (no number is typed by hand).

    python benchmarks/make_tables.py            # prints both tables as Markdown

Sources (relative to this folder):
  gpu_solver/runs/M1_CPU_nl_meta.json          the CPU run on the Apple M1 Pro (CHOLMOD)
  gpu_solver/runs/H100_<id>/nl_meta.json       the H100 runs D1, D2, K01, K03, P1, P2, P3 (one job, same node)
  gpu_solver/combos_v10_h100.json              the collected combination table, incl. K05 (failed, no meta)
  multigpu/m3_multigpu_h100.csv                gpufem multi-GPU Jacobi-PCG on 1, 2, 4 H100

Solve time of a run = its `seconds` minus `record_seconds` (the step recorder of the workflow), as in combos.py collect.
Peak = largest force of the steps in equilibrium (relative residual <= the case tolerance).
"""
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE / "gpu_solver" / "runs"

ROWS = [  # id, hardware, linear solve, operator, precision (descriptions of the switches each run used, see combos.py)
    ("CPU", "Apple M1 Pro", "direct (CHOLMOD)", "assembled", "FP64"),
    ("D1", "NVIDIA H100", "direct (cuDSS)", "assembled", "FP64"),
    ("D2", "NVIDIA H100", "direct (cuDSS)", "assembled", "FP32 + FP64 refinement"),
    ("K01", "NVIDIA H100", "CG + kept factor", "assembled", "FP64"),
    ("K03", "NVIDIA H100", "CG + kept factor", "**matrix-free**", "FP64"),
    ("P3", "NVIDIA H100", "as D1, rovings also on the GPU", "assembled", "FP64"),
    ("K05", "NVIDIA H100", "CG + algebraic multigrid", "assembled", "FP64"),
]


def hms(seconds, decimals=0):
    if decimals == 0:
        s = int(round(seconds))
        return f"{s // 3600}h{(s % 3600) // 60:02d}m{s % 60:02d}s"
    m, s = divmod(seconds, 60)
    h, m = divmod(int(m), 60)
    return f"{h}h{m:02d}m{s:0{3 + decimals}.{decimals}f}s"


def meta(run_id):
    path = RUNS / ("M1_CPU_nl_meta.json" if run_id == "CPU" else f"H100_{run_id}/nl_meta.json")
    return json.loads(path.read_text()) if path.exists() else None


def solve_seconds(m):
    return m["seconds"] - m.get("record_seconds", 0.0)


def curve(m):
    c = m["curve"]
    tol = float(m["analysis"].get("tol", 0.05))
    F = np.asarray(c["F"], float)
    ok = np.asarray(c["resid"]) <= tol
    return F, ok, np.asarray(c["iters"]), np.asarray(c["w"], float)


def solver_table():
    combos = {r["id"]: r for r in json.loads((HERE / "gpu_solver" / "combos_v10_h100.json").read_text())["rows"]}
    cpu = meta("CPU")
    t_cpu = solve_seconds(cpu)
    F_ref, ok_ref, _, _ = curve(meta("D1"))
    print(f"WB1.0 module: {cpu['elements']} {cpu['element']} elements ({cpu['mesher']} mesh, l_e {cpu['l_e']:g} mm), "
          f"{cpu['dofs']} unknowns, {cpu['n_steps']} load steps")
    print()
    print("| Run | Hardware | Linear solve | Operator | Precision | Time | Speed-up vs M1 |")
    print("|---|---|---|---|---|---|---|")
    facts = []
    for rid, hw, lin, op, prec in ROWS:
        m = meta(rid)
        if m is None:  # no finished run: the status of the collected table
            status = combos[rid]["status"]
            short = status.split(":")[0]
            print(f"| {rid} | {hw} | {lin} | {op} | {prec} | {short} | — |")
            facts.append(f"{rid}: {status}")
            continue
        t = solve_seconds(m)
        x = t_cpu / t
        print(f"| {rid} | {hw} | {lin} | {op} | {prec} | {hms(t)} | {x:.1f}× |")
        F, ok, its, w = curve(m)
        k = min(len(F), len(F_ref))
        both = ok[:k] & ok_ref[:k]
        dF = float(np.max(np.abs(F[:k][both] - F_ref[:k][both]) / np.abs(F_ref[:k][both])))
        i_pk = int(np.argmax(np.where(ok, F, -np.inf)))
        facts.append(f"{rid}: {t:.2f} s, Newton iterations {int(its.sum())}, steps in equilibrium {int(ok.sum())}/{len(F)}, "
                     f"peak {F[i_pk] / 1e3:.2f} kN at w {w[i_pk]:.1f} mm, max |dF|/F vs D1 {dF:.2g}")
    print()
    for f in facts:
        print("  " + f)
    print()


def scaling_table():
    rows = list(csv.DictReader(open(HERE / "multigpu" / "m3_multigpu_h100.csv")))
    pick = [r for r in rows if r["method"] == "pcg" and (
        (r["scaling"] == "strong" and r["shape"] == "160x160x160") or (r["scaling"] == "weak" and r["gpus"] in ("1", "4")))]
    print("| Scaling | Unknowns | GPUs | Iterations | Solve time | Efficiency |")
    print("|---|---|---|---|---|---|")
    for r in pick:
        dofs = int(r["dofs"]) // (int(r["gpus"]) if r["scaling"] == "weak" else 1)
        unknowns = f"{dofs:,}" + (" per GPU" if r["scaling"] == "weak" else "")
        print(f"| {r['scaling']} | {unknowns} | {r['gpus']} | {r['iterations']} | {hms(float(r['t_solve']), 1)} | "
              f"{float(r['efficiency']):.2f} |")
    s = {r["gpus"]: float(r["t_solve"]) for r in pick if r["scaling"] == "strong"}
    print()
    print(f"  strong 160^3: T(1)/T(4) = {s['1'] / s['4']:.1f}")


if __name__ == "__main__":
    solver_table()
    scaling_table()
