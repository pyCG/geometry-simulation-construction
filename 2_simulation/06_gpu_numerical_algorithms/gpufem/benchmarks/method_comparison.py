"""Merge the single-GPU method runs (results/m3_methods.csv) and the multi-GPU runs (results/m3_multigpu.csv) into
results/method_comparison.csv, one row per (problem, method, GPUs), and print the ranking by time to solution at
the largest size.

Run:  python benchmarks/method_comparison.py
"""
import csv

from _common import RESULTS, write_csv


def read(name, gpu="B200"):
    path = (RESULTS if gpu == "B200" else RESULTS / "h100") / name
    if not path.exists():
        return []
    with path.open() as fh:
        return list(csv.DictReader(fh))


def merge():
    rows = []
    for gpu in ("B200", "H100"):
        rows += merge_gpu(gpu)
    return rows


def merge_gpu(gpu):
    rows = []
    for r in read("m3_methods.csv", gpu):
        rows.append(dict(source="m3_methods", gpu=gpu, gpus=1, problem=f"n={r['n']}^3 amp={r['amplitude']}", dofs=r["dofs"],
                         family=r["family"], method=r["method"], converged=r["converged"],
                         iterations=r["iterations"], reductions=r["reductions"],
                         reductions_per_iteration=r["reductions_per_iteration"], t_setup_s=r["t_setup"],
                         t_solve_s=r["t_solve"], ms_per_iteration=r["ms_per_iteration"], GB_moved=r["GB_moved"],
                         pct_of_6400GBs=r["pct_of_6400GBs"], efficiency="", true_residual=r["true_residual"]))
    for r in read("m3_multigpu.csv", gpu):
        rows.append(dict(source="m3_multigpu", gpu=gpu, gpus=r["gpus"], problem=f"{r['scaling']} {r['shape']} box",
                         dofs=r["dofs"], family="5 multi-GPU", method=f"{r['method']} jacobi (NCCL)",
                         converged=r["converged"], iterations=r["iterations"],
                         reductions=round(float(r["allreduce_per_iteration"]) * int(r["iterations"]), 1),
                         reductions_per_iteration=r["allreduce_per_iteration"], t_setup_s="",
                         t_solve_s=r["t_solve"], ms_per_iteration=r["ms_per_iteration"], GB_moved="",
                         pct_of_6400GBs=r["pct_of_6400GBs_per_gpu"], efficiency=r["efficiency"],
                         true_residual=r["true_residual"]))
    return rows


if __name__ == "__main__":
    rows = merge()
    print("written", write_csv(rows, "method_comparison.csv"))
    single = [r for r in rows if r["source"] == "m3_methods" and r["gpu"] == "B200"]
    for problem in sorted({r["problem"] for r in single}, key=lambda p: (int(p.split("=")[1].split("^")[0]), p)):
        sub = sorted([r for r in single if r["problem"] == problem], key=lambda r: float(r["t_solve_s"]))
        print(f"\n{problem}, {sub[0]['dofs']} DOFs")
        for i, r in enumerate(sub, 1):
            print(f"  {i:>2} {r['method']:<28} {float(r['t_solve_s']):9.3f} s  its {r['iterations']:>6}  "
                  f"red {float(r['reductions']):8.0f}  {float(r['pct_of_6400GBs']):5.1f} %  conv {r['converged']}")
