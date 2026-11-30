"""H6 multi-GPU: distributed Jacobi-PCG and pipelined CG (gpufem.multigpu, NCCL) on 1, 2 and 4 GPUs of one node.

Problem as M1 (clamped at z = 0, traction (0, 0, -1) on z = 1, relative residual 1e-8), box mesh.
  strong scaling: n^3 elements on p GPUs; efficiency = T(1) / (p T(p)) of the time to solution
  weak scaling:   n0 x n0 x (p n0) elements on p GPUs (the same slab per GPU); the iteration count grows with the
                  length in z, so the efficiency is taken per iteration: t_it(1) / t_it(p)
Per row also: halo bytes per exchange (one node plane per neighbour), allReduce calls, the operator traffic per
GPU as % of the 6.4 TB/s measured on one B200, and the solution against the 1-GPU run.

Run (one node with 4 GPUs):  python benchmarks/bench_multigpu.py --gpus 1 2 4 --strong 128 160 --weak 96
Writes results/m3_multigpu.csv
"""
import argparse
import time

import numpy as np

from _common import hms, machine_line, write_csv
from gpufem import apply_dirichlet, box_mesh, face_traction, isotropic_elasticity, node_dofs
from gpufem import core, multigpu

D = isotropic_elasticity(E=30e3, nu=0.2)
BW_MEASURED = 6.425e12


def problem(nx, ny, nz):
    mesh = box_mesh(1.0, 1.0, nz / nx, nx, ny, nz)
    f = face_traction(mesh, 2, 1, (0.0, 0.0, -1.0))
    K_ff, rhs, _, _ = apply_dirichlet(core.assemble(mesh, D), f, node_dofs(mesh.face_nodes(2, 0)))
    K_ff.sort_indices()
    return K_ff, rhs, 3 * (nx + 1) * (ny + 1)


def row_of(kind, shape, K_ff, p, method, x, info, x_ref, t_ref, its_ref):
    t = info["time_s"]
    its = max(info["iterations"], 1)
    spmv_bytes = 12 * K_ff.nnz + 4 * (K_ff.shape[0] + p) + 16 * K_ff.shape[0]
    row = dict(scaling=kind, shape="x".join(map(str, shape)), dofs=K_ff.shape[0], nnz=K_ff.nnz, gpus=p,
               method=method, iterations=info["iterations"], converged=info["converged"], t_solve=t,
               ms_per_iteration=1e3 * t / its, allreduce_per_iteration=info["allreduce_calls"] / its,
               halo_MB_per_exchange=8 * info["halo_doubles_per_exchange"] / 1e6,
               pct_of_6400GBs_per_gpu=100 * spmv_bytes * its / t / p / BW_MEASURED,
               true_residual=info["true_residual"])
    if x_ref is not None:
        row["x_vs_1gpu"] = float(np.linalg.norm(x - x_ref) / np.linalg.norm(x_ref))
    if kind == "strong":
        row["efficiency"] = t_ref / (p * t)
    else:
        row["efficiency"] = (t_ref / its_ref) / (t / its)
    return row


def show(r):
    print(f"{r['scaling']:>6} {r['shape']:>12} {r['dofs']:>10} p={r['gpus']} {r['method']:<9} its {r['iterations']:>5} "
          f"t {r['t_solve']:8.3f} s {r['ms_per_iteration']:7.3f} ms/it eff {r['efficiency']:5.2f} "
          f"{r['pct_of_6400GBs_per_gpu']:5.1f} %/GPU halo {r['halo_MB_per_exchange']:.2f} MB "
          f"res {r['true_residual']:.1e} dx {r.get('x_vs_1gpu', 0):.1e}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--strong", type=int, nargs="+", default=[128, 160])
    ap.add_argument("--weak", type=int, nargs="+", default=[96])
    ap.add_argument("--methods", nargs="+", default=["pcg", "pipelined"])
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()
    t_start = time.perf_counter()
    print(machine_line(core.num_threads()), "\n")
    rows = []
    for n in args.strong:
        K_ff, rhs, plane = problem(n, n, n)
        for method in args.methods:
            x_ref = t_ref = None
            for p in args.gpus:
                x, info = multigpu.solve(K_ff, rhs, plane, p, method=method, tol=1e-8)
                if p == args.gpus[0]:
                    x_ref, t_ref = x, info["time_s"] * p
                r = row_of("strong", (n, n, n), K_ff, p, method, x, info, x_ref, t_ref, None)
                rows.append(r)
                show(r)
                write_csv(rows, f"m3_multigpu{args.suffix}.csv")
        del K_ff
    for n0 in args.weak:
        for method in args.methods:
            t_ref = its_ref = None
            for p in args.gpus:
                K_ff, rhs, plane = problem(n0, n0, p * n0)
                x, info = multigpu.solve(K_ff, rhs, plane, p, method=method, tol=1e-8)
                if t_ref is None:
                    t_ref, its_ref = info["time_s"], max(info["iterations"], 1)
                r = row_of("weak", (n0, n0, p * n0), K_ff, p, method, x, info, None, t_ref, its_ref)
                rows.append(r)
                show(r)
                write_csv(rows, f"m3_multigpu{args.suffix}.csv")
                del K_ff
    print(f"written results/m3_multigpu{args.suffix}.csv   run time {hms(time.perf_counter() - t_start)}")
