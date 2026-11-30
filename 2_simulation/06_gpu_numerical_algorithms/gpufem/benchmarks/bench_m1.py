"""M1 baseline: where does the time go in a pure NumPy/SciPy FE solve?

Problem: unit cube, n x n x n Hex8, clamped at z=0, uniform traction on z=1.
Reports assembly time, solver times, CG iteration count and the measured SpMV bandwidth.
The SpMV bandwidth is the number later milestones are judged by: it is the hot kernel
of CG, and it is limited by memory traffic, not by flops.

Run:  python benchmarks/bench_m1.py [--sizes 8 12 16 24 32] [--direct-max-dofs 50000]
Writes results/m1_baseline.csv
"""
import argparse
import csv
import platform
import time
from pathlib import Path

import numpy as np

from gpufem import (apply_dirichlet, assemble_stiffness, box_mesh, face_traction,
                    isotropic_elasticity, node_dofs, pcg)
import scipy.sparse.linalg as spla


def spmv_bandwidth(A, repeats=20):
    """Time y = A @ x and convert to GB/s using the minimum bytes a CSR SpMV must move."""
    x = np.random.default_rng(0).standard_normal(A.shape[1])
    A @ x                                                   # warm-up
    t0 = time.perf_counter()
    for _ in range(repeats):
        A @ x
    t = (time.perf_counter() - t0) / repeats
    nbytes = A.data.nbytes + A.indices.nbytes + A.indptr.nbytes + 2 * x.nbytes  # read A, x; write y
    return t, nbytes / t / 1e9


def run(n, direct_max_dofs):
    D = isotropic_elasticity(E=30e3, nu=0.2)
    t0 = time.perf_counter()
    mesh = box_mesh(1.0, 1.0, 1.0, n, n, n)
    t_mesh = time.perf_counter() - t0

    t0 = time.perf_counter()
    K = assemble_stiffness(mesh, D)
    t_asm = time.perf_counter() - t0

    f = face_traction(mesh, axis=2, side=1, traction=(0.0, 0.0, -1.0))
    K_ff, rhs, _, _ = apply_dirichlet(K, f, node_dofs(mesh.face_nodes(2, 0)))

    _, info = pcg(K_ff, rhs, tol=1e-8)
    t_spmv, gbs = spmv_bandwidth(K_ff)

    t_direct = float("nan")
    if K_ff.shape[0] <= direct_max_dofs:
        t0 = time.perf_counter()
        spla.spsolve(K_ff.tocsc(), rhs)
        t_direct = time.perf_counter() - t0

    mem_mb = (K_ff.data.nbytes + K_ff.indices.nbytes + K_ff.indptr.nbytes) / 1e6
    return dict(n=n, elements=mesh.n_elements, dofs=K_ff.shape[0], nnz=K_ff.nnz, K_MB=round(mem_mb, 1),
                t_mesh=t_mesh, t_assembly=t_asm, t_cg=info.time_s, cg_iters=info.iterations,
                t_direct=t_direct, t_spmv_ms=1e3 * t_spmv, spmv_GBs=gbs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[8, 12, 16, 24, 32])
    ap.add_argument("--direct-max-dofs", type=int, default=50_000)
    args = ap.parse_args()

    print(f"machine: {platform.machine()} {platform.processor()}  python {platform.python_version()}\n")
    hdr = f"{'n':>4} {'dofs':>8} {'nnz':>10} {'K MB':>7} {'asm s':>7} {'CG s':>7} {'its':>5} {'LU s':>7} {'SpMV ms':>8} {'GB/s':>6}"
    print(hdr)
    rows = []
    for n in args.sizes:
        r = run(n, args.direct_max_dofs)
        rows.append(r)
        print(f"{r['n']:>4} {r['dofs']:>8} {r['nnz']:>10} {r['K_MB']:>7} {r['t_assembly']:>7.2f} {r['t_cg']:>7.2f} "
              f"{r['cg_iters']:>5} {r['t_direct']:>7.2f} {r['t_spmv_ms']:>8.2f} {r['spmv_GBs']:>6.2f}")

    out = Path(__file__).resolve().parents[1] / "results" / "m1_baseline.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwritten {out}")
