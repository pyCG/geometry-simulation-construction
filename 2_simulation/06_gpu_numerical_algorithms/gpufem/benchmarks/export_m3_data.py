"""M3: write the M1 problem as binary files for the CUDA program results/M3/cuda/pcg.

Problem as M1/M2: unit cube, n^3 Hex8, clamped at z = 0, traction (0, 0, -1) on z = 1, Jacobi-PCG to 1e-8.
Files in <out>/: meta.txt ("n_rows nnz m1_iterations tol"), indptr.i32, indices.i32, data.f64, rhs.f64, x_m1.f64.

With --reference (default for n <= 32) the M1 PCG runs on the CPU and its iteration count and solution are
written, so the GPU program can check both. Without it m1_iterations is 0 and x_m1.f64 is not written:
the GPU program then only checks the SpMV and the true residual (used for the large sizes).
Assembly uses the C++ core when it is built (much faster for large n), else the M1 NumPy code.

Run:  python benchmarks/export_m3_data.py --n 16 --out results/M3/cuda/data_n16
"""
import argparse
import time
from pathlib import Path

import numpy as np

from _common import hms
from gpufem import apply_dirichlet, assemble_stiffness, box_mesh, face_traction, isotropic_elasticity, node_dofs, pcg
from gpufem import core

TOL = 1e-8


def export(n: int, out: Path, reference: bool):
    t0 = time.perf_counter()
    D = isotropic_elasticity(E=30e3, nu=0.2)
    mesh = box_mesh(1.0, 1.0, 1.0, n, n, n)
    if core.HAVE_CORE:
        K = core.assemble(mesh, D, backend_="cpp")
    else:
        K = assemble_stiffness(mesh, D)
    f = face_traction(mesh, 2, 1, (0.0, 0.0, -1.0))
    K_ff, rhs, _, _ = apply_dirichlet(K, f, node_dofs(mesh.face_nodes(2, 0)))
    K_ff.sort_indices()
    if K_ff.nnz >= 2**31:
        raise SystemExit(f"nnz = {K_ff.nnz} needs 64-bit CSR offsets; pcg.cu uses 32-bit")

    out.mkdir(parents=True, exist_ok=True)
    K_ff.indptr.astype(np.int32).tofile(out / "indptr.i32")
    K_ff.indices.astype(np.int32).tofile(out / "indices.i32")
    K_ff.data.astype(np.float64).tofile(out / "data.f64")
    rhs.astype(np.float64).tofile(out / "rhs.f64")

    iterations = 0
    if reference:
        x, info = pcg(K_ff, rhs, tol=TOL)
        iterations = info.iterations
        x.astype(np.float64).tofile(out / "x_m1.f64")
    else:
        stale = out / "x_m1.f64"
        if stale.exists():
            stale.unlink()
    (out / "meta.txt").write_text(f"{K_ff.shape[0]} {K_ff.nnz} {iterations} {TOL:g}\n")
    print(f"n = {n}: {K_ff.shape[0]} DOFs, nnz = {K_ff.nnz}, M1 iterations {iterations or '-'}, "
          f"written to {out} in {hms(time.perf_counter() - t0)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True, help="folder; with several n, data_n<n> folders inside it")
    ap.add_argument("--reference", choices=["auto", "yes", "no"], default="auto")
    args = ap.parse_args()
    for n in args.n:
        target = args.out if len(args.n) == 1 else args.out / f"data_n{n}"
        if args.reference == "auto":
            with_reference = n <= 32
        else:
            with_reference = args.reference == "yes"
        export(n, target, with_reference)
