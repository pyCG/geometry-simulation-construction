"""G4: one launch of every gpufem GPU kernel, for Nsight Compute (cluster/m3_profile_engaging.sh).

Runs at size n: Hex8 assembly into CSR (one colour launch), CSR SpMV vector/scalar in FP64 and FP32, and the
matrix-free Q1/Q2 apply (colour and atomic scatter) in FP64 and FP32. Run under `ncu`; on its own it only checks
that every kernel runs.

Run:  ncu --metrics ... python benchmarks/profile_m3_kernels.py --n 64
"""
import argparse

import cupy as cp
import numpy as np

from gpufem import apply_dirichlet, box_mesh, face_traction, isotropic_elasticity, node_dofs
from gpufem import core, gpu
from gpufem.matrixfree import MatrixFreeElasticity, q_mesh

D = isotropic_elasticity(E=30e3, nu=0.2)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=64)
    args = ap.parse_args()
    n = args.n
    mesh = box_mesh(1.0, 1.0, 1.0, n, n, n)
    K = core.assemble(mesh, D)
    gpu.assemble_hex8(mesh, D, K)
    K_ff, _, _, _ = apply_dirichlet(K, face_traction(mesh, 2, 1, (0.0, 0.0, -1.0)), node_dofs(mesh.face_nodes(2, 0)))
    x = cp.asarray(np.random.default_rng(0).standard_normal(K_ff.shape[0]))
    for dtype in (np.float64, np.float32):
        for kernel in ("vector", "scalar"):
            A = gpu.GpuCsr(K_ff, dtype=dtype, kernel=kernel)
            A @ x.astype(dtype)
    for p in (1, 2):
        qm = q_mesh(mesh, p)
        xq = cp.asarray(np.random.default_rng(1).standard_normal(qm.n_dofs))
        for dtype in (np.float64, np.float32):
            op = MatrixFreeElasticity(qm, D, dtype=dtype)
            for scatter in ("colour", "atomic"):
                g = gpu.GpuMatrixFree(op, mesh.elem_index, scatter=scatter)
                g.apply_full(xq.astype(dtype))
    gpu.synchronize()
    print("all kernels ran")
