"""M3 (with the GPU parts of M4, M5, M6/G3, H6): the CPU code of M2-M6 and its GPU version, back to back.

Problem as M1: unit cube, n^3 Hex8 (or Q2), clamped at z = 0, traction on z = 1. The CPU reference is the C++
core with all OpenMP threads of the job; the GPU path is gpufem.gpu (CuPy + gpu_kernels.cu). Every GPU result is
compared with the CPU result of the same row before its time is written.

Parts (--parts):
  pcg   assembly (C++ vs GPU element kernel), SpMV (C++ vs own vector/scalar kernels vs cuSPARSE, FP64 and FP32),
        Jacobi-PCG to 1e-8 (C++ vs GPU)                                      -> results/m3_cuda_pcg.csv
  mf    matrix-free Q1/Q2 apply (C++ vs GPU, colour and atomic scatter)        -> results/m3_cuda_mf.csv
  mg    multigrid-preconditioned CG to 1e-10: FP64 and FP32 V-cycles, PCG / flexible CG / pipelined CG,
        assembled and matrix-free fine level (CPU vs GPU)                     -> results/m3_cuda_mg.csv

Run:  python benchmarks/bench_m3_gpu.py --parts pcg mf mg
"""
import argparse
import time

import cupy as cp
import numpy as np

from _common import hms, machine_line, write_csv
from gpufem import apply_dirichlet, box_mesh, face_traction, isotropic_elasticity, node_dofs, perturb_interior
from gpufem import core, gpu, krylov
from gpufem.matrixfree import MatrixFreeElasticity, q_mesh
from gpufem.multigrid import GeometricMultigrid

D = isotropic_elasticity(E=30e3, nu=0.2)


def fixed(mesh):
    return node_dofs(mesh.face_nodes(2, 0))


def time_cpu(fn, repeats=3):
    """Best wall time of `repeats` calls, and the last result."""
    best, out = float("inf"), None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return best, out


def time_gpu(fn, repeats=3):
    """One warm-up call (compiles the kernel), then the best of `repeats` calls, each synchronised."""
    out = fn()
    gpu.synchronize()
    best = float("inf")
    for _ in range(repeats):
        gpu.synchronize()
        t0 = time.perf_counter()
        out = fn()
        gpu.synchronize()
        best = min(best, time.perf_counter() - t0)
    return best, out


def time_apply_gpu(apply, x, repeats=50):
    """Mean time of one y = apply(x) over `repeats` back-to-back calls (after a warm-up), events on the stream."""
    apply(x)
    gpu.synchronize()
    start = cp.cuda.Event()
    end = cp.cuda.Event()
    start.record()
    for _ in range(repeats):
        apply(x)
    end.record()
    end.synchronize()
    return cp.cuda.get_elapsed_time(start, end) / 1e3 / repeats


def rel(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(np.abs(a - b).max() / np.abs(b).max())


# ------------------------------------------------------------------------------------------------ part pcg
def part_pcg(n):
    mesh = box_mesh(1.0, 1.0, 1.0, n, n, n)
    t_asm_cpu, K = time_cpu(lambda: core.assemble(mesh, D, backend_="cpp"), 1 if n >= 64 else 3)
    t_asm_gpu, K_gpu = time_gpu(lambda: gpu.assemble_hex8(mesh, D, K))
    K_diff = float(cp.abs(K_gpu.data - cp.asarray(K.data)).max()) / float(np.abs(K.data).max())
    del K_gpu

    f = face_traction(mesh, 2, 1, (0.0, 0.0, -1.0))
    K_ff, rhs, _, _ = apply_dirichlet(K, f, fixed(mesh))
    del K
    K_ff.sort_indices()
    nrow = K_ff.shape[0]
    row = dict(n=n, dofs=nrow, nnz=K_ff.nnz, t_asm_cpu=t_asm_cpu, t_asm_gpu=t_asm_gpu,
               asm_speedup=t_asm_cpu / t_asm_gpu, K_rel_diff=K_diff)

    # SpMV: bytes of the model = values + column indices + row pointers + read x once + write y
    x_host = np.random.default_rng(0).standard_normal(nrow)
    op = core.CsrOperator(K_ff)
    y_cpu = op @ x_host
    t_cpu, _ = time_cpu(lambda: [op @ x_host for _ in range(10)], 3)
    t_cpu /= 10
    bytes64 = 12 * K_ff.nnz + 4 * (nrow + 1) + 16 * nrow
    bytes32 = 8 * K_ff.nnz + 4 * (nrow + 1) + 8 * nrow
    row.update(spmv_ms_cpu=1e3 * t_cpu, GBs_cpu=bytes64 / t_cpu / 1e9)
    x64 = cp.asarray(x_host)
    x32 = x64.astype(cp.float32)
    for dtype, x, nbytes, tag in ((np.float64, x64, bytes64, "64"), (np.float32, x32, bytes32, "32")):
        for kernel in ("vector", "scalar", "cusparse"):
            A = gpu.GpuCsr(K_ff, dtype=dtype, kernel=kernel)
            err = rel((A @ x).get(), y_cpu)
            t = time_apply_gpu(A.__matmul__, x)
            row[f"spmv_ms_{kernel}{tag}"] = 1e3 * t
            row[f"GBs_{kernel}{tag}"] = nbytes / t / 1e9
            row[f"err_{kernel}{tag}"] = err
            del A

    # Jacobi-PCG to 1e-8 (the M1/M2 problem): C++ vs GPU (own vector kernel)
    t_pcg_cpu, (x_cpu, info_cpu) = time_cpu(lambda: core.pcg(K_ff, rhs, tol=1e-8, backend_="cpp"),
                                            1 if n >= 64 else 3)
    A = gpu.GpuCsr(K_ff, kernel="vector")
    t_pcg_gpu, (x_gpu, info_gpu) = time_gpu(lambda: gpu.cg(A, rhs, M="jacobi", tol=1e-8), 1 if n >= 64 else 3)
    row.update(its_cpu=info_cpu.iterations, its_gpu=info_gpu.iterations, t_pcg_cpu=t_pcg_cpu, t_pcg_gpu=t_pcg_gpu,
               pcg_speedup=t_pcg_cpu / t_pcg_gpu, ms_per_it_gpu=1e3 * t_pcg_gpu / info_gpu.iterations,
               x_rel_diff=float(np.linalg.norm(x_gpu.get() - x_cpu) / np.linalg.norm(x_cpu)),
               true_residual_gpu=info_gpu.true_residual)
    print(f"{n:>4} {nrow:>9} {K_ff.nnz:>11} asm {t_asm_cpu:7.3f}/{t_asm_gpu:7.4f} s ({K_diff:.1e})  "
          f"SpMV GB/s cpu {row['GBs_cpu']:6.0f} vec {row['GBs_vector64']:6.0f} sca {row['GBs_scalar64']:6.0f} "
          f"cusp {row['GBs_cusparse64']:6.0f} | f32 vec {row['GBs_vector32']:6.0f} cusp {row['GBs_cusparse32']:6.0f}  "
          f"PCG its {info_cpu.iterations}/{info_gpu.iterations} {t_pcg_cpu:7.2f}/{t_pcg_gpu:6.3f} s "
          f"dx {row['x_rel_diff']:.1e}", flush=True)
    return [row]


# ------------------------------------------------------------------------------------------------ part mf
def part_mf(n, p):
    mesh = box_mesh(1.0, 1.0, 1.0, n, n, n)
    qm = q_mesh(mesh, p)
    rows = []
    x_host = np.random.default_rng(1).standard_normal(qm.n_dofs)
    for dtype in (np.float64, np.float32):
        op = MatrixFreeElasticity(qm, D, dtype=dtype)
        y_cpu = op.apply_full(x_host)
        t_cpu, _ = time_cpu(lambda: op.apply_full(x_host), 3)
        row = dict(element=f"Q{p}", n=n, dofs=qm.n_dofs, dtype=np.dtype(dtype).name, ms_cpu=1e3 * t_cpu)
        x_dev = cp.asarray(x_host.astype(dtype))
        for scatter in ("colour", "atomic"):
            g = gpu.GpuMatrixFree(op, mesh.elem_index, scatter=scatter)
            err = rel(g.apply_full(x_dev).get(), y_cpu)
            t = time_apply_gpu(g.apply_full, x_dev, 20)
            row[f"ms_gpu_{scatter}"] = 1e3 * t
            row[f"speedup_{scatter}"] = t_cpu / t
            row[f"err_{scatter}"] = err
            row[f"ns_per_dof_{scatter}"] = 1e9 * t / qm.n_dofs
            row["operator_MB"] = g.nbytes / 1e6
            del g
        rows.append(row)
        print(f"Q{p} {n:>4} {qm.n_dofs:>9} {row['dtype']:>7} cpu {row['ms_cpu']:8.2f} ms  "
              f"gpu colour {row['ms_gpu_colour']:7.3f} ms ({row['err_colour']:.1e})  "
              f"atomic {row['ms_gpu_atomic']:7.3f} ms ({row['err_atomic']:.1e})", flush=True)
    return rows


# ------------------------------------------------------------------------------------------------ part mg
def part_mg(n, fine, amplitude):
    mesh = box_mesh(1.0, 1.0, 1.0, n, n, n)
    if amplitude:
        mesh = perturb_interior(mesh, amplitude, seed=3)
    f = face_traction(mesh, 2, 1, (1.0, -0.5, -2.0))
    qm = q_mesh(mesh, 1)
    if fine == "assembled":
        K_ff, rhs, _, _ = apply_dirichlet(core.assemble(mesh, D), f, fixed(mesh))
        A_cpu = core.CsrOperator(K_ff)
        A_gpu = gpu.GpuCsr(K_ff)
    else:
        A_cpu = MatrixFreeElasticity(qm, D, fixed_dofs=fixed(mesh))
        A_gpu = gpu.GpuMatrixFree(A_cpu, mesh.elem_index)
        rhs = f[A_cpu.free]
    rows = []
    x_ref = None
    variants = (("mg64", np.float64, "pcg"), ("mg64", np.float64, "pipelined"),
                ("mg32", np.float32, "pcg"), ("mg32", np.float32, "fcg"))
    for cycle, dtype, solver in variants:
        t0 = time.perf_counter()
        kw = dict(dtype=dtype)
        if fine == "assembled":
            kw["K_ff"] = K_ff
        else:
            kw["fine"] = "matrix_free"
            kw["A_fine"] = A_cpu if dtype == np.float64 else MatrixFreeElasticity(qm, D, fixed(mesh), dtype=np.float32)
        mg = GeometricMultigrid(mesh, D, fixed, **kw)
        t_setup_cpu = time.perf_counter() - t0
        mg_gpu = gpu.GpuMultigrid(mg)
        flexible = solver == "fcg"
        if solver == "pipelined":
            cpu_solve = lambda: krylov.pipelined_cg(A_cpu, rhs, M=mg, tol=1e-10)
            gpu_solve = lambda: gpu.pipelined_cg(A_gpu, rhs, M=mg_gpu, tol=1e-10)
        else:
            cpu_solve = lambda: krylov.cg(A_cpu, rhs, M=mg, tol=1e-10, flexible=flexible)
            gpu_solve = lambda: gpu.cg(A_gpu, rhs, M=mg_gpu, tol=1e-10, flexible=flexible)
        cpu_repeats = 3 if n <= 32 else 1
        t_cpu, (x_cpu, info_cpu) = time_cpu(cpu_solve, cpu_repeats)
        info_cpu.time_s = t_cpu
        t_gpu, (x_gpu, info_gpu) = time_gpu(gpu_solve, 3)
        x_gpu = x_gpu.get()
        if x_ref is None:
            x_ref = x_cpu
        row = dict(n=n, amplitude=amplitude, fine=fine, dofs=rhs.size, cycle=cycle, solver=solver,
                   levels=len(mg.levels), its_cpu=info_cpu.iterations, its_gpu=info_gpu.iterations,
                   converged_gpu=info_gpu.converged, t_setup_cpu=t_setup_cpu, t_upload=mg_gpu.setup_time,
                   t_solve_cpu=info_cpu.time_s, t_solve_gpu=t_gpu, speedup=info_cpu.time_s / t_gpu,
                   ms_per_it_cpu=1e3 * info_cpu.time_s / max(info_cpu.iterations, 1),
                   ms_per_it_gpu=1e3 * t_gpu / max(info_gpu.iterations, 1),
                   true_residual_gpu=info_gpu.true_residual,
                   x_gpu_vs_cpu=float(np.linalg.norm(x_gpu - x_cpu) / np.linalg.norm(x_cpu)),
                   x_vs_mg64=float(np.linalg.norm(x_gpu - x_ref) / np.linalg.norm(x_ref)),
                   hierarchy_MB=mg.nbytes() / 1e6)
        rows.append(row)
        print(f"{n:>4} {amplitude:>4} {fine:>11} {rhs.size:>9} {cycle} {solver:>9} lev {len(mg.levels)} "
              f"its {info_cpu.iterations:>3}/{info_gpu.iterations:<3} solve {info_cpu.time_s:8.2f}/{t_gpu:7.3f} s "
              f"({row['speedup']:5.1f}x) res {info_gpu.true_residual:.1e} dx {row['x_gpu_vs_cpu']:.1e}", flush=True)
        del mg, mg_gpu
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", default=["pcg", "mf", "mg"])
    ap.add_argument("--pcg-sizes", type=int, nargs="+", default=[8, 12, 16, 24, 32, 64, 96, 128])
    ap.add_argument("--mf-sizes", type=int, nargs="+", default=[16, 32, 64, 96])
    ap.add_argument("--mg-sizes", type=int, nargs="+", default=[16, 32, 64, 128])
    ap.add_argument("--assembled-max", type=int, default=64)
    ap.add_argument("--amplitude", type=float, default=0.2)
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()
    t_start = time.perf_counter()
    print(machine_line(core.num_threads()))
    print(f"GPU: {gpu.device_name()}, CuPy {cp.__version__}, CUDA runtime {cp.cuda.runtime.runtimeGetVersion()}\n")
    if "pcg" in args.parts:
        rows = []
        for n in args.pcg_sizes:
            rows += part_pcg(n)
            cp.get_default_memory_pool().free_all_blocks()
        print(f"written {write_csv(rows, f'm3_cuda_pcg{args.suffix}.csv')}  ({hms(time.perf_counter() - t_start)})\n")
    if "mf" in args.parts:
        rows = []
        for p in (1, 2):
            for n in args.mf_sizes:
                rows += part_mf(n, p)
                cp.get_default_memory_pool().free_all_blocks()
        print(f"written {write_csv(rows, f'm3_cuda_mf{args.suffix}.csv')}  ({hms(time.perf_counter() - t_start)})\n")
    if "mg" in args.parts:
        rows = []
        for n in args.mg_sizes:
            for fine in (["assembled"] if n <= args.assembled_max else []) + ["matrix_free"]:
                rows += part_mg(n, fine, args.amplitude)
                cp.get_default_memory_pool().free_all_blocks()
        print(f"written {write_csv(rows, f'm3_cuda_mg{args.suffix}.csv')}  ({hms(time.perf_counter() - t_start)})\n")
    print(f"run time {hms(time.perf_counter() - t_start)}")
