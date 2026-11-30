"""Method comparison of the NVIDIA posting on one GPU (B200): which solver wins at which size, and why.

Problem as M1: unit cube, n^3 Hex8 (box, or interior nodes moved by 20 % of the spacing), clamped at z = 0,
traction (1, -0.5, -2) on z = 1, relative residual 1e-8. All methods run on the same GPU, one after the other:

  family                     method                          operator         preconditioner
  1 baseline                 pcg                             CSR              Jacobi
  2 fewer synchronisations   pipelined CG, s-step CG s=2/4/8, CSR              Jacobi
                             Chebyshev iteration
  3 matrix-free              pcg                             Q1 matrix-free   Jacobi
  4 multigrid                pcg / pipelined / s-step 4 /    CSR or Q1 MF     GMG V-cycle, Chebyshev(3)
                             Chebyshev / flexible CG           fine level       smoother, FP64 or FP32
  (Q2: pcg on the matrix-free Q2 operator, Jacobi: a different discretisation, for the cost per DOF only)
  Matrix-free operators use the atomic scatter (faster than colour by colour; last bits change between runs).

Per row: time to solution (GPU solve, setup listed apart), iterations, global reductions (synchronisations)
from the algorithm, operator applications, bytes the operators moved (model: CSR values + column indices + row
pointers + x + y per SpMV; matrix-free geometry + connectivity + x + y per apply; summed over the multigrid levels,
P and R), and that traffic as % of the 6.4 TB/s measured on this GPU (saxpy).

Run:  python benchmarks/bench_methods.py --sizes 32 64 128 --amplitudes 0.0 0.2
Writes results/m3_methods.csv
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
TOL = 1e-8
BW_MEASURED = 6.425e12


def fixed(mesh):
    return node_dofs(mesh.face_nodes(2, 0))


class Counted:
    """Wraps an operator; counts applications and the bytes each one moves (model)."""

    def __init__(self, op, bytes_per_apply):
        self.op = op
        self.shape = op.shape
        self.dtype = op.dtype
        self.bytes_per_apply = bytes_per_apply
        self.calls = 0

    def diagonal(self):
        return self.op.diagonal()

    def __matmul__(self, v):
        self.calls += 1
        return self.op @ v

    @property
    def bytes(self):
        return self.calls * self.bytes_per_apply

    def reset(self):
        self.calls = 0


def csr_bytes(A):
    item = np.dtype(A.dtype).itemsize
    return A.nbytes + item * (A.shape[0] + A.shape[1])


def mf_bytes(A):
    item = np.dtype(A.dtype).itemsize
    return A.nbytes + 2 * item * A.n_full


def count_operator(A):
    if isinstance(A, gpu.GpuMatrixFree):
        return Counted(A, mf_bytes(A))
    return Counted(A, csr_bytes(A))


def count_multigrid(mg_gpu):
    """Wrap every operator of a GpuMultigrid; returns the list of counters."""
    counters = []
    for lev in mg_gpu.levels:
        for key in ("A", "P", "R"):
            if lev[key] is not None:
                lev[key] = count_operator(lev[key])
                counters.append(lev[key])
    return counters


# reductions (global synchronisation points) per iteration, from the algorithms as written
def reductions(method, s=1, check_every=10):
    if method == "pcg" or method == "fcg":
        return 3.0                 # p^T A p, ||r|| for the stopping test, r^T z (fcg: + r^T z_old in the same pass)
    if method == "pipelined":
        return 1.0                 # (r.u, w.u, r.r) read together
    if method == "sstep":
        return 2.0 / s             # Gram block + ||r|| per s steps
    if method == "chebyshev":
        return 1.0 / check_every   # ||r|| every check_every iterations
    raise ValueError(method)


def run_method(name, family, A, rhs, M, method, s=1, bounds=None, counters=(), setup=0.0, extra=None):
    """Solve on the GPU (one warm-up, best of 2), return a row."""
    b = cp.asarray(rhs)

    def solve():
        if method in ("pcg", "fcg"):
            return gpu.cg(A, b, M=M, tol=TOL, flexible=method == "fcg")
        if method == "pipelined":
            return gpu.pipelined_cg(A, b, M=M, tol=TOL)
        if method == "sstep":
            return krylov.sstep_cg(A, b, M=M, s=s, tol=TOL, lmax=bounds[1])
        if method == "chebyshev":
            return krylov.chebyshev(A, b, M=M, bounds=bounds, tol=TOL)
        raise ValueError(method)

    solve()
    best = float("inf")
    x = info = None
    for _ in range(2):
        for c in counters:
            c.reset()
        gpu.synchronize()
        t0 = time.perf_counter()
        x, info = solve()
        gpu.synchronize()
        best = min(best, time.perf_counter() - t0)
    nbytes = sum(c.bytes for c in counters)
    applies = counters[0].calls if counters else 0
    its = info.iterations
    row = dict(method=name, family=family, converged=info.converged, iterations=its,
               reductions=round(reductions(method, s) * its, 1), reductions_per_iteration=reductions(method, s),
               fine_operator_applies=applies, t_setup=setup, t_solve=best, ms_per_iteration=1e3 * best / max(its, 1),
               GB_moved=nbytes / 1e9, pct_of_6400GBs=100 * nbytes / best / BW_MEASURED,
               true_residual=info.true_residual)
    row.update(extra or {})
    return row, x


def run_size(n, amplitude, mg_max_assembled):
    mesh = box_mesh(1.0, 1.0, 1.0, n, n, n)
    if amplitude:
        mesh = perturb_interior(mesh, amplitude, seed=3)
    f = face_traction(mesh, 2, 1, (1.0, -0.5, -2.0))
    t0 = time.perf_counter()
    K_ff, rhs, _, _ = apply_dirichlet(core.assemble(mesh, D), f, fixed(mesh))
    t_asm = time.perf_counter() - t0
    A_csr = count_operator(gpu.GpuCsr(K_ff))
    qm1 = q_mesh(mesh, 1)
    t0 = time.perf_counter()
    mf_cpu = MatrixFreeElasticity(qm1, D, fixed_dofs=fixed(mesh))
    A_mf = count_operator(gpu.GpuMatrixFree(mf_cpu, mesh.elem_index, scatter="atomic"))
    t_mf = time.perf_counter() - t0
    base = dict(n=n, amplitude=amplitude, dofs=rhs.size, nnz=K_ff.nnz)
    rows = []
    x_ref = None

    def add(row, x):
        nonlocal x_ref
        x = x.get()
        if x_ref is None:
            x_ref = x
        row["x_vs_pcg"] = float(np.linalg.norm(x - x_ref) / np.linalg.norm(x_ref))
        r = dict(base)
        r.update(row)
        rows.append(r)
        print(f"{n:>4} {amplitude:>4} {r['method']:<26} its {r['iterations']:>6} red {r['reductions']:>8.0f} "
              f"t {r['t_solve']:8.3f} s  {r['ms_per_iteration']:7.3f} ms/it  {r['GB_moved']:9.1f} GB "
              f"{r['pct_of_6400GBs']:5.1f} %  conv {r['converged']} res {r['true_residual']:.1e} "
              f"dx {r['x_vs_pcg']:.1e}", flush=True)

    # Jacobi family on the assembled operator
    t0 = time.perf_counter()
    bounds_j = krylov.lanczos_bounds(A_csr, "jacobi", steps=30, like=cp.zeros(1))
    bounds_j = (bounds_j[0], 1.05 * bounds_j[1])
    t_lanczos = time.perf_counter() - t0
    add(*run_method("pcg jacobi", "1 baseline", A_csr, rhs, "jacobi", "pcg", counters=[A_csr], setup=t_asm))
    add(*run_method("pipelined jacobi", "2 sync-avoiding", A_csr, rhs, "jacobi", "pipelined", counters=[A_csr],
                    setup=t_asm))
    for s in (2, 4, 8):
        add(*run_method(f"s-step {s} jacobi", "2 sync-avoiding", A_csr, rhs, "jacobi", "sstep", s=s, bounds=bounds_j,
                        counters=[A_csr], setup=t_asm + t_lanczos))
    add(*run_method("chebyshev jacobi", "2 sync-avoiding", A_csr, rhs, "jacobi", "chebyshev", bounds=bounds_j,
                    counters=[A_csr], setup=t_asm + t_lanczos))
    add(*run_method("pcg jacobi, Q1 matrix-free", "3 matrix-free", A_mf, rhs, "jacobi", "pcg", counters=[A_mf],
                    setup=t_mf))

    # multigrid family
    fines = (["assembled"] if n <= mg_max_assembled else []) + ["matrix_free"]
    for fine in fines:
        for cycle, dtype in (("mg64", np.float64), ("mg32", np.float32)):
            t0 = time.perf_counter()
            if fine == "assembled":
                mg = GeometricMultigrid(mesh, D, fixed, dtype=dtype, K_ff=K_ff)
                A = A_csr
            else:
                A_fine = mf_cpu if dtype == np.float64 else MatrixFreeElasticity(qm1, D, fixed(mesh), dtype=dtype)
                mg = GeometricMultigrid(mesh, D, fixed, dtype=dtype, fine="matrix_free", A_fine=A_fine)
                A = A_mf
            mg_gpu = gpu.GpuMultigrid(mg, scatter="atomic")
            setup = time.perf_counter() - t0
            counters = [A] + count_multigrid(mg_gpu)
            tag = "CSR" if fine == "assembled" else "Q1 MF"
            if dtype == np.float64:
                t0 = time.perf_counter()
                bounds_mg = krylov.lanczos_bounds(A, mg_gpu, steps=10, like=cp.zeros(1))
                bounds_mg = (bounds_mg[0], 1.05 * bounds_mg[1])
                t_l = time.perf_counter() - t0
                add(*run_method(f"pcg {cycle} ({tag})", "4 multigrid", A, rhs, mg_gpu, "pcg", counters=counters,
                                setup=setup))
                add(*run_method(f"pipelined {cycle} ({tag})", "2+4", A, rhs, mg_gpu, "pipelined", counters=counters,
                                setup=setup))
                add(*run_method(f"s-step 4 {cycle} ({tag})", "2+4", A, rhs, mg_gpu, "sstep", s=4, bounds=bounds_mg,
                                counters=counters, setup=setup + t_l))
                add(*run_method(f"chebyshev {cycle} ({tag})", "2+4", A, rhs, mg_gpu, "chebyshev", bounds=bounds_mg,
                                counters=counters, setup=setup + t_l))
            else:
                add(*run_method(f"pcg {cycle} ({tag})", "4 mixed precision", A, rhs, mg_gpu, "pcg",
                                counters=counters, setup=setup))
                add(*run_method(f"fcg {cycle} ({tag})", "4 mixed precision", A, rhs, mg_gpu, "fcg",
                                counters=counters, setup=setup))
            del mg, mg_gpu
            cp.get_default_memory_pool().free_all_blocks()
    return rows


def run_q2(n, amplitude):
    """pcg + Jacobi on the matrix-free Q2 operator on the n^3 element grid (DOFs of a 2n^3 Q1 grid)."""
    mesh = box_mesh(1.0, 1.0, 1.0, n, n, n)
    if amplitude:
        mesh = perturb_interior(mesh, amplitude, seed=3)
    qm = q_mesh(mesh, 2)
    fixed_q = node_dofs(qm.face_nodes(2, 0))
    t0 = time.perf_counter()
    op = MatrixFreeElasticity(qm, D, fixed_dofs=fixed_q)
    A = count_operator(gpu.GpuMatrixFree(op, mesh.elem_index, scatter="atomic"))
    setup = time.perf_counter() - t0
    rhs = np.zeros(qm.n_dofs)
    top = qm.face_nodes(2, 1)
    rhs[3 * top + 2] = -1.0 / top.size          # a unit downward load spread over the top nodes (cost study only)
    rhs = rhs[op.free]
    row, x = run_method("pcg jacobi, Q2 matrix-free", "3 matrix-free (Q2)", A, rhs, "jacobi", "pcg", counters=[A],
                        setup=setup)
    r = dict(n=n, amplitude=amplitude, dofs=rhs.size, nnz=0)
    r.update(row)
    r["x_vs_pcg"] = float("nan")
    print(f"{n:>4} {amplitude:>4} {r['method']:<26} its {r['iterations']:>6} t {r['t_solve']:8.3f} s "
          f"{r['ms_per_iteration']:7.3f} ms/it {r['pct_of_6400GBs']:5.1f} %", flush=True)
    return [r]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[32, 64, 128])
    ap.add_argument("--amplitudes", type=float, nargs="+", default=[0.0, 0.2])
    ap.add_argument("--q2-sizes", type=int, nargs="+", default=[32, 64])
    ap.add_argument("--mg-max-assembled", type=int, default=128)
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()
    t_start = time.perf_counter()
    print(machine_line(core.num_threads()))
    print(f"GPU: {gpu.device_name()}, CuPy {cp.__version__}\n")
    rows = []
    for amp in args.amplitudes:
        for n in args.sizes:
            rows += run_size(n, amp, args.mg_max_assembled)
            write_csv(rows, f"m3_methods{args.suffix}.csv")
        for n in args.q2_sizes:
            rows += run_q2(n, amp)
            write_csv(rows, f"m3_methods{args.suffix}.csv")
    print(f"written results/m3_methods{args.suffix}.csv   run time {hms(time.perf_counter() - t_start)}")
