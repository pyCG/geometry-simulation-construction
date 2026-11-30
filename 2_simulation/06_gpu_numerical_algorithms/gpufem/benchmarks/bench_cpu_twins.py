"""CPU twins of the GPU benchmarks, on the IDENTICAL problems, for the "x faster than the M1" comparison.

Runs the CPU code (C++ core with all OpenMP threads, NumPy/SciPy) on the problems of
  bench_m3_gpu.py part pcg  (M1 problem: traction (0, 0, -1), Jacobi-PCG to 1e-8)       -> mac_m1/m3_cuda_pcg.csv
  bench_m3_gpu.py part mf   (matrix-free Q1/Q2 apply, random x)                         -> mac_m1/m3_cuda_mf.csv
  bench_m3_gpu.py part mg   (distorted 0.2, traction (1, -0.5, -2), MG-CG to 1e-10)     -> mac_m1/m3_cuda_mg.csv
  bench_methods.py          (traction (1, -0.5, -2), relative residual 1e-8)            -> mac_m1/m3_methods.csv
with the same column names as the GPU rows (the times are CPU times). Problems that do not fit in the memory of
the machine (assembled K at n = 128 on 16 GB) or would run for hours (Chebyshev + Jacobi at n = 128) are skipped
and listed at the end; nothing is extrapolated.

Run (quiet machine only):  python benchmarks/bench_cpu_twins.py --parts pcg mf mg methods --out mac_m1
"""
import argparse
import time

import numpy as np

from _common import RESULTS, hms, machine_line, write_csv
from gpufem import apply_dirichlet, box_mesh, face_traction, isotropic_elasticity, node_dofs, perturb_interior
from gpufem import core, krylov
from gpufem.matrixfree import MatrixFreeElasticity, q_mesh
from gpufem.multigrid import GeometricMultigrid

D = isotropic_elasticity(E=30e3, nu=0.2)
SKIPPED = []


def fixed(mesh):
    return node_dofs(mesh.face_nodes(2, 0))


def timed(fn, repeat_below_s=5.0):
    """Wall time of fn(); a second call (the minimum is kept) when the first took less than repeat_below_s."""
    t0 = time.perf_counter()
    out = fn()
    best = time.perf_counter() - t0
    if best < repeat_below_s:
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return best, out


# ------------------------------------------------------------------------------------------------ bench_m3_gpu twins
def part_pcg(n):
    mesh = box_mesh(1.0, 1.0, 1.0, n, n, n)
    t_asm, K = timed(lambda: core.assemble(mesh, D, backend_="cpp"), 2.0)
    f = face_traction(mesh, 2, 1, (0.0, 0.0, -1.0))
    K_ff, rhs, _, _ = apply_dirichlet(K, f, fixed(mesh))
    del K
    K_ff.sort_indices()
    nrow = K_ff.shape[0]
    op = core.CsrOperator(K_ff)
    x = np.random.default_rng(0).standard_normal(nrow)
    op @ x
    t_spmv, _ = timed(lambda: [op @ x for _ in range(10)], 1e9)
    t_spmv /= 10
    bytes64 = 12 * K_ff.nnz + 4 * (nrow + 1) + 16 * nrow
    t_pcg, (_, info) = timed(lambda: core.pcg(K_ff, rhs, tol=1e-8, backend_="cpp"))
    row = dict(n=n, dofs=nrow, nnz=K_ff.nnz, t_asm_cpu=t_asm, spmv_ms_cpu=1e3 * t_spmv, GBs_cpu=bytes64 / t_spmv / 1e9,
               its_cpu=info.iterations, t_pcg_cpu=t_pcg)
    print(f"pcg {n:>4} {nrow:>9} asm {t_asm:7.3f} s  SpMV {1e3 * t_spmv:8.3f} ms ({row['GBs_cpu']:5.1f} GB/s)  "
          f"PCG {info.iterations} its {hms(t_pcg)} ({t_pcg:.3f} s)", flush=True)
    return [row]


def part_mf(n, p):
    mesh = box_mesh(1.0, 1.0, 1.0, n, n, n)
    qm = q_mesh(mesh, p)
    x = np.random.default_rng(1).standard_normal(qm.n_dofs)
    rows = []
    for dtype in (np.float64, np.float32):
        op = MatrixFreeElasticity(qm, D, dtype=dtype)
        op.apply_full(x)
        t, _ = timed(lambda: [op.apply_full(x) for _ in range(3)], 1e9)
        t /= 3
        rows.append(dict(element=f"Q{p}", n=n, dofs=qm.n_dofs, dtype=np.dtype(dtype).name, ms_cpu=1e3 * t))
        print(f"mf Q{p} {n:>4} {qm.n_dofs:>9} {np.dtype(dtype).name:>7} {1e3 * t:9.2f} ms", flush=True)
    return rows


def part_mg(n, fine, amplitude):
    mesh = box_mesh(1.0, 1.0, 1.0, n, n, n)
    if amplitude:
        mesh = perturb_interior(mesh, amplitude, seed=3)
    f = face_traction(mesh, 2, 1, (1.0, -0.5, -2.0))
    qm = q_mesh(mesh, 1)
    if fine == "assembled":
        K_ff, rhs, _, _ = apply_dirichlet(core.assemble(mesh, D), f, fixed(mesh))
        A = core.CsrOperator(K_ff)
    else:
        A = MatrixFreeElasticity(qm, D, fixed_dofs=fixed(mesh))
        rhs = f[A.free]
    rows = []
    for cycle, dtype, solver in (("mg64", np.float64, "pcg"), ("mg64", np.float64, "pipelined"),
                                 ("mg32", np.float32, "pcg"), ("mg32", np.float32, "fcg")):
        t0 = time.perf_counter()
        kw = dict(dtype=dtype)
        if fine == "assembled":
            kw["K_ff"] = K_ff
        else:
            kw["fine"] = "matrix_free"
            kw["A_fine"] = A if dtype == np.float64 else MatrixFreeElasticity(qm, D, fixed(mesh), dtype=np.float32)
        mg = GeometricMultigrid(mesh, D, fixed, **kw)
        t_setup = time.perf_counter() - t0
        if solver == "pipelined":
            t, (_, info) = timed(lambda: krylov.pipelined_cg(A, rhs, M=mg, tol=1e-10))
        else:
            t, (_, info) = timed(lambda: krylov.cg(A, rhs, M=mg, tol=1e-10, flexible=solver == "fcg"))
        rows.append(dict(n=n, amplitude=amplitude, fine=fine, dofs=rhs.size, cycle=cycle, solver=solver,
                         levels=len(mg.levels), its_cpu=info.iterations, t_setup_cpu=t_setup, t_solve_cpu=t,
                         true_residual_cpu=info.true_residual))
        print(f"mg {n:>4} {fine:>11} {cycle} {solver:>9} its {info.iterations:>3} solve {hms(t)} ({t:.3f} s)",
              flush=True)
        del mg
    return rows


# ------------------------------------------------------------------------------------------------ bench_methods twin
class Counted:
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


def count(op):
    item = np.dtype(op.dtype).itemsize
    if isinstance(op, MatrixFreeElasticity):
        return Counted(op, op.nbytes + 2 * item * op.qm.n_dofs)
    return Counted(op, op.nbytes + item * (op.shape[0] + op.shape[1]))


def count_mg(mg):
    counters = []
    for lev in mg.levels:
        lev.A = count(lev.A)
        counters.append(lev.A)
        for key in ("P", "R"):
            T = getattr(lev, key)
            if T is not None:
                setattr(lev, key, count(T))
                counters.append(getattr(lev, key))
    return counters


def reductions(method, s=1):
    return {"pcg": 3.0, "fcg": 3.0, "pipelined": 1.0, "sstep": 2.0 / s, "chebyshev": 0.1}[method]


def run_method(name, family, A, rhs, M, method, s=1, bounds=None, counters=(), setup=0.0):
    def solve():
        for c in counters:
            c.reset()
        if method in ("pcg", "fcg"):
            return krylov.cg(A, rhs, M=M, tol=1e-8, flexible=method == "fcg")
        if method == "pipelined":
            return krylov.pipelined_cg(A, rhs, M=M, tol=1e-8)
        if method == "sstep":
            return krylov.sstep_cg(A, rhs, M=M, s=s, tol=1e-8, lmax=bounds[1])
        return krylov.chebyshev(A, rhs, M=M, bounds=bounds, tol=1e-8)

    t, (x, info) = timed(solve)
    nbytes = sum(c.bytes for c in counters)
    its = info.iterations
    row = dict(method=name, family=family, converged=info.converged, iterations=its,
               reductions=round(reductions(method, s) * its, 1), reductions_per_iteration=reductions(method, s),
               fine_operator_applies=counters[0].calls if counters else 0, t_setup=setup, t_solve=t,
               ms_per_iteration=1e3 * t / max(its, 1), GB_moved=nbytes / 1e9, GBs=nbytes / t / 1e9,
               true_residual=info.true_residual)
    return row, x


def methods_size(n, amplitude, csr_max, cheb_jacobi_max):
    mesh = box_mesh(1.0, 1.0, 1.0, n, n, n)
    if amplitude:
        mesh = perturb_interior(mesh, amplitude, seed=3)
    f = face_traction(mesh, 2, 1, (1.0, -0.5, -2.0))
    with_csr = n <= csr_max
    rows = []
    x_ref = None
    base = dict(n=n, amplitude=amplitude)

    def add(row, x):
        nonlocal x_ref
        if x_ref is None:
            x_ref = x
        row["x_vs_pcg"] = float(np.linalg.norm(x - x_ref) / np.linalg.norm(x_ref))
        r = dict(base)
        r.update(row)
        rows.append(r)
        print(f"methods {n:>4} {amplitude:>4} {r['method']:<26} its {r['iterations']:>6} {hms(r['t_solve'])} "
              f"({r['t_solve']:.3f} s) {r['ms_per_iteration']:8.3f} ms/it conv {r['converged']}", flush=True)

    qm1 = q_mesh(mesh, 1)
    t0 = time.perf_counter()
    mf = MatrixFreeElasticity(qm1, D, fixed_dofs=fixed(mesh))
    A_mf = count(mf)
    t_mf = time.perf_counter() - t0
    rhs = f[mf.free]
    base["dofs"] = rhs.size
    if with_csr:
        t0 = time.perf_counter()
        K_ff, rhs_k, _, _ = apply_dirichlet(core.assemble(mesh, D), f, fixed(mesh))
        A_csr = count(core.CsrOperator(K_ff))
        t_asm = time.perf_counter() - t0
        base["nnz"] = K_ff.nnz
        lo, hi = krylov.lanczos_bounds(A_csr, "jacobi", steps=30)
        bounds_j = (lo, 1.05 * hi)
        add(*run_method("pcg jacobi", "1 baseline", A_csr, rhs_k, "jacobi", "pcg", counters=[A_csr], setup=t_asm))
        add(*run_method("pipelined jacobi", "2 sync-avoiding", A_csr, rhs_k, "jacobi", "pipelined", counters=[A_csr]))
        for s in (2, 4, 8):
            add(*run_method(f"s-step {s} jacobi", "2 sync-avoiding", A_csr, rhs_k, "jacobi", "sstep", s=s,
                            bounds=bounds_j, counters=[A_csr]))
        if n <= cheb_jacobi_max:
            add(*run_method("chebyshev jacobi", "2 sync-avoiding", A_csr, rhs_k, "jacobi", "chebyshev",
                            bounds=bounds_j, counters=[A_csr]))
        else:
            SKIPPED.append(f"methods n={n} amp={amplitude}: chebyshev jacobi (hours on the CPU)")
    else:
        SKIPPED.append(f"methods n={n} amp={amplitude}: every CSR row (assembled K does not fit in memory)")
    add(*run_method("pcg jacobi, Q1 matrix-free", "3 matrix-free", A_mf, rhs, "jacobi", "pcg", counters=[A_mf],
                    setup=t_mf))
    fines = (["assembled"] if with_csr else []) + ["matrix_free"]
    for fine in fines:
        for cycle, dtype in (("mg64", np.float64), ("mg32", np.float32)):
            t0 = time.perf_counter()
            if fine == "assembled":
                mg = GeometricMultigrid(mesh, D, fixed, dtype=dtype, K_ff=K_ff)
                A, b = A_csr, rhs_k
            else:
                A_fine = mf if dtype == np.float64 else MatrixFreeElasticity(qm1, D, fixed(mesh), dtype=dtype)
                mg = GeometricMultigrid(mesh, D, fixed, dtype=dtype, fine="matrix_free", A_fine=A_fine)
                A, b = A_mf, rhs
            setup = time.perf_counter() - t0
            counters = [A] + count_mg(mg)
            tag = "CSR" if fine == "assembled" else "Q1 MF"
            if dtype == np.float64:
                lo, hi = krylov.lanczos_bounds(A, mg, steps=10)
                bounds_mg = (lo, 1.05 * hi)
                add(*run_method(f"pcg {cycle} ({tag})", "4 multigrid", A, b, mg, "pcg", counters=counters, setup=setup))
                add(*run_method(f"pipelined {cycle} ({tag})", "2+4", A, b, mg, "pipelined", counters=counters))
                add(*run_method(f"s-step 4 {cycle} ({tag})", "2+4", A, b, mg, "sstep", s=4, bounds=bounds_mg,
                                counters=counters))
                add(*run_method(f"chebyshev {cycle} ({tag})", "2+4", A, b, mg, "chebyshev", bounds=bounds_mg,
                                counters=counters))
            else:
                add(*run_method(f"pcg {cycle} ({tag})", "4 mixed precision", A, b, mg, "pcg", counters=counters,
                                setup=setup))
                add(*run_method(f"fcg {cycle} ({tag})", "4 mixed precision", A, b, mg, "fcg", counters=counters))
            del mg
    return rows


def methods_q2(n, amplitude):
    mesh = box_mesh(1.0, 1.0, 1.0, n, n, n)
    if amplitude:
        mesh = perturb_interior(mesh, amplitude, seed=3)
    qm = q_mesh(mesh, 2)
    t0 = time.perf_counter()
    op = MatrixFreeElasticity(qm, D, fixed_dofs=node_dofs(qm.face_nodes(2, 0)))
    A = count(op)
    setup = time.perf_counter() - t0
    rhs = np.zeros(qm.n_dofs)
    top = qm.face_nodes(2, 1)
    rhs[3 * top + 2] = -1.0 / top.size
    rhs = rhs[op.free]
    row, _ = run_method("pcg jacobi, Q2 matrix-free", "3 matrix-free (Q2)", A, rhs, "jacobi", "pcg", counters=[A],
                        setup=setup)
    r = dict(n=n, amplitude=amplitude, dofs=rhs.size, nnz=0)
    r.update(row)
    r["x_vs_pcg"] = float("nan")
    print(f"methods {n:>4} {amplitude:>4} {r['method']:<26} its {r['iterations']:>6} {hms(r['t_solve'])} "
          f"({r['t_solve']:.3f} s)", flush=True)
    return [r]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", default=["pcg", "mf", "mg", "methods"])
    ap.add_argument("--out", default="mac_m1")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--pcg-sizes", type=int, nargs="+", default=[8, 12, 16, 24, 32, 64, 96])
    ap.add_argument("--mf-sizes", type=int, nargs="+", default=[16, 32, 64, 96])
    ap.add_argument("--mg-sizes", type=int, nargs="+", default=[16, 32, 64, 128])
    ap.add_argument("--mg-assembled-max", type=int, default=64)
    ap.add_argument("--methods-sizes", type=int, nargs="+", default=[32, 64, 128])
    ap.add_argument("--q2-sizes", type=int, nargs="+", default=[32, 64])
    ap.add_argument("--csr-max", type=int, default=64, help="largest n with an assembled K (16 GB: 64)")
    ap.add_argument("--cheb-jacobi-max", type=int, default=64)
    args = ap.parse_args()
    if args.threads:
        core.set_num_threads(args.threads)
    out = RESULTS / args.out
    out.mkdir(exist_ok=True)
    t_start = time.perf_counter()
    print(machine_line(core.num_threads()), "\n", flush=True)
    if "pcg" in args.parts:
        rows = []
        for n in args.pcg_sizes:
            rows += part_pcg(n)
            write_csv(rows, f"{args.out}/m3_cuda_pcg.csv")
    if "mf" in args.parts:
        rows = []
        for p in (1, 2):
            for n in args.mf_sizes:
                rows += part_mf(n, p)
                write_csv(rows, f"{args.out}/m3_cuda_mf.csv")
    if "mg" in args.parts:
        rows = []
        for n in args.mg_sizes:
            for fine in (["assembled"] if n <= args.mg_assembled_max else []) + ["matrix_free"]:
                rows += part_mg(n, fine, 0.2)
                write_csv(rows, f"{args.out}/m3_cuda_mg.csv")
        SKIPPED.append(f"mg n={max(args.mg_sizes)}: assembled fine level (not run on the GPU either)")
    if "methods" in args.parts:
        rows = []
        for amp in (0.0, 0.2):
            for n in args.methods_sizes:
                rows += methods_size(n, amp, args.csr_max, args.cheb_jacobi_max)
                write_csv(rows, f"{args.out}/m3_methods.csv")
            for n in args.q2_sizes:
                rows += methods_q2(n, amp)
                write_csv(rows, f"{args.out}/m3_methods.csv")
    print("\nskipped (not run, nothing extrapolated):")
    for s in SKIPPED:
        print("  ", s)
    print(f"run time {hms(time.perf_counter() - t_start)}")
