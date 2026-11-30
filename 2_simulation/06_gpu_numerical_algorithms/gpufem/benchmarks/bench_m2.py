"""M2: C++ core against the M1 reference, timed back to back on the same problem.

Problem as M1: unit cube, n^3 Hex8, clamped at z = 0, traction on z = 1, PCG to 1e-8.
Every M1/C++ pair runs one right after the other (best of `--repeats`), because other jobs on the
machine change the timings from minute to minute; compare within a row, not across runs.

Run:  python benchmarks/bench_m2.py [--sizes 8 12 16 24 32] [--repeats 3]
Writes results/m2_core.csv
"""
import argparse
import time

import numpy as np

from _common import best_of, hms, machine_line, write_csv
from gpufem import apply_dirichlet, assemble_stiffness, box_mesh, face_traction, isotropic_elasticity, node_dofs, pcg
from gpufem import core


def spmv_gbs(A, nbytes, repeats=20):
    x = np.random.default_rng(0).standard_normal(A.shape[1])
    A @ x
    t, _ = best_of(lambda: [A @ x for _ in range(repeats)], 3)
    t /= repeats
    return t, nbytes / t / 1e9


def run(n, repeats):
    D = isotropic_elasticity(E=30e3, nu=0.2)
    mesh = box_mesh(1.0, 1.0, 1.0, n, n, n)
    r_asm = 1 if n >= 24 else repeats
    t_asm_m1, K1 = best_of(lambda: assemble_stiffness(mesh, D), r_asm)
    t_asm_cpp, K2 = best_of(lambda: core.assemble(mesh, D, backend_="cpp"), r_asm)
    same_pattern = np.array_equal(K1.indptr, K2.indptr) and np.array_equal(K1.indices, K2.indices)
    k_err = abs(K1 - K2).max() / abs(K1).max()

    f = face_traction(mesh, 2, 1, (0.0, 0.0, -1.0))
    K_ff, rhs, _, _ = apply_dirichlet(K1, f, node_dofs(mesh.face_nodes(2, 0)))
    t_cg_m1, (x1, i1) = best_of(lambda: pcg(K_ff, rhs, tol=1e-8), repeats)
    t_cg_cpp, (x2, i2) = best_of(lambda: core.pcg(K_ff, rhs, tol=1e-8, backend_="cpp"), repeats)

    nbytes = K_ff.data.nbytes + K_ff.indices.nbytes + K_ff.indptr.nbytes + 2 * 8 * K_ff.shape[0]
    t_sp_m1, gbs_m1 = spmv_gbs(K_ff, nbytes)
    op = core.CsrOperator(K_ff)
    t_sp_cpp, gbs_cpp = spmv_gbs(op, nbytes)
    threads = core.num_threads()
    core.set_num_threads(1)
    t_sp_1t, gbs_1t = spmv_gbs(op, nbytes)
    core.set_num_threads(threads)
    return dict(n=n, dofs=K_ff.shape[0], nnz=K_ff.nnz, same_pattern=same_pattern, K_rel_diff=k_err,
                t_asm_m1=t_asm_m1, t_asm_cpp=t_asm_cpp, asm_speedup=t_asm_m1 / t_asm_cpp,
                its_m1=i1.iterations, its_cpp=i2.iterations,
                x_rel_diff=np.linalg.norm(x2 - x1) / np.linalg.norm(x1),
                t_pcg_m1=t_cg_m1, t_pcg_cpp=t_cg_cpp, pcg_speedup=t_cg_m1 / t_cg_cpp,
                spmv_ms_scipy=1e3 * t_sp_m1, spmv_ms_cpp=1e3 * t_sp_cpp, spmv_ms_cpp_1thread=1e3 * t_sp_1t,
                GBs_scipy=gbs_m1, GBs_cpp=gbs_cpp, GBs_cpp_1thread=gbs_1t, threads=threads)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[8, 12, 16, 24, 32])
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    if not core.HAVE_CORE:
        raise SystemExit("C++ extension not built: cmake -S . -B build && cmake --build build")
    t_start = time.perf_counter()
    print(machine_line(core.num_threads()), "\n")
    print(f"{'n':>3} {'dofs':>7} {'asm M1':>7} {'asm C++':>7} {'x':>5} {'its M1':>6} {'its C++':>7} "
          f"{'PCG M1':>7} {'PCG C++':>7} {'x':>5} {'GB/s sp':>7} {'GB/s 1t':>7} {'GB/s C++':>8} {'|dx|/|x|':>9}")
    rows = []
    for n in args.sizes:
        r = run(n, args.repeats)
        rows.append(r)
        print(f"{n:>3} {r['dofs']:>7} {r['t_asm_m1']:>7.3f} {r['t_asm_cpp']:>7.3f} {r['asm_speedup']:>5.1f} "
              f"{r['its_m1']:>6} {r['its_cpp']:>7} {r['t_pcg_m1']:>7.3f} {r['t_pcg_cpp']:>7.3f} "
              f"{r['pcg_speedup']:>5.1f} {r['GBs_scipy']:>7.1f} {r['GBs_cpp_1thread']:>7.1f} {r['GBs_cpp']:>8.1f} "
              f"{r['x_rel_diff']:>9.1e}")
    print(f"\nwritten {write_csv(rows, 'm2_core.csv')}   run time {hms(time.perf_counter() - t_start)}")
