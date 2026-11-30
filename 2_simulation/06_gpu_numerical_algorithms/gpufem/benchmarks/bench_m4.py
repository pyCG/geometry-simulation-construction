"""M4: matrix-free operator (sum factorisation) against assembled CSR SpMV, Q1 and Q2, vs n.

Unit cube, n^3 elements, no Dirichlet rows (the full operator y = K x). For each case, back to back:
  scipy CSR SpMV (1 thread), C++ CSR SpMV (OpenMP), C++ matrix-free float64 and float32 (OpenMP),
  NumPy matrix-free (einsum, reference; only up to --numpy-max-dofs).
Memory: bytes of K (CSR) against bytes the matrix-free operator keeps (dxi/dx + w detJ per quadrature
point + connectivity). Before timing, every operator is checked against K @ x.

Run:  python benchmarks/bench_m4.py [--q1 8 16 24 32 48] [--q2 4 8 12 16]
Writes results/m4_matrix_free.csv
"""
import argparse
import time

import numpy as np

from _common import best_of, hms, machine_line, write_csv
from gpufem import box_mesh, isotropic_elasticity, perturb_interior
from gpufem import core
from gpufem.matrixfree import MatrixFreeElasticity, assemble_q, q_mesh


def per_apply(op, x, repeats):
    op @ x
    t, _ = best_of(lambda: [op @ x for _ in range(repeats)], 3)
    return t / repeats


def run(p, n, numpy_max_dofs):
    D = isotropic_elasticity(30e3, 0.2)
    mesh = perturb_interior(box_mesh(1.0, 1.0, 1.0, n, n, n), 0.2, seed=3)
    qm = q_mesh(mesh, p)
    t0 = time.perf_counter()
    K = assemble_q(qm, D, backend_="cpp")
    t_asm = time.perf_counter() - t0
    x = np.random.default_rng(0).standard_normal(qm.n_dofs)
    y = K @ x
    reps = max(3, int(2e7 // max(K.nnz, 1)))
    t_sp = per_apply(K, x, reps)
    t_cpp = per_apply(core.CsrOperator(K), x, reps)
    t0 = time.perf_counter()
    mf = MatrixFreeElasticity(qm, D, backend_="cpp")
    t_mf_setup = time.perf_counter() - t0
    mf32 = MatrixFreeElasticity(qm, D, backend_="cpp", dtype=np.float32)
    err = np.abs(mf @ x - y).max() / np.abs(y).max()
    err32 = np.abs(mf32 @ x - y).max() / np.abs(y).max()
    t_mf = per_apply(mf, x, reps)
    t_mf32 = per_apply(mf32, x.astype(np.float32), reps)
    threads = core.num_threads()
    core.set_num_threads(1)
    t_cpp_1 = per_apply(core.CsrOperator(K), x, reps)
    t_mf_1 = per_apply(mf, x, reps)
    core.set_num_threads(threads)
    t_np = float("nan")
    if qm.n_dofs <= numpy_max_dofs:
        mfn = MatrixFreeElasticity(qm, D, backend_="numpy")
        assert np.abs(mfn @ x - y).max() < 1e-12 * np.abs(y).max()
        t_np = per_apply(mfn, x, 3)
    K_bytes = K.data.nbytes + K.indices.nbytes + K.indptr.nbytes
    return dict(element=f"Q{p}", n=n, dofs=qm.n_dofs, nnz=K.nnz, K_MB=K_bytes / 1e6, MF_MB=mf.nbytes / 1e6,
                MF32_MB=mf32.nbytes / 1e6, t_assembly_cpp=t_asm, t_mf_setup=t_mf_setup,
                ms_spmv_scipy=1e3 * t_sp, ms_spmv_cpp=1e3 * t_cpp, ms_mf_cpp=1e3 * t_mf, ms_mf_cpp_f32=1e3 * t_mf32,
                ms_mf_numpy=1e3 * t_np, mf_vs_spmv_cpp=t_cpp / t_mf,
                ms_spmv_cpp_1thread=1e3 * t_cpp_1, ms_mf_cpp_1thread=1e3 * t_mf_1, mf_vs_spmv_1thread=t_cpp_1 / t_mf_1,
                threads=threads, rel_err_f64=err, rel_err_f32=err32,
                ns_per_dof_spmv_cpp=1e9 * t_cpp / qm.n_dofs, ns_per_dof_mf_cpp=1e9 * t_mf / qm.n_dofs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--q1", type=int, nargs="+", default=[8, 16, 24, 32, 48])
    ap.add_argument("--q2", type=int, nargs="+", default=[4, 8, 12, 16])
    ap.add_argument("--numpy-max-dofs", type=int, default=120_000)
    ap.add_argument("--threads", type=int, default=None, help="OpenMP threads (default: all)")
    args = ap.parse_args()
    if args.threads:
        core.set_num_threads(args.threads)
    if not core.HAVE_CORE:
        raise SystemExit("C++ extension not built: cmake -S . -B build && cmake --build build")
    t_start = time.perf_counter()
    print(machine_line(core.num_threads()), "\n")
    print(f"ms per y = K x; '1t' = one thread (the stable comparison), the others with {core.num_threads()} threads")
    print(f"{'el':>3} {'n':>3} {'dofs':>7} {'K MB':>7} {'MF MB':>6} {'scipy':>7} {'CSR 1t':>7} {'MF 1t':>7} "
          f"{'CSR/MF':>6} {'C++ CSR':>7} {'C++ MF':>7} {'MF f32':>7} {'CSR/MF':>6} {'NumPy MF':>8} {'err':>8}")
    rows = []
    for p, sizes in ((1, args.q1), (2, args.q2)):
        for n in sizes:
            r = run(p, n, args.numpy_max_dofs)
            rows.append(r)
            print(f"{r['element']:>3} {n:>3} {r['dofs']:>7} {r['K_MB']:>7.1f} {r['MF_MB']:>6.1f} "
                  f"{r['ms_spmv_scipy']:>7.2f} {r['ms_spmv_cpp_1thread']:>7.2f} {r['ms_mf_cpp_1thread']:>7.2f} "
                  f"{r['mf_vs_spmv_1thread']:>6.2f} {r['ms_spmv_cpp']:>7.2f} {r['ms_mf_cpp']:>7.2f} "
                  f"{r['ms_mf_cpp_f32']:>7.2f} {r['mf_vs_spmv_cpp']:>6.2f} {r['ms_mf_numpy']:>8.1f} {r['rel_err_f64']:>8.1e}")
    print(f"\nwritten {write_csv(rows, 'm4_matrix_free.csv')}   run time {hms(time.perf_counter() - t_start)}")
