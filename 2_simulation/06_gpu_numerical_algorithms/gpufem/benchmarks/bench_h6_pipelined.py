"""H6 (CPU part): pipelined CG (Ghysels & Vanroose 2014) against standard PCG, same problems.

Problem as M1 (unit cube, clamped at z = 0, traction on z = 1), CG to 1e-10. Preconditioners:
Jacobi and the M5 multigrid V-cycle (float64). Both solvers use the same operator (C++ CSR SpMV,
or the matrix-free operator for n > --assembled-max) and run back to back.
On one CPU nothing overlaps, so the pipelined method is not expected to be faster here; what it
buys is one global reduction per iteration instead of two (it matters on a GPU / across MPI ranks),
for 5 extra vectors and a recurrence-updated residual (attainable accuracy: see the true residual).

Run:  python benchmarks/bench_h6_pipelined.py [--sizes 8 16 32 64] [--threads 4]
Writes results/h6_pipelined_cg.csv
"""
import argparse
import time

import numpy as np

from _common import hms, machine_line, write_csv
from gpufem import apply_dirichlet, box_mesh, face_traction, isotropic_elasticity, node_dofs
from gpufem import core, krylov
from gpufem.matrixfree import MatrixFreeElasticity, q_mesh
from gpufem.multigrid import GeometricMultigrid

D = isotropic_elasticity(E=30e3, nu=0.2)
TOL = 1e-10


def fixed(mesh):
    return node_dofs(mesh.face_nodes(2, 0))


def run(n, assembled_max, jacobi_max):
    mesh = box_mesh(1.0, 1.0, 1.0, n, n, n)
    f = face_traction(mesh, 2, 1, (0.0, 0.0, -1.0))
    if n <= assembled_max:
        K_ff, rhs, _, _ = apply_dirichlet(core.assemble(mesh, D), f, fixed(mesh))
        A = core.CsrOperator(K_ff)
        mg = GeometricMultigrid(mesh, D, fixed, K_ff=K_ff)
    else:
        A = MatrixFreeElasticity(q_mesh(mesh, 1), D, fixed_dofs=fixed(mesh))
        rhs = f[A.free]
        mg = GeometricMultigrid(mesh, D, fixed, fine="matrix_free", A_fine=A)
    rows = []
    precs = [("mg", mg)] + ([("jacobi", "jacobi")] if n <= jacobi_max else [])
    for pname, M in precs:
        x_cg, i_cg = krylov.cg(A, rhs, M=M, tol=TOL)
        x_pp, i_pp = krylov.pipelined_cg(A, rhs, M=M, tol=TOL)
        diff = np.linalg.norm(x_pp - x_cg) / np.linalg.norm(x_cg)
        for solver, info in (("pcg", i_cg), ("pipelined", i_pp)):
            r = dict(n=n, dofs=rhs.size, preconditioner=pname, solver=solver, iterations=info.iterations,
                     converged=info.converged, true_residual=info.true_residual, t_solve=info.time_s,
                     vectors=info.vectors, reductions_per_iteration=info.reductions_per_iteration,
                     reductions_total=info.iterations * info.reductions_per_iteration,
                     extra_vector_MB=(info.vectors - 5) * rhs.size * 8 / 1e6,
                     x_rel_diff_to_pcg=diff if solver == "pipelined" else 0.0)
            rows.append(r)
            print(f"{n:>3} {rhs.size:>7} {pname:>7} {solver:>10} {info.iterations:>5} {r['reductions_total']:>5} "
                  f"{info.vectors:>3} {r['extra_vector_MB']:>7.1f} {info.time_s:>8.2f} {info.true_residual:>9.1e} "
                  f"{r['x_rel_diff_to_pcg']:>9.1e}", flush=True)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[8, 16, 32, 64])
    ap.add_argument("--assembled-max", type=int, default=32)
    ap.add_argument("--jacobi-max", type=int, default=32)
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()
    if args.threads:
        core.set_num_threads(args.threads)
    t_start = time.perf_counter()
    print(machine_line(core.num_threads()), "\n")
    print(f"{'n':>3} {'dofs':>7} {'prec':>7} {'solver':>10} {'its':>5} {'syncs':>5} {'vec':>3} {'+vec MB':>7} "
          f"{'solve s':>8} {'true res':>9} {'|dx|/|x|':>9}")
    rows = []
    for n in args.sizes:
        rows += run(n, args.assembled_max, args.jacobi_max)
    print(f"\nwritten {write_csv(rows, 'h6_pipelined_cg.csv')}   run time {hms(time.perf_counter() - t_start)}")
