"""M5: geometric multigrid preconditioned CG, iteration counts against n (8 ... 64).

Problem as M1 (unit cube, clamped at z = 0, traction (0, 0, -1) on z = 1, CG to 1e-8), plus the
same with interior nodes perturbed by 20 % of the spacing. Variants, run back to back per n:
  jacobi        C++ Jacobi-PCG on the assembled K (M2)            n <= --assembled-max
  jacobi-mf     Jacobi-PCG on the matrix-free operator (M4)       n > --assembled-max
  mg            MG: assembled fine level, rediscretised coarse levels
  mg-galerkin   MG: assembled fine level, Galerkin coarse levels P^T A P
  mg-mf         MG: matrix-free fine level (no global K at all on the finest mesh), rediscretised coarse
Smoother: Chebyshev degree 3 on D^-1 A, range [lmax/15, 1.1 lmax], coarsest mesh 4^3 (direct).

Run:  python benchmarks/bench_m5.py [--sizes 8 16 32 64] [--threads 4]
Writes results/m5_multigrid.csv
"""
import argparse
import time

import numpy as np

from _common import hms, machine_line, write_csv
from gpufem import apply_dirichlet, box_mesh, face_traction, isotropic_elasticity, node_dofs, perturb_interior
from gpufem import core, krylov
from gpufem.matrixfree import MatrixFreeElasticity, q_mesh
from gpufem.multigrid import GeometricMultigrid

D = isotropic_elasticity(E=30e3, nu=0.2)
TOL = 1e-8


def fixed(mesh):
    return node_dofs(mesh.face_nodes(2, 0))


def run(n, amplitude, assembled_max):
    mesh = box_mesh(1.0, 1.0, 1.0, n, n, n)
    if amplitude:
        mesh = perturb_interior(mesh, amplitude, seed=3)
    f = face_traction(mesh, 2, 1, (0.0, 0.0, -1.0))
    rows = []

    def row(variant, info, setup, mg=None, extra=None):
        r = dict(n=n, amplitude=amplitude, dofs=rhs.size, variant=variant, iterations=info.iterations,
                 converged=info.converged, true_residual=info.true_residual if hasattr(info, "true_residual") else
                 float("nan"), t_setup=setup, t_solve=info.time_s,
                 levels=len(mg.levels) if mg else 1, coarsest=str(mg.shapes[-1]) if mg else "",
                 operator_complexity=mg.operator_complexity() if mg else float("nan"))
        r.update(extra or {})
        rows.append(r)
        print(f"{n:>3} {amplitude:>4} {rhs.size:>7} {variant:>12} {info.iterations:>5} {r['levels']:>3} "
              f"{setup:>8.2f} {info.time_s:>8.2f} {r['true_residual']:>9.1e}", flush=True)

    if n <= assembled_max:
        t0 = time.perf_counter()
        K = core.assemble(mesh, D)
        K_ff, rhs, _, _ = apply_dirichlet(K, f, fixed(mesh))
        A = core.CsrOperator(K_ff)
        t_asm = time.perf_counter() - t0
        _, info = core.pcg(K_ff, rhs, tol=TOL)
        info.true_residual = np.nan
        row("jacobi", info, t_asm)
        for name, kw in (("mg", {}), ("mg-galerkin", dict(coarse="galerkin"))):
            t0 = time.perf_counter()
            mg = GeometricMultigrid(mesh, D, fixed, K_ff=K_ff, **kw)
            setup = t_asm + time.perf_counter() - t0
            _, info = krylov.cg(A, rhs, M=mg, tol=TOL)
            row(name, info, setup, mg)
    t0 = time.perf_counter()
    op = MatrixFreeElasticity(q_mesh(mesh, 1), D, fixed_dofs=fixed(mesh))
    rhs = f[op.free]
    t_op = time.perf_counter() - t0
    if n > assembled_max:
        _, info = krylov.cg(op, rhs, M="jacobi", tol=TOL)
        row("jacobi-mf", info, t_op)
    t0 = time.perf_counter()
    mg = GeometricMultigrid(mesh, D, fixed, fine="matrix_free", A_fine=op)
    _, info = krylov.cg(op, rhs, M=mg, tol=TOL)
    row("mg-mf", info, t_op + time.perf_counter() - t0 - info.time_s, mg)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[8, 16, 32, 64])
    ap.add_argument("--amplitudes", type=float, nargs="+", default=[0.0, 0.2])
    ap.add_argument("--assembled-max", type=int, default=32)
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()
    if args.threads:
        core.set_num_threads(args.threads)
    t_start = time.perf_counter()
    print(machine_line(core.num_threads()), "\n")
    print(f"{'n':>3} {'amp':>4} {'dofs':>7} {'variant':>12} {'its':>5} {'lev':>3} {'setup s':>8} {'solve s':>8} "
          f"{'true res':>9}")
    rows = []
    for amp in args.amplitudes:
        for n in args.sizes:
            rows += run(n, amp, args.assembled_max)
    print(f"\nwritten {write_csv(rows, 'm5_multigrid.csv')}   run time {hms(time.perf_counter() - t_start)}")
