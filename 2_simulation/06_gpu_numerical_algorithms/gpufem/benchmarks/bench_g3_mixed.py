"""G3 (CPU part): multigrid preconditioner in float32 inside float64 CG.

Same V-cycle (Chebyshev 3, rediscretised coarse levels, direct 4^3 coarsest) built in float64 and
in float32: every level operator, P, P^T, D^-1 and the coarse LU in single precision. The outer CG,
its vectors and the true operator stay float64, so the attainable accuracy is still float64.
Variants run back to back: mg64 + PCG, mg32 + PCG, mg32 + flexible PCG (Polak-Ribiere beta).
Fine level assembled (n <= --assembled-max) or matrix-free (all n).

Run:  python benchmarks/bench_g3_mixed.py [--sizes 16 32 64] [--threads 4]
Writes results/g3_mixed_precision.csv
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
TOL = 1e-10


def fixed(mesh):
    return node_dofs(mesh.face_nodes(2, 0))


def run(n, fine, amplitude):
    mesh = box_mesh(1.0, 1.0, 1.0, n, n, n)
    if amplitude:
        mesh = perturb_interior(mesh, amplitude, seed=3)
    f = face_traction(mesh, 2, 1, (1.0, -0.5, -2.0))
    qm = q_mesh(mesh, 1)
    if fine == "assembled":
        K_ff, rhs, _, _ = apply_dirichlet(core.assemble(mesh, D), f, fixed(mesh))
        A = core.CsrOperator(K_ff)
        kw = dict(K_ff=K_ff)
        A32 = None
    else:
        A = MatrixFreeElasticity(qm, D, fixed_dofs=fixed(mesh))
        rhs = f[A.free]
        kw = dict(fine="matrix_free")
    rows, x_ref = [], None
    for name, dtype, flexible in (("mg64 pcg", np.float64, False), ("mg32 pcg", np.float32, False),
                                  ("mg32 fcg", np.float32, True)):
        t0 = time.perf_counter()
        extra = dict(kw)
        if fine == "matrix_free":
            extra["A_fine"] = A if dtype == np.float64 else MatrixFreeElasticity(qm, D, fixed(mesh), dtype=np.float32)
        mg = GeometricMultigrid(mesh, D, fixed, dtype=dtype, **extra)
        setup = time.perf_counter() - t0
        x, info = krylov.cg(A, rhs, M=mg, tol=TOL, flexible=flexible)
        if x_ref is None:
            x_ref = x
        r = dict(n=n, amplitude=amplitude, fine=fine, dofs=rhs.size, variant=name, iterations=info.iterations,
                 converged=info.converged, true_residual=info.true_residual, t_setup=setup, t_solve=info.time_s,
                 t_per_iteration=info.time_s / max(info.iterations, 1), hierarchy_MB=mg.nbytes() / 1e6,
                 x_rel_diff_to_mg64=np.linalg.norm(x - x_ref) / np.linalg.norm(x_ref))
        rows.append(r)
        print(f"{n:>3} {amplitude:>4} {fine:>11} {rhs.size:>7} {name:>9} {info.iterations:>4} {setup:>7.2f} "
              f"{info.time_s:>7.2f} {1e3 * r['t_per_iteration']:>7.1f} {r['hierarchy_MB']:>8.1f} "
              f"{info.true_residual:>9.1e} {r['x_rel_diff_to_mg64']:>9.1e}", flush=True)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[16, 32, 64])
    ap.add_argument("--assembled-max", type=int, default=32)
    ap.add_argument("--amplitude", type=float, default=0.2)
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()
    if args.threads:
        core.set_num_threads(args.threads)
    t_start = time.perf_counter()
    print(machine_line(core.num_threads()), "\n")
    print(f"{'n':>3} {'amp':>4} {'fine':>11} {'dofs':>7} {'variant':>9} {'its':>4} {'setup':>7} {'solve':>7} "
          f"{'ms/it':>7} {'MG MB':>8} {'true res':>9} {'|dx|/|x|':>9}")
    rows = []
    for n in args.sizes:
        for fine in (["assembled"] if n <= args.assembled_max else []) + ["matrix_free"]:
            rows += run(n, fine, args.amplitude)
    print(f"\nwritten {write_csv(rows, 'g3_mixed_precision.csv')}   run time {hms(time.perf_counter() - t_start)}")
