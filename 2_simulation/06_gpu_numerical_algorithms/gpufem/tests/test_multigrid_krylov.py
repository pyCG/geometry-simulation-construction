"""M5 (geometric multigrid), H6 (pipelined CG) and G3 (float32 multigrid inside float64 CG)."""
import numpy as np
import pytest
import scipy.sparse.linalg as spla

from gpufem import (apply_dirichlet, box_mesh, face_traction, isotropic_elasticity, node_dofs, pcg,
                    perturb_interior)
from gpufem import core, krylov
from gpufem.multigrid import GeometricMultigrid, coarsen, prolongation

D = isotropic_elasticity(E=30e3, nu=0.2)


def fixed(mesh):
    return node_dofs(mesh.face_nodes(2, 0))


def problem(n, amplitude=0.0, seed=3):
    mesh = box_mesh(1.0, 1.0, 1.0, n, n, n)
    if amplitude:
        mesh = perturb_interior(mesh, amplitude, seed=seed)
    f = face_traction(mesh, 2, 1, (1.0, -0.5, -2.0))
    K_ff, rhs, _, _ = apply_dirichlet(core.assemble(mesh, D), f, fixed(mesh))
    return mesh, K_ff, rhs


# ---------------------------------------------------------------- Krylov
def test_cg_with_jacobi_is_m1_pcg():
    _, K, b = problem(6, 0.2)
    x1, i1 = pcg(K, b, tol=1e-10)
    x2, i2 = krylov.cg(K, b, M="jacobi", tol=1e-10)
    assert i2.iterations == i1.iterations and np.array_equal(x1, x2)


@pytest.mark.parametrize("n, amplitude", [(4, 0.2), (8, 0.0), (8, 0.2)])
def test_pipelined_cg_matches_cg(n, amplitude):
    _, K, b = problem(n, amplitude)
    x1, i1 = krylov.cg(K, b, M="jacobi", tol=1e-10)
    x2, i2 = krylov.pipelined_cg(K, b, M="jacobi", tol=1e-10)
    assert i2.converged and abs(i2.iterations - i1.iterations) <= 2
    assert i2.reductions_per_iteration == 1 and i1.reductions_per_iteration == 2
    assert i2.vectors - i1.vectors == 5
    assert i2.true_residual < 1e-9
    assert np.linalg.norm(x2 - x1) < 1e-8 * np.linalg.norm(x1)


# ---------------------------------------------------------------- multigrid pieces
def test_coarsen_and_prolongation_reproduce_linear_fields():
    fine = perturb_interior(box_mesh(2.0, 1.0, 1.0, 8, 4, 4), 0.2, seed=1)
    c = coarsen(fine)
    assert c.shape == (4, 2, 2)
    box_f, box_c = box_mesh(2.0, 1.0, 1.0, 8, 4, 4), box_mesh(2.0, 1.0, 1.0, 4, 2, 2)
    A = np.array([[1.0, 2.0, -1.0], [0.5, -1.0, 3.0], [2.0, 0.0, 1.0]])
    P = prolongation(c.shape)
    u_c = (box_c.nodes @ A.T).ravel()
    assert np.allclose(P @ u_c, (box_f.nodes @ A.T).ravel(), atol=1e-13)


def test_galerkin_equals_rediscretised_on_a_box():
    mesh, K, _ = problem(8)
    mg_r = GeometricMultigrid(mesh, D, fixed, K_ff=K, coarse="rediscretise")
    mg_g = GeometricMultigrid(mesh, D, fixed, K_ff=K, coarse="galerkin")
    for lr, lg in zip(mg_r.levels[1:], mg_g.levels[1:]):
        Ar, Ag = lr.A.A, lg.A.A
        assert abs(Ar - Ag).max() < 1e-10 * abs(Ar).max()


@pytest.mark.parametrize("options", [dict(), dict(coarse="galerkin"), dict(fine="matrix_free"),
                                     dict(smoother="jacobi")])
def test_mg_pcg_matches_direct(options):
    mesh, K, b = problem(8, 0.2)
    u_ref = spla.spsolve(K.tocsc(), b)
    mg = GeometricMultigrid(mesh, D, fixed, K_ff=K, **options)
    x, info = krylov.cg(core.CsrOperator(K), b, M=mg, tol=1e-10)
    assert info.converged and info.iterations < 20
    assert np.linalg.norm(x - u_ref) < 1e-8 * np.linalg.norm(u_ref)


@pytest.mark.parametrize("amplitude", [0.0, 0.2])
def test_mg_iterations_flat_in_n(amplitude):
    its = []
    for n in (8, 16, 32):
        mesh, K, b = problem(n, amplitude)
        mg = GeometricMultigrid(mesh, D, fixed, K_ff=K)
        _, info = krylov.cg(core.CsrOperator(K), b, M=mg, tol=1e-8)
        assert info.converged
        its.append(info.iterations)
    assert max(its) - min(its) <= 2, its        # Jacobi-PCG: 46 -> 182 on the same family (M1)
    assert max(its) <= 15


def test_pipelined_cg_with_multigrid():
    mesh, K, b = problem(8, 0.2)
    mg = GeometricMultigrid(mesh, D, fixed, K_ff=K)
    x1, i1 = krylov.cg(K, b, M=mg, tol=1e-10)
    x2, i2 = krylov.pipelined_cg(K, b, M=mg, tol=1e-10)
    assert i2.converged and abs(i2.iterations - i1.iterations) <= 1
    assert np.linalg.norm(x2 - x1) < 1e-8 * np.linalg.norm(x1)


# ---------------------------------------------------------------- G3 mixed precision
@pytest.mark.parametrize("fine", ["assembled", "matrix_free"])
@pytest.mark.parametrize("flexible", [False, True])
def test_float32_multigrid_inside_float64_cg(fine, flexible):
    mesh, K, b = problem(16, 0.2)
    mg64 = GeometricMultigrid(mesh, D, fixed, K_ff=K, fine=fine)
    mg32 = GeometricMultigrid(mesh, D, fixed, K_ff=K, fine=fine, dtype=np.float32)
    assert mg32.levels[0].dinv.dtype == np.float32
    x64, i64 = krylov.cg(core.CsrOperator(K), b, M=mg64, tol=1e-10)
    x32, i32 = krylov.cg(core.CsrOperator(K), b, M=mg32, tol=1e-10, flexible=flexible)
    assert i32.converged and i32.true_residual < 2e-10
    assert i32.iterations <= i64.iterations + 2
    assert np.linalg.norm(x32 - x64) < 1e-8 * np.linalg.norm(x64)


def test_pipelined_cg_stops_cleanly_with_float32_multigrid():
    """Documented limitation: pipelined CG needs a linear M; float32 rounding breaks u = M r."""
    mesh, K, b = problem(8, 0.2)
    mg32 = GeometricMultigrid(mesh, D, fixed, K_ff=K, dtype=np.float32)
    _, info = krylov.pipelined_cg(K, b, M=mg32, tol=1e-10, maxiter=60)
    assert np.all(np.isfinite(info.residual_history))


# ---------------------------------------------------------------- s-step CG and Chebyshev (method comparison)
@pytest.mark.parametrize("s, extra", [(1, 0), (2, 0), (4, 4), (8, 8)])
def test_sstep_cg_follows_cg(s, extra):
    """s-step CG = PCG in exact arithmetic: same solution, iterations within `extra` of PCG (Chebyshev basis)."""
    _, K, b = problem(8, 0.2)
    x0, i0 = krylov.cg(K, b, tol=1e-10)
    x, info = krylov.sstep_cg(K, b, s=s, tol=1e-10)
    assert info.converged
    assert i0.iterations <= info.iterations + s and info.iterations <= i0.iterations + extra + s
    assert info.true_residual < 1e-9
    assert np.linalg.norm(x - x0) / np.linalg.norm(x0) < 1e-8


def test_sstep_cg_with_multigrid():
    mesh, K, b = problem(8, 0.2)
    mg = GeometricMultigrid(mesh, D, fixed, K_ff=K)
    _, i0 = krylov.cg(K, b, M=mg, tol=1e-10)
    _, info = krylov.sstep_cg(K, b, M=mg, s=4, tol=1e-10)
    assert info.converged and info.iterations <= i0.iterations + 4 and info.true_residual < 1e-9


@pytest.mark.parametrize("prec", ["jacobi", "mg"])
def test_chebyshev_converges_without_inner_products(prec):
    mesh, K, b = problem(6, 0.2)
    M = GeometricMultigrid(mesh, D, fixed, K_ff=K) if prec == "mg" else "jacobi"
    x, info = krylov.chebyshev(K, b, M=M, tol=1e-10)
    x_ref = spla.spsolve(K.tocsc(), b)
    assert info.converged and info.reductions_per_iteration == 0
    assert np.linalg.norm(x - x_ref) / np.linalg.norm(x_ref) < 1e-8


def test_lanczos_bounds_inside_the_spectrum():
    _, K, _ = problem(4, 0.2)
    d = K.diagonal()
    A = (K.multiply(1.0 / np.sqrt(d)[:, None]).multiply(1.0 / np.sqrt(d)[None, :])).toarray()   # D^-1/2 K D^-1/2
    ev = np.linalg.eigvalsh(A)
    lo, hi = krylov.lanczos_bounds(K, "jacobi", steps=20)
    assert ev.min() - 1e-12 <= lo and hi <= ev.max() + 1e-12
