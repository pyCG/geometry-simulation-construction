"""M2: the C++ core reproduces M1 (element matrices, CSR, PCG iterations, patch tests); fallback works."""
import numpy as np
import pytest

from gpufem import (apply_dirichlet, assemble_stiffness, box_mesh, element_stiffness, face_traction,
                    isotropic_elasticity, node_dofs, pcg, perturb_interior)
from gpufem import core

needs_core = pytest.mark.skipif(not core.HAVE_CORE, reason="C++ extension not built (cmake, see README)")
D = isotropic_elasticity(E=30e3, nu=0.2)


def clamped(n, amplitude, seed=3):
    mesh = box_mesh(1.0, 1.0, 1.0, n, n, n)
    if amplitude:
        mesh = perturb_interior(mesh, amplitude, seed=seed)
    f = face_traction(mesh, axis=2, side=1, traction=(1.0, -0.5, -2.0))
    return mesh, f, node_dofs(mesh.face_nodes(2, 0))


@needs_core
@pytest.mark.parametrize("order", [1, 2, 3])
def test_element_stiffness_matches_m1(order):
    rng = np.random.default_rng(0)
    one = box_mesh(2.0, 1.0, 1.5, 1, 1, 1)
    X = one.nodes[one.elements] + rng.uniform(-0.15, 0.15, (5, 8, 3))
    K_ref = element_stiffness(X, D, order)
    K_cpp = core.element_stiffness(X, D, order, backend_="cpp")
    assert np.abs(K_cpp - K_ref).max() < 1e-12 * np.abs(K_ref).max()


@needs_core
def test_inverted_element_raises():
    one = box_mesh(1.0, 1.0, 1.0, 1, 1, 1)
    X = one.nodes[one.elements].copy()
    X[0, [0, 1]] = X[0, [1, 0]]
    with pytest.raises(ValueError, match="inverted"):
        core.element_stiffness(X, D, backend_="cpp")


@needs_core
@pytest.mark.parametrize("n, amplitude", [(3, 0.25), (6, 0.0), (8, 0.2)])
def test_csr_assembly_matches_m1(n, amplitude):
    mesh, _, _ = clamped(n, amplitude)
    K1 = assemble_stiffness(mesh, D)
    K2 = core.assemble(mesh, D, backend_="cpp")
    assert np.array_equal(K1.indptr, K2.indptr) and np.array_equal(K1.indices, K2.indices)
    assert abs(K1 - K2).max() < 1e-12 * abs(K1).max()


@needs_core
def test_assembly_is_independent_of_thread_count():
    mesh, _, _ = clamped(6, 0.2)
    threads = core.num_threads()
    try:
        core.set_num_threads(1)
        K1 = core.assemble(mesh, D, backend_="cpp")
        core.set_num_threads(max(2, threads))
        K2 = core.assemble(mesh, D, backend_="cpp")
    finally:
        core.set_num_threads(threads)
    assert np.array_equal(K1.data, K2.data)       # bitwise: colour-by-colour scatter is deterministic


@needs_core
@pytest.mark.parametrize("n, amplitude", [(4, 0.2), (8, 0.0), (8, 0.2), (12, 0.0), (12, 0.2), (16, 0.0)])
def test_pcg_same_iterations_as_m1(n, amplitude):
    mesh, f, fixed = clamped(n, amplitude)
    K_ff, rhs, _, _ = apply_dirichlet(assemble_stiffness(mesh, D), f, fixed)
    for tol in (1e-8, 1e-12):
        x1, i1 = pcg(K_ff, rhs, tol=tol)
        x2, i2 = core.pcg(K_ff, rhs, tol=tol, backend_="cpp")
        # The NumPy reference sums its dot products in the order of its BLAS (Accelerate on macOS, OpenBLAS on Linux),
        # the C++ core in fixed blocks: the counts match on macOS, and elsewhere the last iteration may fall either side
        # of the tolerance. One iteration either way is rounding, not a different algorithm.
        assert i2.converged and abs(i2.iterations - i1.iterations) <= 1
        h1, h2 = np.asarray(i1.residual_history), np.asarray(i2.residual_history)
        k = min(len(h1), len(h2))
        h1, h2 = h1[:k], h2[:k]
        assert np.allclose(h2[:10], h1[:10], rtol=1e-10, atol=0)   # rounding grows along the run
        # The rounding of the dot products grows along the run as the search directions lose their orthogonality. For n = 16 on
        # macOS the two histories differ by 2.5e-4 down to a residual of 1e-6, by 2 % down to 1e-7 and by 5 % down to 1e-8, and
        # another BLAS gives other values there. So the histories are compared to 1 % down to 1e-6; below, the iteration count
        # and the solution are the check.
        big = h1 > 1e-6
        assert np.allclose(h2[big], h1[big], rtol=0.01, atol=0)
        if tol == 1e-12:
            assert np.linalg.norm(x2 - x1) < 1e-10 * np.linalg.norm(x1)


@needs_core
def test_displacement_patch_test_with_cpp_path():
    mesh = perturb_interior(box_mesh(2.0, 1.0, 1.5, 3, 3, 3), amplitude=0.25, seed=1)
    A = np.array([[1.0e-3, 2.0e-4, -3.0e-4], [5.0e-4, -2.0e-3, 1.0e-4], [-1.0e-4, 3.0e-4, 1.5e-3]])
    exact = mesh.nodes @ A.T
    K = core.assemble(mesh, isotropic_elasticity(210e3, 0.3), backend_="cpp")
    b = mesh.boundary_nodes()
    u, info = core.solve(K, np.zeros(mesh.n_dofs), node_dofs(b), exact[b].ravel(), tol=1e-14, backend_="cpp")
    assert info.converged
    assert np.allclose(u, exact.ravel(), rtol=0, atol=1e-12)


@needs_core
def test_csr_operator_spmv_float64_and_float32():
    mesh, f, fixed = clamped(6, 0.2)
    K_ff, _, _, _ = apply_dirichlet(core.assemble(mesh, D), f, fixed)
    x = np.random.default_rng(1).standard_normal(K_ff.shape[0])
    y = K_ff @ x
    assert np.abs(core.CsrOperator(K_ff) @ x - y).max() < 1e-12 * np.abs(y).max()
    y32 = core.CsrOperator(K_ff, dtype=np.float32) @ x
    assert y32.dtype == np.float32 and np.abs(y32 - y).max() < 1e-5 * np.abs(y).max()


def test_fallback_to_m1_without_extension(monkeypatch):
    mesh, f, fixed = clamped(4, 0.2)
    monkeypatch.setattr(core, "HAVE_CORE", False)
    assert core.backend("auto") == "numpy"
    with pytest.raises(RuntimeError):
        core.backend("cpp")
    K = core.assemble(mesh, D)
    K_ff, rhs, _, _ = apply_dirichlet(K, f, fixed)
    _, info = core.pcg(K_ff, rhs, tol=1e-8)
    _, ref = pcg(K_ff, rhs, tol=1e-8)
    assert info.method == "pcg" and info.iterations == ref.iterations
    assert np.array_equal((core.CsrOperator(K_ff) @ rhs), K_ff @ rhs)
