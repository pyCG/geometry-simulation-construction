"""M2: the C++ core (gpufem._core) behind a Python interface, with the M1 code as fallback.

The C++ extension is optional. Build it with CMake (see README); if it is not built, every
function here runs the M1 NumPy/SciPy reference instead and `HAVE_CORE` is False.

- `assemble(mesh, D)`        assembly straight into CSR (C++), else M1 `assemble_stiffness`
- `pcg(A, b, tol)`           C++ Jacobi-PCG (the M1 loop, op for op), else M1 `solver.pcg`
- `solve(K, f, fixed, ...)`  M1 `solve` with the C++ PCG
- `CsrOperator(A, dtype)`    CSR matrix whose `@` is the OpenMP SpMV (float64 or float32)

The M1 functions themselves stay unchanged: they are the reference this module is tested against.
"""
from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp

from . import solver as _m1
from .assembly import assemble_stiffness as _assemble_m1
from .element import gauss_points, shape_gradients_ref
from .mesh import HexMesh
from .solver import SolveInfo, apply_dirichlet

try:
    from . import _core
    HAVE_CORE = True
except ImportError:          # extension not built: fall back to M1
    _core = None
    HAVE_CORE = False

__all__ = ["HAVE_CORE", "backend", "num_threads", "set_num_threads", "element_stiffness", "assemble",
           "pcg", "solve", "CsrOperator"]


def backend(requested: str = "auto") -> str:
    """Resolve 'auto' | 'cpp' | 'numpy' to the backend that will run."""
    if requested == "auto":
        return "cpp" if HAVE_CORE else "numpy"
    if requested == "cpp" and not HAVE_CORE:
        raise RuntimeError("gpufem._core is not built: run the CMake build (see README)")
    if requested not in ("cpp", "numpy"):
        raise ValueError(f"unknown backend {requested!r}")
    return requested


def num_threads() -> int:
    return _core.get_num_threads() if HAVE_CORE else 1


def set_num_threads(n: int) -> None:
    if HAVE_CORE:
        _core.set_num_threads(int(n))


def _hex8_tables(order: int):
    xi, w = gauss_points(order)
    return np.ascontiguousarray(shape_gradients_ref(xi)), np.ascontiguousarray(w)


def element_stiffness(X: np.ndarray, D: np.ndarray, order: int = 2, backend_: str = "auto") -> np.ndarray:
    """Hex8 element matrices (ne, 24, 24); same quadrature and node order as M1."""
    if backend(backend_) == "numpy":
        from .element import element_stiffness as m1
        return m1(X, D, order)
    dN, w = _hex8_tables(order)
    return _core.element_stiffness(np.ascontiguousarray(X, dtype=float), np.ascontiguousarray(D, dtype=float), dN, w)


def assemble(mesh: HexMesh, D: np.ndarray, order: int = 2, backend_: str = "auto") -> sp.csr_matrix:
    """Global stiffness K (CSR). C++: element loop + scatter into a precomputed CSR pattern, OpenMP
    over element colours. NumPy: M1 COO -> CSR. Same sparsity pattern and values to rounding."""
    if backend(backend_) == "numpy":
        return _assemble_m1(mesh, D, order)
    dN, w = _hex8_tables(order)
    indptr, indices, data, _ = _core.assemble_csr(np.ascontiguousarray(mesh.nodes, dtype=float),
                                                  np.ascontiguousarray(mesh.elements, dtype=np.int64),
                                                  np.ascontiguousarray(D, dtype=float), dN, w)
    n = mesh.n_dofs
    if data.size < np.iinfo(np.int32).max:
        indptr = indptr.astype(np.int32)
    return sp.csr_matrix((data, indices, indptr), shape=(n, n))


def _csr_arrays(A):
    A = sp.csr_matrix(A)
    if not A.has_sorted_indices:
        A = A.sorted_indices()
    return (np.ascontiguousarray(A.indptr, dtype=np.int64), np.ascontiguousarray(A.indices, dtype=np.int32),
            A.data)


def pcg(A, b, tol: float = 1e-10, maxiter: int = None, backend_: str = "auto"):
    """Jacobi-PCG, x0 = 0. C++ reproduces M1 `solver.pcg` iteration for iteration."""
    if backend(backend_) == "numpy":
        return _m1.pcg(A, b, tol=tol, maxiter=maxiter)
    t0 = time.perf_counter()
    indptr, indices, data = _csr_arrays(A)
    x, its, conv, hist = _core.pcg_jacobi(indptr, indices, np.ascontiguousarray(data, dtype=float),
                                          np.ascontiguousarray(b, dtype=float), tol,
                                          -1 if maxiter is None else int(maxiter))
    return x, SolveInfo("pcg-cpp", bool(conv), int(its), time.perf_counter() - t0, list(hist))


def solve(K, f, fixed_dofs, fixed_values=0.0, tol: float = 1e-10, maxiter: int = None, backend_: str = "auto"):
    """M1 `solve(method='cg')` with the C++ PCG (falls back to M1 without the extension)."""
    K_ff, rhs, free, u = apply_dirichlet(K, f, fixed_dofs, fixed_values)
    u_f, info = pcg(K_ff, rhs, tol=tol, maxiter=maxiter, backend_=backend_)
    u[free] = u_f
    return u, info


class CsrOperator:
    """A CSR matrix whose `@` runs the OpenMP C++ SpMV (float64 or float32 values, int32 columns).

    Without the extension `@` is scipy's SpMV. Vectors are converted to the operator's dtype.
    """

    def __init__(self, A, dtype=np.float64, backend_: str = "auto"):
        A = sp.csr_matrix(A)
        self.dtype = np.dtype(dtype)
        self.backend = backend(backend_)
        self.shape = A.shape
        self.A = A.astype(self.dtype) if A.dtype != self.dtype else A
        if self.backend == "cpp":
            self._indptr, self._indices, data = _csr_arrays(self.A)
            self._data = np.ascontiguousarray(data, dtype=self.dtype)

    @property
    def nnz(self) -> int:
        return self.A.nnz

    @property
    def nbytes(self) -> int:
        return self.A.data.nbytes + self.A.indices.nbytes + self.A.indptr.nbytes

    def diagonal(self) -> np.ndarray:
        return self.A.diagonal()

    def __matmul__(self, x):
        if self.backend == "cpp":
            return _core.spmv(self._indptr, self._indices, self._data, np.ascontiguousarray(x, dtype=self.dtype))
        return self.A @ np.asarray(x, dtype=self.dtype)

    matvec = __matmul__
