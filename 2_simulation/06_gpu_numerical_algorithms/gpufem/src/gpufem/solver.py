"""Dirichlet conditions and linear solvers.

`pcg` is written out explicitly, loop by loop, on purpose: it is the reference that the
C++ (M2) and CUDA (M3) versions must reproduce iteration for iteration.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


@dataclass
class SolveInfo:
    method: str
    converged: bool
    iterations: int
    time_s: float
    residual_history: list = field(default_factory=list)   # relative residuals ||r|| / ||b||


def apply_dirichlet(K: sp.csr_matrix, f: np.ndarray, fixed_dofs, fixed_values=0.0):
    """Eliminate prescribed DOFs: returns K_ff, rhs = f_f - K_fc u_c, free dof ids, u with u_c set."""
    n = K.shape[0]
    fixed_dofs = np.asarray(fixed_dofs, dtype=np.int64)
    fixed_values = np.broadcast_to(np.asarray(fixed_values, dtype=float), fixed_dofs.shape)
    u = np.zeros(n)
    u[fixed_dofs] = fixed_values
    if not np.allclose(u[fixed_dofs], fixed_values):
        raise ValueError("a DOF is prescribed twice with different values")
    is_fixed = np.zeros(n, dtype=bool)
    is_fixed[fixed_dofs] = True
    free = np.flatnonzero(~is_fixed)
    K_f = K[free]
    rhs = f[free] - K_f @ u
    return K_f[:, free].tocsr(), rhs, free, u


def pcg(A, b, tol: float = 1e-10, maxiter: int = None, x0=None, preconditioner: str = "jacobi"):
    """Preconditioned conjugate gradient for SPD A, stopping at ||r|| / ||b|| < tol.

    Work per iteration: 1 SpMV (A @ p), 2 dot products + 1 norm, 3 vector updates.
    On a GPU the SpMV is bandwidth-bound and every dot product is a global synchronization;
    keep that in mind when reading this loop.
    """
    t0 = time.perf_counter()
    n = b.shape[0]
    maxiter = 10 * n if maxiter is None else maxiter
    if preconditioner == "jacobi":
        m_inv = 1.0 / A.diagonal()
    elif preconditioner in (None, "none"):
        m_inv = np.ones(n)
    else:
        raise ValueError(f"unknown preconditioner {preconditioner!r}")

    x = np.zeros(n) if x0 is None else np.array(x0, dtype=float)
    r = b - A @ x
    b_norm = np.linalg.norm(b)
    if b_norm == 0.0:
        return np.zeros(n), SolveInfo("pcg", True, 0, time.perf_counter() - t0, [0.0])

    history = [np.linalg.norm(r) / b_norm]
    if history[0] < tol:
        return x, SolveInfo("pcg", True, 0, time.perf_counter() - t0, history)

    z = m_inv * r
    p = z.copy()
    rz = r @ z
    for k in range(1, maxiter + 1):
        Ap = A @ p
        alpha = rz / (p @ Ap)
        x += alpha * p
        r -= alpha * Ap
        history.append(np.linalg.norm(r) / b_norm)
        if history[-1] < tol:
            return x, SolveInfo("pcg", True, k, time.perf_counter() - t0, history)
        z = m_inv * r
        rz_new = r @ z
        p = z + (rz_new / rz) * p
        rz = rz_new
    return x, SolveInfo("pcg", False, maxiter, time.perf_counter() - t0, history)


def solve(K, f, fixed_dofs, fixed_values=0.0, method: str = "cg", tol: float = 1e-10, maxiter: int = None):
    """Solve K u = f with prescribed DOFs. method: 'cg' (own Jacobi-PCG) or 'direct' (SuperLU)."""
    K_ff, rhs, free, u = apply_dirichlet(K, f, fixed_dofs, fixed_values)
    if method == "cg":
        u_f, info = pcg(K_ff, rhs, tol=tol, maxiter=maxiter)
    elif method == "direct":
        t0 = time.perf_counter()
        u_f = spla.spsolve(K_ff.tocsc(), rhs)
        info = SolveInfo("direct", True, 1, time.perf_counter() - t0)
    else:
        raise ValueError(f"unknown method {method!r}")
    u[free] = u_f
    return u, info
