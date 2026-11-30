"""Krylov solvers with a general preconditioner (M5, M6) and pipelined CG (M3b/H6).

`cg`            preconditioned CG, M1's loop with M(r) in place of the Jacobi scaling. With
                M = 'jacobi' it is `gpufem.solver.pcg` operation for operation (same iterations).
                `flexible=True` uses the Polak-Ribiere beta (Notay 2000), robust to a preconditioner
                that changes slightly between calls (e.g. a float32 multigrid cycle).
`pipelined_cg`  Ghysels & Vanroose (2014), Alg. 4: one global reduction per iteration (three dot
                products fused), overlapped with the preconditioner and the operator, in exchange for
                extra vectors and a recurrence for the residual.

`A` is anything with `@` and `shape` (scipy CSR, `core.CsrOperator`, `MatrixFreeElasticity`);
`M` is None, 'jacobi' (from A.diagonal()) or a callable z = M(r).
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .solver import SolveInfo


@dataclass
class KrylovInfo(SolveInfo):
    vectors: int = 0                      # length-n work vectors the method keeps (x included)
    reductions_per_iteration: int = 0     # global synchronisation points per iteration
    true_residual: float = float("nan")   # ||b - A x|| / ||b|| at the end, recomputed


def _precond(A, M):
    if M is None or M == "none":
        return lambda r: r.copy()
    if isinstance(M, str):
        if M != "jacobi":
            raise ValueError(f"unknown preconditioner {M!r}")
        m_inv = 1.0 / np.asarray(A.diagonal(), dtype=float)
        return lambda r: m_inv * r
    return M


def _true_residual(A, b, x, b_norm):
    return float(np.linalg.norm(b - A @ x) / b_norm) if b_norm > 0 else 0.0


def cg(A, b, M="jacobi", tol: float = 1e-10, maxiter: int = None, x0=None, flexible: bool = False):
    """Preconditioned CG to ||r|| / ||b|| < tol (same stopping rule as M1)."""
    t0 = time.perf_counter()
    prec = _precond(A, M)
    n = b.shape[0]
    maxiter = 10 * n if maxiter is None else maxiter
    x = np.zeros(n) if x0 is None else np.array(x0, dtype=float)
    r = b - A @ x
    b_norm = np.linalg.norm(b)
    name = "fcg" if flexible else "pcg"
    vec, red = (6 if flexible else 5), 2

    def done(k, conv, hist):
        return x, KrylovInfo(name, conv, k, time.perf_counter() - t0, hist, vec, red,
                             _true_residual(A, b, x, b_norm))

    if b_norm == 0.0:
        x[:] = 0.0
        return done(0, True, [0.0])
    history = [np.linalg.norm(r) / b_norm]
    if history[0] < tol:
        return done(0, True, history)
    z = prec(r)
    p = z.copy()
    rz = r @ z
    for k in range(1, maxiter + 1):
        Ap = A @ p
        alpha = rz / (p @ Ap)
        x += alpha * p
        r -= alpha * Ap
        history.append(np.linalg.norm(r) / b_norm)
        if history[-1] < tol:
            return done(k, True, history)
        z_old = z
        z = prec(r)
        rz_new = r @ z
        beta = (rz_new - r @ z_old) / rz if flexible else rz_new / rz
        p = z + beta * p
        rz = rz_new
    return done(maxiter, False, history)


def pipelined_cg(A, b, M="jacobi", tol: float = 1e-10, maxiter: int = None, x0=None):
    """Pipelined preconditioned CG (Ghysels & Vanroose 2014, Algorithm 4).

    Per iteration: gamma = (r, u), delta = (w, u) and ||r||^2 form ONE reduction; while it is in
    flight (on a GPU or across MPI ranks) m = M w and n = A m are computed, which do not depend on
    it. Then all vectors are updated by recurrences: z = n + b z, q = m + b q, s = w + b s,
    p = u + b p, x += a p, r -= a s, u -= a q, w -= a z. Here, on one CPU, nothing overlaps; the
    point is that the arithmetic gives the CG iterates with one synchronisation instead of two.
    Vectors kept: x r u w m n z q s p = 10 (standard PCG: x r z p Ap = 5).

    The recurrences u = M r, w = A u, q = M w hold only if M is a fixed LINEAR operator. A float32
    multigrid cycle is linear only to ~1e-7, the drift accumulates, and the residual stalls (then
    gamma <= 0 or NaN: the solver stops with converged=False). Use `cg(..., flexible=True)` there.
    """
    t0 = time.perf_counter()
    prec = _precond(A, M)
    nrow = b.shape[0]
    maxiter = 10 * nrow if maxiter is None else maxiter
    x = np.zeros(nrow) if x0 is None else np.array(x0, dtype=float)
    b_norm = np.linalg.norm(b)

    def done(k, conv, hist):
        return x, KrylovInfo("pipelined-pcg", conv, k, time.perf_counter() - t0, hist, 10, 1,
                             _true_residual(A, b, x, b_norm))

    if b_norm == 0.0:
        x[:] = 0.0
        return done(0, True, [0.0])
    r = b - A @ x
    u = prec(r)
    w = A @ u
    z = q = s = p = None
    history = []
    gamma_old = alpha = None
    for i in range(maxiter + 1):
        # --- one fused global reduction ---
        gamma, delta, rr = r @ u, w @ u, r @ r
        history.append(np.sqrt(rr) / b_norm)
        if history[-1] < tol:
            return done(i, True, history)
        if not (np.isfinite(gamma) and np.isfinite(delta) and gamma > 0.0):
            history.pop()                   # breakdown: the recurrences lost u = M r (see docstring)
            return done(i, False, history)
        if i == maxiter:
            break
        # --- overlapped with the reduction on a parallel machine ---
        m = prec(w)
        nvec = A @ m
        if i == 0:
            beta, alpha = 0.0, gamma / delta
            z, q, s, p = nvec, m, w.copy(), u.copy()
        else:
            beta = gamma / gamma_old
            alpha = gamma / (delta - beta * gamma / alpha)
            z = nvec + beta * z
            q = m + beta * q
            s = w + beta * s
            p = u + beta * p
        x += alpha * p
        r = r - alpha * s
        u = u - alpha * q
        w = w - alpha * z
        gamma_old = gamma
    return done(maxiter, False, history)


# ------------------------------------------------------------------------------------------------
# Methods with fewer synchronisations (method comparison of the NVIDIA posting). They run on NumPy or CuPy
# arrays alike: the array module is taken from b, so the CPU run is the reference of the GPU run.
# ------------------------------------------------------------------------------------------------
def _xp(a):
    """numpy, or cupy when `a` is a cupy array (cupy is only imported then)."""
    if type(a).__module__.startswith("cupy"):
        import cupy
        return cupy
    return np


def _host(v) -> float:
    """A 0-d array (numpy or cupy) as a Python float; for cupy this is a device-to-host copy (a sync)."""
    return float(v.get()) if hasattr(v, "get") else float(v)


def _precond_xp(A, M, xp):
    if M is None or M == "none":
        return lambda r: r.copy()
    if isinstance(M, str):
        if M != "jacobi":
            raise ValueError(f"unknown preconditioner {M!r}")
        m_inv = 1.0 / xp.asarray(A.diagonal(), dtype=xp.float64)
        return lambda r: m_inv * r
    return M


def _apply(A, v, xp):
    return xp.asarray(A @ v, dtype=xp.float64)


def lanczos_bounds(A, M="jacobi", steps: int = 30, seed: int = 0, like=None):
    """Smallest and largest Ritz value of M A from `steps` PCG iterations on a random right-hand side
    (Lanczos tridiagonal from the CG coefficients). The largest Ritz value is below lambda_max, the smallest
    above lambda_min. `like` = an array of the module to use (default numpy)."""
    xp = np if like is None else _xp(like)
    prec = _precond_xp(A, M, xp)
    n = A.shape[0]
    b = xp.asarray(np.random.default_rng(seed).standard_normal(n))
    r = b.copy()
    z = prec(r)
    p = z.copy()
    rz = _host(r @ z)
    alphas, betas = [], []
    for _ in range(min(steps, n)):
        Ap = _apply(A, p, xp)
        pAp = _host(p @ Ap)
        if pAp <= 0:
            break
        alpha = rz / pAp
        r -= alpha * Ap
        z = prec(r)
        rz_new = _host(r @ z)
        beta = rz_new / rz
        alphas.append(alpha)
        betas.append(beta)
        p = z + beta * p
        rz = rz_new
        if rz_new <= 0:
            break
    k = len(alphas)
    T = np.zeros((k, k))
    for j in range(k):
        T[j, j] = 1.0 / alphas[j] + (betas[j - 1] / alphas[j - 1] if j > 0 else 0.0)
        if j + 1 < k:
            T[j, j + 1] = T[j + 1, j] = np.sqrt(betas[j]) / alphas[j]
    ev = np.linalg.eigvalsh(T)
    return float(ev.min()), float(ev.max())


def chebyshev(A, b, M="jacobi", bounds=None, tol: float = 1e-10, maxiter: int = None, check_every: int = 10,
              lanczos_steps: int = 30, lmax_safety: float = 1.05):
    """Preconditioned Chebyshev iteration (Saad 2003, Alg. 12.1; Gutknecht & Roellin 2002): no inner products.

    The eigenvalues of M A must lie below `lmax` (it diverges otherwise, so the Lanczos estimate is raised by
    `lmax_safety`); eigenvalues below `lmin` still converge, only slower, so the smallest Ritz value is used as is.
    The residual norm is checked every `check_every` iterations: that is the only global reduction.
    `bounds` = (lmin, lmax) of M A, else estimated with `lanczos_steps` PCG steps (setup, counted separately)."""
    xp = _xp(b)
    t0 = time.perf_counter()
    prec = _precond_xp(A, M, xp)
    if bounds is None:
        lo, hi = lanczos_bounds(A, M, steps=lanczos_steps, like=b)
        bounds = (lo, lmax_safety * hi)
    lmin, lmax = bounds
    n = b.shape[0]
    maxiter = 10 * n if maxiter is None else maxiter
    x = xp.zeros(n)
    b_norm = _host(xp.linalg.norm(b))

    def done(k, conv, hist):
        return x, KrylovInfo("chebyshev", conv, k, time.perf_counter() - t0, hist, 4, 0,
                             _true_residual_xp(A, b, x, b_norm, xp))

    if b_norm == 0.0:
        return done(0, True, [0.0])
    theta = 0.5 * (lmax + lmin)
    delta = 0.5 * (lmax - lmin)
    sigma = theta / delta
    rho = 1.0 / sigma
    r = b.copy()
    d = prec(r) / theta
    history = []
    for k in range(1, maxiter + 1):
        x += d
        r -= _apply(A, d, xp)
        if k % check_every == 0:
            history.append(_host(xp.linalg.norm(r)) / b_norm)
            if history[-1] < tol:
                return done(k, True, history)
            if not np.isfinite(history[-1]):
                return done(k, False, history)
        rho_new = 1.0 / (2.0 * sigma - rho)
        d = (rho_new * rho) * d + (2.0 * rho_new / delta) * prec(r)
        rho = rho_new
    return done(maxiter, False, history)


def _true_residual_xp(A, b, x, b_norm, xp):
    if b_norm == 0:
        return 0.0
    return _host(xp.linalg.norm(b - _apply(A, x, xp))) / b_norm


def sstep_cg(A, b, M="jacobi", s: int = 4, tol: float = 1e-10, maxiter: int = None, lmax=None,
             lanczos_steps: int = 10):
    """s-step preconditioned CG (Chronopoulos & Gear 1989; Chebyshev basis as in Hoemmen 2010, Carson 2015).

    One outer step does the work of s CG steps:
      1. basis V = [v_0 .. v_{s-1}] of the Krylov space of M A from z = M r, with W = A V (s operator and s
         preconditioner applications). Chebyshev polynomials of M A on [0, lmax] instead of powers (M A)^j z
         keep the columns from becoming parallel; lmax from `lanczos_steps` PCG steps (times 1.05).
      2. ONE block reduction: the Gram matrix [V; P]^T [W, r] (2s x (s+1)), P = previous block.
      3. small s x s algebra on the host: make V A-orthogonal to P (Y = G_P^-1 P^T A V; V' = V - P Y,
         W' = W - A P Y), G' = V'^T A V' = V^T W - C^T Y, step alpha = G'^-1 V'^T r.
      4. x += V' alpha, r -= W' alpha, and ||r|| for the stopping test (the second reduction).
    So 2 synchronisations per s steps against 3 per step in `cg`. In exact arithmetic the iterates are those of
    PCG after every s steps; in floating point the basis loses rank as s grows (G' no longer positive
    definite): then the method stops with converged = False. Reported iterations = s x outer steps."""
    xp = _xp(b)
    t0 = time.perf_counter()
    prec = _precond_xp(A, M, xp)
    n = b.shape[0]
    maxiter = 10 * n if maxiter is None else maxiter
    if lmax is None:
        lmax = 1.05 * lanczos_bounds(A, M, steps=lanczos_steps, like=b)[1]
    theta = 0.5 * lmax
    delta = 0.5 * lmax
    x = xp.zeros(n)
    r = b.copy()
    b_norm = _host(xp.linalg.norm(b))

    def done(k, conv, hist):
        return x, KrylovInfo(f"sstep-cg s={s}", conv, k, time.perf_counter() - t0, hist, 4 * s + 3, 2,
                             _true_residual_xp(A, b, x, b_norm, xp))

    if b_norm == 0.0:
        return done(0, True, [0.0])
    history = [1.0]
    P = None
    WP = None
    G_prev = None
    outer = 0
    while s * outer < maxiter:
        # 1. Chebyshev basis and its image under A
        V = xp.empty((s, n))
        W = xp.empty((s, n))
        V[0] = prec(r)
        for j in range(s):
            W[j] = _apply(A, V[j], xp)
            if j + 1 < s:
                u = prec(W[j])
                if j == 0:
                    V[1] = (u - theta * V[0]) / delta
                else:
                    V[j + 1] = (2.0 / delta) * (u - theta * V[j]) - V[j - 1]
        # 2. one block reduction
        if P is None:
            Y_rows = V
        else:
            Y_rows = xp.concatenate([V, P])
        Z_rows = xp.concatenate([W, r[None, :]])
        gram = Y_rows @ Z_rows.T
        gram = gram.get() if hasattr(gram, "get") else np.asarray(gram)
        VW = gram[:s, :s]
        Vr = gram[:s, s]
        # 3. small algebra on the host
        if P is None:
            G = 0.5 * (VW + VW.T)
            rhs = Vr
            Vn, Wn = V, W
        else:
            C = gram[s:, :s]                        # P^T A V
            Pr = gram[s:, s]
            Y = np.linalg.solve(G_prev, C)          # s x s
            G = VW - C.T @ Y
            G = 0.5 * (G + G.T)
            rhs = Vr - Y.T @ Pr
            Yd = xp.asarray(Y)
            Vn = V - Yd.T @ P
            Wn = W - Yd.T @ WP
        try:
            L = np.linalg.cholesky(G)
        except np.linalg.LinAlgError:
            return done(s * outer, False, history)  # basis lost rank: G' not positive definite
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, rhs))
        ad = xp.asarray(alpha)
        # 4. update and stopping test
        x += ad @ Vn
        r -= ad @ Wn
        P, WP, G_prev = Vn, Wn, G
        outer += 1
        history.append(_host(xp.linalg.norm(r)) / b_norm)
        if history[-1] < tol:
            return done(s * outer, True, history)
        if not np.isfinite(history[-1]):
            return done(s * outer, False, history)
    return done(s * outer, False, history)
