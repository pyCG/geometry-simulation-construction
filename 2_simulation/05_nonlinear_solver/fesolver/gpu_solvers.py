"""The linear solve inside the device Newton loop (FE_DEVICE=gpu, fesolver/gpu_newton.py) by every solver family of the study of
24 Nov 2026: sparse direct, Krylov methods with and without synchronisation-avoiding forms, preconditioners from a kept direct factor
to multigrid, the assembled or the matrix-free operator, and two precisions.

Switches (environment, read once per run):

    FE_DEVICE_SOLVER     direct (default: the cuDSS refactorisation of gpu_newton, unchanged) | pcg | pipelined | sstep | gmres | dd
    FE_DEVICE_PREC       factor (a kept cuDSS factor of an earlier tangent) | amg (smoothed aggregation) | jacobi | chebyshev
                         (only for pcg, pipelined, sstep and gmres; dd has its own local solves, direct none)
    FE_DEVICE_OP         assembled (the reduced sparse matrix) | mf (matrix-free: K v element by element through the strains and the
                         point matrices D, the rovings and the fixed part by their small blocks)
    FE_DEVICE_PRECISION  fp64 | mixed (the factor or the preconditioner in single precision, the outer iteration in double;
                         direct + mixed = a single factor and refinement in double)
    FE_DEVICE_RTOL       relative residual of every linear solve (default 1e-8, so the Newton iterations match the direct solve)
    FE_DEVICE_MAXITER    iterations of one linear solve (default 500)
    FE_DEVICE_REFACTOR_ITS  a kept preconditioner is built again on the current tangent once a solve needs more iterations (40)
    FE_DEVICE_SSTEP      s of the s-step CG (4)
    FE_DEVICE_GMRES_RESTART  restart length of GMRES (50)
    FE_DEVICE_DD_PARTS   parts of the additive Schwarz preconditioner (16)
    FE_DEVICE_CHEB_DEGREE  degree of the Chebyshev preconditioner (4)
    FE_DEVICE_PIPE_RR    residual replacement of pipelined CG every this many iterations (10; 0 = never)

The same code runs with NumPy (the Mac tests: CHOLMOD stands in for cuDSS, pyamg's own cycle for the GPU V-cycle) and with CuPy on
the GPU. A linear solve that does not reach the tolerance, also after its preconditioner was built again on the current tangent, raises
LinearSolveFailed: the study records the run as failed at that step instead of letting the Newton loop go on with a wrong increment.

The algorithms are those of outputs/gpu/bakeoff.py (the method comparison on the exported tangents), written here once for both array
modules: PCG (Saad, Iterative Methods, Alg. 9.1), pipelined PCG (Ghysels and Vanroose 2014, Alg. 3), s-step CG (Chronopoulos and Gear
1989), restarted GMRES with right preconditioning (Saad and Schultz 1986), Chebyshev polynomial preconditioning on D^-1 A (Saad,
Alg. 12.1), smoothed aggregation (krylov.SAPrecond / gpu_linsolve.GpuSA) and two-level additive Schwarz (Smith, Bjorstad, Gropp 1996).
"""
from __future__ import annotations

import os
import time

import numpy as np
import scipy.sparse as sp

SOLVERS = ("direct", "pcg", "pipelined", "sstep", "gmres", "dd")
PRECS = ("factor", "amg", "jacobi", "chebyshev")
OPS = ("assembled", "mf")
PRECISIONS = ("fp64", "mixed")
KRYLOV = ("pcg", "pipelined", "sstep", "gmres")


class LinearSolveFailed(RuntimeError):
    """A linear solve of the Newton loop did not reach its tolerance."""


def settings():
    """The switches of this module as a dict (the defaults where a variable is not set)."""
    s = {}
    s["solver"] = os.environ.get("FE_DEVICE_SOLVER", "direct").strip().lower() or "direct"
    s["prec"] = os.environ.get("FE_DEVICE_PREC", "").strip().lower()
    s["op"] = os.environ.get("FE_DEVICE_OP", "assembled").strip().lower() or "assembled"
    s["precision"] = os.environ.get("FE_DEVICE_PRECISION", "fp64").strip().lower() or "fp64"
    s["rtol"] = float(os.environ.get("FE_DEVICE_RTOL", "1e-8"))
    s["maxiter"] = int(os.environ.get("FE_DEVICE_MAXITER", "500"))
    s["refactor_its"] = int(os.environ.get("FE_DEVICE_REFACTOR_ITS", "40"))
    s["s"] = int(os.environ.get("FE_DEVICE_SSTEP", "4"))
    s["restart"] = int(os.environ.get("FE_DEVICE_GMRES_RESTART", "50"))
    s["parts"] = int(os.environ.get("FE_DEVICE_DD_PARTS", "16"))
    s["cheb_degree"] = int(os.environ.get("FE_DEVICE_CHEB_DEGREE", "4"))
    if s["solver"] in KRYLOV and s["prec"] == "":
        s["prec"] = "factor"
    if s["solver"] in ("direct", "dd"):
        s["prec"] = "none"
    reason = not_applicable(s["solver"], s["prec"], s["op"], s["precision"])
    if reason is not None:
        raise ValueError(f"FE_DEVICE_SOLVER={s['solver']} FE_DEVICE_PREC={s['prec']} FE_DEVICE_OP={s['op']} "
                         f"FE_DEVICE_PRECISION={s['precision']}: not applicable: {reason}")
    return s


def not_applicable(solver, prec, op, precision):
    """None for a combination this module runs, else the reason why it does not exist (outputs/gpu/combos.py lists these rows)."""
    if solver not in SOLVERS:
        return f"unknown solver {solver!r}"
    if op not in OPS:
        return f"unknown operator {op!r}"
    if precision not in PRECISIONS:
        return f"unknown precision {precision!r}"
    if solver == "direct":
        if prec not in ("none", ""):
            return "a direct solve takes no preconditioner"
        if op == "mf":
            return "a direct solve factorises the assembled matrix; there is no matrix-free factorisation"
        return None
    if solver == "dd":
        if prec not in ("none", ""):
            return "additive Schwarz is itself the preconditioner (local cuDSS solves on the parts)"
        return None
    if prec not in PRECS:
        return f"unknown preconditioner {prec!r}"
    # factor and amg are built from an assembled tangent at their refresh points only, so they also precondition the
    # matrix-free operator (a hybrid: the iteration never multiplies with a stored matrix, the preconditioner is built rarely)
    return None


# --------------------------------------------------------------------------------------------- the array module
def array_module(gpu):
    """CuPy for the GPU path, NumPy otherwise."""
    if gpu:
        import cupy
        return cupy
    return np


def _to_host(xp, a):
    if xp is np:
        return np.asarray(a)
    return xp.asnumpy(a)


def _dot(xp, a, b):
    return float(xp.dot(a, b))


def _norm(xp, a):
    return float(xp.linalg.norm(a))


# --------------------------------------------------------------------------------------------- Krylov methods
def pcg(A, b, M, rtol, maxiter, xp, window=100):
    """Preconditioned CG from x = 0. Two reductions per iteration (r.z and p.Ap) and the norm of r.
    Returns (x, iterations, status, reductions); status ok | breakdown | stagnation | maxiter."""
    bn = _norm(xp, b)
    x = xp.zeros_like(b)
    if bn == 0.0:
        return x, 0, "ok", 0
    r = b.copy()
    z = M(r)
    p = z.copy()
    rz = _dot(xp, r, z)
    hist = []
    for k in range(1, maxiter + 1):
        Ap = A(p)
        pAp = _dot(xp, p, Ap)
        if not np.isfinite(pAp) or pAp <= 0.0:
            return x, k, "breakdown", 3 * k
        a = rz / pAp
        x += a * p
        r -= a * Ap
        rel = _norm(xp, r) / bn
        hist.append(rel)
        if rel <= rtol:
            return x, k, "ok", 3 * k
        if k > window and rel > 0.9 * hist[-window]:
            return x, k, "stagnation", 3 * k
        z = M(r)
        rz_new = _dot(xp, r, z)
        p = z + (rz_new / rz) * p
        rz = rz_new
    return x, maxiter, "maxiter", 3 * maxiter


def pipelined_pcg(A, b, M, rtol, maxiter, xp, replace=None):
    """Pipelined PCG (Ghysels and Vanroose 2014, Alg. 3): the three inner products of an iteration in one reduction, which a GPU
    overlaps with the preconditioner and the operator of the same iteration.

    Residual replacement every ``replace`` iterations (FE_DEVICE_PIPE_RR, default 10; 0 = never), as PETSc's KSPPIPECGRR (Cools,
    Yetkin, Agullo, Giraud, Vanroose 2018): r, u = M r and w = A u computed again from x, the search directions restarted. The
    recurrences of pipelined CG carry their rounding errors on. Elastic test block of tests/test_gpu_solvers.py (Mac, 24 Nov 2026):
    Jacobi converges with and without replacement (161-162 iterations, as PCG); a single-precision AMG V-cycle (not exactly linear in
    double) breaks the recurrences down at the single-precision level (error 4.6e-7): without replacement and with it every 10 or 25
    iterations, and converges only with replacement every 5 (10 iterations, error 2.4e-10; PCG 9). The default 10 keeps the cost low;
    pipelined + mixed AMG is recorded as it behaves."""
    if replace is None:
        replace = int(os.environ.get("FE_DEVICE_PIPE_RR", "10"))
    bn = _norm(xp, b)
    x = xp.zeros_like(b)
    if bn == 0.0:
        return x, 0, "ok", 0
    r = b.copy()
    u = M(r)
    w = A(u)
    z = q = s = p = None
    gamma_old = alpha_old = None
    restart = True
    for k in range(1, maxiter + 1):
        if replace > 0 and k > 1 and (k - 1) % replace == 0:
            # every auxiliary vector computed again from x and the direction p, the direction and the coefficients kept
            # (a restart of the directions would make it CG restarted every ``replace`` steps)
            r = b - A(x)
            u = M(r)
            w = A(u)
            s = A(p)
            q = M(s)
            z = A(q)
        gamma = _dot(xp, r, u)                     # these three form the one reduction of the iteration
        delta = _dot(xp, w, u)
        rr = _dot(xp, r, r)
        m = M(w)
        n = A(m)
        if np.sqrt(max(rr, 0.0)) / bn <= rtol:
            return x, k - 1, "ok", k
        if restart:
            if delta <= 0.0 or not np.isfinite(delta):
                return x, k, "breakdown", k
            beta = 0.0
            alpha = gamma / delta
            z = n.copy()
            q = m.copy()
            s = w.copy()
            p = u.copy()
            restart = False
        else:
            if gamma_old == 0.0 or not np.isfinite(gamma_old):
                return x, k, "breakdown", k
            beta = gamma / gamma_old
            den = delta - beta * gamma / alpha_old
            if den <= 0.0 or not np.isfinite(den):
                return x, k, "breakdown", k
            alpha = gamma / den
            z = n + beta * z
            q = m + beta * q
            s = w + beta * s
            p = u + beta * p
        x += alpha * p
        r -= alpha * s
        u -= alpha * q
        w -= alpha * z
        gamma_old = gamma
        alpha_old = alpha
    return x, maxiter, "maxiter", maxiter


def sstep_cg(A, b, M, rtol, maxiter, xp, s=4):
    """s-step PCG (Chronopoulos and Gear 1989): per outer step a basis of s directions [M r, M A M r, ...], each scaled to unit
    length, made A-conjugate to the previous block; the s coefficients from one block reduction. Counted as s iterations per
    outer step."""
    bn = _norm(xp, b)
    x = xp.zeros_like(b)
    if bn == 0.0:
        return x, 0, "ok", 0
    r = b.copy()
    P_old = AP_old = W_old = None
    n_red = 0
    outer_max = max(1, maxiter // s)
    for outer in range(1, outer_max + 1):
        V = []
        AV = []
        v = M(r)
        for j in range(s):
            v = v / _norm(xp, v)
            Av = A(v)
            V.append(v)
            AV.append(Av)
            v = M(Av)
        V = xp.stack(V, axis=1)
        AV = xp.stack(AV, axis=1)
        if P_old is not None:
            C = xp.linalg.solve(W_old, AP_old.T @ V)
            V = V - P_old @ C
            AV = AV - AP_old @ C
        W = V.T @ AV
        g = V.T @ r
        n_red += 1
        try:
            a = xp.linalg.solve(W, g)
        except Exception:
            return x, outer * s, "breakdown", n_red
        if not bool(xp.all(xp.isfinite(a))):
            return x, outer * s, "breakdown", n_red
        x += V @ a
        r -= AV @ a
        rel = _norm(xp, r) / bn
        if rel <= rtol:
            return x, outer * s, "ok", n_red
        P_old = V
        AP_old = AV
        W_old = W
    return x, outer_max * s, "maxiter", n_red


def gmres(A, b, M, rtol, maxiter, xp, restart=50):
    """Restarted GMRES with right preconditioning (Saad and Schultz 1986): modified Gram-Schmidt, Givens rotations on the small
    Hessenberg matrix (on the host). x = x0 + M V y."""
    bn = _norm(xp, b)
    x = xp.zeros_like(b)
    if bn == 0.0:
        return x, 0, "ok", 0
    its = 0
    n_red = 0
    rel = 1.0
    while its < maxiter:
        r = b - A(x)
        beta = _norm(xp, r)
        rel = beta / bn
        if rel <= rtol:
            return x, its, "ok", n_red
        m = min(restart, maxiter - its)
        V = [r / beta]
        Z = []
        H = np.zeros((m + 1, m))
        g = np.zeros(m + 1)
        g[0] = beta
        cs = np.zeros(m)
        sn = np.zeros(m)
        j_end = 0
        for j in range(m):
            z = M(V[j])
            Z.append(z)
            w = A(z)
            for i in range(j + 1):
                H[i, j] = _dot(xp, w, V[i])
                w = w - H[i, j] * V[i]
            H[j + 1, j] = _norm(xp, w)
            h_next = H[j + 1, j]                       # |w| before the rotations: the length of the next basis vector
            n_red += j + 2
            for i in range(j):                     # the earlier rotations on the new column
                t = cs[i] * H[i, j] + sn[i] * H[i + 1, j]
                H[i + 1, j] = -sn[i] * H[i, j] + cs[i] * H[i + 1, j]
                H[i, j] = t
            den = np.hypot(H[j, j], H[j + 1, j])
            if den == 0.0:
                return x, its, "breakdown", n_red
            cs[j] = H[j, j] / den
            sn[j] = H[j + 1, j] / den
            H[j, j] = den
            H[j + 1, j] = 0.0
            g[j + 1] = -sn[j] * g[j]
            g[j] = cs[j] * g[j]
            its += 1
            j_end = j + 1
            rel = abs(g[j + 1]) / bn
            if rel <= rtol or its >= maxiter:
                break
            if h_next == 0.0:                           # the Krylov space is invariant: the solution is in it
                break
            V.append(w / h_next)
        y = np.zeros(j_end)
        for i in range(j_end - 1, -1, -1):          # back substitution on the triangle
            y[i] = (g[i] - H[i, i + 1:j_end] @ y[i + 1:j_end]) / H[i, i]
        for i in range(j_end):
            x += float(y[i]) * Z[i]
        if rel <= rtol:
            return x, its, "ok", n_red
    return x, its, "maxiter", n_red


# --------------------------------------------------------------------------------------------- preconditioners
class FactorPrec:
    """A direct factor of one tangent A0 as preconditioner of later tangents: cuDSS on the GPU (gpu_linsolve.Cudss), CHOLMOD on the
    host; in single precision for FE_DEVICE_PRECISION=mixed (on the host the matrix is rounded to single and back, so the factor
    carries the rounding of a single-precision factor)."""

    def __init__(self, A_host, xp, single):
        t0 = time.time()
        self.xp = xp
        self.single = single
        if xp is np:
            import sksparse.cholmod as ch
            Ah = A_host.astype(np.float32).astype(np.float64) if single else A_host
            self.f = ch.cho_factor(sp.csc_matrix(Ah), supernodal_mode="supernodal", order="metis")
            self.c = None
        else:
            from . import gpu_linsolve as gls
            self.c = gls.Cudss("fp32" if single else "fp64")
            self.c.factor(gls.lower_csr(A_host), A_host)
            self.f = None
        self.seconds = time.time() - t0

    def __call__(self, r):
        if self.c is None:
            return np.asarray(self.f.solve(r)).ravel()
        x = self.c._solve_gpu(r)
        if x.dtype != r.dtype:
            x = x.astype(r.dtype)
        return x.reshape(r.shape)

    def free(self):
        if self.c is not None:
            self.c.free()


class AMGPrec:
    """One V-cycle of smoothed aggregation with the rigid-body modes as near-null space (krylov.SAPrecond on the host, its hierarchy
    copied to the GPU by gpu_linsolve.GpuSA); in single precision for mixed."""

    def __init__(self, A_host, near, body, xp, single):
        from . import krylov as kry
        t0 = time.time()
        self.xp = xp
        self.sa = kry.SAPrecond(sp.csr_matrix(A_host), near, body, prec="fp32" if single else "fp64")
        self.g = None
        if xp is not np:
            from . import gpu_linsolve as gls
            self.g = gls.GpuSA(self.sa.ml, dtype=np.float32 if single else np.float64)
        self.seconds = time.time() - t0
        self.levels = self.sa.levels

    def __call__(self, r):
        if self.g is None:
            return self.sa(r)
        return self.g(r)

    def free(self):
        pass


class JacobiPrec:
    """The inverse of the diagonal."""

    def __init__(self, diag, xp, single):
        t0 = time.time()
        d = xp.asarray(diag)
        inv = xp.where(d != 0.0, 1.0 / d, 0.0)
        if single:
            inv = inv.astype(np.float32).astype(np.float64)
        self.inv = inv
        self.seconds = time.time() - t0

    def __call__(self, r):
        return self.inv * r

    def free(self):
        pass


def lanczos_lmax(A, inv, xp, k=10):
    """The largest eigenvalue of D^-1 A from k steps of Jacobi-preconditioned CG on a random right-hand side: the largest
    eigenvalue of the Lanczos tridiagonal of the CG coefficients (Saad, Iterative Methods, Sec. 6.7.3). It approaches the true
    value from below."""
    n = len(inv)
    b = xp.asarray(np.random.default_rng(1).random(n))
    x = xp.zeros_like(b)
    r = b.copy()
    z = inv * r
    p = z.copy()
    rz = _dot(xp, r, z)
    alphas = []
    betas = []
    for _ in range(k):
        Ap = A(p)
        a = rz / _dot(xp, p, Ap)
        x += a * p
        r -= a * Ap
        z = inv * r
        rz_new = _dot(xp, r, z)
        bt = rz_new / rz
        alphas.append(a)
        betas.append(bt)
        p = z + bt * p
        rz = rz_new
    T = np.zeros((k, k))
    for i in range(k):
        T[i, i] = 1.0 / alphas[i]
        if i > 0:
            T[i, i] += betas[i - 1] / alphas[i - 1]
        if i < k - 1:
            T[i, i + 1] = np.sqrt(betas[i]) / alphas[i]
            T[i + 1, i] = T[i, i + 1]
    return float(np.linalg.eigvalsh(T)[-1])


class ChebyshevPrec:
    """A Chebyshev polynomial of degree k in D^-1 A (no inner products: only the operator and the diagonal) on [lmax / 30, 1.1 lmax],
    lmax of D^-1 A from 10 Lanczos steps. The polynomial approximates the inverse on the upper part of the spectrum, where Jacobi
    leaves most of the error, like a smoother (Adams, Brezina, Hu, Tuminaro 2003); 1.1 covers the Lanczos estimate, which lies
    below the true lmax (above it the polynomial would no longer be positive)."""

    def __init__(self, A, diag, xp, single, degree=4, n=None):
        t0 = time.time()
        self.A = A
        self.xp = xp
        self.k = degree
        d = xp.asarray(diag)
        inv = xp.where(d != 0.0, 1.0 / d, 0.0)
        if single:
            inv = inv.astype(np.float32).astype(np.float64)
        self.inv = inv
        lam = lanczos_lmax(A, inv, xp, 10)
        self.lo = lam / 30.0
        self.hi = 1.1 * lam
        self.seconds = time.time() - t0

    def __call__(self, b):
        theta = 0.5 * (self.hi + self.lo)
        delta = 0.5 * (self.hi - self.lo)
        sigma = theta / delta
        rho = 1.0 / sigma
        x = self.xp.zeros_like(b)
        r = self.inv * b
        d = r / theta
        for _ in range(self.k):
            x = x + d
            r = r - self.inv * self.A(d)
            rho_new = 1.0 / (2.0 * sigma - rho)
            d = rho_new * rho * d + (2.0 * rho_new / delta) * r
            rho = rho_new
        return x

    def free(self):
        pass


def graph_parts(S, k):
    """k parts of the graph of S: METIS (pymetis) where it is installed (the CLAIX and Engaging environments), else the reverse
    Cuthill-McKee order cut into k equal pieces (the Mac venv has no pymetis; the parts are worse, the method the same)."""
    try:
        import pymetis
    except ImportError:
        from scipy.sparse.csgraph import reverse_cuthill_mckee
        order = reverse_cuthill_mckee(sp.csr_matrix(S), symmetric_mode=True)
        mem = np.empty(S.shape[0], dtype=np.int64)
        cuts = np.linspace(0, S.shape[0], k + 1).astype(np.int64)
        for i in range(k):
            mem[order[cuts[i]:cuts[i + 1]]] = i
        return mem
    _, mem = pymetis.part_graph(k, xadj=S.indptr, adjncy=S.indices)
    return np.asarray(mem, dtype=np.int64)


class SchwarzPrec:
    """Two-level additive Schwarz: overlapping parts (METIS on the graph of A within each body, one layer of neighbours), a direct
    solve per part (cuDSS on the GPU, CHOLMOD on the host; single precision for mixed), and a coarse space of the six rigid-body
    modes restricted to every (non-overlapping) part, solved by a dense Cholesky factor (Nicolaides 1987 for scalar problems; with
    rigid-body modes per part as in FETI/BDD coarse spaces). M r = sum_i R_i^T A_i^-1 R_i r + Z A_c^-1 Z^T r, A_c = Z^T A Z."""

    def __init__(self, A_host, near, body, xp, single, parts=16):
        t0 = time.time()
        self.xp = xp
        A_host = sp.csr_matrix(A_host)
        n = A_host.shape[0]
        part = np.zeros(n, dtype=np.int64)
        groups = [0] if body is None else sorted(set(np.asarray(body).tolist()))
        nxt = 0
        for bd in groups:
            rows = np.arange(n) if body is None else np.flatnonzero(np.asarray(body) == bd)
            k = max(1, int(round(parts * len(rows) / n)))
            if k == 1 or len(rows) < 1000:
                part[rows] = nxt
                nxt += 1
                continue
            S = A_host[rows][:, rows].tocsr()
            S.setdiag(0)
            S.eliminate_zeros()
            part[rows] = nxt + graph_parts(S, k)
            nxt += k
        G = (A_host != 0).astype(np.int8).tocsr()
        self.idx = []
        self.local = []
        for i in range(nxt):
            sel = part == i
            sel = sel | (G @ sel.astype(np.int8) > 0)              # one layer of overlap
            idx = np.flatnonzero(sel)
            Ai = A_host[idx][:, idx].tocsr()
            self.idx.append(xp.asarray(idx))
            self.local.append(FactorPrec(Ai, xp, single))
        self.parts = nxt
        # the coarse space: the rigid-body modes of every part, each column scaled to unit length
        rows = []
        cols = []
        vals = []
        near = np.asarray(near, float)
        c = 0
        for i in range(nxt):
            own = np.flatnonzero(part == i)
            for j in range(near.shape[1]):
                v = near[own, j]
                nv = np.linalg.norm(v)
                if nv < 1e-12:
                    continue
                rows.append(own)
                cols.append(np.full(len(own), c))
                vals.append(v / nv)
                c += 1
        Z = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, c))
        Ac = (Z.T @ A_host @ Z).toarray()
        Ac = 0.5 * (Ac + Ac.T)
        Lc = np.linalg.cholesky(Ac)
        if single:
            Lc = Lc.astype(np.float32).astype(np.float64)
        if xp is np:
            self.Z = Z
            self.ZT = Z.T.tocsr()
        else:
            from . import gpu_linsolve as gls
            self.Z = gls._csr_gpu(Z)
            self.ZT = gls._csr_gpu(Z.T.tocsr())
        self.Lc = xp.asarray(Lc)
        self.n_coarse = c
        self.seconds = time.time() - t0

    def _coarse(self, g):
        xp = self.xp
        if xp is np:
            import scipy.linalg as sla
            y = sla.solve_triangular(self.Lc, g, lower=True)
            return sla.solve_triangular(self.Lc.T, y, lower=False)
        from cupyx.scipy.linalg import solve_triangular
        y = solve_triangular(self.Lc, g, lower=True)
        return solve_triangular(self.Lc.T, y, lower=False)

    def __call__(self, r):
        z = self.xp.zeros_like(r)
        for idx, f in zip(self.idx, self.local):
            z[idx] += f(r[idx])
        z += self.Z @ self._coarse(self.ZT @ r)
        return z

    def free(self):
        for f in self.local:
            f.free()


# --------------------------------------------------------------------------------------------- the solver of a run
class DeviceSolvers:
    """The linear solves of one run. ``factor(A, diag, apply_mf)`` takes the reduced tangent (CSR, both triangles, the array module
    of the run; for mf only its diagonal and the matrix-free product are used in the iteration, the CSR is kept for the
    preconditioners that are built from it) and returns a handle whose ``solve(b)`` (host vector) returns the host solution.

    ``near``/``body``: the rigid-body modes and the body of every retained dof (krylov.rigid_modes, krylov.bodies), for AMG and the
    coarse level of the Schwarz preconditioner."""

    def __init__(self, cfg, xp, near=None, body=None, log=print):
        self.cfg = cfg
        self.xp = xp
        self.near = near
        self.body = body
        self.log = log
        self.prec = None                         # the kept preconditioner
        self.prec_age = 0                        # tangents since it was built
        self.stats = dict(solver=cfg["solver"], prec=cfg["prec"], op=cfg["op"], precision=cfg["precision"], solves=0,
                          iterations=0, its_max=0, reductions=0, builds=0, t_build=0.0, t_solve=0.0, tangents=0, failures=0,
                          refine_steps=0, statuses={})
        self.history = []                        # (tangent, solve, iterations, status) of every solve

    def _single(self):
        return self.cfg["precision"] == "mixed"

    def _build(self, A_host, A_op, diag):
        if self.prec is not None:
            self.prec.free()
        t0 = time.time()
        kind = self.cfg["prec"]
        single = self._single()
        if self.cfg["solver"] == "dd":
            self.prec = SchwarzPrec(A_host(), self.near, self.body, self.xp, single, self.cfg["parts"])
        elif self.cfg["solver"] == "direct" or kind == "factor":
            self.prec = FactorPrec(A_host(), self.xp, single)
        elif kind == "amg":
            self.prec = AMGPrec(A_host(), self.near, self.body, self.xp, single)
        elif kind == "jacobi":
            self.prec = JacobiPrec(diag, self.xp, single)
        elif kind == "chebyshev":
            self.prec = ChebyshevPrec(A_op, diag, self.xp, single, self.cfg["cheb_degree"])
        else:
            raise ValueError(kind)
        self.prec_age = 0
        self.stats["builds"] += 1
        self.stats["t_build"] += time.time() - t0

    def handle(self, A_host, A_op, diag):
        """A_host(): the tangent as a host CSR (called only when a preconditioner is built from it); A_op(v): the operator of the
        iteration (CSR product or matrix-free) in the array module of the run; diag: its diagonal (array module)."""
        self.stats["tangents"] += 1
        self.prec_age += 1
        kind = self.cfg["prec"]
        if kind in ("jacobi", "chebyshev"):       # cheap: built on every tangent
            self._build(A_host, A_op, diag)
        if self.cfg["solver"] == "direct":        # direct + mixed: a single factor of every tangent, as cuDSS fp32 (no stale factor)
            if self.prec is not None:
                self.prec.free()
            self.prec = None
        return _Handle(self, A_host, A_op, diag, self.stats["tangents"])

    def write_stats(self):
        """FE_DEVICE_SOLVER_STATS: the counts and the history of every solve, as JSON."""
        out = os.environ.get("FE_DEVICE_SOLVER_STATS")
        if not out:
            return
        import json
        with open(out, "w") as fh:
            json.dump(dict(stats=self.summary(), history=self.history), fh)

    def summary(self):
        s = dict(self.stats)
        s["t_build"] = round(s["t_build"], 3)
        s["t_solve"] = round(s["t_solve"], 3)
        return s


class _Handle:
    def __init__(self, owner, A_host, A_op, diag, tangent):
        self.o = owner
        self.A_host = A_host
        self.A_op = A_op
        self.diag = diag
        self.tangent = tangent

    def _iterate(self, b, maxiter=None):
        o = self.o
        cfg = o.cfg
        xp = o.xp
        M = o.prec
        if maxiter is None:
            maxiter = cfg["maxiter"]
        if cfg["solver"] == "direct":                  # direct + mixed: the single factor and refinement in double
            x = xp.zeros_like(b)
            bn = _norm(xp, b)
            for k in range(1, 31):
                r = b - self.A_op(x)
                if bn == 0.0 or _norm(xp, r) / bn <= cfg["rtol"]:
                    return x, k - 1, "ok", k
                x = x + M(r)
            return x, 30, "maxiter", 30
        if cfg["solver"] in ("pcg", "dd"):
            return pcg(self.A_op, b, M, cfg["rtol"], maxiter, xp)
        if cfg["solver"] == "pipelined":
            return pipelined_pcg(self.A_op, b, M, cfg["rtol"], maxiter, xp)
        if cfg["solver"] == "sstep":
            return sstep_cg(self.A_op, b, M, cfg["rtol"], maxiter, xp, cfg["s"])
        if cfg["solver"] == "gmres":
            return gmres(self.A_op, b, M, cfg["rtol"], maxiter, xp, cfg["restart"])
        raise ValueError(cfg["solver"])

    def solve(self, b_host):
        o = self.o
        xp = o.xp
        t0 = time.time()
        if o.prec is None:
            o._build(self.A_host, self.A_op, self.diag)
        b = xp.asarray(np.ascontiguousarray(b_host, dtype=float))
        stale = o.prec_age > 0 and o.cfg["prec"] in ("factor", "amg", "none")
        # a stale preconditioner gets 2 x the refactor limit before it is built again on this tangent (Mac, 24 Nov 2026: with the
        # full limit of 500 a stale factor ran to 500 iterations and was rebuilt only then)
        first_max = min(o.cfg["maxiter"], 2 * o.cfg["refactor_its"]) if stale else o.cfg["maxiter"]
        x, its, status, red = self._iterate(b, first_max)
        rebuilt = False
        too_many = its > o.cfg["refactor_its"] and o.prec_age > 0
        if status != "ok" or too_many:
            # the kept preconditioner is stale: built again on this tangent, and this solve repeated once
            o._build(self.A_host, self.A_op, self.diag)
            rebuilt = True
            if status != "ok":
                x, its2, status, red2 = self._iterate(b)
                its += its2
                red += red2
        o.stats["solves"] += 1
        o.stats["iterations"] += int(its)
        o.stats["its_max"] = max(o.stats["its_max"], int(its))
        o.stats["reductions"] += int(red)
        o.stats["statuses"][status] = o.stats["statuses"].get(status, 0) + 1
        o.history.append((self.tangent, o.stats["solves"], int(its), status, rebuilt))
        o.stats["t_solve"] += time.time() - t0
        if status != "ok":
            o.stats["failures"] += 1
            o.write_stats()                          # the history up to the failure (the run ends here, its summary is not reached)
            raise LinearSolveFailed(f"{o.cfg['solver']}/{o.cfg['prec']}/{o.cfg['op']}/{o.cfg['precision']}: {status} after {its} "
                                    f"iterations (tangent {self.tangent}, solve {o.stats['solves']}, rtol {o.cfg['rtol']:g})")
        return _to_host(xp, x)


# --------------------------------------------------------------------------------------------- the reduced matrix on the device
class ReducedPattern:
    """The full symmetric CSR of the reduced tangent from the values of its upper triangle (fe_struct: CSC of the upper triangle
    = CSR of the lower one, pattern op.indptr / op.indices): one gather per tangent, full.data = vals[gather], made once."""

    def __init__(self, indptr, indices, n, xp, perm=None):
        """``perm``: the order of the factorisation (fe_struct.Structure.perm; row k of the reduced matrix is retained dof perm[k]).
        The matrix comes out in the natural order of the retained dofs, the order of the right-hand sides, of the matrix-free
        product and of the rigid-body modes (the GPU path has the natural order already: cuDSS orders by itself)."""
        self.xp = xp
        self.n = n
        m = len(indices)
        L = sp.csr_matrix((np.arange(1, m + 1, dtype=np.float64), np.asarray(indices), np.asarray(indptr)), shape=(n, n))
        Dg = sp.diags(L.diagonal())
        F = (L + L.T - Dg).tocsr()
        if perm is not None and not np.array_equal(np.asarray(perm), np.arange(n)):
            iperm = np.empty(n, dtype=np.int64)
            iperm[np.asarray(perm)] = np.arange(n)
            F = F[iperm][:, iperm].tocsr()          # natural row i = factorisation row iperm[i]; the stored indices move with it
        F.sort_indices()
        self.gather_host = (F.data.astype(np.int64) - 1)
        self.indptr_host = F.indptr.astype(np.int64)
        self.indices_host = F.indices.astype(np.int64)
        diag_pos = np.empty(n, dtype=np.int64)
        for i in range(n):                          # the position of the diagonal entry of every row
            row = F.indices[F.indptr[i]:F.indptr[i + 1]]
            diag_pos[i] = F.indptr[i] + int(np.searchsorted(row, i))
        self.diag_pos_host = diag_pos
        self.gather = xp.asarray(self.gather_host)
        self.diag_pos = xp.asarray(diag_pos)
        if xp is np:
            self._csr = lambda data: sp.csr_matrix((data, self.indices_host, self.indptr_host), shape=(n, n))
        else:
            import cupyx.scipy.sparse as csp
            ip = xp.asarray(F.indptr.astype(np.int32))
            ix = xp.asarray(F.indices.astype(np.int32))
            self._csr = lambda data: csp.csr_matrix((data, ix, ip), shape=(n, n))

    def matrix(self, vals):
        """(the full CSR in the array module, its diagonal) from the upper-triangle values (array module)."""
        data = self.xp.asarray(vals)[self.gather]
        return self._csr(data), data[self.diag_pos]

    def host(self, A):
        if self.xp is np:
            return sp.csr_matrix(A)
        return A.get()
