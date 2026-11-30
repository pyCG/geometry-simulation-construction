"""Linear solves on an NVIDIA GPU (plan 15_GPU_FEM, items G1 to G3), for nonlinear.solve and the benchmarks of outputs/gpu.

FE_LINSOLVE=cudss (nonlinear.solve, the compiled structure of fe_struct): every tangent is factorised by cuDSS on the GPU
(NVIDIA's sparse direct solver, called through nvmath-python) instead of CHOLMOD on the CPU. The tangents of a run share one
sparsity pattern, so the analysis (reordering and symbolic factorisation) is done once and every later tangent is only
factorised again with its new values. The matrix handed to cuDSS is the lower triangle of the reduced matrix, which is what
fe_struct keeps anyway (its upper triangle in CSC is the lower triangle in CSR), marked symmetric positive definite.

FE_LINSOLVE_PREC=fp32 together with cudss (item G3): the factor in single precision, the solution by iterative refinement in
double precision: x = 0, then r = b - A x (A in double, on the GPU), x += solve32(r), until |r| <= REFINE_TOL |b|. Refinement
converges only while kappa(A) times the single-precision unit roundoff stays below one; a solve whose residual stops falling by
half per step is redone with a double factor of the same tangent (counted as fp64_fallbacks in the statistics).

GpuSA (benchmarks, item G2 without AmgX): the smoothed-aggregation hierarchy of krylov.SAPrecond (built by pyamg on the CPU,
aggregates kept per body) copied to the GPU, with a Chebyshev smoother (Jacobi-scaled, degree 2) in place of Gauss-Seidel,
which is sequential, and a dense Cholesky factor on the coarsest level. pcg() runs conjugate gradients on the GPU with it.

The default (FE_LINSOLVE=direct, CHOLMOD) is untouched; this module is imported only when a GPU path is asked for.
Results: outputs/gpu/README.md."""
from __future__ import annotations

import os
import time

import numpy as np
import scipy.sparse as sp

REFINE_TOL = 1e-12          # FE_LINSOLVE_PREC=fp32: the relative residual the refinement stops at
REFINE_MAX = 20             # and the most refinement steps


def _cp():
    import cupy
    return cupy


def _csr_gpu(A, dtype=np.float64):
    """A scipy CSR (or CSC/BSR) matrix as a CuPy CSR matrix of the given type."""
    import cupyx.scipy.sparse as csp
    A = sp.csr_matrix(A)
    A.sort_indices()
    return csp.csr_matrix(A.astype(dtype))


def lower_csr(A):
    """The lower triangle of the symmetric A (with the diagonal) as CSR."""
    L = sp.tril(sp.csr_matrix(A), format="csr")
    L.sort_indices()
    return L


# --------------------------------------------------------------------------------------------- G1: cuDSS
def _mt_layer():
    """The OpenMP threading layer of cuDSS (its analysis on the CPU runs on several threads with it), from the pip wheel
    nvidia-cudss-cu12, or FE_CUDSS_MTLIB; None when there is none."""
    p = os.environ.get("FE_CUDSS_MTLIB")
    if p:
        return p
    try:
        import nvidia
        from pathlib import Path
        for base in nvidia.__path__:
            for f in sorted(Path(base).glob("*/lib/libcudss_mtlayer_gomp.so*")):
                return str(f)
    except Exception:
        pass
    return None

class Cudss:
    """cuDSS factorisation of one symmetric positive definite matrix pattern, given by its lower triangle L (CSR).

    ``factor(L)`` puts new values of the same pattern on the GPU and factorises them (the analysis only at the first call);
    ``solve(b)`` gives x for one right-hand side on the CPU. ``prec="fp32"``: factor in single precision, solution refined in
    double. ``times`` holds the seconds of the phases of the last call."""

    def __init__(self, prec="fp64"):
        self.prec = prec
        self.solver = None
        self.n = 0
        self.A64 = None            # the full matrix in double on the GPU (the residual of the refinement), fp32 only
        self.times = {}
        self.refine_steps = 0
        self.analyses = 0          # plans made (one per pattern)
        self.refined, self.refine_relres = True, 0.0

    def _options(self):
        from nvmath.sparse.advanced import DirectSolverMatrixType, DirectSolverMatrixViewType, DirectSolverOptions
        return DirectSolverOptions(sparse_system_type=DirectSolverMatrixType.SPD, sparse_system_view=DirectSolverMatrixViewType.LOWER,
                                   multithreading_lib=_mt_layer())

    def factor(self, L, full=None):
        """L: the lower triangle (CSR) of the matrix; full: the whole matrix (CSR), needed for the refinement of fp32.

        The first call puts the matrix on the GPU and analyses it (plan). A later call with the same pattern writes the new values
        into the same GPU buffer and factorises again (nvmath asks for the values in place: a new buffer would need plan() again);
        another pattern starts over."""
        cp = _cp()
        from nvmath.sparse.advanced import DirectSolver
        t0 = time.time()
        dt = np.float32 if self.prec == "fp32" else np.float64
        L = sp.csr_matrix(L)
        L.sort_indices()
        same = self.solver is not None and L.shape[0] == self.n and np.array_equal(L.indptr, self.indptr) and np.array_equal(L.indices, self.indices)
        if self.solver is not None and not same:
            self.free()
        if self.prec == "fp32":
            F = sp.csr_matrix(full if full is not None else (L + sp.tril(L, -1).T))
            F.sort_indices()
            if same and self.A64 is not None and self.A64.nnz == F.nnz:
                self.A64.data[...] = cp.asarray(F.data)
            else:
                self.A64 = _csr_gpu(F, np.float64)
        if self.solver is None:
            self.n = L.shape[0]
            self.indptr, self.indices = L.indptr.copy(), L.indices.copy()
            self.Lg = _csr_gpu(L, dt)          # kept for the run: cuDSS reads the values from this buffer
            self.b = cp.zeros((self.n, 1), dtype=dt)
            cp.cuda.Device().synchronize()
            t1 = time.time()
            self.solver = DirectSolver(self.Lg, self.b, options=self._options())
            self.solver.plan()
            self.analyses += 1
            cp.cuda.Device().synchronize()
            t2 = time.time()
            self.times = dict(upload=t1 - t0, analysis=t2 - t1)
        else:
            self.Lg.data[...] = cp.asarray(L.data.astype(dt))
            cp.cuda.Device().synchronize()
            t1 = t2 = time.time()
            self.times = dict(upload=t1 - t0, analysis=0.0)
        self.solver.factorize()
        cp.cuda.Device().synchronize()
        self.times["factor"] = time.time() - t2
        return self

    def _solve_gpu(self, bg):
        cp = _cp()
        self.b[...] = bg.reshape(-1, 1).astype(self.b.dtype)          # in place, as the matrix
        x = self.solver.solve()
        return cp.asarray(x).reshape(-1).copy()

    def solve(self, b):
        cp = _cp()
        t0 = time.time()
        bg = cp.asarray(np.asarray(b, float))
        if self.prec != "fp32":
            x = self._solve_gpu(bg).astype(cp.float64)
            self.refine_steps = 0
        else:                                              # G3: iterative refinement in double around the single factor
            bn = float(cp.linalg.norm(bg))
            x = cp.zeros_like(bg)
            r = bg.copy()
            k = 0
            self.refined = bn == 0.0
            rn_old = np.inf
            while k < REFINE_MAX and bn > 0.0:
                x += self._solve_gpu(r).astype(cp.float64)
                r = bg - self.A64 @ x
                k += 1
                rn = float(cp.linalg.norm(r))
                if rn <= REFINE_TOL * bn:
                    self.refined = True
                    break
                if not np.isfinite(rn) or rn > 0.5 * rn_old:     # no longer contracting: kappa(A) eps_32 is near 1 or above
                    break
                rn_old = rn
            self.refine_steps = k
            self.refine_relres = float(cp.linalg.norm(r)) / bn if bn > 0 else 0.0
        out = cp.asnumpy(x)
        self.times["solve"] = time.time() - t0
        return out

    def free(self):
        if self.solver is not None:
            self.solver.free()
            self.solver = None
        self.n = 0
        self.A64 = None


class CudssTangents:
    """The cuDSS solver of a run of nonlinear.solve (FE_LINSOLVE=cudss): one Cudss object, reused for every new tangent (one
    analysis while the pattern stays, the elastic matrix included). ``factor(Ku)`` takes the upper triangle in CSC that fe_struct._reduced
    gives (the same arrays read as CSR are the lower triangle) and returns a handle with ``solve(b)``. A handle whose
    factorisation has been replaced by a later tangent factorises its own values again before it solves (never used so in the
    Newton loop of nonlinear.solve, kept for safety)."""

    def __init__(self, prec="fp64", log=None):
        self.prec = prec
        self.cur = Cudss(prec)
        self.gen = 0
        self.log = log or (lambda s: None)
        self.fp64 = None                  # FE_LINSOLVE_PREC=fp32: the double factor of the tangents whose refinement stalls
        self.stats = dict(mode="cudss", prec=prec, factors=0, solves=0, refactors_stale=0, new_patterns=0, refine_failed=0, fp64_fallbacks=0, t_fallback=0.0, t_analysis=0.0, t_factor=0.0, t_solve=0.0,
                          t_upload=0.0, refine_steps=[])

    def _lower(self, Ku):
        Ku = sp.csc_matrix(Ku)
        return sp.csr_matrix((Ku.data, Ku.indices, Ku.indptr), shape=Ku.shape)

    def _do_factor(self, L):
        full = L + sp.tril(L, -1).T.tocsr() if self.prec == "fp32" else None
        self.cur.factor(L, full)
        t = self.cur.times
        self.stats["factors"] += 1
        self.stats["new_patterns"] = self.cur.analyses - 1       # analyses beyond the first: the pattern changed
        self.stats["t_analysis"] += t["analysis"]; self.stats["t_factor"] += t["factor"]; self.stats["t_upload"] += t["upload"]
        self.gen += 1
        return self.gen

    def fp64_solve(self, L, b):
        """FE_LINSOLVE_PREC=fp32 when the refinement stalls: the same tangent factorised in double (its own Cudss, analysed once)."""
        if self.fp64 is None:
            self.fp64 = Cudss("fp64")
        t0 = time.time()
        self.fp64.factor(L)
        x = self.fp64.solve(b)
        self.stats["fp64_fallbacks"] += 1; self.stats["t_fallback"] += time.time() - t0
        return x

    def factor(self, Ku):
        L = self._lower(Ku)
        return _Handle(self, L, self._do_factor(L))

    def factor_full(self, K):
        """The same for a whole symmetric matrix (both triangles, any sparse format): its lower triangle."""
        return _Handle(self, lower_csr(K), self._do_factor(lower_csr(K)))

    def free(self):
        self.cur.free()
        if self.fp64 is not None:
            self.fp64.free()

    def summary(self):
        s = dict(self.stats)
        s["refine_mean"] = float(np.mean(s.pop("refine_steps"))) if self.stats["refine_steps"] else 0.0
        return s


class _Handle:
    def __init__(self, owner, L, gen):
        self.owner, self.L, self.gen = owner, L, gen

    def solve(self, b):
        o = self.owner
        if o.gen != self.gen:                         # a later tangent took the factor: this one again
            self.gen = o._do_factor(self.L)
            o.stats["refactors_stale"] += 1
        x = o.cur.solve(b)
        o.stats["solves"] += 1; o.stats["t_solve"] += o.cur.times["solve"]
        if o.prec == "fp32":
            o.stats["refine_steps"].append(o.cur.refine_steps)
            if not o.cur.refined:                     # the refinement stalled: this tangent factorised in double, counted
                o.stats["refine_failed"] += 1
                x = o.fp64_solve(self.L, b)
        return x


class FactorPrecond:
    """A cuDSS factor as preconditioner (FE_LINSOLVE=gpu-krylov, FE_KRYLOV_PREC_KIND=factor): ``__call__(r)`` on CuPy arrays returns
    A_0^-1 r for the matrix A_0 it was built on; ``refactor(A)`` a new matrix of the same pattern (no new analysis)."""

    def __init__(self, A, prec="fp64"):
        t0 = time.time()
        self.c = Cudss("fp32" if prec == "fp32" else "fp64")
        self.c.factor(lower_csr(A), A)
        self.seconds = time.time() - t0

    def refactor(self, A):
        t0 = time.time(); self.c.factor(lower_csr(A), A); self.seconds = time.time() - t0

    def __call__(self, r):
        x = self.c._solve_gpu(r)                     # one solve with the factor, no refinement (CG corrects)
        return x.astype(r.dtype) if x.dtype != r.dtype else x

    def free(self):
        self.c.free()


# --------------------------------------------------------------------------------------------- G2: SA-AMG on the GPU
class GpuSA:
    """One V-cycle of smoothed aggregation on the GPU, from the pyamg hierarchy ``ml`` (krylov.SAPrecond(...).ml): the matrices
    and prolongators of every level in ``dtype`` (np.float32 for G3), a Chebyshev smoother of degree ``degree`` on D^-1 A
    over [lmax/ratio, 1.1 lmax] (lmax from 15 power iterations), the coarsest level by a dense Cholesky factor."""

    def __init__(self, ml, dtype=np.float64, degree=2, ratio=30.0):
        cp = _cp()
        t0 = time.time()
        self.dtype, self.degree = dtype, degree
        self.A, self.P, self.R, self.dinv, self.bounds = [], [], [], [], []
        L = ml.levels
        for i, lv in enumerate(L):
            A = sp.csr_matrix(lv.A)
            Ag = _csr_gpu(A, dtype)
            self.A.append(Ag)
            if i < len(L) - 1:
                self.P.append(_csr_gpu(lv.P, dtype)); self.R.append(_csr_gpu(lv.R, dtype))
                d = cp.asarray(A.diagonal().astype(dtype))
                dinv = cp.where(d != 0, 1.0 / d, 0.0).astype(dtype)
                self.dinv.append(dinv)
                lmax = self._lmax(Ag, dinv)
                self.bounds.append((lmax / ratio, 1.1 * lmax))
        Ac = L[-1].A.toarray() if sp.issparse(L[-1].A) else np.asarray(L[-1].A)
        self.Lc = cp.asarray(np.linalg.cholesky(Ac.astype(np.float64)).astype(dtype))
        cp.cuda.Device().synchronize()
        self.seconds = time.time() - t0
        self.levels = [int(a.shape[0]) for a in self.A]

    def _lmax(self, A, dinv, its=15):
        cp = _cp()
        x = cp.random.default_rng(0).random(A.shape[0], dtype=np.float64).astype(self.dtype)
        lam = 0.0
        for _ in range(its):
            y = dinv * (A @ x)
            lam = float(cp.linalg.norm(y) / cp.linalg.norm(x))
            x = y / cp.linalg.norm(y)
        return lam

    def _cheby(self, i, b, x):
        """Chebyshev iteration of degree self.degree on D^-1 A x = D^-1 b from x (Saad, Iterative Methods, Alg. 12.1)."""
        A, dinv = self.A[i], self.dinv[i]
        lo, hi = self.bounds[i]
        theta, delta = 0.5 * (hi + lo), 0.5 * (hi - lo)
        sigma = theta / delta
        rho = 1.0 / sigma
        r = dinv * (b - A @ x)
        d = r / theta
        for _ in range(self.degree):
            x = x + d
            r = r - dinv * (A @ d)
            rho_new = 1.0 / (2.0 * sigma - rho)
            d = rho_new * rho * d + (2.0 * rho_new / delta) * r
            rho = rho_new
        return x

    def _cycle(self, i, b):
        cp = _cp()
        if i == len(self.A) - 1:
            from cupyx.scipy.linalg import solve_triangular
            y = solve_triangular(self.Lc, b, lower=True)
            return solve_triangular(self.Lc.T, y, lower=False)
        x = self._cheby(i, b, cp.zeros_like(b))
        r = b - self.A[i] @ x
        x = x + self.P[i] @ self._cycle(i + 1, self.R[i] @ r)
        return self._cheby(i, b, x)

    def __call__(self, r):
        rr = r.astype(self.dtype) if r.dtype != self.dtype else r
        x = self._cycle(0, rr)
        return x.astype(r.dtype) if x.dtype != r.dtype else x


def pcg(A, b, M, rtol=1e-8, maxiter=1000):
    """Preconditioned conjugate gradients on the GPU (CuPy arrays, A with ``@``) from x = 0 to |b - A x| <= rtol |b|, the same
    loop as krylov.pcg. Returns (x, iterations, relative residual)."""
    cp = _cp()
    bn = float(cp.linalg.norm(b))
    x = cp.zeros_like(b)
    r = b.copy(); z = M(r); p = z.copy(); rz = float(r @ z)
    rel = 1.0
    for k in range(1, maxiter + 1):
        Ap = A @ p
        a = rz / float(p @ Ap)
        x += a * p; r -= a * Ap
        rel = float(cp.linalg.norm(r)) / bn
        if rel <= rtol:
            return x, k, rel
        z = M(r); rz_new = float(r @ z)
        p = z + (rz_new / rz) * p; rz = rz_new
    return x, maxiter, rel


def prec_mode():
    """FE_LINSOLVE_PREC for the GPU paths: fp64 (default) or fp32."""
    p = os.environ.get("FE_LINSOLVE_PREC", "fp64").strip().lower() or "fp64"
    if p not in ("fp64", "fp32"):
        raise ValueError(f"FE_LINSOLVE_PREC is fp64 or fp32, not {p!r}")
    return p
