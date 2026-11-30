"""Inexact Newton-Krylov for the linear solves inside the Newton loop of nonlinear.solve (plan 15_GPU_FEM, items E2 to E5).

FE_LINSOLVE=direct (the default) leaves nonlinear.solve as it was: one factorisation of the tangent per iteration (CHOLMOD on
the compiled structure, CHOLMOD or SuperLU on the sparse matrices). FE_LINSOLVE=krylov replaces that factorisation by

E2  inexact Newton: the linear solve of an iteration only as accurate as the outer residual needs, the forcing term of
    Eisenstat and Walker (1996), choice 2, eta_k = gamma (|F_k| / |F_k-1|)^alpha with their safeguard
    (eta_k >= gamma eta_k-1^alpha when that is above 0.1), bounded by eta_max, and not below the level at which the
    outer test is met anyway (eta_k >= 0.5 tol |ref| / |F_k|, Kelley 1995, Sec. 6.3);
E3  Krylov: conjugate gradients on a symmetric tangent (the secant), GMRES on a nonsymmetric one ("fd", "consistent");
E4  preconditioner: smoothed-aggregation multigrid (pyamg) with the six rigid-body modes of the retained dofs as near-null
    space, its first-level aggregates never across two bodies (the modules of an assembly, the fastening points of a
    bolt): an aggregate that spans an interface (the interface elements between the modules, the bearing of a bolt) holds
    the two sides together, and when the interface opens it can no longer move them apart. The old Cholesky factor as
    preconditioner failed for this reason, and so did an aggregation across the plates (probe of 20 Nov 2026 on the bolted
    unit, 151 482 dofs: 83 CG iterations one Newton iteration after the build, 38 to 51 with the aggregates kept per body);
E5  reuse: the hierarchy is kept over iterations and load steps, the Krylov method runs on the current tangent with the
    preconditioner of an older one. It is rebuilt (aggregates and prolongators again) for the next tangent when a solve
    took more than a set number of iterations, when the extra iterations since the build (beyond those of its first solve,
    at the measured time per iteration) cost more than the build did, and before a tangent whose interface rows
    (open/closed) or whose stiffness (the diagonal: cracked and ruptured parts) changed beyond a set fraction since the
    build. A solve that fails (iteration limit, stagnation of the residual, breakdown) is repeated with a preconditioner
    built on its own tangent; when that fails too it is done by the direct factorisation of that tangent, and counted;
    after FE_KRYLOV_STREAK (2) such fallbacks in a row the next FE_KRYLOV_SKIP (5) tangents go to the factorisation
    directly (counted as direct_skip), then Krylov is tried again.

Measured on the Mac (20 Nov 2026, direct and krylov back to back, outputs in the scratch folder of that session): the bonded M7
unit (63 554 dofs, 12 steps) 0h00m48s against 0h00m43s direct, forces within 5.7 % (the residual limit is 5 %), with
FE_KRYLOV_ETA_MAX=1e-3 the same 29 iterations as direct and forces within 0.35 % in 0h01m50s; the WB1.0 module (68 248 dofs,
30 steps) 3 times (C2) and 2 times (M7) slower, the same forces to 0.1 to 1.4 % on the steps both runs have in
equilibrium; the WB1.0 assembly quarter with interface elements (192 705 dofs, 4 steps) 9 times slower, the multigrid
stagnates after almost every change of the interface rows and is rebuilt (79 builds, 11 fallbacks). One elastic solve:
CHOLMOD 0.76 / 1.37 / 2.35 s at 65 / 106 / 156 k dofs, the multigrid 1.24 / 1.97 / 3.21 s to build plus 0.7 / 0.8 / 1.2 s
for CG to 1e-1; reused it beats a fresh factorisation from about 1e5 dofs, built anew every iteration only around 1.5e6.
The direct path stays the default.

Everything is counted in STATS (preconditioner builds and refreshes, Krylov iterations per solve, fallbacks, reasons, times);
with FE_LINSOLVE_STATS=<path> nonlinear.solve writes it there as JSON at its end.

Settings (environment, read when nonlinear.solve starts): FE_KRYLOV_ETA_MAX (0.1), FE_KRYLOV_ETA0 (0.1), FE_KRYLOV_ETA_PRED
(0.01, the predictor), FE_KRYLOV_MAXIT (150), FE_KRYLOV_REBUILD_IT (60 iterations), FE_KRYLOV_INTERFACE (0.05 of the rows),
FE_KRYLOV_DIAG (0.05 of the dofs changed by more than 50 %), FE_KRYLOV_THETA (0.0, strength of connection; 0.02 gives smaller aggregates, operator complexity 1.7 against 1.1),
FE_KRYLOV_REFRESH ("off"; "always": every new tangent on the kept aggregates, R A P again, see SAPrecond.refresh),
FE_LINSOLVE_PREC ("fp64"; "fp32": the multigrid hierarchy in single precision inside the double-precision Krylov method,
plan item G3).

FE_LINSOLVE=gpu-krylov (23 Nov 2026, outputs/gpu/README.md): the same loop with the tangent, the vectors and the preconditioner on the
GPU; FE_KRYLOV_PREC_KIND "sa" (default: the hierarchy above, made by pyamg, applied on the GPU with Chebyshev smoothing,
gpu_linsolve.GpuSA) or "factor" (the cuDSS factor of an earlier tangent as the preconditioner of the later ones, rebuilt by the rules of
E5; gpu_linsolve.FactorPrecond). The fallback stays the CHOLMOD factorisation on the CPU."""
from __future__ import annotations

import os
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

MODES = ("direct", "krylov", "cudss", "gpu-krylov")   # cudss, gpu-krylov: fesolver/gpu_linsolve.py, on the GPU


def mode():
    """FE_LINSOLVE: "direct" (default), "krylov", "cudss" (gpu_linsolve.py: the tangents factorised by cuDSS on the GPU) or
    "gpu-krylov" (this Krylov mode with the vectors, the matrix and the preconditioner on the GPU, FE_KRYLOV_PREC_KIND below)."""
    m = os.environ.get("FE_LINSOLVE", "direct").strip().lower() or "direct"
    if m not in MODES:
        raise ValueError(f"FE_LINSOLVE is direct, krylov, cudss or gpu-krylov, not {m!r}")
    return m


def _env(name, default):
    v = os.environ.get(name)
    return type(default)(v) if v not in (None, "") else default


def settings():
    return dict(eta_max=_env("FE_KRYLOV_ETA_MAX", 0.1), eta0=_env("FE_KRYLOV_ETA0", 0.1), eta_pred=_env("FE_KRYLOV_ETA_PRED", 1e-2),
                gamma=0.9, alpha=2.0, maxit=_env("FE_KRYLOV_MAXIT", 150), rebuild_it=_env("FE_KRYLOV_REBUILD_IT", 60),
                interface=_env("FE_KRYLOV_INTERFACE", 0.05), diag=_env("FE_KRYLOV_DIAG", 0.05), theta=_env("FE_KRYLOV_THETA", 0.0),
                stag=(30, 0.7), streak=_env("FE_KRYLOV_STREAK", 2), skip=_env("FE_KRYLOV_SKIP", 5), refresh=_env("FE_KRYLOV_REFRESH", "off"), prec=precision(),
                kind=_env("FE_KRYLOV_PREC_KIND", "sa"))


def precision():
    """FE_LINSOLVE_PREC: "fp64" (default) or "fp32", the precision of the multigrid hierarchy (plan item G3): the matrices of
    every level, the smoothers and the coarse factorisation in single precision, applied to the residual of the Krylov
    iteration, which stays in double precision (the residual and the converged forces are those of fp64)."""
    p = os.environ.get("FE_LINSOLVE_PREC", "fp64").strip().lower() or "fp64"
    if p not in ("fp64", "fp32"):
        raise ValueError(f"FE_LINSOLVE_PREC is fp64 or fp32, not {p!r}")
    return p


# --------------------------------------------------------------------------------------------- E2: the forcing terms
class Forcing:
    """Eisenstat-Walker choice 2 with safeguards. ``start()`` at a new increment, ``update(rn, target)`` with the outer
    residual norm of the iteration and the norm the outer test accepts; ``eta`` is the relative tolerance of the next solve."""

    def __init__(self, eta0=0.1, eta_max=0.1, gamma=0.9, alpha=2.0, eta_min=1e-8):
        self.eta0, self.eta_max, self.gamma, self.alpha, self.eta_min = eta0, eta_max, gamma, alpha, eta_min
        self.start()

    def start(self):
        self.prev = None; self.eta_prev = None; self.eta = min(self.eta0, self.eta_max)

    def update(self, rn, target=0.0):
        if self.prev is None or self.prev <= 0.0:
            eta = self.eta0
        else:
            eta = self.gamma * (rn / self.prev) ** self.alpha
            sg = self.gamma * self.eta_prev ** self.alpha
            if sg > 0.1:                                       # Eisenstat-Walker: do not drop eta too fast
                eta = max(eta, sg)
        eta = min(eta, self.eta_max)
        if rn > 0.0 and target > 0.0:                          # no oversolving near the outer tolerance
            eta = max(eta, min(self.eta_max, 0.5 * target / rn))
        self.eta = max(eta, self.eta_min)
        self.prev, self.eta_prev = rn, self.eta
        return self.eta


# --------------------------------------------------------------------------------------------- E3: the Krylov methods
def pcg(A, b, M, rtol, maxiter, stag=(30, 0.7)):
    """Preconditioned conjugate gradients on the symmetric A (sparse or with ``@``) from x = 0 to |b - A x| <= rtol |b|.
    Returns (x, iterations, status) with status "ok", "maxiter", "stagnation" (the residual fell by less than the factor
    stag[1] over stag[0] iterations) or "breakdown" (p.A p <= 0: not positive definite)."""
    bn = float(np.linalg.norm(b))
    x = np.zeros_like(b)
    if bn == 0.0:
        return x, 0, "ok"
    r = b.copy(); z = M(r); p = z.copy(); rz = float(r @ z)
    hist = [1.0]
    for k in range(1, maxiter + 1):
        Ap = A @ p; pAp = float(p @ Ap)
        if not np.isfinite(pAp) or pAp <= 0.0:
            return x, k, "breakdown"
        a = rz / pAp
        x += a * p; r -= a * Ap
        rel = float(np.linalg.norm(r)) / bn; hist.append(rel)
        if rel <= rtol:
            return x, k, "ok"
        if k >= stag[0] and rel > stag[1] * hist[k - stag[0]]:
            return x, k, "stagnation"
        z = M(r); rz_new = float(r @ z)
        p = z + (rz_new / rz) * p; rz = rz_new
    return x, maxiter, "maxiter"


def gmres(A, b, M, rtol, maxiter, restart=60):
    """Scipy's restarted GMRES with the preconditioner M, to |b - A x| <= rtol |b|; (x, iterations, status)."""
    bn = float(np.linalg.norm(b))
    if bn == 0.0:
        return np.zeros_like(b), 0, "ok"
    n = len(b); its = [0]
    Mop = spla.LinearOperator((n, n), matvec=M, dtype=float)
    x, info = spla.gmres(A, b, rtol=rtol, atol=0.0, restart=restart, maxiter=max(1, maxiter // restart + 1), M=Mop,
                         callback=lambda _: its.__setitem__(0, its[0] + 1), callback_type="pr_norm")
    rel = float(np.linalg.norm(b - A @ x)) / bn
    return x, its[0], "ok" if rel <= rtol * 1.0001 else ("maxiter" if np.isfinite(rel) else "breakdown")


# --------------------------------------------------------------------------------------------- E4: the preconditioner
def rigid_modes(X, n_dofs, n_node_dofs):
    """The six rigid-body modes on all dofs (n_dofs, 6): the translations and the rotations about the origin at the node
    dofs; the dofs beyond (the fastening points of the bolts, six each: three translations, three rotations) carry the
    unit translations and rotations without the lever arm, which keeps the six candidates of such a point independent."""
    X = np.asarray(X, float)
    B = np.zeros((n_dofs, 6)); m = n_node_dofs
    B[0:m:3, 0] = B[1:m:3, 1] = B[2:m:3, 2] = 1.0
    B[0:m:3, 3], B[1:m:3, 3] = -X[:, 1], X[:, 0]
    B[1:m:3, 4], B[2:m:3, 4] = -X[:, 2], X[:, 1]
    B[0:m:3, 5], B[2:m:3, 5] = X[:, 2], -X[:, 0]
    nx = n_dofs - m
    if nx > 0 and nx % 6 == 0:
        k = np.arange(nx)
        B[m + k, k % 6] = 1.0
    return B


def bodies(tets, n_nodes, n_dofs):
    """The body of every dof: the connected parts of the mesh (a module of an assembly), each fastening point of a bolt a
    body of its own (six dofs), -1 for dofs of no body."""
    from scipy.sparse.csgraph import connected_components
    tets = np.asarray(tets)
    m = tets.shape[1]
    r = np.repeat(tets[:, :1], m, axis=1).ravel(); c = tets.ravel()               # every node to the first node of its element
    nb, lab = connected_components(sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(n_nodes, n_nodes)), directed=False)
    out = -np.ones(n_dofs, dtype=np.int64)
    out[:3 * n_nodes] = np.repeat(lab, 3)
    nx = n_dofs - 3 * n_nodes
    if nx > 0 and nx % 6 == 0:
        out[3 * n_nodes:] = nb + np.arange(nx) // 6
    return out


def retained_rows(T, free=None, n=None):
    """For every retained dof (column of the null-space matrix T, or entry of ``free``) the dof it stands for: the row of T
    with a single entry 1 in that column (T is the identity at the retained dofs). -1 where there is none."""
    if T is None:
        return np.asarray(free, dtype=np.int64)
    T = sp.csr_matrix(T)
    cnt = np.diff(T.indptr); C = T.tocoo()
    sel = (cnt[C.row] == 1) & (C.data == 1.0)
    own = -np.ones(T.shape[1], dtype=np.int64)
    own[C.col[sel]] = C.row[sel]
    return own


class SAPrecond:
    """Smoothed aggregation on the matrix A (CSR, symmetric) with the near-null space B (nr, 6) and the body of every row:
    the first-level aggregates from the strength of connection within each body, the levels below as pyamg makes them.
    ``refresh(A)``: a new matrix on the kept aggregates and prolongators."""

    # symmetric Gauss-Seidel: pointwise on the fine level (CSR; pyamg's block_gauss_seidel converts a CSR matrix to BSR at
    # every sweep, 17 million entries on the bolted unit, which made a V-cycle cost 2 s), by 6 x 6 blocks below (BSR levels)
    SMOOTH = [("gauss_seidel", {"sweep": "symmetric"}), ("block_gauss_seidel", {"sweep": "symmetric"})]

    def __init__(self, A, B, body, theta=0.02, prec="fp64"):
        import pyamg
        t0 = time.time()
        self.dtype = np.float32 if prec == "fp32" else np.float64
        if self.dtype is np.float32:                           # G3: the hierarchy in single precision
            A = A.astype(np.float32); B = np.asarray(B, np.float32)
        C = pyamg.strength.symmetric_strength_of_connection(A, theta).tocoo()
        ok = (body[C.row] == body[C.col]) & (body[C.row] >= 0)
        C = sp.csr_matrix((C.data[ok], (C.row[ok], C.col[ok])), shape=A.shape)
        Agg, _ = pyamg.aggregation.standard_aggregation(C)
        Agg = sp.csr_matrix(Agg)
        self.ml = pyamg.smoothed_aggregation_solver(A, B=B, aggregate=[("predefined", {"AggOp": Agg})] + ["standard"] * 9,
                                                    strength=[None] + [("symmetric", {"theta": theta})] * 9, max_coarse=500,
                                                    improve_candidates=None, coarse_solver="splu", presmoother=self.SMOOTH,
                                                    postsmoother=self.SMOOTH)
        if self.dtype is np.float32:                           # pyamg returns some coarse levels in double: all of them single
            self._cast()
        self.seconds = time.time() - t0
        self.levels = [int(l.A.shape[0]) for l in self.ml.levels]

    def _cast(self):
        from pyamg.multilevel import coarse_grid_solver
        from pyamg.relaxation.smoothing import change_smoothers
        for lv in self.ml.levels:
            for k in ("A", "P", "R"):
                M = getattr(lv, k, None)
                if M is not None and M.dtype != np.float32:
                    setattr(lv, k, M.astype(np.float32))
        change_smoothers(self.ml, self.SMOOTH, self.SMOOTH)
        self.ml.coarse_solver = coarse_grid_solver("splu")

    def refresh(self, A):
        from pyamg.multilevel import coarse_grid_solver
        from pyamg.relaxation.smoothing import change_smoothers
        t0 = time.time()
        L = self.ml.levels
        L[0].A = A.astype(self.dtype) if A.dtype != self.dtype else A
        for i in range(len(L) - 1):
            Ac = L[i].R @ L[i].A @ L[i].P
            old = L[i + 1].A
            L[i + 1].A = sp.bsr_matrix(Ac, blocksize=old.blocksize) if getattr(old, "format", "") == "bsr" else sp.csr_matrix(Ac)
        change_smoothers(self.ml, self.SMOOTH, self.SMOOTH)
        self.ml.coarse_solver = coarse_grid_solver("splu")
        if self.dtype is np.float32:
            self._cast()
        return time.time() - t0

    def __call__(self, r):
        """One V-cycle from zero on r: pyamg's cycle itself (MultilevelSolver.solve with maxiter=1 adds two residuals on the
        fine level and the checks of its arguments, a third of the time of a cycle), ml.solve when that is not there."""
        rr = r.astype(self.dtype) if self.dtype is np.float32 else r
        cyc = getattr(self.ml, "_MultilevelSolver__solve", None)
        if cyc is not None:
            x = np.zeros_like(rr)
            cyc(0, x, rr, "V")
        else:                                                   # pragma: no cover
            x = self.ml.solve(rr, maxiter=1, cycle="V", tol=1e-30)
        return x.astype(np.float64) if self.dtype is np.float32 else x


# --------------------------------------------------------------------------------------------- E5: reuse, and the counts
def new_stats():
    return dict(mode="krylov", prec=precision(), solves=0, iterations=[], builds=0, refreshes=0, fallbacks=0, failures=0, reasons={}, direct_skip=0,
                t_build=0.0, t_refresh=0.0, t_krylov=0.0, t_direct=0.0, levels=None, eta=[])


STATS = new_stats()


class Linear:
    """The linear solver of one run of nonlinear.solve in the Krylov mode.

    ``B`` the near-null space and ``body`` the body of every row, both in the order of the matrices it is handed.
    ``operator(A, sym, status, direct)`` -> an object with ``solve(b)`` for that tangent: A the reduced matrix (CSR, both
    triangles), sym whether it is symmetric, status dict(closed=bool array of the one-sided rows (interface elements, bearing), k=number of ruptured
    pieces), direct() the factorisation of that matrix (for the fallback). The forcing term in ``forcing``."""

    def __init__(self, B, body, opts=None, log=None):
        self.o = {**settings(), **(opts or {})}
        self.gpu = bool(self.o.get("gpu", mode() == "gpu-krylov"))   # the Krylov iteration and the preconditioner on the GPU
        if self.o["kind"] not in ("sa", "factor"):
            raise ValueError(f"FE_KRYLOV_PREC_KIND is sa or factor, not {self.o['kind']!r}")
        if self.o["kind"] == "factor" and not self.gpu:
            raise ValueError("FE_KRYLOV_PREC_KIND=factor needs FE_LINSOLVE=gpu-krylov")
        if self.o["kind"] == "factor":
            # A kept factor solves to 1e-6 in a few CG iterations, so the solves are made accurate unless FE_KRYLOV_ETA_* says
            # otherwise: with the forcing terms up to 0.1 the cracking beam of tests/test_gpu_linsolve.py ended its steps 3 and 4
            # 2.5 % away from the direct run (another equilibrium of the path-dependent crack law; SA at eta 0.1 stayed within 5e-5).
            for key, env in (("eta_max", "FE_KRYLOV_ETA_MAX"), ("eta0", "FE_KRYLOV_ETA0"), ("eta_pred", "FE_KRYLOV_ETA_PRED")):
                if os.environ.get(env) in (None, "") and key not in (opts or {}):
                    self.o[key] = 1e-6
        self.B, self.body = B, body
        self.forcing = Forcing(self.o["eta0"], self.o["eta_max"], self.o["gamma"], self.o["alpha"])
        self.P = None                   # the preconditioner
        self.ref = None                 # the status at the build: closed rows, diagonal, ruptures
        self.cur = None                 # the matrix the hierarchy holds now
        self.want = None                # a rebuild asked for by the last solve (its iterations, a stagnation)
        self.its0, self.excess, self.t_it, self.t_build_last = None, 0.0, 0.0, 0.0
        self.streak, self.skip = 0, 0   # fallbacks in a row; tangents still to be done by the factorisation
        self.log = log or (lambda s: None)
        global STATS
        STATS = self.stats = new_stats()

    # -- the decision
    def _changed(self, A, status):
        """Why the hierarchy no longer fits A: the open/closed status of the interface rows or the diagonal against the state of the build."""
        if self.ref is None:
            return "first"
        cl0, cl = self.ref["closed"], status.get("closed")
        if cl is not None and cl0 is not None and len(cl) == len(cl0) and len(cl):
            if np.count_nonzero(cl != cl0) > self.o["interface"] * len(cl):
                return "interface"
        d0, d = self.ref["diag"], A.diagonal()
        if np.count_nonzero(np.abs(d - d0) > 0.5 * np.abs(d0)) > self.o["diag"] * len(d):
            return "stiffness"
        if status.get("broken", 0) != self.ref["broken"] and status.get("broken", 0) - self.ref["broken"] > 0.01 * max(1, status.get("pieces", 1)):
            return "rupture"
        return None

    def account(self, its, sec):
        """After a converged solve: the next tangent gets a new hierarchy when this solve took more than rebuild_it
        iterations, or when the iterations spent beyond those of the first solve after the build, at the measured time
        per iteration, cost more than the build did (the reuse no longer pays)."""
        if its > 0:
            self.t_it = sec / its
        if self.its0 is None:
            self.its0 = its
            return
        self.excess += max(0, its - self.its0) * self.t_it
        if its > self.o["rebuild_it"]:
            self.want = "iterations"
        elif self.excess > self.t_build_last:
            self.want = "cost"

    def _count(self, why):
        self.stats["reasons"][why] = self.stats["reasons"].get(why, 0) + 1

    def build(self, A, status, why):
        As = A if status.get("sym", True) else ((A + A.T) * 0.5).tocsr()
        t0 = time.time()
        if not self.gpu:
            self.P = SAPrecond(As, self.B, self.body, self.o["theta"], self.o["prec"])
            self.stats["levels"] = self.P.levels
        else:
            from . import gpu_linsolve as gls
            if self.P is not None and hasattr(self.P, "free"):
                self.P.free()
            if self.o["kind"] == "sa":                        # the hierarchy made by pyamg on the CPU, applied on the GPU
                self.sa = SAPrecond(As, self.B, self.body, self.o["theta"], "fp64")
                self.P = gls.GpuSA(self.sa.ml, dtype=np.float32 if self.o["prec"] == "fp32" else np.float64)
                self.stats["levels"] = self.P.levels
            else:                                            # the cuDSS factor of this tangent, kept for the later ones
                self.P = gls.FactorPrecond(As, self.o["prec"])
        self.stats["t_build"] += time.time() - t0; self.stats["builds"] += 1
        self.ref = dict(closed=None if status.get("closed") is None else np.array(status["closed"]), diag=A.diagonal().copy(), broken=status.get("broken", 0))
        self.cur = A; self.want = None
        self.its0, self.excess, self.t_build_last = None, 0.0, time.time() - t0
        self._count(why)

    def refresh(self, A, status):
        As = A if status.get("sym", True) else ((A + A.T) * 0.5).tocsr()
        if not self.gpu:
            self.stats["t_refresh"] += self.P.refresh(As)
        elif self.o["kind"] == "sa":
            from . import gpu_linsolve as gls
            t0 = time.time(); self.sa.refresh(As)
            self.P = gls.GpuSA(self.sa.ml, dtype=self.P.dtype); self.stats["t_refresh"] += time.time() - t0
        else:                                                # a factor has nothing to refresh: build it on this tangent
            self.P.refactor(As); self.stats["t_refresh"] += self.P.seconds
        self.stats["refreshes"] += 1
        self.cur = A

    def operator(self, A, sym=True, status=None, direct=None):
        status = dict(status or {}, sym=sym)
        if self.skip > 0 and direct is not None:            # after fallbacks in a row: the factorisation for a while
            self.skip -= 1; self.stats["direct_skip"] += 1
            return _Op(self, A, sym, status, direct, lu=True)
        why = self.want or self._changed(A, status)
        if why is not None:
            self.build(A, status, why)
        elif self.o["refresh"] == "always" and A is not self.cur:
            self.refresh(A, status)
        return _Op(self, A, sym, status, direct)


class _Op:
    """One tangent: solve(b, eta=None) by Krylov with the kept preconditioner; when that fails (iterations, stagnation,
    breakdown) with a preconditioner built on this tangent; when that fails too, the factorisation of this tangent."""

    def _gpu_pcg(self, b, eta, o):
        """FE_LINSOLVE=gpu-krylov: this tangent copied to the GPU once, pcg on CuPy arrays, the solution back to the host."""
        import cupy as cp
        from . import gpu_linsolve as gls
        if getattr(self, "Ag", None) is None:
            self.Ag = gls._csr_gpu(self.A)
        x, its, status = pcg(self.Ag, cp.asarray(b), self.lin.P, eta, o["maxit"], o["stag"])
        return cp.asnumpy(x), its, status

    def __init__(self, lin, A, sym, status, direct, lu=False):
        self.lin, self.A, self.sym, self.status, self.direct = lin, A, sym, status, direct
        self.lu = None
        if lu:                                                     # Linear.skip: this tangent by the factorisation
            t0 = time.time(); self.lu = direct(); lin.stats["t_direct"] += time.time() - t0

    def solve(self, b, eta=None):
        lin, st, o = self.lin, self.lin.stats, self.lin.o
        if self.lu is not None:                                    # this tangent fell back already
            t0 = time.time(); x = self.lu.solve(b); st["t_direct"] += time.time() - t0
            return x
        eta = lin.forcing.eta if eta is None else eta
        dump_system(self.A, b, lin.B, lin.body, os.environ.get("FE_LINSOLVE_DUMP_TAG", "tangent"))   # FE_LINSOLVE_DUMP only
        st["solves"] += 1; st["eta"].append(float(eta))
        its_all = 0
        for attempt in range(2):
            t0 = time.time()
            if lin.gpu and self.sym:                               # the same CG loop on CuPy arrays (NumPy dispatches to CuPy)
                x, its, status = self._gpu_pcg(b, eta, o)
            elif lin.gpu:                                          # a nonsymmetric tangent: the factorisation (counted as a failure)
                x, its, status = None, 0, "nonsymmetric"
            else:
                x, its, status = (pcg(self.A, b, lin.P, eta, o["maxit"], o["stag"]) if self.sym else gmres(self.A, b, lin.P, eta, o["maxit"]))
            st["t_krylov"] += time.time() - t0; its_all += its
            if status == "ok":
                st["iterations"].append(its_all); lin.streak = 0
                lin.account(its, time.time() - t0)
                return x
            if attempt == 0 and lin.cur is not self.A:
                lin.log(f"     krylov: {status} after {its} iterations, the preconditioner rebuilt on this tangent")
                lin.build(self.A, self.status, status)
            else:
                break
        st["iterations"].append(its_all); st["failures"] += 1
        if self.direct is None:
            raise RuntimeError("krylov: no convergence and no direct solver to fall back on")
        lin.log(f"     krylov: {status} again ({its_all} iterations), the factorisation of this tangent")
        t0 = time.time(); self.lu = self.direct(); x = self.lu.solve(b); st["t_direct"] += time.time() - t0
        st["fallbacks"] += 1
        lin.streak += 1
        if lin.streak >= o["streak"]:                              # Krylov keeps failing here: the next tangents direct
            lin.skip, lin.streak = o["skip"], 0
            lin.log(f"     krylov: {o['streak']} fallbacks in a row, the next {o['skip']} tangents by the factorisation")
        return x


def summary(stats=None):
    s = stats or STATS
    it = np.asarray(s["iterations"], float)
    return dict(mode=s["mode"], prec=s.get("prec", "fp64"), solves=s["solves"], builds=s["builds"], refreshes=s["refreshes"], fallbacks=s["fallbacks"], failures=s["failures"],
                direct_skip=s.get("direct_skip", 0), reasons=s["reasons"], krylov_mean=float(it.mean()) if len(it) else 0.0, krylov_max=int(it.max()) if len(it) else 0,
                t_build=s["t_build"], t_refresh=s["t_refresh"], t_krylov=s["t_krylov"], t_direct=s["t_direct"], levels=s["levels"],
                eta_mean=float(np.mean(s["eta"])) if s["eta"] else 0.0)


_DUMPED = [0]      # solves seen by dump_system in this process


def dump_system(A, b, B=None, body=None, tag="system", extra=None):
    """Write the linear system of a solve to disk, for the GPU benchmarks (outputs/gpu/bench_linsolve.py). Only when
    FE_LINSOLVE_DUMP=<folder> is set; FE_LINSOLVE_DUMP_AT="1,40,200" names the solves to write (counted from 1 in this
    process, default "1"); FE_LINSOLVE_DUMP_EXIT=1 stops the process after the last of them; FE_LINSOLVE_DUMP_MIN_ROWS skips the
    systems with fewer rows (the coarse-mesh start of run.py's active set). The file <folder>/<tag>_<k>.npz
    holds the CSR arrays of A, b, and the near-null space B and the bodies when they are given."""
    folder = os.environ.get("FE_LINSOLVE_DUMP")
    if not folder:
        return
    if A.shape[0] < int(os.environ.get("FE_LINSOLVE_DUMP_MIN_ROWS", "0")):    # smaller systems (a coarse start) neither written nor counted
        return
    _DUMPED[0] += 1
    k = _DUMPED[0]
    at = [int(s) for s in os.environ.get("FE_LINSOLVE_DUMP_AT", "1").split(",") if s.strip()]
    if k in at:
        os.makedirs(folder, exist_ok=True)
        if hasattr(A, "make"):                            # nonlinear._LazyMatrix: made now
            A = A.make()
        A = sp.csr_matrix(A)
        A.sort_indices()
        arrays = dict(indptr=A.indptr, indices=A.indices, data=A.data, shape=np.array(A.shape), b=np.asarray(b, float))
        if B is not None:
            arrays["B"] = np.asarray(B, float)
        if body is not None:
            arrays["body"] = np.asarray(body)
        for key, make in (extra or {}).items():          # further arrays, made only for the solves that are written
            arrays[key] = np.asarray(make() if callable(make) else make)
        path = os.path.join(folder, f"{tag}_{k}.npz")
        np.savez(path, **arrays)
        print(f"     dump_system: solve {k} -> {path} ({A.shape[0]} rows, {A.nnz} entries)", flush=True)
    if os.environ.get("FE_LINSOLVE_DUMP_EXIT") == "1" and k >= max(at):
        raise SystemExit(f"dump_system: solves {at} written to {folder}, stopped (FE_LINSOLVE_DUMP_EXIT=1)")


def write_stats(summ):
    """The summary to the file FE_LINSOLVE_STATS names (JSON), when it is set."""
    path = os.environ.get("FE_LINSOLVE_STATS")
    if path:
        import json
        with open(path, "w") as f:
            json.dump(summ, f, indent=1)
