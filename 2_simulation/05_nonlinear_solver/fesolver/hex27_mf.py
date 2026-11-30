"""Matrix-free Hex27 linear elasticity with sum factorisation, and a p-multigrid preconditioned CG (first GPU-solver piece of the
tailored Hex27 mesh, fesolver/tailored_mesh.py; GPU runs on the CLAIX H100, PhD/15_GPU_FEM/cluster/hex27_mf_claix.sh).

Nothing in the existing solver calls this module yet: it is a new path beside hex27.stiffness + CHOLMOD, chosen by importing it.
The backend of the product is a switch, FE_MF = "numpy" (default) or "warp"; the Warp device is FE_WARP_DEVICE ("cpu" on the Mac,
"cuda" on the cluster), as for the Warp laws (fesolver/warp_kernels.py).

What the product y = K x does, element by element (no matrix is stored):

  1. gather the 27 nodal vectors of the element into a 3 x 3 x 3 block per component (lexicographic node order, axis xi first);
  2. the gradients at the 3 x 3 x 3 Gauss points by sum factorisation: the 1-D tables B (values of the three quadratic Lagrange
     functions at the three Gauss points) and D (their derivatives) applied one direction at a time, 8 small contractions
     (3 x 3 matrices on lines of 3 values) instead of the 27 x 27 x 3 product of the full shape-function table;
  3. at every point the stored geometric factor G = sqrt(w det J) J^-1 (9 numbers, computed once in setup) turns the parent
     gradient into sqrt(w det J) grad_x u; the isotropic law sigma = lambda tr(eps) I + 2 mu eps (lambda, mu per element) and a
     second multiplication by G^T give w det J sigma J^-T: the integrand of the internal force at that point;
  4. the transposed contractions (7 of them) bring the point values back to the 27 nodes, added into y (atomics in Warp).

Per point 9 doubles are stored, against about 27 x 81 x 8 bytes per point for the assembled matrix rows of a Hex27 mesh.

The p-multigrid preconditioner has two levels on the same mesh: Q2 (the Hex27) and Q1 (the trilinear Hex8 on the 8 corner nodes of
every Hex27). Prolongation P evaluates the Q1 field at the 27 nodes (exact, the trilinear field lies in Q2). The coarse matrix is
assembled (scipy sparse) and factorised once by CHOLMOD on the CPU (hook: coarse_solver="cudss" for gpu_linsolve.Cudss later on the
GPU). Two coarse operators: "galerkin" (default) = P^T A P computed element by element from the stored factors of the fine level
(the Hex8 with the Hex27 geometry and quadrature, exact Galerkin also next to the fixed dofs), "hex8" = the Hex8 rediscretised on
the corner nodes with 2 x 2 x 2 Gauss. Smoother: Chebyshev of degree 2-4 on D^-1 A, D the diagonal of A computed matrix-free, the
largest eigenvalue of D^-1 A estimated by a few Lanczos steps (from CG coefficients).

Dirichlet dofs: a boolean mask ``fixed``. The operator applied is A = M K M + (I - M) with M the projection on the free dofs, so a
right-hand side and start vector that are zero at the fixed dofs keep the solution zero there.
"""
from __future__ import annotations

import os
import time

import numpy as np
import scipy.sparse as sp
import warp as wp

from . import hex27
from .hex20 import gauss_1d

# ------------------------------------------------------------------ the 1-D tables and the lexicographic order
_X1, _W1 = gauss_1d(3)                                           # 3 Gauss points and weights on [-1, 1]
_L1, _dL1 = hex27._lag1d(_X1)                                    # (3 points, 3 functions) values and derivatives
B1 = np.ascontiguousarray(_L1)                                   # B1[q, i] = L_i(x_q)
D1 = np.ascontiguousarray(_dL1)                                  # D1[q, i] = L_i'(x_q)
LEX = hex27._NAT_IDX[:, 0] * 9 + hex27._NAT_IDX[:, 1] * 3 + hex27._NAT_IDX[:, 2]   # VTK node a -> lexicographic slot
PERM = np.argsort(LEX)                                           # lexicographic slot -> VTK node
WQ = np.einsum("a,b,c->abc", _W1, _W1, _W1).ravel()              # weights of the 27 points, q = 9 q1 + 3 q2 + q3
GP_LEX = np.array([[_X1[a], _X1[b], _X1[c]] for a in range(3) for b in range(3) for c in range(3)])
_DNQ = hex27.shape(GP_LEX)[1]                                    # dN/dxi (27 points lex, 27 nodes VTK, 3)
DN_LEX = np.ascontiguousarray(_DNQ[:, PERM, :])                  # the same with the nodes in lexicographic order

# Q1 on the 8 corners: the trilinear function of corner b at the 27 nodes (VTK order) = the local prolongation (27, 8)
_C = hex27.NAT[:8]
P_LOC = np.prod(0.5 * (1.0 + hex27.NAT[:, None, :] * _C[None, :, :]), axis=2)


def backend_default():
    """FE_MF: "numpy" (default) or "warp"."""
    return os.environ.get("FE_MF", "numpy").lower()


def lame(E, nu):
    """lambda, mu of the isotropic law (MPa)."""
    E = np.asarray(E, float)
    nu = np.asarray(nu, float)
    return E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)), E / (2.0 * (1.0 + nu))


# ------------------------------------------------------------------ the NumPy reference of the sum factorisation
def _cx(M, U):
    """out[e, c, a, j, k] = sum_i M[a, i] U[e, c, i, j, k] (the contraction along xi)."""
    s = U.shape
    return np.matmul(M, U.reshape(-1, 3, 9)).reshape(s)


def _cy(M, U):
    """The contraction along eta (the middle axis)."""
    s = U.shape
    return np.matmul(M, U.reshape(-1, 3, 3)).reshape(s)


def _cz(M, U):
    """The contraction along zeta (the last axis)."""
    return np.matmul(U, M.T)


def grad_parent(U):
    """U (E, c, 3, 3, 3) nodal values (lexicographic) -> parent gradients (E, c, 3 directions, 27 points): 8 contractions."""
    X0, X1 = _cx(B1, U), _cx(D1, U)                              # along xi: values, derivatives
    Y00, Y01, Y10 = _cy(B1, X0), _cy(D1, X0), _cy(B1, X1)        # along eta
    g0, g1, g2 = _cz(B1, Y10), _cz(B1, Y01), _cz(D1, Y00)        # along zeta: d/dxi, d/deta, d/dzeta
    E, c = U.shape[:2]
    return np.stack([g0, g1, g2], axis=2).reshape(E, c, 3, 27)


def grad_parent_T(T):
    """The transpose of grad_parent: T (E, c, 3, 27) point values -> (E, c, 3, 3, 3) nodal values: 7 contractions."""
    E, c = T.shape[:2]
    T = T.reshape(E, c, 3, 3, 3, 3)
    Z0, Z1, Z2 = _cz(B1.T, T[:, :, 0]), _cz(B1.T, T[:, :, 1]), _cz(D1.T, T[:, :, 2])
    Ya = _cy(B1.T, Z0)
    Yb = _cy(D1.T, Z1) + _cy(B1.T, Z2)
    return _cx(D1.T, Ya) + _cx(B1.T, Yb)


def geometric_factors(nodes, hexes):
    """G (E, 27, 3, 3) = sqrt(w det J) J^-1 at the 27 Gauss points (lexicographic), G[d, i] = sqrt(w det) dxi_d / dx_i; the
    Jacobian from the same sum factorisation applied to the coordinates. Raises when det J <= 0 at a point."""
    X = nodes[hexes[:, PERM]].transpose(0, 2, 1).reshape(len(hexes), 3, 3, 3, 3)
    J = grad_parent(X).transpose(0, 3, 1, 2)                     # (E, q, c, d) = dx_c / dxi_d
    det = np.linalg.det(J)
    if (det <= 0).any():
        raise ValueError(f"{int((det <= 0).any(axis=1).sum())} Hex27 elements with det J <= 0 at a Gauss point")
    return np.sqrt(det * WQ)[:, :, None, None] * np.linalg.inv(J), det


# ------------------------------------------------------------------ the Warp kernels (one thread per element)
wp.set_module_options({"enable_backward": False})                # forward kernels only
f8 = wp.float64
v81 = wp.types.vector(length=81, dtype=f8)                       # one element field, index c * 27 + lexicographic node


@wp.func
def cx(M: wp.mat33d, u: v81):
    out = v81()
    for c in range(3):
        for j in range(3):
            for k in range(3):
                b = c * 27 + j * 3 + k
                v = M @ wp.vec3d(u[b], u[b + 9], u[b + 18])
                out[b] = v[0]
                out[b + 9] = v[1]
                out[b + 18] = v[2]
    return out


@wp.func
def cy(M: wp.mat33d, u: v81):
    out = v81()
    for c in range(3):
        for i in range(3):
            for k in range(3):
                b = c * 27 + i * 9 + k
                v = M @ wp.vec3d(u[b], u[b + 3], u[b + 6])
                out[b] = v[0]
                out[b + 3] = v[1]
                out[b + 6] = v[2]
    return out


@wp.func
def cz(M: wp.mat33d, u: v81):
    out = v81()
    for c in range(3):
        for i in range(3):
            for j in range(3):
                b = c * 27 + i * 9 + j * 3
                v = M @ wp.vec3d(u[b], u[b + 1], u[b + 2])
                out[b] = v[0]
                out[b + 1] = v[1]
                out[b + 2] = v[2]
    return out


@wp.kernel
def apply_k(x: wp.array(dtype=f8), conn: wp.array2d(dtype=wp.int32), G: wp.array2d(dtype=wp.mat33d),
            lam: wp.array(dtype=f8), mu: wp.array(dtype=f8), Bm: wp.mat33d, Dm: wp.mat33d, y: wp.array(dtype=f8)):
    """y += K_e x_e for element e = tid. conn and G are stored point-major, (27, E), so neighbouring threads read neighbouring
    addresses on the GPU. The scatter is atomic (a node belongs to up to 8 elements); the alternative is a colouring of the
    elements (8 colours on a structured block, more on the swept mesh) with one launch per colour and plain adds, which makes the
    sum order fixed (deterministic) at the price of 8+ launches per product."""
    e = wp.tid()
    u = v81()
    for a in range(27):
        n = conn[a, e]
        for c in range(3):
            u[c * 27 + a] = x[3 * n + c]
    X0 = cx(Bm, u)
    X1 = cx(Dm, u)
    g0 = cz(Bm, cy(Bm, X1))                                  # d/dxi
    g1 = cz(Bm, cy(Dm, X0))                                  # d/deta
    g2 = cz(Dm, cy(Bm, X0))                                  # d/dzeta
    l = lam[e]
    m = mu[e]
    I = wp.identity(n=3, dtype=f8)
    for q in range(27):
        Gq = G[q, e]
        H = wp.mat33d(g0[q], g1[q], g2[q], g0[27 + q], g1[27 + q], g2[27 + q], g0[54 + q], g1[54 + q], g2[54 + q]) @ Gq
        S = m * (H + wp.transpose(H)) + (l * (H[0, 0] + H[1, 1] + H[2, 2])) * I
        T = S @ wp.transpose(Gq)                             # T[c, d] = w det sigma J^-T
        for c in range(3):
            g0[27 * c + q] = T[c, 0]
            g1[27 * c + q] = T[c, 1]
            g2[27 * c + q] = T[c, 2]
    BT = wp.transpose(Bm)
    DT = wp.transpose(Dm)
    Ya = cy(BT, cz(BT, g0))
    Yb = cy(DT, cz(BT, g1)) + cy(BT, cz(DT, g2))
    r = cx(DT, Ya) + cx(BT, Yb)
    for a in range(27):
        n = conn[a, e]
        for c in range(3):
            wp.atomic_add(y, 3 * n + c, r[c * 27 + a])


@wp.kernel
def diag_k(conn: wp.array2d(dtype=wp.int32), G: wp.array2d(dtype=wp.mat33d), lam: wp.array(dtype=f8),
           mu: wp.array(dtype=f8), dN: wp.array2d(dtype=wp.vec3d), out: wp.array(dtype=f8)):
    """diag(K) of node n = conn[a, e] of element e: sum_q (lambda + mu) gh_c^2 + mu |gh|^2, gh = G^T dN_n(q) = sqrt(w det) grad_x
    N_n, N_n the sum of the local functions at node n (more than one in a collapsed element, whose corners repeat a node); only the
    first local position of n adds."""
    e, a = wp.tid()
    n = conn[a, e]
    for b in range(a):
        if conn[b, e] == n:
            return
    l = lam[e]
    m = mu[e]
    d = wp.vec3d()
    for q in range(27):
        Gt = wp.transpose(G[q, e])
        gh = wp.vec3d()
        for b in range(27):
            if conn[b, e] == n:
                gh += Gt @ dN[q, b]
        s = m * wp.dot(gh, gh)
        d += (l + m) * wp.cw_mul(gh, gh) + wp.vec3d(s, s, s)
    for c in range(3):
        wp.atomic_add(out, 3 * n + c, d[c])


_K = {"apply": apply_k, "diag": diag_k}


def _xp_of(a):
    """The array module of a (NumPy or CuPy)."""
    if isinstance(a, np.ndarray):
        return np
    import cupy
    return cupy


# ------------------------------------------------------------------ the operator
class Hex27Operator:
    """K (and A = M K M + I - M) of a Hex27 mesh without storing it.

    nodes (N, 3), hexes (E, 27) VTK order; E, nu scalars or one per element; fixed: boolean (3N,) or None; backend "numpy" / "warp"
    (default FE_MF); xp the array module of the vectors on the Warp device ("cuda": CuPy if installed, else NumPy with copies)."""

    def __init__(self, nodes, hexes, E, nu, fixed=None, backend=None, xp=None):
        t0 = time.perf_counter()
        self.nodes = np.asarray(nodes, float)
        self.hexes = np.asarray(hexes, np.int64)
        self.ne = len(self.hexes)
        self.n = 3 * len(self.nodes)
        Ee = np.broadcast_to(np.asarray(E, float), (self.ne,)).copy()
        nue = np.broadcast_to(np.asarray(nu, float), (self.ne,)).copy()
        self.E, self.nu = Ee, nue
        self.lam, self.mu = lame(Ee, nue)
        self.G, self.det = geometric_factors(self.nodes, self.hexes)
        self.conn = self.hexes[:, PERM]                          # lexicographic
        self.idx = (3 * self.conn[:, None, :] + np.arange(3)[None, :, None])   # (E, c, 27) dofs
        self.fixed = np.zeros(self.n, bool) if fixed is None else np.asarray(fixed, bool).copy()
        self.free_f = (~self.fixed).astype(float)
        self.backend = (backend or backend_default()).lower()
        self.xp = np
        self.t_setup = time.perf_counter() - t0
        if self.backend == "warp":
            self._setup_warp(xp)

    # ---- storage
    def nbytes(self):
        """Bytes stored by the operator: G (9 doubles per point), lambda and mu, the connectivity (int32)."""
        return int(self.G.size * 8 + 2 * self.ne * 8 + self.conn.size * 4)

    # ---- Warp
    def _setup_warp(self, xp):
        from .warp_kernels import device
        self.dev = device()
        self.cuda = self.dev.is_cuda
        if xp is None:
            xp = np
            if self.cuda:
                try:
                    import cupy
                    xp = cupy
                except ImportError:
                    pass
        self.xp = xp
        d = self.dev
        self.w_conn = wp.array(np.ascontiguousarray(self.conn.T, dtype=np.int32), dtype=wp.int32, device=d)
        Gpm = np.ascontiguousarray(self.G.transpose(1, 0, 2, 3))                          # (27, E, 3, 3)
        self.w_G = wp.array(Gpm, dtype=wp.mat33d, device=d)
        self.w_lam = wp.array(self.lam, dtype=wp.float64, device=d)
        self.w_mu = wp.array(self.mu, dtype=wp.float64, device=d)
        self.w_dN = wp.array(DN_LEX, dtype=wp.vec3d, device=d)
        self.w_B = wp.mat33d(*B1.ravel())
        self.w_D = wp.mat33d(*D1.ravel())
        self.free_x = xp.asarray(self.free_f)
        if self.cuda:
            self._wstream = wp.get_stream(d)

    def _to_w(self, a):
        if self.cuda and isinstance(a, np.ndarray):
            return wp.array(a, dtype=wp.float64, device=self.dev)          # copy to the GPU (NumPy vectors on a CUDA device)
        return wp.from_dlpack(a)                                          # no copy (NumPy on the CPU, CuPy on the GPU)

    def _apply_warp(self, x):
        xp = _xp_of(x)
        if xp is not np:
            xp.cuda.get_current_stream().synchronize()          # CuPy's work on x done before Warp's stream reads it
        y = xp.zeros(self.n)
        yw = self._to_w(y)
        wp.launch(_K["apply"], dim=self.ne, inputs=[self._to_w(x), self.w_conn, self.w_G, self.w_lam, self.w_mu, self.w_B, self.w_D,
                                                    yw], device=self.dev)
        if self.cuda:
            wp.synchronize_stream(self._wstream)                # y ready for CuPy (a shared stream would drop both syncs)
            if isinstance(y, np.ndarray):
                y = yw.numpy()
        return y

    # ---- the products
    def apply_K(self, x):
        """y = K x (no constraints)."""
        if self.backend == "warp":
            return self._apply_warp(x)
        return self._apply_numpy(x)

    def _apply_numpy(self, x):
        U = x[self.idx].reshape(self.ne, 3, 3, 3, 3)
        g = grad_parent(U).transpose(0, 3, 1, 2)                 # (E, q, c, d)
        H = np.matmul(g, self.G)                                 # sqrt(w det) grad_x u, H[c, i]
        tr = np.trace(H, axis1=2, axis2=3)
        S = self.mu[:, None, None, None] * (H + H.transpose(0, 1, 3, 2))
        S[..., [0, 1, 2], [0, 1, 2]] += (self.lam[:, None] * tr)[..., None]
        T = np.matmul(S, self.G.transpose(0, 1, 3, 2))           # (E, q, c, d)
        R = grad_parent_T(np.ascontiguousarray(T.transpose(0, 2, 3, 1)))
        return np.bincount(self.idx.ravel(), weights=R.reshape(self.ne, 3, 27).ravel(), minlength=self.n)

    def apply(self, x):
        """y = A x = M K M x + (I - M) x (the constrained operator)."""
        if self.backend == "warp":
            f = self.free_x
            y = self.apply_K(x * f)
            return y * f + x * (1.0 - f)
        f = self.free_f
        return self.apply_K(x * f) * f + x * (1.0 - f)

    def diagonal_K(self):
        """diag(K), matrix-free (no element matrix built)."""
        if self.backend == "warp":
            out = wp.zeros(self.n, dtype=wp.float64, device=self.dev)
            wp.launch(_K["diag"], dim=(self.ne, 27), inputs=[self.w_conn, self.w_G, self.w_lam, self.w_mu, self.w_dN, out],
                      device=self.dev)
            return out.numpy()
        d = np.zeros((self.ne, 27, 3))
        same = self.conn[:, :, None] == self.conn[:, None, :]                      # (E, a, b): local a and b are one node
        coll = np.where(same.sum(axis=(1, 2)) > 27)[0]                             # collapsed elements
        first = ~np.tril(same, k=-1).any(axis=2)                                   # (E, a): first local position of its node
        for s in range(0, self.ne, 2000):
            sl = slice(s, s + 2000)
            gh = np.einsum("qad,eqdi->eqai", DN_LEX, self.G[sl], optimize=True)        # (e, q, a, i)
            c = coll[(coll >= s) & (coll < s + 2000)]
            if len(c):                                                             # a repeated node: the sum of its functions
                gh[c - s] = np.einsum("eab,eqbi->eqai", same[c].astype(float), gh[c - s]) * first[c][:, None, :, None]
            sq = gh * gh
            d[sl] = np.einsum("e,eqai->eai", self.lam[sl] + self.mu[sl], sq) + (self.mu[sl, None] *
                                                                                 sq.sum(axis=3).sum(axis=1))[..., None]
        return np.bincount((3 * self.conn[:, :, None] + np.arange(3)).ravel(), weights=d.ravel(), minlength=self.n)

    def diagonal(self):
        """diag(A): diag(K) at the free dofs, 1 at the fixed ones."""
        d = self.diagonal_K()
        return np.where(self.fixed, 1.0, d)


# ------------------------------------------------------------------ element matrices of the isotropic law (coarse level, checks)
def iso_blocks(gh, lam, mu):
    """Element matrices (E, 3 nb, 3 nb), index 3 b + c, of vector fields phi_b e_c whose scaled gradients are
    gh (E, 3 c, q, nb, 3 i) = sqrt(w det) grad_x phi_b (one per component c, so a component can be masked):
    K[(b c), (g f)] = sum_q lambda d_c phi_b d_f phi_g + mu d_f phi_b d_c phi_g + mu delta_cf grad phi_b . grad phi_g."""
    E, _, _, nb, _ = gh.shape
    A = np.einsum("ecqbc->ecqb", gh)
    t1 = lam[:, None, None, None, None] * np.einsum("ecqb,efqg->ebcgf", A, A, optimize=True)
    t2 = mu[:, None, None, None, None] * np.einsum("ecqbf,efqgc->ebcgf", gh, gh, optimize=True)
    t3 = mu[:, None, None, None] * np.einsum("ecqbi,ecqgi->ebcg", gh, gh, optimize=True)
    K = t1 + t2
    for c in range(3):
        K[:, :, c, :, c] += t3[:, :, c, :]
    return K.reshape(E, 3 * nb, 3 * nb)


def _assemble(Ke, dofs, n):
    r = np.repeat(dofs, dofs.shape[1], axis=1).ravel()
    c = np.tile(dofs, (1, dofs.shape[1])).ravel()
    return sp.csr_matrix((Ke.ravel(), (r, c)), shape=(n, n))


# ------------------------------------------------------------------ the coarse level
def _gauss_hex8():
    x = np.array([-1.0, 1.0]) / np.sqrt(3.0)
    P = np.array([[a, b, c] for a in x for b in x for c in x])
    dN = np.empty((8, 8, 3))
    for d in range(3):
        f = 0.5 * (1.0 + P[:, None, :] * _C[None, :, :])        # (q, b, 3)
        g = f.copy()
        g[:, :, d] = 0.5 * _C[None, :, d]
        dN[:, :, d] = g.prod(axis=2)
    return dN, np.ones(8)


def _cholmod_factor(A):
    import sksparse.cholmod as ch
    f = ch.cho_factor(sp.csc_matrix(A), supernodal_mode="supernodal", order="metis")

    class _S:
        def solve(self, b):
            return np.asarray(f.solve(np.asarray(b, float))).ravel()
    return _S()


def _cudss_factor(A):
    """Hook for the GPU: the coarse matrix by cuDSS (fesolver/gpu_linsolve.Cudss, fp64); solve takes and returns NumPy arrays."""
    from .gpu_linsolve import Cudss, lower_csr
    return Cudss("fp64").factor(lower_csr(A))


class CoarseQ1:
    """The Q1 level on the corner nodes: P (3N x 3Nc retained), its transpose, the coarse matrix Ac and its factorisation."""

    def __init__(self, op: Hex27Operator, coarse="galerkin", coarse_solver="cholmod"):
        t0 = time.perf_counter()
        H = op.hexes
        corners = np.unique(H[:, :8])
        cid = -np.ones(len(op.nodes), np.int64)
        cid[corners] = np.arange(len(corners))
        nc = 3 * len(corners)
        # prolongation: every incidence (element, node a) gives the row of node a; the rows of a shared node are equal, so the
        # sum over the incidences divided by their number is that row (also for collapsed elements, whose repeated corners add)
        cnt = np.bincount(H.ravel(), minlength=len(op.nodes)).astype(float)
        rows = (3 * H[:, :, None, None] + np.arange(3)[None, None, None, :])         # (E, 27, 1, 3)
        cols = (3 * cid[H[:, :8]][:, None, :, None] + np.arange(3)[None, None, None, :])   # (E, 1, 8, 3)
        rows, cols = np.broadcast_arrays(rows, cols)
        vals = np.broadcast_to(P_LOC[None, :, :, None] / cnt[H][:, :, None, None], rows.shape)
        P = sp.csr_matrix((vals.ravel(), (rows.ravel(), cols.ravel())), shape=(op.n, nc))
        P.sum_duplicates()
        P.eliminate_zeros()
        cfixed = op.fixed[(3 * corners[:, None] + np.arange(3)).ravel()]
        self.keep = np.where(~cfixed)[0]
        Pm = sp.diags(op.free_f) @ P                             # the fixed fine dofs get nothing
        self.P = sp.csr_matrix(Pm[:, self.keep])
        self.PT = sp.csr_matrix(self.P.T)
        self.t_P = time.perf_counter() - t0
        t1 = time.perf_counter()
        cdofs = (3 * cid[H[:, :8]][:, :, None] + np.arange(3)).reshape(op.ne, 24)
        Ac = sp.csr_matrix((nc, nc))
        for s in range(0, op.ne, 2000):
            sl = slice(s, s + 2000)
            if coarse == "galerkin":
                # (M_e P_loc): the Q1 function b, component c, with the fixed fine dofs of element e zeroed, at the Q2 points
                free = op.free_f[(3 * H[sl][:, :, None] + np.arange(3))]                # (e, 27 VTK, c)
                Pm_e = np.einsum("ab,eac->ecab", P_LOC, free)
                dN1 = np.einsum("qad,ecab->ecqbd", _DNQ, Pm_e, optimize=True)          # (e, c, q, b, d)
                gh = np.einsum("ecqbd,eqdi->ecqbi", dN1, op.G[sl], optimize=True)
            elif coarse == "hex8":
                dN8, w8 = _gauss_hex8()
                Xc = op.nodes[H[sl, :8]]                                               # (e, 8, 3)
                J = np.einsum("ebi,qbd->eqid", Xc, dN8)
                det = np.linalg.det(J)
                G8 = np.sqrt(det * w8)[:, :, None, None] * np.linalg.inv(J)
                gh1 = np.einsum("qbd,eqdi->eqbi", dN8, G8)
                gh = np.broadcast_to(gh1[:, None], (gh1.shape[0], 3) + gh1.shape[1:])
            else:
                raise ValueError(f"coarse = {coarse!r}: 'galerkin' or 'hex8'")
            Ac = Ac + _assemble(iso_blocks(gh, op.lam[sl], op.mu[sl]), cdofs[sl], nc)
        self.Ac = sp.csr_matrix(Ac[self.keep][:, self.keep])
        self.t_Ac = time.perf_counter() - t1
        t2 = time.perf_counter()
        if callable(coarse_solver):
            self.solver = coarse_solver(self.Ac)
        elif coarse_solver == "cudss":
            self.solver = _cudss_factor(self.Ac)
        else:
            self.solver = _cholmod_factor(self.Ac)
        self.t_factor = time.perf_counter() - t2
        self.n = len(self.keep)
        self.xp = op.xp
        if op.xp is not np:                                      # P, P^T on the GPU (CuPy); the coarse solve stays on the host
            import cupyx.scipy.sparse as csp
            self.P_x, self.PT_x = csp.csr_matrix(self.P), csp.csr_matrix(self.PT)
        else:
            self.P_x, self.PT_x = self.P, self.PT

    def correct(self, r):
        """P Ac^-1 P^T r."""
        rc = self.PT_x @ r
        if self.xp is np:
            return self.P_x @ self.solver.solve(rc)
        if hasattr(self.solver, "_solve_gpu"):
            # coarse_solver="cudss" on CUDA: the coarse vector stays on the device (gpu_linsolve.Cudss._solve_gpu, CuPy in and out;
            # user, 28 Nov 2026: "We can run on the GPU, the single and 2x2 modules of WB1.0 with 40mm mesh")
            return self.P_x @ self.solver._solve_gpu(rc)
        xc = self.solver.solve(self.xp.asnumpy(rc))              # host round trip of the coarse vector (CHOLMOD)
        return self.P_x @ self.xp.asarray(xc)


# ------------------------------------------------------------------ Chebyshev smoother, p-multigrid, PCG
def lanczos_max(apply, dinv, n, steps=12, seed=0, xp=np):
    """Largest eigenvalue of D^-1 A from `steps` CG iterations on A x = b (b random, Jacobi preconditioner): the Lanczos
    tridiagonal matrix of the CG coefficients, its largest eigenvalue (a lower bound that converges fast)."""
    rng = np.random.default_rng(seed)
    b = xp.asarray(rng.standard_normal(n))
    x = xp.zeros(n)
    r = b.copy()
    z = dinv * r
    p = z.copy()
    rz = float(r @ z)
    al, be = [], []
    for _ in range(steps):
        Ap = apply(p)
        a = rz / float(p @ Ap)
        x += a * p
        r -= a * Ap
        z = dinv * r
        rz2 = float(r @ z)
        b_ = rz2 / rz
        al.append(a)
        be.append(b_)
        p = z + b_ * p
        rz = rz2
    k = len(al)
    T = np.zeros((k, k))
    for i in range(k):
        T[i, i] = 1.0 / al[i] + (be[i - 1] / al[i - 1] if i > 0 else 0.0)
        if i + 1 < k:
            T[i, i + 1] = T[i + 1, i] = np.sqrt(be[i]) / al[i]
    return float(np.linalg.eigvalsh(T).max())


class Chebyshev:
    """Chebyshev iteration of `degree` steps on D^-1 A over [hi / ratio, hi] (hi = safety x the estimated largest eigenvalue), zero
    start: x = p(D^-1 A) D^-1 r, a symmetric operator, so the V-cycle with the same smoother before and after is symmetric."""

    def __init__(self, apply, dinv, lam_max, degree=3, ratio=20.0, safety=1.1):
        self.apply, self.dinv, self.degree = apply, dinv, int(degree)
        self.hi = safety * lam_max
        self.lo = self.hi / ratio

    def __call__(self, r):
        th = 0.5 * (self.hi + self.lo)
        de = 0.5 * (self.hi - self.lo)
        sig = th / de
        rho = 1.0 / sig
        d = (self.dinv * r) / th
        x = d.copy()
        for _ in range(self.degree - 1):
            z = self.dinv * (r - self.apply(x))
            rho1 = 1.0 / (2.0 * sig - rho)
            d = (rho1 * rho) * d + (2.0 * rho1 / de) * z
            x += d
            rho = rho1
        return x


class PMultigrid:
    """Two-level p-multigrid V-cycle Q2 -> Q1 as a preconditioner z = M^-1 r: Chebyshev, coarse correction, Chebyshev."""

    def __init__(self, op: Hex27Operator, degree=3, ratio=20.0, coarse="galerkin", coarse_solver="cholmod", eig_steps=12):
        t0 = time.perf_counter()
        xp = op.xp
        self.op = op
        self.dinv = xp.asarray(1.0 / op.diagonal())
        self.t_diag = time.perf_counter() - t0
        t1 = time.perf_counter()
        self.lam_max = lanczos_max(op.apply, self.dinv, op.n, steps=eig_steps, xp=xp)
        self.t_eig = time.perf_counter() - t1
        self.smooth = Chebyshev(op.apply, self.dinv, self.lam_max, degree=degree, ratio=ratio)
        self.coarse = CoarseQ1(op, coarse=coarse, coarse_solver=coarse_solver)
        self.t_setup = time.perf_counter() - t0

    def __call__(self, r):
        A = self.op.apply
        x = self.smooth(r)
        x += self.coarse.correct(r - A(x))
        x += self.smooth(r - A(x))
        return x


def pcg(apply, b, precond, rtol=1e-8, maxiter=20000, xp=np):
    """Preconditioned CG from x = 0 until ||r|| <= rtol ||b|| (recursive residual). Returns x and a dict (iterations, relres,
    true relative residual, seconds, history of ||r|| / ||b||)."""
    t0 = time.perf_counter()
    bn = float(xp.linalg.norm(b))
    x = xp.zeros_like(b)
    r = b.copy()
    z = precond(r)
    p = z.copy()
    rz = float(r @ z)
    hist = [1.0]
    k = 0
    while k < maxiter:
        Ap = apply(p)
        a = rz / float(p @ Ap)
        x += a * p
        r -= a * Ap
        k += 1
        rel = float(xp.linalg.norm(r)) / bn
        hist.append(rel)
        if rel <= rtol:
            break
        z = precond(r)
        rz2 = float(r @ z)
        p = z + (rz2 / rz) * p
        rz = rz2
    t = time.perf_counter() - t0
    true = float(xp.linalg.norm(b - apply(x))) / bn
    return x, {"iterations": k, "relres": hist[-1], "true_relres": true, "seconds": t, "converged": hist[-1] <= rtol,
               "history": hist}


def jacobi(dinv):
    return lambda r: dinv * r


def clamp_below(nodes, dz=1.0):
    """The fixed-dof mask of all nodes with z < z_min + dz (all three directions)."""
    z = nodes[:, 2]
    fn = np.where(z < z.min() + dz)[0]
    fixed = np.zeros(3 * len(nodes), bool)
    fixed[(3 * fn[:, None] + np.arange(3)).ravel()] = True
    return fixed
