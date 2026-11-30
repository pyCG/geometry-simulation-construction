"""Incremental nonlinear FE driver for the fracture-plastic concrete
:mod:`fesolver.cementitious2`, built on the ten-node tetrahedron of
:mod:`fesolver.elements`.

Small-strain, secant/modified-Newton, load- or displacement-controlled.  The
constitutive point is evaluated at the four Gauss points of every element in one
batched call (``cementitious2.response_batch``), so the global internal force
``f = sum B^T sigma`` and the secant tangent ``K = sum B^T D B`` are assembled
vectorised, chunk by chunk, exactly as the linear ``elements.stiffness`` does.
Textile reinforcement is carried by discrete truss bars **embedded** in the
solid: each bar end is tied to its host tetrahedron through the element shape
functions (Theory of embedded reinforcement), so the bars need no matching
nodes.  ATENA assembles the structural matrix from the secant operator during
localisation for robustness; the same is done here.
"""
from __future__ import annotations

import os
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from . import elements as el
from . import microplane as mpl
from .cementitious2 import Cementitious2, response_batch, response_crack
from . import fracture_plastic as fpm
from . import shell
from . import fe_kernels as fk
from . import fe_struct as fs
from . import krylov as kry


# ------------------------------------------------------ sparse direct solver
try:
    import sksparse.cholmod as _cholmod            # CHOLMOD of SuiteSparse: supernodal Cholesky, parallel through the BLAS
except ImportError:                                 # pragma: no cover
    _cholmod = None
SOLVER = "cholmod" if _cholmod is not None else "superlu"
CHOLMOD_KW = dict(supernodal_mode="supernodal", order="metis")


class _Factor:
    """Factorisation of a symmetric positive definite sparse matrix with ``solve(b)``:
    CHOLMOD when installed (the secant matrix with its regularisation is SPD; ATENA's
    PARDISO plays this part), SuperLU otherwise."""

    def __init__(self, K, sym=True, order=None):
        K = K.tocsc(); self._p = None
        if SOLVER == "cholmod" and sym:
            try:
                self._f = _cholmod.cho_factor(K, **CHOLMOD_KW); self._kind = "cholmod"
                return
            except _cholmod.CholmodError:
                pass
        if order == "metis" and _cholmod is not None:
            # (user, 29 Nov 2026: "yes" to the speed-up of the consistent tangent): the non-symmetric matrix keeps the pattern of
            # the symmetric one, so the METIS nested dissection of |K| + |K|^T (as CHOLMOD orders the secant matrix) replaces
            # SuperLU's COLAMD column ordering; partial pivoting relaxed to 0.1 on the diagonal. Hex27 plate of 32,940 dofs (M1):
            # factor 0.65 s against 1.98 s with COLAMD, nnz(L+U) 16.5 M against 36.9 M, same residual.
            P = (abs(K) + abs(K).T).tocsc()
            self._p = np.asarray(_cholmod.metis(P))
            self._f = spla.splu(K[self._p][:, self._p].tocsc(), permc_spec="NATURAL", diag_pivot_thresh=0.1,
                                options=dict(SymmetricMode=True))
            self._kind = "superlu"
            return
        self._f = spla.splu(K); self._kind = "superlu"

    def solve(self, b):
        if self._p is not None:
            x = np.empty(len(self._p)); x[self._p] = self._f.solve(np.asarray(b)[self._p])
            return x
        x = self._f.solve(b)
        return np.asarray(x).ravel() if self._kind == "cholmod" else x


def _factor(K, sym=True, order=None):
    """``sym=False`` for a non-symmetric matrix (the finite-difference or consistent tangent): SuperLU, with its own COLAMD
    ordering (``order`` None, as before) or the METIS ordering of the symmetric pattern (``order`` "metis")."""
    return _Factor(K, sym, order)


def _ct_gmres(A, b, M, rtol, maxiter):
    """The consistent system A du = b by GMRES, preconditioned by ``M`` (the CHOLMOD factor of the secant matrix of the step);
    returns (du, iterations, converged). No LU of the non-symmetric matrix (user, 29 Nov 2026: "yes")."""
    it = [0]
    op = spla.LinearOperator(A.shape, M, dtype=float)
    try:
        x, info = spla.gmres(A, b, M=op, rtol=rtol, atol=0.0, restart=min(maxiter, 100), maxiter=max(1, maxiter // 100 + 1),
                             callback=lambda r: it.__setitem__(0, it[0] + 1), callback_type="pr_norm")
    except TypeError:                                                       # older SciPy: tol instead of rtol
        x, info = spla.gmres(A, b, M=op, tol=rtol, atol=0.0, restart=min(maxiter, 100), maxiter=max(1, maxiter // 100 + 1),
                             callback=lambda r: it.__setitem__(0, it[0] + 1), callback_type="pr_norm")
    ok = info == 0 and np.all(np.isfinite(x)) and np.linalg.norm(A @ x - b) <= 10 * rtol * np.linalg.norm(b)
    return x, it[0], ok


class _Assembler:
    """Fixed sparsity pattern of a sum of element matrices: the (row, col) pairs are sorted
    once, and every assembly is a bincount of the values into the CSR data array (no
    coo->csr conversion per call)."""

    def __init__(self, rows, cols, n):
        key = rows.astype(np.int64) * n + cols.astype(np.int64)
        uniq, inv = np.unique(key, return_inverse=True)
        self.inv = inv.astype(np.int64); self.n = n; self.nnz = len(uniq)
        r = uniq // n; c = uniq % n
        self.indptr = np.searchsorted(r, np.arange(n + 1)).astype(np.int32)
        self.indices = c.astype(np.int32)

    def __call__(self, vals):
        data = np.bincount(self.inv, weights=vals, minlength=self.nnz)
        return sp.csr_matrix((data, self.indices, self.indptr), shape=(self.n, self.n))


_ASSEMBLERS = {}


# ------------------------------------------------- quadrature rules on the tet
def _keast14():
    """The 14-point rule of degree 5 (Keast 1986, Walkington 2000): points in the
    parent coordinates (zeta_1, zeta_2, zeta_3) and weights summing to one.  Its
    points nearest a face sit at 4.6 % of the height, against 13.8 % for the
    four-point rule, which is what resolves the bending stress gradient and the
    growing crack through a plate one element thick."""
    a, b, w1 = 0.0673422422100983, 0.3108859192633005, 0.1126879257180162
    c, d, w2 = 0.7217942490673264, 0.0927352503108912, 0.0734930431163619
    e, f, w3 = 0.4544962958743506, 0.0455037041256494, 0.0425460207770812
    pts, wts = [], []
    for bary, w in (((a, b, b, b), w1), ((c, d, d, d), w2)):
        for k in range(4):
            L = list(bary[1:]); L.insert(k, bary[0]); pts.append(L[1:]); wts.append(w)
    import itertools
    for idx in itertools.combinations(range(4), 2):
        L = [f] * 4; L[idx[0]] = e; L[idx[1]] = e; pts.append(L[1:]); wts.append(w3)
    return np.array(pts), np.array(wts)


GP14, W14 = _keast14()
RULES = {1: (np.full((1, 3), 0.25), np.ones(1)), 4: (el.GP, np.full(4, 0.25)), 14: (GP14, W14)}   # 1: reduced, for the rank checks


# ------------------------------------------------------------ the element type
#: The solid elements of the nonlinear driver. TET10 (elements.py, the reference and the default), the shell wedges of shell.py and
#: HEX20, the twenty-node serendipity hexahedron of hex20.py on the swept mesh (swept_mesh.py, case "mesher": "swept"). The type is
#: explicit: a caller with hexahedra passes element="HEX20"; without it a ten-node connectivity is TET10 and a 6 k-node one a wedge
#: as before, and a twenty-node connectivity is refused (it used to fall into the wedge branch, shape[1] > 10).
ELEMENTS = ("TET10", "WEDGE", "HEX20", "HEX27")
#: points of a Hex20 rule -> Gauss points per direction: 8 = 2 x 2 x 2 (Hex20R, the reduced rule of C3D20R, the default of the swept
#: mesh), 27 = 3 x 3 x 3 (full; it locks in bending through a 7.5 mm layer, outputs/swept_mesh)
HEX_RULES = {8: 2, 27: 3}


class Hex20NotSupported(ValueError):
    """A feature the nonlinear Hex20 path does not carry (geometric nonlinearity, bolts, contact, mortar ties, hinged plates, the
    push-only beam): refused by name instead of solved wrongly. A ValueError, as the other refusals of the case."""


def element_type(tets, element=None):
    """"TET10", "WEDGE" or "HEX20" of a connectivity: ``element`` when given (checked against the node count), else TET10 for ten
    nodes and WEDGE for the 6 k nodes of shell.py; twenty nodes need element="HEX20"."""
    m = int(np.shape(tets)[1])
    if element is not None:
        e = str(element).upper()
        if e not in ELEMENTS:
            raise ValueError(f"element {element!r}: one of {', '.join(ELEMENTS)}")
        if (e == "TET10" and m != 10) or (e == "HEX20" and m != 20) or (e == "HEX27" and m != 27) or (e == "WEDGE" and (m <= 10 or m % 6)):
            raise ValueError(f"element {e} with {m} nodes per element")
        return e
    if m == 10:
        return "TET10"
    if m == 20:
        raise ValueError("twenty-node elements: pass element='HEX20' (the element type is explicit, not read from the node count)")
    if m == 27:
        raise ValueError("twenty-seven-node elements: pass element='HEX27' (the element type is explicit)")
    return "WEDGE"


def hex_rule(ngp):
    """The Gauss points per direction of a Hex20/Hex27 rule of ``ngp`` points (8 or 27)."""
    if int(ngp) not in HEX_RULES:
        raise ValueError(f"a Hex rule has 8 (2x2x2, Hex20R) or 27 (3x3x3) points, not {ngp}")
    return HEX_RULES[int(ngp)]


def hex_gp_B(nodes, hexes, ngp=8):
    """The B matrices of the Hex20 (ngp=8 or 27) or Hex27 (ngp=27) rule with the Jacobian of every point, in the form
    of shell.gp_B: B (ngp x (T, 6, 3*m)), volumes as ones and weights per point W[g] = det J_g w_g (T,)."""
    nodes = np.asarray(nodes, float); hexes = np.asarray(hexes)
    if hexes.shape[1] == 27:
        from . import hex27 as hx
        ngp = 27 if ngp is None else int(ngp)
    else:
        from . import hex20 as hx
    _, w, dNg = hx._rule(hex_rule(ngp))
    J = hx.jacobians(nodes, hexes, dNg)                          # (T, g, 3, 3)
    det = np.linalg.det(J)
    if (det <= 0).any():
        raise ValueError(f"{int((det <= 0).any(axis=1).sum())} hexahedra with det J <= 0 at a Gauss point")
    Jinv = np.linalg.inv(J)
    B = [hx.B_of(np.einsum("aj,tji->tai", dNg[g], Jinv[:, g])) for g in range(len(w))]
    return B, np.ones(len(hexes)), [det[:, g] * w[g] for g in range(len(w))]


def hex_volumes(nodes, hexes):
    """The volume of every hexahedron (its 3 x 3 x 3 rule, Hex20 or Hex27)."""
    hexes = np.asarray(hexes)
    if hexes.shape[1] == 27:
        from . import hex27 as hx
    else:
        from . import hex20 as hx
    return hx.volumes(np.asarray(nodes, float), hexes)


# ------------------------------------------------------- concrete work split
def concrete_work_split(nodes, tets, u, sig_gp, B, V, W):
    """Work u.f_c of the concrete split by the sign of the principal stresses:
    u.f_c = sum_g w_g V sigma:eps = sum_g w_g V sum_i sigma_i eps'_ii, eps' the strain in the
    principal frame of sigma (the off-diagonal strains do no work there).  Returns
    (tension, compression): the work of the positive and of the negative principal stresses."""
    ue = u[el.element_dofs(tets)]
    wt = wc = 0.0
    iu = np.triu_indices(3)
    for g in range(len(B)):
        e = np.einsum("tij,tj->ti", B[g], ue)
        s = sig_gp[:, g]
        S = np.empty((len(s), 3, 3)); E = np.empty_like(S)
        for (i, j), k in {(0, 0): 0, (1, 1): 1, (2, 2): 2, (0, 1): 3, (1, 2): 4, (0, 2): 5}.items():
            S[:, i, j] = S[:, j, i] = s[:, k]
            E[:, i, j] = E[:, j, i] = e[:, k] * (1.0 if i == j else 0.5)      # engineering shear -> tensor
        lam, Q = np.linalg.eigh(S)
        ep = np.einsum("tki,tkl,tli->ti", Q, E, Q)                            # diag of Q^T E Q
        w = V * W[g]
        wt += float((w * (np.maximum(lam, 0.0) * ep).sum(1)).sum())
        wc += float((w * (np.minimum(lam, 0.0) * ep).sum(1)).sum())
    return wt, wc


# --------------------------------------------------------------- crack band
ENH_ITER, ENH_TOL = 4, 0.02     # the local iterations of the enhanced thickness strain and the sigma_z left [MPa]


def element_bands(nodes, tets, element=None):
    """Characteristic crack/crush band per element: the cube root of the
    tetra volume, a size-objective length for the softening laws; of a wedge its
    plan size (shell.bands).

    HEX20: L_t = V^(1/3), the same rule. (6 V_tet)^(1/3) is the edge of the cube that six such tetrahedra fill (a cube of edge a
    splits into six tetrahedra of a^3 / 6 each), i.e. the edge of the cube of the element's volume per cube cell; a hexahedron is
    that cell itself, so its band is the edge of the cube of its own volume, V^(1/3). A cube meshed either way gets the same band
    a. Volume-based, per element, the same value at all its Gauss points (Bazant and Oh 1983), as for the tetrahedra."""
    if element_type(tets, element) in ("HEX20", "HEX27"):
        return np.cbrt(np.abs(hex_volumes(nodes, tets)))
    if np.asarray(tets).shape[1] > 10:
        return shell.bands(nodes, tets)
    _, _, V = el.jacobians(np.asarray(nodes, float), np.asarray(tets))
    return np.cbrt(np.abs(V) * 6.0)                 # ~ representative edge length


BANDS = ("element", "point")


def point_bands(V, W):
    """The crack band of every Gauss point, (T, ngp): the cube root of the point's own volume, its weight times det J,
    h_g = (w_g det J_g)^(1/3) (user, 28 Nov 2026: "crack band per Gauss point for Hex27"). ``V``, ``W`` as _gp_B gives them
    (hexahedra: V ones, W[g] = det J_g w_g). A point that softens alone then dissipates G_F over its own share of the element,
    not over the whole element: the band follows the size of the points, as the element band follows the size of the elements.
    With the projected band of the law (Cementitious2 band="projected") the element's corners are shrunk by (V_g / V_e)^(1/3)
    before their extent along the crack normal is taken (internal_and_tangent)."""
    return np.cbrt(np.abs(np.stack([np.asarray(V, float) * W[g] for g in range(len(W))], axis=1)))


class _Memo:
    """The last results of the law at the points of a mesh, by the displacement, the history and the switches they were
    computed with. Within an increment the same state is asked for more than once: the trial of the line search that is
    accepted is the iterate of the next iteration, and the converged iterate is the state that is committed. The law is
    then not evaluated again; the forces and the element matrices are assembled from its stored stresses and matrices."""

    def __init__(self, size=4):
        self.size, self.items = size, []

    def get(self, u, state, freeze, tangent, want):
        for u0, st0, fz0, tg0, res in self.items:
            if st0 is state and fz0 == freeze and tg0 == tangent and (not want or res[1] is not None) and np.array_equal(u0, u):
                return res
        return None

    def put(self, u, state, freeze, tangent, res):
        self.items.append((np.array(u), state, freeze, tangent, res))
        del self.items[:-self.size]


# ----------------------------------------------- continuum force and tangent
def _gp_B(nodes, tets, ngp=4, element=None):
    """Pre-compute the B matrices of the ``ngp``-point rule and the volumes; ``ngp`` of
    wedges is a rule of shell.py, "3x9s"; of HEX20 8 (2x2x2) or 27 (3x3x3), with the Jacobian per point (hex_gp_B)."""
    if element_type(tets, element) in ("HEX20", "HEX27"):
        return hex_gp_B(nodes, tets, 27 if element_type(tets, element) == "HEX27" else ngp)
    if np.asarray(tets).shape[1] > 10:
        return shell.gp_B(nodes, tets, ngp)
    _, Jinv, V = el.jacobians(nodes, tets)
    pts, wts = RULES[ngp]
    B = [el.B_matrices(el.tet10_dN(xi), Jinv) for xi in pts]   # ngp x (T,6,30)
    return B, V, wts


def _split(r, k, T):
    """The result (sig, D, upd) of one call of the law on k points of T elements, stacked point by point, as k results."""
    sig, D, upd = r
    return [(sig[j * T:(j + 1) * T], None if D is None else D[j * T:(j + 1) * T],
             {q: v[j * T:(j + 1) * T] for q, v in upd.items()}) for j in range(k)]


class Elastic:
    """A linear elastic solid for the nonlinear driver (the checks of the geometric nonlinearity: with it the material is linear
    and every nonlinearity is the geometry's). Isotropic, E [MPa], nu; S = D E in a run with geometry="nonlinear"."""

    def __init__(self, E, nu=0.2):
        self.E, self.nu = float(E), float(nu)


# ------------------------------------------------- geometric nonlinearity (Total Lagrangian)
def _dNdX(Bg):
    """dN_a/dX_j (T, n, 3) of one Gauss point, read back from its linear B matrix (elements.B_matrices)."""
    return np.stack([Bg[:, 0, 0::3], Bg[:, 1, 1::3], Bg[:, 2, 2::3]], axis=2)


def green_lagrange(Bg, ue):
    """The kinematics of the Total Lagrangian formulation at one Gauss point of every element (Bathe, Finite Element Procedures,
    Sec. 6.2.3; Belytschko, Liu, Moran, Nonlinear Finite Elements, Sec. 4.4).

    F = I + grad_X u, the Green-Lagrange strain E = (F^T F - I)/2 in the Voigt order of elements.B_matrices (xx, yy, zz, and the
    engineering shears 2E_xy, 2E_yz, 2E_xz), and the strain-displacement matrix B_NL of dE = B_NL du:
        dE_jj = sum_i F_ij dN_a/dX_j du_ai,   2 dE_jk = sum_i (F_ij dN_a/dX_k + F_ik dN_a/dX_j) du_ai.
    With u = 0 it is the linear B and E the small strain. Returns (E (T, 6), B_NL (T, 6, 3n), G = dN/dX (T, n, 3))."""
    G = _dNdX(Bg)
    T_, n_ = G.shape[0], G.shape[1]
    H = np.einsum("tai,taj->tij", ue.reshape(T_, n_, 3), G)                    # grad_X u
    F = H + np.eye(3)
    C = np.einsum("tki,tkj->tij", F, F)
    E = np.stack([0.5 * (C[:, 0, 0] - 1), 0.5 * (C[:, 1, 1] - 1), 0.5 * (C[:, 2, 2] - 1), C[:, 0, 1], C[:, 1, 2], C[:, 0, 2]], axis=1)
    BN = np.empty((T_, 6, 3 * n_))
    for i in range(3):
        Fi = F[:, i, :]                                                         # F_ij, j = 0..2
        BN[:, 0, i::3] = Fi[:, 0, None] * G[:, :, 0]
        BN[:, 1, i::3] = Fi[:, 1, None] * G[:, :, 1]
        BN[:, 2, i::3] = Fi[:, 2, None] * G[:, :, 2]
        BN[:, 3, i::3] = Fi[:, 0, None] * G[:, :, 1] + Fi[:, 1, None] * G[:, :, 0]
        BN[:, 4, i::3] = Fi[:, 1, None] * G[:, :, 2] + Fi[:, 2, None] * G[:, :, 1]
        BN[:, 5, i::3] = Fi[:, 0, None] * G[:, :, 2] + Fi[:, 2, None] * G[:, :, 0]
    return E, BN, G


def _stress_tensor(sig):
    """(T, 6) Voigt (xx, yy, zz, xy, yz, xz) -> (T, 3, 3)."""
    S = np.empty((len(sig), 3, 3))
    S[:, 0, 0], S[:, 1, 1], S[:, 2, 2] = sig[:, 0], sig[:, 1], sig[:, 2]
    S[:, 0, 1] = S[:, 1, 0] = sig[:, 3]; S[:, 1, 2] = S[:, 2, 1] = sig[:, 4]; S[:, 0, 2] = S[:, 2, 0] = sig[:, 5]
    return S


def green_strains(nodes, tets, u, ngp=4):
    """The Green-Lagrange strains (T, ngp, 6) of a displacement, as elements.gauss_strains gives the small strains (the strain
    maps of a geometrically nonlinear run: the small strain of a rotation of 0.05 rad is 1.3e-3, ten times the cracking strain)."""
    B, _, _ = _gp_B(np.asarray(nodes, float), np.asarray(tets), ngp)
    ue = np.asarray(u, float)[el.element_dofs(np.asarray(tets))]
    return np.stack([green_lagrange(Bg, ue)[0] for Bg in B], axis=1)


def nodal_rotation(nodes, tets, u, which=None):
    """The rotation R (N or len(which), 3, 3) of the material at the nodes: F at the centroid of every element, averaged over the
    elements of a node, and its polar decomposition F = R U (R = W V^T of the SVD F = W S V^T). The normals of the interface rows
    and of the follower members turn with it."""
    nodes = np.asarray(nodes, float); tets = np.asarray(tets)
    if tets.shape[1] == 20:
        raise Hex20NotSupported("nodal_rotation (the geometric nonlinearity) is implemented for the TET10 solid only, not for HEX20")
    _, Jinv, _ = el.jacobians(nodes, tets)
    Bc = el.B_matrices(el.tet10_dN(np.full(3, 0.25)), Jinv)
    G = _dNdX(Bc)
    ue = np.asarray(u, float)[el.element_dofs(tets)]
    H = np.einsum("tai,taj->tij", ue.reshape(len(tets), -1, 3), G)
    N = len(nodes)
    Fn = np.zeros((N, 3, 3)); cnt = np.zeros(N)
    for a in range(tets.shape[1]):
        np.add.at(Fn, tets[:, a], H); np.add.at(cnt, tets[:, a], 1.0)
    sel = np.arange(N) if which is None else np.asarray(which, int)
    Fs = Fn[sel] / np.maximum(cnt[sel], 1.0)[:, None, None] + np.eye(3)
    Wm, _, Vt = np.linalg.svd(Fs)
    Rm = Wm @ Vt
    bad = np.linalg.det(Rm) < 0
    if bad.any():
        Wm[bad, :, -1] *= -1; Rm[bad] = Wm[bad] @ Vt[bad]
    return Rm


def internal_and_tangent(nodes, tets, u, mat, Lt, B=None, V=None, want_K=True, state=None, freeze=False, W=None, tangent="secant", memo=None, gnl=False,
                         ksig="full", element=None, sink=None):
    """Return (f_int (3N,), K (CSR) or None, sig_gp (T,4,6)) and, when a
    ``state`` dict {kt (T,4), kc (T,4)} is given, the trial state as a fourth
    value.  ``u`` global displacement (3N,).  ``want_K="elements"`` returns the element matrices
    (T, m, m) in place of the assembled matrix (fesolver/fe_struct.py assembles them with the rest).  ``memo`` (a
    :class:`_Memo`, tetrahedra with the secant matrix only) keeps the results of the law for the states asked again.

    ``gnl``: geometric nonlinearity, the Total Lagrangian formulation (:func:`green_lagrange`): the law takes the Green-Lagrange
    strain E and gives the second Piola-Kirchhoff stress S (the laws are small-strain laws: fine for concrete, whose strains stay
    small while the structure turns), f = sum w V B_NL^T S, K = sum w V (B_NL^T D B_NL + K_sigma) with the initial-stress matrix
    K_sigma[(a,i),(b,i)] = dN_a/dX . S . dN_b/dX. sig_gp holds S. TET10 only; the wedges and the enhanced thickness strain refuse it.
    ``ksig``: "full" the initial-stress matrix as it is (the consistent tangent), "positive" its positive part per element (the
    eigenvalues of the 10 x 10 matrix dN S dN^T clipped at zero: compressed elements no longer make the matrix indefinite, so CHOLMOD
    factorises it; the residual is exact either way, only the iteration changes), "none" without it.

    ``element``: None (TET10 or the wedges, by their node count, as before) or "HEX20" (the swept mesh): B, V, W of hex_gp_B (8 or 27
    points, W[g] = det J_g w_g per element), the state arrays (T, ngp, ...), the projected band from the eight corners, the
    assembler cached under its own key; gnl refused (Hex20NotSupported)."""
    nodes = np.asarray(nodes, float); tets = np.asarray(tets)
    etype = element_type(tets, element)
    if gnl and etype in ("HEX20", "HEX27"):
        raise Hex20NotSupported("the geometric nonlinearity (geometry='nonlinear') is implemented for the TET10 solid only, not for the swept HEX20/HEX27 mesh")
    as_elements = isinstance(want_K, str); want_K = bool(want_K)
    if B is None:
        if etype == "HEX27":
            B, V, W = _gp_B(nodes, tets, 27, element)
        elif etype == "HEX20":
            B, V, W = _gp_B(nodes, tets, 8, element)
        else:
            B, V, W = _gp_B(nodes, tets)
    if W is None:
        W = np.full(len(B), 1.0 / len(B))
    ngp = len(B)
    if sink is not None and (gnl or getattr(B, "fibres", None) is not None or not fk.FAST or ngp <= 1):
        sink = None                                 # FE_DEVICE=gpu (fesolver/gpu_newton.py) covers the batched point loop only
    T = len(tets); n = 3 * len(nodes)
    dofs = el.element_dofs(tets)
    ue = u[dofs]                                    # (T,m)
    m_e = dofs.shape[1]
    Xe_all = nodes[tets[:, :4]] if getattr(mat, "band", "projected") == "projected" and tets.shape[1] == 10 else None   # corners: the projected element size (ATENA Fig. 2-20)
    if etype in ("HEX20", "HEX27") and getattr(mat, "band", "projected") == "projected":
        Xe_all = nodes[tets[:, :8]]                                 # the eight corners of the hexahedron: its size projected into the crack direction
    f = np.zeros(n)
    sig_gp = np.zeros((T, ngp, 6))
    Ke = np.zeros((T, m_e, m_e)) if (want_K and sink is None) else None
    Kdev = None                                     # FE_DEVICE=gpu: the blocks of the concrete on the device
    per_point = np.ndim(Lt) == 2                    # the band of every Gauss point (solve's band="point"): Lt (T, ngp)
    if per_point:
        if np.shape(Lt) != (T, ngp):
            raise ValueError(f"a band per Gauss point has the shape (elements, points) = ({T}, {ngp}), not {np.shape(Lt)}")
        # FE_DEVICE=gpu: the device laws take the band of every point as well (gpu_c2 Lt_pt/sc_pt, gpu_m7 h per point; user, 28 Nov
        # 2026: "the whole simulation need to run on two versions, complete on CPU or complete on GPU")
        Lt = np.asarray(Lt, float)
        # the projected band of a point: the element's corners shrunk by the point's share of the element, (V_g / V_e)^(1/3), so the
        # extent along the crack normal is the element's extent times that share (user, 28 Nov 2026: "crack band per Gauss point")
        Ve = np.sum([V * W[g] for g in range(ngp)], axis=0)
        pt_scale = Lt / np.cbrt(np.abs(Ve))[:, None]
    else:
        Lt = np.broadcast_to(np.asarray(Lt, float), (T,))
    mat_all, Lt_all = mat, Lt
    new_state = None if state is None else dict(kt=np.empty((T, ngp, 3)), kc=np.empty((T, ngp, 3)),
                                                  frame=np.empty((T, ngp, 3, 3)), has=np.empty((T, ngp), bool))
    if state is not None and state.get("own"):
        new_state = {k: (np.empty_like(v) if isinstance(v, np.ndarray) else v) for k, v in state.items()}
    if new_state is not None and state is not None and "ez" in state:
        new_state["ez"] = np.empty_like(state["ez"])
    def law(g, eps, want=want_K):
        """Stress, tangent and history of the point g at the strain eps, the history of the step untouched. ``g`` a list of points: eps
        (len(g) T, 6) stacked point by point, one call of the law for all of them (fesolver/fe_kernels.py), the results stacked alike."""
        k = 1 if np.ndim(g) == 0 else len(g)
        mat = mat_all if k == 1 else fk.tiled(mat_all, T, k)
        Lt = Lt_all if k == 1 else np.concatenate([Lt_all] * k)
        Xe = Xe_all if (k == 1 or Xe_all is None) else np.concatenate([Xe_all] * k)
        T_ = T * k
        def at(a):                                  # the history of the points g, stacked point by point
            return a[:, g] if k == 1 else np.concatenate([a[:, j] for j in g], axis=0)
        if per_point:                               # band="point": the bands (and the projected corners) of the points g
            Lt = at(Lt_all)
            if Xe_all is not None:
                Xe = Xe_all * pt_scale[:, g, None, None] if k == 1 else np.concatenate([Xe_all * pt_scale[:, j, None, None] for j in g], axis=0)
        upd = {}
        if sink is not None and k > 1 and getattr(sink, "law_on_device", lambda: True)():
            # FE_DEVICE=gpu: a law without a device kernel is an error, not a silent CPU law (FE_DEVICE_LAW=cpu places the law on the
            # host on purpose)
            on_dev = (isinstance(mat_all, mpl.M7) and sink.m7_supported(mat_all)) or (state is not None and sink.c2_supported(mat_all, want and tangent == "consistent", tangent))
            if not on_dev:
                raise ValueError(f"FE_DEVICE=gpu: the law {type(mat_all).__name__} (tangent {tangent!r}"
                                 + (", without history" if state is None else "") + ") has no device kernel; run it with FE_DEVICE=cpu "
                                 "(or FE_DEVICE_LAW=cpu to place the law on the host on purpose)")
        if isinstance(mat, Elastic):
            De = el.D_iso(mat.E, mat.nu)
            sig = eps @ De.T; D = np.broadcast_to(De, (T_, 6, 6)) if want else None
            if state is not None and not state.get("own"):
                upd.update(kt=np.zeros((T_, 3)), kc=np.zeros((T_, 3)), frame=np.broadcast_to(np.eye(3), (T_, 3, 3)), has=np.zeros(T_, bool))
            return sig, D, upd
        if isinstance(mat, mpl.M7):
            if state is None:
                D = np.broadcast_to(mpl.elastic_matrix(mat), (T_, 6, 6)); sig = np.einsum("ij,tj->ti", mpl.elastic_matrix(mat), eps)
            else:
                st_g = {q: at(state[q]) for q in ("eps0", "sN", "sL", "sM", "eN_pos", "eN_neg", "sV", "zeta", "e3", "e1")}
                if sink is not None and k > 1 and sink.m7_supported(mat_all):
                    # FE_DEVICE=gpu, stage 3: the same law on the device (fesolver/gpu_m7.py)
                    sig, D, u_ = sink.response_m7(eps, st_g, mat, h=Lt, want_D=want)
                else:
                    sig, D, u_ = mpl.response_m7(eps, st_g, mat, h=Lt, want_D=want)
                    if want and tangent == "consistent":
                        # (user, 29 Nov 2026: "why do we use secant and not consistent tangent?", "focus on the M7"): the algorithmic
                        # tangent of the M7 update by forward-mode AD (fesolver/m7_tangent.py) in place of the secant; the stress and the
                        # history of the compiled update as before. Before, tangent="consistent" gave M7 its secant matrix.
                        from . import m7_tangent as m7t
                        D = m7t.tangent_m7(eps, st_g, mat, h=Lt)[1]
                upd.update(u_)
                upd["kt"] = np.repeat(u_["eN_pos"].max(1)[:, None], 3, 1)
                upd["kc"] = np.repeat(u_["eN_neg"].min(1)[:, None], 3, 1)
                if want and D is None:
                    D = np.broadcast_to(mpl.elastic_matrix(mat), (T_, 6, 6))
        elif isinstance(mat, fpm.FracturePlastic) and state is not None:
            # ATENA's fracture-plastic point (Rankine fracture + Menetrey-Willam plasticity, Algorithm 2)
            st_g = {q: at(state[q]) for q in ("eps", "ep", "kap", "kt", "frame", "has")}
            sig, D, u_, _ = fpm.response_fp(eps, st_g, mat, L=Lt, Xe=Xe, want_D=want)
            upd.update(u_)
            upd["kc"] = np.repeat(u_["kap"][:, None], 3, 1)
        elif state is None:
            sig, D = response_batch(eps, mat, Lt, Lt)
        elif sink is not None and k > 1 and sink.c2_supported(mat_all, want and tangent == "consistent", tangent):
            # FE_DEVICE=gpu, stage 2: the same law on the device (fesolver/gpu_c2.py), the arrays per element untiled
            pts = dict(Lt_pt=Lt, sc_pt=at(pt_scale) if Xe_all is not None else None) if per_point else {}   # band="point"
            sig, D, ktn, kcn, frn, hsn = sink.response_crack(eps, mat_all, Lt_all, Xe_all, at(state["frame"]), at(state["has"]),
                                                             at(state["kt"]), at(state["kc"]), freeze=freeze,
                                                             ft=getattr(mat_all, "ft_elem", None), sr=getattr(mat_all, "sr_elem", None),
                                                             want=want, **pts)
            upd.update(kt=ktn, kc=kcn, frame=frn, has=hsn)
        else:
            sig, D, ktn, kcn, frn, hsn = response_crack(eps, mat, Lt, Lt, at(state["frame"]), at(state["has"]),
                                                        at(state["kt"]), at(state["kc"]), freeze=freeze,
                                                        ft=getattr(mat, "ft_elem", None), Xe=Xe,
                                                        consistent=(want and tangent == "consistent"), sr=getattr(mat, "sr_elem", None))
            upd.update(kt=ktn, kc=kcn, frame=frn, has=hsn)
            if want and tangent == "fd" and not freeze:
                # consistent tangent by finite differences of the implicit stress update (non-symmetric; it
                # carries the negative slope of the softening, which the secant does not), clipped to the
                # elastic magnitude across the thresholds of the law
                h = 1e-6
                D = np.empty((T_, 6, 6))
                for j in range(6):
                    e2 = eps.copy(); e2[:, j] += h
                    s2 = response_crack(e2, mat, Lt, Lt, at(state["frame"]), at(state["has"]), at(state["kt"]), at(state["kc"]),
                                        freeze=False, ft=getattr(mat, "ft_elem", None), Xe=Xe, sr=getattr(mat, "sr_elem", None))[0]
                    D[:, :, j] = (s2 - sig) / h
                dmax = mat.E * (1 - mat.nu) / ((1 + mat.nu) * (1 - 2 * mat.nu))
                D = np.clip(D, -dmax, dmax)
        return sig, D, upd

    def commit(g, sig, upd):
        sig_gp[:, g, :] = sig
        if new_state is not None:
            for k, v in upd.items():
                new_state[k][:, g] = v

    def assemble(g, sig, D):
        nonlocal Ke
        Bg = BN[g] if gnl else B[g]; w = V * W[g]
        f_e = (w[:, None]) * (Bg.transpose(0, 2, 1) @ sig[:, :, None])[:, :, 0]       # (T,m)
        np.add.at(f, dofs.ravel(), f_e.ravel())
        if D is not None and want_K:
            Ke += (w[:, None, None]) * (np.transpose(Bg, (0, 2, 1)) @ (D @ Bg))      # B^T D B as batched matmuls (BLAS)
            if gnl and ksig != "none":                                               # the initial-stress matrix, the same on the three components
                gab = np.einsum("tak,tkl,tbl->tab", GG[g], _stress_tensor(sig), GG[g]) * w[:, None, None]
                if ksig == "positive":
                    lam_, Q_ = np.linalg.eigh(gab)
                    gab = np.einsum("tak,tk,tbk->tab", Q_, np.maximum(lam_, 0.0), Q_)
                for i in range(3):
                    Ke[:, i::3, i::3] += gab

    fibres = getattr(B, "fibres", None)
    BN = GG = EE = None
    if gnl:
        if tets.shape[1] != 10 or fibres is not None:
            raise ValueError("the geometric nonlinearity is implemented for the TET10 solid only (not the wedges, not the enhanced thickness strain)")
        BN, GG, EE = [], [], []
        for Bg in B:
            E_, BN_, G_ = green_lagrange(Bg, ue)
            EE.append(E_); BN.append(BN_); GG.append(G_)
    strain_of = (lambda g: EE[g]) if gnl else (lambda g: np.einsum("tij,tj->ti", B[g], ue))
    if fibres is None and fk.FAST and ngp > 1:
        # all the points in one call of the law, the results split again point by point (fesolver/fe_kernels.py)
        gs = list(range(ngp))
        keep = memo is not None and state is not None and tangent == "secant"
        res = memo.get(u, state, freeze, tangent, want_K) if keep else None
        if res is None:
            if sink is None:
                eps_all = np.concatenate([strain_of(g) for g in gs], axis=0)
            else:
                eps_all = sink.strains(u)           # FE_DEVICE=gpu: the strains of all points from the device
            res = law(gs, eps_all)
            if keep:
                memo.put(u, state, freeze, tangent, res)
        parts = _split(res, ngp, T)
        if sink is None:
            for g, (sig, D, upd) in zip(gs, parts):
                commit(g, sig, upd); assemble(g, sig, D)
        else:                                       # FE_DEVICE=gpu: the internal force and the blocks of B^T D B on the device
            for g, (sig, D, upd) in zip(gs, parts):
                commit(g, sig, upd)
            sigs = [p[0] for p in parts]
            Ds = [p[1] for p in parts] if want_K else None
            f, Kdev = sink.assemble(sigs, Ds)
    elif fibres is None:
        for g in range(ngp):
            eps = strain_of(g)                          # (T,6): the small strain, or E of the Total Lagrangian formulation
            sig, D, upd = law(g, eps)
            commit(g, sig, upd); assemble(g, sig, D)
    else:
        # the enhanced thickness strain (shell.py): per fibre the strains alpha_j of its points, zero in the weighted mean, so that sigma_z is constant along it
        m_p, n_t = fibres
        for p in range(m_p):
            gs = [q * m_p + p for q in range(n_t)]
            ec = [np.einsum("tij,tj->ti", B[g], ue) for g in gs]
            w = np.stack([V * W[g] for g in gs], axis=1)                              # (T,n)
            al = np.zeros((T, n_t)) if state is None or "ez" not in state else np.stack([state["ez"][:, g] for g in gs], axis=1)
            for it in range(ENH_ITER + 1):
                res = []
                if fk.FAST:                                                           # the points of the fibre in one call (fesolver/fe_kernels.py)
                    e = np.concatenate(ec, axis=0); e[:, 2] += al.T.ravel()
                    res = _split(law(gs, e, want=True), n_t, T)
                else:
                    for j, g in enumerate(gs):
                        e = ec[j].copy(); e[:, 2] += al[:, j]
                        res.append(law(g, e, want=True))
                sz = np.stack([r[0][:, 2] for r in res], axis=1); dz = np.maximum(np.stack([r[1][:, 2, 2] for r in res], axis=1), 1e-3 * mat.E)
                wbar = (w / dz).sum(1); c = (w * sz / dz).sum(1) / wbar
                if it == ENH_ITER or (state is None and it == 0):
                    break
                d = (sz - c[:, None]) / dz
                if np.abs(d * dz).max() < ENH_TOL:
                    break
                al -= d
            v = np.zeros((T, m_e)) if want_K else None; v_t = np.zeros((T, m_e)) if want_K else None   # left and right: a consistent tangent is not symmetric
            for j, g in enumerate(gs):
                sig, D, upd = res[j]
                if new_state is not None and "ez" in new_state:
                    upd = dict(upd, ez=al[:, j])
                commit(g, sig, upd)
                if want_K:
                    Dc = D - D[:, :, 2, None] * D[:, 2, None, :] / dz[:, j, None, None]      # sigma_z released at the point
                    assemble(g, sig, Dc)
                    v += (w[:, j, None] / dz[:, j, None]) * (B[g].transpose(0, 2, 1) @ D[:, :, 2, None])[:, :, 0]
                    v_t += (w[:, j, None] / dz[:, j, None]) * (B[g].transpose(0, 2, 1) @ D[:, 2, :, None])[:, :, 0]
                else:
                    assemble(g, sig, None)
            if want_K:
                Ke += np.einsum("ti,tj->tij", v, v_t) / wbar[:, None, None]           # the mean thickness strain of the fibre, on the nodes
    K = None
    if want_K and sink is not None:
        K = Kdev                                    # FE_DEVICE=gpu: gpu_newton.DeviceBlocks
    elif want_K and as_elements:
        K = Ke
    elif want_K:
        key = ({"HEX20": "hex20", "HEX27": "hex27"}.get(etype, "tet"), m_e, n, T, int(tets[0, 0]), int(tets[-1, -1]), int(tets[T // 2, 3]))
        asm = _ASSEMBLERS.get(key)
        if asm is None:
            rows = np.repeat(dofs, m_e, axis=1).ravel()
            cols = np.tile(dofs, (1, m_e)).ravel()
            asm = _ASSEMBLERS[key] = _Assembler(rows, cols, n)
        K = asm(Ke.ravel())
    if state is None:
        return f, K, sig_gp
    return f, K, sig_gp, new_state


# ----------------------------------------------------- embedded reinforcement
class Reinforcement:
    """Rovings embedded in the tet mesh as truss pieces.  ``bars`` is a list of
    (p0, p1, area, kind); every segment is cut into pieces no longer than ``step``
    [mm], each piece tied to the ten nodes of its host tetrahedron by the
    element's shape functions at its two ends, as ATENA ties an embedded bar
    node to its master element (``tie="linear"``: the four corners by the
    barycentric weights; a single chord between two far ends would leave the
    elements in between unreinforced).  The uniaxial law is the
    ATENA CCReinforcement one with COMPRESSION 0: tension-only, linear up to the
    yield strain, a plateau after.  All pieces are handled as arrays: the axial
    strain is ``S . t . u`` over the tied nodes of both ends with the signed weights
    ``S`` (-w at end 0, +w at end 1), the force scatters with the same weights,
    and the tangent is ``k S_a S_b t_i t_j`` with ``k = A dsigma/de / L`` of the
    current state (``elastic=True`` gives the full elastic truss for the initial
    stiffness)."""

    def __init__(self, nodes, tets, bars, E_r, f_y, eps_y, step=10.0, eps_u=None, residual=0.01, tp=None, implicit_rupture=True, tie="quadratic", element=None,
                 pieces="step", rupture_w=0.0, bond="perfect", bond_law=None, outside="tie", outside_tol=1.0, compression="soft"):
        """``bond``: "perfect" (the runs of before: every piece strain from the displacement of its host) or "slip" (user, 28 Nov
        2026: "path following + crack band per Gauss point + roving bond-slip"): the roving gets its own nodes at the piece ends,
        merged where pieces of one roving meet, each with one dof, the slip s along the roving (u_roving = u_host + s t: the
        transverse directions stay tied), and the bond ``bond_law`` (:class:`BondLaw`) between roving and host at every roving node
        over its tributary length; the slip dofs are placed by :meth:`attach` (nonlinear.solve calls it).
        ``eps_u``: rupture strain (default just past ``eps_y``: the ATENA
        CCReinforcement law of the deck drops to 1 % right after f_ru, and the
        identified f_ru of the coupons is the rupture stress); a piece whose strain
        exceeded it at a committed step is broken for good (``residual`` x E_r e).
        ``tie``: "quadratic" ties each piece end to the ten nodes of its host
        tetrahedron with the element's shape functions (ATENA's embedding, the
        default), "linear" to the four corners with the barycentric weights.
        ``element`` "HEX20": the hosts are hexahedra of the swept mesh, found by the inverse isoparametric map (hex_hosts: Newton on
        x(xi) = sum N_a(xi) X_a), each piece end tied to the twenty nodes by the Hex20 shape functions N_a(xi) ("linear": the eight
        corners by the trilinear functions); ``host_info`` reports how every point found its host."""
        self.E_r, self.f_y, self.eps_y = E_r, f_y, eps_y
        etype = element_type(tets, element)
        self.tie = tie; nn = 10 if tie == "quadratic" else 4
        if etype == "HEX20":
            nn = 20 if tie == "quadratic" else 8
        elif etype == "HEX27":
            nn = 27 if tie == "quadratic" else 8
        elif np.asarray(tets).shape[1] > 10:                   # a wedge: its own shape functions, all its nodes
            nn = np.asarray(tets).shape[1]
        self.eps_u = eps_y * 1.01 if eps_u is None else eps_u
        # ATENA's multilinear law is a function of the total strain, evaluated at every iterate: a piece past
        # eps_u carries the residual within the step (the rupture cascades within the step); with
        # implicit_rupture=False the drop waits for the commit (one generation of ruptures per step)
        self.implicit_rupture = implicit_rupture
        self.residual = residual
        #: bond tau_b p [N/mm] of the band chord (None = perfect bond): across a crack the
        #: roving strain spreads over the transfer length, so the roving stress at the crack
        #: grows with the square root of the opening w = e L_p (rigid-plastic bond, the
        #: tension chord of the identification): eps_max = min(e, sqrt(tp L_p e / (E_r A_r)))
        self.tp = tp
        nodes = np.asarray(nodes, float); tets = np.asarray(tets)
        self.n = 3 * len(nodes)
        T_, L_, A_, S_, D_ = [], [], [], [], []
        E0_, E1_, K_ = [], [], []                              # the two ends of every piece (the roving nodes of bond="slip"), weft or not
        from scipy.spatial import cKDTree
        if pieces not in ("step", "host"):
            raise ValueError(f"roving pieces 'step' or 'host', not {pieces!r}")
        if pieces == "host" and etype not in ("HEX20", "HEX27"):
            raise ValueError("roving pieces 'host' (both ends in one element) are implemented on the swept Hex20/Hex27 mesh only")
        self.pieces = pieces
        if etype in ("HEX20", "HEX27") and pieces == "host":     # pieces cut at the faces of the mesh (fesolver/hex_embed.py, 21 Nov 2026)
            from .hex_embed import host_pieces
            t_, L_h, A_h, S_h, D_h, self.host_info = host_pieces(nodes, tets, list(bars), step, quadratic=(nn > 8))
            self.host_info["pieces_mode"] = "host"
            self.piece_mid, self.piece_weft = self.host_info.pop("mid"), self.host_info.pop("weft")
            self.piece_w0 = self.host_info.pop("w0", None)       # N(xi_0) of every piece: its first end is piece_w0 . U, its second that + S . U
            T_, L_, A_ = list(t_), list(L_h), list(A_h)
            E0_ = list(self.piece_mid - 0.5 * np.asarray(L_h)[:, None] * np.asarray(t_)); E1_ = list(self.piece_mid + 0.5 * np.asarray(L_h)[:, None] * np.asarray(t_))
            K_ = list(np.asarray(self.piece_weft, bool))
            S_, D_ = list(S_h), list(D_h)
            bars = ()
            if outside not in ("tie", "drop"):
                raise ValueError(f"outside is 'tie' or 'drop', not {outside!r}")
            if outside == "drop" and len(L_):
                # outside="drop" (28 Nov 2026, the stall of the WB1.0 quarter): a piece with an end outside the solid (the package's
                # roving grid cuts the corners at the ridges) is tied to the nearest face, up to 12 mm from where it lies: a short stiff
                # truss between points it does not join. Those pieces (an end tied more than outside_tol [mm] away) are left out.
                Xh = nodes[np.asarray(D_h)[:, :np.asarray(S_h).shape[1]] // 3]
                w0 = np.asarray(self.piece_w0)
                q0 = np.einsum("pa,pai->pi", w0, Xh); q1 = np.einsum("pa,pai->pi", w0 + np.asarray(S_h), Xh)
                err = np.maximum(np.linalg.norm(q0 - np.asarray(E0_), axis=1), np.linalg.norm(q1 - np.asarray(E1_), axis=1))
                keep = err <= float(outside_tol)
                self.host_info.update(dropped_outside=int((~keep).sum()), dropped_length=float(np.asarray(L_h)[~keep].sum()),
                                      dropped_share=float(np.asarray(L_h)[~keep].sum() / max(np.sum(L_h), 1e-30)))
                pick = lambda a: [a[i] for i in np.flatnonzero(keep)]                                    # noqa: E731
                T_, L_, A_, E0_, E1_, K_, S_, D_ = (pick(a) for a in (T_, L_, A_, E0_, E1_, K_, S_, D_))
                self.piece_mid, self.piece_weft, self.piece_w0 = self.piece_mid[keep], np.asarray(self.piece_weft)[keep], w0[keep]
        elif etype in ("HEX20", "HEX27"):                               # all the piece ends first, their hosts in one vectorised search
            segs, P_all = [], []
            for p0, p1, area, kind in bars:
                p0 = np.asarray(p0, float); p1 = np.asarray(p1, float)
                d = p1 - p0; L = np.linalg.norm(d)
                if L < 1e-9:
                    continue
                npc = max(1, int(np.ceil(L / step)))
                segs.append((d, L, npc, float(area), len(P_all), kind))
                P_all += [p0 + d * k / npc for k in range(npc + 1)]
            HD, HW, self.host_info = hex_hosts(nodes, tets, np.asarray(P_all, float).reshape(-1, 3), quadratic=(nn > 8))
            for d, L, npc, area, o, kind in segs:
                for k in range(npc):
                    T_.append(d / L); L_.append(L / npc); A_.append(area); K_.append(kind == "weft")
                    S_.append(np.concatenate([-HW[o + k], HW[o + k + 1]])); D_.append(np.concatenate([HD[o + k], HD[o + k + 1]]))
                    E0_.append(P_all[o + k]); E1_.append(P_all[o + k + 1])
            bars = ()
        else:
            tree = cKDTree(nodes[tets[:, :4]].mean(axis=1))
        for p0, p1, area, kind in bars:
            p0 = np.asarray(p0, float); p1 = np.asarray(p1, float)
            d = p1 - p0; L = np.linalg.norm(d)
            if L < 1e-9:
                continue
            npc = max(1, int(np.ceil(L / step)))
            pts = [p0 + d * k / npc for k in range(npc + 1)]
            hosts = [_host(nodes, tets, q, quadratic=(nn == 10), tree=tree) for q in pts]
            for k in range(npc):
                (d0, w0), (d1, w1) = hosts[k], hosts[k + 1]
                T_.append(d / L); L_.append(L / npc); A_.append(float(area)); K_.append(kind == "weft")
                S_.append(np.concatenate([-w0, w1])); D_.append(np.concatenate([d0, d1]))
                E0_.append(pts[k]); E1_.append(pts[k + 1])
        P = len(L_)
        self.t = np.array(T_, float).reshape(P, 3); self.L = np.array(L_, float); self.A = np.array(A_, float)
        # gradual rupture (25 Nov 2026): past f_ru the force of a piece falls linearly to the residual over the opening
        # rupture_w [mm], i.e. over the strain range rupture_w / L of the piece, so the energy of a rupture, A f_ru rupture_w / 2,
        # does not depend on the piece length (the crack band idea for the rovings); unloading is secant to the origin from the
        # largest strain reached (e_hist, committed at every accepted step). rupture_w = 0: the drop of before (ATENA's deck)
        self.rupture_w = float(rupture_w)
        if self.rupture_w > 0.0:
            self.eps_soft = self.eps_y + self.rupture_w / self.L
        wd = len(S_[0]) if P else 2 * nn                       # tied nodes per piece: 2 nn (both ends), nn (host pieces, one element)
        self.S = np.array(S_, float).reshape(P, wd); self.D = np.array(D_, int).reshape(P, wd)
        self.n_pieces = P
        self.bar = [None] * P                                  # len(reinf.bar) = number of pieces
        m = 3 * wd                                             # dofs tied by one piece: 24 (corners) or 60 (all ten nodes), 60 for a Hex20 host piece
        dof = (self.D[:, :, None] + np.arange(3)[None, None, :]).reshape(P, m)   # dof of (tied node a, component i)
        self.fi = dof
        self.fw = (self.S[:, :, None] * self.t[:, None, :]).reshape(P, m)          # S_a t_i
        self.broken = np.zeros(P, bool)                        # committed rupture state
        self.e_hist = np.zeros(P)                              # gradual rupture: the largest strain committed
        #: geometric nonlinearity (nonlinear.solve(geometry="nonlinear") sets it): the Green strain of every piece from the CURRENT
        #: positions of its ends, the force along its current direction; fw then holds S_a d/L of the last follow() (the tangent)
        self.gnl = False
        self.ends = np.array(np.concatenate([np.reshape(E0_, (P, 1, 3)), np.reshape(E1_, (P, 1, 3))], axis=1), float) if P else np.zeros((0, 2, 3))
        self.weft = np.asarray(K_, bool).reshape(P) if len(K_) == P else np.zeros(P, bool)
        self.nh = self.fi.shape[1]                             # the host dofs of a piece (all of them in perfect bond)
        # compression (28 Nov 2026, the stall of the WB1.0 quarter): the matrix of a piece in compression, "soft" (1e-3 E_r, as
        # before) or "elastic" (E_r). The force is that of the law in both (none in compression); a piece near zero strain flips
        # between E_r and 1e-3 E_r from one iteration to the next and the secant iteration can cycle on the kink, the elastic
        # stiffness on both sides of it is a contraction (it overestimates the slope where the piece is slack)
        if compression not in ("soft", "elastic"):
            raise ValueError(f"compression is 'soft' or 'elastic', not {compression!r}")
        self.compression = compression
        if bond not in ("perfect", "slip"):
            raise ValueError(f"bond is 'perfect' or 'slip', not {bond!r}")
        self.bond = bond
        self.slip_base = None; self.bond_member = None
        if bond == "slip":
            if not isinstance(bond_law, BondLaw):
                bond_law = BondLaw(**(bond_law or {}))
            self.bond_law = bond_law
            self._slip_nodes(step)

    @property
    def nodes(self):
        """The tied nodes of every piece (P, 2 nn); with bond="slip" after attach, the two pseudo-nodes of its slip dofs last."""
        return self.D // 3

    # ------------------------------------------------------------------ bond-slip (bond="slip", 28 Nov 2026)
    def _slip_nodes(self, step):
        """The roving nodes: the piece ends, merged where the ends of two pieces of the same kind (warp or weft) lie within 0.06 step
        of each other (the consecutive pieces of a roving, also across a kink of the folded textile, and across the chords under
        0.05 step that host_pieces leaves out); the two ends of one piece are never merged. A warp and a weft roving that cross
        keep their own nodes. ``node_of`` (P, 2) the node of both ends, ``l_node`` the tributary length (half of every piece
        that ends there), ``xyz`` where the node is."""
        from scipy.spatial import cKDTree
        P = self.n_pieces
        X = self.ends.reshape(-1, 3); kind = np.repeat(self.weft, 2); piece = np.repeat(np.arange(P), 2)
        par = np.arange(2 * P)

        def root(i):
            while par[i] != i:
                par[i] = par[par[i]]; i = par[i]
            return i
        tol = 0.06 * float(step)
        for kd in (False, True):
            idx = np.flatnonzero(kind == kd)
            if len(idx) < 2:
                continue
            for a, b in cKDTree(X[idx]).query_pairs(tol, output_type="ndarray"):
                i, j = idx[a], idx[b]
                if piece[i] != piece[j]:
                    ri, rj = root(i), root(j)
                    if ri != rj:
                        par[max(ri, rj)] = min(ri, rj)
        r = np.array([root(i) for i in range(2 * P)])
        _, node = np.unique(r, return_inverse=True)
        node = node.reshape(P, 2)
        same = node[:, 0] == node[:, 1]                      # a piece shorter than the merge distance whose ends met through others
        if same.any():
            node[same, 1] = node.max() + 1 + np.arange(int(same.sum()))
        self.node_of = node; self.n_slip = int(node.max()) + 1 if P else 0
        self.l_node = np.bincount(node.ravel(), np.repeat(0.5 * self.L, 2), minlength=self.n_slip)
        self.xyz = np.zeros((self.n_slip, 3)); self.xyz[node.ravel()] = X
        self.n_split = int(same.sum())
        self.slip_fixed = np.zeros(self.n_slip, bool)       # roving nodes held without slip (symmetry planes, grips): fix_slip

    def fix_slip(self, axis, value, tol=1e-3):
        """No slip at the roving nodes on the plane x_axis = value (a symmetry plane: the roving goes on beyond it, its slip there is
        zero by symmetry; a grip). Before attach. Returns the number of nodes held."""
        if self.slip_base is not None:
            raise ValueError("fix_slip before attach")
        on = np.abs(self.xyz[:, int(axis)] - float(value)) < tol
        self.slip_fixed |= on
        return int(on.sum())

    def attach(self, base):
        """bond="slip": the slip dofs of the roving nodes at the dofs base + 3 k (k = 0 .. n_slip - 1, one pseudo-node of three dofs per
        roving node, its first dof the slip, the other two not used: the caller fixes them). The piece strain then reads
        e = (sum_a S_a t . u_a + s_j - s_i) / L, the pieces carry two more tied nodes, and the bond member is built. Returns the
        number of dofs added (3 n_slip)."""
        if self.bond != "slip":
            return 0
        base = int(base)
        if base % 3:
            raise ValueError("the slip dofs start at a multiple of three")
        if self.slip_base is not None:
            if self.slip_base != base:
                raise ValueError(f"the slip dofs are attached at {self.slip_base}, not at {base}")
            return 3 * self.n_slip
        self.slip_base = base
        P = self.n_pieces
        self.slip_dofs = base + 3 * np.arange(self.n_slip)
        di, dj = self.slip_dofs[self.node_of[:, 0]], self.slip_dofs[self.node_of[:, 1]]
        e0 = np.array([1.0, 0.0, 0.0])
        self.fi = np.concatenate([self.fi, di[:, None] + np.arange(3)[None, :], dj[:, None] + np.arange(3)[None, :]], axis=1)
        self.fw = np.concatenate([self.fw, -np.tile(e0, (P, 1)), np.tile(e0, (P, 1))], axis=1)
        self.D = np.concatenate([self.D, di[:, None], dj[:, None]], axis=1)
        self.n = base + 3 * self.n_slip
        self._asm = None; self.kg = None
        self.bond_member = BondMember(self.bond_law, self.slip_dofs, self.l_node, self.n)
        if self.bond_law.A_ref is not None:                    # the bond of every node by the area of its roving (the mean of its pieces)
            A_node = np.bincount(self.node_of.ravel(), np.repeat(self.A, 2), minlength=self.n_slip) / np.bincount(self.node_of.ravel(), minlength=self.n_slip)
            self.bond_member.l = self.l_node * np.sqrt(A_node / self.bond_law.A_ref)
        return 3 * self.n_slip

    def slip(self, u):
        """The slip of every roving node [mm] (bond="slip", attached)."""
        return u[self.slip_dofs]

    @property
    def v(self):
        """v = S_a t on every tied node (P, 2 nn, 3): the tangent of a piece is k g g^T with g these vectors (fesolver/fe_struct.py)."""
        return self.fw.reshape(self.n_pieces, -1, 3)

    def _chord(self, u):
        """The current chord d (P, 3) of every piece: L t + sum_a S_a u_a (the tie interpolates the positions exactly)."""
        P = self.n_pieces
        du = (u[self.fi[:, :self.nh]].reshape(P, -1, 3) * self.S[:, :, None]).sum(1)
        d = self.L[:, None] * self.t + du
        if self.slip_base is not None:                         # the roving nodes slide along t: s_j - s_i on the chord
            d = d + (u[self.fi[:, -3]] - u[self.fi[:, -6]])[:, None] * self.t
        return d

    def strain(self, u):
        if self.gnl:                                           # Green: (l^2 - L^2) / (2 L^2)
            d = self._chord(u)
            return 0.5 * ((d * d).sum(1) / self.L ** 2 - 1.0)
        return (u[self.fi] * self.fw).sum(1) / self.L

    def follow(self, u):
        """Geometric nonlinearity: the vectors of the tangent k g g^T along the current direction, g_a = S_a d / L (in place: the
        structure of fesolver/fe_struct.py reads the same array). The initial-stress part N/l (I - n n^T) is left out of the
        matrix (N/(E_r A) < 1.3 % of the axial term at f_ru); the forces are exact."""
        if not self.gnl or self.n_pieces == 0:
            return
        d = self._chord(u) / self.L[:, None]
        if self.slip_base is not None:                         # dE/ds_j = t . d / L^2 on the slip dofs
            self.fw[:, :self.nh] = (self.S[:, :, None] * d[:, None, :]).reshape(self.n_pieces, self.nh)
            td = (d * self.t).sum(1)
            self.fw[:, -6] = -td; self.fw[:, -3] = td
        else:
            self.fw[...] = (self.S[:, :, None] * d[:, None, :]).reshape(self.fw.shape)
        self.kg = None

    def eps_max(self, e):
        """Roving strain at the crack for the piece strain ``e``: e itself in perfect
        bond, the band-chord value with the bond ``tp``."""
        e = np.clip(e, 0.0, None)
        if self.tp is None:
            return e
        with np.errstate(invalid="ignore"):
            chord = np.sqrt(self.tp * self.L * e / (self.E_r * self.A))
        return np.minimum(e, np.nan_to_num(chord))

    def gone(self, em):
        return (self.broken | (em > self.eps_u)) if self.implicit_rupture else self.broken

    def _soft_env(self, em):
        """The envelope of the gradual rupture: elastic to (eps_y, f_y), linear to (eps_soft, residual f_y), then constant."""
        t = np.clip((em - self.eps_y) / (self.eps_soft - self.eps_y), 0.0, 1.0)
        return np.where(em <= self.eps_y, self.E_r * np.maximum(em, 0.0), self.f_y * (1.0 - (1.0 - self.residual) * t))

    def _soft_sigma(self, e):
        em = self.eps_max(e)
        emax = np.maximum(em, self.e_hist)
        env_now = self._soft_env(em)
        env_max = self._soft_env(emax)
        with np.errstate(divide="ignore", invalid="ignore"):
            unload = env_max * np.maximum(em, 0.0) / np.maximum(emax, 1e-30)
        return np.where(em >= emax, env_now, unload), em

    def sigma(self, e):
        if self.rupture_w > 0.0:
            return self._soft_sigma(e)[0]
        # ATENA's multilinear function of the deck ends at (eps_u, 0.01 f_y) and is constant beyond; a
        # ruptured piece carries that plateau and unloads from it with E_r (the residual used to grow with
        # the strain, 0.01 E_r e, which at the opening of a hinge crack was a sizeable share of f_y)
        em = self.eps_max(e)
        s = np.clip(self.E_r * em, 0.0, self.f_y)
        s_res = np.clip(self.residual * self.f_y + self.E_r * (em - self.eps_u), 0.0, self.residual * self.f_y)
        return np.where(self.gone(em), s_res, s)

    def dsigma(self, e):
        if self.rupture_w > 0.0:                               # the secant modulus: positive, so the tangent stays SPD (the
            s, em = self._soft_sigma(e)                        # consistent Newton gets the softening by its residual difference)
            with np.errstate(divide="ignore", invalid="ignore"):
                sec = np.where(em > 0.0, s / np.maximum(em, 1e-30), self.E_r)
            elastic = (em < self.eps_y) & (self.e_hist <= self.eps_y)
            return np.where(e <= 0.0, 1e-3 * self.E_r, np.where(elastic, self.E_r, np.maximum(sec, 1e-3 * self.E_r)))
        em = self.eps_max(e)
        if self.tp is None:
            d = np.where((e > 0.0) & (em < self.eps_y), self.E_r, 1e-3 * self.E_r)
            if self.compression == "elastic":
                d = np.where(e <= 0.0, self.E_r, d)
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                dch = 0.5 * np.sqrt(self.tp * self.L / (self.E_r * self.A * np.maximum(e, 1e-12)))   # d eps_max / d e on the chord
            d = np.where((e > 0.0) & (em < self.eps_y), self.E_r * np.where(em < e, dch, 1.0), 1e-3 * self.E_r)
        on_plateau = em >= self.eps_u
        d_res = np.where(on_plateau | (em <= self.eps_u - self.residual * self.f_y / self.E_r), 1e-3 * self.E_r, self.E_r)
        return np.where(self.gone(em), d_res, d)

    def commit(self, u):
        """Rupture of the pieces whose roving strain exceeds eps_u at a converged step (irreversible); with the gradual rupture
        the largest strain is committed and a piece counts as broken once it has softened to the residual."""
        if self.n_pieces and self.rupture_w > 0.0:
            self.e_hist = np.maximum(self.e_hist, self.eps_max(self.strain(u)))
            self.broken |= self.e_hist >= self.eps_soft
        elif self.n_pieces:
            self.broken |= self.eps_max(self.strain(u)) > self.eps_u
        if self.bond_member is not None:
            self.bond_member.commit(u)
        return int(self.broken.sum())

    def add(self, u, f, *args, **kw):
        """Add the axial forces of all pieces to the internal force ``f``."""
        if self.n_pieces == 0:
            return
        Pax = self.A * self.sigma(self.strain(u))
        if self.gnl:                                           # dE/du_a = S_a d / L^2: the force A S along the current chord
            d = self._chord(u) / self.L[:, None]
            if self.slip_base is not None:
                g_ = (self.S[:, :, None] * d[:, None, :]).reshape(self.n_pieces, -1)
                td = (d * self.t).sum(1); z = np.zeros((self.n_pieces, 2))
                g_ = np.concatenate([g_, -td[:, None], z, td[:, None], z], axis=1)
                np.add.at(f, self.fi.ravel(), (Pax[:, None] * g_).ravel())
            else:
                np.add.at(f, self.fi.ravel(), (Pax[:, None, None] * self.S[:, :, None] * d[:, None, :]).ravel())
        else:
            np.add.at(f, self.fi.ravel(), (Pax[:, None] * self.fw).ravel())
        if self.bond_member is not None:                       # bond="slip": the bond of every roving node on its slip dof
            self.bond_member.add(u, f)

    def stiff(self, u, elastic=False):
        """k = A dsigma/de / L of every piece at ``u`` (the full elastic truss if ``elastic``)."""
        return self.A * (self.E_r if elastic else self.dsigma(self.strain(u))) / self.L

    def tangent(self, u, elastic=False):
        """CSR tangent of the rovings at ``u`` (the full elastic truss if ``elastic``): the reference path, every product
        S_a S_b t_i t_j of a piece held and summed through a sorted pattern (built at the first call)."""
        if self.n_pieces == 0:
            return sp.csr_matrix((self.n, self.n))
        k = self.stiff(u, elastic)
        if getattr(self, "_asm", None) is None:
            P, m = self.fi.shape
            kr = np.repeat(self.fi[:, :, None], m, axis=2).reshape(P, m * m).astype(np.int32)
            kc = np.repeat(self.fi[:, None, :], m, axis=1).reshape(P, m * m).astype(np.int32)
            self._asm = _Assembler(kr.ravel(), kc.ravel(), self.n)
        if getattr(self, "kg", None) is None:
            P, m = self.fi.shape
            self.kg = (self.fw[:, :, None] * self.fw[:, None, :]).reshape(P, m * m)    # S_a S_b t_i t_j
        vals = (k[:, None] * self.kg).ravel()
        K = self._asm(vals)
        if self.bond_member is not None:
            K = K + self.bond_member.tangent(u, elastic)
        return K


class BondLaw:
    """The bond of a roving to the concrete as a bond force per unit length of roving, T(s) [N/mm] (user, 28 Nov 2026: "roving
    bond-slip"). Per unit length and not per unit area, because the bonded perimeter of a multifilament roving is not defined:
    Krueger, Reinhardt, Fichtlscherer (2001, Otto-Graf-Journal 12:33-50) plot the pull-out force per bond length against the
    slip for the same reason. The envelope is the multilinear law of the fib Model Code 2010 (Sec. 6.1.1, Eq. 6.1-1 to 6.1-5) with
    a linear first branch (alpha = 1, a finite initial stiffness): T rises to T_max at s_1, stays to s_2, falls linearly to the
    friction T_f at s_3 and stays there; the shape of the "bond-softening" textiles of the RILEM TC 292-MCC review (Preinstorfer
    et al. 2024, Mater. Struct. 57:97, Fig. 1a: epoxy-impregnated fabrics, a peak at a small slip, then a lower friction). The
    law is symmetric in the sign of s. Unloading is elastic with the initial stiffness k0 from the plastic slip s_p (a friction
    bond, as the unloading branch of Eligehausen, Popov, Bertero 1983), the envelope the yield limit of T at the largest slip
    reached (28 Nov 2026: unloading along the secant to the origin, as the concrete, let a roving node beside a ruptured piece
    slide back at no cost and creep away, 1009 mm in the WB1.0 quarter, within the global tolerance). The defaults are placeholders
    of the form, not values of a test: calibrate T_max (and the slips) on the tension coupons."""

    def __init__(self, T_max=20.0, s_1=0.05, s_2=0.1, s_3=1.0, T_f=0.3, k_min=1e-3, A_ref=None):
        #: A_ref [mm2]: None (one law for every roving) or the roving area of T_max: a roving of area A then bonds with
        #: sqrt(A / A_ref) T (the perimeter of a bundle of the same packing grows with the square root of its area)
        self.A_ref = None if A_ref is None else float(A_ref)
        if not (0.0 < s_1 <= s_2 < s_3) or T_max <= 0.0 or not (0.0 <= T_f <= 1.0):
            raise ValueError("the bond law needs 0 < s_1 <= s_2 < s_3, T_max > 0 and 0 <= T_f <= 1 (a share of T_max)")
        self.T_max, self.s_1, self.s_2, self.s_3, self.T_f, self.k_min = float(T_max), float(s_1), float(s_2), float(s_3), float(T_f), float(k_min)

    @property
    def k0(self):
        """The initial bond stiffness T_max / s_1 [N/mm per mm]."""
        return self.T_max / self.s_1

    def envelope(self, s):
        """T on the envelope at the slip |s| >= 0 [N/mm]."""
        s = np.abs(s)
        Tf = self.T_f * self.T_max
        return np.where(s <= self.s_1, self.k0 * s, np.where(s <= self.s_2, self.T_max,
                        np.where(s <= self.s_3, self.T_max + (Tf - self.T_max) * (s - self.s_2) / (self.s_3 - self.s_2), Tf)))

    def _yield(self, m):
        """The limit of |T| at the largest slip m: T_max up to s_1 (not reached in the elastic range), the envelope beyond."""
        return np.where(m <= self.s_1, self.T_max, self.envelope(m))

    def force(self, s, s_hist, s_p=0.0):
        """T(s) [N/mm] from the plastic slip ``s_p`` and the largest slip ``s_hist`` committed: k0 (s - s_p), limited to the
        envelope at max(|s|, s_hist)."""
        m = np.maximum(np.abs(s), s_hist)
        Ty = self._yield(m)
        return np.clip(self.k0 * (s - s_p), -Ty, Ty)

    def tangent(self, s, s_hist, s_p=0.0):
        """dT/ds: k0 while elastic, on the limit the slope of the envelope (0 on the plateau, negative on the fall) while |s| is at
        its largest, else 0; at least k_min k0, so the matrix stays positive definite (the roving pieces on the node add E_r A / L)."""
        a = np.abs(s); m = np.maximum(a, s_hist)
        el = np.abs(self.k0 * (s - s_p)) < self._yield(m)
        Tf = self.T_f * self.T_max
        slope = np.where(a <= self.s_2, 0.0, np.where(a <= self.s_3, (Tf - self.T_max) / (self.s_3 - self.s_2), 0.0))
        slope = np.where(a >= s_hist, slope, 0.0)
        return np.maximum(np.where(el, self.k0, slope), self.k_min * self.k0)

    def secant(self, s, s_hist):
        """T / s, the secant of the point (the initial stiffness at s = 0), at least k_min k0 [N/mm per mm]."""
        m = np.maximum(np.abs(s), s_hist)
        with np.errstate(divide="ignore", invalid="ignore"):
            sec = np.where(m > 0.0, self.envelope(m) / np.maximum(m, 1e-300), self.k0)
        return np.maximum(sec, self.k_min * self.k0)


class BondMember:
    """The bond springs of bond="slip": one row per roving node on its slip dof (a rank-one member of fe_struct, its vector e_x on
    the pseudo-node of the slip), the force l T(s), the stiffness l dT/ds; the plastic and the largest slip are committed with the step."""

    def __init__(self, law, dofs, l_node, n):
        self.law, self.dofs, self.l = law, np.asarray(dofs, np.int64), np.asarray(l_node, float)
        self.n = int(n); self.n_rows = len(self.dofs)
        self.nodes = (self.dofs // 3)[:, None]
        self.v = np.zeros((self.n_rows, 1, 3)); self.v[:, 0, 0] = 1.0
        self.s_hist = np.zeros(self.n_rows); self.s_p = np.zeros(self.n_rows)

    def add(self, u, f):
        f[self.dofs] += self.l * self.law.force(u[self.dofs], self.s_hist, self.s_p)

    def stiff(self, u, elastic=False):
        if elastic:
            return self.l * self.law.k0
        # the slope of the law (28 Nov 2026: on the plateau of the bond the secant took 39 iterations for the first step of the WB1.0
        # quarter, the secant of a constant force converges linearly); the force is the law's in any case
        return self.l * self.law.tangent(u[self.dofs], self.s_hist, self.s_p)

    def tangent(self, u, elastic=False):
        return sp.csr_matrix((self.stiff(u, elastic), (self.dofs, self.dofs)), shape=(self.n, self.n))

    def commit(self, u):
        s = u[self.dofs]
        T = self.law.force(s, self.s_hist, self.s_p)
        self.s_p = s - T / self.law.k0
        self.s_hist = np.maximum(self.s_hist, np.abs(s))


class Unilateral:
    """One-sided springs on scalar gaps, the frictionless contact and the bearing of a bolted assembly in a nonlinear run.

    The row i ties the nodes ``nodes[i]`` (-1 where it has fewer; a fastening point counts as two nodes) with the vectors
    ``v[i, a]``: its overlap is p_i = sum_a v_ia . u_a, positive when the two sides penetrate. A closed row carries
    lambda_i = kappa_i p_i and the stiffness kappa_i g_i g_i^T, an open one (p_i < 0) nothing: the penalty form of
    p_i <= 0, lambda_i >= 0, lambda_i p_i = 0. A row at p_i = 0 counts as closed, so the state of rest is the all-closed
    set the active set of the linear run starts from. ``g0`` (>= 0, default 0) is the initial gap of a row along its normal:
    the overlap is then p_i = sum_a v_ia . u_a - g0_i, so a row closes only after the gap is used up (the proximity contact,
    constraints.proximity_contact)."""

    def __init__(self, n, nodes, v, kappa, kind=None, area=None, ref=None, g0=None):
        self.n = int(n)
        self.g0 = np.zeros(len(nodes)) if g0 is None else np.asarray(g0, float)
        self.nodes = np.ascontiguousarray(nodes, dtype=np.int64); self.v = np.ascontiguousarray(v, dtype=float)
        R, m = self.nodes.shape
        self.kappa = np.asarray(kappa, float)
        self.kind = np.asarray(kind if kind is not None else ["contact"] * R); self.area = np.asarray(area if area is not None else np.ones(R), float)
        self.ref = ref                                         # what every row belongs to (a pair, a bolt and its plate)
        self.fi = (3 * np.maximum(self.nodes, 0)[:, :, None] + np.arange(3)[None, None, :]).reshape(R, 3 * m)
        self.fw = np.where(self.nodes[:, :, None] >= 0, self.v, 0.0).reshape(R, 3 * m)
        self.v = self.fw.reshape(R, m, 3)
        self.n_rows = R
        self.k_min = 0.0                                       # set_min_stiffness: the open rows' share of kappa (0: as before)

    def overlap(self, u):
        return (u[self.fi] * self.fw).sum(1) - self.g0

    def follow(self, R_of, n_nodes):
        """Geometric nonlinearity: every row turns with the material, its vectors v_ia = R_i v0_ia with R_i the rotation at its first
        solid node (``R_of(nodes)`` -> (k, 3, 3), nonlinear.nodal_rotation; the fastening points of a bolt, nodes >= n_nodes, are
        not solid nodes): the normal of an interface element, the bearing direction of a shank, in the current configuration
        (in place: fesolver/fe_struct.py reads the same array)."""
        if self.n_rows == 0:
            return
        if getattr(self, "v0", None) is None:
            self.v0 = self.v.copy()
            ok = (self.nodes >= 0) & (self.nodes < n_nodes)
            self._first = np.where(ok.any(1), self.nodes[np.arange(self.n_rows), ok.argmax(1)], 0)
        Rm = R_of(self._first)
        self.v[...] = np.einsum("rij,raj->rai", Rm, self.v0)

    def closed(self, u):
        return self.overlap(u) >= 0.0

    def force(self, u):
        """lambda of every row: the force of the two sides on each other, zero on an open row (k_min kappa p with the minimal
        stiffness of set_min_stiffness)."""
        p = self.overlap(u)
        if self.k_min > 0.0:
            return self.kappa * np.where(p >= 0.0, p, self.k_min * p)
        return self.kappa * np.maximum(p, 0.0)

    def stiff(self, u, elastic=False):
        on = (self.g0 <= 0.0) if elastic else self.closed(u)       # the elastic state: the rows without a gap closed
        return self.kappa * (np.where(on, 1.0, self.k_min) if self.k_min > 0.0 else on)

    def add(self, u, f):
        np.add.at(f, self.fi.ravel(), (self.force(u)[:, None] * self.fw).ravel())

    def tangent(self, u, elastic=False):
        R = self.n_rows
        G = sp.csr_matrix((self.fw.ravel(), (np.repeat(np.arange(R), self.fi.shape[1]), self.fi.ravel())), shape=(R, self.n))
        return (G.T @ sp.diags(self.stiff(u, elastic)) @ G).tocsr()


def set_min_stiffness(members, ratio):
    """The minimal stiffness of the open one-sided rows, as ATENA's interface keeps K_nn,min and K_tt,min after it opens "for
    numerical reasons" (user, 29 Nov 2026: "you need to regularize, like in atena"): an open row carries k_min kappa p (a small
    tension) and the stiffness k_min kappa, so force and tangent stay consistent and no row loses its stiffness altogether; the
    switch open/closed is a kink of slope ratio 1 : k_min instead of 1 : 0. ``ratio`` 0 = the rows of before. Applies to the
    Unilateral rows (beam, supports, bearing, plates, node-to-surface rows) and the normal rows of the 3-D interface layer."""
    ratio = float(ratio or 0.0)
    if ratio < 0.0 or ratio >= 1.0:
        raise ValueError(f"analysis.K_min_ratio {ratio}: 0 <= ratio < 1 (ATENA's habit: about 1e-3)")
    n = 0
    for q in members:
        if hasattr(q, "k_min") and not hasattr(q, "augment"):
            q.k_min = ratio; n += 1
    return n


def _host(nodes, tets, p, quadratic=True, tree=None):
    """The tetrahedron containing ``p``: (start dofs of its tied nodes, their
    weights).  ``quadratic`` ties the point to the ten nodes of the host with the
    element's own shape functions N_i(zeta), as ATENA links an embedded bar node
    to its master element (Theory 10.2.3, u = sum h_i U_i over the element's
    interpolation); ``quadratic=False`` ties it to the four corners with the
    barycentric weights only, which leaves the mid-edge modes of the element
    unreinforced.  A roving point marginally outside the solid (on a face) takes
    the nearest tet with clipped, renormalised weights.  ``tree`` (a cKDTree of the
    element centroids) restricts the search to the nearest elements: the same host
    as the search over all elements, the lowest index among those containing p."""
    tets = np.asarray(tets); p = np.asarray(p, float)
    if tets.shape[1] > 10:
        return shell.host(nodes, tets, p, tree)
    if tree is not None:
        near = np.sort(tree.query(p, k=min(64, len(tets)))[1])
        bc_n = _bary(nodes[tets[near, :4]], p)
        ok = np.flatnonzero(np.all(bc_n >= -1e-6, axis=1))
        t = int(near[ok[0]]) if len(ok) else int(tree.query(p)[1])
        bc_t = bc_n[ok[0]] if len(ok) else _bary(nodes[tets[[t], :4]], p)[0]
    else:
        X = nodes[tets[:, :4]]                          # (T,4,3)
        bc = _bary(X, p)
        idx = np.flatnonzero(np.all(bc >= -1e-6, axis=1))
        t = int(idx[0]) if len(idx) else int(np.argmin(np.linalg.norm(X.mean(1) - p, axis=1)))
        bc_t = bc[t]
    w = np.clip(bc_t, 0.0, None)
    w = w / w.sum() if w.sum() > 0 else np.full(4, 0.25)
    if quadratic:
        return 3 * tets[t, :10], el.tet10_N(w[1:])
    return 3 * tets[t, :4], w


def hex_hosts(nodes, hexes, P, quadratic=True, k=32, tol=1e-6, iters=25, chunk=4000):
    """The host hexahedron of every point of ``P`` (n, 3) and its tie: (start dofs (n, nn), weights (n, nn), info), nn = 20 (the Hex20
    shape functions, ``quadratic``) or 8 (trilinear corners).

    Inverse isoparametric map: for the ``k`` elements with the nearest centroids, Newton on x(xi) = sum_a N_a(xi) X_a = p from xi = 0
    (Hex20 shape functions, hex20.shape, the 3 x 3 Jacobian J = dx/dxi solved per candidate, pinv where it is singular, as at the
    knife edge of a collapsed element; xi kept in [-1.5, 1.5]). A candidate holds p when the map closes (|x(xi) - p| <= tol h) with
    |xi_i| <= 1 + tol; the host is the lowest element index among those, as the tetrahedra's _host. A point held by none (a roving
    point outside the solid) takes the candidate whose xi is closest to the cube, xi clipped to [-1, 1] (a point on that element's
    face), as the tetrahedra's _host clips the barycentric weights; its distance to the clipped image is reported. info: n points, found inside, clipped, the largest clipped distance, the largest
    |sum_a N_a X_a - p| of the inside points, the largest |sum N - 1|."""
    from scipy.spatial import cKDTree
    from . import hex_embed
    nodes = np.asarray(nodes, float); hexes = np.asarray(hexes); P = np.asarray(P, float)
    n, T = len(P), len(hexes)
    m_hex = hexes.shape[1]
    if m_hex == 27:
        from . import hex27 as hx
    else:
        from . import hex20 as hx
    nn = m_hex if quadratic else 8
    if hex_embed.FAST and k == 32 and iters == 25:                    # the same search compiled (fesolver/hex_embed.py, 21 Nov 2026)
        H = hex_embed.Hosts(nodes, hexes, k=k, tol=tol, iters=iters)
        out_t, out_xi, inside = H(P)
        out_xi = np.clip(out_xi, -1.0, 1.0)
        W = hex_embed.weights(out_xi, quadratic, n_nodes=m_hex)
        img = np.einsum("pa,pai->pi", W, nodes[hexes[out_t, :nn]])
        dist = np.linalg.norm(img - P, axis=1)
        info = dict(points=int(n), inside=int(inside.sum()), clipped=int((~inside).sum()),
                    clipped_dist_max=float(dist[~inside].max()) if (~inside).any() else 0.0,
                    inside_dist_max=float(dist[inside].max()) if inside.any() else 0.0,
                    partition_err=float(np.abs(W.sum(1) - 1.0).max()) if n else 0.0)
        return 3 * hexes[out_t, :nn], W, info
    C = nodes[hexes[:, :8]].mean(axis=1)
    h = np.cbrt(np.abs(hex_volumes(nodes, hexes)))
    tree = cKDTree(C)
    kk = min(k, T)
    out_t = np.empty(n, int); out_xi = np.empty((n, 3)); inside = np.zeros(n, bool); dist = np.zeros(n)
    for s in range(0, n, chunk):
        p = P[s:s + chunk]; m = len(p)
        cand = np.sort(np.atleast_2d(tree.query(p, k=kk)[1]).reshape(m, kk), axis=1)              # (m, k) lowest index first
        Xe = nodes[hexes[cand.ravel()]]                                                         # (m k, 20, 3)
        q = np.repeat(p, kk, axis=0)
        xi = np.zeros((m * kk, 3))
        for _ in range(iters):
            N, dN = hx.shape(xi)
            r = q - np.einsum("ga,gai->gi", N, Xe)
            J = np.einsum("gai,gaj->gij", Xe, dN)
            dt = np.linalg.det(J)
            ok = np.abs(dt) > 1e-12 * np.maximum(np.abs(J).max(axis=(1, 2)), 1e-30) ** 3
            step = np.zeros_like(xi)
            if ok.any():
                step[ok] = np.linalg.solve(J[ok], r[ok][:, :, None])[:, :, 0]
            if (~ok).any():
                step[~ok] = np.einsum("gij,gj->gi", np.linalg.pinv(J[~ok]), r[~ok])
            xi = np.clip(xi + step, -1.5, 1.5)
            if np.abs(step).max() < 1e-13:
                break
        N, _ = hx.shape(xi)
        res = np.linalg.norm(q - np.einsum("ga,gai->gi", N, Xe), axis=1)
        hc = h[cand.ravel()]
        hit = ((res <= tol * hc) & (np.abs(xi).max(axis=1) <= 1 + tol)).reshape(m, kk)
        out = np.abs(xi).max(axis=1).reshape(m, kk) + (res / hc).reshape(m, kk)               # how far outside the cube, for the fallback
        j = np.where(hit.any(axis=1), hit.argmax(axis=1), out.argmin(axis=1))
        rows = np.arange(m)
        sel = rows * kk + j
        out_t[s:s + m] = cand[rows, j]
        out_xi[s:s + m] = np.clip(xi[sel], -1.0, 1.0)
        inside[s:s + m] = hit.any(axis=1)
    N20, _ = hx.shape(out_xi)
    if quadratic:
        W = N20
    else:                                                                                       # the trilinear functions of the corners
        W = np.prod(1.0 + out_xi[:, None, :] * hx.NAT[None, :8, :], axis=2) / 8.0
    img = np.einsum("pa,pai->pi", W, nodes[hexes[out_t, :nn]])
    dist = np.linalg.norm(img - P, axis=1)
    info = dict(points=int(n), inside=int(inside.sum()), clipped=int((~inside).sum()),
                clipped_dist_max=float(dist[~inside].max()) if (~inside).any() else 0.0,
                inside_dist_max=float(dist[inside].max()) if inside.any() else 0.0,
                partition_err=float(np.abs(W.sum(1) - 1.0).max()))
    return 3 * hexes[out_t, :nn], W, info


def _bary(X, p):
    """Barycentric coordinates of ``p`` in every tet of ``X`` (T,4,3) -> (T,4)."""
    M = np.stack([X[:, 1] - X[:, 0], X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]], axis=2)   # (T,3,3)
    r = (p - X[:, 0])[:, :, None]                                                     # (T,3,1)
    try:
        sol = np.linalg.solve(M, r)[:, :, 0]
    except np.linalg.LinAlgError:
        sol = np.full((len(X), 3), -1.0)
    sol = np.where(np.isfinite(sol), sol, -1.0)
    return np.column_stack([1 - sol.sum(1), sol])


def _interp(u, start_dofs, N):
    g = np.zeros(3)
    for a, s in enumerate(start_dofs):
        g += N[a] * u[s:s + 3]
    return g


def _spread(f, start_dofs, N, vec3):
    for a, s in enumerate(start_dofs):
        f[s:s + 3] += N[a] * vec3


def implex_extrapolate(state, state_prev):
    """IMPLEX (Oliver et al. 2008): the damage history frozen for the coming step,
    extrapolated from the last two committed states (monotone: never less than
    the committed value)."""
    kt = np.maximum(state["kt"], 2.0 * state["kt"] - state_prev["kt"])
    kc = np.minimum(state["kc"], 2.0 * state["kc"] - state_prev["kc"])
    return dict(kt=kt, kc=kc, frame=state["frame"], has=state["has"])


def new_state(T, ngp=4, mat=None):
    """Committed history of T elements x ngp points: the fixed-crack arrays of Cementitious2,
    or the microplane history of M7 (``mat`` an :class:`microplane.M7`)."""
    if isinstance(mat, mpl.M7):
        st = mpl.new_state_m7(T * ngp)
        st = {k: v.reshape((T, ngp) + v.shape[1:]) for k, v in st.items()}
        st["kt"] = np.zeros((T, ngp, 3)); st["kc"] = np.zeros((T, ngp, 3))     # aliases for the maps: max tensile / min compressive normal strain
        st["m7"] = True; st["own"] = True        # the material owns its history (implicit update only)
        return st
    if isinstance(mat, fpm.FracturePlastic):
        st = fpm.new_state_fp(T * ngp)
        st = {k: v.reshape((T, ngp) + v.shape[1:]) for k, v in st.items()}
        st["kc"] = np.zeros((T, ngp, 3))                 # alias for the maps: eps^p_eq on the three entries
        st["fp"] = True; st["own"] = True
        return st
    """Fresh history: no cracks, no crack frames yet (rotating until the first crack)."""
    return dict(kt=np.zeros((T, ngp, 3)), kc=np.zeros((T, ngp, 3)),
                frame=np.broadcast_to(np.eye(3), (T, ngp, 3, 3)).copy(), has=np.zeros((T, ngp), bool))


def line_search(resid, u, du, free, rf, eta_min=0.1, eta_max=1.0, limit=0.8, n_it=3):
    """ATENA's line search (Crisfield 1983, Theory Sec. 4.5): the step length eta
    that minimises the work of the out-of-balance forces on the correction,
    s(eta) = du . r(u + eta du); eta from the secant of the last two (eta, s)
    pairs (Eq. 4.50), clipped to [eta_min, eta_max], accepted as soon as
    |s(eta)| <= limit |s(0)| (the unbalanced-energy limit), at most ``n_it``
    corrections after the trial eta = 1.  Returns (eta, free residual at eta)."""
    s0 = float(du @ rf)
    pts = [(0.0, s0)]
    eta, best = 1.0, (1.0, np.inf, None)
    for _ in range(n_it + 1):
        ut = u.copy()
        if callable(free):
            free(ut, du, eta)
        else:
            ut[free] += eta * du
        rt = resid(ut)
        sv = float(du @ rt)
        if abs(sv) < best[1]:
            best = (eta, abs(sv), rt)
        if abs(sv) <= limit * abs(s0):
            break
        pts.append((eta, sv))
        (e1, s1), (e2, s2) = pts[-2], pts[-1]
        eta_new = e2 - s2 * (e2 - e1) / (s2 - s1) if s2 != s1 else eta_max
        eta = float(np.clip(eta_new, eta_min, eta_max))
        if any(abs(eta - e) < 1e-9 for e, _ in pts):
            break
    return best[0], best[2]


# --------------------------------------------------------------- the solve
CT_ITER = 15        # iterations of Newton on the consistent tangent before the secant fallback
ITER_LOG = os.environ.get("FE_ITER_LOG", "0") == "1"   # the residual of every iteration in the log (29 Nov 2026, secant vs consistent)
AUTO_GROW, AUTO_EASY = 1.5, 8     # automatic load stepping: the growth of the increment, and the iterations up to which an increment counts as easy


class _Lazy:
    """A solver made at its first use (the elastic operator of the Krylov mode, needed only by the modified Newton)."""

    def __init__(self, make):
        self.make, self.s = make, None

    def solve(self, b):
        if self.s is None:
            self.s = self.make()
        return self.s.solve(b)


class _Permuted:
    """A solver in the order ``perm`` of the compiled structure seen from the retained dofs in their own order (as
    fe_struct._Solver does it for the factorisation). ``inner``: the solver is that of the factorisation, which takes and
    gives the retained order itself, so it is wrapped to take and give the order of perm."""

    def __init__(self, s, perm, inner=False):
        self.s, self.perm, self.inner = s, perm, inner
        self.identity = perm is None or bool(np.all(perm == np.arange(len(perm))))

    def solve(self, b):
        if self.identity:
            return self.s.solve(b)
        if self.inner:                                  # b in the order of perm -> the retained order and back
            br = np.empty(len(b)); br[self.perm] = b
            return self.s.solve(br)[self.perm]
        x = self.s.solve(np.ascontiguousarray(b[self.perm]))
        out = np.empty(len(b)); out[self.perm] = x
        return out


class _DumpSolve:
    """FE_LINSOLVE_DUMP on the direct path: solve(b) writes the system (krylov.dump_system) in the order perm of the matrix, then
    solves with the factorisation ``s``. The matrix is made only for the solves that are written."""

    def __init__(self, s, matrix, perm, B, body, tag, extra):
        self.s, self.matrix, self.perm, self.B, self.body, self.tag, self.extra = s, matrix, perm, B, body, tag, extra

    def solve(self, b):
        kry.dump_system(_LazyMatrix(self.matrix, len(self.perm)), np.asarray(b)[self.perm], self.B, self.body, self.tag, self.extra)
        return self.s.solve(b)


class _LazyMatrix:
    """A matrix made at its first use (dump_system builds it only for the solves it writes)."""

    def __init__(self, make, n):
        self.make, self.shape = make, (n, n)


def _krylov_linear(T, free, nodes, tets, n, n3, perm, log, gpu=False):
    """The Krylov solver of a run: the rigid-body modes and the bodies of the retained dofs, in the order of the matrices."""
    own = kry.retained_rows(T, free, n)
    B = kry.rigid_modes(nodes, n, n3); body = kry.bodies(tets, len(nodes), n)
    Br = np.where((own >= 0)[:, None], B[np.maximum(own, 0)], 0.0); bo = np.where(own >= 0, body[np.maximum(own, 0)], -1)
    if perm is not None:
        Br, bo = Br[perm], bo[perm]
    return kry.Linear(np.ascontiguousarray(Br), bo, opts=dict(gpu=gpu), log=log)


def _jfnk_direction(resid, lift, u, rf, fac, opts=None):
    """The Newton direction with the consistent tangent of the step: J du = rf, J = d f_int / du (reduced), J v from a forward
    difference of the residual (resid(u) = restrict(F - f_int(u)), so J v = -(resid(u + h v) - resid(u)) / h), GMRES
    preconditioned by the secant factor ``fac`` and started from the secant step. Inexact Newton (Eisenstat and Walker): the
    direction is taken when it solves the consistent system to ``accept`` (relative), better than the secant step does;
    otherwise the secant step stands (info["fallback"]). Returns (du, info)."""
    import scipy.sparse.linalg as spla
    o = dict(rtol=0.05, restart=50, maxiter=4, eps=1e-7, accept=0.5)
    o.update(opts or {})
    n_ev = [1]
    un = float(np.abs(u).max()) + 1.0
    r0 = resid(u)                                       # the base of the differences, by the same function

    def J(v):
        vn = float(np.abs(v).max())
        if vn == 0.0:
            return np.zeros_like(v)
        h = o["eps"] * un / vn
        ut = u.copy()
        lift(ut, v, h)
        n_ev[0] += 1
        return -(resid(ut) - r0) / h

    m = len(rf)
    A = spla.LinearOperator((m, m), matvec=J, dtype=float)
    M = spla.LinearOperator((m, m), matvec=fac.solve, dtype=float)
    x0 = fac.solve(r0)                                  # the secant step: the start and the fallback
    rn0 = float(np.linalg.norm(r0)) + 1e-30
    res_sec = float(np.linalg.norm(J(x0) - r0)) / rn0   # how well the secant step solves the consistent system
    its = [0]

    def cb(_):
        its[0] += 1
    why = ""
    try:
        du, flag = spla.gmres(A, r0, x0=x0, M=M, rtol=o["rtol"], restart=o["restart"], maxiter=o["maxiter"], callback=cb,
                              callback_type="pr_norm")
    except Exception as exc:                            # noqa: BLE001  (a law that fails on the perturbed state)
        du, flag, why = x0, -1, f"{type(exc).__name__}: {exc}"[:200]
    res = float(np.linalg.norm(J(du) - r0)) / rn0 if flag >= 0 and np.all(np.isfinite(du)) else np.inf
    ok = res <= o["accept"] and res < res_sec
    if not ok:
        why = why or f"consistent residual {res:.2f} vs secant {res_sec:.2f}"
        du = x0
    return du, dict(gmres=int(its[0]), evals=int(n_ev[0]), fallback=not ok, why=why, res=res, res_sec=res_sec)


def solve(nodes, tets, mat, fixed, prescribed=None, fext=None, reinf=None,
          n_steps=20, max_iter=40, tol=1e-3, reaction_dofs=None, update_tangent=False,
          monitor_dof=None, relax=1.0, schedule=None, ngp=4, implicit=False, log=print, trace=None, on_step=None, ls="crisfield", tangent="secant",
          substep=0, accel=None, stall=(10, 0.05), criteria=None, crit_tol=(0.05, 0.05, 0.05, 5e-4), constraint=None, f0=None, reaction_fn=None, auto=None, on_commit=None,
          extra=None, geometry="linear", initial_stress=None, follow_springs=False, linsolve=None, element=None, stop_factor=None,
          jfnk_opts=None, control=None, arc=None, band="element", consistent_opts=None):
    """Incremental nonlinear solve.

    ``control``      : None (the runs of before: the load factor lam of every increment is given, the prescribed displacement or
                       the force follows it) or "arclength": the cylindrical arc length of Crisfield (1981) on the reduced system
                       (the free dofs, or q with u = T q + lam g): lam is an unknown of every increment, each iteration solves the
                       residual and the response to a unit lam with the same factor, the increment of the reduced displacement
                       keeps the norm of the arc, the root closest in direction to the increment so far is taken. The path is
                       followed past the peak, down a softening branch and through a snap-back, where a given lam stops.
                       ``arc`` dict(d0, d_min, d_max, max_inc, lam_end, easy, grow): the arc in units of lam at the elastic state
                       (d0 = the first step of the schedule, halved on an increment that does not converge down to d_min = d0/32,
                       grown by ``grow`` = 1.5 up to d_max = 2 d0 after an increment converged in at most ``easy`` = 6
                       iterations), the run ends at lam_end (the last station, 1) or after max_inc (4 n_steps) increments. Every
                       committed increment is a step of the history (lam, reaction, disp, iters, resid, ...), hist["arc"] the arc
                       of each, hist["arc_converged"] whether it converged. The secant matrix only (tangent="secant"), without the
                       ATENA criteria, the automatic stepping and the Anderson acceleration.

    ``consistent_opts``: None (the runs of before) or dict for tangent="consistent" (user, 29 Nov 2026: "why do we use secant and
                       not consistent tangent?"): ``below`` (None) the relative residual under which an iteration takes the consistent
                       tangent, the secant above it (secant first, consistent near convergence; None = consistent from the second
                       iteration on, as before); ``reg`` (1) the factor of the regularisation 1e-5 K_el in the non-symmetric matrix (0 = the
                       consistent tangent alone); ``max_iter`` (CT_ITER) the iterations of a consistent attempt before the secant
                       fallback; ``lu_order`` (None) "metis" for the METIS ordering of the LU; ``solve`` ("lu") "gmres" for GMRES
                       preconditioned by the secant factor of the step instead of the LU (``gmres_rtol`` 1e-6, ``gmres_maxiter``
                       300, the LU when GMRES fails); ``give_up`` (None) k: end a consistent attempt after k iterations without a
                       new best residual; ``line_search`` (None: Crisfield's, as the secant) "norm": eta = 1 halved while the
                       residual norm grows (the work criterion of Crisfield's search cut the near-mechanism directions of the
                       frictionless periodic unit to eta 0.2-0.3, 29 Nov 2026). M7 takes its forward-mode tangent (fesolver/m7_tangent.py), Cementitious2 response_crack(consistent).
                       FE_ITER_LOG=1 (any tangent) logs the relative residual of every iteration, the numbers unchanged.

    ``band``         : "element" (the runs of before: one crack band per element, element_bands) or "point": the band of every
                       Gauss point from its own volume (point_bands), HEX27 only.

    ``tangent="jfnk"``: the consistent (algorithmic) tangent by Jacobian-free Newton-Krylov: GMRES on J du = r, J v from
                       two residuals, preconditioned by the secant factor; ``jfnk_opts`` dict(rtol=0.05, restart=30, eps=1e-7).

    ``stop_factor``  : None (the runs of before: every step is solved), or f > 0: the run stops after a step whose relative
                       residual exceeds f x tol, as ATENA's STEP_STOP_RESIDUAL error factor (10 in the FLAT_MODULE_005 deck);
                       hist["stopped"] holds the step.

    ``element``      : None (TET10 or the wedges by their node count, the runs of before) or "HEX20": ``tets`` are the twenty-node
                       hexahedra of the swept mesh, ``ngp`` their rule (8 = 2x2x2 Hex20R, 27 = 3x3x3), the crack band V^(1/3)
                       (element_bands), the rovings built with element="HEX20". The geometric nonlinearity is refused on HEX20
                       (Hex20NotSupported).

    ``linsolve``     : the linear solves of the iterations, None (the environment variable FE_LINSOLVE, default "direct"),
                       "direct" (a factorisation of every tangent, the runs of before to the last digit) or "krylov"
                       (fesolver/krylov.py: inexact Newton with the forcing terms of Eisenstat and Walker, CG or GMRES,
                       smoothed-aggregation multigrid with the rigid-body modes, kept over iterations and steps and rebuilt
                       when the closed interface rows or the stiffness change, the factorisation as the fallback). The
                       counts of the Krylov solves are in hist["linsolve"].

    ``geometry``     : "linear" (small displacements, the default, the runs of before to the last digit) or "nonlinear": large
                       displacements and rotations, the Total Lagrangian formulation (Bathe, Sec. 6.2.3). The concrete takes the
                       Green-Lagrange strain and gives the second Piola-Kirchhoff stress with the initial-stress matrix
                       (internal_and_tangent, gnl); the rovings take the Green strain of their current chords and pull along
                       them (Reinforcement.gnl); with ``follow_springs`` the rows of the unilateral springs (interface elements,
                       bearing) turn with the material at every evaluation of the forces (Unilateral.follow, nodal_rotation),
                       without it they keep their undeformed normals. Supports and loads act on
                       the same material points as they move; their directions x, y, z stay the global ones (a rigid rig), and
                       a support normal to a facet ("n") and a force load keep the directions of the undeformed state.
    ``initial_stress``: the initial-stress matrix in the structural matrix of a geometrically nonlinear run: "full", "none" or
                       "positive" (internal_and_tangent, ksig). None (default): "full" on the sparse path of a small model (the
                       consistent tangent; an indefinite matrix goes to SuperLU), "none" on the compiled structure of a large one
                       (fe_struct.FAST and n >= MIN_DOFS: its matrix must stay SPD for CHOLMOD, a SuperLU of 10^5 dofs would not
                       fit). The forces are exact in every case, only the iterations differ: on the elastica check "none" takes
                       13 to 27 iterations per step, "full" 10 to 13, "positive" up to 30.
    ``extra``        : None, or dict(n, K, springs) for a bolted assembly: ``n`` dofs after the node dofs (twelve
                       per bolt, its two fastening points), ``K`` the constant symmetric matrix of the linear
                       members on all dofs (the shank beams and their centring springs), ``springs`` a list of
                       :class:`Unilateral` (the contact of the plates, the bearing of the shanks and heads).
                       ``fext``, ``f0`` and the constraint then have 3N + n entries.

    ``auto``         : dict(d0, d_min, d_max), automatic load stepping as a commercial code does it
                       (user, 4 Nov 2026: "apply it in load steps like a comercial fe software"), the sizes in
                       ``lam``: the schedule holds the output stations the increments land on, the size is kept
                       from one station to the next, an increment that does not converge goes back to the
                       committed state with half the size, two increments in a row within AUTO_EASY iterations
                       grow it by AUTO_GROW up to d_max. Only an increment at d_min that fails keeps its best
                       iterate, that increment alone. hist["inc"] holds every committed increment.
    ``on_commit``    : function (sig_gp) called after every committed increment.

    ``constraint``   : None (``fixed`` and ``prescribed`` are all the constraints), or dict(T, g): the
                       null-space matrix T (n x n_r) and the particular solution g (n,) of
                       ``constraints.build_T``, for ties between modules, u = T q + lam g; the system
                       is then T^T K T q = T^T r. ``fixed`` and ``prescribed`` stay empty.
    ``f0``           : permanent force vector (the self-weight), applied in full from the first
                       increment and not ramped; ``fext`` is the ramped part.
    ``reaction_fn``  : function (f_int, lam) -> the force recorded for the step, in place of the sum
                       over ``reaction_dofs`` (with ``constraint``, the reaction through the ties).

    ``criteria``     : None (the relative residual |r|/(|f_int| + |lam f_ext|) <= ``tol``), or
                       "atena": ATENA's four criteria of Theory Eq. 4.17 with the limits
                       ``crit_tol`` (the FLAT_MODULE_005 deck: 5 %, 5 %, 5 %, 5e-4), all of which must
                       hold -- relative displacement |du|/|u|, relative residual |r|/|f(u)|,
                       absolute residual max|r_k|/max|f_k|, energy sqrt(|du.r|/|u.f(u)|) --
                       and, if an increment does not converge, its best iterate chosen by the
                       residual criteria 2 and 3 (USE_BEST_ITERATION_FOR_CRITERION 2 3).

    ``stall``        : (window, fraction): an increment whose best residual has not improved
                       by the fraction over the last ``window`` iterations stops there (its
                       best iterate kept, or the increment halved with ``substep``) instead
                       of running to ``max_iter``; None runs every increment to the limit.

    ``accel``        : None, or "anderson": Anderson acceleration (depth 5) of the secant
                       fixed-point iteration, taken only when its iterate has a smaller
                       residual than the line-searched secant step (one extra residual
                       evaluation per iteration); the converged state is unchanged.

    ``substep``      : maximum number of halvings of a step that does not converge
                       (implicit scheme only; 0 = ATENA's deck, STEP_LOAD_REDUCTION
                       _ALLOWANCE 0, the best iterate is kept).  With n > 0 the
                       increment is halved from the last committed state, down to
                       1/2^n of the step, each converged sub-step committed (history
                       and ruptures irreversible), the increment doubled back after a
                       converged sub-step, and only a sub-step at the smallest size
                       that still fails keeps its best iterate.

    ``implicit``     : True = ATENA's scheme (the FLAT_MODULE_005 deck): the crack history
                       evaluated at the current iterate inside every iteration
                       (irreversible with respect to the last committed step), so
                       a crack forms within the step at the load that opens it;
                       the structural matrix is the secant of the current state
                       (Theory Sec. 2.2.9, "on the structural level secant matrix
                       is used"), updated each iteration (FULL_NR) or each step
                       (update_tangent="step"), the predictor uses the secant of
                       the committed state (TANGENT_PREDICTOR), the correction is
                       scaled by Crisfield's line search (eta in [0.1, 1],
                       unbalanced-energy limit 0.8, 3 iterations) and a step that
                       does not converge keeps its best iterate
                       (USE_BEST_ITERATION_FOR_CRITERION).  False = IMPLEX, the
                       history frozen at its extrapolation for the whole step (the
                       step is linear in the strain, the damage lags one step).

    ``fixed``        : dict dof->0 displacement (fully fixed dofs).
    ``prescribed``   : dict dof->final value, ramped linearly over ``n_steps``.
    ``fext``         : external force vector (3N,), ramped over the steps (0 if None).
    ``reinf``        : :class:`Reinforcement` or None.
    ``reaction_dofs``: dofs whose reaction sum is recorded each step.
    Returns dict with the step history (load factor, reaction, max displacement
    of the prescribed set) and the final state (u, stresses)."""
    nodes = np.asarray(nodes, float); tets = np.asarray(tets)
    n3 = 3 * len(nodes)
    if geometry not in ("linear", "nonlinear"):
        raise ValueError(f"geometry is 'linear' or 'nonlinear', not {geometry!r}")
    gnl = geometry == "nonlinear"
    etype = element_type(tets, element)
    if gnl and etype in ("HEX20", "HEX27"):
        raise Hex20NotSupported("geometry='nonlinear' (Total Lagrangian) is implemented for the TET10 solid only, not for the swept HEX20/HEX27 mesh: "
                                "run the Hex20 case geometrically linear or mesh it with Gmsh TET10")
    if gnl and reinf is not None:
        reinf.gnl = True
    extra = extra or {}
    nx = int(extra.get("n", 0)); Kx = extra.get("K"); springs = list(extra.get("springs") or [])
    n = n3 + nx
    B, V, W = _gp_B(nodes, tets, ngp, element)
    Lt = element_bands(nodes, tets, element)
    if band not in BANDS:
        raise ValueError(f"band is 'element' or 'point', not {band!r}")
    if band == "point":
        # (user, 28 Nov 2026: "crack band per Gauss point for Hex27"): the band of each point from its own volume; Hex20 and TET10 keep theirs
        if etype != "HEX27":
            raise ValueError(f"band='point' is implemented for HEX27, not for {etype}")
        Lt = point_bands(V, W)                           # FE_DEVICE=gpu takes it as well (gpu_c2 / gpu_m7, 28 Nov 2026)
    if control not in (None, "arclength", "indirect"):
        raise ValueError(f"control is None (the load factor given), 'arclength' or 'indirect', not {control!r}")
    if control is not None and (tangent != "secant" or criteria is not None or auto or accel):
        raise ValueError("control='arclength' runs on the secant matrix with the relative residual, without auto stepping or Anderson acceleration")
    prescribed = prescribed or {}
    fext = np.zeros(n) if fext is None else np.asarray(fext, float)
    # bond="slip" (user, 28 Nov 2026: "roving bond-slip"): the slip dofs of the roving nodes after all the others, three per
    # roving node (one used, the other two fixed): the vectors, the constant matrices and the constraint padded to them
    slip = reinf is not None and getattr(reinf, "bond", "perfect") == "slip"
    ns3 = 0
    if slip:
        # FE_DEVICE=gpu takes it as well: the slip dofs are dofs of the structure, the pieces carry them in fi / fw, the bond springs
        # are members of the device (fesolver/gpu_members.DeviceBond; user, 28 Nov 2026: "complete on CPU or complete on GPU")
        n_old = n
        ns3 = reinf.attach(n_old)
        nx += ns3; n = n3 + nx
        padv = lambda v: None if v is None else np.concatenate([np.asarray(v, float), np.zeros(n - len(v))])     # noqa: E731
        fext = padv(fext); f0 = padv(f0)
        if Kx is not None:
            Kx = sp.block_diag([Kx, sp.csr_matrix((ns3, ns3))]).tocsr()
        unused = np.r_[(reinf.slip_dofs[:, None] + np.array([1, 2])[None, :]).ravel(), reinf.slip_dofs[reinf.slip_fixed]]   # with the held slips
        if constraint is None:
            fixed = dict(fixed); fixed.update({int(d): 0.0 for d in unused if int(d) not in prescribed})
        else:
            kept = reinf.slip_dofs[~reinf.slip_fixed]
            Sel = sp.csr_matrix((np.ones(len(kept)), (kept - n_old, np.arange(len(kept)))), shape=(ns3, len(kept)))
            constraint = dict(constraint, T=sp.block_diag([constraint["T"], Sel]).tocsr(), g=padv(constraint["g"]))
        if reaction_fn is not None:                      # the reaction of the caller on its own dofs, without the slips
            _rfn = reaction_fn
            reaction_fn = lambda f_, l_: _rfn(f_[:n_old], l_)                                                         # noqa: E731
    spad = (lambda M: sp.block_diag([M, sp.csr_matrix((ns3, ns3))]).tocsr() if M.shape[0] < n else M) if slip else (lambda M: M)   # noqa: E731
    pres_dofs = np.array(sorted(prescribed), dtype=int)
    pres_val = np.array([prescribed[d] for d in pres_dofs]) if len(pres_dofs) else np.zeros(0)
    fix_dofs = np.array(sorted(fixed), dtype=int)
    con_dofs = np.concatenate([fix_dofs, pres_dofs]).astype(int) if len(pres_dofs) else fix_dofs
    free = np.setdiff1d(np.arange(n), con_dofs)
    if constraint is None:                               # the reduced system: the free dofs, or the null space of the ties
        reduce_K = lambda K: K[free][:, free]                                    # noqa: E731
        restrict = lambda v: v[free]                                             # noqa: E731
        def lift(ut, d, a=1.0):
            ut[free] += a * d
        gu = None
    else:
        Tc = constraint["T"].tocsr(); Tct = Tc.T.tocsr(); gu = np.asarray(constraint["g"], float)
        reduce_K = lambda K: (Tct @ K @ Tc).tocsc()                               # noqa: E731
        restrict = lambda v: Tct @ v                                              # noqa: E731
        def lift(ut, d, a=1.0):
            ut += a * (Tc @ d)
    f0 = np.zeros(n) if f0 is None else np.asarray(f0, float)
    F_at = lambda l: l * fext + (f0 if l > 0 else 0.0)                            # noqa: E731
    u = np.zeros(n)
    state = new_state(len(tets), len(B), mat)           # committed history
    if getattr(B, "fibres", None) is not None:
        state["ez"] = np.zeros((len(tets), len(B)))     # the enhanced thickness strains (shell.py)
    state_prev = state if state.get("own") else dict(kt=state["kt"].copy(), kc=state["kc"].copy(), frame=state["frame"], has=state["has"])
    sfz = state                                      # frozen (IMPLEX) state of the current step
    hist = dict(lam=[], reaction=[], disp=[], iters=[], resid=[])
    reaction_dofs = np.asarray(reaction_dofs if reaction_dofs is not None else pres_dofs, int)

    # Initial-stiffness (modified Newton): factorise the ELASTIC tangent once and
    # reuse it for every iteration and step. For softening materials this is the
    # robust choice -- the elastic operator overestimates the secant, so the
    # fixed-point iteration u <- u + Kel^{-1}(fext - fint) is a contraction and
    # converges monotonically, at the cost of more (cheap) iterations.
    _dev = [None]                                       # FE_DEVICE=gpu: the gpu_newton.DevicePath of the run, set below

    def conc(ut, want_K, st, frz=False, tg="secant"):
        """internal_and_tangent on the node dofs; the force over all dofs."""
        sink = _dev[0].sink() if _dev[0] is not None else None
        r = internal_and_tangent(nodes, tets, ut[:n3] if nx else ut, mat, Lt, B, V, W=W, want_K=want_K, state=st, freeze=frz, tangent=tg, memo=memo, gnl=gnl, ksig=initial_stress,
                                 element=element, sink=sink)
        return ((np.concatenate([r[0], np.zeros(nx)]),) + tuple(r[1:])) if nx else r

    memo = None

    def others(ut, f_):
        """The rovings, the linear members and the unilateral springs into the internal force. Geometrically nonlinear: the rows
        of the springs along the normals of ``ut`` (Unilateral.follow at every evaluation, so the residual is a smooth function of
        the displacement; turned once per increment, the large contact forces of a pretensioned joint jumped in direction at the
        start of an increment, and the WB1.0 quarter lost the equilibrium of its third step). Off by default: on the WB1.0 quarter
        (18 Nov 2026) the turned rows lost the equilibrium from w = 6.5 mm on (the rotation at a node comes from cracked elements,
        and the matrix has no derivative of it), with the rows fixed the same run converged at all 80 steps."""
        if gnl and follow_springs and springs:
            Rall = nodal_rotation(nodes, tets, ut[:n3])
            for sg in springs:
                sg.follow(lambda idx: Rall[idx], len(nodes))
        if reinf is not None:
            if _dev[0] is not None and hasattr(_dev[0], "rovings_add"):
                _dev[0].rovings_add(ut, f_)          # fesolver/gpu_place.py: the rovings on the side FE_DEVICE_PLACE gives them
            else:
                reinf.add(ut, f_)
        if _dev[0] is not None and hasattr(_dev[0], "springs_add"):
            _dev[0].springs_add(ut, f_, Kx, springs)   # fesolver/gpu_place.py: the linear members and the one-sided rows (FE_DEVICE_PLACE springs)
            return
        if Kx is not None:
            f_ += Kx @ ut
        for sg in springs:
            sg.add(ut, f_)

    # The structural matrix. fast: the blocks of fesolver/fe_struct.py (one pattern, T^T K T as one product, the
    # ordering of the factorisation found once); else the sparse matrices of before, summed and reduced one by one.
    fast = fs.FAST and tangent in ("secant", "jfnk") and n >= fs.MIN_DOFS          # jfnk: the secant blocks precondition
    krylov = (linsolve or kry.mode()) in ("krylov", "gpu-krylov")
    if (linsolve or kry.mode()) not in kry.MODES:
        raise ValueError(f"linsolve is direct, krylov, cudss or gpu-krylov, not {linsolve!r}")
    if os.environ.get("FE_DEVICE", "cpu") == "gpu":
        # FE_DEVICE=gpu is the device path or an error, never a silent run of the CPU code (coordinator, 28 Nov 2026, for the user's
        # "the whole simulation need to run on two versions, complete on CPU or complete on GPU")
        why = []
        if not fs.FAST:
            why.append("the compiled structure is off (FE_STRUCT=reference)")
        if tangent not in ("secant", "jfnk"):
            why.append(f"tangent={tangent!r} (the device path takes 'secant' and 'jfnk')")
        if n < fs.MIN_DOFS:
            why.append(f"{n} dofs, below fe_struct.MIN_DOFS = {fs.MIN_DOFS} (set FE_STRUCT_MIN_DOFS=0)")
        if gnl:
            why.append("the geometric nonlinearity (geometry='nonlinear') has no device kernels")
        if krylov:
            why.append(f"linsolve={(linsolve or kry.mode())!r} (the host Krylov solvers; the device Krylov families are FE_DEVICE_SOLVER)")
        if getattr(B, "fibres", None) is not None:
            why.append("the enhanced thickness strain of the shell wedges (fibres) has no device kernels")
        if not fk.FAST:
            why.append("the compiled point loop is off (FE_KERNELS=reference)")
        if len(B) <= 1:
            why.append("one integration point per element (the device kernels take the batched points, ngp > 1)")
        if why:
            raise ValueError("FE_DEVICE=gpu: this run cannot run on the device: " + "; ".join(why) + ". Run it with FE_DEVICE=cpu.")
    lin = None
    gdirect = None                                     # FE_LINSOLVE=cudss: the tangents factorised on the GPU (fesolver/gpu_linsolve.py)
    if (linsolve or kry.mode()) == "cudss":
        from . import gpu_linsolve as gls
        gdirect = gls.CudssTangents(gls.prec_mode(), log=log)

    def _lin_status(ut):
        """What the preconditioner reuse watches: the closed rows of the one-sided springs (interface elements, bearing), the
        ruptured roving pieces."""
        return dict(closed=np.concatenate([sg.closed(ut) for sg in springs]) if springs else None,
                    broken=int(reinf.broken.sum()) if reinf is not None and reinf.n_pieces else 0,
                    pieces=int(reinf.n_pieces) if reinf is not None else 0)
    if initial_stress is None:
        initial_stress = "none" if fast else "full"
    KW = "elements" if fast else True                  # what conc returns as the tangent
    if fast:
        members = ([reinf] if reinf is not None and reinf.n_pieces else []) + ([reinf.bond_member] if slip else []) + springs
        op = fs.Structure(n, tets, rank1=[(m.nodes, m.v) for m in members], const=[Kx] if Kx is not None else [],
                          T=None if constraint is None else Tc, free=free, dense_rank1=gnl)
        Ke0 = conc(np.zeros(n), KW, None)[1]
        D_el = op.blocks(Ke0, [m.stiff(np.zeros(n), True) if m is reinf else None for m in members])   # the concrete and the rovings, elastic
        Dfix = 1e-5 * D_el + op.Dconst                  # in every tangent: the regularisation (it keeps the cracked secant SPD) and the linear members
        Kel = D_el + op.Dconst + op.blocks(None, [None if m is reinf else m.stiff(np.zeros(n), True) for m in members])
        lu = op.analyse(Kel) if not (krylov or gdirect is not None) else op.analyse(Kel, factor=False)
        del Ke0, D_el

        def secant(Ke, ut, sym=True):
            """The solver and the matrix (its blocks) of the tangent at ``ut``: the elements, the members, the constants."""
            if gnl and reinf is not None:
                reinf.follow(ut)
            D = op.blocks(Ke, [m.stiff(ut) for m in members])
            D += Dfix
            return op.factor(D), D

        if os.environ.get("FE_LINSOLVE_DUMP") and not krylov and gdirect is None:
            # FE_LINSOLVE_DUMP on the direct path (krylov.dump_system): every solve of the CHOLMOD run is offered to the dump, the matrix
            # in the order of the factorisation (op.perm) with the right-hand side, the rigid-body modes and the bodies in that order;
            # FE_LINSOLVE_DUMP_KE=1 adds the element matrices of the concrete (Ke) and the elements (tets) for the matrix-free tests.
            meta = _krylov_linear(op.T, None, nodes, tets, n, n3, op.perm, log)
            want_ke = os.environ.get("FE_LINSOLVE_DUMP_KE") == "1"
            tag = os.environ.get("FE_LINSOLVE_DUMP_TAG", "tangent")
            direct_secant = secant

            def secant(Ke, ut, sym=True):                # noqa: F811  the same solver, the system written at its solves
                s_, D = direct_secant(Ke, ut, sym)
                extra = dict(Ke=lambda: Ke, tets=lambda: tets) if want_ke else None
                return _DumpSolve(s_, lambda: op.reduced_full(D), op.perm, meta.B, meta.body, tag, extra), D

            lu = _DumpSolve(lu, lambda: op.reduced_full(Kel), op.perm, meta.B, meta.body, tag, None)
        if krylov:                                       # FE_LINSOLVE=krylov: the tangent to fesolver/krylov.py, in the order of op
            lin = _krylov_linear(op.T, None, nodes, tets, n, n3, op.perm, log, (linsolve or kry.mode()) == "gpu-krylov")

            def secant(Ke, ut, sym=True):                # noqa: F811  the Krylov operator in place of the factorisation
                if gnl and reinf is not None:
                    reinf.follow(ut)
                D = op.blocks(Ke, [m.stiff(ut) for m in members])
                D += Dfix
                return _Permuted(lin.operator(op.reduced_full(D), True, _lin_status(ut), lambda D=D: _Permuted(op.factor(D), op.perm, inner=True)), op.perm), D

            lu = _Lazy(lambda: _Permuted(lin.operator(op.reduced_full(Kel), True, _lin_status(np.zeros(n)),
                                                     lambda: _Permuted(op.factor(Kel), op.perm, inner=True)), op.perm))
        if gdirect is not None:                          # FE_LINSOLVE=cudss: analyse(factor=False) keeps the natural order, cuDSS orders itself
            lu = None

            def secant(Ke, ut, sym=True):                # noqa: F811  the factorisation of cuDSS in place of CHOLMOD
                if gnl and reinf is not None:
                    reinf.follow(ut)
                D = op.blocks(Ke, [m.stiff(ut) for m in members])
                D += Dfix
                return gdirect.factor(op._reduced(D)), D

            lu = _Lazy(lambda: gdirect.factor(op._reduced(Kel)))
        Kmul = op.matvec
        memo = _Memo()                                   # the law is not evaluated twice at the same state (the accepted trial of the line search, the committed iterate)
        if os.environ.get("FE_DEVICE", "cpu") == "gpu" and not gnl and not krylov and getattr(B, "fibres", None) is None and fk.FAST and len(B) > 1:
            # FE_DEVICE=gpu (fesolver/gpu_newton.py, stage 1): strains, internal force, blocks of the concrete and of the members, the
            # reduced matrix and (with FE_LINSOLVE=cudss) its factorisation on the device; the laws and the Newton control stay here
            from . import gpu_newton as gnw
            from . import gpu_place as gpl
            near = body_r = None
            if gpl.wanted():                            # the study switches (fesolver/gpu_place.py): the rigid-body modes for AMG / Schwarz
                lin_ = _krylov_linear(op.T, None, nodes, tets, n, n3, None, log)
                near, body_r = lin_.B, lin_.body
            # without the study switches make_path gives gnw.DevicePath itself, the path of before
            _dev[0] = gpl.make_path(op, B, V, W, tets, Dfix, members, gdirect, log, reinf=reinf, near=near, body=body_r, springs=springs, Kx=Kx)

            def secant(Ke, ut, sym=True):                # noqa: F811  the tangent of the device
                if hasattr(_dev[0], "member_stiffs"):
                    ks = _dev[0].member_stiffs(members, ut)
                else:
                    ks = [m.stiff(ut) for m in members]
                D = _dev[0].tangent(Ke, ks)
                return _dev[0].factor(D), D

            Kmul = _dev[0].matvec
    else:
        pad = (lambda M: sp.bmat([[M, None], [None, sp.csr_matrix((nx, nx))]], format="csr")) if nx else (lambda M: M)   # noqa: E731
        _, Kel, _ = internal_and_tangent(nodes, tets, np.zeros(n3), mat, Lt, B, V, W=W, want_K=True, element=element)
        Kr = None
        if reinf is not None and not slip:
            Kr = reinf.tangent(np.zeros(n3), elastic=True)    # full elastic truss stiffness in the initial matrix
            Kel = Kel + Kr
        Kreg = pad(1e-5 * Kel)                              # keeps the secant tangent SPD when cracked
        Kel = pad(Kel)
        if slip:                                            # the rovings and their bond on all the dofs, slips included
            Kr = reinf.tangent(np.zeros(n), elastic=True)
            Kreg = Kreg + 1e-5 * Kr; Kel = Kel + Kr
        rpad = (lambda M: M) if slip else pad                  # noqa: E731
        if Kx is not None:
            Kel = Kel + Kx
        for sg in springs:
            Kel = Kel + spad(sg.tangent(np.zeros(n), elastic=True))
        Kff = reduce_K(Kel).tocsc()
        lu = _factor(Kff) if gdirect is None else _Lazy(lambda: gdirect.factor_full(Kff))

        creg = float((consistent_opts or {}).get("reg", 1.0))     # consistent_opts["reg"]: 1 = as before

        ct_order = (consistent_opts or {}).get("lu_order")      # consistent_opts["lu_order"]: None (COLAMD, as before) or "metis"

        def secant(K, ut, sym=True, factor=True):
            """The solver and the matrix of the tangent at ``ut`` (``factor`` False: the reduced matrix instead of its solver)."""
            K = pad(K) + (Kreg if (sym or creg == 1.0) else creg * Kreg)
            if reinf is not None:
                if gnl:
                    reinf.follow(ut)
                K = K + rpad(reinf.tangent(ut))
            if Kx is not None:
                K = K + Kx
            for sg in springs:
                K = K + spad(sg.tangent(ut))
            if not factor:
                return reduce_K(K).tocsr(), K
            if gdirect is not None and sym:              # FE_LINSOLVE=cudss: the symmetric tangents on the GPU
                return gdirect.factor_full(reduce_K(K)), K
            return _factor(reduce_K(K), sym, None if sym else ct_order), K

        if krylov:                                       # FE_LINSOLVE=krylov on the sparse matrices (a small model)
            lin = _krylov_linear(Tc if constraint is not None else None, free, nodes, tets, n, n3, None, log, (linsolve or kry.mode()) == "gpu-krylov")

            def secant(K, ut, sym=True):                 # noqa: F811
                K = pad(K) + Kreg
                if reinf is not None:
                    if gnl:
                        reinf.follow(ut)
                    K = K + rpad(reinf.tangent(ut))
                if Kx is not None:
                    K = K + Kx
                for sg in springs:
                    K = K + spad(sg.tangent(ut))
                Kr_ = sp.csr_matrix(reduce_K(K)); Kr_.sort_indices()
                return lin.operator(Kr_, sym, _lin_status(ut), lambda: _factor(Kr_.tocsc(), sym)), K

            lu = _Lazy(lambda: lin.operator(sp.csr_matrix(Kff), True, _lin_status(np.zeros(n)), lambda: _factor(Kff)))
        Kmul = lambda K, x: K @ x                           # noqa: E731

    lam_prev = 0.0
    d_auto, n_easy = (auto["d0"], 0) if auto else (None, 0)    # the size of the increment, kept across the stations
    lus, Ks = None, None                 # per-step secant operator (update_tangent == "step")
    lams = np.asarray(schedule, float) if schedule is not None else np.arange(1, n_steps + 1) / n_steps
    n_steps = len(lams)
    dstep = (abs(pres_val).max() / n_steps) if len(pres_val) else (float(np.abs(gu).max()) / n_steps if gu is not None and np.abs(gu).max() > 0 else 1.0)

    def attempt(lam_from, lam, sfz, frz, s, tg_mode=None):
        """One increment lam_from -> lam from the committed state in ``u``: predictor and
        iterations; returns (converged, residual, reference, iterations).  ``u`` holds the
        last iterate (the best one if the increment did not converge).  ``tg_mode`` overrides
        ``tangent`` for this attempt (the secant fallback of the consistent Newton)."""
        nonlocal lus, Ks
        tmode = tangent if tg_mode is None else tg_mode
        if update_tangent == "step" or implicit:
            # Secant stiffness of the last converged state, factorised once per
            # increment: the tangent predictor and, with update_tangent == "step",
            # the operator of all its iterations.
            _, Ks, _, _ = conc(u, KW, sfz, frz, ("secant" if tmode in ("consistent", "jfnk") else tmode))   # SPD predictor (CHOLMOD)
            lus, Ks = secant(Ks, u)
        solve_f = lus.solve if lus is not None else lu.solve
        Kpred = Ks if Ks is not None else Kel
        if lin is not None:                         # the predictor to its own tolerance, the iterations by the forcing terms
            lin.forcing.start(); lin.forcing.eta = lin.o["eta_pred"]
        # Linear predictor: move the prescribed dofs by their increment and let the
        # free dofs follow through the predictor stiffness, du_f = -K_ff^{-1} K_fp du_p
        # (+ K_ff^{-1} dfext).
        dup = np.zeros(n)
        if len(pres_dofs):
            dup[pres_dofs] = (lam - lam_from) * pres_val
        elif gu is not None:
            dup = (lam - lam_from) * gu
        lift(u, solve_f(restrict(F_at(lam) - F_at(lam_from) - (Kmul(Kpred, dup) if (not fast or dup.any()) else 0.0))))
        u[pres_dofs] = lam * pres_val               # impose the ramped displacement
        if gu is not None:
            u[:] += dup

        def resid(ut):
            ft_, _, _, _ = conc(ut, False, sfz, frz)
            others(ut, ft_)
            return restrict(F_at(lam) - ft_)

        best = (np.inf, None, 1.0)                  # (residual, iterate, reference) of the best iteration
        last_rel = 1.0; converged = False
        hx, hg = [], []                             # Anderson histories: iterates u_k and fixed-point images g(u_k)
        rh = []                                     # residual history for the stall test
        copts = consistent_opts or {}
        it_best = 0
        n_it = min(max_iter, int(copts.get("max_iter", CT_ITER))) if tmode == "consistent" else max_iter   # Newton converges in a few or not at all
        for it in range(n_it):
            want = (update_tangent is True) and it > 0
            tg = tmode
            if tmode == "hybrid":                    # secant far from equilibrium, consistent tangent once close
                tg = "fd" if (it > 0 and last_rel < 0.2) else "secant"
            elif tmode == "consistent" and copts.get("below") is not None:     # consistent_opts: secant first, consistent near convergence
                tg = "consistent" if (it > 0 and last_rel < float(copts["below"])) else "secant"
            elif tmode == "jfnk":                    # the laws give their secant matrices: the preconditioner of the consistent Newton
                tg = "secant"
            f_int, Kt, _, _ = conc(u, KW if want else False, sfz, frz, tg)
            others(u, f_int)
            rf = restrict(F_at(lam) - f_int)
            if _dev[0] is not None and hasattr(_dev[0], "norm"):
                rn = _dev[0].norm(rf)                   # fesolver/gpu_place.py: the same norm, timed (FE_PROFILE)
            else:
                rn = np.linalg.norm(rf)
            ref = np.linalg.norm(f_int) + np.linalg.norm(F_at(lam)) + 1e-6
            last_rel = rn / ref
            if ITER_LOG:                            # FE_ITER_LOG=1: the residual of every iteration (the numbers unchanged)
                log(f"       it {it:2d}  rel.res={last_rel:.3e}  matrix={'predictor' if not want else tg}")
            if lin is not None:                     # E2: the tolerance of the linear solve of this iteration
                lin.forcing.update(rn, (tol * ref) if criteria is None else crit_tol[1] * np.linalg.norm(f_int))
            if criteria == "atena":
                c2 = rn / (np.linalg.norm(f_int) + 1e-12); c3 = np.abs(rf).max() / (np.abs(f_int).max() + 1e-12)
                score = max(c2 / crit_tol[1], c3 / crit_tol[2])
                if score < best[0]:
                    best = (score, u.copy(), ref, rn, (c2, c3)); it_best = it
            elif rn < best[0]:
                best = (rn, u.copy(), ref); it_best = it
            if tmode == "consistent" and copts.get("give_up") and it - it_best >= int(copts["give_up"]):
                break       # consistent_opts["give_up"] k: no new best residual in k iterations, the secant fallback takes over
            if stall is not None and it >= stall[0]:
                rh.append(rn)
                if len(rh) > stall[0] + 1 and best[0] > (1 - stall[1]) * min(rh[:-stall[0]]):
                    break                                       # no progress over the window: stop, the best iterate stands
            elif stall is not None:
                rh.append(rn)
            if trace is not None:
                _, _, _, st_ = conc(u, False, sfz, frz)
                trace(dict(step=s, it=it, rel=rn / ref, cracked=int((st_["kt"][..., 2] > 0).sum()), kt_max=float(st_["kt"].max()),
                           alpha=hist.get("_alpha", None)))
            if criteria is None and rn <= tol * ref and it > 0:
                # hook of the matched joint (fesolver/joint_matched.py, 28 Nov 2026): the augmented Lagrangian updates its multipliers on
                # the converged iterate and the iterations go on while they move; no member with ``augment``: as before
                # FE_DEVICE=gpu: the rows of the member evaluated on the device (gpu_place.SolverPath.augment)
                aug = _dev[0].augment if (_dev[0] is not None and hasattr(_dev[0], "augment")) else (lambda sg_, u_: sg_.augment(u_))
                if any([aug(sg, u) for sg in springs if hasattr(sg, "augment")]):
                    best, rh[:] = (np.inf, None, 1.0), []
                    continue
                converged = True
                break
            if want and Kt is not None and tmode == "jfnk" and last_rel > (jfnk_opts or {}).get("on_below", 1.0):
                du = secant(Kt, u)[0].solve(rf)         # hybrid: the secant while far from equilibrium (jfnk_opts["on_below"])
            elif want and Kt is not None and tmode == "jfnk":
                # consistent Newton (25 Nov 2026, user: "it is concrete and plasticity, it is path dependent, so we need a consistent
                # tangent"): J du = r with J v the derivative of the internal force along v by a forward difference of two residuals,
                # every law evaluated from the history committed at the start of the step (the algorithmic tangent of the step:
                # concrete, rovings, springs alike), solved by GMRES preconditioned by the secant factor of this iterate; a solve that
                # fails falls back to the secant step
                fac = secant(Kt, u)[0]
                du, jinfo = _jfnk_direction(resid, lift, u, rf, fac, jfnk_opts)
                hist.setdefault("_jfnk", []).append(jinfo)
            elif want and Kt is not None and tg == "consistent" and copts.get("solve") == "gmres":
                # consistent_opts["solve"] "gmres": the consistent system by GMRES preconditioned by the secant factor of the step
                # (CHOLMOD, already there for the predictor), no LU; an unsolved system falls back to the LU of the matrix
                A_ct, _ = secant(Kt, u, sym=False, factor=False)
                du, n_g, ok_g = _ct_gmres(A_ct, rf, solve_f, float(copts.get("gmres_rtol", 1e-6)), int(copts.get("gmres_maxiter", 300)))
                hist.setdefault("_ct_gmres", []).append((n_g, bool(ok_g)))
                if not ok_g:
                    du = _factor(A_ct.tocsc(), False, ct_order).solve(rf)
                if os.environ.get("FE_CT_CHECK"):
                    # FE_CT_CHECK=1 (diagnostic, the numbers unchanged): the consistent matrix along the Newton direction against the
                    # central difference of the residual of the whole model (concrete, rovings, rows, linear members), and the secant
                    q = du / (np.linalg.norm(du) + 1e-300); hh = 1e-6 * max(np.abs(u).max(), 1e-3)
                    up_, um_ = u.copy(), u.copy(); lift(up_, hh * q); lift(um_, -hh * q)
                    Jq = -(resid(up_) - resid(um_)) / (2 * hh)
                    A_sec, _ = secant(conc(u, KW, sfz, frz, "secant")[1], u, sym=True, factor=False)
                    nj = np.linalg.norm(Jq) + 1e-300
                    du_s = _factor(A_sec.tocsc()).solve(rf)
                    log(f"       ct check: |K_ct q - FD|/|FD| = {np.linalg.norm(A_ct @ q - Jq) / nj:.2e}, |K_sec q - FD|/|FD| = "
                        f"{np.linalg.norm(A_sec @ q - Jq) / nj:.2e}, GMRES {n_g} it ok {ok_g}, |K_ct du - r|/|r| = "
                        f"{np.linalg.norm(A_ct @ du - rf) / (np.linalg.norm(rf) + 1e-300):.1e}, |du_ct| {np.linalg.norm(du):.3e} "
                        f"|du_sec| {np.linalg.norm(du_s):.3e} cos {du @ du_s / (np.linalg.norm(du) * np.linalg.norm(du_s) + 1e-300):.3f}")
            elif want and Kt is not None:               # full modified-Newton: secant tangent this iter
                du = secant(Kt, u, sym=(tg not in ("fd", "consistent")))[0].solve(rf)
            else:
                du = relax * solve_f(rf)
            if not np.all(np.isfinite(du)):
                break
            if criteria == "atena":
                c1 = np.linalg.norm(du) / (np.linalg.norm(u) + 1e-30)
                c4 = np.sqrt(abs(du @ rf) / (abs(u @ f_int) + 1e-30))
                hist["_crit"] = (c1, c2, c3, c4)
                if c1 <= crit_tol[0] and c2 <= crit_tol[1] and c3 <= crit_tol[2] and c4 <= crit_tol[3]:
                    converged = True
                    break
            dn = np.linalg.norm(du, np.inf)
            if dn > 10.0 * dstep:                      # a loose safety net only
                du *= 10.0 * dstep / dn
            t_ls = time.time() if _dev[0] is not None else None        # FE_DEVICE=gpu: the line search timed (FE_PROFILE, phase "linesearch")
            if implicit and ls == "crisfield" and not (tg == "consistent" and copts.get("line_search") == "norm"):
                alpha, _ = line_search(resid, u, du, lift, rf)
                if os.environ.get("FE_CT_CHECK"):
                    log(f"       line search alpha {alpha:.3g} ({tg})")
            else:
                alpha = 1.0
                for _ in range(6):
                    ut = u.copy(); lift(ut, du, alpha)
                    if np.linalg.norm(resid(ut)) < rn or alpha < 0.1:
                        break
                    alpha *= 0.5
            if t_ls is not None and hasattr(_dev[0], "phase"):
                _dev[0].phase("linesearch", time.time() - t_ls)
            if accel == "anderson" and it > 0:
                # fixed-point map g(u) = u + alpha du; Anderson mixing of the last m images
                # with constraints (25 Nov 2026) the full displacement vector is mixed: every iterate of the step satisfies
                # u = T q + g, and the Anderson weights sum to one, so the mixed iterate satisfies it as well
                if constraint is None:
                    uk = u[free].copy(); gk = uk + alpha * du
                else:
                    uk = u.copy(); gk = uk + alpha * (Tc @ du)
                hx.append(uk); hg.append(gk)
                if len(hx) > 6:
                    hx.pop(0); hg.pop(0)
                if len(hx) >= 2:
                    Fk = np.array([g - x for g, x in zip(hg, hx)])            # residuals of the map, (m+1, nf)
                    dF = (Fk[1:] - Fk[:-1]).T; dG = (np.array(hg[1:]) - np.array(hg[:-1])).T
                    gam, *_ = np.linalg.lstsq(dF, Fk[-1], rcond=None)
                    u_and = gk - dG @ gam
                    ut = u.copy(); ut2 = u.copy()
                    if constraint is None:
                        ut[free] = u_and; ut2[free] = gk
                    else:
                        ut[:] = u_and; ut2[:] = gk
                    r_and = np.linalg.norm(resid(ut))
                    r_plain = np.linalg.norm(resid(ut2))
                    if np.isfinite(r_and) and r_and < r_plain:
                        if constraint is None:
                            u[free] = u_and
                        else:
                            u[:] = u_and
                        hist["_alpha"] = float(alpha)
                        continue
            lift(u, du, alpha)
            hist["_alpha"] = float(alpha)
        if not converged and implicit and best[1] is not None:
            if criteria == "atena":
                u[:] = best[1]; rn, ref = best[3], best[2]  # ATENA: the best iteration by criteria 2 and 3
                hist["_crit"] = (np.nan,) + best[4] + (np.nan,)
            else:
                u[:] = best[1]; rn, ref = best[0], best[2]     # ATENA keeps the best iteration
        return converged, rn, ref, it + 1

    def arc_run():
        """control="arclength" (user, 28 Nov 2026: "add path following past the peak"): the cylindrical arc length of Crisfield
        (1981; Non-linear Finite Element Analysis of Solids and Structures, Vol. 1, Sec. 9.3) on the reduced system. The unknowns of
        an increment are the reduced displacement q (the free dofs, or u = T q + lam g with the ties) and the load factor lam; the
        prescribed displacement, the g of the ties and the ramped force all follow lam. Per iteration the same factor of the secant
        matrix K solves two right-hand sides: the residual r and the response to a unit lam, dq_f = K^-1 (f_ext - K u_p) (u_p the
        unit prescribed field). The correction dq = dq_r + dlam dq_f keeps the increment of the increment on the cylinder
        |Dq + dq| = radius, a quadratic in dlam; of its two roots the one whose increment makes the smallest angle with the
        increment so far is taken, and without a real root the point of the line closest to the cylinder (dlam = -b / 2a). The
        history, the line search, the stall test and the best iterate of an increment that does not converge are those of attempt."""
        nonlocal state, state_prev, sfz, lus, Ks
        o = dict(d0=float(lams[0]), d_min=None, d_max=None, max_inc=4 * n_steps, lam_end=float(lams[-1]), easy=6, grow=1.5,
                 tangent="secant", predictor="previous", trace=False, switch=None, switch_after=2, tau=None, tau_max=0.02, accept=1.5)
        o.update({k: v for k, v in (arc or {}).items() if v is not None})
        if o["tangent"] not in ("secant", "jfnk", "fd", "hybrid") or o["predictor"] not in ("previous", "tangent"):
            raise ValueError(f"arc tangent secant/jfnk/fd/hybrid, predictor previous/tangent, not {o['tangent']!r}/{o['predictor']!r}")
        # arc tangent "fd" / "hybrid" (28 Nov 2026, the stall of the WB1.0 quarter past its peak): the residual of the stalled
        # increments sits in a few softening crack bands, where the secant matrix is positive and the slope of the law negative;
        # the one scalar constraint fixes one such mode, not several, and the secant iteration stalls. "fd" assembles the
        # consistent tangent of every Gauss point by finite differences of its stress update (internal_and_tangent tangent="fd",
        # non-symmetric, SuperLU) in every iteration, "hybrid" only once the relative residual is under arc["hybrid_below"] (0.2),
        # the secant before; both on the sparse matrices (not the compiled structure, whose factor is CHOLMOD)
        if o["tangent"] in ("fd", "hybrid") and (fast or not implicit):
            raise ValueError("arc tangent 'fd'/'hybrid' needs the implicit history and the sparse matrices: set FE_STRUCT_MIN_DOFS above the dofs of the model")
        last_rel = 1.0
        # GMRES to a tight tolerance: near a limit point J is nearly singular, a small residual of the linear system is not a small
        # error of its solution, and the secant solution (whose residual is small where only a few points soften) is far off
        jo = dict(rtol=1e-8, restart=60, maxiter=2, eps=1e-7)
        jo.update(o.get("jfnk") or {})
        n_jfb = [0, 0]                                   # consistent solves taken, fallen back to the secant
        d0 = float(o["d0"]); d_min = float(o["d_min"] if o["d_min"] is not None else d0 / 32); d_max = float(o["d_max"] if o["d_max"] is not None else 2 * d0)
        lam_end, max_inc = float(o["lam_end"]), int(o["max_inc"])
        up = np.zeros(n)                                 # the unit prescribed field: u moves by dlam u_p with the load factor
        if len(pres_dofs):
            up[pres_dofs] = pres_val
        elif gu is not None:
            up = gu.copy()

        def move(ut, l_new, l_old):
            """The prescribed part of ``ut`` from the load factor l_old to l_new."""
            if len(pres_dofs):
                ut[pres_dofs] = l_new * pres_val
            elif gu is not None:
                ut += (l_new - l_old) * gu

        def resid_at(ut, l_):
            ft_, _, _, _ = conc(ut, False, sfz, frz)
            others(ut, ft_)
            return restrict(F_at(l_) - ft_)

        def consistent(rf, lam_, fac):
            """arc tangent="jfnk": the two right-hand sides with the consistent tangent of the step (the user's decision of 25 Nov 2026
            for the Newton of attempt, "we need a consistent tangent"; here, 28 Nov 2026, because the secant iteration diverges on a
            snap-back: on the cylinder the opening crack is driven by its secant, which is positive while its true slope is
            negative). J v = -(r(u + h v) - r) / h and the derivative of r in lam, b_f = (r(u + h u_p, lam + h) - r) / h, both by
            a forward difference from the history of the step; GMRES preconditioned by the secant factor ``fac`` from the secant
            solution, which stays where GMRES does not solve the consistent system better (as in _jfnk_direction). arc["jfnk"]:
            dict(rtol, restart, maxiter, eps) of GMRES and of the differences."""
            import scipy.sparse.linalg as spla
            un = float(np.abs(u).max()) + 1.0

            def J(v):
                vn = float(np.abs(v).max())
                if vn == 0.0:
                    return np.zeros_like(v)
                h_ = jo["eps"] * un / vn
                ut = u.copy(); lift(ut, v, h_)
                return -(resid_at(ut, lam_) - rf) / h_
            h_ = jo["eps"] * un / (float(np.abs(up).max()) + 1e-30)
            ut = u.copy(); move(ut, lam_ + h_, lam_)
            bf = (resid_at(ut, lam_ + h_) - rf) / h_
            m_ = len(rf)
            Aop = spla.LinearOperator((m_, m_), matvec=J, dtype=float)
            Mop = spla.LinearOperator((m_, m_), matvec=fac.solve, dtype=float)
            out = []
            for b_ in (rf, bf):
                x0 = fac.solve(b_); bn = float(np.linalg.norm(b_)) + 1e-30
                res_sec = float(np.linalg.norm(J(x0) - b_)) / bn
                try:
                    x, flag = spla.gmres(Aop, b_, x0=x0, M=Mop, rtol=jo["rtol"], restart=jo["restart"], maxiter=jo["maxiter"])
                except Exception:                        # noqa: BLE001  (a law that fails on the perturbed state)
                    x, flag = x0, -1
                res = float(np.linalg.norm(J(x) - b_)) / bn if flag >= 0 and np.all(np.isfinite(x)) else np.inf
                ok = res < res_sec
                out.append(x if ok else x0); n_jfb[0 if ok else 1] += 1
            return out

        def f_all(ut):
            ft_, _, _, _ = conc(ut, False, sfz, frz)
            others(ut, ft_)
            return ft_

        # control="indirect": the energy dissipated in an increment as its constraint (Gutierrez 2004, Int. J. Numer. Meth. Engng
        # 60:2329; with the switch from the arc length of Verhoosel, Remmers, Gutierrez 2009, IJNME 77:1290). For a law that unloads
        # along its secant (Cementitious2, M7's secant), the stored energy is u.f(u)/2, the work of all the external actions (the
        # reactions of the prescribed dofs included) over the increment is (f_0 + f_1).(u_1 - u_0)/2, so the energy dissipated is
        # D = (f_0 . u_1 - f_1 . u_0) / 2, zero in an elastic increment. The arc runs until an increment dissipates more than
        # ``switch`` x the stored energy (or an arc fails once the concrete dissipates), then every increment dissipates tau, the
        # dissipation of that increment: it is the crack that drives the increment, not the norm of all the displacements, so
        # the secant iteration follows a crack that opens while the structure unloads (a snap-back), where on the cylinder it
        # diverges (the secant of the crack is positive, its slope negative).
        # arc["work"] (28 Nov 2026, the stall of the WB1.0 quarter past its peak): "equilibrated" (default) or "internal". With
        # "internal" D takes the internal force f_int at all the dofs, also at the free ones, where at an iterate (and at a state
        # accepted at the relative residual tol) f_int differs from the applied force by the residual r. The work of that
        # imbalance over the displacements, r.q, enters D as noise: on the WB1.0 quarter (tol 5 %) it is larger than the dissipation
        # of an increment past the peak, the constraint follows the noise, tau is halved to its floor and the increments stall.
        # "equilibrated" takes the applied force at the free dofs (reduced: T^T f_int + r = T^T F), the internal force only along
        # the prescribed field (the reaction, the work conjugate of lam): D = (F_0.T q_1 - F_1.T q_0 + lam_1 P_0 - lam_0 P_1) / 2 with
        # P = g.f_int (u = T q + lam g), the form of Gutierrez (2004) with the external force, free of r.
        if o.get("work", "internal") not in ("equilibrated", "internal"):
            raise ValueError(f"arc work is 'equilibrated' or 'internal', not {o.get('work')!r}")
        eq_work = o.get("work", "internal") == "equilibrated"
        nq = len(restrict(np.zeros(n)))
        qc = np.zeros(nq); rc0 = np.zeros(nq)            # the reduced coordinates q of the committed state, its residual r
        mode = "cylinder"; tau = None; tau0 = None; tau_cap = None; D_prev = None; E_prev = 0.0; fc0 = np.zeros(n)
        lam = 0.0; dl = d0; Dq_prev = None; dlam_prev = None; q_ref = None; s = 0

        def dissipated(f1, u1, r1, q1):
            """The energy dissipated from the committed state (fc0, u0, rc0, qc) to (f1, u1, r1, q1) [N mm]: with arc work
            "equilibrated" the residuals' work r.q taken out (f_int.u + r.q = F.T q + lam P)."""
            D_ = 0.5 * (float(fc0 @ u1) - float(f1 @ u0))
            if eq_work:
                D_ += 0.5 * (float(rc0 @ q1) - float(r1 @ qc))
            return D_
        log(f"  arc length: d0 {d0:g}, d_min {d_min:g}, d_max {d_max:g} (in lam at the elastic state), to lam {lam_end:g} in at most {max_inc} increments")
        while lam < lam_end - 1e-12 and s < max_inc:
            sfz = state if (implicit or state.get("own")) else implex_extrapolate(state, state_prev)
            frz = not implicit
            u0, lam0 = u.copy(), lam
            if update_tangent == "step" or implicit:     # the secant of the committed state, as attempt
                _, Ks, _, _ = conc(u, KW, sfz, frz, "secant")
                lus, Ks = secant(Ks, u)
            s_op = lus if lus is not None else lu
            Kp = Ks if Ks is not None else Kel
            if lin is not None:                          # the predictor to its own tolerance, the iterations by the forcing terms
                lin.forcing.start(); lin.forcing.eta = lin.o["eta_pred"]
            dqf = s_op.solve(restrict(fext - Kmul(Kp, up)))
            nf = float(np.linalg.norm(dqf)) + 1e-30
            if q_ref is None:
                q_ref = nf                               # the arc in units of lam: the reduced response to a unit lam at the elastic state
            radius = dl * q_ref
            if mode == "dissipation":
                # the last increment scaled by the ratio of the dissipations (clipped): the direction of the path, its size by tau
                sc = float(np.clip(tau / max(D_prev, 1e-300), 0.25, 4.0))
                Dq = sc * Dq_prev; dlam = sc * dlam_prev
            elif o["predictor"] == "previous" and Dq_prev is not None:
                # the last increment, scaled to this arc: it carries the direction of the path, also where the path turns back
                # (a snap-back), which the secant response dq_f does not know
                sc = radius / (float(np.linalg.norm(Dq_prev)) + 1e-30)
                Dq = sc * Dq_prev; dlam = sc * dlam_prev
            else:
                sign = 1.0 if Dq_prev is None or float(Dq_prev @ dqf) >= 0 else -1.0     # the predictor goes on along the last increment
                dlam = sign * radius / nf
                Dq = dlam * dqf
            if lam0 + dlam > lam_end:                    # the last arc ends at lam_end
                sc = (lam_end - lam0) / dlam
                Dq = sc * Dq; dlam = lam_end - lam0; radius = float(np.linalg.norm(Dq))
            if lam0 <= 0 and f0.any():                    # the self-weight, in full in the first increment as in attempt
                Dq = Dq + s_op.solve(restrict(f0))
                radius = float(np.linalg.norm(Dq))
            lift(u, Dq); lam = lam0 + dlam; move(u, lam, lam0)
            best = (np.inf, None, lam, 1.0, None); converged = False; rh = []
            rn, ref = np.inf, 1.0
            last_rel = 1.0
            for it in range(max_iter):
                want = (update_tangent is True) and it > 0
                tg_it = "fd" if (o["tangent"] == "fd" or (o["tangent"] == "hybrid" and last_rel < float(o.get("hybrid_below", 0.2)))) else "secant"
                f_int, Kt, _, _ = conc(u, KW if want else False, sfz, frz, tg_it)
                others(u, f_int)
                rf = restrict(F_at(lam) - f_int)
                rn = _dev[0].norm(rf) if (_dev[0] is not None and hasattr(_dev[0], "norm")) else np.linalg.norm(rf)
                ref = np.linalg.norm(f_int) + np.linalg.norm(F_at(lam)) + 1e-6
                if lin is not None:
                    lin.forcing.update(rn, tol * ref)
                if rn < best[0]:
                    best = (rn, u.copy(), lam, ref, Dq.copy())
                if stall is not None:
                    if it >= stall[0]:
                        rh.append(rn)
                        if len(rh) > stall[0] + 1 and best[0] > (1 - stall[1]) * min(rh[:-stall[0]]):
                            break
                    else:
                        rh.append(rn)
                if rn <= tol * ref and it > 0:
                    converged = True
                    break
                last_rel = rn / ref
                if want and Kt is not None:
                    s_it, D_it = secant(Kt, u, sym=(tg_it == "secant"))
                else:
                    s_it, D_it = s_op, Kp
                if o["tangent"] == "jfnk" and implicit:
                    dqr, dqf = consistent(rf, lam, s_it)
                else:
                    dqr = s_it.solve(rf)                 # the two right-hand sides of the same factor
                    dqf = s_it.solve(restrict(fext - Kmul(D_it, up)))
                A = Dq + dqr
                a = float(dqf @ dqf); b = 2.0 * float(dqf @ A); c = float(A @ A) - radius ** 2
                disc = b * b - 4.0 * a * c
                if a <= 0:
                    break
                if mode == "dissipation":
                    # dlam from the constraint along the line u + dq_r + dlam dq_f: phi(dlam) = (f_0 . u - f(u) . u_0) / 2 - tau, the
                    # law at the trial from the history of the step. phi is flat where the cracks unload (a secant unloading
                    # dissipates nothing) and rises where they open, so its slope at a point says little: phi at 0 and at +-delta
                    # (half the last increment of lam), and the secant step toward zero on the side that moves phi toward zero, the
                    # shorter one if both do; none does: dlam = 0, the residual step alone
                    uA = u.copy(); lift(uA, dqr)
                    qA = qc + Dq + dqr

                    def phi_at(mu):
                        ut = uA.copy(); lift(ut, dqf, mu); move(ut, lam + mu, lam)
                        f_ = f_all(ut)
                        return dissipated(f_, ut, restrict(F_at(lam + mu) - f_), qA + mu * dqf) - tau
                    phA = phi_at(0.0)
                    if o["trace"]:                       # the share of the residuals' work in the constraint (arc work)
                        rq = 0.5 * (float(rc0 @ (qc + Dq)) - float(rf @ qc))
                        log(f"       it {it:2d}  D at the iterate {dissipated(f_int, u, rf, qc + Dq):+.4g} N mm (tau {tau:.4g}), of which the residuals' "
                            f"work (r_0.q - r.q_0)/2 {rq:+.4g} N mm ({'taken out' if eq_work else 'in D'}); |r| {rn:.4g}, |r_0| {np.linalg.norm(rc0):.4g}")
                    dlt = 0.5 * max(abs(dlam_prev or 0.0), 1e-3 * d0)
                    cands = []
                    # arc work "equilibrated": phi is flat along the elastic response dq_f (moving along it dissipates nothing), a
                    # difference of round-off there is no slope (it gave dlam = -4e7 on the bar at the switch): a difference under
                    # 1e-8 of the stored energy counts as flat, and the secant step is kept within 8 delta
                    flat = 1e-8 * (abs(E_prev) + abs(tau)) if eq_work else 0.0
                    for sg_ in (1.0, -1.0):
                        ph_ = phi_at(sg_ * dlt)
                        if (ph_ - phA) * (-phA) > 0 and abs(ph_ - phA) > flat:
                            mu_ = sg_ * dlt * (-phA) / (ph_ - phA)
                            cands.append(float(np.clip(mu_, -8 * dlt, 8 * dlt)) if eq_work else mu_)
                    disc = 1.0 if cands else -1.0
                    dl_it = min(cands, key=abs) if cands else 0.0
                elif disc >= 0:
                    r1, r2 = (-b - np.sqrt(disc)) / (2 * a), (-b + np.sqrt(disc)) / (2 * a)
                    dl_it = max((r1, r2), key=lambda r_: float((A + r_ * dqf) @ Dq))     # the smallest angle with the increment so far
                else:
                    dl_it = -b / (2 * a)                 # no intersection: the point of the line nearest the cylinder
                dq = dqr + dl_it * dqf
                if o["trace"]:                           # every iteration in the log: residual, the step in lam, the cylinder
                    log(f"       it {it:2d}  lam {lam:.5f}  rel.res {rn / ref:.2e}  dlam {dl_it:+.2e}  {mode} {'root' if disc >= 0 else 'no root'}  "
                        f"|dq_r| {np.linalg.norm(dqr):.2e}  |dq_f| {np.linalg.norm(dqf):.2e}  jfnk ok/fallback {n_jfb[0]}/{n_jfb[1]}")
                if not (np.all(np.isfinite(dq)) and np.isfinite(dl_it)):
                    break
                dn = np.linalg.norm(dq, np.inf)
                if dn > 10.0 * dstep:                    # the loose safety net of attempt
                    dq *= 10.0 * dstep / dn; dl_it *= 10.0 * dstep / dn
                eta = [1.0]

                def lift_l(ut, d, a_=1.0, eta=eta, dl_it=dl_it):
                    lift(ut, d, a_); move(ut, lam + a_ * dl_it, lam); eta[0] = a_

                def resid_l(ut, eta=eta, dl_it=dl_it):
                    ft_, _, _, _ = conc(ut, False, sfz, frz)
                    others(ut, ft_)
                    return restrict(F_at(lam + eta[0] * dl_it) - ft_)
                t_ls = time.time() if _dev[0] is not None else None    # FE_DEVICE=gpu: the line search timed (FE_PROFILE)
                if implicit and ls == "crisfield":
                    alpha, _ = line_search(resid_l, u, dq, lift_l, rf)
                else:
                    alpha = 1.0
                    for _ in range(6):
                        ut = u.copy(); lift_l(ut, dq, alpha)
                        if np.linalg.norm(resid_l(ut)) < rn or alpha < 0.1:
                            break
                        alpha *= 0.5
                if t_ls is not None and hasattr(_dev[0], "phase"):
                    _dev[0].phase("linesearch", time.time() - t_ls)
                lift(u, dq, alpha); move(u, lam + alpha * dl_it, lam); lam = lam + alpha * dl_it
                Dq = Dq + alpha * dq
            its = it + 1
            if not converged and implicit and best[1] is not None:
                u[:] = best[1]; lam = best[2]; rn, ref = best[0], best[3]; Dq = best[4]     # the best iterate, as attempt
            if not converged and o.get("dump"):          # diagnostics: the best iterate of an increment that did not converge
                f_d = f_all(u); r_d = restrict(F_at(lam) - f_d)
                np.savez(f"{o['dump']}_{s + 1:03d}_{mode}_{len(hist.get('_dumps', [])):03d}.npz", u=u, u0=u0, lam=lam, lam0=lam0, f=f_d, fc0=fc0,
                         r=r_d, rc0=rc0, q=qc + Dq, qc=qc, r_full=(Tc @ r_d) if constraint is not None else np.bincount(free, r_d, minlength=n), free=free,
                         tau=np.nan if tau is None else tau, rel=rn / ref, iters=its, rh=np.array(rh),
                         **(dict(nodes=nodes, tets=tets, row_nnz=np.diff(Tc.indptr) if constraint is not None else np.zeros(0), g=gu if gu is not None else up,
                                 roving_dofs=reinf.fi if reinf is not None else np.zeros(0)) if not hist.get("_dumps") else {}))
                hist.setdefault("_dumps", []).append(s + 1)
            at_floor = dl <= d_min * (1 + 1e-9)
            # arc["accept"] (28 Nov 2026, the WB1.0 quarter on the mesh of 3 layers): the secant iteration stagnates at a residual set
            # by the cracked state, not by the size of the increment (5.1-6.8 % against the tolerance 5 % from w = 1.9 mm on): halving
            # the arc or tau there did not bring it under the tolerance and the path crawled (42 increments for 0.23 mm). An increment
            # whose best iterate is within accept x tol (1.5) is kept as it is (not converged: an open dot), as the displacement
            # control keeps its best iterate (ATENA's USE_BEST_ITERATION); only one further off is halved
            if not converged and o.get("accept") and rn / ref <= float(o["accept"]) * tol:
                marginal = True
            else:
                marginal = False
            # the switch (28 Nov 2026, the WB1.0 quarter on the mesh of 3 layers): with arc["switch"] a number, as before, the first
            # increment that dissipates more than switch x the stored energy hands over to the dissipation; it did so at the first
            # crack (w 1.9 mm of a peak at 5.6 mm), tau was halved there on residuals of 5.3-6.6 % against the tolerance of 5 % and
            # 42 increments moved w by 0.23 mm. switch=None (default): the arc runs while it converges, the dissipation takes over
            # when the arc fails after arc["switch_after"] (2) halvings while the concrete dissipates (near the limit point)
            fails_arc = (o["switch"] is not None) or dl <= d0 / 2 ** int(o["switch_after"]) * (1 + 1e-9) or at_floor
            if not converged and not marginal and mode == "cylinder" and control == "indirect" and D_prev is not None and fails_arc and (D_prev > 1e-6 * E_prev or (eq_work and at_floor)):
                # the arc fails while the concrete dissipates, or (arc work "equilibrated") at its smallest size: the dissipation
                # takes over from the committed state. Without the residuals' work an elastic increment dissipates nothing to
                # round-off, so a bar that snaps back at its peak never shows a dissipating increment on the arc: the arc that
                # fails at d_min is the trigger there, tau then at least arc["tau_min"] = 1e-4 of the stored energy (the last
                # accepted best iterate of the arc is not taken: it is out of equilibrium)
                u[:] = u0; lam = lam0
                mode = "dissipation"
                tau = tau0 = float(o["tau"] or (max(D_prev, float(o.get("tau_min", 1e-4)) * E_prev) if eq_work else D_prev))
                tau_cap = max(4 * tau0, float(o["tau_max"]) * E_prev)
                log(f"     arc to lam={lam0 + dlam:.4f} not converged ({rn/ref:.1e}): the increments from here dissipate tau = {tau:.4g} N mm")
                continue
            noise_floor = tau0 / 64 if tau0 is not None else 0.0
            if not converged and not marginal and mode == "dissipation" and o.get("noise", 4.0) and best[1] is not None:
                # the resolution of the constraint (28 Nov 2026, the stall of the WB1.0 quarter): D of an iterate carries the work of
                # the residuals, (r_0.q - r.q_0)/2, 20 to 30 N mm on the WB1.0 quarter at its 5 % tolerance; the halving took tau
                # down to 3.9 N mm, below it, and the increments there followed the residuals, not the dissipation. tau is not halved
                # below arc["noise"] (4) times that work: an increment that fails there keeps its best iterate (open dot), as at the
                # floor tau0 / 64 before (a stop there ended the bond-slip run at w 4.2 mm, which the ruptures of the next increments
                # took on to 6.1 mm)
                f_b = f_all(u); r_b = restrict(F_at(lam) - f_b)
                noise_ = abs(0.5 * (float(rc0 @ (qc + Dq)) - float(r_b @ qc)))
                noise_floor = max(noise_floor, float(o.get("noise", 4.0)) * noise_)
                hist.setdefault("_noise", []).append(noise_)
            if not converged and not marginal and mode == "dissipation" and tau > noise_floor * (1 + 1e-9):
                u[:] = u0; lam = lam0
                tau = max(tau / 2, noise_floor)
                log(f"     increment not converged ({rn/ref:.1e}), halving the dissipation to tau = {tau:.4g} N mm"
                    + (f" (floor {noise_floor:.4g}: 4 x the work of the residuals)" if noise_floor > tau0 / 64 * (1 + 1e-9) else ""))
                continue
            if not converged and not marginal and mode == "cylinder" and dl > d_min * (1 + 1e-9):
                u[:] = u0; lam = lam0
                dl = max(dl / 2, d_min)
                log(f"     arc to lam={lam0 + dlam:.4f} not converged ({rn/ref:.1e}), halving the arc to {dl:.5f}")
                continue
            if lam < 0:
                u[:] = u0; lam = lam0
                log(f"  arc length: the path returns below lam = 0 after lam = {lam0:.4f}, the run ends")
                break
            # accept: commit the history and the ruptures of this increment (as the loop of the given lam)
            state_prev = state
            if reinf is not None:
                reinf.commit(u)
            _, _, sig_c, state = conc(u, False, state)
            sfz = state if implicit else sfz
            if on_commit is not None:
                on_commit(sig_c)
                if memo is not None:
                    memo.items.clear()
            s += 1; Dq_prev = Dq.copy(); dlam_prev = lam - lam0
            f_int, _, sig_gp, _ = conc(u, False, state)
            w_c = float(u @ f_int)
            w_ct, w_cc = concrete_work_split(nodes, tets, u[:n3], sig_gp, B, V, W)
            hist.setdefault("work_ct", []).append(w_ct); hist.setdefault("work_cc", []).append(w_cc)
            others(u, f_int)
            hist.setdefault("work_c", []).append(w_c); hist.setdefault("work_r", []).append(float(u @ f_int) - w_c)
            R = float(reaction_fn(f_int, lam)) if reaction_fn is not None else float(f_int[reaction_dofs].sum())
            d = float(np.abs(u[reaction_dofs]).max()) if len(reaction_dofs) else (float(lam * np.abs(gu).max()) if gu is not None else 0.0)
            hist["lam"].append(float(lam)); hist["reaction"].append(R); hist["disp"].append(d)
            hist["iters"].append(its); hist["resid"].append(float(rn / ref))
            hist.setdefault("w_mon", []).append(float(u[monitor_dof]) if monitor_dof is not None else d)
            nb = int(reinf.broken.sum()) if reinf is not None else 0
            hist.setdefault("broken", []).append(nb)
            hist.setdefault("substeps", []).append(1); hist.setdefault("subfail", []).append(0 if converged else 1)
            hist.setdefault("fallback", []).append(0)
            r_c = restrict(F_at(lam) - f_int)
            D_inc = dissipated(f_int, u, r_c, qc + Dq)                  # the energy dissipated in this increment [N mm]
            qc = qc + Dq; rc0 = r_c
            E_prev = 0.5 * float(u @ f_int)                             # the energy stored [N mm]
            hist.setdefault("arc", []).append(float(dl) if mode == "cylinder" else float(tau)); hist.setdefault("arc_converged", []).append(bool(converged))
            hist.setdefault("arc_mode", []).append(mode); hist.setdefault("dissipation", []).append(float(D_inc))
            if o["tangent"] == "jfnk":
                hist.setdefault("arc_jfnk", []).append([int(n_jfb[0]), int(n_jfb[1])]); n_jfb[0] = n_jfb[1] = 0
            log(f"  inc {s:3d}  lam={lam:.4f}  disp={d:.3f} mm  reaction={R:.4g}  iters={its}  rel.res={rn/ref:.1e}  broken={nb}  "
                + (f"arc={dl:.5f}" if mode == "cylinder" else f"tau={tau:.4g} N mm") + f"  D={D_inc:.4g} N mm"
                + ("" if converged else "  (best iterate)"))
            if on_step is not None:
                stop = on_step(s, u, state, reinf, sig_gp, hist) if getattr(on_step, "want_hist", False) else on_step(s, u, state, reinf)
                if stop is True:
                    break
            if stop_factor and rn / ref > stop_factor * tol:
                hist["stopped"] = int(s)
                log(f"  run stopped after increment {s}: residual {rn / ref:.1e} > {stop_factor:g} x the tolerance {tol:g} (ATENA STEP_STOP)")
                break
            fc0 = f_int.copy(); D_prev = D_inc
            if mode == "cylinder" and control == "indirect" and converged and o["switch"] is not None and D_inc > float(o["switch"]) * E_prev:
                mode = "dissipation"; tau = tau0 = float(o["tau"] or D_inc); tau_cap = max(4 * tau0, float(o["tau_max"]) * E_prev)
                log(f"  the increment dissipated {D_inc:.4g} N mm ({D_inc / E_prev:.1e} of the stored energy): the increments from here dissipate tau = {tau:.4g} N mm")
            elif converged and its <= o["easy"]:
                if mode == "cylinder":
                    dl = min(o["grow"] * dl, d_max)
                else:
                    tau = min(o["grow"] * tau, tau_cap)
        return state

    if control is not None:
        state = arc_run()
    for s, lam in enumerate(lams if control is None else [], 1):
        sfz = state if (implicit or state.get("own")) else implex_extrapolate(state, state_prev)
        frz = not implicit
        lam_from = lam_prev
        d_lam = lam - lam_from
        d_min = d_lam / 2 ** substep if (implicit and substep > 0) else d_lam
        if auto:
            d_lam, d_min = d_auto, auto["d_min"]
        lam_cur = lam_from; it_total = 0; n_sub = 0; n_fail = 0; n_fb = 0
        while lam_cur < lam - 1e-12:
            target = min(lam, lam_cur + d_lam)
            if auto and lam - target < 0.25 * d_lam:   # no sliver before a station
                target = lam
            u_commit = u.copy()
            converged, rn, ref, its = attempt(lam_cur, target, sfz, frz, s)
            if not converged and tangent == "consistent":
                # Newton on the consistent tangent fails across a jump (roving rupture, a crack band
                # localising): the increment again from the committed state with the secant iteration
                u[:] = u_commit
                log(f"     consistent Newton not converged ({rn/ref:.1e}): the increment again with the secant")
                converged, rn, ref, its2 = attempt(lam_cur, target, sfz, frz, s, tg_mode="secant")
                its += its2; n_fb += 1
            it_total += its; force_accept = False
            if not auto and not converged and d_lam <= d_min * (1 + 1e-9) and target < lam - 1e-12:
                # the smallest sub-step fails too: a genuine jump, which no step size follows under
                # displacement control; back to the committed state and take the rest of the deck step
                # in one increment, keeping its best iterate as ATENA does (one attempt, not a chain of
                # failed sub-steps that would commit non-equilibrium states one after the other)
                u[:] = u_commit
                log(f"     smallest sub-step failed ({rn/ref:.1e}): the rest of the step in one increment, best iterate kept")
                converged, rn, ref, its = attempt(lam_cur, lam, sfz, frz, s)
                it_total += its; target = lam; d_lam = lam - lam_cur; force_accept = True
            if converged or force_accept or d_lam <= d_min * (1 + 1e-9):
                # accept: commit the history and the ruptures of this increment
                state_prev = state
                if reinf is not None:
                    reinf.commit(u)
                # the history of the 3-D interface layer (fesolver/interface3d.py, user 29 Nov 2026: "this is a 3d interface layer"):
                # committed on every accepted increment, converged or best iterate, any criteria (review I2); an attempt that is
                # given up commits nothing (the law reads the committed history), so u_commit alone rolls it back. Members
                # without ``commit_on_accept`` (the bond springs commit with the rovings): as before
                for sg in springs:
                    if getattr(sg, "commit_on_accept", False):
                        sg.commit(u)
                f_c_, _, sig_c, state = conc(u, False, state)
                sfz = state if implicit else sfz
                if auto:
                    others(u, f_c_)
                    hist.setdefault("inc", []).append(dict(lam=float(target), reaction=float(f_c_[reaction_dofs].sum()), disp=float(np.abs(u[reaction_dofs]).max()) if len(reaction_dofs) else 0.0, iters=int(its), resid=float(rn / ref), converged=bool(converged), broken=int(reinf.broken.sum()) if reinf is not None else 0))
                if on_commit is not None:
                    on_commit(sig_c)
                    if memo is not None:
                        memo.items.clear()               # the hook may change the material (the crack spacing of the coupons)
                lam_cur = target; n_sub += 1
                if not converged:
                    n_fail += 1
                if n_sub > 1 or target < lam:
                    log(f"     sub-step {n_sub} to lam={target:.4f} (d={d_lam:.4f})  iters={its}  rel.res={rn/ref:.1e}  {'converged' if converged else 'best iterate'}")
                if auto:
                    n_easy = n_easy + 1 if (converged and its <= AUTO_EASY) else 0
                    if n_easy >= 2:
                        d_lam, n_easy = min(AUTO_GROW * d_lam, auto["d_max"]), 0
                elif converged and d_lam < lam - lam_cur:
                    d_lam = min(2 * d_lam, lam - lam_cur)
            else:
                u[:] = u_commit                            # back to the committed state, half the increment
                d_lam = max(d_lam / 2, d_min); n_easy = 0
                log(f"     increment to lam={target:.4f} not converged ({rn/ref:.1e}), halving to d={d_lam:.4f}")
        lam_prev = lam
        if auto:
            d_auto = d_lam
        it = it_total - 1
        f_int, _, sig_gp, _ = conc(u, False, state)
        w_c = float(u @ f_int)                          # u.f of the concrete alone
        w_ct, w_cc = concrete_work_split(nodes, tets, u[:n3], sig_gp, B, V, W)     # of which tension / compression
        hist.setdefault("work_ct", []).append(w_ct); hist.setdefault("work_cc", []).append(w_cc)
        others(u, f_int)
        # work split: at equilibrium u.f_int = sum over the prescribed dofs of u_i R_i (supports at zero, free dofs
        # without force), so with one prescribed displacement d for all load dofs F = u.f_c/d + u.f_r/d exactly;
        # u.f_r = sum_pieces N_p (elongation)_p is the textile's share of the reaction
        hist.setdefault("work_c", []).append(w_c); hist.setdefault("work_r", []).append(float(u @ f_int) - w_c)
        R = float(reaction_fn(f_int, lam)) if reaction_fn is not None else float(f_int[reaction_dofs].sum())
        d = float(np.abs(u[reaction_dofs]).max()) if len(reaction_dofs) else (float(lam * np.abs(gu).max()) if gu is not None else 0.0)
        hist["lam"].append(lam); hist["reaction"].append(R); hist["disp"].append(d)
        hist["iters"].append(it + 1); hist["resid"].append(float(rn / ref))
        hist.setdefault("w_mon", []).append(float(u[monitor_dof]) if monitor_dof is not None else d)
        nb = int(reinf.broken.sum()) if reinf is not None else 0
        hist.setdefault("broken", []).append(nb)
        hist.setdefault("substeps", []).append(n_sub); hist.setdefault("subfail", []).append(n_fail)
        hist.setdefault("fallback", []).append(n_fb)
        if criteria == "atena":
            hist.setdefault("crit", []).append([float(x) for x in hist.get("_crit", (np.nan,) * 4)])
            hist.setdefault("converged", []).append(bool(n_fail == 0))
        jf = hist.pop("_jfnk", None)                    # the consistent Newton of this step: GMRES iterations, fallbacks to the secant
        if jf:
            hist.setdefault("jfnk_gmres", []).append(int(sum(q["gmres"] for q in jf)))
            hist.setdefault("jfnk_fallback", []).append(int(sum(q["fallback"] for q in jf)))
        log(f"  step {s:2d}/{n_steps}  lam={lam:.3f}  disp={d:.3f} mm  reaction={R:.4g}  iters={it+1}  rel.res={rn/ref:.1e}  broken={nb}" + (f"  substeps={n_sub}" if n_sub > 1 else "")
            + (f"  jfnk: {len(jf)} solves, {sum(q['gmres'] for q in jf)} GMRES its, {sum(q['fallback'] for q in jf)} fallbacks"
               + (f" ({next(q['why'] for q in jf if q['why'])})" if any(q['why'] for q in jf) else "")
               + f", consistent residual {np.median([q['res'] for q in jf]):.3f} (secant step {np.median([q['res_sec'] for q in jf]):.2f}), "
               f"{sum(q['evals'] for q in jf)} residual evaluations" if jf else ""))
        if on_step is not None:
            stop = on_step(s, u, state, reinf, sig_gp, hist) if getattr(on_step, "want_hist", False) else on_step(s, u, state, reinf)   # snapshot hook (crack and rupture maps per step)
            if stop is True:
                break
        if stop_factor and rn / ref > stop_factor * tol:
            hist["stopped"] = int(s)
            log(f"  run stopped after step {s}: residual {rn / ref:.1e} > {stop_factor:g} x the tolerance {tol:g} (ATENA STEP_STOP)")
            break
    f_int, _, sig_gp, state = conc(u, False, state)
    hist.pop("_alpha", None); hist.pop("_crit", None)
    if lin is not None:
        hist["linsolve"] = kry.summary(lin.stats)
        log("  krylov: " + ", ".join(f"{k} {v}" for k, v in hist["linsolve"].items()))
        kry.write_stats(hist["linsolve"])
    if gdirect is not None:
        hist["linsolve"] = gdirect.summary()
        log("  cudss: " + ", ".join(f"{k} {v}" for k, v in hist["linsolve"].items()))
        kry.write_stats(hist["linsolve"])
        gdirect.free()
    if _dev[0] is not None:                             # FE_DEVICE=gpu: the seconds of the device phases
        hist["device"] = _dev[0].summary()
        log("  device: " + ", ".join(f"{k} {v}" for k, v in hist["device"].items()))
    return dict(u=u, hist=hist, sig_gp=sig_gp, Lt=Lt, nodes=nodes, tets=tets, free=free, state=state)


def solve_arclength(nodes, tets, mat, fixed, prescribed, reinf=None, dl0=1 / 30, dl_min=1 / 480, dl_max=1 / 30,
                    max_inc=400, max_iter=40, tol=5e-2, ngp=4, implicit=True, reaction_dofs=None, monitor_dof=None,
                    log=print, on_step=None, lam_end=1.0, stall=(10, 0.05)):
    """Cylindrical arc-length (Crisfield 1981) on a prescribed-displacement load: the prescribed
    dofs move by ``lam`` times their final value, the free displacement increment of an arc
    has the norm ``dl`` times the norm of the response to a unit ``lam``, and ``lam`` is the
    unknown that follows the equilibrium path through the limit points and snap-backs that
    displacement control jumps across (ATENA's ARC-LENGTH method). History as in
    :func:`solve`: ``implicit`` evaluates the crack history at the iterate (ATENA), else IMPLEX.
    The arc ``dl`` (in units of ``lam``) halves when an increment does not converge, down to
    ``dl_min`` (then the best iterate stands, as ATENA), and doubles after an increment that
    converged in five iterations or fewer, up to ``dl_max``.  Ends at ``lam_end`` or after
    ``max_inc`` increments.  hist: lam, reaction, w_mon, iters, resid, broken, dl."""
    nodes = np.asarray(nodes, float); tets = np.asarray(tets)
    n = 3 * len(nodes); T = len(tets)
    B, V, W = _gp_B(nodes, tets, ngp); Lt = element_bands(nodes, tets)
    pres_dofs = np.array(sorted(prescribed), dtype=int)
    pres_val = np.array([prescribed[d] for d in pres_dofs])
    fix_dofs = np.array(sorted(fixed), dtype=int)
    con_dofs = np.concatenate([fix_dofs, pres_dofs]).astype(int)
    free = np.setdiff1d(np.arange(n), con_dofs)
    reaction_dofs = np.asarray(reaction_dofs if reaction_dofs is not None else pres_dofs, int)
    u = np.zeros(n); lam = 0.0
    state = new_state(T, ngp, mat)
    state_prev = state if state.get("own") else dict(kt=state["kt"].copy(), kc=state["kc"].copy(), frame=state["frame"], has=state["has"])
    _, Kel, _ = internal_and_tangent(nodes, tets, np.zeros(n), mat, Lt, B, V, W=W, want_K=True)
    if reinf is not None:
        Kel = Kel + reinf.tangent(np.zeros(n), elastic=True)
    Kreg = 1e-5 * Kel
    hist = dict(lam=[], reaction=[], w_mon=[], iters=[], resid=[], broken=[], dl=[], disp=[])
    up = np.zeros(n); up[pres_dofs] = pres_val                        # the unit prescribed field
    dstep = abs(pres_val).max() * dl0

    def forces(uu, sfz, frz):
        f, _, _, _ = internal_and_tangent(nodes, tets, uu, mat, Lt, B, V, W=W, want_K=False, state=sfz, freeze=frz)
        if reinf is not None:
            reinf.add(uu, f)
        return f

    def operator(uu, sfz, frz):
        _, Ks, _, _ = internal_and_tangent(nodes, tets, uu, mat, Lt, B, V, W=W, want_K=True, state=sfz, freeze=frz)
        Ks = Ks + Kreg
        if reinf is not None:
            Ks = Ks + reinf.tangent(uu)
        lus = _factor(Ks[free][:, free])
        duf = np.zeros(n); duf[free] = -lus.solve((Ks @ up)[free])         # response of the free dofs to a unit lam
        return lus, duf

    dl = dl0; du_prev = None; inc = 0; n_fail = 0
    while lam < lam_end - 1e-12 and inc < max_inc:
        sfz = state if (implicit or state.get("own")) else implex_extrapolate(state, state_prev); frz = not implicit
        u0, lam0 = u.copy(), lam
        lus, duf = operator(u0, sfz, frz)
        norm_duf = np.linalg.norm(duf[free]) + 1e-30
        # predictor: dlam = +-dl along the previous direction, the arc radius from its free increment
        sign = 1.0 if du_prev is None or (du_prev[free] @ duf[free]) >= 0 else -1.0
        dlam = sign * dl
        if lam0 + dlam > lam_end:
            dlam = lam_end - lam0
        radius = abs(dlam) * norm_duf
        Du = dlam * (duf + up); u = u0 + Du; lam = lam0 + dlam
        best = (np.inf, None, None, 1.0); converged = False; rh = []
        for it in range(max_iter):
            f_int = forces(u, sfz, frz)
            rf = -f_int[free]; rn = np.linalg.norm(rf); ref = np.linalg.norm(f_int) + 1e-6
            if rn < best[0]:
                best = (rn, u.copy(), lam, ref)
            if rn <= tol * ref and it > 0:
                converged = True; break
            rh.append(rn)
            if stall is not None and len(rh) > stall[0] + 1 and best[0] > (1 - stall[1]) * min(rh[:-stall[0]]):
                break
            if it > 0:
                lus, duf = operator(u, sfz, frz)                         # secant of the iterate (FULL_NR)
            dur = np.zeros(n); dur[free] = lus.solve(rf)
            # cylindrical constraint on the free increment: ||Du_f + dur_f + dlam duf_f|| = radius
            Df = Du[free] + dur[free]; a = duf[free] @ duf[free]; b = 2.0 * (duf[free] @ Df); c = Df @ Df - radius ** 2
            disc = b * b - 4 * a * c
            if disc < 0 or a <= 0:
                break                                                     # no intersection: the arc is too long
            roots = ((-b - np.sqrt(disc)) / (2 * a), (-b + np.sqrt(disc)) / (2 * a))
            dlam_it = max(roots, key=lambda r_: (Df + r_ * duf[free]) @ Du[free])   # the root that continues the path
            du = dur + dlam_it * (duf + up)
            if not np.all(np.isfinite(du)):
                break
            dn = np.linalg.norm(du[free], np.inf)
            if dn > 10.0 * dstep:
                du *= 10.0 * dstep / dn; dlam_it *= 10.0 * dstep / dn
            u = u + du; lam += dlam_it; Du = u - u0
        if not converged and best[1] is not None:
            u, lam, rn, ref = best[1], best[2], best[0], best[3]
        if not converged and dl > dl_min * (1 + 1e-9):
            u, lam = u0, lam0; dl = max(dl / 2, dl_min); n_fail += 1
            log(f"     arc not converged ({rn/ref:.1e}), halving dl to {dl:.5f}")
            continue
        # accept (converged, or the smallest arc with its best iterate)
        state_prev = state
        if reinf is not None:
            reinf.commit(u)
        f_int, _, _, state = internal_and_tangent(nodes, tets, u, mat, Lt, B, V, W=W, want_K=False, state=state)
        if reinf is not None:
            reinf.add(u, f_int)
        inc += 1; du_prev = u - u0
        R = float(f_int[reaction_dofs].sum()); nb = int(reinf.broken.sum()) if reinf is not None else 0
        wm = float(u[monitor_dof]) if monitor_dof is not None else float(np.abs(u[reaction_dofs]).max())
        hist["lam"].append(float(lam)); hist["reaction"].append(R); hist["w_mon"].append(wm); hist["iters"].append(it + 1)
        hist["resid"].append(float(rn / ref)); hist["broken"].append(nb); hist["dl"].append(float(dl)); hist["disp"].append(float(abs(lam) * abs(pres_val).max()))
        log(f"  inc {inc:3d}  lam={lam:.4f} ({lam * abs(pres_val).max():.3f} mm)  w_mon={wm:.3f}  reaction={R:.4g}  iters={it+1}  rel.res={rn/ref:.1e}  broken={nb}  dl={dl:.5f}{'' if converged else '  (best iterate)'}")
        if on_step is not None:
            on_step(inc, u, state, reinf)
        if converged and it + 1 <= 5:
            dl = min(2 * dl, dl_max)
    return dict(u=u, hist=hist, state=state, nodes=nodes, tets=tets, free=free)


def solve_indirect(nodes, tets, mat, fixed, load_nodes, control, targets, reinf=None,
                   max_iter=30, tol=2e-2, cap=2.0, update_every=1, ngp=4, implicit=False, log=print):
    """Indirect displacement control (de Borst 1987), ATENA's ARC-LENGTH deck
    for a snap-back; ``implicit`` as in :func:`solve` (the crack history at the
    current iterate, Crisfield's line search, the best iterate of a step that
    does not converge).  The load is a unit
    downward force spread over ``load_nodes`` scaled by the unknown factor
    ``lam`` (so ``lam`` is the total force in N); the control is the scalar
    ``c . u`` with ``control`` the (3N,) vector ``c`` (here the mean slide of the
    right support line, the elongation of the underside over the span), driven
    to each value of ``targets`` in turn.  The response to the unit load and to
    the residual are solved with the per-step secant stiffness of the last
    converged state; the load factor follows from the constraint.  This follows
    the snap-back at a crack, where the deflection of the loaded line does not
    grow monotonically.  hist: F (N), disp (mean deflection of the load nodes,
    mm), control, iters, resid (+ aliases reaction, disp)."""
    nodes = np.asarray(nodes, float); tets = np.asarray(tets)
    n = 3 * len(nodes); T = len(tets)
    B, V, W = _gp_B(nodes, tets, ngp); Lt = element_bands(nodes, tets)
    fix_dofs = np.array(sorted(fixed), dtype=int)
    free = np.setdiff1d(np.arange(n), fix_dofs)
    load_nodes = np.asarray(load_nodes, int)
    fref = np.zeros(n); fref[3 * load_nodes + 2] = -1.0 / len(load_nodes)
    c = np.asarray(control, float)
    u = np.zeros(n); lam = 0.0
    state = new_state(T, ngp, mat)
    _, Kel, _ = internal_and_tangent(nodes, tets, np.zeros(n), mat, Lt, B, V, W=W, want_K=True)
    if reinf is not None:
        Kel = Kel + reinf.tangent(np.zeros(n), elastic=True)
    Kreg = 1e-5 * Kel
    hist = dict(F=[], disp=[], control=[], iters=[], resid=[], reaction=[])

    state_prev = state if state.get("own") else dict(kt=state["kt"].copy(), kc=state["kc"].copy(), frame=state["frame"], has=state["has"])
    sfz = [state]                                   # the frozen (extrapolated) state of the current step

    frz = not implicit

    def resid(uu, ll):
        f, _, _, _ = internal_and_tangent(nodes, tets, uu, mat, Lt, B, V, W=W, want_K=False, state=sfz[0], freeze=frz)
        if reinf is not None:
            reinf.add(uu, f)
        return ll * fref - f, f

    for s, tgt in enumerate(targets, 1):
        sfz[0] = state if (implicit or state.get("own")) else implex_extrapolate(state, state_prev)
        _, Ks, _, _ = internal_and_tangent(nodes, tets, u, mat, Lt, B, V, W=W, want_K=True, state=sfz[0], freeze=frz)
        Ks = Ks + Kreg
        if reinf is not None:
            Ks = Ks + reinf.tangent(u)
        lus = _factor(Ks[free][:, free])
        duf = np.zeros(n); duf[free] = lus.solve(fref[free])            # response to the unit load
        dlam = (tgt - c @ u) / (c @ duf)                                  # predictor on the constraint
        u = u + dlam * duf; lam += dlam
        rn = ref = 1.0
        best = (np.inf, None, None, 1.0)
        for it in range(max_iter):
            r, f_int = resid(u, lam)
            rn = np.linalg.norm(r[free]); ref = np.linalg.norm(f_int) + abs(lam) * np.linalg.norm(fref) + 1e-6
            if rn < best[0]:
                best = (rn, u.copy(), lam, ref)
            if rn <= tol * ref and it > 0:
                break
            if update_every and it > 0 and it % update_every == 0:
                # re-form the secant at the current iterate (damage of the trial history):
                # the per-step operator goes stale as soon as a row cracks within the step
                _, Ks, _, _ = internal_and_tangent(nodes, tets, u, mat, Lt, B, V, W=W, want_K=True, state=sfz[0], freeze=frz)
                Ks = Ks + Kreg
                if reinf is not None:
                    Ks = Ks + reinf.tangent(u)
                lus = _factor(Ks[free][:, free])
                duf = np.zeros(n); duf[free] = lus.solve(fref[free])
            dur = np.zeros(n); dur[free] = lus.solve(r[free])
            dlam = (tgt - c @ (u + dur)) / (c @ duf)
            du = dur + dlam * duf
            if not np.all(np.isfinite(du)):
                break
            dn = np.linalg.norm(du, np.inf)
            if dn > cap:
                du *= cap / dn; dlam *= cap / dn
            if implicit:
                lam0 = lam
                duf_ = du[free]
                alpha, _ = line_search(lambda ut: resid(ut, lam0 + dlam * ((ut[free] - u[free]) @ duf_) / max(duf_ @ duf_, 1e-30))[0][free],
                                       u, duf_, free, r[free])
            else:
                alpha = 1.0
                for _ in range(6):
                    rt, _ = resid(u + alpha * du, lam + alpha * dlam)
                    if np.linalg.norm(rt[free]) < rn or alpha < 0.1:
                        break
                    alpha *= 0.5
            u = u + alpha * du; lam += alpha * dlam
        else:
            if implicit and best[1] is not None:            # ATENA: the best iteration of a step that did not converge
                u, lam, rn, ref = best[1], best[2], best[0], best[3]
        state_prev = state
        if reinf is not None:
            reinf.commit(u)
        f_int, _, sig_gp, state = internal_and_tangent(nodes, tets, u, mat, Lt, B, V, W=W, want_K=False, state=state)  # implicit commit
        d = float(-u[3 * load_nodes + 2].mean())
        hist["F"].append(float(lam)); hist["reaction"].append(float(lam)); hist["disp"].append(d)
        hist["control"].append(float(c @ u)); hist["iters"].append(it + 1); hist["resid"].append(float(rn / ref))
        nb = int(reinf.broken.sum()) if reinf is not None else 0
        hist.setdefault("broken", []).append(nb)
        log(f"  step {s:3d}/{len(targets)}  opening={c @ u:.3f} mm  deflection={d:.3f} mm  F={lam:.1f} N  iters={it+1}  rel.res={rn/ref:.1e}  broken={nb}")
    return dict(u=u, hist=hist, state=state, nodes=nodes, tets=tets, free=free)
