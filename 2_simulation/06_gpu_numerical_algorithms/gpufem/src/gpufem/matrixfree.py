"""M4: matrix-free elasticity for Q1 and Q2 hexahedra with sum factorisation.

A Q_p element has (p+1)^3 nodes on a tensor grid of the reference cube, and its basis is a
product of 1-D Lagrange polynomials, N_a(xi) = l_i(xi_0) l_j(xi_1) l_k(xi_2). At the (p+1)^3
Gauss points the reference gradient of a field is therefore a Kronecker product of 1-D matrices,

    du/dxi_0 = (B ⊗ B ⊗ D) u,   du/dxi_1 = (B ⊗ D ⊗ B) u,   du/dxi_2 = (D ⊗ B ⊗ B) u,

with B[q, i] = l_i(x_q) and D[q, i] = l_i'(x_q). Applying it one direction at a time (sum
factorisation) costs O(p^4) per element instead of O(p^6) for a dense element matrix. The
operator y = K x then runs per element: gather -> gradients -> strain -> stress -> transposed
gradients -> scatter, and never stores K. Per quadrature point it keeps dxi/dx (9 numbers) and
w det J (1 number).

Local numbering here is lexicographic (a = i + n*(j + n*k), x fastest), not the VTK order of
`gpufem.mesh`; `q_mesh(mesh, 1)` converts a Hex8 mesh. Q2 meshes are built from a Hex8 mesh by
placing the extra nodes with the trilinear map of each element, so a perturbed Hex8 mesh gives
distorted Q2 elements.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from . import core
from .element import shape_functions
from .mesh import HexMesh

VTK_TO_LEX = np.array([0, 1, 3, 2, 4, 5, 7, 6])   # Hex8: lexicographic local node -> VTK local node

# Nonzeros of the B column of DOF (a, c): Voigt rows and the gradient component they hold.
_B_ROW = ((0, 4, 5), (1, 3, 5), (2, 3, 4))
_B_GRAD = ((0, 2, 1), (1, 2, 0), (2, 1, 0))


@dataclass(frozen=True)
class QMesh:
    nodes: np.ndarray        # (n_nodes, 3)
    elements: np.ndarray     # (ne, (p+1)^3) node ids, lexicographic local order
    node_index: np.ndarray   # (n_nodes, 3) index on the (p*nx+1, p*ny+1, p*nz+1) node grid
    shape: tuple             # (nx, ny, nz) elements per direction
    p: int

    @property
    def n_nodes(self) -> int:
        return self.nodes.shape[0]

    @property
    def n_elements(self) -> int:
        return self.elements.shape[0]

    @property
    def n_dofs(self) -> int:
        return 3 * self.n_nodes

    def face_nodes(self, axis: int, side: int) -> np.ndarray:
        target = 0 if side == 0 else self.p * self.shape[axis]
        return np.flatnonzero(self.node_index[:, axis] == target)


def q_mesh(mesh: HexMesh, p: int = 1) -> QMesh:
    """Q_p mesh on the elements of a structured Hex8 mesh (p = 1 reuses the nodes)."""
    if p == 1:
        return QMesh(mesh.nodes, np.ascontiguousarray(mesh.elements[:, VTK_TO_LEX]), mesh.node_index,
                     mesh.shape, 1)
    nx, ny, nz = mesh.shape
    NX, NY, NZ = p * nx + 1, p * ny + 1, p * nz + 1
    r = np.arange(p + 1)
    li, lj, lk = np.meshgrid(r, r, r, indexing="ij")
    loc = np.stack([li.ravel(order="F"), lj.ravel(order="F"), lk.ravel(order="F")], axis=1)  # lex, x fastest
    grid = p * mesh.elem_index[:, None, :] + loc[None, :, :]                                # (ne, nn, 3)
    elements = grid[..., 0] + NX * (grid[..., 1] + NY * grid[..., 2])
    xi = -1.0 + 2.0 * loc / p                                                               # (nn, 3)
    X = np.einsum("ab,ebj->eaj", shape_functions(xi), mesh.nodes[mesh.elements])           # trilinear map
    nodes = np.empty((NX * NY * NZ, 3))
    nodes[elements.ravel()] = X.reshape(-1, 3)
    I, J, K = np.meshgrid(np.arange(NX), np.arange(NY), np.arange(NZ), indexing="ij")
    node_index = np.stack([I.ravel(order="F"), J.ravel(order="F"), K.ravel(order="F")], axis=1)
    return QMesh(nodes, np.ascontiguousarray(elements, dtype=np.int64), node_index, mesh.shape, p)


# ------------------------------------------------------------------------------------------------
# reference element
# ------------------------------------------------------------------------------------------------
def lagrange_1d(p: int, x: np.ndarray):
    """Equispaced Lagrange basis on [-1, 1]: values and derivatives at x -> two (len(x), p+1) arrays."""
    nodes = np.linspace(-1.0, 1.0, p + 1)
    x = np.asarray(x, dtype=float)
    V = np.ones((x.size, p + 1))
    dV = np.zeros((x.size, p + 1))
    for i in range(p + 1):
        others = [m for m in range(p + 1) if m != i]
        for m in others:
            V[:, i] *= (x - nodes[m]) / (nodes[i] - nodes[m])
        for m in others:                      # product rule
            term = np.full(x.size, 1.0 / (nodes[i] - nodes[m]))
            for l in others:
                if l != m:
                    term *= (x - nodes[l]) / (nodes[i] - nodes[l])
            dV[:, i] += term
    return V, dV


@dataclass(frozen=True)
class RefElement:
    p: int
    B: np.ndarray        # (nq, p+1)  l_i(x_q)
    D: np.ndarray        # (nq, p+1)  l_i'(x_q)
    w1: np.ndarray       # (nq,)      1-D Gauss weights
    dN: np.ndarray       # (NQ, nn, 3) 3-D reference gradients, q and a lexicographic
    w: np.ndarray        # (NQ,)      3-D weights


def ref_element(p: int, n_quad: int = None) -> RefElement:
    """Tensor-product Q_p reference element with an n_quad^3 Gauss rule (default p + 1)."""
    nq = p + 1 if n_quad is None else n_quad
    x, w1 = np.polynomial.legendre.leggauss(nq)
    B, Dm = lagrange_1d(p, x)
    # index order [qz, qy, qx, k, j, i] -> (NQ, nn) with qx and i fastest
    g0 = np.einsum("zk,yj,xi->zyxkji", B, B, Dm)
    g1 = np.einsum("zk,yj,xi->zyxkji", B, Dm, B)
    g2 = np.einsum("zk,yj,xi->zyxkji", Dm, B, B)
    NQ, nn = nq ** 3, (p + 1) ** 3
    dN = np.stack([g.reshape(NQ, nn) for g in (g0, g1, g2)], axis=2)
    w = np.einsum("z,y,x->zyx", w1, w1, w1).ravel()
    return RefElement(p, B, Dm, w1, np.ascontiguousarray(dN), np.ascontiguousarray(w))


def geometry(qm: QMesh, ref: RefElement):
    """dxi_d/dx_j (ne, NQ, 3, 3) and w det J (ne, NQ) at every quadrature point."""
    J = np.einsum("qad,eaj->eqdj", ref.dN, qm.nodes[qm.elements])     # J[d, j] = dx_j / dxi_d
    det = np.linalg.det(J)
    if np.any(det <= 0.0):
        raise ValueError("element(s) inverted or degenerate (det J <= 0)")
    dxi_dx = np.swapaxes(np.linalg.inv(J), -1, -2)                    # [d, j] = dxi_d / dx_j
    return np.ascontiguousarray(dxi_dx), np.ascontiguousarray(det * ref.w)


def _selectors(D: np.ndarray) -> np.ndarray:
    """C[c] = S_c^T D S_c (3x3): the B column of DOF (a, c) is S_c @ grad N_a."""
    C = np.zeros((3, 3, 3))
    for c in range(3):
        S = np.zeros((6, 3))
        S[list(_B_ROW[c]), list(_B_GRAD[c])] = 1.0
        C[c] = S.T @ D @ S
    return C


def element_stiffness_q(qm: QMesh, D: np.ndarray, chunk: int = 2048) -> np.ndarray:
    """Dense element matrices (ne, 3nn, 3nn), lexicographic DOFs (3a + c). NumPy reference."""
    ref = ref_element(qm.p)
    nn = (qm.p + 1) ** 3
    out = np.empty((qm.n_elements, 3 * nn, 3 * nn))
    for s in range(0, qm.n_elements, chunk):
        sub = QMesh(qm.nodes, qm.elements[s:s + chunk], qm.node_index, qm.shape, qm.p)
        dxi_dx, wdet = geometry(sub, ref)
        G = np.einsum("qad,eqdj->eqaj", ref.dN, dxi_dx)                 # (e, q, a, 3)
        B = np.zeros(G.shape[:2] + (6, nn, 3))
        for c in range(3):
            for row, g in zip(_B_ROW[c], _B_GRAD[c]):
                B[..., row, :, c] = G[..., g]
        B = B.reshape(G.shape[:2] + (6, 3 * nn))
        out[s:s + chunk] = np.einsum("eqki,kl,eqlj,eq->eij", B, D, B, wdet, optimize=True)
    return out


def assemble_q(qm: QMesh, D: np.ndarray, backend_: str = "auto") -> sp.csr_matrix:
    """Assembled K of a Q_p mesh (CSR). C++: the M2 assembly kernel with the Q_p tables."""
    n = qm.n_dofs
    if core.backend(backend_) == "cpp":
        ref = ref_element(qm.p)
        indptr, indices, data, _ = core._core.assemble_csr(
            np.ascontiguousarray(qm.nodes, dtype=float), qm.elements, np.ascontiguousarray(D, dtype=float),
            ref.dN, ref.w)
        if data.size < np.iinfo(np.int32).max:
            indptr = indptr.astype(np.int32)
        return sp.csr_matrix((data, indices, indptr), shape=(n, n))
    Ke = element_stiffness_q(qm, D)
    edofs = (3 * qm.elements[:, :, None] + np.arange(3)).reshape(qm.n_elements, -1).astype(np.int32)
    m = edofs.shape[1]
    rows = np.broadcast_to(edofs[:, :, None], (qm.n_elements, m, m))
    cols = np.broadcast_to(edofs[:, None, :], (qm.n_elements, m, m))
    K = sp.csr_matrix((Ke.ravel(), (rows.ravel(), cols.ravel())), shape=(n, n))
    K.sum_duplicates()
    return K


# ------------------------------------------------------------------------------------------------
# the matrix-free operator
# ------------------------------------------------------------------------------------------------
class MatrixFreeElasticity:
    """y = K x without K, for Q1 or Q2 meshes; optionally restricted to the free DOFs.

    With `fixed_dofs`, `A @ v` equals `K_ff @ v` of `apply_dirichlet` (prescribed DOFs eliminated),
    so the object plugs into `gpufem.solver.pcg` and `gpufem.krylov` like a CSR matrix:
    it has `shape`, `@` and `diagonal()` (computed element by element, also without K).

    backend 'cpp' (OpenMP, colour-by-colour scatter, p = 1 or 2) or 'numpy' (einsum, any p);
    dtype float64 or float32 (the M6/G3 low-precision preconditioner).
    """

    def __init__(self, qm: QMesh, D: np.ndarray, fixed_dofs=None, backend_: str = "auto",
                 dtype=np.float64, chunk: int = 16384):
        self.qm, self.D = qm, np.asarray(D, dtype=float)
        self.dtype = np.dtype(dtype)
        self.ref = ref_element(qm.p)
        self.dxi_dx, self.wdet = geometry(qm, self.ref)
        self.backend = core.backend(backend_)
        if self.backend == "cpp" and qm.p not in (1, 2):
            self.backend = "numpy"
        self.chunk = chunk
        n = qm.n_dofs
        if fixed_dofs is None:
            self.free = None
            self.shape = (n, n)
        else:
            mask = np.ones(n, dtype=bool)
            mask[np.asarray(fixed_dofs, dtype=np.int64)] = False
            self.free = np.flatnonzero(mask)
            self.shape = (self.free.size, self.free.size)
        if self.backend == "cpp":
            suffix = "f64" if self.dtype == np.float64 else "f32"
            cls = getattr(core._core, f"MatrixFreeQ{qm.p}_{suffix}")
            self._op = cls(qm.elements, qm.n_nodes, self.dxi_dx, self.wdet, self.D,
                           np.ascontiguousarray(self.ref.B), np.ascontiguousarray(self.ref.D))
        else:
            self._g = self.dxi_dx.astype(self.dtype)
            self._w = self.wdet.astype(self.dtype)
            self._B = self.ref.B.astype(self.dtype)
            self._Dm = self.ref.D.astype(self.dtype)
            self._Dmat = self.D.astype(self.dtype)
        self._diag = None

    @property
    def nbytes(self) -> int:
        """Bytes the operator keeps: geometry per quadrature point + connectivity."""
        geo = self.dxi_dx[..., 0, 0].size * 10 * self.dtype.itemsize
        return geo + self.qm.elements.nbytes

    # full-length y = K x
    def apply_full(self, x: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(x, dtype=self.dtype)
        if self.backend == "cpp":
            return self._op.apply(x)
        return self._apply_numpy(x)

    def _apply_numpy(self, x):
        qm, n1 = self.qm, self.qm.p + 1
        B, Dm = self._B, self._Dm
        y = np.zeros(qm.n_dofs, dtype=self.dtype)
        X = x.reshape(-1, 3)
        for s in range(0, qm.n_elements, self.chunk):
            el = qm.elements[s:s + self.chunk]
            ne = el.shape[0]
            U = np.moveaxis(X[el], 2, 1).reshape(ne, 3, n1, n1, n1)        # [e, c, k, j, i]
            UB = np.einsum("xi,eckji->eckjx", B, U)
            UD = np.einsum("xi,eckji->eckjx", Dm, U)
            UBB = np.einsum("yj,eckjx->eckyx", B, UB)
            UBD = np.einsum("yj,eckjx->eckyx", Dm, UB)
            UDB = np.einsum("yj,eckjx->eckyx", B, UD)
            H = np.stack([np.einsum("zk,eckyx->eczyx", B, UDB),
                          np.einsum("zk,eckyx->eczyx", B, UBD),
                          np.einsum("zk,eckyx->eczyx", Dm, UBB)], axis=2).reshape(ne, 3, 3, -1)  # [e,c,d,q]
            g = self._g[s:s + ne]
            grad = np.einsum("ecdq,eqdj->eqcj", H, g)                        # du_c/dx_j
            eps = np.stack([grad[..., 0, 0], grad[..., 1, 1], grad[..., 2, 2],
                            grad[..., 1, 2] + grad[..., 2, 1], grad[..., 0, 2] + grad[..., 2, 0],
                            grad[..., 0, 1] + grad[..., 1, 0]], axis=-1)
            sig = (eps @ self._Dmat.T) * self._w[s:s + ne, :, None]
            S = sig[..., [0, 5, 4, 5, 1, 3, 4, 3, 2]].reshape(sig.shape[:2] + (3, 3))
            Q = np.einsum("eqij,eqdj->eidq", S, g).reshape(ne, 3, 3, n1, n1, n1)   # [e,c,d,z,y,x]
            Z0 = np.einsum("zk,eczyx->eckyx", B, Q[:, :, 0])
            Z1 = np.einsum("zk,eczyx->eckyx", B, Q[:, :, 1])
            Z2 = np.einsum("zk,eczyx->eckyx", Dm, Q[:, :, 2])
            YD = np.einsum("yj,eckyx->eckjx", B, Z0)
            YB = np.einsum("yj,eckyx->eckjx", Dm, Z1) + np.einsum("yj,eckyx->eckjx", B, Z2)
            Ye = np.einsum("xi,eckjx->eckji", Dm, YD) + np.einsum("xi,eckjx->eckji", B, YB)
            Ye = np.moveaxis(Ye.reshape(ne, 3, -1), 1, 2)                    # (e, a, c)
            dofs = 3 * el[:, :, None] + np.arange(3)
            y += np.bincount(dofs.ravel(), weights=Ye.ravel(), minlength=qm.n_dofs).astype(self.dtype)
        return y

    def __matmul__(self, v):
        if self.free is None:
            return self.apply_full(v)
        u = np.zeros(self.qm.n_dofs, dtype=self.dtype)
        u[self.free] = v
        return self.apply_full(u)[self.free]

    matvec = __matmul__

    def diagonal_full(self) -> np.ndarray:
        """diag(K) from sum_q w detJ (grad N_a)^T C_c (grad N_a): element by element, no K."""
        qm, ref = self.qm, self.ref
        C = _selectors(self.D)
        d = np.zeros(qm.n_dofs)
        for s in range(0, qm.n_elements, 4096):
            g = self.dxi_dx[s:s + 4096]
            G = np.einsum("qad,eqdj->eqaj", ref.dN, g)
            de = np.einsum("eqaj,cjk,eqak,eq->eac", G, C, G, self.wdet[s:s + 4096], optimize=True)
            dofs = 3 * qm.elements[s:s + 4096, :, None] + np.arange(3)
            d += np.bincount(dofs.ravel(), weights=de.ravel(), minlength=qm.n_dofs)
        return d

    def diagonal(self) -> np.ndarray:
        if self._diag is None:
            d = self.diagonal_full()
            self._diag = (d if self.free is None else d[self.free]).astype(self.dtype)
        return self._diag
