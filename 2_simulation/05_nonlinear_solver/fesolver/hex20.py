"""Twenty-node serendipity hexahedron (C1 of 15_GPU_FEM/docs/nvidia_workflow.tex), next to the TET10 of ``elements.py``.

Node order VTK_QUADRATIC_HEXAHEDRON (25), parent coordinates xi = (xi, eta, zeta) in [-1, 1]^3:
corners 0 (-1,-1,-1) 1 (1,-1,-1) 2 (1,1,-1) 3 (-1,1,-1) 4 (-1,-1,1) 5 (1,-1,1) 6 (1,1,1) 7 (-1,1,1);
mid-edge nodes 8:(0,1) 9:(1,2) 10:(2,3) 11:(3,0) 12:(4,5) 13:(5,6) 14:(6,7) 15:(7,4) 16:(0,4) 17:(1,5) 18:(2,6) 19:(3,7).
Shape functions (Hughes 2000, Sec. 3.7; Zienkiewicz & Taylor): corner a
N_a = 1/8 (1 + xi xi_a)(1 + eta eta_a)(1 + zeta zeta_a)(xi xi_a + eta eta_a + zeta zeta_a - 2), mid-edge node with
xi_a = 0: N_a = 1/4 (1 - xi^2)(1 + eta eta_a)(1 + zeta zeta_a) (and the cyclic forms).  Integration 3 x 3 x 3 Gauss
(full; the 2 x 2 x 2 reduced rule has spurious modes).  Quad8 faces (VTK 23): corners 0-3, mids 4:(0,1) 5:(1,2)
6:(2,3) 7:(3,0), 3 x 3 Gauss.  The stiffness is assembled into a CSR pattern built once (node pairs -> 3 x 3 blocks),
the element matrices are scattered into it chunk by chunk.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .elements import D_iso

NAT = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
                [0, -1, -1], [1, 0, -1], [0, 1, -1], [-1, 0, -1], [0, -1, 1], [1, 0, 1], [0, 1, 1], [-1, 0, 1],
                [-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], dtype=float)
EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]   # of mid nodes 8..19
#: the six faces as quad8 node lists of the hexahedron, wound outward
FACES = [[0, 3, 2, 1, 11, 10, 9, 8], [4, 5, 6, 7, 12, 13, 14, 15], [0, 1, 5, 4, 8, 17, 12, 16],
         [1, 2, 6, 5, 9, 18, 13, 17], [2, 3, 7, 6, 10, 19, 14, 18], [3, 0, 4, 7, 11, 16, 15, 19]]
Q8NAT = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [0, -1], [1, 0], [0, 1], [-1, 0]], dtype=float)


def gauss_1d(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return x, w


def gauss_hex(n=3):
    x, w = gauss_1d(n)
    P = np.array([[a, b, c] for c in x for b in x for a in x])
    W = np.array([wa * wb * wc for wc in w for wb in w for wa in w])
    return P, W


def gauss_quad(n=3):
    x, w = gauss_1d(n)
    return np.array([[a, b] for b in x for a in x]), np.array([wa * wb for wb in w for wa in w])


def shape(xi):
    """N (g, 20) and dN/dxi (g, 20, 3) at the parent points xi (g, 3)."""
    xi = np.atleast_2d(np.asarray(xi, float))
    g = len(xi)
    N = np.empty((g, 20))
    dN = np.empty((g, 20, 3))
    x, y, z = xi[:, 0], xi[:, 1], xi[:, 2]
    for a in range(20):
        xa, ya, za = NAT[a]
        if a < 8:
            fx, fy, fz = 1 + x * xa, 1 + y * ya, 1 + z * za
            s = x * xa + y * ya + z * za - 2
            N[:, a] = fx * fy * fz * s / 8
            dN[:, a, 0] = xa * fy * fz * (s + fx) / 8
            dN[:, a, 1] = ya * fx * fz * (s + fy) / 8
            dN[:, a, 2] = za * fx * fy * (s + fz) / 8
        else:
            if xa == 0:
                q, dq = 1 - x * x, -2 * x
                fy, fz = 1 + y * ya, 1 + z * za
                N[:, a] = q * fy * fz / 4
                dN[:, a, 0] = dq * fy * fz / 4
                dN[:, a, 1] = q * ya * fz / 4
                dN[:, a, 2] = q * fy * za / 4
            elif ya == 0:
                q, dq = 1 - y * y, -2 * y
                fx, fz = 1 + x * xa, 1 + z * za
                N[:, a] = q * fx * fz / 4
                dN[:, a, 0] = q * xa * fz / 4
                dN[:, a, 1] = dq * fx * fz / 4
                dN[:, a, 2] = q * fx * za / 4
            else:
                q, dq = 1 - z * z, -2 * z
                fx, fy = 1 + x * xa, 1 + y * ya
                N[:, a] = q * fx * fy / 4
                dN[:, a, 0] = q * xa * fy / 4
                dN[:, a, 1] = q * fx * ya / 4
                dN[:, a, 2] = dq * fx * fy / 4
    return N, dN


def quad8_shape(p):
    """N (g, 8) and dN/d(xi, eta) (g, 8, 2) of the quad8 at the parent points p (g, 2)."""
    p = np.atleast_2d(np.asarray(p, float))
    x, y = p[:, 0], p[:, 1]
    N = np.empty((len(p), 8))
    dN = np.empty((len(p), 8, 2))
    for a in range(8):
        xa, ya = Q8NAT[a]
        if a < 4:
            fx, fy = 1 + x * xa, 1 + y * ya
            s = x * xa + y * ya - 1
            N[:, a] = fx * fy * s / 4
            dN[:, a, 0] = xa * fy * (s + fx) / 4
            dN[:, a, 1] = ya * fx * (s + fy) / 4
        elif xa == 0:
            N[:, a] = (1 - x * x) * (1 + y * ya) / 2
            dN[:, a, 0] = -x * (1 + y * ya)
            dN[:, a, 1] = (1 - x * x) * ya / 2
        else:
            N[:, a] = (1 + x * xa) * (1 - y * y) / 2
            dN[:, a, 0] = xa * (1 - y * y) / 2
            dN[:, a, 1] = -(1 + x * xa) * y
    return N, dN


GP, GW = gauss_hex(3)
_N_GP, _DN_GP = shape(GP)
QGP, QGW = gauss_quad(3)
_QN, _QDN = quad8_shape(QGP)


def jacobians(nodes, hexes, dN=_DN_GP):
    """J (t, g, 3, 3), J_ij = dx_i / dxi_j at the points of dN (g, 20, 3)."""
    X = nodes[hexes]                                            # (t, 20, 3)
    return np.einsum("tai,gaj->tgij", X, dN)


def scaled_jacobian(nodes, hexes, points="corners"):
    """Knupp's scaled Jacobian det J / (|J_1| |J_2| |J_3|) per element and point: at the 8 corners ("corners") or the
    27 Gauss points ("gauss"); a column of zero length (a collapsed edge) gives nan."""
    dN = shape(NAT[:8])[1] if points == "corners" else _DN_GP
    J = jacobians(nodes, hexes, dN)
    det = np.linalg.det(J)
    L = np.linalg.norm(J, axis=2)                              # column norms (t, g, 3)
    den = L.prod(axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 1e-12 * np.maximum(den.max(), 1.0), det / den, np.nan)


def volumes(nodes, hexes):
    J = jacobians(nodes, hexes)
    return np.einsum("tg,g->t", np.linalg.det(J), GW)


def B_of(dNdx):
    """B (t, 6, 60) from dN/dx (t, 20, 3); strain order xx yy zz xy yz xz (as elements.B_matrices)."""
    t = len(dNdx)
    B = np.zeros((t, 6, 60))
    B[:, 0, 0::3] = dNdx[:, :, 0]
    B[:, 1, 1::3] = dNdx[:, :, 1]
    B[:, 2, 2::3] = dNdx[:, :, 2]
    B[:, 3, 0::3] = dNdx[:, :, 1]; B[:, 3, 1::3] = dNdx[:, :, 0]
    B[:, 4, 1::3] = dNdx[:, :, 2]; B[:, 4, 2::3] = dNdx[:, :, 1]
    B[:, 5, 0::3] = dNdx[:, :, 2]; B[:, 5, 2::3] = dNdx[:, :, 0]
    return B


_RULES = {3: (GP, GW, _DN_GP)}


def _rule(n):
    if n not in _RULES:
        P, W = gauss_hex(n)
        _RULES[n] = (P, W, shape(P)[1])
    return _RULES[n]


def element_stiffness(nodes, hexes, E, nu, n_gauss=3):
    """K_e (t, 60, 60) of isotropic elasticity, n x n x n Gauss (3: full, the default; 2: the reduced rule of C3D20R,
    one non-communicable hourglass mode per element); E scalar or one per element."""
    Ee = np.broadcast_to(np.asarray(E, float), (len(hexes),))
    D = D_iso(1.0, nu)
    _, W, dNg = _rule(n_gauss)
    J = jacobians(nodes, hexes, dNg)
    det = np.linalg.det(J)
    if (det <= 0).any():
        raise ValueError(f"{int((det <= 0).any(axis=1).sum())} hexahedra with det J <= 0 at a Gauss point")
    Jinv = np.linalg.inv(J)
    Ke = np.zeros((len(hexes), 60, 60))
    for g in range(len(W)):
        dNdx = np.einsum("aj,tji->tai", dNg[g], Jinv[:, g])
        B = B_of(dNdx)
        Ke += (Ee * det[:, g] * W[g])[:, None, None] * np.einsum("tki,kl,tlj->tij", B, D, B, optimize=True)
    return Ke


def element_dofs(hexes):
    return (3 * hexes[:, :, None] + np.arange(3)).reshape(len(hexes), 60)


def csr_pattern(n_nodes, elems):
    """CSR structure (indptr, indices) of the 3 x 3 dof blocks of every node pair that shares an element, and the
    sorted dof keys row * n + col for the scatter."""
    k = elems.shape[1]
    a = np.repeat(elems, k, axis=1).ravel().astype(np.int64)
    b = np.tile(elems, (1, k)).ravel().astype(np.int64)
    pairs = np.unique(a * n_nodes + b)
    na, nb = pairs // n_nodes, pairs % n_nodes
    n = 3 * n_nodes
    rows = (3 * na[:, None, None] + np.arange(3)[None, :, None] + 0 * np.arange(3)[None, None, :]).ravel()
    cols = (3 * nb[:, None, None] + 0 * np.arange(3)[None, :, None] + np.arange(3)[None, None, :]).ravel()
    keys = np.sort(rows * n + cols)
    rows, cols = keys // n, keys % n
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.add.at(indptr, rows + 1, 1)
    return np.cumsum(indptr), cols, keys


def stiffness(nodes, hexes, E, nu, chunk=2000, n_gauss=3):
    """Global stiffness (CSR, 3N x 3N) of Hex20 elements; ``E`` scalar or one modulus per element; ``n_gauss`` 3 (full)
    or 2 (reduced)."""
    n = 3 * len(nodes)
    indptr, indices, keys = csr_pattern(len(nodes), hexes)
    data = np.zeros(len(keys))
    Ee = np.broadcast_to(np.asarray(E, float), (len(hexes),))
    dofs = element_dofs(hexes).astype(np.int64)
    for s in range(0, len(hexes), chunk):
        sl = slice(s, s + chunk)
        Ke = element_stiffness(nodes, hexes[sl], Ee[sl], nu, n_gauss)
        d = dofs[sl]
        k = (d[:, :, None] * n + d[:, None, :]).ravel()
        pos = np.searchsorted(keys, k)
        data += np.bincount(pos, weights=Ke.ravel(), minlength=len(keys))
    return sp.csr_matrix((data, indices, indptr), shape=(n, n))


def body_force(nodes, hexes, b):
    """Consistent nodal forces of a body force b (N/mm^3), constant (3,) or one per element (t, 3) -> (3N,)."""
    J = jacobians(nodes, hexes)
    det = np.linalg.det(J)
    w = np.einsum("tg,g,ga->ta", det, GW, _N_GP)                # int N_a dV per element (t, 20)
    bT = np.broadcast_to(np.asarray(b, float), (len(hexes), 3))
    fe = w[:, :, None] * bT[:, None, :]
    f = np.zeros(3 * len(nodes))
    np.add.at(f, element_dofs(hexes).ravel(), fe.reshape(len(hexes), 60).ravel())
    return f


def quad8_areas(nodes, quads):
    X = nodes[quads]
    T = np.einsum("tai,gaj->tgij", X, _QDN)                      # (t, g, 3, 2)
    n = np.cross(T[..., 0], T[..., 1])
    return np.einsum("tg,g->t", np.linalg.norm(n, axis=2), QGW)


def quad8_normals(nodes, quads, p=(0.0, 0.0)):
    """Unit normals of quad8 faces at the parent point p (the centre by default), from the winding."""
    _, dN = quad8_shape(np.atleast_2d(p))
    T = np.einsum("tai,aj->tij", nodes[quads], dN[0])
    n = np.cross(T[:, :, 0], T[:, :, 1])
    return n / np.linalg.norm(n, axis=1)[:, None]


def surface_traction(nodes, quads, p, f=None):
    """Consistent nodal forces of a constant traction p (N/mm^2) on quad8 faces (3 x 3 Gauss)."""
    if f is None:
        f = np.zeros(3 * len(nodes))
    X = nodes[quads]
    T = np.einsum("tai,gaj->tgij", X, _QDN)
    dA = np.linalg.norm(np.cross(T[..., 0], T[..., 1]), axis=2)          # (t, g)
    w = np.einsum("tg,g,ga->ta", dA, QGW, _QN)                           # int N_a dA (t, 8)
    p = np.asarray(p, float)
    fe = w[:, :, None] * p[None, None, :]
    np.add.at(f, (3 * quads[:, :, None] + np.arange(3)).ravel(), fe.ravel())
    return f


def gauss_stress(nodes, hexes, u, E, nu, n_gauss=3):
    """Stresses (t, n^3, 6) at the n x n x n Gauss points for the displacement u (3N,)."""
    D = D_iso(1.0, nu)
    Ee = np.broadcast_to(np.asarray(E, float), (len(hexes),))
    return Ee[:, None, None] * np.einsum("kl,tgl->tgk", D, gauss_strain(nodes, hexes, u, n_gauss))


def gauss_strain(nodes, hexes, u, n_gauss=3, chunk=4000):
    """Strains B u (t, n^3, 6) at the n x n x n Gauss points, Voigt order with engineering shear (as elements.gauss_strains)."""
    _, W, dNg = _rule(n_gauss)
    out = np.empty((len(hexes), len(W), 6))
    dofs = element_dofs(hexes)
    for s in range(0, len(hexes), chunk):
        sl = slice(s, s + chunk)
        Jinv = np.linalg.inv(jacobians(nodes, hexes[sl], dNg))
        ue = u[dofs[sl]]
        for g in range(len(W)):
            B = B_of(np.einsum("aj,tji->tai", dNg[g], Jinv[:, g]))
            out[sl, g] = np.einsum("tlj,tj->tl", B, ue)
    return out


def _extrapolation(n_gauss):
    """(20, n^3) matrix from the Gauss-point values of an element to its 20 nodes: the corners by the tri-linear (n = 2) or
    tri-quadratic Lagrange (n = 3) interpolant of the Gauss values evaluated at xi = +-1 (Hinton & Campbell 1974), a mid-edge
    node the mean of its two corners."""
    x, _ = gauss_1d(n_gauss)
    P, _ = gauss_hex(n_gauss)

    def lag(t, k):                                               # 1-D Lagrange basis k on the Gauss abscissae at t
        return np.prod([(t - x[m]) / (x[k] - x[m]) for m in range(n_gauss) if m != k])
    idx = [(int(np.argmin(abs(x - p[0]))), int(np.argmin(abs(x - p[1]))), int(np.argmin(abs(x - p[2])))) for p in P]
    M = np.zeros((20, len(P)))
    for a in range(8):
        xa = NAT[a]
        M[a] = [lag(xa[0], i) * lag(xa[1], j) * lag(xa[2], k) for i, j, k in idx]
    for m, (a, b) in enumerate(EDGES):
        M[8 + m] = 0.5 * (M[a] + M[b])
    return M


def nodal_from_gauss(nodes, hexes, S, n_gauss=3):
    """Nodal values (N, c) of Gauss-point values S (t, n^3, c): extrapolated to the 20 nodes of every element
    (``_extrapolation``), averaged over the elements at a node; a knife-edge element (a collapsed edge, two corners on one
    node) counts at that node once per corner it puts there."""
    M = _extrapolation(n_gauss)
    vals = np.einsum("ag,tgc->tac", M, S)                        # (t, 20, c)
    out = np.zeros((len(nodes), S.shape[2]))
    cnt = np.zeros(len(nodes))
    np.add.at(out, hexes.ravel(), vals.reshape(-1, S.shape[2]))
    np.add.at(cnt, hexes.ravel(), 1.0)
    cnt[cnt == 0] = 1.0
    return out / cnt[:, None]


def box_mesh(lx, ly, lz, nx, ny, nz, origin=(0.0, 0.0, 0.0)):
    """Structured Hex20 mesh of the box [0, lx] x [0, ly] x [0, lz] (+ origin): nodes (N, 3), hexes (E, 20).  Built on
    the lattice of half-element steps; the face and body centres of the lattice, no Hex20 node, are dropped."""
    I, J, K = 2 * nx + 1, 2 * ny + 1, 2 * nz + 1
    gi, gj, gk = np.meshgrid(np.arange(I), np.arange(J), np.arange(K), indexing="ij")
    lat = lambda i, j, k: (i * J + j) * K + k                                           # noqa: E731
    P = np.column_stack([gi.ravel() * lx / (I - 1), gj.ravel() * ly / (J - 1), gk.ravel() * lz / (K - 1)]) + np.asarray(origin, float)
    off = ((NAT + 1)).astype(int)                                                       # 0, 1, 2 offsets of the 20 nodes
    e = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                e.append([lat(2 * i + a, 2 * j + b, 2 * k + c) for a, b, c in off])
    e = np.array(e)
    used = np.unique(e)
    new = -np.ones(len(P), dtype=int)
    new[used] = np.arange(len(used))
    return P[used], new[e]
