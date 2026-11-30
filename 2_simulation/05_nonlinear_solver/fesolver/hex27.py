"""Twenty-seven-node triquadratic Lagrange hexahedron (Q2 / Hex27), next to ``hex20.py`` and ``elements.py``.

Node order VTK_TRIQUADRATIC_HEXAHEDRON (29), parent coordinates xi = (xi, eta, zeta) in [-1, 1]^3:
- corners 0..7 and mid-edge nodes 8..19: identical to ``hex20.py`` (VTK_QUADRATIC_HEXAHEDRON 25);
- face-centre nodes 20..25: 20 (-1,0,0) [-x], 21 (1,0,0) [+x], 22 (0,-1,0) [-y], 23 (0,1,0) [+y],
  24 (0,0,-1) [-z], 25 (0,0,1) [+z];
- body-centre node 26: (0,0,0).

Shape functions are the full 3-D tensor product of the 1-D quadratic Lagrange basis on {-1, 0, +1}:
    L_{-1}(t) = t (t - 1) / 2,   L_0(t) = 1 - t^2,   L_{+1}(t) = t (t + 1) / 2,
    N_a(xi, eta, zeta) = L_{xi_a}(xi) L_{eta_a}(eta) L_{zeta_a}(zeta).

Integration: 3 x 3 x 3 Gauss-Legendre (full, 27 points; 2 x 2 x 2 is rank-deficient on Hex27 and is refused).
Quad9 faces (VTK_BIQUADRATIC_QUAD 28): corners 0..3, mid-edges 4..7, face centre 8, 3 x 3 Gauss.
Unlike Quad8 (negative corner weights -1/3 under uniform pressure), Quad9 has strictly positive weights (1/9, 4/9, 16/9).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .elements import D_iso
from .hex20 import EDGES, csr_pattern, gauss_1d, gauss_hex, gauss_quad

NAT = np.array([
    [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
    [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
    [0, -1, -1], [1, 0, -1], [0, 1, -1], [-1, 0, -1],
    [0, -1, 1], [1, 0, 1], [0, 1, 1], [-1, 0, 1],
    [-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0],
    [-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1],
    [0, 0, 0],
], dtype=float)
_NAT_IDX = (NAT + 1).astype(int)                                # 0, 1, 2 index into 1-D basis (-1, 0, +1)

#: the six faces as quad9 node lists (VTK 28: corners 0..3, mids 4..7, face centre 8), wound outward
FACES = [
    [0, 3, 2, 1, 11, 10, 9, 8, 24],                             # -z
    [4, 5, 6, 7, 12, 13, 14, 15, 25],                           # +z
    [0, 1, 5, 4, 8, 17, 12, 16, 22],                            # -y
    [1, 2, 6, 5, 9, 18, 13, 17, 21],                            # +x
    [2, 3, 7, 6, 10, 19, 14, 18, 23],                           # +y
    [3, 0, 4, 7, 11, 16, 15, 19, 20],                           # -x
]
Q9NAT = np.array([
    [-1, -1], [1, -1], [1, 1], [-1, 1],
    [0, -1], [1, 0], [0, 1], [-1, 0],
    [0, 0],
], dtype=float)
_Q9_IDX = (Q9NAT + 1).astype(int)


def _lag1d(t):
    """1-D quadratic Lagrange basis L (g, 3) and derivatives dL/dt (g, 3) on {-1, 0, +1}."""
    L = np.column_stack([0.5 * t * (t - 1.0), 1.0 - t * t, 0.5 * t * (t + 1.0)])
    dL = np.column_stack([t - 0.5, -2.0 * t, t + 0.5])
    return L, dL


def shape(xi):
    """N (g, 27) and dN/dxi (g, 27, 3) at the parent points xi (g, 3)."""
    xi = np.atleast_2d(np.asarray(xi, float))
    Lx, dLx = _lag1d(xi[:, 0])
    Ly, dLy = _lag1d(xi[:, 1])
    Lz, dLz = _lag1d(xi[:, 2])
    ix, iy, iz = _NAT_IDX[:, 0], _NAT_IDX[:, 1], _NAT_IDX[:, 2]
    N = Lx[:, ix] * Ly[:, iy] * Lz[:, iz]
    dN = np.empty((len(xi), 27, 3))
    dN[:, :, 0] = dLx[:, ix] * Ly[:, iy] * Lz[:, iz]
    dN[:, :, 1] = Lx[:, ix] * dLy[:, iy] * Lz[:, iz]
    dN[:, :, 2] = Lx[:, ix] * Ly[:, iy] * dLz[:, iz]
    return N, dN


def quad9_shape(p):
    """N (g, 9) and dN/d(xi, eta) (g, 9, 2) of the quad9 at the parent points p (g, 2)."""
    p = np.atleast_2d(np.asarray(p, float))
    Lx, dLx = _lag1d(p[:, 0])
    Ly, dLy = _lag1d(p[:, 1])
    ix, iy = _Q9_IDX[:, 0], _Q9_IDX[:, 1]
    N = Lx[:, ix] * Ly[:, iy]
    dN = np.empty((len(p), 9, 2))
    dN[:, :, 0] = dLx[:, ix] * Ly[:, iy]
    dN[:, :, 1] = Lx[:, ix] * dLy[:, iy]
    return N, dN


GP, GW = gauss_hex(3)
_N_GP, _DN_GP = shape(GP)
QGP, QGW = gauss_quad(3)
_QN, _QDN = quad9_shape(QGP)


def jacobians(nodes, hexes, dN=_DN_GP):
    """J (t, g, 3, 3), J_ij = dx_i / dxi_j at the points of dN (g, 27, 3)."""
    X = nodes[hexes]                                            # (t, 27, 3)
    return np.einsum("tai,gaj->tgij", X, dN)


def scaled_jacobian(nodes, hexes, points="corners"):
    """Knupp's scaled Jacobian det J / (|J_1| |J_2| |J_3|) per element and point: at the 8 corners ("corners") or the
    27 Gauss points ("gauss"); a column of zero length (a collapsed edge) gives nan."""
    dN = shape(NAT[:8])[1] if points == "corners" else _DN_GP
    J = jacobians(nodes, hexes, dN)
    det = np.linalg.det(J)
    L = np.linalg.norm(J, axis=2)
    den = L.prod(axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 1e-12 * np.maximum(den.max(), 1.0), det / den, np.nan)


def volumes(nodes, hexes):
    J = jacobians(nodes, hexes)
    return np.einsum("tg,g->t", np.linalg.det(J), GW)


def B_of(dNdx):
    """B (t, 6, 81) from dN/dx (t, 27, 3); strain order xx yy zz xy yz xz (as elements.B_matrices)."""
    t = len(dNdx)
    B = np.zeros((t, 6, 81))
    B[:, 0, 0::3] = dNdx[:, :, 0]
    B[:, 1, 1::3] = dNdx[:, :, 1]
    B[:, 2, 2::3] = dNdx[:, :, 2]
    B[:, 3, 0::3] = dNdx[:, :, 1]; B[:, 3, 1::3] = dNdx[:, :, 0]
    B[:, 4, 1::3] = dNdx[:, :, 2]; B[:, 4, 2::3] = dNdx[:, :, 1]
    B[:, 5, 0::3] = dNdx[:, :, 2]; B[:, 5, 2::3] = dNdx[:, :, 0]
    return B


_RULES = {3: (GP, GW, _DN_GP)}


def _rule(n):
    n = int(n)
    if n < 3:
        raise ValueError(f"Hex27 requires at least 3x3x3 Gauss quadrature (got {n}); 2x2x2 is rank-deficient")
    if n not in _RULES:
        P, W = gauss_hex(n)
        _RULES[n] = (P, W, shape(P)[1])
    return _RULES[n]


def element_stiffness(nodes, hexes, E, nu, n_gauss=3):
    """K_e (t, 81, 81) of isotropic elasticity, n x n x n Gauss (default 3 = 27 points); E scalar or one per element."""
    Ee = np.broadcast_to(np.asarray(E, float), (len(hexes),))
    D = D_iso(1.0, nu)
    _, W, dNg = _rule(n_gauss)
    J = jacobians(nodes, hexes, dNg)
    det = np.linalg.det(J)
    if (det <= 0).any():
        raise ValueError(f"{int((det <= 0).any(axis=1).sum())} Hex27 elements with det J <= 0 at a Gauss point")
    Jinv = np.linalg.inv(J)
    Ke = np.zeros((len(hexes), 81, 81))
    for g in range(len(W)):
        dNdx = np.einsum("aj,tji->tai", dNg[g], Jinv[:, g])
        B = B_of(dNdx)
        Ke += (Ee * det[:, g] * W[g])[:, None, None] * np.einsum("tki,kl,tlj->tij", B, D, B, optimize=True)
    return Ke


def element_dofs(hexes):
    return (3 * hexes[:, :, None] + np.arange(3)).reshape(len(hexes), 81)


def stiffness(nodes, hexes, E, nu, chunk=1000, n_gauss=3):
    """Global stiffness (CSR, 3N x 3N) of Hex27 elements; ``E`` scalar or one modulus per element; ``n_gauss`` >= 3."""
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
    w = np.einsum("tg,g,ga->ta", det, GW, _N_GP)                # int N_a dV per element (t, 27)
    bT = np.broadcast_to(np.asarray(b, float), (len(hexes), 3))
    fe = w[:, :, None] * bT[:, None, :]
    f = np.zeros(3 * len(nodes))
    np.add.at(f, element_dofs(hexes).ravel(), fe.reshape(len(hexes), 81).ravel())
    return f


def quad9_areas(nodes, quads):
    X = nodes[quads]
    T = np.einsum("tai,gaj->tgij", X, _QDN)                     # (t, g, 3, 2)
    n = np.cross(T[..., 0], T[..., 1])
    return np.einsum("tg,g->t", np.linalg.norm(n, axis=2), QGW)


def quad9_normals(nodes, quads, p=(0.0, 0.0)):
    """Unit normals of quad9 faces at the parent point p (the centre by default), from the winding."""
    _, dN = quad9_shape(np.atleast_2d(p))
    T = np.einsum("tai,aj->tij", nodes[quads], dN[0])
    n = np.cross(T[:, :, 0], T[:, :, 1])
    return n / np.linalg.norm(n, axis=1)[:, None]


def surface_traction(nodes, quads, p, f=None):
    """Consistent nodal forces of a constant traction p (N/mm^2) on quad9 faces (3 x 3 Gauss)."""
    if f is None:
        f = np.zeros(3 * len(nodes))
    X = nodes[quads]
    T = np.einsum("tai,gaj->tgij", X, _QDN)
    dA = np.linalg.norm(np.cross(T[..., 0], T[..., 1]), axis=2)         # (t, g)
    w = np.einsum("tg,g,ga->ta", dA, QGW, _QN)                          # int N_a dA (t, 9)
    p = np.asarray(p, float)
    fe = w[:, :, None] * p[None, None, :]
    np.add.at(f, (3 * quads[:, :, None] + np.arange(3)).ravel(), fe.ravel())
    return f


def gauss_stress(nodes, hexes, u, E, nu, n_gauss=3):
    """Stresses (t, n^3, 6) at the n x n x n Gauss points for the displacement u (3N,)."""
    D = D_iso(1.0, nu)
    Ee = np.broadcast_to(np.asarray(E, float), (len(hexes),))
    return Ee[:, None, None] * np.einsum("kl,tgl->tgk", D, gauss_strain(nodes, hexes, u, n_gauss))


def gauss_strain(nodes, hexes, u, n_gauss=3, chunk=2000):
    """Strains B u (t, n^3, 6) at the n x n x n Gauss points, Voigt order with engineering shear."""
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
    """(27, n^3) matrix from the Gauss-point values of an element to its 27 nodes via the tri-quadratic
    Lagrange interpolant on the 1-D Gauss abscissae evaluated directly at NAT."""
    x, _ = gauss_1d(n_gauss)
    P, _ = gauss_hex(n_gauss)

    def lag(t, k):
        return np.prod([(t - x[m]) / (x[k] - x[m]) for m in range(n_gauss) if m != k])
    idx = [(int(np.argmin(abs(x - p[0]))), int(np.argmin(abs(x - p[1]))), int(np.argmin(abs(x - p[2])))) for p in P]
    M = np.zeros((27, len(P)))
    for a in range(27):
        xa = NAT[a]
        M[a] = [lag(xa[0], i) * lag(xa[1], j) * lag(xa[2], k) for i, j, k in idx]
    return M


def nodal_from_gauss(nodes, hexes, S, n_gauss=3):
    """Nodal values (N, c) of Gauss-point values S (t, n^3, c): extrapolated to all 27 nodes of every element
    and averaged over elements sharing a node."""
    M = _extrapolation(n_gauss)
    vals = np.einsum("ag,tgc->tac", M, S)                       # (t, 27, c)
    out = np.zeros((len(nodes), S.shape[2]))
    cnt = np.zeros(len(nodes))
    np.add.at(out, hexes.ravel(), vals.reshape(-1, S.shape[2]))
    np.add.at(cnt, hexes.ravel(), 1.0)
    cnt[cnt == 0] = 1.0
    return out / cnt[:, None]


def box_mesh(lx, ly, lz, nx, ny, nz, origin=(0.0, 0.0, 0.0)):
    """Structured Hex27 mesh of the box [0, lx] x [0, ly] x [0, lz] (+ origin): nodes (N, 3), hexes (E, 27).
    Every lattice point (2 nx + 1) x (2 ny + 1) x (2 nz + 1) is a Hex27 node."""
    I, J, K = 2 * nx + 1, 2 * ny + 1, 2 * nz + 1
    gi, gj, gk = np.meshgrid(np.arange(I), np.arange(J), np.arange(K), indexing="ij")
    lat = lambda i, j, k: (i * J + j) * K + k                   # noqa: E731
    P = np.column_stack([gi.ravel() * lx / (I - 1), gj.ravel() * ly / (J - 1), gk.ravel() * lz / (K - 1)]) + np.asarray(origin, float)
    off = _NAT_IDX
    e = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                e.append([lat(2 * i + a, 2 * j + b, 2 * k + c) for a, b, c in off])
    return P, np.array(e, dtype=int)
