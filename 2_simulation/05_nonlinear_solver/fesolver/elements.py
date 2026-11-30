"""Element library (step 3 of the README, Section 5 and 6 of the derivation).

Ten-node tetrahedron in the gmsh node order (corners 0..3, mid-edge nodes
4:(0,1) 5:(1,2) 6:(0,2) 7:(0,3) 8:(2,3) 9:(1,3)), parent coordinates
xi = (zeta_1, zeta_2, zeta_3) with zeta_0 = 1 - xi_0 - xi_1 - xi_2, the
four-point rule of degree two, the isotropic material matrix, the element
stiffness assembled chunk by chunk into one sparse matrix, and the consistent
nodal loads of a body force, a facet traction (six-node triangle) and an
edge load (three-node segment).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from . import eig3

ALPHA, BETA = (5 + 3 * np.sqrt(5)) / 20, (5 - np.sqrt(5)) / 20
#: Gauss point g has zeta_g = alpha, the others beta (corner order 0..3)
GP = np.array([[BETA, BETA, BETA], [ALPHA, BETA, BETA], [BETA, ALPHA, BETA], [BETA, BETA, ALPHA]])
MID = [(0, 1), (1, 2), (0, 2), (0, 3), (2, 3), (1, 3)]
TRI_MID = [(0, 1), (1, 2), (2, 0)]
#: exact nodal weights of a constant body force (Eq. fb of the derivation)
BODY_W = np.array([-1 / 20] * 4 + [1 / 5] * 6)
_DZ = np.array([[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])   # d zeta / d xi


def zeta_of(xi):
    xi = np.asarray(xi, dtype=float)
    return np.array([1.0 - xi.sum(), xi[0], xi[1], xi[2]])


def tet10_N(xi):
    z = zeta_of(xi)
    return np.concatenate([z * (2 * z - 1), [4 * z[a] * z[b] for a, b in MID]])


def tet10_dN(xi):
    """(10, 3) derivatives with respect to the parent coordinates xi."""
    z = zeta_of(xi)
    dN = np.empty((10, 3))
    dN[:4] = ((4 * z - 1)[:, None]) * _DZ
    for k, (a, b) in enumerate(MID):
        dN[4 + k] = 4 * (z[a] * _DZ[b] + z[b] * _DZ[a])
    return dN


def tri6_N(zeta):
    z = np.asarray(zeta, dtype=float)
    return np.concatenate([z * (2 * z - 1), [4 * z[a] * z[b] for a, b in TRI_MID]])


def D_iso(E, nu):
    c = E / ((1 + nu) * (1 - 2 * nu))
    D = np.zeros((6, 6))
    D[:3, :3] = c * nu
    D[np.arange(3), np.arange(3)] = c * (1 - nu)
    D[np.arange(3, 6), np.arange(3, 6)] = c * (1 - 2 * nu) / 2
    return D


def jacobians(nodes, tets):
    """J (T, 3, 3) with columns x1 - x0, x2 - x0, x3 - x0, its inverse and the volumes."""
    X = nodes[tets[:, :4]]
    J = np.stack([X[:, 1] - X[:, 0], X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]], axis=2)
    detJ = np.linalg.det(J)
    return J, np.linalg.inv(J), detJ / 6.0


def B_matrices(dN_xi, Jinv):
    """B (t, 6, 3 n) of one Gauss point of n-node elements for a chunk of elements."""
    dNdx = np.einsum("cj,tji->tci", dN_xi, Jinv)               # dN_c/dx_i
    t = len(Jinv)
    B = np.zeros((t, 6, 3 * len(dN_xi)))
    B[:, 0, 0::3] = dNdx[:, :, 0]
    B[:, 1, 1::3] = dNdx[:, :, 1]
    B[:, 2, 2::3] = dNdx[:, :, 2]
    B[:, 3, 0::3] = dNdx[:, :, 1]; B[:, 3, 1::3] = dNdx[:, :, 0]
    B[:, 4, 1::3] = dNdx[:, :, 2]; B[:, 4, 2::3] = dNdx[:, :, 1]
    B[:, 5, 0::3] = dNdx[:, :, 2]; B[:, 5, 2::3] = dNdx[:, :, 0]
    return B


def element_dofs(tets):
    return (3 * tets[:, :, None] + np.arange(3)).reshape(len(tets), 3 * tets.shape[1])


def stiffness(nodes, tets, E, nu, chunk=3000):
    """Global stiffness (CSR, 3N x 3N) of ten-node tetrahedra, Eq. Ke of the derivation.
    ``E`` is a scalar or one modulus per element (per-module material)."""
    Ee = np.broadcast_to(np.asarray(E, dtype=float), (len(tets),))
    D = D_iso(1.0, nu)
    _, Jinv, V = jacobians(nodes, tets)
    if (V <= 0).any():
        raise ValueError(f"{(V <= 0).sum()} tetrahedra with non-positive volume")
    dN = [tet10_dN(xi) for xi in GP]
    n = 3 * len(nodes)
    K = sp.csr_matrix((n, n))
    dofs = element_dofs(tets)
    for s in range(0, len(tets), chunk):
        sl = slice(s, s + chunk)
        Ke = np.zeros((dofs[sl].shape[0], 30, 30))
        for g in range(4):
            B = B_matrices(dN[g], Jinv[sl])
            Ke += (Ee[sl] * V[sl] / 4)[:, None, None] * np.einsum("tki,kl,tlj->tij", B, D, B)
        d = dofs[sl]
        rows = np.repeat(d, 30, axis=1).ravel()
        cols = np.tile(d, (1, 30)).ravel()
        K = K + sp.coo_matrix((Ke.ravel(), (rows, cols)), shape=(n, n)).tocsr()
    return K


def body_force(nodes, tets, b):
    """Consistent nodal forces of a body force b (N/mm^3), constant or one per element (T, 3) -> (3N,)."""
    _, _, V = jacobians(nodes, tets)
    f = np.zeros(3 * len(nodes))
    bT = np.broadcast_to(np.asarray(b, dtype=float), (len(tets), 3))
    fe = V[:, None, None] * BODY_W[None, :, None] * bT[:, None, :]                        # (T, 10, 3)
    np.add.at(f, element_dofs(tets).ravel(), fe.reshape(len(tets), 30).ravel())
    return f


def tri6_areas(nodes, tris):
    X = nodes[tris[:, :3]]
    return 0.5 * np.linalg.norm(np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]), axis=1)


def facet_traction(nodes, tris, p, f=None):
    """Consistent nodal forces of a constant traction p (N/mm^2) on six-node
    triangles: nothing at the corners, A/3 p at the mid-edge nodes (Eq. fpconst)."""
    if f is None:
        f = np.zeros(3 * len(nodes))
    A = tri6_areas(nodes, tris)
    p = np.asarray(p, dtype=float)
    fm = (A / 3)[:, None] * p[None, :]                                   # (n, 3), the force of each mid-edge node
    for k in range(3):
        np.add.at(f, (3 * tris[:, 3 + k, None] + np.arange(3)).ravel(), fm.ravel())
    return f


def edge_load(nodes, segs, q, f=None):
    """Consistent nodal forces of a constant line load q (N/mm) on three-node
    segments: L/6 at the ends, 2L/3 at the middle node (Eq. fq)."""
    if f is None:
        f = np.zeros(3 * len(nodes))
    L = np.linalg.norm(nodes[segs[:, 1]] - nodes[segs[:, 0]], axis=1)
    q = np.asarray(q, dtype=float)
    for k, w in ((0, 1 / 6), (1, 1 / 6), (2, 2 / 3)):
        np.add.at(f, (3 * segs[:, k, None] + np.arange(3)).ravel(), (w * L[:, None] * q[None, :]).ravel())
    return f


def gauss_stresses(nodes, tets, u, E, nu, chunk=3000):
    """Stresses at the four Gauss points, (T, 4, 6), Voigt order; ``E`` scalar or per element."""
    Ee = np.broadcast_to(np.asarray(E, dtype=float), (len(tets),))
    D = D_iso(1.0, nu)
    _, Jinv, _ = jacobians(nodes, tets)
    dN = [tet10_dN(xi) for xi in GP]
    dofs = element_dofs(tets)
    S = np.empty((len(tets), 4, 6))
    for s in range(0, len(tets), chunk):
        sl = slice(s, s + chunk)
        ue = u[dofs[sl]]
        for g in range(4):
            B = B_matrices(dN[g], Jinv[sl])
            S[sl, g] = Ee[sl, None] * np.einsum("kl,tlj,tj->tk", D, B, ue)
    return S


def gauss_strains(nodes, tets, u, chunk=3000):
    """Strains at the four Gauss points, (T, 4, 6), Voigt order with engineering
    shear strains (eps_xx, eps_yy, eps_zz, gamma_xy, gamma_yz, gamma_zx): B u."""
    _, Jinv, _ = jacobians(nodes, tets)
    dN = [tet10_dN(xi) for xi in GP]
    dofs = element_dofs(tets)
    Eps = np.empty((len(tets), 4, 6))
    for s in range(0, len(tets), chunk):
        sl = slice(s, s + chunk)
        ue = u[dofs[sl]]
        for g in range(4):
            B = B_matrices(dN[g], Jinv[sl])
            Eps[sl, g] = np.einsum("tlj,tj->tl", B, ue)
    return Eps


def principal_strains(eps):
    """eps_1 and eps_3 of Voigt strains (N, 6) with engineering shear (the tensor takes gamma / 2)."""
    T = np.zeros((len(eps), 3, 3))
    T[:, 0, 0], T[:, 1, 1], T[:, 2, 2] = eps[:, 0], eps[:, 1], eps[:, 2]
    T[:, 0, 1] = T[:, 1, 0] = 0.5 * eps[:, 3]
    T[:, 1, 2] = T[:, 2, 1] = 0.5 * eps[:, 4]
    T[:, 0, 2] = T[:, 2, 0] = 0.5 * eps[:, 5]
    ev = np.linalg.eigvalsh(T) if not eig3.CLOSED else eig3.eigvalsh(T)       # FE_EIG=closed: fesolver/eig3.py
    return ev[:, 2], ev[:, 0]


def nodal_stresses(nodes, tets, S):
    """Nodal stresses (N, 6) by linear extrapolation from the Gauss points to the
    corners (sigma_c = (sigma_gc - 4 beta mean) / (alpha - beta)), the mean of the
    two corners at a mid-edge node, averaged over the elements at the node.  The
    same extrapolation serves the strains of ``gauss_strains``."""
    mean = S.mean(axis=1)                                                  # (T, 6)
    corner = (S - 4 * BETA * mean[:, None, :]) / (ALPHA - BETA)           # (T, 4, 6)
    mids = np.stack([0.5 * (corner[:, a] + corner[:, b]) for a, b in MID], axis=1)
    vals = np.concatenate([corner, mids], axis=1)                          # (T, 10, 6)
    out = np.zeros((len(nodes), 6))
    cnt = np.zeros(len(nodes))
    np.add.at(out, tets.ravel(), vals.reshape(-1, 6))
    np.add.at(cnt, tets.ravel(), 1.0)
    cnt[cnt == 0] = 1.0
    return out / cnt[:, None]


def principal_and_vm(sig):
    """sigma_1, sigma_3 and the von Mises stress of Voigt stresses (N, 6)."""
    T = np.zeros((len(sig), 3, 3))
    T[:, 0, 0], T[:, 1, 1], T[:, 2, 2] = sig[:, 0], sig[:, 1], sig[:, 2]
    T[:, 0, 1] = T[:, 1, 0] = sig[:, 3]
    T[:, 1, 2] = T[:, 2, 1] = sig[:, 4]
    T[:, 0, 2] = T[:, 2, 0] = sig[:, 5]
    ev = np.linalg.eigvalsh(T) if not eig3.CLOSED else eig3.eigvalsh(T)
    sxx, syy, szz, sxy, syz, szx = sig.T
    vm = np.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) + 3 * (sxy ** 2 + syz ** 2 + szx ** 2))
    return ev[:, 2], ev[:, 0], vm
