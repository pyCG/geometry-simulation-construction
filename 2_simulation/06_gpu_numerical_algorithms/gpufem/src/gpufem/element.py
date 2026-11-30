"""Trilinear 8-node hexahedron (Hex8) for small-strain linear elasticity.

All routines are vectorized over elements and Gauss points. Array index letters used in
the einsum strings: e = element, g = Gauss point, a = local node, i/j/k/l = components.

Voigt order: [xx, yy, zz, yz, xz, xy], engineering shear strains (gamma = 2*eps).
"""
from __future__ import annotations

import numpy as np

from .mesh import NODE_OFFSETS

NODE_XI = 2.0 * NODE_OFFSETS - 1.0  # (8, 3) natural coordinates of the nodes in [-1, 1]^3


def gauss_points(order: int = 2):
    """Tensor-product Gauss-Legendre rule: points (ng, 3) and weights (ng,)."""
    p1, w1 = np.polynomial.legendre.leggauss(order)
    px, py, pz = np.meshgrid(p1, p1, p1, indexing="ij")
    wx, wy, wz = np.meshgrid(w1, w1, w1, indexing="ij")
    points = np.stack([px.ravel(), py.ravel(), pz.ravel()], axis=1)
    return points, (wx * wy * wz).ravel()


def shape_functions(xi: np.ndarray) -> np.ndarray:
    """N_a(xi) for points xi (ng, 3) -> (ng, 8)."""
    return 0.125 * np.prod(1.0 + xi[:, None, :] * NODE_XI[None, :, :], axis=2)


def shape_gradients_ref(xi: np.ndarray) -> np.ndarray:
    """dN_a/dxi_i at points xi (ng, 3) -> (ng, 8, 3)."""
    t = 1.0 + xi[:, None, :] * NODE_XI[None, :, :]   # (ng, 8, 3) one factor per direction
    dN = np.empty_like(t)
    dN[..., 0] = 0.125 * NODE_XI[:, 0] * t[..., 1] * t[..., 2]
    dN[..., 1] = 0.125 * NODE_XI[:, 1] * t[..., 0] * t[..., 2]
    dN[..., 2] = 0.125 * NODE_XI[:, 2] * t[..., 0] * t[..., 1]
    return dN


def isotropic_elasticity(E: float, nu: float) -> np.ndarray:
    """6x6 isotropic elasticity matrix in Voigt notation with engineering shear."""
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[[0, 1, 2], [0, 1, 2]] += 2.0 * mu
    D[[3, 4, 5], [3, 4, 5]] = mu
    return D


def geometry(X: np.ndarray, dN_ref: np.ndarray):
    """Physical shape-function gradients and Jacobian determinants.

    X: (ne, 8, 3) element node coordinates; dN_ref: (ng, 8, 3).
    Returns dNdx (ne, ng, 8, 3) and detJ (ne, ng).
    """
    J = np.einsum("gai,eaj->egij", dN_ref, X)       # J_ij = dx_j / dxi_i
    detJ = np.linalg.det(J)
    if np.any(detJ <= 0.0):
        bad = np.unique(np.nonzero(detJ <= 0.0)[0])
        raise ValueError(f"{bad.size} element(s) inverted or degenerate (det J <= 0), e.g. {bad[:5]}")
    invJ = np.linalg.inv(J)
    dNdx = np.einsum("egji,gai->egaj", invJ, dN_ref)  # dN/dx = J^-1 dN/dxi
    return dNdx, detJ


def strain_displacement(dNdx: np.ndarray) -> np.ndarray:
    """B matrices (..., 6, 24) from physical gradients (..., 8, 3)."""
    lead = dNdx.shape[:-2]
    B = np.zeros(lead + (6, 8, 3))
    dx, dy, dz = dNdx[..., 0], dNdx[..., 1], dNdx[..., 2]
    B[..., 0, :, 0] = dx
    B[..., 1, :, 1] = dy
    B[..., 2, :, 2] = dz
    B[..., 3, :, 1] = dz
    B[..., 3, :, 2] = dy
    B[..., 4, :, 0] = dz
    B[..., 4, :, 2] = dx
    B[..., 5, :, 0] = dy
    B[..., 5, :, 1] = dx
    return B.reshape(lead + (6, 24))


def element_stiffness(X: np.ndarray, D: np.ndarray, order: int = 2) -> np.ndarray:
    """Element stiffness matrices K_e = sum_g w_g det(J_g) B_g^T D B_g -> (ne, 24, 24).

    order=2 is full integration for Hex8. order=1 (one point) is under-integrated and has
    12 spurious zero-energy (hourglass) modes; it exists here so the tests can show that.
    """
    xi, w = gauss_points(order)
    dNdx, detJ = geometry(X, shape_gradients_ref(xi))
    B = strain_displacement(dNdx)                      # (ne, ng, 6, 24)
    BtD = np.swapaxes(B, -1, -2) @ D                   # (ne, ng, 24, 6)
    return np.einsum("egik,egkj,eg->eij", BtD, B, detJ * w, optimize=True)


def element_volumes(X: np.ndarray, order: int = 2) -> np.ndarray:
    xi, w = gauss_points(order)
    _, detJ = geometry(X, shape_gradients_ref(xi))
    return detJ @ w
