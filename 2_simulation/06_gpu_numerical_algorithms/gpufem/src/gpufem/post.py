"""Post-processing: element-centre strains and stresses."""
from __future__ import annotations

import numpy as np

from .element import geometry, shape_gradients_ref, strain_displacement
from .mesh import HexMesh, element_dofs


def element_center_strains(mesh: HexMesh, u: np.ndarray) -> np.ndarray:
    """Voigt strains [xx, yy, zz, yz, xz, xy] (engineering shear) at each element centre -> (ne, 6)."""
    dNdx, _ = geometry(mesh.nodes[mesh.elements], shape_gradients_ref(np.zeros((1, 3))))
    B = strain_displacement(dNdx)[:, 0]                       # (ne, 6, 24)
    return np.einsum("eij,ej->ei", B, u[element_dofs(mesh.elements)])


def stresses(strains: np.ndarray, D: np.ndarray) -> np.ndarray:
    return strains @ D.T


def von_mises(s: np.ndarray) -> np.ndarray:
    xx, yy, zz, yz, xz, xy = s.T
    return np.sqrt(0.5 * ((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2) + 3.0 * (yz**2 + xz**2 + xy**2))
