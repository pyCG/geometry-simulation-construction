"""Global stiffness assembly (CSR) and load vectors.

Assembly here is the classic "scatter element matrices into a global sparse matrix":
build COO triplets for every element, then let scipy sum the duplicates into CSR.
Memory note: the COO stage stores 576 values + 2x576 indices per element. That cost is
what the matrix-free milestone (M4) removes.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .element import element_stiffness
from .mesh import HexMesh, element_dofs


def assemble_stiffness(mesh: HexMesh, D: np.ndarray, order: int = 2, chunk: int = 8192) -> sp.csr_matrix:
    """Assemble the global stiffness matrix K (n_dofs x n_dofs, CSR)."""
    ne, n = mesh.n_elements, mesh.n_dofs
    edofs = element_dofs(mesh.elements).astype(np.int32)    # int32 halves index memory
    data = np.empty((ne, 24, 24))
    for start in range(0, ne, chunk):                        # chunking bounds the B-matrix memory
        stop = min(start + chunk, ne)
        data[start:stop] = element_stiffness(mesh.nodes[mesh.elements[start:stop]], D, order)
    rows = np.broadcast_to(edofs[:, :, None], (ne, 24, 24))
    cols = np.broadcast_to(edofs[:, None, :], (ne, 24, 24))
    K = sp.csr_matrix((data.ravel(), (rows.ravel(), cols.ravel())), shape=(n, n))
    K.sum_duplicates()
    return K


def face_traction(mesh: HexMesh, axis: int, side: int, traction) -> np.ndarray:
    """Consistent nodal forces of a uniform traction vector on a box face -> (n_dofs,).

    Each bilinear face quad gives a quarter of (area * traction) to each of its nodes,
    which is exact for parallelogram faces (box faces stay planar under perturb_interior).
    """
    t = np.asarray(traction, dtype=float)
    quads = mesh.face_quads(axis, side)
    P = mesh.nodes[quads]                                    # (nf, 4, 3)
    area = 0.5 * (np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 3] - P[:, 0]), axis=1)
                  + np.linalg.norm(np.cross(P[:, 3] - P[:, 2], P[:, 1] - P[:, 2]), axis=1))
    f = np.zeros((mesh.n_nodes, 3))
    np.add.at(f, quads.ravel(), np.repeat(area / 4.0, 4)[:, None] * t[None, :])
    return f.ravel()
