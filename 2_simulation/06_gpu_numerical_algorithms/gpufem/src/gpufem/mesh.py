"""Structured hexahedral meshes of a box, and DOF numbering.

Conventions used everywhere in gpufem:
- node ids are numbered with the x grid index fastest: id = i + (nx+1)*(j + (ny+1)*k)
- element connectivity uses the VTK_HEXAHEDRON local order (bottom face counter-clockwise, then top face)
- 3 DOFs per node, interleaved: dof = 3*node + component (component 0, 1, 2 = x, y, z)
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

# Local node order of the Hex8 element, as (dx, dy, dz) offsets in the structured grid.
NODE_OFFSETS = np.array(
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
     [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]
)

# Local node ids of each box face, ordered around the face: key = (axis, side).
FACE_LOCAL_NODES = {
    (0, 0): [0, 3, 7, 4], (0, 1): [1, 2, 6, 5],
    (1, 0): [0, 1, 5, 4], (1, 1): [3, 2, 6, 7],
    (2, 0): [0, 1, 2, 3], (2, 1): [4, 5, 6, 7],
}


@dataclass(frozen=True)
class HexMesh:
    nodes: np.ndarray        # (n_nodes, 3) coordinates
    elements: np.ndarray     # (n_elements, 8) node ids
    node_index: np.ndarray   # (n_nodes, 3) structured grid index (i, j, k) of each node
    elem_index: np.ndarray   # (n_elements, 3) structured grid index of each element
    shape: tuple             # (nx, ny, nz) number of elements per direction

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
        """Node ids on a box face. side=0 is the min face, side=1 the max face."""
        target = 0 if side == 0 else self.shape[axis]
        return np.flatnonzero(self.node_index[:, axis] == target)

    def boundary_nodes(self) -> np.ndarray:
        """Node ids on any face of the box (uses grid indices, so it works on perturbed meshes)."""
        on_min = np.any(self.node_index == 0, axis=1)
        on_max = np.any(self.node_index == np.asarray(self.shape), axis=1)
        return np.flatnonzero(on_min | on_max)

    def face_quads(self, axis: int, side: int) -> np.ndarray:
        """(n_faces, 4) node ids of the element faces lying on a box face."""
        target = 0 if side == 0 else self.shape[axis] - 1
        elems = self.elements[self.elem_index[:, axis] == target]
        return elems[:, FACE_LOCAL_NODES[(axis, side)]]


def box_mesh(lx: float, ly: float, lz: float, nx: int, ny: int, nz: int) -> HexMesh:
    """Uniform structured Hex8 mesh of the box [0, lx] x [0, ly] x [0, lz]."""
    if min(nx, ny, nz) < 1:
        raise ValueError("need at least one element per direction")

    def grid(n0, n1, n2):
        a, b, c = np.meshgrid(np.arange(n0), np.arange(n1), np.arange(n2), indexing="ij")
        # Fortran order makes the first index the fastest, matching id = i + n0*(j + n1*k).
        return np.stack([a.ravel(order="F"), b.ravel(order="F"), c.ravel(order="F")], axis=1)

    node_index = grid(nx + 1, ny + 1, nz + 1)
    nodes = node_index * np.array([lx / nx, ly / ny, lz / nz])

    elem_index = grid(nx, ny, nz)
    ijk = elem_index[:, None, :] + NODE_OFFSETS[None, :, :]          # (ne, 8, 3)
    elements = ijk[..., 0] + (nx + 1) * (ijk[..., 1] + (ny + 1) * ijk[..., 2])

    return HexMesh(nodes=nodes.astype(float), elements=elements.astype(np.int64),
                   node_index=node_index, elem_index=elem_index, shape=(nx, ny, nz))


def perturb_interior(mesh: HexMesh, amplitude: float = 0.2, seed: int = 0) -> HexMesh:
    """Randomly move interior nodes by up to `amplitude` times the local grid spacing.

    Boundary nodes stay put, so box faces remain planar. Keep amplitude < ~0.3 to avoid
    inverted elements (the element routines raise if that happens).
    """
    rng = np.random.default_rng(seed)
    spacing = mesh.nodes.max(axis=0) / np.asarray(mesh.shape)
    interior = np.setdiff1d(np.arange(mesh.n_nodes), mesh.boundary_nodes())
    nodes = mesh.nodes.copy()
    nodes[interior] += rng.uniform(-amplitude, amplitude, (interior.size, 3)) * spacing
    return replace(mesh, nodes=nodes)


def node_dofs(node_ids, components=(0, 1, 2)) -> np.ndarray:
    """Global DOF ids of the given nodes and components, node-major order."""
    node_ids = np.asarray(node_ids, dtype=np.int64)
    comps = np.asarray(components, dtype=np.int64)
    return (3 * node_ids[:, None] + comps[None, :]).ravel()


def element_dofs(elements: np.ndarray) -> np.ndarray:
    """(n_elements, 24) global DOF ids, ordered [u0x, u0y, u0z, u1x, ...] per element."""
    return (3 * elements[:, :, None] + np.arange(3)).reshape(elements.shape[0], 24)
