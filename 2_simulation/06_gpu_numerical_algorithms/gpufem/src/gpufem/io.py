"""Legacy-VTK output (open the .vtk file in ParaView)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .mesh import HexMesh

VTK_HEXAHEDRON = 12  # same local node order as gpufem's Hex8


def _write_field(fh, name: str, values: np.ndarray):
    values = np.asarray(values, dtype=float)
    if values.ndim == 2 and values.shape[1] == 3:
        fh.write(f"VECTORS {name} double\n")
    elif values.ndim == 1:
        fh.write(f"SCALARS {name} double 1\nLOOKUP_TABLE default\n")
        values = values[:, None]
    else:
        raise ValueError(f"field {name!r}: use shape (n,) or (n, 3), got {values.shape}")
    np.savetxt(fh, values, fmt="%.10e")


def write_vtk(path, mesh: HexMesh, point_data: dict = None, cell_data: dict = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        fh.write("# vtk DataFile Version 3.0\ngpufem\nASCII\nDATASET UNSTRUCTURED_GRID\n")
        fh.write(f"POINTS {mesh.n_nodes} double\n")
        np.savetxt(fh, mesh.nodes, fmt="%.10e")
        fh.write(f"CELLS {mesh.n_elements} {9 * mesh.n_elements}\n")
        np.savetxt(fh, np.hstack([np.full((mesh.n_elements, 1), 8), mesh.elements]), fmt="%d")
        fh.write(f"CELL_TYPES {mesh.n_elements}\n")
        np.savetxt(fh, np.full(mesh.n_elements, VTK_HEXAHEDRON), fmt="%d")
        if point_data:
            fh.write(f"POINT_DATA {mesh.n_nodes}\n")
            for name, values in point_data.items():
                _write_field(fh, name, values)
        if cell_data:
            fh.write(f"CELL_DATA {mesh.n_elements}\n")
            for name, values in cell_data.items():
                _write_field(fh, name, values)
    return path
