"""Small mesh helpers for the notebooks and the tests: a structured box of ten-node tetrahedra (tension coupon, bending
beam) and node selections on planes and boxes.

Since 27 Nov 2026 without gmsh (user: "Remove Gmsh, we will not use it"): the box is the structured Hex20 box of
fesolver/hex20.py cut into TET10 by swept_mesh.tets_of_hexes (two prisms per hexahedron, three tetrahedra per prism, the
diagonals through the smallest node number), the node order of fesolver.elements (corners 0-3, mids 4:(0,1) 5:(1,2) 6:(0,2)
7:(0,3) 8:(2,3) 9:(1,3)), every element of positive volume."""
from __future__ import annotations

import math

import numpy as np


def box_mesh(lx, ly, lz, l_e):
    """Ten-node tet mesh of the box [0,lx]x[0,ly]x[0,lz], element edges at most about l_e. Returns (nodes, tets)."""
    from . import hex20 as hx
    from .swept_mesh import tets_of_hexes
    n = [max(1, int(math.ceil(float(v) / float(l_e) - 1e-9))) for v in (lx, ly, lz)]
    X, H = hx.box_mesh(float(lx), float(ly), float(lz), *n)
    Xt, T, _, _, _ = tets_of_hexes(X, H)
    used = np.unique(T)
    new = -np.ones(len(Xt), int); new[used] = np.arange(len(used))
    return np.asarray(Xt[used], float), new[T]


def face_nodes_on_plane(nodes, point, normal, tol=1e-6):
    """Indices of nodes lying on the plane through ``point`` with unit
    ``normal`` (within ``tol``)."""
    normal = np.asarray(normal, float); normal /= np.linalg.norm(normal)
    d = (np.asarray(nodes, float) - np.asarray(point, float)) @ normal
    return np.where(np.abs(d) < tol)[0]


def nodes_in_box(nodes, lo, hi, tol=1e-9):
    nodes = np.asarray(nodes, float)
    lo = np.asarray(lo, float) - tol; hi = np.asarray(hi, float) + tol
    return np.where(np.all((nodes >= lo) & (nodes <= hi), axis=1))[0]
