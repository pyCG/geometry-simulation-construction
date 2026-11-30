"""The TET10 mesh of an assembly (step 2 of the README), on the swept mesher of fesolver/swept_mesh.py.

Until 26 Nov 2026 every solid was meshed here with gmsh. Since 27 Nov 2026 (user: "Why the geometry goes to gmesh, if we have
our own mesh? ... Remove Gmsh, we will not use it") the solver has one mesher, the swept one: the Hex20 columns of every body
(bolt holes as O-grids, the webs sharing their footprint with the module, the steps of the slits tied) and, for TET10, the same
mesh cut into tetrahedra (swept_mesh.tet10_of). ``mesh_assembly`` and ``mesh_solid`` keep their signatures so every caller
reads the same mesh object as before: ``AssemblyMesh`` fields (nodes, node_module, tets (T, 10), tet_module, facet_tris
{(module, facet): (n, 6)}, edge_segs, holes) plus the ties of the step walls.

TET10 node order (gmsh's, which the element library uses): corners 0..3, mid-edge nodes 4:(0,1) 5:(1,2) 6:(0,2) 7:(0,3) 8:(2,3)
9:(1,3); TRI6 corners 0..2, mids 3:(0,1) 4:(1,2) 5:(2,0); LINE3 ends 0, 1 and the middle node 2. The wall of the bolt hole k of
a module is its pseudo-facet n_faces + k in ``facet_tris``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

#: corner permutation that flips a tetrahedron (swap corners 1 and 2) and the mid-edge nodes that go with it
_FLIP = [0, 2, 1, 3, 6, 5, 4, 7, 9, 8]


@dataclass
class AssemblyMesh:
    nodes: np.ndarray                      # (N, 3) [mm]
    node_module: np.ndarray                # (N,)
    tets: np.ndarray                       # (T, 10) global node indices
    tet_module: np.ndarray                 # (T,)
    facet_tris: dict = field(default_factory=dict)   # (module, facet) -> (n, 6)
    edge_segs: dict = field(default_factory=dict)    # (module, a, b) -> (n, 3), a < b module-local point indices
    solids: list = field(default_factory=list)
    l_e: float = 0.0
    symmetric: bool = False                # every piece from mirrored copies of one quarter mesh
    holes: dict = field(default_factory=dict)        # (module, k) -> {p0, p1, r, bolt, facet}: the bolt holes, facet = the wall pseudo-facet
    hole_size: float = 0.0

    @property
    def n_dofs(self):
        return 3 * len(self.nodes)

    def facet_nodes(self, module, facet):
        return np.unique(self.facet_tris[(module, facet)])

    def edge_nodes(self, module, a, b):
        return np.unique(self.edge_segs[(module, min(a, b), max(a, b))])

    def line_key(self, module, facet, p0, p1, tol=1e-6):
        """The entry of edge_segs of the line (p0, p1) on the facet of the module."""
        s = next(q for q in self.solids if q["index"] == module)
        for k, c in enumerate(s.get("cuts") or []):
            if int(c["facet"]) == int(facet) and np.linalg.norm(np.subtract(c["p0"], p0)) < tol and np.linalg.norm(np.subtract(c["p1"], p1)) < tol:
                return (module, "line", k)
        raise ValueError(f"the line {p0} - {p1} on facet {facet} of module {module} is not in the mesh")

    def band_nodes(self, module, facet, p0, p1, width):
        """The nodes of a facet within width / 2 of the segment p0 - p1 (a support strip, no line in the mesh)."""
        n = np.unique(self.facet_tris[(module, facet)]); X = self.nodes[n]
        a, b = np.asarray(p0, float), np.asarray(p1, float); d = b - a
        t = np.clip(((X - a) @ d) / max(d @ d, 1e-30), 0.0, 1.0)
        near = n[np.linalg.norm(X - (a + t[:, None] * d), axis=1) <= width / 2.0]
        if len(near) == 0:
            raise ValueError(f"no node of facet {facet} of module {module} within {width / 2:g} mm of the support line")
        return near

    def line_nodes(self, module, facet, p0, p1):
        return np.unique(self.edge_segs[self.line_key(module, facet, p0, p1)])

    def surface_tris(self):
        """All facet triangles with their (module, facet) tags."""
        tris, tags = [], []
        for (m, f), t in self.facet_tris.items():
            tris.append(t)
            tags.append(np.repeat([[m, f]], len(t), axis=0))
        return np.vstack(tris), np.vstack(tags)

def _tet_volumes(nodes, tets):
    X = nodes[tets[:, :4]]
    return np.einsum("ti,ti->t", X[:, 1] - X[:, 0], np.cross(X[:, 2] - X[:, 0], X[:, 3] - X[:, 0])) / 6.0

def hole_frame(h):
    """Axis point, unit axis and the length of a hole {p0, p1, r}."""
    p0, p1 = np.asarray(h["p0"], dtype=float), np.asarray(h["p1"], dtype=float)
    d = p1 - p0
    L = float(np.linalg.norm(d))
    return p0, d / L, L

def radial(X, h):
    """Unit radial vectors from the axis of hole ``h`` to the points ``X`` (n, 3) and their radii."""
    p0, u, _ = hole_frame(h)
    v = (np.atleast_2d(X) - p0)
    v = v - np.outer(v @ u, u)
    rho = np.linalg.norm(v, axis=1)
    return v / np.where(rho > 0, rho, 1.0)[:, None], rho

def orient_wall(nodes, tris, h):
    """Six-node wall triangles wound so that their normal points at the axis of the hole (outward from the solid)."""
    X = nodes[tris[:, :3]]
    n = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0])
    e_r, _ = radial(X.mean(axis=1), h)
    flip = np.einsum("ti,ti->t", n, e_r) > 0
    tris = tris.copy()
    tris[flip] = tris[flip][:, _TRI_REV]
    return tris


def mesh_assembly(solids, l_e, verbose=False, symmetric=True, hole_size=None, element="TET10", n_layers=2, tol=1e-3, webs="conforming",
                  sweep="vertical", tips="split"):
    """One mesh of all solids (node indices offset per body) by the swept mesher; ``element`` "TET10" (the default, the mesh of the
    TET10 runs), "HEX20" or "HEX27". ``verbose`` and ``symmetric`` are kept for the callers of the gmsh mesher (a swept mesh of a
    quarter piece is the mirror of the module's own, so the mirror symmetry is there by construction)."""
    from .swept_mesh import mesh_assembly_swept
    return mesh_assembly_swept(solids, float(l_e), n_layers=int(n_layers), hole_size=hole_size, tol=float(tol), webs=webs, sweep=sweep,
                               tips=tips, element=element)


def mesh_solid(solid, l_e, verbose=False, hole_size=None, n_layers=2, tol=1e-3):
    """The TET10 mesh of one solid as the gmsh mesher returned it: (nodes, tets, {facet: tri6}, {(a, b) or ("line", k): line3})."""
    s = dict(solid, index=0)
    m = mesh_assembly([s], l_e, hole_size=hole_size, n_layers=n_layers, tol=tol)
    return (np.asarray(m.nodes, float), np.asarray(m.tets, int), {f: t for (_, f), t in m.facet_tris.items()},
            {k[1:]: v for k, v in m.edge_segs.items()})


def check_conforming(mesh, tol=1e-6):
    """Conformity of the mesh inside every module: each tetrahedron face belongs to
    one tetrahedron (a boundary face, which must be a facet triangle) or to two
    (an interior face, both sharing the same three corner nodes), never to more,
    so no hanging nodes; and the mid-edge nodes sit at the edge midpoints
    (straight-sided elements, constant Jacobian).  Interfaces between modules are
    not conforming by design: the modules are meshed on their own and bonded by
    the ties.  Returns a dict with the counts and the largest midpoint deviation,
    and raises when a face is shared by more than two elements, a boundary face is
    no facet triangle or a mid-edge node is off its midpoint."""
    from collections import Counter
    faces = Counter()
    for t in mesh.tets:
        for f in ((0, 1, 2), (0, 1, 3), (1, 2, 3), (0, 2, 3)):
            faces[tuple(sorted(int(v) for v in t[list(f)]))] += 1
    shared = Counter(faces.values())
    boundary = {f for f, c in faces.items() if c == 1}
    skin = {tuple(sorted(int(v) for v in tri[:3])) for tri in np.vstack(list(mesh.facet_tris.values()))}
    tied = {int(v) for t in getattr(mesh, "ties", []) for v in np.concatenate([np.ravel(t["slave"]), np.ravel(t["master_faces"])])}
    boundary = {f for f in boundary if not set(f) <= tied}                 # the tied step walls of the slits are inner faces
    X = mesh.nodes
    MID = [(0, 1), (1, 2), (0, 2), (0, 3), (2, 3), (1, 3)]
    dev = max(float(np.abs(X[mesh.tets[:, 4 + k]] - 0.5 * (X[mesh.tets[:, a]] + X[mesh.tets[:, b]])).max()) for k, (a, b) in enumerate(MID))
    if any(k > 2 for k in shared):
        raise ValueError(f"{sum(v for k, v in shared.items() if k > 2)} faces are shared by more than two tetrahedra")
    if boundary != skin:
        raise ValueError(f"{len(boundary ^ skin)} boundary faces are no facet triangles (or the reverse)")
    if dev > tol:
        raise ValueError(f"mid-edge nodes up to {dev:.2e} mm off the edge midpoints")
    return dict(interior_faces=shared.get(2, 0), boundary_faces=shared.get(1, 0), midpoint_deviation=dev, tets=int(len(mesh.tets)))
