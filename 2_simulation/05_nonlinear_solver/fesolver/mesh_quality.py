"""Element quality of a mesh for the Mesh view of the setup page (21 Nov 2026): the scaled Jacobian (Knupp 2001) of every element,
the surface faces coloured by the element they belong to, and the edges of the elements below a threshold (drawn through the solid,
so that a poor element inside the module is seen too).

Swept Hex20 (swept_mesh.SweptMesh): the min over the 8 corners and the 27 Gauss points (swept_mesh.quality; the corners of a
collapsed edge, the knife-edge wedges, are left out). TET10 (mesh.AssemblyMesh): the corner scaled Jacobian of the straight tetrahedron,
min over its 4 corners of det[e1, e2, e3] / (|e1| |e2| |e3|), times sqrt(2) so that the regular tetrahedron has 1 (Verdict). Both are
1 for the ideal element and 0 for a flat one; below 0.2 an element is poor, below 0.1 bad."""
import numpy as np

#: the bins of the histogram and of the colour scale of the page
BINS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0001]
#: elements below this are sent with their edges (the page filters them with its own threshold, at most this)
SEND_BELOW = 0.5
_HEX_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))
_TET_EDGES = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))


def tet_scaled_jacobian(nodes, tets):
    """Corner scaled Jacobian of every tetrahedron (its four corners), normalised to 1 for the regular tetrahedron."""
    X = nodes[tets[:, :4]]
    out = np.full(len(tets), np.inf)
    for i, (a, b, c) in enumerate(((1, 2, 3), (2, 0, 3), (0, 1, 3), (1, 0, 2))):     # the three edges from corner i, right-handed
        e1, e2, e3 = X[:, a] - X[:, i], X[:, b] - X[:, i], X[:, c] - X[:, i]
        d = np.einsum("ij,ij->i", np.cross(e1, e2), e3)
        L = np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1) * np.linalg.norm(e3, axis=1)
        out = np.minimum(out, np.sqrt(2.0) * d / np.where(L > 0, L, np.inf))
    return np.abs(out) if np.median(out) < 0 else out                                  # the winding of the mesh, not of the element


def element_quality(mesh):
    """(element kind, quality per element, connectivity of the corners)."""
    if getattr(mesh, "element", "TET10") in ("HEX20", "HEX27"):
        from .swept_mesh import quality
        return getattr(mesh, "element", "HEX20"), np.asarray(quality(mesh.nodes, mesh.hexes)["per_element"], dtype=float), mesh.hexes[:, :8]
    return "TET10", tet_scaled_jacobian(mesh.nodes, mesh.tets), mesh.tets[:, :4]


def quality_view(mesh, skin_index):
    """The data of the quality view in the node numbering of the display skin (``skin_index``: the mesh node of every skin node):
    faces (corner polygons) with module, facet and the quality of their element; the elements below SEND_BELOW with their corner
    edges (coordinates) and quality; the histogram over BINS and the min / mean."""
    kind, q, corners = element_quality(mesh)
    hexmesh = kind in ("HEX20", "HEX27")
    nf = 4 if hexmesh else 3
    owner = {}
    if hexmesh:
        from .hex20 import FACES
        for e, h in enumerate(mesh.hexes):
            for F in FACES:
                owner.setdefault(frozenset(h[F[:4]].tolist()), e)
    else:
        for e, t in enumerate(mesh.tets[:, :4]):
            for f in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
                owner.setdefault(frozenset(t[list(f)].tolist()), e)
    new = -np.ones(len(mesh.nodes), dtype=int)
    new[skin_index] = np.arange(len(skin_index))
    faces, fm, ff, fq = [], [], [], []
    src = mesh.facet_quads if hexmesh else mesh.facet_tris
    for (m, fi), Q in src.items():
        for f in Q[:, :nf]:
            e = owner.get(frozenset(f.tolist()))
            if e is None:                                              # a collapsed face of a wedge (three distinct corners)
                e = owner.get(frozenset(set(f.tolist())))
            faces.append(new[f].tolist()); fm.append(int(m)); ff.append(int(fi)); fq.append(float(q[e]) if e is not None else float("nan"))
    bad = np.flatnonzero(q < SEND_BELOW)
    bad = bad[np.argsort(q[bad])]
    E = np.array(_HEX_EDGES if hexmesh else _TET_EDGES)
    elements = []
    for e in bad:
        c = corners[e]
        segs = [[np.round(mesh.nodes[c[a]], 2).tolist(), np.round(mesh.nodes[c[b]], 2).tolist()] for a, b in E if c[a] != c[b]]
        elements.append(dict(q=round(float(q[e]), 4), module=int(getattr(mesh, "hex_module", getattr(mesh, "tet_module", None))[e])
                             if hasattr(mesh, "hex_module") or hasattr(mesh, "tet_module") else None, segs=segs))
    ok = np.isfinite(q)
    return dict(kind=kind, faces=faces, face_module=fm, face_facet=ff, face_q=[round(x, 4) for x in fq], bins=BINS,
                hist=np.histogram(q[ok], BINS)[0].tolist(), q_min=float(q[ok].min()), q_mean=float(q[ok].mean()), n=int(ok.sum()),
                send_below=SEND_BELOW, poor=elements)

