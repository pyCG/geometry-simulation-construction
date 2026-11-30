"""
Rhino / Grasshopper export for the Waterbomb module.
"""


def to_grasshopper(pts, connectivity, join_tolerance=0.01):
    """
    Convert points + polygon connectivity to a Rhino closed polysurface with labels.

    Parameters
    ----------
    pts            : (N, 3) array-like of node coordinates [x, y, z]
    connectivity   : list of face index lists (any polygon size)
    join_tolerance : tolerance used to join Brep faces (default 0.01)

    Returns
    -------
    polysurface : Rhino.Geometry.Brep
    face_breps  : list of individual Rhino.Geometry.Brep faces
    node_labels : list of rg.TextDot — one per node
    face_labels : list of rg.TextDot — one per face, at centroid
    """
    import Rhino.Geometry as rg

    pts = [[float(v) for v in p] for p in pts]

    node_labels = []
    for i, p in enumerate(pts):
        dot = rg.TextDot(str(i), rg.Point3d(p[0], p[1], p[2]))
        dot.FontHeight = float(10)
        node_labels.append(dot)

    face_breps = []
    face_labels = []
    for f_idx, face in enumerate(connectivity):
        face = list(face)
        if len(face) < 3:
            continue

        verts = [rg.Point3d(pts[i][0], pts[i][1], pts[i][2]) for i in face]

        cx = sum(v.X for v in verts) / len(verts)
        cy = sum(v.Y for v in verts) / len(verts)
        cz = sum(v.Z for v in verts) / len(verts)
        dot = rg.TextDot(str(f_idx), rg.Point3d(cx, cy, cz))
        dot.FontHeight = float(10)
        face_labels.append(dot)

        verts.append(verts[0])
        pl = rg.Polyline(verts)
        crv = pl.ToNurbsCurve()
        breps = rg.Brep.CreatePlanarBreps(crv, 1e-6)
        if breps:
            face_breps.extend(breps)

    joined = rg.Brep.JoinBreps(face_breps, join_tolerance)
    polysurface = joined[0] if joined else None

    return polysurface, face_breps, node_labels, face_labels
