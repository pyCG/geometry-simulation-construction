"""
Folding table — the lower surface of the module E in the flat and in the folded state, with the centroid of every
facet domain, the data of the technical drawings of the folding table (folding_drawing.py).

The flat module lies on the table plane z = 0 and folds by the facet-wise maps of refold.py.  The coordinates are
in the frame of the module: the origin at its centre, x along a, y along b, z up.  Facet I (the central strip,
2 e_x by 2 e_y) stays on the table in every state, and the other facets rise from it.  Three kinds of rows:

    centroid   the area centroid of a facet domain of the lower surface, flat and folded, and the midpoint, in
               plan, between the flat centroid and the folded centroid projected onto the table plane, with the
               path of the centroid while the module folds (path, flat to folded)
    facet      a corner of a facet of the zero-thickness module, the crease pattern of the table
    surface    a vertex of a face of the lower surface of the stage (slits, extensions and openings included),
               the rows of one loop in order, loop 0 the outline and loops 1, 2, ... the openings

    folding_table(wb, stage, gamma_to)   the rows, with the design parameters

The boundary pieces have the facet domains of E in their quarters: V_l the quarters ul and ll, V_r ur and lr,
H_l ll and lr, H_u ul and ur, and Q_<q> the quarter q.
"""
import math

import numpy as np

from . import refold

FACETS = ("I", "II", "III", "IV", "V", "VI", "VII")
PATH_STEPS = 24                                    # points of the path of a centroid from flat to folded, less one
QUARTERS = (("ur", 1.0, 1.0), ("ul", -1.0, 1.0), ("ll", -1.0, -1.0), ("lr", 1.0, -1.0))
COLUMNS = ("kind", "quarter", "facet", "face", "loop", "vertex", "area",
           "x_flat", "y_flat", "z_flat", "x_folded", "y_folded", "z_folded", "x_mid", "y_mid")


def _quarter(s):
    return next(q for q, sx, sy in QUARTERS if sx == s[0] and sy == s[1])


def _moved(maps, k, s, P):
    """Points P of a piece on facet k of the quarter s, moved by the map of that facet (refold.refold for one
    facet).  maps None keeps them."""
    P = np.atleast_2d(np.asarray(P, float))
    if maps is None:
        return P
    L, t = maps[k]
    return ((P * s) @ L.T + t) * s


def folding_table(wb, stage="TMSEB", gamma_to=None, piece=None, bolt=None):
    """Rows of the folding table of the module E of wb at the stage, folded at gamma_to (default wb.gamma).
    piece = (X, faces) gives the closed E piece (loop lists, openings as inner loops), otherwise it is built by
    holes.solid.  bolt names the bolt of the openings of diameter d_b (M10, for instance).  Returns {"stage", "gamma", "design", "rows"}, every row a dict over COLUMNS."""
    from .holes import solid
    gamma_to = float(wb.gamma if gamma_to is None else gamma_to)
    X, faces = piece if piece is not None else solid(wb, stage, "E")[:2]
    X = np.asarray(X, float)
    flat = refold.facet_maps(wb, math.pi / 2)
    folded = None if abs(gamma_to - wb.gamma) < 1e-12 else refold.facet_maps(wb, gamma_to)
    rows = []

    def row(kind, q, k, flat_p, folded_p, **extra):
        r = dict.fromkeys(COLUMNS, "")
        r.update(kind=kind, quarter=q, facet=FACETS[k], **extra)
        for axis, v in zip("xyz", flat_p):
            r[axis + "_flat"] = float(v)
        for axis, v in zip("xyz", folded_p):
            r[axis + "_folded"] = float(v)
        rows.append(r)
        return r

    # area centroids of the facet domains of the lower surface; the maps are affine, so they carry the centroid
    steps = [refold.facet_maps(wb, g) for g in np.linspace(math.pi / 2, gamma_to, PATH_STEPS + 1)[1:-1]]
    for s, k, area, c in sorted(refold.facet_centroids(wb, X, faces), key=lambda e: (_quarter_order(e[0]), e[1])):
        p0, p1 = _moved(flat, k, s, c)[0], _moved(folded, k, s, c)[0]
        path = [p0] + [_moved(maps, k, s, c)[0] for maps in steps] + [p1]
        row("centroid", _quarter(s), k, p0, p1, area=float(area),
            x_mid=0.5 * float(p0[0] + p1[0]), y_mid=0.5 * float(p0[1] + p1[1]),
            path=[[float(v) for v in q] for q in path])

    # corners of the facets of the zero-thickness module, the crease pattern
    if not hasattr(wb, "X_ur_ZTM"):
        wb.zero_thickness_module()
    Z = np.asarray(wb.X_ur_ZTM, float)
    for q, sx, sy in QUARTERS:
        s = np.array([sx, sy, 1.0])
        for k, f in enumerate(refold._facets(wb)):
            if flat[k] is None:                           # a facet collapsed by e_x = 0 or e_y = 0
                continue
            P = Z[f] * s
            for n, (p0, p1) in enumerate(zip(_moved(flat, k, s, P), _moved(folded, k, s, P))):
                row("facet", q, k, p0, p1, vertex=int(f[n]))

    # vertices of the faces of the lower surface, every face with the map of its facet
    for f, s, k in sorted(refold.lower_faces(wb, X, faces), key=lambda e: (_quarter_order(e[1]), e[2], e[0])):
        for n, loop in enumerate(faces[f]):
            for v, p0, p1 in zip(loop, _moved(flat, k, s, X[loop]), _moved(folded, k, s, X[loop])):
                row("surface", _quarter(s), k, p0, p1, face=int(f), loop=n, vertex=int(v))
    design = {k: float(getattr(wb, k)) for k in ("a", "b", "c", "gamma", "e_x", "e_y", "h", "d_b", "e_b", "d1", "d2")}
    design["bolt_config"] = [list(e) for e in wb.bolt_config]                 # long form: e_b, d1, d2 per bolt
    design["bolt"] = str(bolt).strip() if bolt else ""
    # the bolts of the upper-right quarter, their own opening (outer) and the neighbour's (inner), folded positions
    design["bolts"] = [dict(node=int(e["ref_node"]), facet=int(e["facet_id"]), e_b=float(e["e_b"]), d1=float(e["d1"]),
                            d2=float(e["d2"]), outer=[[float(v) for v in e["c_outer"]], [float(v) for v in e["c_outer_proj"]]],
                            inner=[[float(v) for v in e["c_inner"]], [float(v) for v in e["c_inner_proj"]]])
                       for e in (getattr(wb, "bolt_entries", None) or [])] if stage == "TMSEB" else []
    return {"stage": stage, "gamma": gamma_to, "design": design, "rows": rows}


def _quarter_order(s):
    return [q for q, _, _ in QUARTERS].index(_quarter(s))
