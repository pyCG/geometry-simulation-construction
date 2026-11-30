"""
Interactive 3D page of the façade of cut WB 2.0 modules (notebooks/WB_façade.ipynb):
three.js inlined (vendor/three.min.js), an assembly slider that slides the modules
in along -e_x column by column, and the parameters a, b, gamma, e_x, e_y, h and the
size of the façade.

    panel = controls()                       # notebook, ipywidgets sliders rebuild the page
    save(page(fc.design()), "facade.html")   # standalone page, the assembly slider works offline
    python -m waterbomb.symmetric.facade_view --serve      # browser page with every slider live

The cut module is the TMSE of the package with the four corner pieces of Eq. (16)
removed: every face is clipped in plan against the corner pieces (vertical faces
along their own horizontal direction) and the cut faces in the planes y = +-y_P
are added from the section of the module.
"""
import argparse
import html
import json
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

from . import facade_cut as fc
from .view3d import VENDOR, Scene

OUT = Path(__file__).resolve().parents[2] / "outputs" / "facade"


# ── the cut module as a closed mesh ──────────────────────────────────────────

def _corner_region(wb, far=1e4):
    """Union of the four corner pieces in plan, extended beyond the module."""
    f = fc.closed_forms(wb)
    y0, x0 = f["y_P"], f["S_x"] / 2
    xm = float(fc.midline_x(wb, far))
    X = max(far, xm + far)                       # beyond the midline also when it runs flatter than 45 degrees
    q = Polygon([(x0, y0), (X, y0), (X, far), (xm, far)])
    return unary_union([Polygon(np.asarray(q.exterior.coords) * [sx, sy]) for sx in (1, -1) for sy in (1, -1)])


def _newell(Q):
    n = np.zeros(3)
    for k in range(len(Q)):
        n += np.cross(Q[k], Q[(k + 1) % len(Q)])
    return n


def _parts(geom):
    if geom.is_empty:
        return []
    return [g for g in getattr(geom, "geoms", [geom]) if g.geom_type == "Polygon" and g.area > 1e-8]


def _clip_face(Q, region, keep_outside=True):
    """Pieces of the planar face Q (k x 3) outside (or inside) the plan region."""
    n = _newell(Q)
    if np.linalg.norm(n) < 1e-12:
        return []
    if abs(n[2]) > 1e-9 * np.linalg.norm(n):                       # a face over the plan
        poly = Polygon(Q[:, :2])
        poly = poly if poly.is_valid else poly.buffer(0)
        if keep_outside and not poly.intersects(region):
            return [Q]
        if not keep_outside and not poly.intersects(region):
            return []
        rest = poly.difference(region) if keep_outside else poly.intersection(region)
        if keep_outside and abs(rest.area - poly.area) < 1e-9 * max(poly.area, 1.0):
            return [Q]
        ccw = n[2] > 0
        out = []
        for part in _parts(rest):
            if part.interiors:
                raise ValueError("a clipped face with a hole")
            P = np.asarray(part.exterior.coords)[:-1]
            if Polygon(P).exterior.is_ccw != ccw:
                P = P[::-1]
            z = Q[0, 2] - (n[0] * (P[:, 0] - Q[0, 0]) + n[1] * (P[:, 1] - Q[0, 1])) / n[2]
            out.append(np.column_stack([P, z]))
        return out
    # a vertical face: clip along its horizontal direction t
    d = Q[:, :2] - Q[0, :2]
    t = d[np.argmax(np.linalg.norm(d, axis=1))]
    t = t / np.linalg.norm(t)
    s = d @ t
    seg = LineString([Q[0, :2] + s.min() * t, Q[0, :2] + s.max() * t])
    kept = seg.difference(region) if keep_outside else seg.intersection(region)
    if keep_outside and abs(kept.length - seg.length) < 1e-9:
        return [Q]
    sz = Polygon(np.column_stack([s, Q[:, 2]]))
    sz = sz if sz.is_valid else sz.buffer(0)
    out = []
    for piece in getattr(kept, "geoms", [kept]):
        if piece.is_empty or piece.length < 1e-8:
            continue
        a, b = sorted(((np.asarray(piece.coords) - Q[0, :2]) @ t)[[0, -1]])
        for part in _parts(sz.intersection(box(a, -1e6, b, 1e6))):
            P = np.asarray(part.exterior.coords)[:-1]
            out.append(np.column_stack([Q[0, 0] + P[:, 0] * t[0], Q[0, 1] + P[:, 0] * t[1], P[:, 1]]))
    return out


def _cut_face(wb, cols, eps=1e-7):
    """Section of the module in the plane y = y_P for S_x/2 <= x <= S_x, the
    face that the cut leaves on the upper-right quarter (polygon k x 3)."""
    f = fc.closed_forms(wb)
    y0, x0, x1 = f["y_P"] - eps, f["S_x"] / 2, f["S_x"]
    xs = [x0, x1]
    for T in cols.tris:                                            # where the plane meets the triangle edges
        for A, B in ((T[0], T[1]), (T[1], T[2]), (T[2], T[0])):
            if (A[1] - y0) * (B[1] - y0) < 0:
                xs.append(A[0] + (y0 - A[1]) / (B[1] - A[1]) * (B[0] - A[0]))
    xs = np.unique(np.clip(xs, x0, x1))
    xq = np.unique(np.concatenate([xs - 1e-6, xs + 1e-6, 0.5 * (xs[1:] + xs[:-1])]))
    xq = xq[(xq > x0) & (xq < x1)]
    z = cols.crossings(np.column_stack([xq, np.full_like(xq, y0)]))
    ok = ~np.isnan(z[:, 0])
    if z.shape[1] != 2:
        raise ValueError("the section of the module at y_P is not a single interval")
    lo = np.column_stack([xq[ok], np.full(ok.sum(), f["y_P"]), z[ok, 0]])
    hi = np.column_stack([xq[ok], np.full(ok.sum(), f["y_P"]), z[ok, 1]])
    return np.vstack([lo, hi[::-1]])


def _in_plane(P, y, ccw):
    """A polygon P (k x 2) of the plane y = const in (x, z) as k x 3, wound as ccw says."""
    if Polygon(P).exterior.is_ccw != ccw:
        P = P[::-1]
    return np.column_stack([P[:, 0], np.full(len(P), y), P[:, 1]])


def _split_cut_plane(Q, f, eps=1e-7):
    """A face Q split where it lies in a cut plane y = +-y_P over the span
    S_x/2 <= |x| <= S_x of the cut faces: (the parts outside the span, the part
    inside as a polygon in (x, z) with its side (sign x, sign y), or None).  The
    cut face covers that part already (the end face of the slit tab at P, a
    rhombus, lies there with half of it), so the module keeps it once."""
    if np.ptp(Q[:, 1]) > eps or abs(abs(Q[0, 1]) - f["y_P"]) > eps:
        return [Q], None
    P = Polygon(Q[:, [0, 2]])
    if not P.is_valid or P.area < 1e-12:
        return [Q], None
    span = box(-f["S_x"] / 2, -1e9, f["S_x"] / 2, 1e9)
    inside = P.difference(span)
    if inside.area < 1e-9 * P.area:
        return [Q], None
    ccw = P.exterior.is_ccw
    kept = [_in_plane(np.asarray(g.exterior.coords)[:-1], Q[0, 1], ccw) for g in _parts(P.intersection(span))]
    return kept, ((np.sign(inside.centroid.x), np.sign(Q[0, 1])), inside)


def _less(Q, covered):
    """The cut face Q (k x 3, in a plane y = const) less the polygons covered
    (in (x, z)), wound as Q."""
    if not covered:
        return [Q]
    P = Polygon(Q[:, [0, 2]])
    rest = P.difference(unary_union(covered).buffer(1e-5, join_style=2))     # no slivers along the shared edges
    if any(g.interiors for g in _parts(rest)):
        raise ValueError("a cut face with a hole")
    return [_in_plane(np.asarray(g.exterior.coords)[:-1], Q[0, 1], P.exterior.is_ccw) for g in _parts(rest)]


def cut_module_mesh(wb, pieces=False, part="E", thick=None):
    """Nodes and faces of the cut module or of a cut catalogue piece (part E,
    V_r, V_l, H_u, H_l, Q_ur, ...), closed, or with pieces=True of the corner
    pieces that the cut removes from it.  No two faces overlap: over its span
    the cut face is the only face in the cut plane.  thick (default: the option
    of fc.set_facade_thick) thickens the facets V and VI to t_VII where they
    have no contact, thicken()."""
    thick = fc.facade_thick(wb) if thick is None else thick
    if thick and not pieces:
        return thicken(wb, *cut_module_mesh(wb, part=part, thick=False))
    name, quarters = wb._catalogue_signs(part)
    X, F = wb.catalogue_surfaces("TMSE", name)
    X = np.asarray(X, float)
    region = _corner_region(wb)
    f = fc.closed_forms(wb)
    polys, covered = [], []
    for face in F:
        if len(face) >= 3:
            covered.append(_split_cut_plane(X[list(face)], f)[1])       # what the module covers, before the cut
            for Q in _clip_face(X[list(face)], region, keep_outside=not pieces):
                polys += _split_cut_plane(Q, f)[0]
    covered = [c for c in covered if c is not None]
    C = _cut_face(wb, fc.Columns(wb, "TMSE"))
    for sx, sy in quarters:
        Q = C * [sx, sy, 1]
        Q = Q[::-1] if (sx * sy < 0) != pieces else Q
        # the corner pieces end on the cut face less what the module covers in the cut plane
        polys += _less(Q, [p for s, p in covered if s == (sx, sy)]) if pieces else [Q]
    nodes, faces = [], []
    for P in polys:
        faces.append(list(range(len(nodes), len(nodes) + len(P))))
        nodes += list(P)
    return np.asarray(nodes), faces


# ── facets V and VI thickened to t_VII (an option) ───────────────────────────

def _plane(Q):
    """Coefficients (c0, cx, cy) of z = c0 + cx x + cy y of a face that is not vertical."""
    n = _newell(Q)
    return np.array([Q[0, 2] + (n[0] * Q[0, 0] + n[1] * Q[0, 1]) / n[2], -n[0] / n[2], -n[1] / n[2]])


def _halfplane(P, g):
    """The polygon P (k x 2) clipped to g0 + gx x + gy y >= 0 (one Sutherland-Hodgman step)."""
    v = g[0] + P @ g[1:]
    out = []
    for k in range(len(P)):
        a, b, va, vb = P[k - 1], P[k], v[k - 1], v[k]
        if vb >= 0:
            if va < 0:
                out.append(a + (b - a) * va / (va - vb))
            out.append(b)
        elif va >= 0:
            out.append(a + (b - a) * va / (va - vb))
    return np.asarray(out)


def _band(d, lo, hi, bounds):
    """Plan region inside the box bounds where lo <= d0 + dx x + dy y <= hi."""
    x0, y0, x1, y1 = bounds
    P = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
    P = _halfplane(P, np.array([d[0] - lo, d[1], d[2]]))
    if len(P) >= 3:
        P = _halfplane(P, np.array([hi - d[0], -d[1], -d[2]]))
    if len(P) < 3:
        return Polygon()
    p = Polygon(P)
    return p if p.is_valid else p.buffer(0)


def _simple(geom):
    """The polygons of geom without holes: a polygon with a hole is split along x through the hole."""
    from shapely.ops import split
    out = []
    for p in _parts(geom):
        if not p.interiors:
            out.append(p)
            continue
        x = p.interiors[0].centroid.x
        y0, y1 = p.bounds[1] - 1.0, p.bounds[3] + 1.0
        out += _simple(unary_union(list(split(p, LineString([(x, y0), (x, y1)])).geoms)))
    return out


_THICK = {}
PINCH = 0.05                  # [mm] notch where two moved parts would touch in a point


def thick_plan(wb):
    """Where the facets V and VI of the cut module are thickened to t_VII, in plan
    (cached per module): {face key: (side s, polygons)}, the key the rounded
    corners of a face of cut_module_mesh, s = +1 for an upper face that moves
    up, -1 for a lower face that moves down, by dz = h (w/b) (1 - sin g) / |n_z|
    vertically, so that the normal thickness grows from t_V = t_VI = h sin g w/b
    to t_VII = h w/b.

    A face of V or VI counts where it bounds the plate of thickness h, a
    parallel face of the plate lying h below (upper face) or above (lower face).
    It moves there unless the pad would meet a neighbour of the façade (every
    module of the lattice i S_x, j S_y, i + j even, within two spacings) or the
    module itself: the plan region where a face of one of them lies between the
    face and its moved place, contact included, is left out.  Upper faces go
    first; a lower face moves only where the plate above it did not.  The laps,
    where the facet VI of the neighbour passes through the slit, touch on both
    sides and keep t_VI.  Where two moved parts would touch in a single point
    of the plan (the V of the two halves at the centre when e_x = 0), a notch of
    PINCH leaves them apart, so that the solid stays manifold."""
    key = tuple(round(float(getattr(wb, k)), 9) for k in ("a", "b", "c", "gamma", "e_x", "e_y", "h"))
    if key in _THICK:
        return _THICK[key]
    from shapely.strtree import STRtree
    f = fc.closed_forms(wb)
    X, F = cut_module_mesh(wb, thick=False)
    nz_v = np.sin(wb.gamma) * f["w"] / wb.b
    dz = wb.h * (f["w"] / wb.b) * (1.0 - np.sin(wb.gamma)) / nz_v
    faces = []                                    # (key, polygon, plane) of every face over the plan
    for face in F:
        Q = X[list(face)]
        n = _newell(Q)
        if np.linalg.norm(n) < 1e-12 or abs(n[2]) < 1e-9 * np.linalg.norm(n):
            continue
        poly = Polygon(Q[:, :2])
        poly = poly if poly.is_valid else poly.buffer(0)
        faces.append((_face_key(Q), poly, _plane(Q), abs(n[2]) / np.linalg.norm(n)))
    others = []                                   # the faces of the neighbours, and of the module itself
    for i in range(-3, 4):
        for j in range(-2, 3):
            if (i + j) % 2:
                continue
            t = np.array([i * f["S_x"], j * f["S_y"]])
            for k, poly, c, _ in faces:
                cc = np.array([c[0] - c[1] * t[0] - c[2] * t[1], c[1], c[2]])
                others.append(((i, j, k), Polygon(np.asarray(poly.exterior.coords) + t) if (i, j) != (0, 0) else poly, cc))
    tree = STRtree([o[1] for o in others])
    plans, up = {}, []
    for side in (1, -1):
        for k, poly, c, nz in faces:
            if abs(nz - nz_v) > 1e-6:
                continue
            plate = [p for k2, p, c2, _ in faces
                     if np.abs(c2[1:] - c[1:]).max() < 1e-9 and abs(c2[0] - (c[0] - side * wb.h)) < 1e-6]
            region = poly.intersection(unary_union(plate)) if plate else Polygon()
            if side < 0 and up:
                region = region.difference(unary_union(up))
            if region.area < 1.0:
                continue
            blocked = []
            for m in tree.query(region):
                (i, j, k2), p2, c2 = others[m]
                if (i, j, k2) == (0, 0, k):
                    continue
                common = unary_union(_parts(region.intersection(p2)))
                if common.is_empty or common.area < 1e-6:
                    continue
                d = c2 - c                                    # height of the other face above this one
                lo, hi = (-1e-6, dz - 1e-6) if side > 0 else (-dz + 1e-6, 1e-6)
                band = _band(d, lo, hi, common.bounds) if np.abs(d[1:]).max() > 1e-12 else (
                    common if lo <= d[0] <= hi else Polygon())
                hit = unary_union(_parts(common.intersection(band))) if not band.is_empty else Polygon()
                if not hit.is_empty and hit.area > 1e-6:
                    blocked.append(hit)
            free = region.difference(unary_union(blocked).buffer(1e-4, join_style=2)) if blocked else region
            parts = [p for p in _simple(free) if p.area > 1.0]
            if parts:
                plans[k] = (side, parts)
                if side > 0:
                    up += parts
    for side in (1, -1):                          # moved parts that touch in a point only: a notch
        mine = [k for k, (s_, _) in plans.items() if s_ == side]
        groups = _parts(unary_union([p for k in mine for p in plans[k][1]]))
        pinch = [g1.intersection(g2) for a_, g1 in enumerate(groups) for g2 in groups[a_ + 1:]
                 if g1.distance(g2) < 1e-9]
        if pinch:
            notch = unary_union([q.buffer(PINCH, cap_style=3) for q in pinch])
            for k in mine:
                kept = [q for q in _simple(unary_union(plans[k][1]).difference(notch)) if q.area > 1.0]
                if kept:
                    plans[k] = (side, kept)
                else:
                    del plans[k]
    _THICK.clear() if len(_THICK) > 32 else None
    _THICK[key] = (plans, dz)
    return _THICK[key]


def thick_volume(wb):
    """Volume [mm^3] that the thickening adds to the cut module E, zero while the
    option is off: the moved parts are vertical prisms of height dz."""
    if not fc.facade_thick(wb):
        return 0.0
    plans, dz = thick_plan(wb)
    return dz * sum(p.area for _, parts in plans.values() for p in parts)


def _face_key(Q):
    return tuple(sorted(tuple(np.round(p, 6)) for p in Q))


def thicken(wb, X, F):
    """The mesh (X, F) of the cut module or of a cut piece with the facets V and
    VI thickened by thick_plan: each face that moves splits into the part that
    stays and the part that moves by s dz, joined by vertical walls along the
    boundary of the moved part.  Where two moved parts share a stretch of
    boundary (V and VI along the ridge, two quarters along y = 0) there is no
    wall: the walls are kept where an odd number of boundary edges cover a line."""
    plans, dz = thick_plan(wb)
    X = np.asarray(X, float)
    polys, edges = [], {}
    for face in F:
        Q = X[list(face)]
        key = _face_key(Q)
        if key not in plans:
            polys.append(Q)
            continue
        side, parts = plans[key]
        c = _plane(Q)
        ccw = Polygon(Q[:, :2]).exterior.is_ccw
        lift = lambda P, h: np.column_stack([P, c[0] + P @ c[1:] + h])
        poly = Polygon(Q[:, :2])
        poly = poly if poly.is_valid else poly.buffer(0)
        rest = poly.difference(unary_union(parts).buffer(1e-6, join_style=2))
        for p in _simple(rest):
            if p.area > 1e-6:
                P = np.asarray(p.exterior.coords)[:-1]
                polys.append(lift(P if p.exterior.is_ccw == ccw else P[::-1], 0.0))
        for p in parts:
            P = np.asarray(p.exterior.coords)[:-1]
            polys.append(lift(P if p.exterior.is_ccw == ccw else P[::-1], side * dz))
            B = lift(P, 0.0)
            for a in range(len(P)):
                A_, C_ = B[a], B[(a + 1) % len(P)]
                u = C_ - A_
                if np.linalg.norm(u) < 1e-9:
                    continue
                u = u / np.linalg.norm(u)
                u = u if (u[np.argmax(np.abs(u) > 1e-9)] > 0) else -u            # one direction per line
                o = A_ - (A_ @ u) * u
                line = (tuple(np.round(u, 6)), tuple(np.round(o, 4)), side)
                edges.setdefault(line, (u, o, side, []))[3].append(tuple(sorted((A_ @ u, C_ @ u))))
    up = np.array([0.0, 0.0, dz])
    for u, o, side, spans in edges.values():
        ts = sorted({t for s_ in spans for t in s_})
        for t0, t1 in zip(ts[:-1], ts[1:]):
            if t1 - t0 < 1e-7:
                continue
            m = 0.5 * (t0 + t1)
            if sum(1 for a_, b_ in spans if a_ - 1e-9 <= m <= b_ + 1e-9) % 2:
                A_, C_ = o + t0 * u, o + t1 * u
                polys.append(np.array([A_, C_, C_ + side * up, A_ + side * up]))
    nodes, faces = [], []
    for P in polys:
        faces.append(list(range(len(nodes), len(nodes) + len(P))))
        nodes += list(P)
    return np.asarray(nodes), faces


def bolt_dims(wb):
    """Dimensions of the countersunk screw (ISO 10642) in its own frame, axis z
    through facet VII from its lower face (s = 0) to its upper face (s = t):
    shank radius r from s0 = t - l (l the ISO length of fixing()) up to the
    countersink at s1 = t - (R - r), head radius R in a 90 degree cone flush with
    the upper face, hexagonal nut of R (across corners) from n0 = -t_m - h_head
    to n1 = -t_m, under the bracket.  r_h is the radius of the clearance hole
    (fc.hole_diameter), the hole of the plate is that bore and the 90 degree
    countersink of the head, which meets the bore at s_h = t - (R - r_h)."""
    F = fc.fixing(wb)
    t = fc.bolt_ur(wb)["t"]
    r, R = wb.d_b / 2, wb.d_head / 2
    r_h = min(fc.hole_diameter(wb.d_b) / 2, R)
    l = F["l_iso"] or F["l_min"]
    return dict(r=r, R=R, t=t, s0=t - l, s1=t - (R - r), n0=-F["t_m"] - wb.h_head, n1=-F["t_m"],
                r_h=r_h, s_h=t - (R - r_h))


def bolt_mesh(wb, n_seg=18):
    """Countersunk screw of bolt_dims as a mesh: the shank a prism of n_seg
    sides, the head a cone, the nut a hexagonal prism."""
    D = bolt_dims(wb)
    r, R, t = D["r"], D["R"], D["t"]

    def prism(rad, z0, z1, n):
        a = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
        ring = np.column_stack([rad * np.cos(a), rad * np.sin(a)])
        X = np.vstack([np.column_stack([ring, np.full(n, z0)]), np.column_stack([ring, np.full(n, z1)])])
        F_ = [list(range(n))[::-1], list(range(n, 2 * n))]
        F_ += [[k, (k + 1) % n, n + (k + 1) % n, n + k] for k in range(n)]
        return X, F_

    def cone(r0, r1, z0, z1, n):
        a = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
        X = np.vstack([np.column_stack([r0 * np.cos(a), r0 * np.sin(a), np.full(n, z0)]),
                       np.column_stack([r1 * np.cos(a), r1 * np.sin(a), np.full(n, z1)])])
        F_ = [list(range(n))[::-1], list(range(n, 2 * n))] + [[k, (k + 1) % n, n + (k + 1) % n, n + k] for k in range(n)]
        return X, F_

    parts = [prism(r, D["s0"], D["s1"], n_seg), cone(r, R, D["s1"], t, n_seg), prism(R, D["n0"], D["n1"], 6)]
    X, F = [], []
    for Xp, Fp in parts:
        F += [[i + len(X) for i in f] for f in Fp]
        X += list(Xp)
    return np.asarray(X), F


def prism_x(P, x0, x1):
    """Closed prism of the profile P (k x 2, in the plane yz) between x0 and x1."""
    P = np.asarray(P, float)
    k = len(P)
    X = np.vstack([np.column_stack([np.full(k, x0), P]), np.column_stack([np.full(k, x1), P])])
    F = [list(range(k))[::-1], list(range(k, 2 * k))] + [[i, (i + 1) % k, k + (i + 1) % k, k + i] for i in range(k)]
    return X, F


def merge(*meshes):
    """One mesh (X, F) of several meshes."""
    X, F, n = [], [], 0
    for Xi, Fi in meshes:
        X.append(np.asarray(Xi, float))
        F += [[v + n for v in f] for f in Fi]
        n += len(Xi)
    return np.vstack(X), F


def fixing_meshes(wb, bar_length):
    """Meshes of the fixing in the frame of a piece, at the end x > 0: the first
    bracket, the second bracket (its countersunk screw to the bar flush in the web), and the head
    and nut of the bolts between the brackets, for both sides (key ..._2) and for one
    side (..._p, ..._m); and the bar of the given length from x = 0."""
    F = fc.fixing(wb)
    x0, x1 = F["x_s"] - F["w_m"] / 2, F["x_s"] + F["w_m"] / 2
    r0, r1 = F["x_s"] - F["r_c"], F["x_s"] + F["r_c"]
    out = {"bar": prism_x(fc.bar_profile(wb, 0.0), 0.0, bar_length)}
    for tag, sides in (("2", (1, -1)), ("p", (1,)), ("m", (-1,))):
        out["bracket_" + tag] = prism_x(fc.bracket_profile(wb, sides), x0, x1)
        out["second_" + tag] = prism_x(fc.second_bracket_profile(wb, sides), x0, x1)   # bar screw flush in the web
        out["bolts_" + tag] = merge(*[prism_x(Q, r0, r1) for s_ in sides for Q in fc.bracket_bolt_boxes(wb, s_)])
    return out


def facade_fixings(wb, pieces):
    """Fixing of the façade at every end of a piece: the first bracket with the
    screws of that end (kind 'bracket', moves with the piece), the second bracket
    bolted on the bar before the piece arrives ('second') and the bolts between the
    brackets, set once the piece is in place ('bolts'); both sides when the piece
    holds both quarters of that end.  Dicts (n, kind, mesh, b, sides): n the order of
    the piece, the mesh of fixing_meshes placed by the translation b."""
    F = fc.fixing(wb)
    out = []
    for q in pieces:
        quarters = wb.CATALOGUE_QUARTERS[q["type"]]
        for sx in (1, -1):
            sides = tuple(sy for sy in (1, -1) if (sx, sy) in quarters)
            if not sides:
                continue
            b = q["b"] + np.array([0.0 if sx > 0 else -2 * F["x_s"], 0.0, 0.0])
            tag = "2" if len(sides) == 2 else ("p" if sides[0] > 0 else "m")
            for kind in ("bracket", "second", "bolts"):
                out.append(dict(n=q["n"], kind=kind, mesh=f"{kind}_{tag}", b=b, site=(q["i"], q["j"]), sx=sx, sides=sides))
    return out


def facade_bars(wb, n_x, n_y):
    """Horizontal bars of the façade: one at every row y = l S_y, l = 0 .. 2 n_y,
    over the width of the façade, x = 0 to 2 n_x S_x."""
    f = fc.closed_forms(wb)
    L = 2 * n_x * f["S_x"]
    return [dict(y=l * f["S_y"], b=np.array([0.0, l * f["S_y"], 0.0])) for l in range(2 * int(n_y) + 1)], L


facade_rails = facade_bars          # former name (hook design)


# ── the façade: modules on the lattice in the order of assembly ──────────────

#: parameters of the page: (name, label, min, max, step), gamma in degrees
PARAMS = [
    ("a", "a [mm]", 60.0, 300.0, 1.0),
    ("b", "b [mm]", 150.0, 600.0, 1.0),
    ("gamma", "γ [°]", 15.0, 60.0, 0.1),
    ("e_x", "e_x [mm]", 0.0, 80.0, 1.0),
    ("e_y", "e_y [mm]", 0.0, 60.0, 1.0),
    ("h", "h [mm]", 5.0, 30.0, 0.5),
    ("e_b", "e_b [mm]", 5.0, 120.0, 0.5),
    ("d1", "d_1 [mm]", -60.0, 120.0, 0.5),
    ("d2", "d_2 [mm]", -60.0, 120.0, 0.5),
    ("d_b", "d_b [mm]", 4.0, 24.0, 0.5),
    ("t_m", "t_m [mm]", 1.0, 8.0, 0.5),
    ("w_m", "w_m [mm]", 10.0, 80.0, 1.0),
    ("g", "g [mm]", 0.5, 5.0, 0.5),
    ("d_c", "d_c [mm]", 4.0, 12.0, 1.0),
    ("b_r", "b_r [mm]", 20.0, 100.0, 1.0),
    ("h_r", "h_r [mm]", 20.0, 100.0, 1.0),
    ("n_x", "n_x units", 1, 5, 1),
    ("n_y", "n_y units", 1, 4, 1),
]
#: headings of the slider groups, before the named slider
GROUPS = {"a": "module", "e_b": "countersunk screw on the half of facet VII from node V (as TMSEB)",
          "t_m": "first bracket, second bracket and bar", "n_x": "façade"}
DEFAULTS = dict(n_x=2, n_y=2)
TYPE_NAMES = {"E": "module", "V_r": "half V^⊣", "V_l": "half V^⊢", "H_u": "half H^⊤", "H_l": "half H^⊥",
              "Q_ur": "quarter Q^⌝", "Q_ul": "quarter Q^⌜", "Q_ll": "quarter Q^⌞", "Q_lr": "quarter Q^⌟"}


def start_values(name="WB_FASSADE"):
    """Start values of the page sliders from a design point (gamma in degrees)."""
    wb = fc.design(name)
    v = {k: float(getattr(wb, k)) for k in ("a", "b", "e_x", "e_y", "h", "d_b")}
    v["gamma"] = float(np.degrees(wb.gamma))
    v.update(fc.FACADE_BOLT)                     # the screw is placed from node V, not from the TMSEB corner
    v.update(fc.FIXING_DEFAULTS)
    v.update(DEFAULTS)
    v["thick"] = 0.0                             # facets V and VI as thick as VII where free: off
    return v


def build(values, name="WB_FASSADE", fixing=False, check=True):
    """Flat module of the design point with the page values (gamma in degrees),
    an error unless the slit, the bolt on the half of facet VII and, with
    fixing, the brackets are valid; check=False leaves the bolt and the
    brackets unchecked (the slit is checked by the package)."""
    ov = {k: float(values[k]) for k in ("a", "b", "e_x", "e_y", "h", "e_b", "d_b")}
    ov["gamma"] = float(np.radians(values["gamma"]))
    ov["c"] = fc.c_flat(ov["a"], ov["gamma"])
    ov.update(d_head=None, h_head=None)          # 2 d_b and 0.6 d_b, as for the TMSEB
    wb = fc.design(name, **ov)
    fc.set_facade_bolt(wb, values["e_b"], values.get("d1", 0.0), values.get("d2", 0.0), values.get("vertical"))
    fc.set_facade_thick(wb, float(values.get("thick", 0.0)) > 0.5)
    fc.set_fixing(wb, **{k: values.get(k) for k in fc.FIXING_DEFAULTS})
    if check:
        fc.fixing_check(wb) if fixing else fc.bolt_check(wb)
    return wb


def facade_pieces(wb, n_x, n_y):
    """Pieces of the façade of n_x x n_y units in the order of assembly, column
    after column: dicts (n, i, j, type, b), the piece at the site (i, j) placed
    by the translation b = [i S_x, j S_y, 0] (the module is invariant under S_z)."""
    from .assembly_instructions import lattice_pieces
    f = fc.closed_forms(wb)
    P = sorted(lattice_pieces(int(n_x), int(n_y)), key=lambda q: (q["i"], q["j"]))
    return [dict(n=n, i=q["i"], j=q["j"], type=q["type_global"],
                 b=np.array([q["i"] * f["S_x"], q["j"] * f["S_y"], 0.0])) for n, q in enumerate(P, start=1)]


def facade_bolts(wb, pieces):
    """Bolts of the façade: one on the half of facet VII of every quarter of every
    piece, inside that facet only, installed with the piece and moving with it.
    Dicts (n, site, quarter, c, axis, A): n the order of the piece, the frame
    A = [e_x, n x e_x, n]."""
    B = fc.bolt_ur(wb)
    out = []
    for q in pieces:
        for sx, sy in wb.CATALOGUE_QUARTERS[q["type"]]:
            S = np.diag([sx, sy, 1.0])
            n = S @ B["n"]
            e1 = np.array([1.0, 0.0, 0.0])
            A = np.column_stack([e1, np.cross(n, e1), n])
            out.append(dict(n=q["n"], site=(q["i"], q["j"]), quarter=(sx, sy),
                            c=q["b"] + S @ B["c"], axis=n, A=A))
    return out


def scene_data(wb, n_x=2, n_y=2, values=None, fixing=False, both=True):
    """JSON-ready scene: the cut pieces, their corner pieces and the bolt once,
    the placed instances in the order of assembly, the bolts with the step at
    which both of their pieces are placed, the global dimensions and a note;
    the brackets and the bars only with fixing.  both: every piece twice, as
    cut ("cut_") and with the facets V and VI thickened ("thick_", thick_plan),
    so that the page switches between them without a server, and "thick" the
    option of wb to start with; otherwise "cut_" is the piece as the option of
    wb has it."""
    f = fc.closed_forms(wb)
    pieces = facade_pieces(wb, n_x, n_y)
    bolts = facade_bolts(wb, pieces)
    S = Scene()
    for t in sorted({q["type"] for q in pieces}):
        S.mesh("cut_" + t, *cut_module_mesh(wb, part=t, thick=False if both else None))
        if both:
            S.mesh("thick_" + t, *cut_module_mesh(wb, part=t, thick=True))
        S.mesh("pieces_" + t, *cut_module_mesh(wb, pieces=True, part=t))
    S.mesh("bolt", *bolt_mesh(wb))
    fixings, (rails, L_rail) = (facade_fixings(wb, pieces), facade_bars(wb, n_x, n_y)) if fixing else ([], ([], 0.0))
    for k, m in (fixing_meshes(wb, L_rail).items() if fixing else ()):
        S.mesh(k, *m)
    mat = lambda A, b: (lambda M: (M.__setitem__((slice(0, 3), slice(0, 3)), A), M.__setitem__((slice(0, 3), 3), b), M)[2])(np.eye(4))
    mods = [{"n": q["n"], "i": q["i"], "j": q["j"], "type": q["type"], "name": TYPE_NAMES[q["type"]],
             "mesh": "cut_" + q["type"], "pmesh": "pieces_" + q["type"],
             "M": mat(np.eye(3), q["b"]).T.ravel().round(9).tolist()} for q in pieces]
    if both:
        for m in mods:
            m["tmesh"] = "thick_" + m["type"]
    bl = [{"n": int(o["n"]), "M": mat(o["A"], o["c"]).T.ravel().round(9).tolist()} for o in bolts]
    fx = [{"n": 0 if o["kind"] == "second" else int(o["n"]), "mesh": o["mesh"], "kind": o["kind"],
           "M": mat(np.eye(3), o["b"]).T.ravel().round(9).tolist()} for o in fixings]     # second brackets wait on the bars
    rl = [{"mesh": "bar", "M": mat(np.eye(3), r["b"]).T.ravel().round(9).tolist()} for r in rails]
    W, H, D = fc.facade_size(wb, n_x, n_y)
    B = fc.bolt_ur(wb)
    count = {}
    for q in pieces:
        k = q["type"][0]
        count[k] = count.get(k, 0) + 1
    n_quarters = sum(len(wb.CATALOGUE_QUARTERS[q["type"]]) for q in pieces)
    V = fc.removed_volume(wb, step=2.0)
    V = (V[1] - V[0]) * n_quarters / 4.0                  # every quarter holds a quarter of the cut module
    plans, dz = thick_plan(wb)
    dV = dz * sum(p.area for _, parts in plans.values() for p in parts) * n_quarters / 4.0
    t_V, t_VII = wb.h * np.sin(wb.gamma) * f["w"] / wb.b, wb.h * f["w"] / wb.b
    info = (f"façade L_x x L_y x L_z = {W:.0f} x {H:.0f} x {D:.0f} mm (2 n_x S_x, 2 n_y S_y, z + 2h)\n"
            f"{len(pieces)} pieces: {count.get('E', 0)} modules, {count.get('V', 0) + count.get('H', 0)} halves, "
            f"{count.get('Q', 0)} quarters, {len(bolts)} bolts, each inside the half of facet VII of its piece\n"
            f"concrete {V / 1e6:.1f} L, {V * 2400e-9:.0f} kg at 2400 kg/m3; with V and VI as thick as VII where free "
            f"(t_V = t_VI {t_V:.2f} -> t_VII {t_VII:.2f} mm) {(V + dV) / 1e6:.1f} L, {(V + dV) * 2400e-9:.0f} kg\n"
            f"c = a/(1 + sin γ) = {wb.c:.1f}, S_x = {f['S_x']:.1f}, S_y = {f['S_y']:.1f}, y_P = {f['y_P']:.1f} mm, "
            f"ψ = {np.degrees(fc.separation_fan(wb)):.1f}°, e_r = {f['e_r']:.2f} mm\n"
            f"bolt e_b = {B['e_b']:.1f}, d_1 = {B['d1']:.1f}, d_2 = {B['d2']:.1f}, d_b = {wb.d_b:.1f}, "
            f"d_head = {wb.d_head:.1f}, h_head = {wb.h_head:.1f} mm, clearance {min(fc.bolt_clearance(wb)):.1f} mm")
    if fixing:
        Fx = fc.fixing(wb)
        info += (
            f"\ncountersunk screws ISO 10642 M{wb.d_b:g} x {Fx['l_iso'] or Fx['l_min']:.0f} (l >= {Fx['l_min']:.1f} mm)\n"
            f"{sum(o['kind'] == 'bracket' for o in fixings)} first brackets with the screws, "
            f"{sum(o['kind'] == 'second' for o in fixings)} second brackets (U) bolted on {len(rails)} bars of {L_rail:.0f} mm "
            f"at y = l S_y, t_m = {Fx['t_m']:g}, w_m = {Fx['w_m']:g}, g = {Fx['g']:g} mm, bracket bolts "
            f"M{Fx['d_c']:g} x {Fx['l_c']}, bar {Fx['b_r']:g} x {Fx['h_r']:g} mm\n"
            f"fixing from z = {Fx['z_0']:.1f} mm, the bars behind the façade on the substructure\n"
            "second brackets bolted on the bars first, each piece slides in along -e_x with its screws and first "
            "brackets, column after column, then the brackets are bolted together")
    return {"meshes": {k: v for k, v in S.meshes.items() if v is not None}, "mods": mods, "bolts": bl, "fix": fx, "rails": rl,
            "L": 1.25 * f["S_x"], "S": [f["S_x"], f["S_y"]], "size": [W, H, D], "info": info,
            "values": values or {}, "thick": fc.facade_thick(wb)}


def _volume(wb, X, F, step=2.0):
    """Volume of a closed mesh by the column model (the catalogue windings are
    not consistent, so no divergence sum)."""
    f = fc.closed_forms(wb)
    pts, dA = fc.plan_grid(-f["S_x"], f["S_x"], -f["S_y"], f["S_y"], step)
    return float(fc.interval_length(fc.Columns(wb, mesh=(X, F)).crossings(pts)).sum() * dA)


# ── the page ──────────────────────────────────────────────────────────────────

_PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>%(title)s</title>
<style>
 %(fixcss)s
 body{margin:0;font:12px system-ui,sans-serif;color:#222;background:#fff;display:flex;height:100vh}
 #panel{width:270px;padding:8px 10px;overflow:auto;border-right:1px solid #ddd;box-sizing:border-box}
 h3{font-size:13px;margin:4px 0 6px} h4{font-size:12px;margin:10px 0 4px}
 .row{margin:3px 0;display:flex;align-items:center;gap:6px} .row label{width:62px}
 .row input[type=range]{flex:1;min-width:0} .row .v{width:44px;text-align:right;font-variant-numeric:tabular-nums}
 button{font-size:11px;margin:1px} #info{margin-top:8px;color:#444;white-space:pre-wrap;font-size:11px}
 #err{color:#b00;white-space:pre-wrap;font-size:11px} #hint{color:#777;font-size:11px;margin-top:6px}
 #step{font-size:11px;color:#333;margin:2px 0} canvas{flex:1;display:block;min-width:0}
 .off{opacity:.45;pointer-events:none}
</style></head><body>
<div id="panel"><h3>%(title)s</h3>
<h4>assembly</h4>
<div class="row"><input id="asm" type="range" min="0" max="1" step="0.01" value="1"><span class="v" id="asmv"></span></div>
<div class="row"><button id="play">play</button><button id="first">start</button><button id="last">end</button>
 speed <input id="speed" type="range" min="0.2" max="4" step="0.1" value="1"></div>
<div id="step"></div>
<div class="row"><input type="checkbox" id="pieces"><label for="pieces" style="width:auto">corner pieces removed by the cut</label></div>
<div class="row"><input type="checkbox" id="bolts" checked><label for="bolts" style="width:auto">bolts inside the halves of facet VII</label></div>
<div class="row"><input type="checkbox" id="thick"><label for="thick" style="width:auto">facets V and VI as thick as VII where free</label></div>
<div class="row fixrow"><input type="checkbox" id="fixing" checked><label for="fixing" style="width:auto">first and second brackets, bolts</label></div>
<div class="row fixrow"><input type="checkbox" id="rails" checked><label for="rails" style="width:auto">horizontal bars</label></div>
<div class="row"><input type="checkbox" id="edges" checked><label for="edges" style="width:auto">edges</label></div>
<div class="row">opacity <input id="op" type="range" min="0.15" max="1" step="0.05" value="1"></div>
<div id="params"><h4>module and façade</h4><div id="sliders"></div><div id="pnote" style="color:#777;font-size:11px"></div></div>
<h4>view</h4>
<div class="row"><button data-v="front">front</button><button data-v="iso">iso</button><button data-v="top">top</button>
 <button data-v="side">side</button><button data-v="back">back</button></div>
<div id="hint">drag: orbit &middot; wheel: zoom &middot; shift + drag: pan</div><div id="err"></div><div id="info"></div></div>
<canvas id="cv"></canvas>
<script>%(three)s</script>
<script>
let S = %(data)s;
const PARAMS = %(params)s, GROUPS = %(groups)s, LIVE = %(live)s, KEY = %(key)s;
const f32 = b => new Float32Array(Uint8Array.from(atob(b), c => c.charCodeAt(0)).buffer);
const u32 = b => new Uint32Array(Uint8Array.from(atob(b), c => c.charCodeAt(0)).buffer);
const cv = document.getElementById('cv');
const renderer = new THREE.WebGLRenderer({canvas: cv, antialias: true});
renderer.setPixelRatio(window.devicePixelRatio || 1);
const scene = new THREE.Scene(); scene.background = new THREE.Color(0xffffff);
const camera = new THREE.PerspectiveCamera(30, 1, 1, 1e6);
scene.add(new THREE.HemisphereLight(0xffffff, 0xb4b4b4, 1.0));
const head = new THREE.DirectionalLight(0xffffff, 0.6); scene.add(head); scene.add(head.target);
const COL = [0xe3dfd8, 0xcfe3c4], MOVING = 0xf0a050, PIECE = 0xd62728;
const mat = c => new THREE.MeshLambertMaterial({color: c, flatShading: true, side: THREE.DoubleSide,
  polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1});
const mats = [mat(COL[0]), mat(COL[1])], mMoving = mat(MOVING);
const mPiece = new THREE.MeshLambertMaterial({color: PIECE, flatShading: true, side: THREE.DoubleSide, transparent: true, opacity: 0.35, depthWrite: false});
const lmat = new THREE.LineBasicMaterial({color: 0x555555});
const mBolt = new THREE.MeshLambertMaterial({color: 0x3a3a3a, flatShading: true});
const mFix = new THREE.MeshLambertMaterial({color: 0x7d8fa8, flatShading: true, side: THREE.DoubleSide});
const mAgr = new THREE.MeshLambertMaterial({color: 0x4f6d96, flatShading: true, side: THREE.DoubleSide});
const mRail = new THREE.MeshLambertMaterial({color: 0x5a5f66, flatShading: true, side: THREE.DoubleSide});
let root = null, items = [], bolts = [], fixes = [], rails = [], box = new THREE.Box3(), ctr = new THREE.Vector3(), R0 = 1;
const view = {az: 0, el: 12, r: 1, t: new THREE.Vector3()};
function geometry(m) { const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(f32(m.p), 3)); g.setIndex(new THREE.BufferAttribute(u32(m.i), 1));
  g.computeVertexNormals(); return g; }
function build(keepView) {
  const rel = {r: view.r / R0, t: view.t.clone().sub(ctr).divideScalar(R0)};
  if (root) { scene.remove(root); root.traverse(o => { if (o.geometry) o.geometry.dispose(); }); }
  root = new THREE.Group(); scene.add(root); items = [];
  const G = {}, E = {};
  for (const [k, m] of Object.entries(S.meshes)) { G[k] = geometry(m); if (k.startsWith('cut_') || k.startsWith('thick_')) E[k] = new THREE.EdgesGeometry(G[k], 25); }
  box = new THREE.Box3();
  const thick = document.getElementById('thick').checked;
  for (const m of S.mods) {
    const M = new THREE.Matrix4().fromArray(m.M), base = mats[m.i %% 2], key = thick && G[m.tmesh] ? m.tmesh : m.mesh;
    const mesh = new THREE.Mesh(G[key], base), line = new THREE.LineSegments(E[key], lmat);
    const piece = G[m.pmesh] ? new THREE.Mesh(G[m.pmesh], mPiece) : null;
    for (const o of [mesh, line, piece]) if (o) { o.matrixAutoUpdate = false; o.matrix.copy(M); root.add(o); }
    G[key].computeBoundingBox(); box.union(G[key].boundingBox.clone().applyMatrix4(M));
    items.push({m, M, mesh, line, piece, base});
  }
  bolts = [];
  for (const b of (S.bolts || [])) { const o = new THREE.Mesh(G.bolt, mBolt); o.matrixAutoUpdate = false;
    const M = new THREE.Matrix4().fromArray(b.M); o.matrix.copy(M); root.add(o); bolts.push({b, o, M}); }
  fixes = [];
  for (const b of (S.fix || [])) { const o = new THREE.Mesh(G[b.mesh], b.kind === 'second' ? mAgr : (b.kind === 'bolts' ? mBolt : mFix));
    o.matrixAutoUpdate = false; const M = new THREE.Matrix4().fromArray(b.M); o.matrix.copy(M); root.add(o); fixes.push({b, o, M}); }
  rails = [];
  for (const r of (S.rails || [])) { const o = new THREE.Mesh(G[r.mesh], mRail); o.matrixAutoUpdate = false;
    o.matrix.fromArray(r.M); root.add(o); rails.push(o); }
  ctr = box.getCenter(new THREE.Vector3()); R0 = box.getSize(new THREE.Vector3()).length() * 2.0;
  const asm = document.getElementById('asm'); const f = parseFloat(asm.value) / Math.max(parseFloat(asm.max), 1);
  asm.max = S.mods.length; asm.value = keepView ? (f * S.mods.length).toFixed(2) : S.mods.length;
  if (keepView) { view.r = rel.r * R0; view.t.copy(ctr).addScaledVector(rel.t, R0); } else { view.t.copy(ctr); view.r = R0; }
  document.getElementById('info').textContent = S.info; setAssembly(); place(); draw();
}
function setAssembly() {
  const s = parseFloat(document.getElementById('asm').value), show = document.getElementById('pieces').checked;
  const edges = document.getElementById('edges').checked; let cur = null;
  for (const it of items) { const n = it.m.n; let vis = s > n - 1 + 1e-9, dx = 0, moving = false;
    if (vis && s < n) { dx = (n - s) * S.L; moving = true; cur = it.m; }
    const M = it.M.clone().premultiply(new THREE.Matrix4().makeTranslation(dx, 0, 0));
    for (const o of [it.mesh, it.line, it.piece]) if (o) { o.matrix.copy(M); }
    it.mesh.visible = vis; it.line.visible = vis && edges; if (it.piece) it.piece.visible = vis && show;
    it.mesh.material = moving ? mMoving : it.base; }
  const showB = document.getElementById('bolts').checked;
  for (const B of bolts) { const n = B.b.n, vis = s > n - 1 + 1e-9, dx = vis && s < n ? (n - s) * S.L : 0;
    B.o.matrix.copy(B.M).premultiply(new THREE.Matrix4().makeTranslation(dx, 0, 0)); B.o.visible = showB && vis; }
  const showF = document.getElementById('fixing').checked, showR = document.getElementById('rails').checked;
  for (const B of fixes) { const n = B.b.n, vis = s > n - 1 + 1e-9, dx = vis && s < n ? (n - s) * S.L : 0;
    B.o.matrix.copy(B.M).premultiply(new THREE.Matrix4().makeTranslation(dx, 0, 0)); B.o.visible = showF && vis; }
  for (const o of rails) o.visible = showR;
  const N = S.mods.length, k = Math.min(N, Math.max(1, Math.ceil(s)));
  document.getElementById('asmv').textContent = s.toFixed(1) + ' / ' + N;
  const m = S.mods[k - 1];
  document.getElementById('step').textContent = s <= 0 ? 'no module placed' : (cur ?
    `piece ${cur.n} of ${N}, ${cur.name}, enters along -e_x (site ${cur.i}, ${cur.j})` :
    `${Math.floor(s)} of ${N} pieces placed with ${bolts.filter(B => s >= B.b.n - 1e-9).length} of ${bolts.length} bolts`);
  draw(); }
function place() { const a = THREE.MathUtils.degToRad(view.az), e = THREE.MathUtils.degToRad(view.el);
  camera.position.set(view.t.x + view.r * Math.cos(e) * Math.sin(a), view.t.y + view.r * Math.sin(e),
                      view.t.z + view.r * Math.cos(e) * Math.cos(a));
  camera.up.set(0, 1, 0); camera.lookAt(view.t); camera.near = view.r / 100; camera.far = view.r * 20;
  camera.updateProjectionMatrix(); head.position.copy(camera.position); head.target.position.copy(view.t); }
function resize() { const w = cv.clientWidth, h = cv.clientHeight; renderer.setSize(w, h, false); camera.aspect = w / Math.max(h, 1); place(); }
function draw() { renderer.render(scene, camera); }
window.addEventListener('resize', () => { resize(); draw(); });
let drag = null;
cv.onpointerdown = e => { drag = {x: e.clientX, y: e.clientY, pan: e.shiftKey || e.button === 2}; cv.setPointerCapture(e.pointerId); };
cv.onpointerup = () => { drag = null; keep(); }; cv.oncontextmenu = e => e.preventDefault();
cv.onpointermove = e => { if (!drag) return; const dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag.x = e.clientX; drag.y = e.clientY;
  if (drag.pan) { const k = view.r * 0.0016; const rt = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 0);
    const up = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 1); view.t.addScaledVector(rt, -dx * k).addScaledVector(up, dy * k); }
  else { view.az -= dx * 0.4; view.el = Math.max(-89.9, Math.min(89.9, view.el + dy * 0.4)); }
  place(); draw(); };
cv.onwheel = e => { e.preventDefault(); view.r *= Math.pow(1.0015, e.deltaY); place(); draw(); keep(); };
const VIEWS = {front: [0, 0], iso: [35, 25], top: [0, 89.9], side: [90, 0], back: [180, 0]};
for (const b of document.querySelectorAll('button[data-v]')) b.onclick = () => { [view.az, view.el] = VIEWS[b.dataset.v];
  view.t.copy(ctr); view.r = R0; place(); draw(); keep(); };
const asm = document.getElementById('asm');
asm.oninput = () => { setAssembly(); keep(); };
for (const id of ['pieces', 'edges', 'bolts', 'fixing', 'rails']) document.getElementById(id).onchange = () => { setAssembly(); keep(); };
document.getElementById('thick').onchange = () => { build(true); keep(); };
const op = document.getElementById('op');
op.oninput = () => { const v = parseFloat(op.value); for (const m of [...mats, mMoving]) { m.transparent = v < 1; m.opacity = v; m.depthWrite = v >= 1; m.needsUpdate = true; } draw(); keep(); };
let playing = false, last = 0;
const play = document.getElementById('play');
function tick(t) { if (!playing) return; const dt = last ? (t - last) / 1000 : 0; last = t;
  const v = Math.min(parseFloat(asm.max), parseFloat(asm.value) + dt * parseFloat(document.getElementById('speed').value));
  asm.value = v; setAssembly(); if (v >= parseFloat(asm.max)) { playing = false; play.textContent = 'play'; keep(); return; }
  requestAnimationFrame(tick); }
play.onclick = () => { playing = !playing; play.textContent = playing ? 'pause' : 'play';
  if (playing) { if (parseFloat(asm.value) >= parseFloat(asm.max)) asm.value = 0; last = 0; requestAnimationFrame(tick); } };
document.getElementById('first').onclick = () => { asm.value = 0; setAssembly(); keep(); };
document.getElementById('last').onclick = () => { asm.value = asm.max; setAssembly(); keep(); };
// parameter sliders: live with the local server, shown fixed otherwise
const sl = document.getElementById('sliders'), vals = Object.assign({}, S.values);
for (const [name, label, lo, hi, step] of PARAMS) { if (GROUPS[name]) { const g = document.createElement('div');
    g.style.cssText = 'margin:6px 0 2px;color:#555;font-size:11px'; g.textContent = GROUPS[name]; sl.appendChild(g); }
  const r = document.createElement('div'); r.className = 'row';
  r.innerHTML = `<label>${label}</label><input type="range" min="${lo}" max="${hi}" step="${step}" value="${vals[name]}"><span class="v"></span>`;
  const inp = r.querySelector('input'), out = r.querySelector('.v'); out.textContent = (+vals[name]).toFixed(step < 1 ? 1 : 0);
  inp.oninput = () => { out.textContent = (+inp.value).toFixed(step < 1 ? 1 : 0); vals[name] = +inp.value; if (LIVE) request(); };
  sl.appendChild(r); }
if (!LIVE) { sl.classList.add('off');
  document.getElementById('pnote').textContent = KEY ? 'set by the sliders of the notebook panel' :
    'fixed in this file, every slider is live with python -m waterbomb.symmetric.facade_view --serve'; }
let timer = null, seq = 0;
function request() { clearTimeout(timer); timer = setTimeout(async () => { const my = ++seq;
  try { const q = new URLSearchParams(vals).toString(); const r = await fetch('scene?' + q); const d = await r.json();
    if (my !== seq) return; if (d.error) { document.getElementById('err').textContent = d.error + '\\nthe view shows the last module that could be built'; return; }
    document.getElementById('err').textContent = ''; S = d; build(true); }
  catch (e) { document.getElementById('err').textContent = String(e); } }, 120); }
let restoring = false;
function keep() { if (!KEY || restoring) return;
  try { localStorage.setItem(KEY, JSON.stringify({az: view.az, el: view.el, r: view.r / R0,
    t: view.t.clone().sub(ctr).divideScalar(R0).toArray(), f: parseFloat(asm.value) / Math.max(parseFloat(asm.max), 1),
    pieces: document.getElementById('pieces').checked, bolts: document.getElementById('bolts').checked, edges: document.getElementById('edges').checked, op: op.value,
    thick: document.getElementById('thick').checked})); } catch (e) {} }
document.getElementById('thick').checked = !!S.thick;
build(false);
if (KEY) { let st = null; try { st = JSON.parse(localStorage.getItem(KEY)); } catch (e) {}
  if (st) { restoring = true; view.az = st.az; view.el = st.el; view.r = st.r * R0;
    view.t.copy(ctr).addScaledVector(new THREE.Vector3().fromArray(st.t), R0);
    document.getElementById('pieces').checked = st.pieces; document.getElementById('edges').checked = st.edges;
    if (st.bolts !== undefined) document.getElementById('bolts').checked = st.bolts;
    if (st.thick !== undefined && st.thick !== document.getElementById('thick').checked) {
      document.getElementById('thick').checked = st.thick; build(true); }
    asm.value = (st.f * S.mods.length).toFixed(2); op.value = st.op; op.oninput(); setAssembly(); restoring = false; } }
for (const kv of location.hash.slice(1).split('&')) { const [k, v] = kv.split('='); if (!v) continue;
  if (k === 'view' && VIEWS[v]) [view.az, view.el] = VIEWS[v]; if (k === 'asm') asm.value = v; if (k === 'pieces') document.getElementById('pieces').checked = v === '1';
  if (k === 'p' && LIVE) { for (const nv of v.split(',')) { const [n, x] = nv.split(':'); if (n in vals) vals[n] = +x; }
    sl.querySelectorAll('.row').forEach((r, j) => { const n = PARAMS[j][0]; r.querySelector('input').value = vals[n];
      r.querySelector('.v').textContent = (+vals[n]).toFixed(PARAMS[j][4] < 1 ? 1 : 0); }); request(); } }
resize(); setAssembly(); draw(); requestAnimationFrame(() => { resize(); draw(); });
</script></body></html>"""


def page(wb=None, values=None, live=False, key=None, title="WB 2.0 façade, horizontal assembly", fixing=False):
    """HTML page of the façade of cut modules (the design of wb, or built from
    the slider values): the modules and their screws, with the brackets and the
    bars only when fixing is True (user, 2026-10-28: "just let the module and
    the bolts")."""
    values = dict(start_values(), **(values or {}))
    wb = build(values, fixing=fixing) if wb is None else wb
    data = scene_data(wb, values["n_x"], values["n_y"], values, fixing=fixing)
    return _PAGE % {"title": html.escape(title), "three": VENDOR.read_text(encoding="utf-8"),
                    "data": json.dumps(data, separators=(",", ":")), "params": json.dumps(_params(fixing)),
                    "groups": json.dumps(GROUPS), "live": json.dumps(bool(live)), "key": json.dumps(key),
                    "fixcss": "" if fixing else ".row.fixrow{display:none}"}


def _params(fixing):
    """Sliders of the page, those of the brackets and the bar only with the fixing."""
    return PARAMS if fixing else [p for p in PARAMS if p[0] not in fc.FIXING_DEFAULTS]


def save(text, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


# ── notebook panel and local server ──────────────────────────────────────────

def controls(start="WB_FASSADE", height=640, show=True, values=None, fixing=False):
    """ipywidgets panel over the page (kernel needed): the sliders a, b, gamma,
    e_x, e_y, h and the size of the façade rebuild the cut module and redraw the
    page, which keeps its camera, the assembly slider and its toggles.  A module
    that cannot be built is reported under the sliders and the last view stays.
    ``values`` start the sliders elsewhere than the design point (a module of
    the façade finder, gamma in degrees); a slider range is widened to hold
    its value.  Returns the panel,
    panel.controls holds the sliders by name, panel.set(values) moves them and
    redraws once."""
    import uuid

    import ipywidgets as widgets
    from IPython.display import display

    key = "wb-facade-" + uuid.uuid4().hex[:8]
    v0 = dict(start_values(start), **(values or {}))
    lay = dict(continuous_update=False, layout=widgets.Layout(width="320px"), style={"description_width": "70px"})
    C = {}
    for name, label, lo, hi, step in PARAMS:
        W = widgets.IntSlider if isinstance(step, int) else widgets.FloatSlider
        C[name] = W(min=lo, max=hi, step=step, value=lo, description=label, **lay)
    view = widgets.HTML(layout=widgets.Layout(width="100%"))
    note = widgets.HTML()
    hold = [True]

    def put(name, v):
        """Slider value v, the range widened to hold it."""
        w = C[name]
        v = int(round(v)) if isinstance(w, widgets.IntSlider) else float(v)
        w.max, w.min = max(w.max, v), min(w.min, v)
        w.value = v

    def redraw(*_):
        if hold[0]:
            return
        values = {k: w.value for k, w in C.items()}
        try:
            text = page(build(values, start, fixing), values, live=False, key=key, fixing=fixing)
            view.value = (f'<iframe srcdoc="{html.escape(text, quote=True)}" style="width:100%;height:{height}px;'
                          f'border:1px solid #ddd"></iframe>')
            note.value = ""
        except Exception as e:                       # a module that cannot be built keeps the last view
            note.value = (f"<pre style='margin:2px 0;color:#b00'>{html.escape(type(e).__name__)}: "
                          f"{html.escape(str(e))}\nthe view shows the last module that could be built</pre>")

    def set_values(vals):
        hold[0] = True
        try:
            for k, v in vals.items():
                if k in C:
                    put(k, v)
        finally:
            hold[0] = False
        redraw()

    for w in C.values():
        w.observe(redraw, "value")
    set_values(v0)
    col = lambda keys: widgets.VBox([C[k] for k in keys])
    panel = widgets.VBox([widgets.HBox([col(["a", "b", "gamma"]), col(["e_x", "e_y", "h"]),
                                        col(["e_b", "d1", "d2", "d_b"])]
                                       + ([col(["t_m", "w_m", "g", "d_c", "b_r", "h_r"])] if fixing else [])
                                       + [col(["n_x", "n_y"])]),
                          note, view])
    panel.controls, panel.view, panel.note, panel.set = C, view, note, set_values
    if show:
        display(panel)
    return panel


def scene_query(query, start="WB_FASSADE"):
    """Scene of the slider values in a URL query (dict of lists), or an error."""
    values = start_values(start)
    for name, _, lo, hi, step in PARAMS:
        if name in query:
            v = min(max(float(query[name][0]), lo), hi)
            values[name] = int(round(v)) if isinstance(step, int) else v
    try:
        return scene_data(build(values, start), values["n_x"], values["n_y"], values)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def serve(port=8765, start="WB_FASSADE", open_browser=True):
    """Local server of the page with every slider live: GET / gives the page,
    GET /scene?a=..&b=.. the scene of the slider values (JSON)."""
    import webbrowser
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import parse_qs, urlparse

    text = page(build(start_values(start), start), live=True).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            u = urlparse(self.path)
            if u.path in ("/", "/index.html"):
                body, kind = text, "text/html; charset=utf-8"
            elif u.path == "/scene":
                body = json.dumps(scene_query(parse_qs(u.query), start), separators=(",", ":")).encode("utf-8")
                kind = "application/json"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}/"
    print(f"façade viewer on {url} (Ctrl+C stops it)")
    if open_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


def main(argv=None):
    p = argparse.ArgumentParser(description="3D page of the façade of cut WB 2.0 modules")
    p.add_argument("--serve", action="store_true", help="local server with every slider live")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--design", default="WB_FASSADE", help="design point of the start values")
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--out", type=Path, default=OUT / "facade_viewer.html", help="file of the standalone page")
    a = p.parse_args(argv)
    if a.serve:
        serve(a.port, a.design, open_browser=not a.no_browser)
    else:
        print(save(page(build(start_values(a.design), a.design)), a.out))


if __name__ == "__main__":
    main()


def facade_table(wb, n_x=2, n_y=2):
    """Markdown table: global dimensions of the façade, Eq. (21) against the
    bounding box of the placed piece meshes, and the counts."""
    W, H, D = fc.facade_size(wb, n_x, n_y)
    pieces = facade_pieces(wb, n_x, n_y)
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for t in {q["type"] for q in pieces}:
        X, _ = cut_module_mesh(wb, part=t)
        for q in pieces:
            if q["type"] == t:
                lo, hi = np.minimum(lo, X.min(axis=0) + q["b"]), np.maximum(hi, X.max(axis=0) + q["b"])
    L = hi - lo
    Xt, _ = wb.catalogue_surfaces("TMSE", 0)
    Xt = np.asarray(Xt, float)
    n = {k: sum(q["type"][0] == k for q in pieces) for k in "EVHQ"}
    n_q = sum(len(wb.CATALOGUE_QUARTERS[q["type"]]) for q in pieces)
    V_rm, V_full = fc.removed_volume(wb, step=2.0)
    V = (V_full - V_rm) * n_q / 4.0
    rows = ["| quantity | Eq. (21) | placed meshes |", "|---|---|---|",
            f"| width $L^{{\\mathrm{{A}}}}_x = 2n_xS_x$ [mm] | {W:.1f} | {L[0]:.1f} |",
            f"| height $L^{{\\mathrm{{A}}}}_y = 2n_yS_y$ [mm] | {H:.1f} | {L[1]:.1f} |",
            f"| depth $L^{{\\mathrm{{A}}}}_z = z^{{\\urcorner}} + 2h$ [mm] | {D:.1f} | {L[2]:.1f} |",
            f"| depth of the TMSE before the cut [mm] | $z^{{\\urcorner}} + 3h$ = {fc.closed_forms(wb)['z'] + 3 * wb.h:.1f} "
            f"| {np.ptp(Xt[:, 2]):.1f} |",
            f"| pieces: modules, halves, quarters [--] | | {n['E']}, {n['V'] + n['H']}, {n['Q']} |",
            f"| bolts, one inside the half of facet VII of every quarter [--] | | {len(facade_bolts(wb, pieces))} |",
            f"| concrete [L], mass at 2400 kg/m$^3$ [kg] | | {V / 1e6:.1f}, {V * 2400e-9:.0f} |"]
    return "\n".join(rows)


def bolt_table(wb):
    """Markdown table of the bolt on the half of facet VII, Eqs. (22) to (24)."""
    B = fc.bolt_ur(wb)
    c_in, c_out = fc.bolt_clearance(wb)
    v = lambda a: "[" + ", ".join(f"{x:.2f}" for x in a) + "]"
    rows = ["| quantity | value |", "|---|---|",
            f"| edge distance $e_b$, offsets $d_1$, $d_2$ [mm] | {B['e_b']:.1f}, {B['d1']:.1f}, {B['d2']:.1f} |",
            f"| diameters $d_b$, $d_{{\\mathrm{{head}}}}$ and height $h_{{\\mathrm{{head}}}}$ [mm] | {wb.d_b:.1f}, {wb.d_head:.1f}, {wb.h_head:.1f} |",
            f"| reference node $V^{{\\urcorner}}$ [mm] | {v(B['X'])} |",
            f"| corner angle $\\varphi_{{\\mathrm{{b}}}}$ [deg] | {np.degrees(B['phi']):.2f} |",
            f"| corner distance $d_{{\\mathrm{{c}}}} = e_b/\\sin(\\varphi_{{\\mathrm{{b}}}}/2)$ [mm] | {B['d']:.2f} |",
            f"| centre $\\boldsymbol{{c}}_{{\\mathrm{{b}}}}$ [mm] | {v(B['c'])} |",
            f"| axis $\\boldsymbol{{n}}_{{\\mathrm{{VII}}}}$ [--] | {v(B['n'])} |",
            f"| clamp length $t_{{\\mathrm{{VII}}}} = hw^{{\\urcorner}}/b$, facet VII only [mm] | {B['L']:.2f} |",
            f"| centre on the upper face of facet VII, flush head [mm] | {v(B['exit'])} |",
            f"| clearance of the nut and of the head to the half of facet VII [mm] | {c_in:.1f}, {c_out:.1f} |"]
    return "\n".join(rows)


def bolt_points(wb, o, n_ring=16, eps=1e-6):
    """Sample points of one bolt (dict of facade_bolts): the shank axis and the
    rim of the flush head inside the plate of facet VII, and the nut below it."""
    B = fc.bolt_ur(wb)
    t, R, hh = B["t"], wb.d_head / 2, wb.h_head
    e1, e2, n = o["A"].T
    a = np.linspace(0.0, 2 * np.pi, n_ring, endpoint=False)
    ring = np.outer(np.cos(a), e1) + np.outer(np.sin(a), e2)
    inside = [o["c"] + s * n for s in np.linspace(eps, t - eps, 9)]
    inside += list(o["c"] + (t - eps) * n + (R - 10 * eps) * ring)          # rim of the flush head
    nut = [o["c"] - s * n + rr * q for s in (eps, 0.5 * hh, hh) for rr in (0.0, R - 10 * eps) for q in ring]
    return np.asarray(inside), np.asarray(nut)


def bolt_interference(wb, n_x=2, n_y=2):
    """Bolt points inside another piece (must be 0), shank and head points
    outside their own piece (must be 0) and nut points inside any piece (must
    be 0), over the façade of n_x x n_y units."""
    pieces = facade_pieces(wb, n_x, n_y)
    cols = {t: fc.Columns(wb, mesh=cut_module_mesh(wb, part=t)) for t in {q["type"] for q in pieces}}

    def inside(q, P):
        z = cols[q["type"]].crossings(P[:, :2] - q["b"][:2])
        zz = P[:, 2] - q["b"][2]
        hit = np.zeros(len(P), bool)
        for k in range(0, z.shape[1], 2):
            hit |= (zz > z[:, k] + 1e-9) & (zz < z[:, k + 1] - 1e-9)
        return hit

    by_site = {(q["i"], q["j"]): q for q in pieces}
    other = own_out = nut_in = 0
    for o in facade_bolts(wb, pieces):
        Pin, Pnut = bolt_points(wb, o)
        mine = by_site[o["site"]]
        own_out += int((~inside(mine, Pin)).sum())
        for q in pieces:
            nut_in += int(inside(q, Pnut).sum())
            if q is not mine:
                other += int(inside(q, Pin).sum())
    return dict(other=other, own_out=own_out, nut_in=nut_in)


def _solids(wb, n_x, n_y):
    """Solids of the façade for the overlap checks: (name, owner order, Columns,
    translation, plan box) for every piece, first and second bracket, bolts and bar."""
    pieces = facade_pieces(wb, n_x, n_y)
    rails, L = facade_bars(wb, n_x, n_y)
    M = fixing_meshes(wb, L)
    cols = {t: fc.Columns(wb, mesh=cut_module_mesh(wb, part=t)) for t in {q["type"] for q in pieces}}
    cols.update({k: fc.Columns(wb, mesh=m) for k, m in M.items()})
    box = {k: (np.asarray(m[0])[:, :2].min(axis=0), np.asarray(m[0])[:, :2].max(axis=0)) for k, m in M.items()}
    for t in {q["type"] for q in pieces}:
        X = np.asarray(cut_module_mesh(wb, part=t)[0])
        box[t] = (X[:, :2].min(axis=0), X[:, :2].max(axis=0))
    S = [(f"piece {q['n']}", q["n"], q["type"], q["b"]) for q in pieces]
    S += [(f"{o['kind']} of piece {o['n']}", o["n"], o["mesh"], o["b"]) for o in facade_fixings(wb, pieces)]
    S += [(f"bar at y = {r['y']:.0f}", 0, "bar", r["b"]) for r in rails]
    return [(name, n, cols[key], b, (box[key][0] + b[:2], box[key][1] + b[:2])) for name, n, key, b in S]


def _overlap(A, B, u=(0.0, 0.0, 0.0), step=1.0):
    """Common volume [mm^3] of the solids A and B (B moved by u), on a plan grid
    over the intersection of their plan boxes."""
    lo = np.maximum(A[4][0], B[4][0] + np.asarray(u)[:2])
    hi = np.minimum(A[4][1], B[4][1] + np.asarray(u)[:2])
    if np.any(hi - lo <= 0):
        return 0.0
    pts, dA = fc.plan_grid(lo[0], hi[0], lo[1], hi[1], step)
    za = fc.place_columns(A[2], pts, b=A[3])
    zb = fc.place_columns(B[2], pts, b=B[3], u=u)
    return float(fc.common_length(za, zb).sum() * dA)


def fixing_interference(wb, n_x=2, n_y=2, step=1.0, tol=1.0):
    """Pairs of solids of the façade with a common volume above tol [mm^3]:
    pieces, first and second brackets and rails, in the final façade.  A bracket and
    its own piece touch along facet VII and strip III and are not counted when
    they only touch."""
    S = _solids(wb, n_x, n_y)
    hits = []
    for k, A in enumerate(S):
        for B in S[k + 1:]:
            V = _overlap(A, B, step=step)
            if V > tol:
                hits.append((A[0], B[0], V))
    return hits


def fixing_path(wb, n_x=2, n_y=2, n_t=25, step=1.0, tol=1.0):
    """Insertion of the last full module of the façade along -e_x with its screws
    and first brackets: for distances t from 1.25 S_x to 0, the common volume with
    the placed pieces, their fixings, all second brackets (bolted on the bars before)
    and the bars.  The bolts between the brackets of the last module come after."""
    f = fc.closed_forms(wb)
    S = _solids(wb, n_x, n_y)
    last = max(q["n"] for q in facade_pieces(wb, n_x, n_y) if q["type"] == "E")
    own = lambda s_: s_[1] == last
    moving = [s_ for s_ in S if own(s_) and not s_[0].startswith(("second", "bolts"))]
    placed = [s_ for s_ in S if (s_[1] < last and not own(s_)) or s_[0].startswith("second")]   # bars have n = 0
    ts = np.linspace(1.25 * f["S_x"], 0.0, n_t)
    V = np.array([sum(_overlap(P, M_, u=(t, 0.0, 0.0), step=step) for M_ in moving for P in placed) for t in ts])
    return ts, V, last


def fixing_table(wb):
    """Markdown table of the fixing: inputs, closed forms and the margins of
    fixing_check."""
    F = fc.fixing(wb)
    f = fc.closed_forms(wb)
    m = fc.fixing_check(wb)
    rows = ["| quantity | value |", "|---|---|",
            f"| sheet $t_m$, width $w_m$ of the first and the second bracket, clearance $g$ [mm] | {F['t_m']:g}, {F['w_m']:g}, {F['g']:g} |",
            f"| bracket bolts $d_c$, bar $b_r \\times h_r$ [mm] | M{F['d_c']:g} x {F['l_c']}, {F['b_r']:g} x {F['h_r']:g} |",
            f"| line of the screws $x_s = S_x - (e_b + d_1)$ [mm] | {F['x_s']:.2f} |",
            f"| flanges $y_m$, cut line $y_P$ [mm] | {F['y_m']:.2f}, {f['y_P']:.2f} |",
            f"| bar top and web $z_0$, flange end $z_f$, leg end $z_l$, bracket bolts $z_c$ [mm] | "
            f"{F['z_0']:.2f}, {F['z_f']:.2f}, {F['z_l']:.2f}, {F['z_c']:.2f} |",
            f"| fold of the first bracket $\\beta$ [deg] | {np.degrees(F['beta']):.2f} |",
            f"| screw length $l \\ge$ [mm], ISO 10642 | {F['l_min']:.2f}, M{wb.d_b:g} x {F['l_iso']} |"]
    rows += [f"| margin, {k} [mm] | {v:.2f} |" for k, v in m.items()]
    return "\n".join(rows)
