"""
Holes — parametric bolt openings of the TMSEB module, built into the connectivity of a closed solid.

The TMSEB surfaces of the catalogue carry the bolt entries but not the openings.  This module builds the
closed solid of a catalogue type with every opening from the bolt geometry alone, without a Boolean
operation:

    hole_axes(wb, part)     axis (interface point, exit point) of every opening of a catalogue type.  Per bolt
                            entry and per quarter of the type, the module's own bolt (c_outer -> c_outer_proj)
                            and the neighbour's bolt through this module (c_inner -> c_inner_proj).
    planar_faces(X, I)      the faces of the closed catalogue mesh as loop lists (outer loop first, then the
                            inner loops the openings add).
    drill(X, I, axes, r)    the planar faces with an n-gon ring of every opening as an inner loop of the two
                            faces it passes through, and the walls, each wall the pair of rings (ring at the
                            interface, ring at the exit) with matching vertex order.
    solid(wb, kind, part)   (X, faces, walls) of one catalogue type, with the openings for TMSEB.  Joined, the
                            planar faces and the ruled walls form a closed polysurface.
    openings(...)           the exact opening of every wall: the circle of radius r around the axis and, per
                            end, the plane of its face, so a CAD kernel draws the ring as the exact ellipse
                            (the circle projected along the axis) instead of the n-gon.
    triangles(X, faces, walls)   the same solid as triangles, wound consistently and outward (for an STL).

A ring is the cylinder of radius r around the axis cut by the plane of the face, so it lies exactly on that
face whether or not the axis is perpendicular to it.  All indices are positions in X.
"""
import math

import numpy as np


# ------------------------------------------------------------------- planes --
def newell(P):
    P = np.asarray(P, float)
    Q = np.roll(P, -1, axis=0)
    return np.array([np.sum((P[:, 1] - Q[:, 1]) * (P[:, 2] + Q[:, 2])),
                     np.sum((P[:, 2] - Q[:, 2]) * (P[:, 0] + Q[:, 0])),
                     np.sum((P[:, 0] - Q[:, 0]) * (P[:, 1] + Q[:, 1]))])


def _basis(n):
    n = n / np.linalg.norm(n)
    a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(n, a); u /= np.linalg.norm(u)
    return n, u, np.cross(n, u)


def _edges(loop):
    return [(loop[k], loop[(k + 1) % len(loop)]) for k in range(len(loop))]


# --------------------------------------------------------- 2D triangulation --
def _cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _signed_area(P, loop):
    return 0.5 * sum(P[loop[k]][0] * P[loop[(k + 1) % len(loop)]][1] - P[loop[(k + 1) % len(loop)]][0] * P[loop[k]][1]
                     for k in range(len(loop)))


def _in_triangle(p, a, b, c, eps=1e-12):
    return _cross(a, b, p) > eps and _cross(b, c, p) > eps and _cross(c, a, p) > eps


def _inside(P, loop, t):
    inside = False
    for k in range(len(loop)):
        a, b = P[loop[k]], P[loop[(k + 1) % len(loop)]]
        if (a[1] > t[1]) != (b[1] > t[1]) and t[0] < a[0] + (t[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]):
            inside = not inside
    return inside


def _on_diagonal(p, a, c, b):
    """p on the open segment c-a, on the side of the ear corner b (the diagonal the ear a, b, c cuts off)."""
    ca = (a[0] - c[0], a[1] - c[1])
    L2 = ca[0] ** 2 + ca[1] ** 2
    s = ((p[0] - c[0]) * ca[0] + (p[1] - c[1]) * ca[1]) / L2
    return 1e-9 < s < 1 - 1e-9 and abs(_cross(c, a, p)) <= 1e-9 * math.sqrt(L2)


def _ear_clip(P, poly):
    """Triangles of the simple polygon poly (indices into P, counter-clockwise). A bridged polygon repeats
    its bridge vertices, so points that coincide with a corner are skipped in the containment test. A vertex on
    the diagonal of an ear blocks it too: cutting it off would leave the vertices on the diagonal as a polygon of
    no area (a face with collinear vertices on one edge)."""
    poly, tris, guard = list(poly), [], 0
    while len(poly) > 3 and guard < 20 * len(poly) + 100:
        guard += 1
        n = len(poly)
        for k in range(n):
            i, j, l = poly[k - 1], poly[k], poly[(k + 1) % n]
            a, b, c = P[i], P[j], P[l]
            if _cross(a, b, c) <= 1e-12:
                continue
            corner = lambda q: any(abs(q[0] - z[0]) + abs(q[1] - z[1]) < 1e-12 for z in (a, b, c))
            if any(_in_triangle(P[m], a, b, c) or _on_diagonal(P[m], a, c, b)
                   for m in poly if m not in (i, j, l) and not corner(P[m])):
                continue
            tris.append((i, j, l)); poly.pop(k)
            break
        else:
            raise ValueError("ear clipping found no ear, the face is not a simple polygon")
    if len(poly) == 3:
        tris.append(tuple(poly))
    return tris


def _bridge(P, outer, hole):
    """Join one inner loop (clockwise) into the outer loop (counter-clockwise) through a bridge from its
    vertex of largest x to a visible vertex of the outer loop. Positions in the loop, not vertex numbers,
    identify the bridge, since an earlier bridge repeats two vertices."""
    m = max(range(len(hole)), key=lambda k: (P[hole[k]][0], P[hole[k]][1]))
    M = P[hole[m]]
    best, hit = None, None
    for k in range(len(outer)):
        a, b = P[outer[k]], P[outer[(k + 1) % len(outer)]]
        if a[1] == b[1] or (a[1] > M[1]) == (b[1] > M[1]):
            continue
        if _cross(a, b, M) <= 0:                     # the ray must reach the edge from inside the polygon,
            continue                                 # which picks the right side of an earlier bridge
        x = a[0] + (M[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
        if x >= M[0] - 1e-12 and (best is None or x < best):
            best, hit = x, k
    if hit is None:
        raise ValueError("an inner loop lies outside its face")
    k_a, k_b = hit, (hit + 1) % len(outer)
    k_c = k_a if P[outer[k_a]][0] > P[outer[k_b]][0] else k_b
    hit_pt = (best, M[1])
    tri = (M, hit_pt, P[outer[k_c]]) if _cross(M, hit_pt, P[outer[k_c]]) > 0 else (M, P[outer[k_c]], hit_pt)
    blockers = []
    for k, v in enumerate(outer):
        if k == k_c:
            continue
        prev, nxt = P[outer[k - 1]], P[outer[(k + 1) % len(outer)]]
        if _cross(prev, P[v], nxt) < 0 and _in_triangle(P[v], *tri, eps=-1e-12):
            blockers.append((abs(math.atan2(P[v][1] - M[1], P[v][0] - M[0])),
                             (P[v][0] - M[0]) ** 2 + (P[v][1] - M[1]) ** 2, k))
    if blockers:
        k_c = min(blockers)[2]
    return outer[:k_c + 1] + hole[m:] + hole[:m] + [hole[m]] + outer[k_c:]


def triangulate_face(P, loops):
    """Triangles (counter-clockwise in the 2D points P) of a planar face given by its loops, outer first."""
    outer = loops[0] if _signed_area(P, loops[0]) > 0 else loops[0][::-1]
    holes = [h[::-1] if _signed_area(P, h) > 0 else list(h) for h in loops[1:]]
    holes.sort(key=lambda h: -max(P[k][0] for k in h))
    poly = list(outer)
    for h in holes:
        poly = _bridge(P, poly, h)
    return _ear_clip(P, poly)


# -------------------------------------------------------------- planar faces --
def planar_faces(X, I):
    """The faces of the closed catalogue mesh as loop lists, one outer loop each. Coplanar faces stay
    separate faces, since merging them across a slit would give loops that touch themselves."""
    return [[list(map(int, f))] for f in I]


def _face_of(X, faces, p, tol):
    """Index of the planar face whose plane holds p and whose region (outer minus inner loops) contains p."""
    for f, loops in enumerate(faces):
        Q = X[loops[0]]
        n = newell(Q); nn = np.linalg.norm(n)
        if nn < 1e-12:
            continue
        n /= nn
        if abs(n @ (p - Q[0])) > tol:
            continue
        _, u, v = _basis(n)
        P = {k: ((X[k] - Q[0]) @ u, (X[k] - Q[0]) @ v) for loop in loops for k in loop}
        t = ((p - Q[0]) @ u, (p - Q[0]) @ v)
        if _inside(P, loops[0], t) and not any(_inside(P, lp, t) for lp in loops[1:]):
            return f
    return None


# ------------------------------------------------------------- the module --
def hole_axes(wb, part, stage="TMSEB"):
    """(interface point, exit point) of every opening of one catalogue type, in its local frame: the bolts of TMSEB
    (bolt_entries) or of TMSB, the slit module (bolt_entries_TMSB)."""
    wb._catalogue_ensure(stage)
    _, quarters = wb._catalogue_signs(part)
    axes = []
    for e in (wb.bolt_entries_TMSB if stage == "TMSB" else wb.bolt_entries):
        for a, b in (("c_outer", "c_outer_proj"), ("c_inner", "c_inner_proj")):
            p0, p1 = np.asarray(e[a], float), np.asarray(e[b], float)
            for sx, sy in quarters:
                s = np.array([sx, sy, 1.0])
                axes.append((p0 * s, p1 * s))
    return axes


def drill(X, I, axes, r, n_seg=32, tol=1e-6, skip=False):
    """(X, faces, walls): the planar faces of (X, I) with an n-gon ring of radius r as an inner loop of both
    faces every axis passes through, and one wall (ring at p0, ring at p1) per axis. An opening that does not
    fit its faces raises a ValueError, or with skip=True is left out and reported: the result is then
    (X, faces, walls, drilled, skipped), drilled the axes that got a wall (in the order of walls) and skipped
    the messages of the others."""
    X = np.asarray(X, float)
    faces = planar_faces(X, I)
    pts = list(X)
    walls, drilled, skipped = [], [], []
    for p0, p1 in axes:
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        d = p1 - p0
        L = np.linalg.norm(d)
        if L < 1e-9:
            continue
        d /= L
        _, u, v = _basis(d)
        base = [p0 + r * (math.cos(2 * math.pi * k / n_seg) * u + math.sin(2 * math.pi * k / n_seg) * v)
                for k in range(n_seg)]
        Xa = np.asarray(pts)
        ends, error = [], None
        for p in (p0, p1):
            f = _face_of(Xa, faces, p, tol)
            if f is None:
                error = "no face holds the opening end %s" % np.round(p, 3)
                break
            Q = Xa[faces[f][0]]
            n = newell(Q); n /= np.linalg.norm(n)
            ring = [q + (n @ (Q[0] - q)) / (n @ d) * d for q in base]   # the cylinder of the axis cut by the face
            _, uu, vv = _basis(n)
            P = {k: ((Xa[k] - Q[0]) @ uu, (Xa[k] - Q[0]) @ vv) for k in faces[f][0]}
            if not all(_inside(P, faces[f][0], ((q - Q[0]) @ uu, (q - Q[0]) @ vv)) for q in ring):
                error = ("the opening at %s crosses an edge of its face, move the bolt (e_b, d1, d2) or reduce d_b"
                         % np.round(p, 2))
                break
            ends.append((f, ring))
        if error is not None:
            if not skip:
                raise ValueError(error)
            skipped.append(error)
            continue
        ring_pair = []
        for f, ring in ends:
            idx = list(range(len(pts), len(pts) + len(ring)))
            pts.extend(ring)
            faces[f].append(idx)
            ring_pair.append(idx)
        walls.append(tuple(ring_pair))
        drilled.append((p0, p1))
    if skip:
        return np.asarray(pts), faces, walls, drilled, skipped
    return np.asarray(pts), faces, walls


def openings(X, faces, walls, axes, r):
    """One dict per wall of drill(X, I, axes, r): the axis point p0, the unit axis d, the unit vectors u, v of
    the circle plane (ring vertex k at angle 2 pi k / n_seg from u), the radius r and, per end, the face
    index with a point and the unit normal of its plane. axes must be the list given to drill."""
    X = np.asarray(X, float)
    loc = {tuple(ring): f for f, loops in enumerate(faces) for ring in loops[1:]}
    res = []
    axes = [(np.asarray(p0, float), np.asarray(p1, float)) for p0, p1 in axes
            if np.linalg.norm(np.asarray(p1, float) - np.asarray(p0, float)) >= 1e-9]
    for (p0, p1), rings in zip(axes, walls):
        d = (p1 - p0) / np.linalg.norm(p1 - p0)
        _, u, v = _basis(d)
        ends = []
        for ring in rings:
            f = loc[tuple(ring)]
            Q = X[faces[f][0]]
            n = newell(Q)
            ends.append((f, Q[0], n / np.linalg.norm(n)))
        res.append(dict(p0=p0, d=d, u=u, v=v, r=r, ends=ends, rings=rings))
    return res


def solid(wb, kind="TMSEB", part="E", n_seg=32, tol=1e-6):
    """(X, faces, walls) of one catalogue type: planar faces as loop lists (openings as inner loops) and the
    walls of the openings, together a closed solid. Without openings (kinds other than TMSEB) walls is empty."""
    X, I = wb.catalogue_surfaces(kind, part, tol)
    if kind == "TMSEB":
        return drill(X, I, hole_axes(wb, part), wb.d_b / 2.0, n_seg=n_seg, tol=tol)
    X = np.asarray(X, float)
    return X, planar_faces(X, I), []


def triangles(X, faces, walls=()):
    """The solid as triangles, wound consistently across every edge and outward (positive volume)."""
    X = np.asarray(X, float)
    tris = []
    for loops in faces:
        Q = X[loops[0]]
        n = newell(Q); n /= np.linalg.norm(n)
        _, u, v = _basis(n)
        P = {k: ((X[k] - Q[0]) @ u, (X[k] - Q[0]) @ v) for loop in loops for k in loop}
        tris += [list(t) for t in triangulate_face(P, loops)]
    for a, b in walls:
        m = len(a)
        for k in range(m):
            tris += [[a[k], a[(k + 1) % m], b[(k + 1) % m]], [a[k], b[(k + 1) % m], b[k]]]
    return X, orient(X, tris)


def orient(X, tris):
    edge_faces = {}
    for f, face in enumerate(tris):
        for a, b in _edges(face):
            edge_faces.setdefault(frozenset((a, b)), []).append(f)
    tris = [list(t) for t in tris]
    seen = [False] * len(tris)
    for start in range(len(tris)):
        if seen[start]:
            continue
        seen[start] = True
        todo = [start]
        while todo:
            f = todo.pop()
            for a, b in _edges(tris[f]):
                for g in edge_faces[frozenset((a, b))]:
                    if g != f and not seen[g]:
                        if (a, b) in _edges(tris[g]):
                            tris[g] = tris[g][::-1]
                        seen[g] = True
                        todo.append(g)
    if volume(X, tris) < 0:
        tris = [t[::-1] for t in tris]
    return tris


def volume(X, tris):
    X = np.asarray(X, float)
    return sum(np.dot(X[t[0]], np.cross(X[t[k]], X[t[k + 1]])) for t in tris for k in range(1, len(t) - 1)) / 6.0
