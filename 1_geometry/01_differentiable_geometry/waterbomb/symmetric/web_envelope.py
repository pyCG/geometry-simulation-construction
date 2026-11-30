"""
Webs up to the end of the module (sandwich.py): the space of a web slab
between a layer and the plates, built exactly from plane faces.

The plates of module O and of its eight closest neighbours (sandwich.PATCH,
TMSE) and the ribs and pads of all nine are closed solids with plane faces.
A face whose outward normal points up is a top face, one whose normal points
down a bottom face.  Over a plan point p the upper web reaches from the highest
top face to the upper layer, the lower web from the lower layer to the lowest
bottom face,

    f_up(p) = max F(p) over the top faces F that cover p,
    f_lo(p) = min F(p) over the bottom faces F that cover p.

Both envelopes are piecewise planar.  The plan region of a web, a rectangle
of its slab, is cut into trapezoids: slabs across the long side of the
rectangle at every face vertex and every crossing of two face edges, each slab
cut by the edges that run through it.  One face carries the envelope over each
trapezoid, and the kinks of the layer are cut lines as well, so that the layer
is one plane over it.  Trapezoids that no face of module O covers lie beyond
the end of the module and are dropped, the others are columns between two
planes, clipped where the envelope reaches the layer and closed by
web._column_solid.  The volume is the sum of |P| (top - bottom)(centroid).
"""
import numpy as np

from .mapping import newell_normal, orient_faces, signed_volume


def _outward(X, F):
    F = orient_faces(X, F)
    if signed_volume(X, F) < 0:
        F = [list(f)[::-1] for f in F]
    return F


def envelope_faces(wb, side):
    """Faces that bound the web space of a side in the frame of module O:
    side 'upper' the top faces, 'lower' the bottom faces of the patch modules
    and of their ribs and pads.  Returns (polys, planes, owners, boxes) with
    polys the plan polygons, planes (c_0, c_x, c_y) of z = c_0 + c_x x + c_y y,
    owners the module index (ribs and pads -1) and boxes (x0, x1, y0, y1)."""
    key = f"_env_faces_{side}"
    if key in wb.__dict__:
        return wb.__dict__[key]
    from .sandwich import PATCH, place_parts

    mods = wb.assemble_instructions("TMSE", PATCH)
    solids = [(m["index"], np.asarray(m["X"], float), m["I"]) for m in mods]
    for Xq, Fq in (wb.rib_quarter(), wb.pad_quarter()):
        solids += [(-1, X, F) for X, F in place_parts(wb, mods, Xq, Fq)]
    polys, planes, owners = [], [], []
    sgn = 1.0 if side == "upper" else -1.0
    for owner, X, F in solids:
        for f in _outward(X, F):
            P = X[list(f)]
            n = newell_normal(P)
            if sgn * n[2] <= 1e-9 * np.linalg.norm(n):
                continue
            c = P.mean(axis=0)
            planes.append(((n @ c) / n[2], -n[0] / n[2], -n[1] / n[2]))
            polys.append(P[:, :2].copy())
            owners.append(owner)
    boxes = np.array([[P[:, 0].min(), P[:, 0].max(), P[:, 1].min(), P[:, 1].max()] for P in polys])
    out = (polys, np.array(planes), np.array(owners), boxes)
    wb.__dict__[key] = out
    return out


def _inside(Q, P):
    """Points Q (n x 2) strictly inside the polygon P (crossing number)."""
    x, y = Q[:, 0][:, None], Q[:, 1][:, None]
    a, b = P, np.roll(P, -1, axis=0)
    cond = (a[:, 1] > y) != (b[:, 1] > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        xc = a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
    return (np.sum(cond & (x < xc), axis=1) % 2) == 1


def envelope_at(wb, side, Q):
    """f_up or f_lo at the plan points Q (n x 2) and the index of the face that
    carries it: (values, faces); nan and -1 where no face covers a point."""
    polys, planes, owners, boxes = envelope_faces(wb, side)
    Q = np.asarray(Q, float)
    best = np.full(len(Q), np.nan)
    face = np.full(len(Q), -1)
    for i, (P, (c0, cx, cy), (x0, x1, y0, y1)) in enumerate(zip(polys, planes, boxes)):
        m = (Q[:, 0] > x0) & (Q[:, 0] < x1) & (Q[:, 1] > y0) & (Q[:, 1] < y1)
        if not m.any():
            continue
        idx = np.where(m)[0]
        idx = idx[_inside(Q[idx], P)]
        z = c0 + cx * Q[idx, 0] + cy * Q[idx, 1]
        better = np.isnan(best[idx]) | ((z > best[idx]) if side == "upper" else (z < best[idx]))
        best[idx[better]] = z[better]
        face[idx[better]] = i
    return best, face


def covered_by_module(wb, side, Q, module=0):
    """Points of Q inside the plan of a face of the given module."""
    polys, _, owners, boxes = envelope_faces(wb, side)
    Q = np.asarray(Q, float)
    hit = np.zeros(len(Q), bool)
    for P, o, (x0, x1, y0, y1) in zip(polys, owners, boxes):
        if o != module:
            continue
        m = ~hit & (Q[:, 0] > x0) & (Q[:, 0] < x1) & (Q[:, 1] > y0) & (Q[:, 1] < y1)
        if m.any():
            idx = np.where(m)[0]
            hit[idx[_inside(Q[idx], P)]] = True
    return hit


def _clip_segment(p, q, rect):
    """Liang-Barsky clip of the segment pq by the rectangle, or None."""
    x0, x1, y0, y1 = rect
    d = q - p
    t0, t1 = 0.0, 1.0
    # p + t d inside  <=>  P_k t <= Q_k for the four sides
    for P_k, Q_k in ((-d[0], p[0] - x0), (d[0], x1 - p[0]), (-d[1], p[1] - y0), (d[1], y1 - p[1])):
        if abs(P_k) < 1e-15:
            if Q_k < 0:
                return None
        elif P_k < 0:
            t0 = max(t0, Q_k / P_k)
        else:
            t1 = min(t1, Q_k / P_k)
        if t0 > t1:
            return None
    a, b = p + t0 * d, p + t1 * d
    return None if np.allclose(a, b, atol=1e-12) else (a, b)


def _trapezoids(segments, rect, axis):
    """Cells of the arrangement of the segments inside the rectangle: slabs
    along `axis` at every endpoint and crossing, cut by the segments through
    each slab.  Returns per slab the list of cells as corners (4 x 2) in the
    coordinates (along axis, across), bottom edge first, in order across."""
    x0, x1, y0, y1 = rect
    lo, hi = (x0, x1) if axis == 0 else (y0, y1)
    S = np.array([[a, b] for a, b in segments])                 # n x 2 x 2
    A, B = S[:, 0], S[:, 1]
    cuts = [lo, hi] + list(A[:, axis]) + list(B[:, axis])
    D = B - A
    den = D[:, None, 0] * D[None, :, 1] - D[:, None, 1] * D[None, :, 0]
    W = A[None, :, :] - A[:, None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (W[..., 0] * D[None, :, 1] - W[..., 1] * D[None, :, 0]) / den
        u = (W[..., 0] * D[:, None, 1] - W[..., 1] * D[:, None, 0]) / den
    ok = (np.abs(den) > 1e-12) & (t >= -1e-12) & (t <= 1 + 1e-12) & (u >= -1e-12) & (u <= 1 + 1e-12)
    i, j = np.where(np.triu(ok, 1))
    cuts += list(A[i, axis] + t[i, j] * D[i, axis])
    scale = max(hi - lo, 1.0)
    eps = 1e-9 * scale
    cuts = np.sort(np.clip(np.asarray(cuts, float), lo, hi))
    cuts[np.abs(cuts - lo) <= eps] = lo                      # exact ends, then one cut per cluster
    cuts[np.abs(cuts - hi) <= eps] = hi
    cuts = cuts[np.r_[True, np.diff(cuts) > eps]]
    if cuts[-1] != hi:
        cuts = np.r_[cuts[cuts < hi - eps], hi]
    other = 1 - axis
    amin, amax = np.minimum(A[:, axis], B[:, axis]), np.maximum(A[:, axis], B[:, axis])
    slabs = []
    for c, c2 in zip(cuts[:-1], cuts[1:]):
        if c2 - c < 1e-9 * scale:
            continue
        mid = 0.5 * (c + c2)
        live = np.where((amin < mid) & (amax > mid))[0]
        if len(live) < 2:
            continue
        s = (np.array([c, mid, c2])[None, :] - A[live, axis][:, None]) / D[live, axis][:, None]
        vals = A[live, other][:, None] + s * D[live, other][:, None]           # at c, mid, c2
        vals = vals[np.argsort(vals[:, 1])]
        cells = []
        for v0, v1 in zip(vals[:-1], vals[1:]):
            if v1[1] - v0[1] >= 1e-9 * scale:
                cells.append(np.array([[c, v0[0]], [c2, v0[2]], [c2, v1[2]], [c, v1[0]]]))
        slabs.append(cells)
    return slabs


def _clip_half(P, g):
    """Part of the convex polygon P where the linear function g >= 0."""
    val = g[0] + g[1] * P[:, 0] + g[2] * P[:, 1]
    out = []
    for k in range(len(P)):
        p, q, vp, vq = P[k - 1], P[k], val[k - 1], val[k]
        if vq >= 0:
            if vp < 0:
                out.append(p + vp / (vp - vq) * (q - p))
            out.append(q)
        elif vp >= 0:
            out.append(p + vp / (vp - vq) * (q - p))
    return np.array(out)


def _area(P):
    return 0.5 * float(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]))


def envelope_pieces(wb, side, rect, layer_segments, tol=1e-7):
    """Pieces (name, P, bottom plane, top plane) of the web space over the
    rectangle (x0, x1, y0, y1) of the UR quarter between the layer (its
    segments in y, layer_segments) and the envelope of the side, inside the
    plan of module O, planes as (c_0, c_x, c_y)."""
    polys, planes, owners, boxes = envelope_faces(wb, side)
    x0, x1, y0, y1 = rect
    if x1 - x0 <= tol or y1 - y0 <= tol:
        return []
    near = (boxes[:, 1] > x0) & (boxes[:, 0] < x1) & (boxes[:, 3] > y0) & (boxes[:, 2] < y1)
    segs = {}
    for P in (polys[i] for i in np.where(near)[0]):
        for a, b in zip(P, np.roll(P, -1, axis=0)):
            s = _clip_segment(a, b, rect)
            if s is not None:
                segs[tuple(sorted((tuple(np.round(s[0], 9)), tuple(np.round(s[1], 9)))))] = s
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
    for a, b in zip(corners, np.roll(corners, -1, axis=0)):
        segs[(tuple(a), tuple(b))] = (a, b)
    for ya, yb, _ in layer_segments:                       # kinks of the layer as cut lines
        for yk in (ya, yb):
            if y0 + tol < yk < y1 - tol:
                segs[("kink", yk)] = (np.array([x0, yk]), np.array([x1, yk]))
    axis = 0 if (x1 - x0) >= (y1 - y0) else 1
    to_xy = (lambda Q: Q) if axis == 0 else (lambda Q: Q[:, ::-1][::-1])  # counter-clockwise in (x, y)
    pieces = []
    for k, cells in enumerate(_trapezoids(list(segs.values()), rect, axis)):
        C = np.array([to_xy(Q).mean(axis=0) for Q in cells])
        env, face = envelope_at(wb, side, C)
        mine = covered_by_module(wb, side, C)
        # (key, cell) with key = (envelope face plane, layer plane), None outside the plan of module O
        keyed = []
        for Q, c, z, f, ok in zip(cells, C, env, face, mine):
            if not ok or f < 0:
                keyed.append((None, Q))
                continue
            lay = next(pl for ya, yb, pl in layer_segments if ya - tol <= c[1] <= yb + tol)
            keyed.append(((tuple(planes[f]), tuple(lay)), Q))
        # merge neighbouring cells of the slab with the same two planes (they share a full edge)
        merged = []
        for key, Q in keyed:
            if merged and key is not None and merged[-1][0] == key and np.allclose(merged[-1][1][3], Q[0]) \
                    and np.allclose(merged[-1][1][2], Q[1]):
                R = merged[-1][1]
                merged[-1] = (key, np.array([R[0], R[1], Q[2], Q[3]]))
            else:
                merged.append((key, Q))
        for n, (key, Q) in enumerate(merged):
            if key is None:
                continue
            env_plane, lay = key
            bottom, top = (env_plane, lay) if side == "upper" else (lay, env_plane)
            g = tuple(np.subtract(top, bottom))
            P = _clip_half(to_xy(Q), g)
            if len(P) < 3 or abs(_area(P)) < tol:
                continue
            if (g[0] + g[1] * P[:, 0] + g[2] * P[:, 1]).max() <= tol:
                continue
            pieces.append((f"{side}:{k}:{n}", P if _area(P) > 0 else P[::-1], bottom, top))
    return pieces


def envelope_volume(pieces):
    """sum |P| (top - bottom)(centroid of P) over the pieces of a quarter."""
    from .web import _area_centroid
    vol = 0.0
    for _, P, (f0, fx, fy), (g0, gx, gy) in pieces:
        A, c = _area_centroid(P)
        vol += abs(A) * ((g0 - f0) + (gx - fx) * c[0] + (gy - fy) * c[1])
    return vol
