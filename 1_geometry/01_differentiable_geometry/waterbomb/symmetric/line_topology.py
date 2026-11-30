"""
Line topology of an ATENA geometry: no duplicated points, no duplicated
lines, no line crossing or touching another one away from their common
end points.

    PointPool            assembly-wide point list merging points closer
                         than tol
    segment_hits         every pair of segments that meet other than at a
                         shared end point — crossing (inside both),
                         T-junction (an end point inside the other) or
                         overlap (collinear, sharing a stretch)
    line_defects         the counts of all defects of a point / line set
    planarize_lines      the same lines split at every crossing (a new
                         point there), T-junction and overlap, without
                         duplicated points or lines
    insert_edge_points   face loops with every point lying inside one of
                         their edges inserted there, so adjacent faces
                         share the subdivided edge
    clean_loop           a loop without repeated points and zero-width
                         spikes (a, b, a)
"""
from itertools import product

import numpy as np


class PointPool:
    """Point list merging points closer than *tol*."""

    def __init__(self, tol):
        self.tol = tol
        self.pts = []
        self.grid = {}

    def index(self, p):
        p = np.asarray(p, dtype=float)
        key = tuple(np.floor(p / self.tol).astype(np.int64))
        for dk in product((-1, 0, 1), repeat=3):
            for j in self.grid.get(tuple(k + d for k, d in zip(key, dk)), ()):
                if np.linalg.norm(self.pts[j] - p) <= self.tol:
                    return j
        j = len(self.pts)
        self.pts.append(p)
        self.grid.setdefault(key, []).append(j)
        return j


def segment_hits(A0, A1, tol):
    """Every pair (i, j, kind, points_i, points_j) of segments A0[k]-A1[k]
    meeting other than at a shared end point.  points_i / points_j are the
    points (3-vectors) lying inside segment i / j that split it: the
    crossing point, the touching end point, or the end points of the
    other segment inside an overlap."""
    A0 = np.asarray(A0, dtype=float).reshape(-1, 3)
    A1 = np.asarray(A1, dtype=float).reshape(-1, 3)
    D = A1 - A0
    L = np.linalg.norm(D, axis=1)
    lo, hi = np.minimum(A0, A1) - tol, np.maximum(A0, A1) + tol
    hits = []
    for i in range(len(A0) - 1):
        J = np.flatnonzero(np.all((lo[i + 1:] <= hi[i]) & (hi[i + 1:] >= lo[i]),
                                  axis=1)) + i + 1
        if not len(J):
            continue
        p, d1, Li = A0[i], D[i], L[i]
        Q, D2, Lj = A0[J], D[J], L[J]
        R = p - Q
        a, b, c = d1 @ d1, D2 @ d1, np.einsum("ij,ij->i", D2, D2)
        d, e = R @ d1, np.einsum("ij,ij->i", D2, R)
        den = a * c - b * b
        par = den <= 1e-12 * a * c
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.clip(np.where(par, 0.0, (b * e - c * d) / den), 0.0, 1.0)
            t = np.clip((b * s + e) / c, 0.0, 1.0)
            s = np.clip((b * t - d) / a, 0.0, 1.0)
        P, Qt = p + s[:, None] * d1, Q + t[:, None] * D2
        dist = np.linalg.norm(P - Qt, axis=1)
        for k in np.flatnonzero(~par & (dist <= tol)):
            in_i = min(s[k], 1.0 - s[k]) * Li > tol
            in_j = min(t[k], 1.0 - t[k]) * Lj[k] > tol
            if in_i or in_j:
                x = 0.5 * (P[k] + Qt[k])
                hits.append((i, int(J[k]), "crossing" if in_i and in_j else "T-junction",
                             [x] if in_i else [], [x] if in_j else []))
        for k in np.flatnonzero(par):
            q0, q1 = Q[k], Q[k] + D2[k]
            off = max(np.linalg.norm(np.cross(q0 - p, d1)),
                      np.linalg.norm(np.cross(q1 - p, d1))) / Li
            if off > tol:
                continue
            u0, u1 = (q0 - p) @ d1 / a, (q1 - p) @ d1 / a
            if (min(1.0, max(u0, u1)) - max(0.0, min(u0, u1))) * Li <= tol:
                continue                       # collinear, end to end
            inside_i = [q for q, u in ((q0, u0), (q1, u1))
                        if tol < u * Li < Li - tol]
            v0, v1 = (p - q0) @ D2[k] / c[k], (A1[i] - q0) @ D2[k] / c[k]
            inside_j = [q for q, v in ((p, v0), (A1[i], v1))
                        if tol < v * Lj[k] < Lj[k] - tol]
            hits.append((i, int(J[k]), "overlap", inside_i, inside_j))
    return hits


def line_defects(points, lines, tol):
    """{defect: count} of a point / line set — duplicated points (among
    the points referenced by a line), duplicated lines, zero-length lines,
    crossings, T-junctions and overlaps; empty when the set is clean."""
    X = np.asarray(points, dtype=float).reshape(-1, 3)
    lines = [(int(a), int(b)) for a, b in lines]
    used = sorted({i for ln in lines for i in ln})
    pool = PointPool(tol)
    merged = {i: pool.index(X[i]) for i in used}
    out = {"duplicate points": len(used) - len(pool.pts),
           "zero-length lines": sum(merged[a] == merged[b] for a, b in lines)}
    keys = [frozenset((merged[a], merged[b])) for a, b in lines if merged[a] != merged[b]]
    out["duplicate lines"] = len(keys) - len(set(keys))
    for _, _, kind, _, _ in segment_hits(X[[a for a, _ in lines]],
                                         X[[b for _, b in lines]], tol):
        out[kind] = out.get(kind, 0) + 1
    return {k: v for k, v in out.items() if v}


def planarize_lines(points, lines, tol):
    """(points, lines) of the same line set without duplicated points or
    lines, every line split at each point lying inside it — a crossing
    gets a new point, a T-junction or overlap the touching end point.
    Only points referenced by a line are kept."""
    X = np.asarray(points, dtype=float).reshape(-1, 3)
    pool = PointPool(tol)
    segs = {}
    for a, b in lines:
        ia, ib = pool.index(X[int(a)]), pool.index(X[int(b)])
        if ia != ib:
            segs.setdefault(frozenset((ia, ib)), (ia, ib))
    segs = list(segs.values())
    P = np.asarray(pool.pts)
    A0, A1 = P[[a for a, _ in segs]], P[[b for _, b in segs]]
    inner = [[] for _ in segs]
    for i, j, _, pts_i, pts_j in segment_hits(A0, A1, tol):
        inner[i] += [pool.index(x) for x in pts_i]
        inner[j] += [pool.index(x) for x in pts_j]

    P = np.asarray(pool.pts)
    out = {}
    for (a, b), extra in zip(segs, inner):
        d = P[b] - P[a]
        chain = sorted({a, b, *extra}, key=lambda k: (P[k] - P[a]) @ d)
        for u, v in zip(chain[:-1], chain[1:]):
            if u != v:
                out.setdefault(frozenset((u, v)), (u, v))
    used = sorted({k for ln in out.values() for k in ln})
    remap = {old: new for new, old in enumerate(used)}
    return P[used], [[remap[u], remap[v]] for u, v in out.values()]


def clean_loop(loop):
    """*loop* without repeated points and zero-width spikes (a, b, a)."""
    loop = list(loop)
    changed = True
    while changed and len(loop) > 2:
        changed = False
        n = len(loop)
        for k in range(n):
            if loop[k] == loop[(k + 1) % n]:
                del loop[k]
                changed = True
                break
            if loop[k] == loop[(k + 2) % n]:
                for i in sorted({(k + 1) % n, (k + 2) % n}, reverse=True):
                    del loop[i]
                changed = True
                break
    return loop


def insert_edge_points(X, loops, tol, candidates=None):
    """*loops* (index lists into *X*) with every candidate point lying
    inside one of their edges inserted there, in order along the edge, so
    two faces sharing an edge share its subdivision.  *candidates*
    defaults to the points used by the loops."""
    X = np.asarray(X, dtype=float)
    cand = (np.asarray(sorted({i for lp in loops for i in lp}))
            if candidates is None else np.asarray(candidates, dtype=int))
    Xc = X[cand]
    on_edge = {}

    def inner_points(i, j):
        key = (min(i, j), max(i, j))
        if key not in on_edge:
            p0, v = X[key[0]], X[key[1]] - X[key[0]]
            L2 = v @ v
            t = (Xc - p0) @ v / L2
            dist = np.linalg.norm(Xc - p0 - t[:, None] * v, axis=1)
            eps = tol / np.sqrt(L2)
            hit = (t > eps) & (t < 1.0 - eps) & (dist <= tol)
            on_edge[key] = cand[hit][np.argsort(t[hit])].tolist()
        pts = on_edge[key]
        return pts if i == key[0] else pts[::-1]

    out = []
    for loop in loops:
        full = []
        for k, i in enumerate(loop):
            j = loop[(k + 1) % len(loop)]
            if i == j:
                continue
            full.append(i)
            full.extend(inner_points(i, j))
        out.append(clean_loop(full))
    return out
