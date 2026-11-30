"""Isotropic, graded triangles of a plan region: the plan mesh of the "tri" plan (TET10, Gmsh-like) and of the graded bolt patches.

User, 29 Nov 2026: "the parametrized mesh should look like similar the tetmesh from gmesh, it was well organized" (Gmsh was removed on
27 Nov 2026, user: "Remove Gmsh, we will not use it": so the look, not the program) and "remove the O ring, it is destroying the mesh".

triangulate(region, segs, h, fixed=(), points=()) meshes a polygon (shapely, holes allowed) in triangles of size h(x):

  lines     the boundary rings of the region, the constraint segments ``segs`` (the plan lines inside it) and the ``fixed`` segments
            (imported element edges: never divided), noded at their crossings (shapely unary_union) and at ``points``
  division  every free piece divided into n = max(1, round(int ds / h)) parts, the nodes placed by equal shares of int ds / h,
            averaged from both ends (the division of a piece and of its mirror image coincide: the symmetric plan, conforming_mesh)
  interior  a triangular lattice of spacing min h / 2, thinned greedily from the finest size up: a point is kept when no kept point
            or line node lies within 0.78 h of it (random sequential packing of discs gives the density of the equilateral mesh of
            edge h at that radius) and it lies at least 0.5 h from every line
  smoothing the spring smoothing of DistMesh (Persson & Strang, SIAM Review 46, 2004): bars of length L pushed towards
            L0 = 1.2 h(mid) sqrt(sum L^2 / sum h^2) (repulsive only), the line nodes fixed; a move that leaves the region or comes
            within 0.35 h of a line is not taken; 40 rounds, each on a new triangulation
  triangles the Delaunay triangulation (scipy, Qhull) with every line piece recovered as an edge (the triangles a missing piece
            crosses removed, the two halves of the hole cut into triangles by ear clipping: a constrained triangulation), the
            triangles outside the region dropped (centroid test; every boundary piece is an edge, so the test is exact)

Returns dict(P (n, 2), T (m, 3) counter-clockwise, fixed (node ids on lines), angle_min_deg, n_lines)."""
from __future__ import annotations

import math

import numpy as np

#: the grid the lines are noded on [mm] (shapely unary_union grid_size)
GRID = 1e-10
#: a free line within FIX_TOL [mm] of a fixed edge yields to it; an end within SNAP_NODE [mm] of a fixed node moves onto it
FIX_TOL, SNAP_NODE = 1e-4, 1e-2
#: the spring smoothing: rounds, step, the bar scale of DistMesh
N_SMOOTH, DT, F_SCALE = 40, 0.2, 1.2
#: the interior points: thinning radius and the distances kept from the lines (initial, during smoothing), in units of h
R_THIN, D_LINE, D_LINE_MOVE = 0.78, 0.5, 0.35


def size_field(l_e, centres=(), h0=None, r0=0.0, grad=0.4):
    """h(P) = min(l_e, h0 + grad (d - r0)), d the distance to the nearest centre (the bolt axes in plan); l_e everywhere without
    centres. ``grad`` 0.4: from the hole edge h grows by 0.4 mm per mm (Gmsh's default size from points grows linearly too)."""
    C = np.asarray(centres, float).reshape(-1, 2)
    l_e = float(l_e)

    def h(P):
        P = np.atleast_2d(np.asarray(P, float))
        if not len(C) or h0 is None:
            return np.full(len(P), l_e)
        d = np.sqrt(((P[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
        return np.minimum(l_e, float(h0) + grad * np.maximum(d - r0, 0.0))
    h.l_e, h.centres, h.h0, h.r0, h.grad = l_e, C, h0, r0, grad
    return h


def _key(p, digits=9):
    return (round(float(p[0]), digits), round(float(p[1]), digits))


def _orient(a, b, c):
    return (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])


def _seg_dist(P, A, B, each=False):
    """Distance from every point P (n, 2) to the nearest segment A-B (m, 2); chunked. ``each``: the (m,) distances of the one point P
    to every segment."""
    if each:
        D = B - A
        t = np.clip(((P[0] - A) * D).sum(axis=1) / np.maximum((D ** 2).sum(axis=1), 1e-300), 0.0, 1.0)
        return np.linalg.norm(A + t[:, None] * D - P[0], axis=1)
    out = np.full(len(P), np.inf)
    if not len(A):
        return out
    D = B - A
    L2 = np.maximum((D ** 2).sum(axis=1), 1e-300)
    for s in range(0, len(P), 2048):
        Q = P[s:s + 2048]
        t = np.clip(((Q[:, None, :] - A[None]) * D[None]).sum(axis=2) / L2[None], 0.0, 1.0)
        X = A[None] + t[..., None] * D[None]
        out[s:s + 2048] = np.sqrt(((Q[:, None, :] - X) ** 2).sum(axis=2)).min(axis=1)
    return out


def _pieces(region, segs, fixed, points, tol):
    """The noded line pieces: [(a, b, is_fixed)] (2-D points)."""
    import shapely
    from shapely.geometry import LineString, Point
    lines = []
    F = [(np.asarray(a, float)[:2], np.asarray(b, float)[:2]) for a, b in fixed]
    free = []
    parts = [region] if region.geom_type == "Polygon" else [g for g in getattr(region, "geoms", []) if g.geom_type == "Polygon"]
    for ring in [r_ for g in parts for r_ in (g.exterior, *g.interiors)]:   # a multi-part region: its parts noded together
        C = np.asarray(ring.coords, float)
        free += [(C[k], C[k + 1]) for k in range(len(C) - 1)]
    free += [(np.asarray(a, float)[:2], np.asarray(b, float)[:2]) for a, b in segs]
    free = [(a, b) for a, b in free if np.linalg.norm(a - b) > tol]
    if F:
        # free lines yield to the fixed edges (imported element edges, never divided): the parts of a free line within FIX_TOL of
        # the fixed chain are dropped (a polygon side or a plan line 1e-9 .. 5e-5 mm off the imported edges, from the shapely
        # difference and the module geometry, must not cut them), and an end left near the chain moves to its nearest fixed node
        from shapely.geometry import MultiLineString
        Fm = MultiLineString([[a, b] for a, b in F])
        Fb = Fm.buffer(FIX_TOL)
        FN = np.array([p for ab in F for p in ab])
        kept = []
        for a, b in free:
            g = LineString([a, b]).difference(Fb)
            for q in ([g] if g.geom_type == "LineString" else [x for x in getattr(g, "geoms", []) if x.geom_type == "LineString"]):
                Cq = np.asarray(q.coords, float)
                if len(Cq) < 2 or np.linalg.norm(Cq[-1] - Cq[0]) <= 10 * FIX_TOL:
                    continue
                ends = []
                for e_ in (Cq[0], Cq[-1]):
                    if Fm.distance(Point(*e_)) < 2 * FIX_TOL:
                        k = int(np.argmin(np.linalg.norm(FN - e_, axis=1)))
                        e_ = FN[k].copy() if np.linalg.norm(FN[k] - e_) < SNAP_NODE else np.asarray(Fm.interpolate(Fm.project(Point(*e_))).coords[0])
                    ends.append(np.asarray(e_, float))
                if np.linalg.norm(ends[1] - ends[0]) > tol:
                    kept.append((ends[0], ends[1]))
        free = kept
    lines += [LineString([a, b]) for a, b in free]
    lines += [LineString([a, b]) for a, b in F if np.linalg.norm(a - b) > tol]
    g = shapely.union_all(lines, grid_size=GRID)                            # noded on a grid: a line and its image 1e-12 apart are one
    geoms = [g] if g.geom_type == "LineString" else list(getattr(g, "geoms", []))
    raw = []
    for ln in geoms:
        C = np.asarray(ln.coords, float)
        raw += [(C[k], C[k + 1]) for k in range(len(C) - 1) if np.linalg.norm(C[k + 1] - C[k]) > tol]
    # the given points split the pieces they lie on
    for p in points:
        p = np.asarray(p, float)[:2]
        nxt = []
        for a, b in raw:
            ab = b - a
            t = float((p - a) @ ab / (ab @ ab))
            if tol < t * math.sqrt(ab @ ab) < math.sqrt(ab @ ab) - tol and abs(_orient(a, b, p)) / math.sqrt(ab @ ab) < tol:
                nxt += [(a, p.copy()), (p.copy(), b)]
            else:
                nxt.append((a, b))
        raw = nxt
    out = []
    for a, b in raw:
        m = 0.5 * (a + b)
        fx = any(abs(_orient(fa, fb, a)) <= tol * np.linalg.norm(fb - fa) and abs(_orient(fa, fb, b)) <= tol * np.linalg.norm(fb - fa)
                 and LineString([fa, fb]).distance(Point(*m)) < tol for fa, fb in F)
        out.append((a, b, fx))
    return out


def _divide(a, b, h, n_samples=65):
    """The interior nodes of the piece a-b: n = max(1, round(int ds / h)) parts of equal int ds / h, averaged from both ends."""
    s = np.linspace(0.0, 1.0, n_samples)
    X = a[None] + s[:, None] * (b - a)[None]
    w = 1.0 / h(X)
    L = float(np.linalg.norm(b - a))
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(s) * L)])
    n = max(1, int(round(cum[-1])))
    if n == 1:
        return []
    lev = cum[-1] * np.arange(1, n) / n
    t_f = np.interp(lev, cum, s)
    cum_b = cum[-1] - cum[::-1]                                       # from b
    t_b = 1.0 - np.interp(lev, cum_b, s)[::-1]
    t = 0.5 * (t_f + t_b)
    return [a + ti * (b - a) for ti in t]


def _delaunay(P):
    from scipy.spatial import Delaunay
    T = Delaunay(P).simplices.astype(int)
    neg = _orient(P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]) < 0
    T[neg] = T[neg][:, [0, 2, 1]]
    return T


def _ear_clip(P, poly):
    """Triangles of the simple polygon ``poly`` (node ids, any orientation), ears with the largest smallest angle first."""
    V = list(poly)
    if sum(_orient(P[V[0]], P[V[k]], P[V[k + 1]]) for k in range(1, len(V) - 1)) < 0:
        V = V[::-1]
    out = []
    guard = 0
    while len(V) > 3 and guard < 10 * len(poly):
        guard += 1
        best = None
        for k in range(len(V)):
            a, b, c = V[k - 1], V[k], V[(k + 1) % len(V)]
            if _orient(P[a], P[b], P[c]) <= 1e-12:
                continue
            if any(_orient(P[a], P[b], P[q]) > 0 and _orient(P[b], P[c], P[q]) > 0 and _orient(P[c], P[a], P[q]) > 0
                   for q in V if q not in (a, b, c)):
                continue
            ang = []
            for u, v, w in ((a, b, c), (b, c, a), (c, a, b)):
                x, y = P[v] - P[u], P[w] - P[u]
                ang.append(math.acos(max(-1.0, min(1.0, float(x @ y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-300)))))
            if best is None or min(ang) > best[0]:
                best = (min(ang), k)
        if best is None:
            raise ValueError("plan_tri: a cavity could not be cut into triangles")
        k = best[1]
        out.append([V[k - 1], V[k], V[(k + 1) % len(V)]])
        del V[k]
    if _orient(P[V[0]], P[V[1]], P[V[2]]) ** 2 <= 1e-24:
        raise ValueError("plan_tri: a cavity left a flat triangle")
    out.append(V[:3])
    return out


def _recover(P, T, a, b):
    """The edge a-b made an edge of T: the triangles it crosses removed and both halves cut by ear clipping."""
    E = np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    tri = np.tile(np.arange(len(T)), 3)
    pa, pb = P[a], P[b]
    p, q = P[E[:, 0]], P[E[:, 1]]
    o1, o2 = _orient(pa, pb, p), _orient(pa, pb, q)
    o3, o4 = _orient(p, q, pa), _orient(p, q, pb)
    ok = (E[:, 0] != a) & (E[:, 0] != b) & (E[:, 1] != a) & (E[:, 1] != b)
    cross = ok & (o1 * o2 < 0) & (o3 * o4 < 0)
    hit = np.unique(tri[cross])
    if not len(hit):
        raise ValueError(f"plan_tri: the line piece {pa}-{pb} is no edge and crosses none (a node lies on it)")
    cnt = {}
    for t in T[hit]:
        for i in range(3):
            e = (int(t[i]), int(t[(i + 1) % 3]))
            cnt[(min(e), max(e))] = cnt.get((min(e), max(e)), []) + [e]
    bnd = [v[0] for v in cnt.values() if len(v) == 1]
    nxt = {x: y for x, y in bnd}
    loop = [a]
    while True:
        y = nxt[loop[-1]]
        if y == a:
            break
        loop.append(y)
        if len(loop) > len(bnd):
            raise ValueError("plan_tri: the cavity of a missing line piece is not one loop")
    k = loop.index(b)
    left, right = loop[:k + 1], loop[k:] + [a]
    new = _ear_clip(P, left) + _ear_clip(P, right)
    keep = np.setdiff1d(np.arange(len(T)), hit)
    T2 = np.vstack([T[keep], np.array(new, int)])
    neg = _orient(P[T2[:, 0]], P[T2[:, 1]], P[T2[:, 2]]) < 0
    T2[neg] = T2[neg][:, [0, 2, 1]]
    return T2


def _on_piece(P, i, j, tol=1e-6):
    """The nodes lying on the piece i-j (inside it, within tol), ordered from i."""
    a, b = P[i], P[j]
    d = b - a
    L = float(np.linalg.norm(d))
    t = (P - a) @ d / (L * L)
    off = np.abs(_orient(a, b, P)) / L
    k = np.flatnonzero((off < tol) & (t * L > tol) & (t * L < L - tol))
    return k[np.argsort(t[k])]


def _edges(T):
    return {(min(int(x), int(y)), max(int(x), int(y))) for t in T for x, y in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}


def _delaunay_alive(P, alive):
    idx = np.flatnonzero(alive)
    return idx[_delaunay(P[idx])]


def _conform(P, mov, alive, lines, fixed_lines, max_rounds=40):
    """Every free line piece an edge of the Delaunay triangulation (a conforming Delaunay triangulation, Ruppert 1995): a missing
    piece loses the inner points inside its diametral circle, or else is split at its middle (a new line node); a node on a piece
    splits it. Fixed pieces (imported element edges) are never split: they are recovered afterwards (cdt). Returns P, mov, alive,
    lines, T."""
    lines = list(lines)
    for _ in range(max_rounds):
        T = _delaunay_alive(P, alive)
        have = _edges(T)
        miss = [(i, j) for i, j in lines if (min(i, j), max(i, j)) not in have]
        todo = False
        for i, j in miss:
            on = [k for k in _on_piece(P, i, j) if alive[k]]
            if on:
                lines.remove((i, j))
                ids = [i, *[int(k) for k in on], j]
                lines += list(zip(ids[:-1], ids[1:]))
                fixed_lines.update((min(a, b), max(a, b)) for a, b in zip(ids[:-1], ids[1:]) if (min(i, j), max(i, j)) in fixed_lines)
                todo = True
                continue
            if (min(i, j), max(i, j)) in fixed_lines:
                continue
            c, r = 0.5 * (P[i] + P[j]), 0.5 * float(np.linalg.norm(P[i] - P[j]))
            enc = np.flatnonzero(alive & mov & (np.linalg.norm(P - c, axis=1) < r * (1 + 1e-9)))
            if len(enc):
                alive[enc] = False
            else:
                P = np.vstack([P, c]); mov = np.r_[mov, False]; alive = np.r_[alive, True]
                k = len(P) - 1
                lines.remove((i, j)); lines += [(i, k), (k, j)]
            todo = True
        if not todo:
            return P, mov, alive, lines, T
    T = _delaunay_alive(P, alive)
    return P, mov, alive, lines, T


def cdt(P, lines, region, fixed_lines=(), mov=None, alive=None, far=()):
    """The constrained triangulation of the points P with every line piece (i, j) an edge, inside the region (shapely): free pieces
    by conforming Delaunay (_conform: new line nodes, inner points removed), fixed pieces recovered (the triangles they cross removed,
    both halves cut by ear clipping). Returns P, T, lines, alive."""
    import shapely
    mov = np.zeros(len(P), bool) if mov is None else mov.copy()
    alive = np.ones(len(P), bool) if alive is None else alive.copy()
    fixed_lines = set(fixed_lines)
    P, mov, alive, lines, T = _conform(P, mov, alive, lines, fixed_lines)
    for _ in range(4):
        miss = [(i, j) for i, j in lines if (min(i, j), max(i, j)) not in _edges(T)]
        if not miss:
            break
        for i, j in miss:
            T = _recover(P, T, i, j)
    miss = [(i, j) for i, j in lines if (min(i, j), max(i, j)) not in _edges(T)]
    if miss:
        raise ValueError(f"plan_tri: {len(miss)} line pieces could not be made edges")
    far = np.asarray(list(far), int)
    if len(far):
        T = T[~np.isin(T, far).any(axis=1)]
    C = P[T].mean(axis=1)
    T = T[shapely.contains_xy(region.buffer(1e-9), C[:, 0], C[:, 1])]
    A = _orient(P[T[:, 0]], P[T[:, 1]], P[T[:, 2]])
    if (A <= 1e-12).any():
        raise ValueError(f"plan_tri: {(A <= 1e-12).sum()} flat triangles")
    return P, T, lines, alive


def triangulate(region, segs=(), h=None, fixed=(), points=(), tol=1e-7, smooth=N_SMOOTH):
    """See the module doc."""
    import shapely
    from scipy.spatial import cKDTree
    if h is None or not callable(h):
        h = size_field(h if h is not None else 1.0)
    pieces = _pieces(region, segs, fixed, points, tol)
    nodes, idx = [], {}
    MERGE = 1e-6                                                      # line nodes closer than this are one (a node and an image node)

    def nid(p):
        p = np.asarray(p, float)
        cx, cy = int(math.floor(p[0] / (10 * MERGE))), int(math.floor(p[1] / (10 * MERGE)))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for k in idx.get((cx + dx, cy + dy), ()):
                    if abs(nodes[k][0] - p[0]) <= MERGE and abs(nodes[k][1] - p[1]) <= MERGE:
                        return k
        idx.setdefault((cx, cy), []).append(len(nodes))
        nodes.append(p.copy())
        return len(nodes) - 1
    lines, fixed_lines = [], set()
    for a, b, fx in pieces:
        ids = [nid(a)] + ([] if fx else [nid(x) for x in _divide(a, b, h)]) + [nid(b)]
        new = [(min(i, j), max(i, j)) for i, j in zip(ids[:-1], ids[1:]) if i != j]
        lines += new
        if fx:
            fixed_lines.update(new)
    lines = sorted(set(lines))
    PB = np.array(nodes)
    nb = len(PB)
    A_l, B_l = PB[[i for i, _ in lines]], PB[[j for _, j in lines]]
    # interior points: a triangular lattice of spacing min h / 2, thinned from the finest size up
    x0, y0, x1, y1 = region.bounds
    gx_, gy_ = np.meshgrid(np.linspace(x0, x1, 17), np.linspace(y0, y1, 17))
    G = np.column_stack([gx_.ravel(), gy_.ravel()])
    hmin = float(min(h(G).min(), h(PB).min()))
    sp = max(0.5 * hmin, 1e-3 * max(x1 - x0, y1 - y0))
    ny = int(math.ceil((y1 - y0) / (sp * math.sqrt(3) / 2))) + 1
    nx = int(math.ceil((x1 - x0) / sp)) + 2
    jj, ii = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    Cand = np.column_stack([(x0 + (ii + 0.5 * (jj % 2)) * sp).ravel(), (y0 + jj * sp * math.sqrt(3) / 2).ravel()])
    Cand = Cand[shapely.contains_xy(region, Cand[:, 0], Cand[:, 1])]
    hc = h(Cand) if len(Cand) else np.zeros(0)
    if len(Cand):
        far = _seg_dist(Cand, A_l, B_l) >= D_LINE * hc
        Cand, hc = Cand[far], hc[far]
    order = np.lexsort((Cand[:, 0], Cand[:, 1], np.round(hc, 6))) if len(Cand) else np.zeros(0, int)
    cell = max(R_THIN * float(h.l_e) if hasattr(h, "l_e") else R_THIN * float(hc.max() if len(hc) else 1.0), sp)
    grid = {}
    for i, p in enumerate(PB):
        grid.setdefault((int(p[0] // cell), int(p[1] // cell)), []).append(p)
    kept = []
    for k in order:
        p, r = Cand[k], R_THIN * hc[k]
        gx, gy = int(p[0] // cell), int(p[1] // cell)
        ok = True
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for q in grid.get((gx + dx, gy + dy), ()):
                    if (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 < r * r:
                        ok = False
                        break
                if not ok:
                    break
            if not ok:
                break
        if ok:
            kept.append(p)
            grid.setdefault((gx, gy), []).append(p)
    P = np.vstack([PB, np.array(kept).reshape(-1, 2)])
    free = np.arange(nb, len(P))
    for _ in range(int(smooth) if len(free) else 0):
        T = _delaunay(P)                                              # the bars of the smoothing (the lines need not be edges here)
        Cc = P[T].mean(axis=1)
        T = T[shapely.contains_xy(region, Cc[:, 0], Cc[:, 1])]
        E = np.unique(np.sort(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1), axis=0)
        vec = P[E[:, 0]] - P[E[:, 1]]
        L = np.sqrt((vec ** 2).sum(axis=1))
        hb = h(0.5 * (P[E[:, 0]] + P[E[:, 1]]))
        L0 = hb * F_SCALE * math.sqrt((L ** 2).sum() / (hb ** 2).sum())
        Fb = np.maximum(L0 - L, 0.0) / np.maximum(L, 1e-300)
        Fv = Fb[:, None] * vec
        Ft = np.zeros_like(P)
        np.add.at(Ft, E[:, 0], Fv)
        np.add.at(Ft, E[:, 1], -Fv)
        Ft[:nb] = 0.0
        Pn = P + DT * Ft
        moved = free[np.abs(Ft[free]).sum(axis=1) > 0]
        if not len(moved):
            break
        Q = Pn[moved]
        ok = shapely.contains_xy(region, Q[:, 0], Q[:, 1]) & (_seg_dist(Q, A_l, B_l) >= D_LINE_MOVE * h(Q))
        P[moved[ok]] = Q[ok]
        if (DT * np.sqrt((Ft[moved[ok]] ** 2).sum(axis=1)) / h(P[moved[ok]])).max(initial=0.0) < 1e-3:
            break
    # four far points: the region's boundary is then never the hull of the points (Qhull would close a nearly straight boundary run
    # with a flat triangle, which the tilt of the columns turns over); every triangle on them lies outside and is dropped (cdt)
    x0, y0, x1, y1 = region.bounds
    W = 3.0 * max(x1 - x0, y1 - y0)
    far_pts = np.array([[x0 - W, y0 - W], [x1 + W, y0 - W], [x1 + W, y1 + W], [x0 - W, y1 + W]])
    n_real = len(P)
    P = np.vstack([P, far_pts])
    mov = np.zeros(len(P), bool); mov[nb:n_real] = True
    P, T, lines, alive = cdt(P, lines, region, fixed_lines, mov=mov, far=range(n_real, n_real + 4))
    used = np.unique(T)
    m = -np.ones(len(P), int)
    m[used] = np.arange(len(used))
    P, T = P[used], m[T]
    ang = _angles(P, T)
    return dict(P=P, T=T, fixed=np.array([m[i] for i in range(nb) if m[i] >= 0], int), angle_min_deg=float(np.degrees(ang.min())) if len(ang) else 0.0,
                n_lines=len(lines), lines=[(int(m[i]), int(m[j])) for i, j in lines if m[i] >= 0 and m[j] >= 0])


def _angles(P, T):
    if not len(T):
        return np.zeros(0)
    X = P[T]
    out = []
    for i in range(3):
        u, v = X[:, (i + 1) % 3] - X[:, i], X[:, (i + 2) % 3] - X[:, i]
        c = (u * v).sum(axis=1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1))
        out.append(np.arccos(np.clip(c, -1.0, 1.0)))
    return np.min(out, axis=0)


def quality(P, T):
    """Smallest angle, the radius ratio 2 r_in / r_out (1 for an equilateral triangle) and the edge lengths."""
    if not len(T):
        return dict(n=0)
    X = P[T]
    a = np.linalg.norm(X[:, 1] - X[:, 2], axis=1)
    b = np.linalg.norm(X[:, 2] - X[:, 0], axis=1)
    c = np.linalg.norm(X[:, 0] - X[:, 1], axis=1)
    s = 0.5 * (a + b + c)
    A = np.abs(_orient(X[:, 0], X[:, 1], X[:, 2])) / 2
    q = 2 * (A / s) / (a * b * c / (4 * A))
    ang = np.degrees(_angles(P, T))
    return dict(n=int(len(T)), angle_min_deg=float(ang.min()), angle_p5_deg=float(np.percentile(ang, 5)), q_min=float(q.min()),
                q_mean=float(q.mean()), edge_min=float(min(a.min(), b.min(), c.min())), edge_max=float(max(a.max(), b.max(), c.max())))
