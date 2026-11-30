"""Matched joint of a bolted waterbomb assembly (10_JP_TailoredMesh, increment 2): the contact facets of two modules meshed node
for node alike, and their contact enforced without a fitted stiffness.

The case key ``joint`` chooses it (user, 28 Nov 2026: "you dont need to do like atena, you need to create and develop a new mesh
that suits the waterbomb module and the NVidia development"); without the key, or with "interface", every run is as before
(node-to-surface interface rows with K_nn = penalty E / h).

    "joint": "matched"

Why the nodes can match.  In the assembly facet IV of module j lies in the plane of facet VII of module i (the flap map T of
TMSEB._flap_involution carries one onto the other), so two touching facets are coplanar to 1e-11 mm (WB1.0 quarter, measured).
The swept mesher puts every node of a face on the plane of that face, above its plan node.  Two bodies whose contact faces have
the same plan nodes on the same plane therefore have the same 3-D nodes there.  The plan meshes of two bodies are built apart
(each body in its own frame), so this module makes them agree on the contact region R = facet_i (cap) facet_j:

  regions   R of every touching pair (the overlap of the two facet polygons in their common plane); a pair on a vertical wall
            (step walls, a few mm^2) has no plan and is not matched: its rows stay node to surface, with the same contact law
  colours   the bodies split into masters and slaves (two colours of the contact graph; on the WB1.0 quarter the corner module
            is the master, the four pieces under and over it the slaves); a master is meshed first, with the boundary of every R
            as plan lines (so its quads tile R), a slave then takes the master's quads of R as its own plan cells, one element
            edge each (``prescribed`` counts of 1), so its Quad9 faces on R are the master's faces node for node
  bolt holes the O-grid of a hole is registered on the contact plane (the square and its rings centred where the axis pierces
            the contact plane, the same in both plates), its ring columns run along the axis and its blend columns along the
            affine blend of the axis and the vertical, so the rings of the two plates meet on the contact plane
  check     the distance from every slave node of R to the nearest master node of R (``mismatch``), and the node pairs

The contact on the matched pairs (MatchedContact): one row per node pair, gap g = (u_m - u_s) . n_s (n_s the outward normal of
the slave facet), weight w = the Gauss-Lobatto (nodal) quadrature weight of the Quad9 faces at the node, sum over the faces that
hold it (positive, unlike Quad8).  The contact pressure is lambda >= 0 [MPa], frictionless, no tension.  It is enforced by the
augmented Lagrangian (Uzawa) on a fixed pattern: the force of a row is w max(0, lambda + rho p), p = -g the overlap, rho = E / l_e
an augmentation (not a stiffness of the joint: at convergence p -> 0 whatever rho), the tangent w rho on the closed rows and 0
on the open ones, and every row stays in the matrix pattern whether open or closed.  After the Newton iterations of an increment
have converged, lambda <- max(0, lambda + rho p) and the iterations go on until the largest overlap is below ``tol_p`` (the
augment hook of nonlinear.solve).
"""
from __future__ import annotations

import math

import numpy as np

JOINTS = ("interface", "matched", "conforming")   # "conforming": fesolver/conforming_mesh.py (user, 29 Nov 2026: "i want conforming mesh all across the symmetric waterbomb")
LAST_CONTACT = None
WALL_NZ = 1e-3          # as swept_mesh.WALL_NZ: a facet with |n_z| below it is a wall (no plan)


def joint_of(case):
    j = str(case.get("joint", "interface"))
    if j not in JOINTS:
        raise ValueError(f"joint {j!r}: one of {JOINTS}")
    return j


def _frame(n):
    t = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(n, t); e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1)


def _facet_axes(n):
    """As swept_mesh._facet_axes: the axes of an O-grid square in the plane with normal n."""
    e1 = np.cross(n, [0.0, 0.0, 1.0])
    e1 = e1 / np.linalg.norm(e1) if np.linalg.norm(e1) > 1e-9 else np.array([1.0, 0.0, 0.0])
    return e1, np.cross(n, e1)


def _polys(g):
    if g.is_empty:
        return []
    if g.geom_type == "Polygon":
        return [g]
    return [q for q in getattr(g, "geoms", []) if q.geom_type == "Polygon"]


# ─── regions, colours, holes ─────────────────────────────────────────────────────────────────────

def contact_regions(solids, pairs, conforming=(), min_area=1.0):
    """(regions, walls): every touching pair of two bodies meshed apart, R the overlap of the two facets in their plane.
    region = dict(pair=(i, fi, j, fj), n (outward normal of facet fi), x0, e1, e2, poly2 (k, 2) ccw in (e1, e2), poly3 (k, 3),
    area); walls = the pairs on vertical facets (not matched)."""
    from shapely.geometry import Polygon
    from shapely.geometry.polygon import orient
    by = {s["index"]: s for s in solids}
    regions, walls = [], []
    for i, fi, j, fj in pairs:
        if frozenset((int(i), int(j))) in conforming:
            continue
        A, B = by[int(i)], by[int(j)]
        n = np.asarray(A["normals"][fi], float)
        if abs(n[2]) <= WALL_NZ:
            walls.append((int(i), int(fi), int(j), int(fj)))
            continue
        XA, XB = np.asarray(A["X"], float), np.asarray(B["X"], float)
        x0 = XA[A["faces"][fi][0]]
        e1, e2 = _frame(n)
        E = np.column_stack([e1, e2])
        PA, PB = (XA[A["faces"][fi]] - x0) @ E, (XB[B["faces"][fj]] - x0) @ E
        g = Polygon(PA).buffer(0).intersection(Polygon(PB).buffer(0))
        for q in _polys(g):
            if q.area < min_area:
                continue
            q = orient(q.simplify(1e-9), 1.0)
            P = np.asarray(q.exterior.coords, float)[:-1]
            regions.append(dict(pair=(int(i), int(fi), int(j), int(fj)), n=n, x0=x0, e1=e1, e2=e2, poly2=P, poly3=x0 + P @ E.T,
                                area=float(q.area)))
    return regions, walls


def colours(regions):
    """{body: 0 master / 1 slave}: two colours of the contact graph, the body with the most regions a master."""
    nb = {}
    for r in regions:
        i, _, j, _ = r["pair"]
        nb.setdefault(i, set()).add(j); nb.setdefault(j, set()).add(i)
    col = {}
    for s in sorted(nb, key=lambda k: (-len(nb[k]), k)):
        if s in col:
            continue
        col[s] = 0
        stack = [s]
        while stack:
            a = stack.pop()
            for b in nb[a]:
                if b not in col:
                    col[b] = 1 - col[a]; stack.append(b)
                elif col[b] == col[a]:
                    raise ValueError(f"matched joint: bodies {a} and {b} touch and got the same colour; the contact graph is not "
                                     "two-coloured (three bodies touch in a ring), the master/slave meshing needs two colours")
    return col


def _in_poly(P, q):
    from shapely.geometry import Point, Polygon
    return Polygon(P).contains(Point(*q))


def _poly_room(P, q):
    """Distance of q (2,) to the boundary of the polygon P (k, 2), negative outside."""
    from shapely.geometry import Point, Polygon
    pg = Polygon(P)
    d = pg.exterior.distance(Point(*q))
    return d if pg.contains(Point(*q)) else -d


def register_holes(solids, regions, margin=1.05):
    """The O-grid of every bolt hole that crosses a region, registered on the contact plane: h["matched"] = dict(cs, w, e1, e2)
    (global frame) for the hole of each of the two plates.  cs = where the axis pierces the contact plane; e1, e2 the axes of
    swept_mesh._facet_axes for the downward normal (the lower faces of both plates); w the half width: the square holds the
    head circle r_head where the axis leaves the far face of either plate (its in-plane offset from cs is the thickness times
    the slope between the axis and the vertical), times ``margin`` with the 1.15 of swept_mesh for the blend.  Returns a list
    of dict(bolt, region, cs, w, room) for the report."""
    by = {s["index"]: s for s in solids}
    out = []
    holes = {}
    for s in solids:
        for k, h in enumerate(s.get("holes") or []):
            if h.get("bolt") is not None:
                holes.setdefault(int(h["bolt"]), []).append((s["index"], k, h))
    for bolt, hs in sorted(holes.items()):
        if len(hs) != 2:
            continue
        (a, _, ha), (b, _, hb) = hs
        p0, p1 = np.asarray(ha["p0"], float), np.asarray(ha["p1"], float)
        u = (p1 - p0) / np.linalg.norm(p1 - p0)
        hit = None
        for ri, r in enumerate(regions):
            i, _, j, _ = r["pair"]
            if {i, j} != {a, b}:
                continue
            den = r["n"] @ u
            if abs(den) < 1e-9:
                continue
            cs = p0 + ((r["x0"] - p0) @ r["n"]) / den * u
            q = (cs - r["x0"]) @ np.column_stack([r["e1"], r["e2"]])
            if _in_poly(r["poly2"], q):
                hit = (ri, cs, q)
                break
        if hit is None:
            continue
        ri, cs, q = hit
        r = regions[ri]
        n_dn = r["n"] if r["n"][2] < 0 else -r["n"]
        e1, e2 = _facet_axes(n_dn)
        rr, rh = float(ha["r"]), float(ha.get("r_head") or 0.0)
        far = 0.0
        for m in (a, b):                                          # the in-plane offset of the axis on the far face of each plate
            S = by[m]
            ts = []
            for fi, f in enumerate(S["faces"]):
                nf = np.asarray(S["normals"][fi], float)
                if abs(abs(nf @ u) - 1) > 1e-3:
                    continue
                d = (np.asarray(S["X"], float)[f[0]] - cs) @ nf
                if abs(d) > 1e-6:
                    ts.append(abs(d))
            t_n = min(ts) if ts else 0.0
            ez = np.array([0.0, 0.0, 1.0])
            lam_z = t_n / abs(n_dn[2])
            far = max(far, float(np.linalg.norm(lam_z * ez - t_n * np.sign(ez @ u) * u - ((lam_z * ez - t_n * np.sign(ez @ u) * u) @ n_dn) * n_dn)))
        w0 = max(3.0 * rr, 1.5 * rh) if rh else 3.0 * rr
        need = 1.15 * max(rr, rh) + far
        w = max(w0, margin * need)
        room = _poly_room(r["poly2"], q)
        for (m, k, h) in hs:
            h["matched"] = dict(cs=cs.copy(), w=float(w), e1=e1.copy(), e2=e2.copy(), region=ri)
        out.append(dict(bolt=bolt, bodies=(a, b), region=ri, cs=cs, w=float(w), far=far, room=float(room), fits=bool(math.sqrt(2) * w < room)))
    return out


# ─── the matched mesh ────────────────────────────────────────────────────────────────────────────

def _region_basis(r):
    return np.column_stack([r["e1"], r["e2"]])


def _inside(r, X, tol=1e-6):
    """Which of the points X (k, 3) lie in the region r (in its plane, on its polygon or inside)."""
    from shapely.geometry import Point, Polygon
    pg = Polygon(r["poly2"]).buffer(tol)
    Q = (np.asarray(X, float) - r["x0"]) @ _region_basis(r)
    return np.array([pg.contains(Point(*q)) for q in Q], bool)


def _square(h):
    m = h["matched"]
    return np.array([m["cs"] + m["w"] * (a * m["e1"] + b * m["e2"]) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def _facet_of(r, body):
    i, fi, j, fj = r["pair"]
    return fi if body == i else fj


def mesh_assembly_matched(solids, l_e, tol=1e-3, log=None, **kw):
    """The swept mesh of an assembly with matched contact facets (see the module doc): the masters meshed first with the region
    boundaries as plan lines, the slaves with the masters' quads of every region as their plan cells (one element edge each),
    then the whole assembly once more with these lines (every body meshed as in mesh_assembly_swept, the masters as in the first
    pass).  ``kw`` as mesh_assembly_swept (n_layers, planes, hole_size, webs, sweep, tips, element).  The mesh carries
    ``joint`` = dict(regions, walls, colours, holes, pairs, mismatch, ...) for the contact (matched_rows)."""
    import time
    from .geometry import touching_facets
    from .swept_mesh import mesh_assembly_swept, web_hosts
    log = log or (lambda *a, **k: None)
    t0 = time.time()
    # the facets of the flat assembly coincide to 1e-11 mm: the plan tolerance of the matched joint is at most 1e-3 mm (run.mesh_tol
    # gives 0.05 for the tested stacking, where vertices of the master's quads 0.05 mm apart would merge and split an imported edge)
    tol = min(float(tol), 1e-3)
    if str(kw.get("element", "HEX20")).upper() != "HEX27":
        raise ValueError("joint 'matched' is built on the Quad9 faces of the Hex27 (positive nodal weights): use the element HEX27 "
                         "(mesh_profile 'tailored')")
    if kw.get("sweep", "vertical") != "vertical":
        raise ValueError("joint 'matched' needs the vertical sweep (the plan nodes of a contact face are its nodes)")
    from .swept_mesh import _placement
    tilted = [s["index"] for s in solids if _placement(s)[0] is not None]
    if tilted:
        # (28 Nov 2026) WB1.0 as recorded is curved a little (c 0.0149 mm above the flat c = a (1 - sin g) / cos^2 g): its pieces are
        # placed turned by 6.5e-5 to 1.3e-4 rad about x, each meshed in its own frame, and the lines of two touching bodies that
        # coincide on the flat module lie 2e-3 mm apart in plan; the master's arrangement then has sliver cells (inverted elements)
        raise ValueError(f"joint 'matched': bodies {tilted} are placed tilted (a curved module, c != c_flat); the matched joint is built "
                         "for coincident facets: use the flat c (geometry.flat_c(a, gamma))")
    solids = [dict(s, holes=[dict(h) for h in s.get("holes") or []]) for s in solids]
    by = {s["index"]: s for s in solids}
    host = web_hosts(solids, tol)
    conforming = {frozenset((w, m)) for w, m in host.items()}
    pairs = touching_facets(solids)
    regions, walls = contact_regions(solids, pairs, conforming)
    col = colours(regions)
    holes = register_holes(solids, regions)
    bad = [o for o in holes if not o["fits"]]
    if bad:
        raise ValueError(f"joint 'matched': the O-grid square of bolt(s) {[o['bolt'] for o in bad]} does not fit in its contact region")
    masters = sorted(k for k, c in col.items() if c == 0)
    slaves = sorted(k for k, c in col.items() if c == 1)
    for k in slaves:                                              # a slave's O-grid square is surrounded by the master's quads: no cut lines
        for h in by[k].get("holes") or []:
            if h.get("matched"):
                h["matched"] = dict(h["matched"], cuts=False)
    for s in solids:                                              # every body: the boundaries of its regions as plan lines
        segs = []
        for r in regions:
            if s["index"] in (r["pair"][0], r["pair"][2]):
                P = r["poly3"]
                segs += [(P[k].copy(), P[(k + 1) % len(P)].copy()) for k in range(len(P))]
        if segs:
            s["joint_segs"] = segs
    webs_of = {}
    for w, m in host.items():
        webs_of.setdefault(m, []).append(by[w])
    n_touch = 0
    for r in regions:                                             # the slave's own lines on R (and where they touch it): the master's too
        i, _, j, _ = r["pair"]
        m, s = (i, j) if col[i] == 0 else (j, i)
        extra = _lines_on_region(by[s], webs_of.get(s, []), r, near=l_e)
        by[m]["joint_segs"] = list(by[m].get("joint_segs") or []) + extra
        n_touch += len(extra)
    t1 = time.time()
    first = mesh_assembly_swept([by[m] for m in masters] + [w for m in masters for w in webs_of.get(m, [])], l_e, tol=tol, **kw)
    t_first = time.time() - t1
    prescribed = {}
    imported = {}
    for r in regions:
        i, _, j, _ = r["pair"]
        m, s = (i, j) if col[i] == 0 else (j, i)
        Q = np.asarray(first.facet_quads[(m, _facet_of(r, m))])
        X = first.nodes
        cen = X[Q[:, :4]].mean(axis=1)
        Q = Q[_inside(r, cen)]
        sq = [_square(h) for h in by[m].get("holes") or [] if h.get("matched") and h["matched"]["region"] == regions.index(r)]
        if sq:                                                    # the quads of the O-grid: the slave builds its own (the same rings)
            from shapely.geometry import Point, Polygon
            E = _region_basis(r)
            polys = [Polygon((S - r["x0"]) @ E) for S in sq]
            cq = (cen[_inside(r, cen)] - r["x0"]) @ E
            Q = Q[[not any(pg.contains(Point(*q)) for pg in polys) for q in cq]]
        edges = {}
        for q in Q:
            for a, b in ((q[0], q[1]), (q[1], q[2]), (q[2], q[3]), (q[3], q[0])):
                edges[(min(a, b), max(a, b))] = True
        segs = [(X[a].copy(), X[b].copy()) for a, b in edges if np.linalg.norm(X[a] - X[b]) > 10 * tol]   # not the collapsed edge of a wedge
        by[s]["joint_segs"] = list(by[s].get("joint_segs") or []) + segs
        by[s].setdefault("joint_keep", []).append(r["poly3"].copy())
        prescribed.setdefault(s, []).extend((a, b, 1) for a, b in segs)
        imported[regions.index(r)] = len(Q)
    t1 = time.time()
    mesh = mesh_assembly_swept(solids, l_e, tol=tol, prescribed=prescribed, **kw)
    t_full = time.time() - t1
    info = check_match(mesh, regions, col)
    mesh.joint = dict(regions=regions, walls=walls, colours=col, holes=holes, masters=masters, slaves=slaves, imported=imported,
                      seconds=dict(first=t_first, full=t_full, total=time.time() - t0), **info)
    log(f"matched joint: {len(regions)} contact regions ({len(walls)} wall pairs not matched), masters {masters}, slaves {slaves}, "
        f"{len(holes)} bolt O-grids registered on the contact planes; {info['n_pairs']} node pairs, mismatch {info['mismatch']:.2e} mm, "
        f"{info['unmatched']} slave nodes without a partner")
    return mesh


def _lines_on_region(s, caps, r, tol=1e-6, near=0.0):
    """The plan lines of the body s (its lower and upper faces and the floors of its caps, swept_mesh.plan_arrangement) that lie
    on the closed region r, lifted onto the contact plane in the global frame: the pieces inside R, and as zero-length segments
    the points where a line touches R's boundary.  The master takes them as plan lines, so every vertex the slave has on R is a
    node of the master's quads."""
    from shapely.geometry import LineString, Polygon
    from .swept_mesh import _classify, _localise, _placement, _segments_of
    A, b = _placement(s)
    loc = (lambda q: _localise(q, A, b)) if A is not None else (lambda q: q)
    sl = loc(s)
    low, up, _ = _classify(sl)
    segs = _segments_of(sl, low + up)
    for c in caps:
        cl = loc(c)
        segs += _segments_of(cl, _classify(cl)[0])
    Am = np.eye(3) if A is None else A
    bm = np.zeros(3) if A is None else b
    n_loc = r["n"] @ Am                                           # the contact plane in the body's frame
    x_loc = (r["x0"] - bm) @ Am
    E = _region_basis(r)
    pg = Polygon(r["poly2"])
    out = []

    def lift(p):
        z = x_loc[2] - (n_loc[0] * (p[0] - x_loc[0]) + n_loc[1] * (p[1] - x_loc[1])) / n_loc[2]
        return Am @ np.array([p[0], p[1], z]) + bm

    if near > 0:
        # a vertex of the slave close to R, outside it: its foot on R's boundary becomes a vertex of the master, so the slave's
        # cell between them has a node of the master opposite its vertex (a strip of the slave along R with one more vertex on
        # its far side than the master's edge has nodes cannot be divided as a transfinite patch)
        # (a foot within near / 4 of a corner of R or of a foot already taken is not taken: the master's quads would get needles)
        from shapely.geometry import Point
        from shapely.ops import nearest_points
        taken = [np.asarray(v, float) for v in r["poly2"]]
        for a, c in segs:
            for p in (a, c):
                p3 = lift(p)
                q = Point(*((p3 - r["x0"]) @ E))
                d = pg.exterior.distance(q)
                if d > 10 * tol and d < near and not pg.contains(q):
                    f = np.asarray(nearest_points(pg.exterior, q)[0].coords, float)[0]
                    if min(np.linalg.norm(f - t_) for t_ in taken) < 0.25 * near:
                        continue
                    taken.append(f)
                    p_ = r["x0"] + f @ E.T
                    out.append((p_, p_.copy()))
    for a, c in segs:
        A3, C3 = lift(a), lift(c)
        g = LineString([(A3 - r["x0"]) @ E, (C3 - r["x0"]) @ E]).intersection(pg)
        for q in ([g] if g.geom_type in ("LineString", "Point") else list(getattr(g, "geoms", []))):
            if q.is_empty:
                continue
            P = np.asarray(q.coords, float)
            if q.geom_type == "Point" or np.linalg.norm(P[-1] - P[0]) < tol:
                p3 = r["x0"] + P[0] @ E.T
                out.append((p3, p3.copy()))
            else:
                for k in range(len(P) - 1):
                    out.append((r["x0"] + P[k] @ E.T, r["x0"] + P[k + 1] @ E.T))
    return out


def check_match(mesh, regions, col, tol_pair=1e-6):
    """The node pairs of every region: each slave node of the slave facet's Quad9 faces in R and the nearest master node of the
    master facet's faces in R. Returns dict(pairs (k, 2) [slave, master], pair_region, mismatch (the largest distance over all
    slave nodes, mm), unmatched (slave nodes farther than tol_pair), per_region)."""
    from scipy.spatial import cKDTree
    X = np.asarray(mesh.nodes, float)
    out_p, out_r, per = [], [], []
    worst = 0.0
    unmatched = 0
    for ri, r in enumerate(regions):
        i, _, j, _ = r["pair"]
        m, s = (i, j) if col[i] == 0 else (j, i)
        Qm, nc = _faces_of(mesh, m, _facet_of(r, m))
        Qs, _ = _faces_of(mesh, s, _facet_of(r, s))
        Qm = Qm[_inside(r, X[Qm[:, :nc]].mean(axis=1))]
        Qs = Qs[_inside(r, X[Qs[:, :nc]].mean(axis=1))]
        nm, ns = np.unique(Qm), np.unique(Qs)
        d, k = cKDTree(X[nm]).query(X[ns])
        worst = max(worst, float(d.max()) if len(d) else 0.0)
        ok = d <= tol_pair
        unmatched += int((~ok).sum())
        out_p.append(np.column_stack([ns[ok], nm[k[ok]]]))
        out_r.append(np.full(int(ok.sum()), ri))
        per.append(dict(pair=r["pair"], slave_faces=len(Qs), master_faces=len(Qm), slave_nodes=len(ns), master_nodes=len(nm),
                        mismatch=float(d.max()) if len(d) else 0.0, unmatched=int((~ok).sum()),
                        area_slave=float(_q9_area(X, Qs) if nc == 4 else sum(tri6_weights(X, Qs).values())),
                        area_master=float(_q9_area(X, Qm) if nc == 4 else sum(tri6_weights(X, Qm).values())), area=r["area"]))
    P = np.vstack(out_p) if out_p else np.zeros((0, 2), int)
    return dict(pairs=P, pair_region=np.concatenate(out_r) if out_r else np.zeros(0, int), mismatch=worst, unmatched=unmatched,
                n_pairs=int(len(P)), per_region=per)


def _q9_area(X, Q):
    if not len(Q):
        return 0.0
    from .hex27 import quad9_areas
    return float(quad9_areas(X, np.asarray(Q)).sum())


# ─── the contact of the matched pairs: augmented Lagrangian on a fixed pattern ──────────────────

LOBATTO3 = np.array([1.0 / 3.0, 4.0 / 3.0, 1.0 / 3.0])          # Gauss-Lobatto (Simpson) weights at -1, 0, +1
#: collapsed Quad9 faces (wedges) weighted by int N_a dA (3 x 3 Gauss) instead of Gauss-Lobatto (29 Nov 2026); False: the rule of before
COLLAPSED_GAUSS = True


def lobatto_weights(X, quads):
    """{node: w} the nodal (Gauss-Lobatto 3 x 3) quadrature weights of Quad9 faces (VTK 28 order), summed over the faces: w_a =
    W(xi_a) W(eta_a) |dX/dxi x dX/deta| at the node a.  Positive on every face with a positive Jacobian (Quad8 consistent weights
    are negative at the corners); on an affine face they are int N_a dA, so a uniform pressure gives the consistent nodal forces."""
    from .hex27 import Q9NAT, quad9_shape
    quads = np.asarray(quads, int)
    _, dN = quad9_shape(Q9NAT)                                       # (9 points, 9 shapes, 2)
    Xq = np.asarray(X, float)[quads]                                 # (f, 9, 3)
    T = np.einsum("fai,paj->fpij", Xq, dN)                           # (f, point, 3, 2)
    J = np.linalg.norm(np.cross(T[..., 0], T[..., 1]), axis=-1)      # (f, 9)
    W = LOBATTO3[(Q9NAT[:, 0] + 1).astype(int)] * LOBATTO3[(Q9NAT[:, 1] + 1).astype(int)]
    w = J * W[None, :]
    if COLLAPSED_GAUSS:
        # a face of a wedge (a Quad9 collapsed at one corner: two corner ids alike) has J = 0 at the collapsed corner, so a node that is
        # the tip of all its faces got no weight (the graded holes, 29 Nov 2026, have many); there the weights are int N_a dA by 3 x 3
        # Gauss (the collapsed corner's two shapes summed on its node), positive and summing to the face area
        deg = np.array([len(set(q[:4].tolist())) < 4 for q in quads])
        if deg.any():
            g = np.sqrt(3.0 / 5.0)
            gp = np.array([[a, b] for a in (-g, 0.0, g) for b in (-g, 0.0, g)])
            gw = np.array([a * b for a in (5 / 9, 8 / 9, 5 / 9) for b in (5 / 9, 8 / 9, 5 / 9)])
            N, dNg = quad9_shape(gp)                                   # (9 points, 9 shapes), (9, 9, 2)
            Tg = np.einsum("fai,paj->fpij", Xq[deg], dNg)
            Jg = np.linalg.norm(np.cross(Tg[..., 0], Tg[..., 1]), axis=-1)          # (f, points)
            w[deg] = np.einsum("fp,p,pa->fa", Jg, gw, N)
    out = {}
    for f in range(len(quads)):
        for a in range(9):
            k = int(quads[f, a])
            out[k] = out.get(k, 0.0) + float(w[f, a])
    return out


class MatchedContact:
    """One-sided, frictionless contact by the augmented Lagrangian on a fixed set of rows (the interface of the matched joint;
    the API of nonlinear.Unilateral, so nonlinear.solve and fe_struct take it as one more member).

    Row i: the nodes ``nodes[i]`` with the vectors ``v[i, a]``, the overlap p_i = sum_a v_ia . u_a - g0_i (> 0: the two sides
    penetrate; a matched pair is the slave node with n_s and the master node with -n_s), the weight w_i [mm^2] (Gauss-Lobatto),
    the multiplier lambda_i >= 0 [MPa] (the contact pressure).  The row carries the force w_i max(0, lambda_i + rho p_i) [N] and the
    tangent w_i rho while lambda_i + rho p_i >= 0, else nothing; the rows never leave the pattern.  rho [MPa/mm] is the
    augmentation, not a property of the joint: ``augment`` sets lambda <- max(0, lambda + rho p) once the Newton iterations of an
    increment have converged, until no multiplier moves by more than rho tol_p (the overlap and the release below tol_p mm).

    Not converged in the production solver (one multiplier update, review B1, 29 Nov 2026); dropped by the user, not used
    (user, 29 Nov 2026: "drop the AL"). Kept unchanged behind its switches ("joint": "matched"; "interface_law": "rigid"), CPU only."""

    def __init__(self, n, nodes, v, w, rho, g0=None, ref=None, kind=None, tol_p=1e-4, max_aug=25):
        self.n = int(n)
        self.nodes = np.ascontiguousarray(nodes, dtype=np.int64)
        R, m = self.nodes.shape
        self.fi = (3 * np.maximum(self.nodes, 0)[:, :, None] + np.arange(3)[None, None, :]).reshape(R, 3 * m)
        self.fw = np.where(self.nodes[:, :, None] >= 0, np.asarray(v, float), 0.0).reshape(R, 3 * m)
        self.v = self.fw.reshape(R, m, 3)
        self.w = np.asarray(w, float)
        self.area = self.w
        self.rho = float(rho)
        self.kappa = self.rho * self.w                               # what the reports of Unilateral read
        self.g0 = np.zeros(R) if g0 is None else np.asarray(g0, float)
        self.lam = np.zeros(R)
        self.ref = ref if ref is not None else [("matched",)] * R
        self.kind = np.asarray(kind if kind is not None else ["contact"] * R)
        self.n_rows = R
        self.tol_p, self.max_aug = float(tol_p), int(max_aug)
        self.n_aug = 0
        self.log = []                                                # per augmentation: (largest overlap, largest change / rho, closed rows)

    def overlap(self, u):
        return (u[self.fi] * self.fw).sum(1) - self.g0

    def trial(self, u):
        return self.lam + self.rho * self.overlap(u)

    def closed(self, u):
        return self.trial(u) >= 0.0

    def force(self, u):
        return self.w * np.maximum(self.trial(u), 0.0)

    def pressure(self, u):
        return np.maximum(self.trial(u), 0.0)

    def stiff(self, u, elastic=False):
        return self.rho * self.w * ((self.g0 <= 0.0) if elastic else self.closed(u))

    def add(self, u, f):
        np.add.at(f, self.fi.ravel(), (self.force(u)[:, None] * self.fw).ravel())

    def tangent(self, u, elastic=False):
        import scipy.sparse as sp
        R = self.n_rows
        G = sp.csr_matrix((self.fw.ravel(), (np.repeat(np.arange(R), self.fi.shape[1]), self.fi.ravel())), shape=(R, self.n))
        return (G.T @ sp.diags(self.stiff(u, elastic)) @ G).tocsr()

    def follow(self, R_of, n_nodes):
        raise NotImplementedError("the matched joint is geometrically linear (its rows keep the undeformed normals)")

    def augment(self, u, pl=None):
        """The Uzawa update after a converged Newton loop: True when the multipliers moved (iterate on), False when they are
        converged (or after max_aug updates in this increment, then the count starts again). ``pl``: None (the rows evaluated here)
        or (p, lambda_new) of the rows at u from the device (fesolver/gpu_members.DeviceRows.trial, FE_DEVICE=gpu, 28 Nov 2026)."""
        if pl is None:
            lam_new = np.maximum(self.trial(u), 0.0)
        else:
            lam_new = np.asarray(pl[1], float)
        change = float(np.abs(lam_new - self.lam).max() / self.rho) if self.n_rows else 0.0
        p = self.overlap(u) if pl is None else np.asarray(pl[0], float)
        self.log.append((float(max(p.max(), 0.0)) if self.n_rows else 0.0, change, int((lam_new > 0).sum())))
        # the iterate has not moved since the last update: the Newton tolerance of the increment already holds with the new
        # multipliers, so updating again would only add rho p to them each time (they crept on the WB1.0 quarter, 28 Nov 2026:
        # 49 updates, step 2 out of iterations); the increment ends with these multipliers
        same = getattr(self, "_p_last", None) is not None and len(self._p_last) == len(p) and np.array_equal(self._p_last, p)
        self._p_last = p.copy()
        if change <= self.tol_p or self.n_aug >= self.max_aug or same:
            self.n_aug = 0
            self._p_last = None
            return False
        self.lam = lam_new
        self.n_aug += 1
        return True


def tri6_weights(X, T):
    """{node: w} positive nodal weights of TRI6 faces (n, 6) [corners 0-2, mids 3-5: 0-1, 1-2, 2-0]: each face cut into its four
    straight sub-triangles and every sub-triangle's area lumped to its three nodes, so a corner carries A/12 and a mid node A/4 of
    the face (the TET10 conforming joint, 29 Nov 2026; the nodal rule of the TRI6 itself gives the corners nothing)."""
    out = {}
    for t in np.asarray(T, int):
        P = np.asarray(X, float)[t[:3]]
        A = 0.5 * float(np.linalg.norm(np.cross(P[1] - P[0], P[2] - P[0])))
        for k in range(3):
            out[int(t[k])] = out.get(int(t[k]), 0.0) + A / 12.0
            out[int(t[3 + k])] = out.get(int(t[3 + k]), 0.0) + A / 4.0
    return out


def _faces_of(mesh, body, facet):
    """The faces of a facet and their corner count: Quad9 (Hex27) or TRI6 (TET10 of the conforming joint)."""
    if getattr(mesh, "element", "") == "TET10":
        return np.asarray(mesh.facet_tris[(body, facet)]), 3
    return np.asarray(mesh.facet_quads[(body, facet)]), 4


def matched_rows(mesh):
    """The rows of the matched pairs of mesh.joint: (nodes (k, 2) [slave, master], v (k, 2, 3), w (k,) [mm^2], ref [pair]).
    v = n_s (the outward normal of the slave facet) on the slave, -n_s on the master; w the Lobatto weight of the slave node on
    the slave's Quad9 faces of its region (a node on two regions of one pair of facets sums both)."""
    J = mesh.joint
    X = np.asarray(mesh.nodes, float)
    regions, col = J["regions"], J["colours"]
    P, PR = np.asarray(J["pairs"], int), np.asarray(J["pair_region"], int)
    rows = {}
    for ri, r in enumerate(regions):
        i, _, j, _ = r["pair"]
        m, s = (i, j) if col[i] == 0 else (j, i)
        n_s = r["n"] if s == i else -r["n"]
        Qs, nc = _faces_of(mesh, s, _facet_of(r, s))
        Qs = Qs[_inside(r, X[Qs[:, :nc]].mean(axis=1))]
        wts = tri6_weights(X, Qs) if nc == 3 else lobatto_weights(X, Qs)
        for sn, mn in P[PR == ri]:
            key = (int(sn), int(mn))
            if key in rows:
                rows[key][2] += wts.get(int(sn), 0.0)
            else:
                rows[key] = [n_s, r["pair"], wts.get(int(sn), 0.0)]
    keys = sorted(rows)
    if COLLAPSED_GAUSS and keys:                                      # a pair with no area (the mid node of a collapsed wedge edge, on its
        wmax = max(abs(rows[k][2]) for k in keys)                     # corner: int N_a dA = 0 to round-off) carries nothing: no row
        keys = [k for k in keys if rows[k][2] > 1e-12 * wmax]
    nodes = np.array(keys, int).reshape(-1, 2)
    v = np.array([[rows[k][0], -rows[k][0]] for k in keys]).reshape(-1, 2, 3)
    w = np.array([rows[k][2] for k in keys])
    ref = [tuple(rows[k][1]) for k in keys]
    return nodes, v, w, ref


def contact_of(mesh, sysm, n_total, an, l_e, log=None):
    """The contact member of a run with the matched joint: the matched pairs, and the node-to-surface rows of the pairs that are
    not matched (the vertical step walls; constraints.contact_specs of the linear assembly) with their lumped areas as weights,
    all by the augmented Lagrangian with rho = joint_rho E / l_e (default 10) and the tolerance joint_tol [mm] (default 1e-4)."""
    log = log or (lambda *a, **k: None)
    nodes, v, w, ref = matched_rows(mesh)
    matched = {tuple(r["pair"]) for r in mesh.joint["regions"]}
    extra = [(pair, d) for pair, info in (sysm.get("contact_info") or {}).items() if tuple(int(q) for q in pair) not in matched
             for d in info["nodes"]]
    m = max(2, 1 + max((len(d["masters"]) for _, d in extra), default=1))
    Nn = -np.ones((len(nodes) + len(extra), m), int)
    V = np.zeros((len(Nn), m, 3))
    Nn[:len(nodes), :2] = nodes
    V[:len(nodes), :2] = v
    W = np.concatenate([w, np.array([d["area"] for _, d in extra], float)])
    for k, (pair, d) in enumerate(extra):
        i = len(nodes) + k
        n_s = np.asarray(d["d"], float)
        Nn[i, 0] = d["node"]; V[i, 0] = n_s
        for a, (mm, N) in enumerate(zip(d["masters"], d["N"])):
            Nn[i, 1 + a] = mm; V[i, 1 + a] = -N * n_s
    rho = float(an.get("joint_rho", 10.0)) * float(an["E"]) / float(l_e)
    con = MatchedContact(n_total, Nn, V, W, rho, ref=ref + [tuple(int(q) for q in pair) for pair, _ in extra],
                         tol_p=float(an.get("joint_tol", 1e-4)), max_aug=int(an.get("joint_max_aug", 25)))
    con.n_matched, con.n_wall = len(nodes), len(extra)
    global LAST_CONTACT
    LAST_CONTACT = con                                           # the member of the last run (its augmentation log, for the reports)
    log(f"matched joint: {len(nodes)} node pairs on {len(matched)} contact regions (Gauss-Lobatto weights, {w.sum():.0f} mm2), "
        f"{len(extra)} node-to-surface rows on the {len(mesh.joint['walls'])} wall pairs; frictionless, no tension, augmented Lagrangian "
        f"rho {rho:.0f} MPa/mm ({float(an.get('joint_rho', 10.0)):g} E / l_e), overlap tolerance {con.tol_p:g} mm; mesh mismatch "
        f"{mesh.joint['mismatch']:.2e} mm")
    return con


def solve_static(K, f, fixed, values=None, contact=None, tol=1e-10, max_newton=50):
    """A small reference driver for the patch tests: the linear-elastic K (n, n) with one-sided contact members, f the load, the
    dofs ``fixed`` prescribed to ``values`` (default 0).  Newton on the piecewise linear residual f - K u - f_c(u), then the
    augmentation of every member that has one, until none moves.  Returns (u, dict(newton, augmentations))."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    n = K.shape[0]
    fixed = np.asarray(fixed, int)
    u = np.zeros(n)
    if values is not None:
        u[fixed] = values
    free = np.setdiff1d(np.arange(n), fixed)
    members = [] if contact is None else (contact if isinstance(contact, (list, tuple)) else [contact])
    n_newton = n_aug = 0
    ref = np.linalg.norm(f) + np.linalg.norm(K @ u) + 1e-30
    for _ in range(200):
        for _ in range(max_newton):
            fc = np.zeros(n)
            for c in members:
                c.add(u, fc)
            r = f - K @ u - fc
            if np.linalg.norm(r[free]) <= tol * ref:
                break
            Kt = K.tocsr()
            for c in members:
                Kt = Kt + c.tangent(u)
            Kt = sp.csr_matrix(Kt)[free][:, free].tocsc()
            u[free] += spla.spsolve(Kt, r[free])
            n_newton += 1
        moved = [c.augment(u) for c in members if hasattr(c, "augment")]
        if not any(moved):
            break
        n_aug += 1
    return u, dict(newton=n_newton, augmentations=n_aug)
