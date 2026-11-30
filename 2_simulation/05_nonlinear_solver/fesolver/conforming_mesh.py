"""Conforming mesh across the symmetric waterbomb assembly (10_JP_TailoredMesh, increment 3): every contact face of the assembly
meshed node for node alike on both sides, by construction from the module maps.

The case key ``joint`` chooses it (user, 29 Nov 2026: "implement it, i want conforming mesh all across the symmetric waterbomb");
without the key, or with "interface" / "matched", every run is as before.

    "joint": "conforming"

Why one module mesh is enough.  Every body of a symmetric-waterbomb assembly is the module E or a mirror cut of it (the half and
quarter pieces), placed by its map T_i (x = A x_m + b; module_frames).  Two bodies i, j touch where facet A of E (in the frame
of i) lies on the image of facet B of E (in the frame of j): F = T_i^-1 T_j maps the region R_j of B onto the region R_i of A
(module_pairs, measured to round-off).  For the WB1.0 assemblies F is the half turn H about z followed by a translation by half a
lattice vector, and E is mirror-symmetric in x and y, so in the plan of the quadrant x, y >= 0 of E the pairing is one point
reflection rho(p) = c - p about the centre c / 2 of the quadrant (plan_involution); the other quadrants are its mirror images.  The
thick facets are the folded surface extruded along z, so F maps the upper face of a lower piece onto the lower face of the module
resting on it, plan point p onto plan point rho(p), at the same z.  The swept mesh is one plan quad mesh N lifted onto the lower
and the upper faces (vertical columns), so the contact faces of two touching bodies have the same nodes if and only if

    N  =  rho(N)   on  Omega' = Omega cap rho(Omega)      (Omega the plan of the quadrant)

module_plan builds such an N:
  lines     the plan lines of the quadrant (its lower and upper faces), the floors of every web variant and the squares of the
            bolt O-grids, each line inside Omega' together with its image under rho (a fixed point after one exchange: rho is an
            involution), and a split line through the centre c / 2 of rho, horizontal across Omega'
  pass 1    the swept mesher's plan of the quadrant with these lines; the edges on the split line divided symmetrically about the
            centre (their counts prescribed as the larger of the two, the pass repeated, at most 3 rounds)
  symmetry  the quads of the half D of Omega' below the split line kept, the other half replaced by their images under rho (so
            N = rho(N) on Omega' to round-off, whatever the cell meshing does there: smoothing, wedges, cuts)
  pass 2    the quadrant meshed again with the quads of Omega' imported (one element edge each, as the slave of joint_matched)
            and the strips Omega \\ Omega' (along the cut lines x = 0 and y = 0, outside every contact region) meshed free
The module plan is N and its mirror images in x and y.  mesh_assembly_conforming then meshes every body of the assembly with the
quads of its quadrants imported (mapped by T_i), the bolt O-grids registered on the contact planes (joint_matched.register_holes),
and checks the match on every contact region (joint_matched.check_match).  The mesh carries ``joint`` in the form of the matched
joint, so the contact rows (joint_matched.contact_of: the augmented Lagrangian on the node pairs) and the 3-D interface element
(interface3d.py) take it as they are.

Hole mesh (case key "hole_mesh", user 29 Nov 2026: "the mesh does not look good because of this O ring, I dont think we need that"
and "you can do an hexa dominated mesh and near the holes you can add triangles"; default "tri" since 29 Nov 2026: "remove the O ring,
it is destroying the mesh"): "ogrid" (the old path, as above, behind the key) or "tri" (the default): the
module plan without the O-grid squares (and with the boundary of Omega' divided like its image, module_plan sym_boundary), then per
bolt a cavity of that quad mesh around the axis, filled with one ring of quads from the hole to the washer circle and the wedges of
a strip triangulation out to the cavity boundary (tri_patches, swept_mesh._tri_registered); the triangles are built once per bolt in
the contact frame, so both plates carry them node for node.

Limits (measured, conforming_mesh.curved_drift): with vertical columns N = rho(N) needs the plan map of F to be an involution,
which holds when F keeps the vertical (R e_z = e_z, the flat assemblies).  On a curved assembly F turns the vertical by the fold
angle theta and the plan map drifts by about h theta per exchange; there the match is exact on the contact faces only up to that
drift (reported, not hidden).  The vertical step walls (|n_z| < 1e-3) have no plan: their pairs stay node to surface.
"""
from __future__ import annotations

import math
import time

import numpy as np

HALF_TURN = np.diag([-1.0, -1.0, 1.0])
MIRRORS = {"ur": np.diag([1.0, 1.0, 1.0]), "ul": np.diag([-1.0, 1.0, 1.0]), "ll": np.diag([-1.0, -1.0, 1.0]), "lr": np.diag([1.0, -1.0, 1.0])}


# ─── step 1: the bodies in the module frame and the pairs ──────────────────────────────────────

def module_solid(mod, kind):
    """The module E in its own frame (assembly_solids of no instruction: module 0 at the identity)."""
    from .geometry import assembly_solids
    E = assembly_solids(mod, kind, [])[0]
    A, b = (np.asarray(v, float) for v in E["transform"])
    if not (np.allclose(A, np.eye(3), atol=1e-12) and np.allclose(b, 0.0, atol=1e-12)):
        raise ValueError("module 0 of the package is not at the identity")
    return E


def module_frames(solids):
    """{body: (A, b)} for every body that is not a web: x = A x_m + b with x_m in the module frame (the package's placement)."""
    return {s["index"]: tuple(np.asarray(v, float) for v in s["transform"]) for s in solids
            if s.get("role") != "web" and s.get("type") != "W" and s.get("transform") is not None}


def to_module(s, P):
    A, b = (np.asarray(v, float) for v in s["transform"])
    return (np.asarray(P, float) - b) @ A


def module_facets(E, s, tol=1e-6):
    """{facet of the body s: [facets of E in whose plane it lies and whose polygon holds its centroid]} (the facets of E are split
    into coplanar parts; the body's facet may lie on several). Empty list: the facet is not a facet of E (assumption A1 false)."""
    from shapely.geometry import Point, Polygon
    from .joint_matched import _frame
    out = {}
    A = np.asarray(s["transform"][0], float)
    XE = np.asarray(E["X"], float)
    for fi, f in enumerate(s["faces"]):
        P = to_module(s, s["X"][f])
        n = np.asarray(s["normals"][fi], float) @ A
        c = P.mean(axis=0)
        hits = []
        for k, (g, m) in enumerate(zip(E["faces"], E["normals"])):
            if m @ n < 1 - 1e-9 or np.abs((P - XE[g[0]]) @ m).max() > tol:
                continue
            e1, e2 = _frame(m)
            pg = Polygon([((q - XE[g[0]]) @ e1, (q - XE[g[0]]) @ e2) for q in XE[g]]).buffer(tol)
            if pg.contains(Point((c - XE[g[0]]) @ e1, (c - XE[g[0]]) @ e2)) or any(
                    pg.contains(Point((q - XE[g[0]]) @ e1, (q - XE[g[0]]) @ e2)) for q in P):
                hits.append(k)
        out[fi] = hits
    return out


def _F(si, sj):
    """F = T_i^-1 T_j as (R, t): x_i = R x_j + t, both in the module frame."""
    Ai, bi = (np.asarray(v, float) for v in si["transform"])
    Aj, bj = (np.asarray(v, float) for v in sj["transform"])
    return Ai.T @ Aj, Ai.T @ (bj - bi)


def quadrant_of(P2):
    """The quadrant of E (ur, ul, ll, lr) that holds the plan points P2 (k, 2) of the module frame."""
    c = np.asarray(P2, float).mean(axis=0)
    return ("u" if c[1] >= 0 else "l") + ("r" if c[0] >= 0 else "l")


def module_pairs(solids, E, tol=1e-9):
    """Step 1: the touching pairs of the assembly in the module frame. One dict per contact region (joint_matched.contact_regions,
    the overlap of the two facets in their plane): pair (i, fi, j, fj), roles, the facets of E under fi and fj (A1: both found),
    F = T_i^-1 T_j as a 4 x 4, the region in the frame of i and of j, the distance of F(R_j) from R_i [mm] (the match of the
    closed form), whether F keeps the vertical (R e_z = e_z: a plan map), the quadrant of each side; and the wall pairs."""
    from .geometry import touching_facets
    from .joint_matched import contact_regions
    from .swept_mesh import web_hosts
    by = {s["index"]: s for s in solids}
    host = web_hosts(solids)
    conforming = {frozenset((w, m)) for w, m in host.items()}
    pairs = [p for p in touching_facets(solids) if frozenset((p[0], p[2])) not in conforming]
    regions, walls = contact_regions(solids, pairs, conforming)
    mf = {s["index"]: module_facets(E, s) for s in solids if s["index"] not in host}
    out = []
    for r in regions:
        i, fi, j, fj = r["pair"]
        R, t = _F(by[i], by[j])
        Ri, Rj = to_module(by[i], r["poly3"]), to_module(by[j], r["poly3"])
        d = float(np.abs(Rj @ R.T + t - Ri).max())
        F4 = np.eye(4); F4[:3, :3] = R; F4[:3, 3] = t
        out.append(dict(pair=[i, fi, j, fj], roles=[by[i].get("role"), by[j].get("role")], efacets=[mf[i][fi], mf[j][fj]],
                        A1=bool(mf[i][fi]) and bool(mf[j][fj]), F=F4.tolist(), match=d, vertical=bool(np.allclose(R[:, 2], [0, 0, 1], atol=1e-12)),
                        quadrant=[quadrant_of(Ri[:, :2]), quadrant_of(Rj[:, :2])], area=float(r["area"]), n=[float(v) for v in r["n"]],
                        R_i=Ri.tolist(), R_j=Rj.tolist()))
    wall = [dict(pair=list(p), efacets=[mf[p[0]][p[1]], mf[p[2]][p[3]]]) for p in walls]
    return out, wall


def plan_involution(pairs, quadrant="ur", tol=1e-9):
    """The plan map rho(p) = L p + c of the quadrant (from every region whose side lies in that quadrant, the other quadrants
    brought there by the mirrors of E): checks that all of them are one map, that it keeps the vertical and that rho o rho = id.
    Returns dict(L (2, 2), c (2,), centre (fixed point), n (regions used), spread (largest difference between the maps))."""
    maps = []
    for p in pairs:
        F = np.asarray(p["F"], float)
        R, t = F[:3, :3], F[:3, 3]
        for side, (qa, qb) in ((0, p["quadrant"]), (1, p["quadrant"][::-1])):
            if side == 1:                                       # F^-1 maps the frame of i onto the frame of j
                R, t = R.T, -R.T @ t
            # side 0: x_i = R x_j + t maps region j (quadrant qb) onto region i (quadrant qa); bring both into ``quadrant``
            Ma, Mb = MIRRORS[qa] @ MIRRORS[quadrant], MIRRORS[qb] @ MIRRORS[quadrant]
            Rq, tq = Ma @ R @ Mb, Ma @ t
            maps.append((Rq, tq, p["pair"], side))
    if not maps:
        raise ValueError("no contact region: nothing to pair")
    R0, t0 = maps[0][0], maps[0][1]
    spread = max(max(np.abs(R - R0).max(), np.abs(t - t0).max()) for R, t, _, _ in maps)
    vertical = bool(np.allclose(R0[:, 2], [0, 0, 1], atol=1e-12) and np.allclose(R0[2, :2], 0, atol=1e-12) and abs(t0[2]) < 1e-9)
    L, c = R0[:2, :2], t0[:2]
    inv = float(np.abs(L @ L - np.eye(2)).max() + np.abs(L @ c + c).max())
    centre = np.linalg.solve(np.eye(2) - L, c) if abs(np.linalg.det(np.eye(2) - L)) > 1e-12 else None
    return dict(L=L, c=c, centre=centre, n=len(maps), spread=float(spread), vertical=vertical, involution=inv, R=R0, t=t0)


def curved_drift(rho, h):
    """The drift of the plan map after one exchange there and back when F turns the vertical: |(R e_z)_xy| h [mm] (0 when F
    keeps it; the reason a shared plan mesh cannot be exact on a curved assembly with vertical columns)."""
    R = np.asarray(rho["R"], float)
    return float(np.linalg.norm(R[:2, 2]) * h)


# ─── step 2: the self-compatible plan of the module ───────────────────────────────────────────

def _rho(inv):
    L, c = np.asarray(inv["L"], float), np.asarray(inv["c"], float)
    return lambda P: np.asarray(P, float)[..., :2] @ L.T + c          # noqa: E731


def _clip(seg, poly, tol):
    """The pieces of the segment (a, b) inside the polygon (shapely), as [(a, b)]."""
    from shapely.geometry import LineString
    a, b = (np.asarray(v, float)[:2] for v in seg)
    if np.linalg.norm(a - b) < tol:
        return []
    g = LineString([a, b]).intersection(poly)
    out = []
    for q in ([g] if g.geom_type == "LineString" else [x for x in getattr(g, "geoms", []) if x.geom_type == "LineString"]):
        P = np.asarray(q.coords, float)
        for k in range(len(P) - 1):
            if np.linalg.norm(P[k + 1] - P[k]) > tol:
                out.append((P[k], P[k + 1]))
    return out


def _plan_poly(solid, faces):
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    X = np.asarray(solid["X"], float)
    return unary_union([Polygon(X[solid["faces"][fi]][:, :2]).buffer(0) for fi in faces])


def _lift(Q, P2):
    """3-D points on the lower faces of the quadrant solid Q over the plan points P2 (the face whose plan polygon holds them)."""
    from .swept_mesh import _classify, _plane_z, _poly_dist
    low = _classify(Q)[0]
    X = np.asarray(Q["X"], float)
    polys = {fi: X[Q["faces"][fi]][:, :2] for fi in low}
    out = []
    for p in np.asarray(P2, float):
        fi = max(low, key=lambda f: _poly_dist(polys[f], p))
        out.append([p[0], p[1], float(_plane_z(Q, fi, p))])
    return np.array(out)


def _seg3(Q, segs):
    """Plan segments as 3-D joint_segs of the quadrant (lifted onto its lower faces; the vertical sweep reads only x, y)."""
    if not segs:
        return []
    P = _lift(Q, np.array([p for ab in segs for p in ab]))
    return [(P[2 * k], P[2 * k + 1]) for k in range(len(segs))]


def _quads_of(part):
    """(plan nodes (n, 2), quads (m, 4) ccw, cell of each quad) of a part of mesh_solid_swept (its own cells; caps not included)."""
    P = np.asarray(part["plan"], float)
    Q, C = [], []
    for ci, c in enumerate(part["cells"]):
        for q in c["quads"]:
            Q.append(list(q)); C.append(ci)
    return P, np.array(Q, int), np.array(C, int)


def _edges_of_quads(P, Q, tol):
    E = set()
    for q in Q:
        for a, b in ((q[0], q[1]), (q[1], q[2]), (q[2], q[3]), (q[3], q[0])):
            if a != b and np.linalg.norm(P[a] - P[b]) > tol:
                E.add((min(a, b), max(a, b)))
    return sorted(E)


def module_plan(Q, inv, l_e, extra=(), squares=(), tol=1e-3, tips="wedge", max_rounds=3, log=None, topo=None, smooth="none",
                sym_boundary=False):
    """Step 2: the self-compatible plan quad mesh N of the quadrant solid Q (module frame, x, y >= 0) under the plan involution
    ``inv`` (plan_involution), see the module doc. ``extra``: plan segments that must be lines (the floors of every web variant);
    ``squares``: the plan squares (4, 2) of the bolt O-grids (their sides counted as the O-grid needs, at least 2).
    ``topo``: None (the counts chosen by the swept mesher's integer program, the rounds of the split line) or the recorded plan
    topology of a base design (dict(pass1, pass2): swept_mesh.plan_topology of both passes, module_plan(...)["topology"]): the
    counts of the base given again at this design (X(p), step 7 of iteration 2, 29 Nov 2026); swept_mesh.PlanChanged when the
    arrangement of a pass differs from the recorded one.
    ``sym_boundary`` (hole_mesh "tri", 29 Nov 2026; False keeps the plan of before): the edges on the boundary of Omega' are divided
    like their images under rho, as the split line (the larger count prescribed on both, the pass repeated), so the strips outside
    Omega' meet the same counts in pass 2 as in pass 1 (without the O-grid squares the WB1.0 plan had a strip cell with one imported
    edge opposite two free ones: pass 2 infeasible).
    Returns dict(P (n, 2) plan nodes, quads (m, 4), omega (Omega' polygon), split, rounds, lines, check, topology)."""
    from shapely.geometry import LineString, Point, Polygon
    from .swept_mesh import _classify, _segments_of, mesh_solid_swept, plan_topology
    log = log or (lambda *a, **k: None)
    rho = _rho(inv)
    low, up, _ = _classify(Q)
    Om = _plan_poly(Q, low)
    Om_img = Polygon(rho(np.asarray(Om.exterior.coords, float)))
    Op = Om.intersection(Om_img.buffer(0))
    if Op.geom_type != "Polygon":
        raise ValueError(f"Omega' is a {Op.geom_type}, not one polygon")
    Op = Polygon(np.round(np.asarray(Op.exterior.coords, float), 12))
    own = [(a[:2], b[:2]) for a, b in _segments_of(Q, low + up)]
    sq_segs = [(S[k], S[(k + 1) % 4]) for S in squares for k in range(4)]
    base = own + [(np.asarray(a, float)[:2], np.asarray(b, float)[:2]) for a, b in extra] + [(np.asarray(a, float), np.asarray(b, float)) for a, b in sq_segs]
    # the lines inside Omega' and their images (one exchange closes: rho is an involution, checked by inv["involution"])
    inside = [s_ for seg in base for s_ in _clip(seg, Op.buffer(1e-9), tol)]
    images = [(rho(a), rho(b)) for a, b in inside]
    # the split line through the centre of rho, horizontal across Omega', split at the centre
    cen = np.asarray(inv["centre"], float)
    xs = Op.bounds
    g = LineString([(xs[0] - 1, cen[1]), (xs[2] + 1, cen[1])]).intersection(Op)
    split = []                                                        # every piece of the line in Omega' (it is rho-invariant as a whole)
    for piece in ([g] if g.geom_type == "LineString" else [x for x in getattr(g, "geoms", []) if x.geom_type == "LineString"]):
        P = np.asarray(piece.coords, float)
        if min(P[0][0], P[-1][0]) < cen[0] < max(P[0][0], P[-1][0]):
            split += [(P[0], cen.copy()), (cen.copy(), P[-1])]
        else:
            split.append((P[0], P[-1]))
    # the squares lie inside cells: lines from their convex corners out to the next line (as the cut lines of swept_mesh._hole_blocks),
    # so no square is an island of the arrangement; a lower hole's square and the square of the corner module's hole 35 mm away
    # overlap (WB1.0), so the cut lines start at the corners of their union. They are found on the rho-invariant set of lines
    # (with the boundary of Omega' and the split line), so the cut lines of two partner squares are images of each other
    OpP = np.asarray(Op.exterior.coords, float)
    ring = [(OpP[k], OpP[k + 1]) for k in range(len(OpP) - 1)]
    conn = _square_connectors(squares, [(a, b) for a, b in base if not any(np.allclose(a, S_[k]) for S_ in squares for k in range(4))]
                              + images + ring + split, Om)
    conn_in = [s_ for seg in conn for s_ in _clip(seg, Op.buffer(1e-9), tol)]
    base = base + conn
    images = images + [(rho(a), rho(b)) for a, b in conn_in]
    lines = base + images + split
    prescribed = []
    rounds = 0
    part = None
    imprint = []                                                      # sym_boundary: images of boundary vertices, imprinted on the boundary
    for rounds in range(1, max_rounds + 1):
        solid = dict(Q, joint_segs=_seg3(Q, [(np.asarray(a, float), np.asarray(b, float)) for a, b in lines + imprint]), holes=[])
        fallback = False
        try:
            part = mesh_solid_swept(solid, l_e, n_layers=1, prescribed=[(_lift(Q, [p[:2]])[0], _lift(Q, [q[:2]])[0], n) for p, q, n in prescribed],
                                    tol=tol, tips=tips, element="HEX20", check=False, counts=None if topo is None else topo["pass1"])
        except ValueError:
            if not (sym_boundary and topo is not None):
                raise
            # X(p) with the boundary imprints: the vertices do not depend on the counts, so the imprints are found again on the
            # arrangement meshed without the recorded counts (the imprinted arrangement then meets the recorded one)
            part = mesh_solid_swept(solid, l_e, n_layers=1, tol=tol, tips=tips, element="HEX20", check=False)
            fallback = True
        # the edges on the split line and their counts: symmetric about the centre?
        arr, counts = part["arrangement"], part["counts"]
        V = arr.V
        on = []
        Opv = Op.buffer(1e-6)
        for (a, b), n in counts.items():
            if abs(V[a][1] - cen[1]) < tol and abs(V[b][1] - cen[1]) < tol and Opv.contains(Point(*V[a])) and Opv.contains(Point(*V[b])):
                on.append(((a, b), n))
        bad = []
        for (a, b), n in on:
            ra, rb = rho(V[a]), rho(V[b])
            m = next((n2 for (a2, b2), n2 in on if {tuple(np.round(V[a2], 6)), tuple(np.round(V[b2], 6))} ==
                      {tuple(np.round(ra, 6)), tuple(np.round(rb, 6))}), None)
            if m is None:
                raise ValueError(f"split line: the edge {V[a]}-{V[b]} has no image under rho in the arrangement")
            if m != n:
                bad.append((V[a], V[b], max(n, m)))
        if sym_boundary:                                              # the boundary of Omega' divided like its image (rho(Omega') = Omega')
            ring_ = Op.exterior
            # every vertex on the boundary has its image as a vertex (a strip line or cut that ends on the boundary, e.g. the WB1.0 web
            # floor at x = 15 mm): the image imprinted by a segment along the boundary edge that holds it (collinear, no new cell)
            RP = np.asarray(ring_.coords, float)
            onb = [v for v in V if ring_.distance(Point(*v)) < 1e-6]
            new_imp = 0
            for v in onb:
                w = rho(v)
                if min(np.linalg.norm(np.asarray(onb) - w, axis=1)) < 1e-6:
                    continue
                for k_ in range(len(RP) - 1):
                    c0, c1 = RP[k_], RP[k_ + 1]
                    if LineString([c0, c1]).distance(Point(*w)) < 1e-6 and min(np.linalg.norm(w - c0), np.linalg.norm(w - c1)) > 1e-6:
                        imprint.append((w.copy(), c0.copy()))
                        new_imp += 1
                        break
            if new_imp:
                log(f"module plan round {rounds}: {new_imp} images of boundary vertices of Omega' imprinted")
                continue
            if fallback:
                from .swept_mesh import PlanChanged
                raise PlanChanged("module plan: the recorded counts do not fit the imprinted arrangement", "arrangement")
            key = lambda P_: tuple(np.round(P_, 6))                   # noqa: E731
            idx = {}
            for (a, b), n in counts.items():
                idx[frozenset((key(V[a]), key(V[b])))] = n
            seen_ = set()
            for (a, b), n in counts.items():
                if max(ring_.distance(Point(*V[a])), ring_.distance(Point(*V[b])), ring_.distance(Point(*(0.5 * (V[a] + V[b]))))) > 1e-6:
                    continue
                img = frozenset((key(rho(V[a])), key(rho(V[b]))))
                m = idx.get(img)
                if m is None or m == n or img in seen_:
                    continue
                seen_.add(frozenset((key(V[a]), key(V[b]))))
                bad.append((V[a], V[b], max(n, m)))
                bad.append((rho(V[a]), rho(V[b]), max(n, m)))
        if not bad:
            break
        if topo is not None:
            from .swept_mesh import PlanChanged
            raise PlanChanged(f"module plan: with the recorded counts {len(bad)} split-line edges are divided unequally", "counts")
        for a, b, n in bad:
            prescribed.append((np.r_[a, 0.0], np.r_[b, 0.0], n))
        log(f"module plan round {rounds}: {len(bad)} split-line edges divided unequally about the centre, prescribed")
    else:
        raise ValueError(f"module plan: the split line is not divided symmetrically after {max_rounds} rounds")
    P1, Q1, _ = _quads_of(part)
    # symmetry: the quads of D (Omega' below the split line) and their images; outside Omega' the pass-1 quads (replaced in pass 2)
    from shapely.geometry import Point
    Opb = Op.buffer(1e-7)
    cq = np.array([P1[q[:4]].mean(axis=0) for q in Q1])
    inO = np.array([Opb.contains(Point(*c)) for c in cq])
    inD = inO & (cq[:, 1] < cen[1])
    nD = int(inD.sum())
    QD = Q1[inD]
    used = np.unique(QD)
    idx = {int(k): i for i, k in enumerate(used)}
    PD = P1[used]
    QDl = np.array([[idx[int(k)] for k in q] for q in QD], int)
    PR = rho(PD)
    det = np.linalg.det(np.asarray(inv["L"], float))
    QR = QDl + len(PD)
    if det < 0:
        QR = QR[:, ::-1]
    Pall = np.vstack([PD, PR])
    Qall = np.vstack([QDl, QR])
    Pm, Qm = _merge(Pall, Qall, 1e-6)
    # pass 2: Omega' imported (one element edge each), the strips outside meshed free with the extra lines (webs) and the own lines
    E2 = _edges_of_quads(Pm, Qm, tol)
    imp = [(Pm[a], Pm[b]) for a, b in E2]
    rest = [s for seg in base for s in _strip_parts(seg, Op, tol)]
    solid2 = dict(Q, joint_segs=_seg3(Q, imp + rest), joint_keep=[_lift(Q, np.asarray(g_.exterior.coords, float)[:-1]) for g_ in _polys_of(Op.buffer(-1e-6))], holes=[])
    pre2 = [(a3, b3, 1) for a3, b3 in _seg3(Q, imp)]
    part2 = mesh_solid_swept(solid2, l_e, n_layers=1, prescribed=pre2, tol=tol, tips=tips, element="HEX20", check=False,
                             counts=None if topo is None else topo["pass2"])
    P2, Q2, _ = _quads_of(part2)
    P2, Q2 = _compact(P2, Q2)
    sm = None
    if smooth == "equivariant":
        P2, sm = _smooth_equivariant(P2, Q2, inv, Op, Om, lines + rest)
    elif smooth != "none":
        raise ValueError(f"plan smoothing {smooth!r}: 'equivariant' or 'none'")
    chk = check_plan_symmetry(P2, Q2, inv, Op)
    log(f"module plan: {len(Q2)} quads ({len(Qm)} in Omega', {nD} of them in D), {rounds} round(s); rho(N) = N on Omega' to "
        f"{chk['node_dist']:.2e} mm, {chk['unpaired_quads']} quads of Omega' without an image")
    return dict(P=P2, quads=Q2, omega=np.asarray(Op.exterior.coords, float)[:-1], centre=cen, rounds=rounds, n_lines=len(lines), lines=lines,
                n_base=len(base), n_images=len(images),
                n_D=nD, n_omega=len(Qm), check=chk, part=part2, quality_plan=_plan_quality(P2, Q2),
                topology=dict(pass1=plan_topology(part), pass2=plan_topology(part2)), smoothing=sm)


def module_plan_tri(Q, inv, l_e, extra=(), centres=(), h0=None, r0=0.0, grad=0.4, tol=1e-3, log=None, topo=None):
    """The module plan N in isotropic, graded triangles (case key "plan_mesh": "tri", the default of TET10T; user, 29 Nov 2026: "the
    parametrized mesh should look like similar the tetmesh from gmesh, it was well organized"). The same symmetry as module_plan:

      lines     the plan lines of the quadrant (its lower and upper faces) and the floors of every web variant; inside Omega' the
                lines and their images under rho, and the split line through the centre of rho
      size      h(x) = min(l_e, h0 + grad (d - r0)), d the plan distance to the nearest bolt axis (``centres``, with their images
                under rho inside Omega'), so h is rho-symmetric there (plan_tri.size_field)
      D         Omega' below the split line triangulated (plan_tri.triangulate: constrained, graded, spring-smoothed), its image
                under rho added (N = rho(N) on Omega' by construction; the division of the split line is symmetric about its middle)
      strips    Omega \\ Omega' triangulated with the edges of the Omega' mesh on its boundary fixed (one element edge each)

    The triangles are returned as quads collapsed at their last corner, [a, b, c, c], so module_plan_full, the bodies' import and the
    checks take them as the quads of module_plan; the bodies mesh each as one wedge (swept_mesh._plain_tri). ``topo`` (X(p)) is not
    available for this plan yet: a recorded topology raises swept_mesh.PlanChanged. Returns the dict of module_plan."""
    from shapely.geometry import LineString, Point, Polygon, box
    from .plan_tri import size_field, triangulate, quality as tri_quality
    from .swept_mesh import PlanChanged, _classify, _segments_of
    log = log or (lambda *a, **k: None)
    if topo is not None:
        raise PlanChanged("plan_mesh 'tri': the recorded topology of a base design is not available for the triangle plan", "arrangement")
    rho = _rho(inv)
    low, up, _ = _classify(Q)
    Om = _plan_poly(Q, low)
    Op = Om.intersection(Polygon(rho(np.asarray(Om.exterior.coords, float))).buffer(0))
    if Op.geom_type != "Polygon":
        raise ValueError(f"Omega' is a {Op.geom_type}, not one polygon")
    Op = Polygon(np.round(np.asarray(Op.exterior.coords, float), 12))
    own = [(np.asarray(a, float)[:2], np.asarray(b, float)[:2]) for a, b in _segments_of(Q, low + up)]
    base = own + [(np.asarray(a, float)[:2], np.asarray(b, float)[:2]) for a, b in extra]
    inside = [s_ for seg in base for s_ in _clip(seg, Op.buffer(1e-9), tol)]
    images = [(rho(a), rho(b)) for a, b in inside]
    cen = np.asarray(inv["centre"], float)
    C = [np.asarray(c, float)[:2] for c in centres]
    C += [rho(c) for c in C if Op.buffer(1.0).contains(Point(*c))]
    h = size_field(l_e, C, h0, r0, grad)
    # the points where a strip line meets the boundary of Omega' (and their images): nodes of the Omega' mesh
    rest = [s_ for seg in base for s_ in _strip_parts(seg, Op, tol)]
    ring = Op.exterior
    pts = []
    for a, b in rest:
        for v in (a, b):
            if ring.distance(Point(*v)) < 1e-6:
                pts += [np.asarray(v, float), rho(v)]
    # and the corners of the strips that lie on the boundary of Omega' (where the outline of the quadrant meets it inside a side)
    Bs0 = Om.difference(Op)
    for g in ([Bs0] if Bs0.geom_type == "Polygon" else [g for g in getattr(Bs0, "geoms", []) if g.geom_type == "Polygon"]):
        for r_ in (g.exterior, *g.interiors):
            for v in np.asarray(r_.coords, float)[:-1]:
                if ring.distance(Point(*v)) < 1e-6:
                    pts += [v, rho(v)]
    xs = Op.bounds
    D = Op.intersection(box(xs[0] - 1.0, xs[1] - 1.0, xs[2] + 1.0, float(cen[1])))
    # D in one triangulation even when it falls apart into touching pieces (a shared side divided once for both)
    from shapely.geometry import MultiPolygon
    Ds = [D] if D.geom_type == "Polygon" else [g for g in getattr(D, "geoms", []) if g.geom_type == "Polygon" and g.area > 1e-9]
    Dm = Ds[0] if len(Ds) == 1 else MultiPolygon(Ds)
    segs = [s_ for seg in inside + images for s_ in _clip(seg, Dm.buffer(1e-9), tol)]
    o = triangulate(Dm, segs, h, points=[p_ for p_ in pts if Dm.boundary.distance(Point(*p_)) < 1e-6])
    PA, TA = o["P"], o["T"]
    # the nodes on the split line made exactly symmetric: a node p and the node q next to rho(p) both moved to the pair
    # (p + rho(q)) / 2, rho of it (rho is an isometric involution, so the images then coincide to round-off, not to the 1e-8 mm of the
    # two divisions of the line)
    on = np.flatnonzero(np.abs(PA[:, 1] - cen[1]) < 1e-7)
    if len(on):
        from scipy.spatial import cKDTree
        tree = cKDTree(PA[on])
        done = set()
        for i in on:
            if i in done:
                continue
            d, k = tree.query(rho(PA[i]))
            j = int(on[k])
            if d > 1e-5:
                raise ValueError(f"plan_mesh 'tri': the split-line node {PA[i]} has no image node (off by {d:.2e} mm)")
            pm = 0.5 * (PA[i] + rho(PA[j]))
            PA[i], PA[j] = pm, rho(pm)
            done.update((int(i), j))
    PR, TR = rho(PA), TA.copy()
    if np.linalg.det(np.asarray(inv["L"], float)) < 0:
        TR = TR[:, ::-1]
    Pm, Tm = _merge(np.vstack([PA, PR]), np.vstack([TA, TR + len(PA)]), 1e-6)
    # every node of the Omega' mesh and its partner under rho made exactly symmetric (the line nodes merged within 1e-6 mm by the
    # triangulator, plan_tri MERGE, sit up to 1e-7 mm off their images): the pair moved to (p + rho(q)) / 2 and its image
    from scipy.spatial import cKDTree
    tree = cKDTree(Pm)
    dd, kk = tree.query(rho(Pm))
    if dd.max() > 1e-5:
        raise ValueError(f"plan_mesh 'tri': a node of Omega' has no image node (off by {dd.max():.2e} mm)")
    for i, j in enumerate(kk):
        if i <= j:
            pm_ = 0.5 * (Pm[i] + rho(Pm[j]))
            Pm[i], Pm[j] = pm_, rho(pm_)
    # the boundary of the Omega' mesh: its edges used once, all on the boundary of Omega' (no hanging node on the split line)
    cnt = {}
    for t in Tm:
        for i in range(3):
            e = (min(int(t[i]), int(t[(i + 1) % 3])), max(int(t[i]), int(t[(i + 1) % 3])))
            cnt[e] = cnt.get(e, 0) + 1
    bnd = [e for e, n in cnt.items() if n == 1]
    off_ring = [e for e in bnd if ring.distance(Point(*(0.5 * (Pm[e[0]] + Pm[e[1]])))) > 1e-6]
    if off_ring:
        raise ValueError(f"plan_mesh 'tri': {len(off_ring)} edges of the Omega' mesh lie off its boundary (the split line divided unequally)")
    fixed = [(Pm[a], Pm[b]) for a, b in bnd]
    Bs = Om.difference(Op)
    Bs = [Bs] if Bs.geom_type == "Polygon" else [g for g in getattr(Bs, "geoms", []) if g.geom_type == "Polygon" and g.area > 1e-6]
    Ps, Ts = [Pm], [Tm]
    if Bs:                                                            # the strips in one triangulation (touching strips share their sides)
        Bs = [Polygon(np.round(np.asarray(g.exterior.coords, float), 12), [np.round(np.asarray(r_.coords, float), 12) for r_ in g.interiors]) for g in Bs]
        Bm = Bs[0] if len(Bs) == 1 else MultiPolygon(Bs)
        segs = [s_ for seg in rest for s_ in _clip(seg, Bm.buffer(1e-9), tol)]
        fk = [(a, b) for a, b in fixed if Bm.boundary.distance(Point(*(0.5 * (a + b)))) < 1e-6]
        o = triangulate(Bm, segs, h, fixed=fk)
        Ps.append(o["P"]); Ts.append(o["T"] + len(Pm))
    P2, T2 = _merge(np.vstack(Ps), np.vstack(Ts), 1e-6)
    Q2 = np.column_stack([T2, T2[:, 2]])
    chk = check_plan_symmetry(P2, Q2, inv, Op)
    nD = int(len(TA))
    q = tri_quality(P2, T2)
    log(f"module plan (triangles): {len(T2)} triangles ({2 * nD} in Omega', {nD} of them in D); rho(N) = N on Omega' to "
        f"{chk['node_dist']:.2e} mm, {chk['unpaired_quads']} triangles of Omega' without an image; smallest angle {q['angle_min_deg']:.1f} deg, "
        f"mean radius ratio {q['q_mean']:.2f}")
    return dict(P=P2, quads=Q2, omega=np.asarray(Op.exterior.coords, float)[:-1], centre=cen, rounds=1, n_lines=len(base) + len(images),
                lines=base + images, n_base=len(base), n_images=len(images), n_D=nD, n_omega=2 * nD, check=chk, part=None,
                quality_plan=dict(_plan_quality(P2, Q2), triangles=q), topology=dict(kind="tri", triangles=int(len(T2))), smoothing=None,
                size=dict(l_e=float(l_e), h0=None if h0 is None else float(h0), r0=float(r0), grad=float(grad), centres=[c.tolist() for c in C]))


def _plan_sj(P, q):
    """The smallest scaled Jacobian of the corners of the plan quad q (a collapsed corner left out)."""
    X = P[q]
    v = []
    for k in range(4):
        a, b, c = X[k - 1], X[k], X[(k + 1) % 4]
        u1, u2 = c - b, a - b
        n1, n2 = np.hypot(*u1), np.hypot(*u2)
        if n1 > 1e-9 and n2 > 1e-9:
            v.append((u1[0] * u2[1] - u1[1] * u2[0]) / (n1 * n2))
    return min(v) if v else 1.0


def _smooth_equivariant(P, Q, inv, Op, Om, lines, n_iter=30, tol=1e-5):
    """rho-equivariant smoothing of the plan (iteration 2, step 5, 29 Nov 2026: review finding "quality: rho-equivariant
    smoothing"): every node on no plan line, off the boundaries of Omega and Omega', moves to the best of its candidates (the mean
    of its quad neighbours and a pattern search around it) when that raises the smallest corner scaled Jacobian of its quads; a
    node of Omega' moves together with its partner, p_j = rho(p_i), so N = rho(N) stays exact.
    The nodes of the strips (Omega less Omega') move on their own. Returns (P, dict(moved, iterations, sj_before, sj_after))."""
    from scipy.spatial import cKDTree
    from shapely.geometry import LineString, Point
    rho = _rho(inv)
    P = np.asarray(P, float).copy()
    L = [LineString([np.asarray(a, float)[:2], np.asarray(b, float)[:2]]) for a, b in lines
         if np.linalg.norm(np.subtract(np.asarray(a, float)[:2], np.asarray(b, float)[:2])) > tol]
    from shapely.strtree import STRtree
    tree = STRtree(L)
    bnd = [Om.exterior, Op.exterior]

    def fixed(p):
        pt = Point(*p)
        if any(g.distance(pt) < tol for g in bnd):
            return True
        return any(L[k].distance(pt) < tol for k in tree.query(pt.buffer(tol)))
    free = np.array([not fixed(p) for p in P])
    Opb = Op.buffer(-tol)
    inO = np.array([Opb.contains(Point(*p)) for p in P])
    d, img = cKDTree(P).query(rho(P))
    img = np.where(inO & (d < 1e-6), img, -1)
    nb = [set() for _ in range(len(P))]
    quads_of = [[] for _ in range(len(P))]
    for qi, q in enumerate(Q):
        for k in range(4):
            a, b = int(q[k]), int(q[(k + 1) % 4])
            if a != b:
                nb[a].add(b); nb[b].add(a)
            quads_of[a].append(qi)
    sj0 = min(_plan_sj(P, q) for q in Q)
    moved = set()
    it = 0
    for it in range(1, n_iter + 1):
        change = 0.0
        for i in np.where(free)[0]:
            j = int(img[i])
            if j >= 0 and j < i:
                continue                                             # the pair is moved once, from its smaller index
            if j >= 0 and not free[j]:
                continue
            if j == i:                                               # a fixed point of rho (the centre): it stays
                continue
            qs = sorted({qq for k in ({int(i), j} if j >= 0 else {int(i)}) for qq in quads_of[k]})
            before = min(_plan_sj(P, Q[qq]) for qq in qs)
            old = {k: P[k].copy() for k in ({int(i), j} if j >= 0 else {int(i)})}
            # candidates: the neighbours' mean (Laplacian) and a pattern search around the node (8 directions, three step
            # sizes of the shortest edge at the node); the best that raises the smallest corner scaled Jacobian of its quads
            h0 = min(float(np.linalg.norm(P[k] - P[i])) for k in nb[i])
            cands = [np.mean(P[list(nb[i])], axis=0)]
            for f_ in (0.3, 0.1, 0.03):
                for t_ in np.linspace(0, 2 * np.pi, 8, endpoint=False):
                    cands.append(P[i] + f_ * h0 * np.array([np.cos(t_), np.sin(t_)]))
            best_q, best_p = before, None
            for cand in cands:
                if j >= 0:
                    P[i], P[j] = cand, rho(cand[None])[0]            # the partner follows: N = rho(N)
                else:
                    P[i] = cand
                qn = min(_plan_sj(P, Q[qq]) for qq in qs)
                if qn > best_q + 1e-12:
                    best_q, best_p = qn, cand.copy()
                for k, v in old.items():
                    P[k] = v
            if best_p is not None:
                P[i] = best_p
                if j >= 0:
                    P[j] = rho(best_p[None])[0]
                change = max(change, float(np.linalg.norm(P[i] - old[int(i)])))
                moved.update(old)
        if change < 1e-6:
            break
    return P, dict(moved=len(moved), free=int(free.sum()), iterations=it, sj_before=float(sj0), sj_after=float(min(_plan_sj(P, q) for q in Q)))


def _strip_parts(seg, Op, tol):
    """The pieces of a segment outside Omega' (and on its boundary: the strips need them as lines too)."""
    from shapely.geometry import LineString
    a, b = (np.asarray(v, float)[:2] for v in seg)
    if np.linalg.norm(a - b) < tol:
        return []
    g = LineString([a, b]).difference(Op.buffer(-1e-7))
    out = []
    for q in ([g] if g.geom_type == "LineString" else [x for x in getattr(g, "geoms", []) if x.geom_type == "LineString"]):
        P = np.asarray(q.coords, float)
        for k in range(len(P) - 1):
            if np.linalg.norm(P[k + 1] - P[k]) > tol:
                out.append((P[k], P[k + 1]))
    return out


def _merge(P, Q, tol):
    """Merge plan nodes closer than tol (the first one kept); returns (P, Q) compacted."""
    from scipy.spatial import cKDTree
    tree = cKDTree(P)
    rep = np.arange(len(P))
    for i, j in sorted(tree.query_pairs(tol)):
        ri, rj = rep[i], rep[j]
        while rep[ri] != ri:
            ri = rep[ri]
        while rep[rj] != rj:
            rj = rep[rj]
        if ri != rj:
            rep[max(ri, rj)] = min(ri, rj)
    for i in range(len(P)):
        r = i
        while rep[r] != r:
            r = rep[r]
        rep[i] = r
    return _compact(P, rep[Q])


def _compact(P, Q):
    used = np.unique(Q)
    m = -np.ones(len(P), int)
    m[used] = np.arange(len(used))
    return np.asarray(P, float)[used], m[Q]


def check_plan_symmetry(P, Q, inv, Op, tol=1e-6):
    """rho(N) = N on Omega': the largest distance from the image of a node of Omega' to the nearest node, and the quads of Omega'
    whose image is not a quad of N (as node sets)."""
    from scipy.spatial import cKDTree
    from shapely.geometry import Point
    rho = _rho(inv)
    Opb = Op.buffer(1e-7)
    cq = np.array([P[q].mean(axis=0) for q in Q])
    inO = np.array([Opb.contains(Point(*c)) for c in cq])
    nodes = np.unique(Q[inO])
    tree = cKDTree(P)
    d, k = tree.query(rho(P[nodes]))
    img = dict(zip(nodes.tolist(), k.tolist()))
    sets = {frozenset(q.tolist()) for q in Q}
    unpaired = sum(frozenset(img[int(a)] for a in q) not in sets for q in Q[inO])
    return dict(node_dist=float(d.max()) if len(d) else 0.0, nodes=int(len(nodes)), quads=int(inO.sum()), unpaired_quads=int(unpaired))


def _plan_quality(P, Q):
    """Smallest plan edge and smallest corner angle of the plan quads (the wedges' collapsed corners left out)."""
    e_min, ang = np.inf, np.inf
    for q in Q:
        X = P[q]
        for k in range(4):
            a, b, c = X[k - 1], X[k], X[(k + 1) % 4]
            if np.linalg.norm(b - c) > 1e-9:
                e_min = min(e_min, float(np.linalg.norm(b - c)))
            u, v = a - b, c - b
            if np.linalg.norm(u) > 1e-9 and np.linalg.norm(v) > 1e-9:
                ang = min(ang, float(np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1)))))
    return dict(edge_min=e_min, angle_min=ang)


def snap_involution(inv, tol, h):
    """The plan map of a nearly flat assembly snapped to the exact involution (case key "conforming_tol" [mm], user 29 Nov 2026: "the
    same for the hex, the nodes are not matching" on the WB2.0 unit, whose c = 80 mm lies 0.02 mm from c_flat, so every placement
    turns the vertical by 0.006 deg and drops 0.02 mm): accepted when the drift of the columns over h (curved_drift), the drop t_z and
    the departure of L from a matrix of 0 and +-1 are all below tol; L is rounded, c kept, the centre c/2 (point reflection) or
    solved. The bodies keep their own placements, so the contact faces match node for node to within the drift and the drop."""
    L = np.asarray(inv["L"], float); Ls = np.round(L)
    drift, dz, dL = curved_drift(inv, h), abs(float(inv["t"][2])), float(np.abs(L - Ls).max())
    if drift > tol or dz > tol or dL > 1e-6 or inv["spread"] > 1e-6:
        raise ValueError(f"the pairs turn the vertical by more than conforming_tol {tol:g} mm: drift {drift:.3g} mm over h, drop {dz:.3g} mm, "
                         f"|L - round(L)| {dL:.2e}, spread {inv['spread']:.2e}")
    c = np.asarray(inv["c"], float)
    centre = np.linalg.solve(np.eye(2) - Ls, c) if abs(np.linalg.det(np.eye(2) - Ls)) > 1e-12 else None
    R = np.eye(3); R[:2, :2] = Ls
    return dict(inv, L=Ls, c=c, centre=centre, vertical=True, involution=float(np.abs(Ls @ Ls - np.eye(2)).max() + np.abs(Ls @ c + c).max()),
                R=R, t=np.r_[c, 0.0], snapped=dict(tol=float(tol), drift=drift, drop=dz, dL=dL))


def module_inputs(solids, mod, kind, quadrant="ur", tol=None):
    """What module_plan needs, from the assembly: the quadrant solid Q (module frame, x, y >= 0: real_assembly.module_quarter_solids),
    the involution of the pairs, the floors of every web of the assembly brought into the quadrant (module frame, mirrored), and
    the O-grid squares of every bolt hole registered on its contact plane (joint_matched.register_holes, the same rule as the
    matched joint) brought into the quadrant. Returns dict(Q, E, inv, pairs, walls, extra, squares, holes (the registration per
    body hole, global frame))."""
    from .geometry import touching_facets
    from .joint_matched import contact_regions, register_holes
    from .real_assembly import module_quarter_solids
    from .swept_mesh import _classify, _segments_of, web_hosts
    if quadrant != "ur":
        raise ValueError("module_plan is set up on the quadrant ur (x, y >= 0)")
    E = module_solid(mod, kind)
    Q = module_quarter_solids(mod, kind)[0]
    pairs, walls = module_pairs(solids, E)
    inv = plan_involution(pairs, quadrant)
    if tol and (not inv["vertical"] or inv["involution"] > 1e-9):         # a nearly flat assembly (conforming_tol, snap_involution)
        inv = snap_involution(inv, float(tol), float(mod.h))
    if not inv["vertical"]:
        raise ValueError("the pairs turn the vertical (a curved assembly, or a module off flat: c differs from c_flat(a, gamma)): the shared "
                         "vertical-column plan is not exact there, see curved_drift; for a flat design take c = c_flat (geometry.flat_c), or "
                         "accept the drift with \"conforming_tol\" [mm]")
    if inv["spread"] > 1e-6 or inv["involution"] > 1e-9:
        raise ValueError(f"the pairs are not one plan involution (spread {inv['spread']:.2e}, rho o rho - id {inv['involution']:.2e})")
    by = {s["index"]: s for s in solids}
    host = web_hosts(solids)
    Om = _plan_poly(Q, _classify(Q)[0])
    extra = []
    for w, m in host.items():
        W = by[w]
        Xm = to_module(by[m], W["X"])
        Wm = dict(W, X=Xm)
        for a, b in _segments_of(Wm, _classify(dict(Wm, normals=np.asarray(W["normals"], float) @ np.asarray(by[m]["transform"][0], float)))[0]):
            for M in MIRRORS.values():
                extra += _clip((np.r_[a, 0.0] @ M, np.r_[b, 0.0] @ M), Om.buffer(1e-9), 1e-6)
    from shapely.geometry import Polygon as _Pg
    rho = _rho(inv)
    Op = Om.intersection(_Pg(rho(np.asarray(Om.exterior.coords, float))).buffer(0))
    extra = extra + _close_dangling(extra, [(a[:2], b[:2]) for a, b in _segments_of(Q, _classify(Q)[0] + _classify(Q)[1])], Om, Op)
    # bolt O-grid squares, registered on the contact planes as the matched joint does
    S2 = [dict(s, holes=[dict(h) for h in s.get("holes") or []]) for s in solids]
    conf = {frozenset((w, m)) for w, m in host.items()}
    regs, _ = contact_regions(S2, [p for p in touching_facets(S2) if frozenset((p[0], p[2])) not in conf], conf)
    rep = register_holes(S2, regs)
    bad = [o for o in rep if not o["fits"]]
    if bad:
        raise ValueError(f"the O-grid square of bolt(s) {[o['bolt'] for o in bad]} does not fit in its contact region")
    squares, holes = [], {}
    for s in S2:
        for k, h in enumerate(s.get("holes") or []):
            if not h.get("matched"):
                continue
            mt = h["matched"]
            holes[(s["index"], k)] = mt
            sq = np.array([mt["cs"] + mt["w"] * (a * mt["e1"] + b * mt["e2"]) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
            P = to_module(by[s["index"]], sq)
            q = quadrant_of(P[:, :2])
            P = P @ MIRRORS[q]                                         # into the quadrant ur
            P2 = P[:, :2]
            if _shoelace2(P2) < 0:
                P2 = P2[::-1]
            if not any(np.abs(P2.mean(0) - S_.mean(0)).max() < 1e-6 for S_ in squares):
                squares.append(P2)
    if inv.get("snapped"):                                            # a nearly flat assembly: the squares exactly symmetric under the snapped rho
        squares = _symmetric_squares(squares, inv, 10 * float(inv["snapped"]["tol"]))
    return dict(Q=Q, E=E, inv=inv, pairs=pairs, walls=walls, extra=extra, squares=squares, holes=holes, n_bolts=len(rep),
                regions=regs, registration=rep)


def _symmetric_squares(squares, inv, tol):
    """The O-grid squares of the bolt holes made exactly symmetric under the snapped plan map rho (snap_involution): a square A and
    its partner B (rho of A within tol of B, corner for corner in some order) become B' = the mean of B and rho(A), A' = rho(B'), so
    the plan gets one line where the two placements of a slightly tilted assembly gave two lines 0.01 mm apart (the WB2.0 unit, 29 Nov
    2026); a square that is its own image becomes the mean of itself and its image. A square without a partner is kept."""
    if not squares:
        return squares
    L, c = np.asarray(inv["L"], float), np.asarray(inv["c"], float)
    rho = lambda P: np.asarray(P, float)[..., :2] @ L.T + c               # noqa: E731
    S = [np.asarray(q, float) for q in squares]
    out, done = list(S), set()
    for i, A in enumerate(S):
        if i in done:
            continue
        RA = rho(A)
        for j, B in enumerate(S):
            if j in done:
                continue
            d = np.linalg.norm(RA[:, None, :] - B[None, :, :2], axis=2)        # corner k of rho(A) against every corner of B
            perm = d.argmin(axis=1)
            if len(set(perm.tolist())) != len(A) or d[np.arange(len(A)), perm].max() >= tol:
                continue
            Bn = B.copy(); Bn[perm, :2] = 0.5 * (B[perm, :2] + RA)         # B' = (B + rho(A)) / 2, corner for corner
            if j == i:                                                     # its own image: then rho(B') = B' as rho is an involution
                out[i] = Bn
            else:
                An = A.copy(); An[:, :2] = rho(Bn[perm])
                out[i], out[j] = An, Bn
            done |= {i, j}
            break
    return [q.tolist() for q in out] if isinstance(squares[0], list) else out


def _shoelace2(P):
    P = np.asarray(P, float)
    return 0.5 * float(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]))


def _square_connectors(squares, lines, Om, snap=0.35):
    """Cut lines from the convex corners of every cluster of overlapping squares (their union), along the ray from the cluster's
    centroid, to the first crossing with one of ``lines`` or with the boundary of Omega; the end snaps to a line vertex closer
    than ``snap`` times the half width of the cluster."""
    from shapely.geometry import LineString, Polygon
    from shapely.ops import unary_union
    polys = [Polygon(np.asarray(S, float)).buffer(0) for S in squares]
    clusters, seen = [], set()
    for i in range(len(polys)):                                       # overlap clusters (connected components)
        if i in seen:
            continue
        comp, stack = [], [i]
        seen.add(i)
        while stack:
            a = stack.pop()
            comp.append(a)
            for b in range(len(polys)):
                if b not in seen and polys[a].intersects(polys[b]):
                    seen.add(b)
                    stack.append(b)
        clusters.append(unary_union([polys[k] for k in comp]))
    segs = [LineString([np.asarray(a, float)[:2], np.asarray(b, float)[:2]]) for a, b in lines if np.linalg.norm(np.subtract(a[:2], b[:2])) > 1e-9]
    segs.append(Om.exterior)
    verts = np.array([np.asarray(p, float)[:2] for a, b in lines for p in (a, b)])
    out = []
    for U in clusters:
        P = np.asarray(U.exterior.coords, float)[:-1]
        c = np.asarray(U.centroid.coords, float)[0]
        half = 0.5 * min(np.ptp(P[:, 0]), np.ptp(P[:, 1]))
        sgn = np.sign(_shoelace2(P))
        for k in range(len(P)):
            a, b, d_ = P[k - 1], P[k], P[(k + 1) % len(P)]
            if sgn * ((b[0] - a[0]) * (d_[1] - b[1]) - (b[1] - a[1]) * (d_[0] - b[0])) <= 0:
                continue                                              # reflex (or straight) corner of the union
            u = (b - c) / np.linalg.norm(b - c)
            ray = LineString([b + 1e-9 * u, b + 1e4 * u])
            best = None
            for g in segs:
                x = ray.intersection(g)
                if x.is_empty:
                    continue
                pts = [np.asarray(q.coords, float)[0] for q in (getattr(x, "geoms", None) or [x])]
                for q in pts:
                    t = (q - b) @ u
                    if t > 1e-6 and (best is None or t < best[0]):
                        best = (t, q, g)
            if best is None:
                continue
            end = best[1]
            # the vertices near the end: line ends and the crossings of the hit line with the others (a crease that crosses the
            # boundary of Omega' next to the end would leave a sliver between them)
            cand = [v for v in verts]
            for g in segs:
                if g is best[2]:
                    continue
                x = best[2].intersection(g)
                if not x.is_empty and x.geom_type in ("Point", "MultiPoint"):
                    cand += [np.asarray(q.coords, float)[0] for q in (getattr(x, "geoms", None) or [x])]
            cand = np.array(cand) if cand else np.zeros((0, 2))
            near = np.linalg.norm(cand - end, axis=1) if len(cand) else np.array([np.inf])
            if near.min() < snap * half:
                end = cand[int(np.argmin(near))]
            out.append((b.copy(), end.copy()))
    return out


# ─── step 3: the assembly by placement ───────────────────────────────────────────────────────────

def reference_solids(ref, case=None):
    """The solids of the reference case ``ref`` (a case file: a path, or a name in the folder of ``case["_path"]`` or in
    outputs/tailored_campaign/cases) as run_nl builds them: case_solids, its lines, its bolts and the bolt model (nlrun.bolt_config:
    the hole radius and the head circle). Returns (solids, case_ref, mod)."""
    import json
    from pathlib import Path
    from .geometry import apply_lines, build_module, resolve_instructions
    from .real_assembly import case_bolts, case_solids
    p = Path(str(ref))
    if not p.suffix:
        p = p.with_suffix(".json")
    if not p.is_absolute() and not p.exists():
        p = Path(__file__).resolve().parents[1] / "outputs" / "tailored_campaign" / "cases" / p.name
    c = json.loads(p.read_text())
    if case is not None and case.get("parameters"):
        # the reference gives the configuration (stacking, bolts, webs), the module is the case's own: at another design p (X(p))
        # the reference is taken at p too
        c = dict(c, parameters=dict(case["parameters"]))
    m = c.get("material") or {}
    mod = build_module({**c["parameters"], **{k: m[k] for k in ("l_x", "l_y", "n_layers") if k in m}})
    S = apply_lines(case_solids(c, mod, c.get("kind", "TMSE"), resolve_instructions(c.get("assembly", "unit")))[0], c)
    B = case_bolts(c, S)
    from .nlrun import bolt_config
    bolt_config(c, B, S)
    return S, c, mod


def _same_seg(s1, s2, tol=1e-6):
    a1, b1 = (np.asarray(v, float)[:2] for v in s1)
    a2, b2 = (np.asarray(v, float)[:2] for v in s2)
    return (np.abs(a1 - a2).max() < tol and np.abs(b1 - b2).max() < tol) or (np.abs(a1 - b2).max() < tol and np.abs(b1 - a2).max() < tol)


def _plan_inputs_of_reference(ref, case, inp, mod, kind):
    """The module plan of a body set from the inputs of reference configurations (case key "conforming_plan", one case name or a
    list: criterion E of iteration 2, user 29 Nov 2026: "the conforming mesh should be there, with and without assembly and bolts,
    so we have equivalence"): the lines (the floors of every web variant) and the O-grid squares of all of them and of this
    configuration, without duplicates and in a canonical order, so every configuration that names the same references meshes the
    same module plan; the module, its parameters and the involution must be the same."""
    refs = [ref] if isinstance(ref, str) else list(ref)
    extra, squares = [], []
    sources = []
    for rf in refs:
        S, c, mod_r = reference_solids(rf, case)
        if c.get("kind", "TMSE") != kind:
            raise ValueError(f"conforming_plan {rf!r}: the reference has another module kind")
        r = module_inputs([dict(s_, holes=[dict(h) for h in s_.get("holes") or []]) for s_ in S], mod_r, kind, tol=(case or {}).get("conforming_tol"))
        if np.abs(np.asarray(r["inv"]["c"]) - np.asarray(inp["inv"]["c"])).max() > 1e-9:
            raise ValueError(f"conforming_plan {rf!r}: the reference pairs the facets by another involution")
        sources.append((r["extra"], r["squares"]))
    sources.append((inp["extra"], inp["squares"]))
    n_ref_e = n_ref_s = 0
    for k, (ex, sq) in enumerate(sources):
        for e in ex:
            if not any(_same_seg(e, f) for f in extra):
                extra.append(e)
        for q in sq:
            if not any(np.abs(q.mean(0) - q2.mean(0)).max() < 1e-6 and np.abs(np.ptp(q, 0) - np.ptp(q2, 0)).max() < 1e-6 for q2 in squares):
                squares.append(q)
        if k == len(sources) - 2:
            n_ref_e, n_ref_s = len(extra), len(squares)

    def key_seg(e):
        a, b = (tuple(np.round(np.asarray(v, float)[:2], 6)) for v in e)
        return min(a, b) + max(a, b)
    canon = []
    for e in extra:                                                  # each segment from its smaller end, the list sorted
        a, b = (np.asarray(v, float) for v in e)
        canon.append((a, b) if tuple(np.round(a[:2], 6)) <= tuple(np.round(b[:2], 6)) else (b, a))
    extra = sorted(canon, key=key_seg)
    squares = sorted(squares, key=lambda q: tuple(np.round(q.mean(0), 6)))
    return dict(extra=extra, squares=squares, plan_source=refs, own_extra_added=len(extra) - n_ref_e,
                own_squares_added=len(squares) - n_ref_s)


def module_plan_full(plan, tol=1e-6):
    """The plan quad mesh of the whole module E: N of the quadrant ur and its mirror images in x and y (nodes on x = 0, y = 0
    merged). Returns (P (n, 2), quads (m, 4) ccw, quadrant of each quad)."""
    P0, Q0 = np.asarray(plan["P"], float), np.asarray(plan["quads"], int)
    Ps, Qs, tags, off = [], [], [], 0
    for name, M in MIRRORS.items():
        P = P0 * np.diag(M)[:2]
        Q = Q0 if np.linalg.det(M[:2, :2]) > 0 else Q0[:, ::-1]
        Ps.append(P); Qs.append(Q + off); tags += [name] * len(Q); off += len(P)
    P, Q = _merge(np.vstack(Ps), np.vstack(Qs), tol)
    return P, Q, np.array(tags)


def _body_domain(E, s):
    """The plan of the body s in the module frame (the union of its lower faces), shapely."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    from .swept_mesh import _classify
    A = np.asarray(s["transform"][0], float)
    low = [fi for fi in range(len(s["faces"])) if (np.asarray(s["normals"][fi], float) @ A)[2] < -1e-3]
    return unary_union([Polygon(to_module(s, s["X"][s["faces"][fi]])[:, :2]).buffer(0) for fi in low])


def _lift_E(E, P2):
    """3-D points of the module frame on the lower faces of E over the plan points P2."""
    return _lift(E, P2)


def mesh_assembly_conforming(solids, l_e, case=None, mod=None, n_layers=1, planes=(), hole_size=None, tol=1e-3, webs="conforming",
                             sweep="vertical", tips="wedge", element="HEX27", counts=None, log=None, plan=None):
    """Step 3: the swept mesh of a symmetric-waterbomb assembly whose contact faces conform node for node (module doc): the module
    plan N (module_plan) placed into every body by its map T_i (the quads of its quadrants imported as plan cells, one element edge
    each), the bolt O-grids registered on the contact planes, every body then meshed by swept_mesh.mesh_assembly_swept as before
    (webs as caps of their piece). ``case`` (or ``mod``) gives the module. The mesh carries ``joint`` in the form of the matched
    joint (regions, walls, colours, pairs [slave, master], pair_region, mismatch, ...) and ``conforming_info``."""
    from .geometry import build_module
    from .joint_matched import _inside, check_match, colours, contact_regions
    from .swept_mesh import _placement, mesh_assembly_swept, web_hosts
    log = log or (lambda *a, **k: None)
    t0 = time.time()
    # ``counts``: None, or the recorded topology of a base design (mesh.conforming_topology: dict(plan, bodies)), given again
    # (X(p), iteration 2, 29 Nov 2026): the module plan and every body with the counts of the base, no integer program
    want = str(element).upper()
    if want not in ("HEX27", "TET10"):
        raise ValueError("joint 'conforming' is built on the Quad9 faces of the Hex27 (or the TET10 cut of it): use HEX27 or TET10")
    element = "HEX27"
    if sweep != "vertical":
        raise ValueError("joint 'conforming' needs the vertical sweep (the plan nodes of a contact face are its nodes)")
    tol = min(float(tol), 1e-3)                                       # as the matched joint: the imported quads keep vertices 0.05 mm apart
    if mod is None:
        m = (case or {}).get("material") or {}
        mod = build_module({**((case or {}).get("parameters") or {}), **{k: m[k] for k in ("l_x", "l_y", "n_layers") if k in m}})
    kind = (case or {}).get("kind", "TMSE")
    solids = [dict(s, holes=[dict(h) for h in s.get("holes") or []]) for s in solids]
    by = {s["index"]: s for s in solids}
    inp = module_inputs(solids, mod, kind, tol=(case or {}).get("conforming_tol"))
    ref = (case or {}).get("conforming_plan")
    if ref:
        inp = dict(inp, **_plan_inputs_of_reference(ref, case, inp, mod, kind))
    # "hole_mesh": "tri" (default since 29 Nov 2026) or "ogrid" (old path) (user, 29 Nov 2026: "the mesh does not look good because of this O ring, I dont think we
    # need that" and "you can do an hexa dominated mesh and near the holes you can add triangles"): with "tri" the module plan has no
    # O-grid squares, and each bolt gets a triangle patch in a cavity of the plain quad mesh (tri_patches)
    hole_mesh = hole_mesh_of(case)
    plan_mesh = plan_mesh_of(case, want)
    # the bolt holes: radius and the nodes on the circle (as tri_patches), for the size field of the triangle plan
    r_h = [float(h["r"]) for s in solids for h in (s.get("holes") or []) if h.get("bolt") is not None and h.get("r")]
    r_b = min(r_h) if r_h else None
    M_h = 4 * max(2, int(math.ceil(2 * math.pi * r_b / (4 * (float(hole_size) if hole_size else r_b))))) if r_b else None
    if plan is None and plan_mesh == "tri":
        plan = module_plan_tri(inp["Q"], inp["inv"], l_e, extra=inp["extra"], centres=[np.asarray(S_, float).mean(axis=0) for S_ in inp["squares"]],
                               h0=None if r_b is None else 2 * math.pi * r_b / M_h, r0=r_b or 0.0, grad=float((case or {}).get("plan_grad", PLAN_GRAD)),
                               tol=tol, log=log, topo=None if counts is None else counts["plan"])
    if plan is None:
        plan = module_plan(inp["Q"], inp["inv"], l_e, extra=inp["extra"], squares=inp["squares"] if hole_mesh == "ogrid" else (),
                           tol=tol, tips=tips, log=log, topo=None if counts is None else counts["plan"],
                           smooth=str((case or {}).get("plan_smooth", "none")), **({} if hole_mesh == "ogrid" else dict(sym_boundary=True, max_rounds=6)))
    t_plan = time.time() - t0
    PF, QF, _ = module_plan_full(plan)
    E = inp["E"]
    cenF = np.array([PF[q].mean(axis=0) for q in QF])
    host = web_hosts(solids, tol)
    prescribed = {}
    from shapely.geometry import Point, Polygon
    patches = (tri_patches(solids, inp, PF, QF, E, hole_size=hole_size, log=log, given=None if counts is None else counts.get("patches"),
                           mode=hole_mesh, l_e=l_e, grad=float((case or {}).get("plan_grad", PLAN_GRAD)))
               if hole_mesh in ("tri", "graded") else None)
    for s in solids:
        if s["index"] in host or s["index"] not in module_frames(solids):
            continue
        dom = _body_domain(E, s)
        domb = dom.buffer(1e-6)
        keep = np.array([domb.contains(Point(*c)) for c in cenF])
        # the bolt O-grid squares of this body (registered on the contact plane): their quads are left to the body's own O-grid
        sqs, cav = [], []
        for k, h in enumerate(s.get("holes") or []):
            mt = inp["holes"].get((s["index"], k))
            if mt is None:
                continue
            if patches is not None:                                   # hole_mesh "tri": the cavity of the bolt's triangle patch
                rec = patches[int(h["bolt"])]
                h["matched"] = dict(mt, cuts=False, tri=rec)
                sqs.append(Polygon(to_module(s, rec["poly3"])[:, :2]).buffer(1e-6))
                P3 = np.asarray(rec["poly3"], float)                  # its boundary edges divided once (also where it meets the body's edge)
                cav += [(P3[i].copy(), P3[(i + 1) % len(P3)].copy()) for i in range(len(P3))]
                continue
            h["matched"] = dict(mt, cuts=False)
            sq = np.array([mt["cs"] + mt["w"] * (a * mt["e1"] + b * mt["e2"]) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
            sqs.append(Polygon(to_module(s, sq)[:, :2]).buffer(1e-6))
        if sqs:
            keep &= np.array([not any(pg.contains(Point(*c)) for pg in sqs) for c in cenF])
        Qb = QF[keep]
        Eb = _edges_of_quads(PF, Qb, tol)
        used = np.unique(np.array(Eb).ravel()) if Eb else np.zeros(0, int)
        L3 = {}
        if len(used):
            X3 = _lift_E(E, PF[used])
            A, b = (np.asarray(v, float) for v in s["transform"])
            X3 = X3 @ A.T + b
            L3 = dict(zip(used.tolist(), X3))
        segs = [(L3[a], L3[b_]) for a, b_ in Eb] + cav
        outline = np.asarray(dom.exterior.coords, float)[:-1]
        A, b = (np.asarray(v, float) for v in s["transform"])
        s["joint_segs"] = segs
        s["joint_keep"] = [_lift_E(E, outline) @ A.T + b]
        s["plan_tri"] = plan_mesh == "tri"                            # every imported triangle one wedge (swept_mesh._plain_tri)
        prescribed[s["index"]] = [(p, q, 1) for p, q in segs]
        s["conforming_quads"] = int(len(Qb))
    t1 = time.time()
    mesh = mesh_assembly_swept(solids, l_e, n_layers=n_layers, planes=planes, hole_size=hole_size, prescribed=prescribed, tol=tol,
                               webs=webs, sweep=sweep, tips=tips, element=element, counts=None if counts is None else counts["bodies"])
    t_mesh = time.time() - t1
    from .geometry import touching_facets
    conf = {frozenset((w, m_)) for w, m_ in host.items()}
    regions, walls = contact_regions(solids, [p for p in touching_facets(solids) if frozenset((p[0], p[2])) not in conf], conf)
    col = colours(regions)
    info = check_match(mesh, regions, col)
    faces = check_face_pairs(mesh, regions, col, info)
    both = check_conforming(mesh, regions, col)["totals"]           # both directions, areas, straddling faces (29 Nov 2026)
    masters = sorted(k for k, c in col.items() if c == 0)
    slaves = sorted(k for k, c in col.items() if c == 1)
    mesh.joint = dict(regions=regions, walls=walls, colours=col, holes=[], masters=masters, slaves=slaves, imported={},
                      seconds=dict(plan=t_plan, mesh=t_mesh, total=time.time() - t0), kind="conforming", **info)
    mesh.conforming_info = dict(plan=dict(quads=int(len(plan["quads"])), nodes=int(len(plan["P"])), rounds=plan["rounds"], check=plan["check"],
                                          quality=plan["quality_plan"]), faces=faces, involution=dict(L=inp["inv"]["L"].tolist(), c=inp["inv"]["c"].tolist(),
                                          spread=inp["inv"]["spread"]), seconds=mesh.joint["seconds"], n_bolts=inp["n_bolts"], check=both,
                                plan_source=inp.get("plan_source", "own"), plan_added=(inp.get("own_extra_added"), inp.get("own_squares_added")))
    mesh.module_plan = plan
    mesh.hole_mesh = hole_mesh
    mesh.plan_mesh = plan_mesh
    if patches is not None:
        mesh.conforming_info["tri_patches"] = {b: dict(K=len(r_["B"]), M=r_["M"], quads_removed=r_["n_removed"], triangles=len(r_["tris"]),
                                                       R_cav=r_["R_cav"], min_angle_deg=r_["min_angle_deg"], sj_wedge_est=r_["sj_wedge_est"]) for b, r_ in patches.items()}
    from .swept_mesh import plan_topology
    mesh.conforming_topology = dict(plan=plan["topology"], bodies={i: plan_topology(r) for i, r in mesh.parts.items()
                                                                   if "counts" in r and "host" not in r})
    if patches is not None:                                           # hole_mesh "tri": the patches of every bolt (X(p))
        mesh.conforming_topology["patches"] = {b: dict(sel=r_["sel"], loop=r_["loop"], tris=[[list(v) for v in t] for t in r_["tris"]],
                                                       I=np.asarray(r_.get("I", np.zeros((0, 2))), float).tolist(),
                                                       B0=np.asarray(r_["B0"], float).tolist(), mvc=r_.get("mvc"))
                                               for b, r_ in patches.items()}
    log(f"conforming joint: module plan {len(plan['quads'])} quads in the quadrant ({plan['rounds']} rounds, rho(N) = N to "
        f"{plan['check']['node_dist']:.1e} mm); {len(regions)} contact regions ({len(walls)} wall pairs node to surface), {info['n_pairs']} "
        f"node pairs, mismatch {info['mismatch']:.2e} mm, {info['unmatched']} without a partner; Quad9 faces paired {faces['paired']} of "
        f"{faces['slave_faces']}; {mesh.joint['seconds']['total']:.1f} s")
    if want == "TET10":
        mesh = _tet10_conforming(mesh, regions, col, log)
    return mesh


def _tet10_conforming(mesh, regions, col, log=print):
    """The TET10 of the conforming Hex27 (user, 29 Nov 2026: "all meshs of the assemblies should be conforming"; the tailored TET):
    the Hex20 part of every Hex27 cut into tetrahedra (swept_mesh.tet10_of) with the ids of the paired nodes made one in the diagonal
    rule, so both faces of a contact take the same diagonal; then the node pairs found again on the TRI6 faces (corners, edge mids
    and the mid nodes of the new diagonals), with positive weights on them (joint_matched.tri6_weights)."""
    from types import SimpleNamespace
    from .swept_mesh import tet10_of
    from .joint_matched import check_match
    n = len(mesh.nodes)
    parent = np.arange(n)
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for a, b in np.asarray(mesh.joint["pairs"], int):
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    canon = np.array([find(i) for i in range(n)])
    m20 = SimpleNamespace(hexes=np.asarray(mesh.hexes)[:, :20], nodes=mesh.nodes, node_module=mesh.node_module, hex_module=mesh.hex_module,
                          facet_quads={k: np.asarray(v)[:, :8] for k, v in mesh.facet_quads.items()}, edge_segs=mesh.edge_segs, ties=mesh.ties,
                          solids=mesh.solids, l_e=mesh.l_e, holes=mesh.holes, hole_size=mesh.hole_size, n_layers=mesh.n_layers,
                          conforming=mesh.conforming, webs=mesh.webs, sweep=mesh.sweep, tips=mesh.tips, sweeps=getattr(mesh, "sweeps", {}),
                          quality=mesh.quality, geom_tol=getattr(mesh, "geom_tol", 2e-3))
    tm = tet10_of(m20, canon=canon)
    info = check_match(tm, regions, col)
    tm.joint = dict(mesh.joint, **info)
    tm.conforming_info = dict(mesh.conforming_info, tet10=dict(pairs=info["n_pairs"], mismatch=info["mismatch"], unmatched=info["unmatched"]))
    for k in ("module_plan", "hole_mesh", "plan_mesh", "conforming_topology", "parts"):
        if hasattr(mesh, k):
            setattr(tm, k, getattr(mesh, k))
    log(f"conforming joint, TET10: {len(tm.tets)} tetrahedra of the conforming Hex27, the paired diagonals alike; {info['n_pairs']} node pairs "
        f"on the TRI6 faces, mismatch {info['mismatch']:.2e} mm, {info['unmatched']} without a partner")
    return tm


HOLE_MESH = ("ogrid", "tri", "graded")
PLAN_MESH = ("quad", "tri")
#: the growth of the element size from the hole edge [mm per mm] (plan_tri.size_field); case key "plan_grad"
PLAN_GRAD = 0.4


def hole_mesh_of(case):
    """The case key "hole_mesh": "graded" (default since 29 Nov 2026, second change of the day), "tri" or "ogrid" (old paths).
      graded  no ring at all: the cavity around the bolt in graded triangles from the hole circle out (plan_tri), the head and the
              nut on the part of the faces inside the washer circle (nlrun.discrete_shanks clips them); user, 29 Nov 2026: "they still
              have the O around" and, asked, "Keep hole, no ring"
      tri     one ring of quads from the hole to the washer circle, the strip triangulation out to the cavity (zip_loops); user,
              29 Nov 2026: "remove the O ring, it is destroying the mesh, it is not smooth, there are too many small elements"
      ogrid   the O-grid block per bolt hole (before 29 Nov 2026)"""
    v = str((case or {}).get("hole_mesh", "graded"))
    if v not in HOLE_MESH:
        raise ValueError(f"hole_mesh {v!r}: one of {HOLE_MESH}")
    return v


def plan_mesh_of(case, element="HEX27"):
    """The case key "plan_mesh": "tri" (the module plan in isotropic graded triangles, module_plan_tri: every element a wedge, TET10
    Gmsh-like) or "quad" (module_plan). Default "tri" for the tailored TET10 (TET10T), "quad" otherwise (user, 29 Nov 2026: "Make the
    one Hex dominated and the other only tet" and "the parametrized mesh should look like similar the tetmesh from gmesh")."""
    v = (case or {}).get("plan_mesh")
    if v is None:
        v = "tri" if str(element).upper() == "TET10" and (case or {}).get("mesh_profile") == "tailored" else "quad"
    if v not in PLAN_MESH:
        raise ValueError(f"plan_mesh {v!r}: one of {PLAN_MESH}")
    return v


def body_plan_tri(solids, l_e, tol=1e-3, log=None):
    """The triangle plan (plan_mesh "tri") of bodies meshed without the conforming joint (a single module, its quarter): per body the
    plan arrangement of its faces (swept_mesh.plan_arrangement) and the footprints of its webs triangulated (plan_tri.triangulate,
    uniform size l_e), the triangles imported as the body's plan (joint_segs, one interval each: every triangle one wedge,
    swept_mesh._plain_tri). Bodies with bolt holes or placed tilted are refused (the conforming joint meshes those). Returns the
    prescribed divisions {body: [(p, q, 1)]} for mesh_assembly_swept."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    from .plan_tri import size_field, triangulate, quality as tri_quality
    from .swept_mesh import _classify, _placement, _segments_of, plan_arrangement, web_hosts
    log = log or (lambda *a, **k: None)
    host = web_hosts(solids, tol)
    by = {s["index"]: s for s in solids}
    pre = {}
    for s in solids:
        if s["index"] in host:
            continue
        if s.get("holes"):
            raise ValueError(f"plan_mesh 'tri': body {s['index']} has bolt holes; an assembly is meshed with the conforming joint")
        if _placement(s)[0] is not None:
            raise ValueError(f"plan_mesh 'tri': body {s['index']} is placed tilted (its own frame); not supported for the triangle plan")
        arr, cells = plan_arrangement(s, tol)
        region = unary_union([Polygon(arr.V[c["loop"]]).buffer(0) for c in cells]).buffer(0)
        if region.geom_type != "Polygon":
            raise ValueError(f"plan_mesh 'tri': the plan of body {s['index']} is not one polygon")
        segs = {(min(a, b), max(a, b)) for c in cells for a, b in zip(c["loop"], c["loop"][1:] + c["loop"][:1])}
        segs = [(arr.V[a], arr.V[b]) for a, b in segs]
        if s.get("cuts"):                                             # the lines on its facets (swept_mesh._line_segments): lines of the plan
            from .swept_mesh import _line_segments
            segs += [(np.asarray(a, float)[:2], np.asarray(b, float)[:2]) for a, b in _line_segments(s, tol)]
        for w, m_ in host.items():                                    # the footprints of its webs (caps): lines of the plan
            if m_ == s["index"]:
                W = by[w]
                segs += [(np.asarray(a, float)[:2], np.asarray(b, float)[:2]) for a, b in _segments_of(W, _classify(W)[0])]
        o = triangulate(region, segs, size_field(l_e))
        P, T = o["P"], o["T"]
        E = sorted({(min(int(a), int(b)), max(int(a), int(b))) for t in T for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))})
        lift = lambda p: np.array([p[0], p[1], 0.0])                  # noqa: E731  (vertical columns: the sweep reads x, y)
        s["joint_segs"] = [(lift(P[a]), lift(P[b])) for a, b in E]
        s["joint_keep"] = [np.column_stack([np.asarray(region.exterior.coords, float)[:-1], np.zeros(len(region.exterior.coords) - 1)])]
        s["plan_tri"] = True
        pre[s["index"]] = [(p_, q_, 1) for p_, q_ in s["joint_segs"]]
        q = tri_quality(P, T)
        log(f"plan_mesh tri: body {s['index']}: {len(T)} triangles, smallest angle {q['angle_min_deg']:.1f} deg, mean radius ratio {q['q_mean']:.2f}")
    return pre


def _tri_angles(P):
    """The three angles [rad] of the triangle P (3, 2)."""
    out = []
    for i in range(3):
        a, b = P[(i + 1) % 3] - P[i], P[(i + 2) % 3] - P[i]
        out.append(math.acos(float(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1.0, 1.0))))
    return out


def _cross2(a, b):
    return float(a[0] * b[1] - a[1] * b[0])


def zip_loops(B, C, score=None):
    """Triangles between two loops around the origin, both counter-clockwise and star-shaped from it: B (K, 2) outside, C (M, 2)
    inside (a circle). The strip triangulation of two contours (Fuchs, Kedem & Uselton 1977): from the pair of B and C closest in
    angle, each triangle is (C_j, B_i, B_i+1) (a step on B) or (C_j, B_i, C_j+1) (a step on C), K + M triangles; the path through
    the (K + 1) x (M + 1) grid of steps is chosen by dynamic programming to maximise the worst triangle score, among the paths whose
    triangles all have positive area. ``score(tri)`` -> (value, k): the score of the triangle tri = [(0, i) or (1, j)] x 3 (counter-
    clockwise) with its corner k collapsed; None: the smallest angle, the sharpest corner collapsed. Returns the triangles, each
    counter-clockwise with its collapsed corner last (the tip of the wedge). Raises ValueError when no path has only positive
    triangles."""
    K, M = len(B), len(C)
    th = np.arctan2(B[:, 1], B[:, 0])
    ph = np.arctan2(C[:, 1], C[:, 0])
    i0 = int(np.argmin(np.abs(np.angle(np.exp(1j * (th - ph[0]))))))
    xy = lambda v: B[v[1]] if v[0] == 0 else C[v[1]]                       # noqa: E731
    if score is None:
        def score(tri):
            ang = _tri_angles(np.array([xy(v) for v in tri]))
            return min(ang), int(np.argmin(ang))
    memo = {}

    def q_of(t):
        tri = tuple((0, (i0 + v[1]) % K) if v[0] == 0 else (1, v[1] % M) for v in t)
        if tri not in memo:
            P = np.array([xy(v) for v in tri])
            memo[tri] = (-np.inf, 0) if _cross2(P[1] - P[0], P[2] - P[0]) <= 1e-12 else score(list(tri))
        return memo[tri]
    best = np.full((K + 1, M + 1), -np.inf)
    back = np.zeros((K + 1, M + 1), int)                              # 0: came by a step on B, 1: by a step on C
    best[0, 0] = np.inf
    for i in range(K + 1):
        for j in range(M + 1):
            if i > 0:
                v = min(best[i - 1, j], q_of(((1, j), (0, i - 1), (0, i)))[0])
                if v > best[i, j]:
                    best[i, j], back[i, j] = v, 0
            if j > 0:
                v = min(best[i, j - 1], q_of(((1, j - 1), (0, i), (1, j)))[0])
                if v > best[i, j]:
                    best[i, j], back[i, j] = v, 1
    if not np.isfinite(best[K, M]) or best[K, M] <= 0:
        raise ValueError("zip_loops: no strip triangulation with positive triangles (the loops are not star-shaped from the hole centre)")
    tris = []
    i, j = K, M
    while i or j:
        if back[i, j] == 0:
            t = ((1, j), (0, i - 1), (0, i)); i -= 1
        else:
            t = ((1, j - 1), (0, i), (1, j)); j -= 1
        tri = [(0, (i0 + v[1]) % K) if v[0] == 0 else (1, v[1] % M) for v in t]
        k = q_of(t)[1]
        tris.append([tri[(k + 1) % 3], tri[(k + 2) % 3], tri[k]])
    return tris[::-1]


_E20 = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def _wedge_sj(bot, top, mids=None):
    """The scaled Jacobian (min over the corners that have an angle and the 27 Gauss points, as swept_mesh.quality) of the Hex20
    wedges with the bottom corners bot (n, 4, 3) and the top corners top (n, 4, 3), corners 2 and 3 equal (the tip); the mid-edge
    nodes halfway, or ``mids`` (n, 12, 3) where given (not nan: the arcs of the washer circle)."""
    from .hex20 import scaled_jacobian
    C = np.concatenate([bot, top], axis=1)                              # (n, 8, 3)
    Mi = np.stack([0.5 * (C[:, a] + C[:, b]) for a, b in _E20], axis=1)  # (n, 12, 3)
    if mids is not None:
        Mi = np.where(np.isnan(mids), Mi, mids)
    X = np.concatenate([C, Mi], axis=1)                                # (n, 20, 3)
    H = np.arange(20 * len(X)).reshape(-1, 20)
    nodes = X.reshape(-1, 3)
    sc = scaled_jacobian(nodes, H, "corners")
    sg = scaled_jacobian(nodes, H, "gauss")
    return np.minimum(np.nanmin(np.where(np.isnan(sc), np.inf, sc), axis=1), np.nanmin(np.where(np.isnan(sg), -1.0, sg), axis=1))


def _plate_column(solid, cs, u):
    """(t, s): the thickness of the plate of the body ``solid`` along the axis u at cs (the nearest face parallel to the plate on
    the far side), and the side s = +1 when that face lies along +u."""
    best = None
    X = np.asarray(solid["X"], float)
    for fi, f in enumerate(solid["faces"]):
        nf = np.asarray(solid["normals"][fi], float)
        if abs(abs(nf @ u) - 1) > 1e-3:
            continue
        d = float((X[f[0]] - cs) @ nf)
        lam = d / float(nf @ u)                                         # the distance along u to the plane of the face
        if abs(lam) > 1e-6 and (best is None or abs(lam) < abs(best)):
            best = lam
    if best is None:
        raise ValueError("hole_mesh 'tri': no plate face across the hole")
    return abs(best), (1.0 if best > 0 else -1.0)


def tri_patches(solids, inp, PF, QF, E, hole_size=None, log=None, given=None, mode="tri", l_e=None, grad=0.4):
    """The triangle patch of every registered bolt (hole_mesh "tri", user 29 Nov 2026: "you can do an hexa dominated mesh and near
    the holes you can add triangles"), built once per bolt so both plates carry it alike:
      cavity    the quads of the module plan N in the first plate of the bolt (global frame) that come within R_cav of the axis on
                the contact plane (cs; distances in the contact plane), R_cav = r_head + far + r: the washer circle, the in-plane offset
                of the axis over the thicker plate (joint_matched.register_holes) and one hole radius; every removed quad lies in
                the bolt's contact region, so the other plate has the same quads there (checked)
      boundary  the edges of the removed quads used once, one loop, star-shaped from cs (checked)
      circles   M nodes on the hole circle r and on the washer circle r_head, M = 4 max(2, ceil(2 pi r / (4 l_h))) as the O-grid
                sides (l_h = hole_size or r), at the angles 2 pi j / M in the frame (e1, e2) of the registration
      triangles zip_loops between the washer circle and the boundary, in the contact frame; their areas sum to the cavity less
                the washer polygon (checked)
    ``given`` (X(p), the recorded topology of a base design: {bolt: dict(sel, loop, tris)} of mesh.conforming_topology["patches"]):
    the cavity quads, the boundary loop and the triangles (with their collapsed corners) of the base, checked (positive triangles that
    tile the cavity) instead of chosen again; swept_mesh.PlanChanged when they do not fit.
    ``mode`` "graded" (hole_mesh "graded", the default since 29 Nov 2026: user "they still have the O around", asked: "Keep hole, no
    ring"): no washer circle, the circle at the hole radius r, R_cav = r + far + max(r, 0.6 l_e), and the cavity between the circle
    and the boundary in graded triangles (plan_tri.triangulate: the boundary edges and the circle chords fixed, h from the chord
    2 pi r / M at the hole growing by ``grad`` to l_e) with nodes inside (I, contact frame; vertical columns); with ``given`` the
    recorded triangles and their inner nodes moved to the mean of their neighbours (Jacobi, 60 rounds from the recorded places).
    Returns {bolt: dict(B (K, 2) boundary in the contact frame, M, phi0, tris, poly3 (K, 3) the boundary on the contact plane,
    global, for removing the cavity quads in each body, sel, loop, n_removed, R_cav, min_angle_deg, sj_wedge_est, I, washer)}."""
    from .swept_mesh import PlanChanged
    from shapely.geometry import Point, Polygon
    from .joint_matched import _inside
    log = log or (lambda *a, **k: None)
    by = {s["index"]: s for s in solids}
    regs = inp["regions"]
    far_of = {int(o["bolt"]): float(o["far"]) for o in inp["registration"]}
    groups = {}
    for (bi, k), mt in sorted(inp["holes"].items()):
        groups.setdefault(int(by[bi]["holes"][k]["bolt"]), []).append((bi, k, mt))
    cenF = np.array([PF[q].mean(axis=0) for q in QF])

    def plate_quads(bi, mt):
        """The quads of N in the body bi (ids into PF), the plan points of PF in the global frame on the contact plane of mt."""
        s = by[bi]
        domb = _body_domain(E, s).buffer(1e-6)
        keep = np.array([domb.contains(Point(*c)) for c in cenF])
        A, b = (np.asarray(v, float) for v in s["transform"])
        X = np.column_stack([PF, np.zeros(len(PF))]) @ A.T + b             # plan points only (z replaced below)
        cs = np.asarray(mt["cs"], float)
        n = np.cross(mt["e1"], mt["e2"])
        X[:, 2] = cs[2] - (n[0] * (X[:, 0] - cs[0]) + n[1] * (X[:, 1] - cs[1])) / n[2]
        return np.flatnonzero(keep), X

    out = {}
    for bolt, hs in sorted(groups.items()):
        (a, ka, mt), rest = hs[0], hs[1:]
        h = by[a]["holes"][ka]
        r, rh = float(h["r"]), float(h.get("r_head") or 0.0)
        graded = mode == "graded"
        R_out = r if graded else max(r, rh)
        far = far_of.get(bolt, 0.0)
        R_cav = r + far + max(r, 0.6 * float(l_e or 0.0)) if graded else R_out + far + r
        cs, e1, e2 = (np.asarray(mt[k], float) for k in ("cs", "e1", "e2"))
        E2 = np.column_stack([e1, e2])
        reg = regs[int(mt["region"])]
        ids, X = plate_quads(a, mt)
        q2 = (X - cs) @ E2
        o = Point(0.0, 0.0)
        g = None if given is None else given.get(bolt, given.get(str(bolt)))
        if given is not None and g is None:
            raise PlanChanged(f"hole_mesh 'tri': bolt {bolt} has no recorded patch", "arrangement")
        if g is None:
            sel = [t for t in ids if Polygon(q2[QF[t]]).buffer(0).distance(o) <= R_cav]
        else:
            sel = [int(t) for t in g["sel"]]
            if not set(sel) <= set(ids.tolist()):
                raise PlanChanged(f"hole_mesh 'tri': bolt {bolt}: the recorded cavity quads are not in body {a}", "arrangement")
        if not sel:
            raise ValueError(f"hole_mesh 'tri': bolt {bolt}: no quad of the module plan near the hole")
        Qs = QF[sel]
        if not _inside(reg, X[np.unique(Qs)]).all():
            raise ValueError(f"hole_mesh 'tri': bolt {bolt}: the cavity (quads within {R_cav:.1f} mm of the axis) leaves the contact region")
        # the other plate has the same quads there (N = rho(N) on the region)
        for (b_, kb, mtb) in rest:
            idb, Xb = plate_quads(b_, mtb)
            cb_ = np.array([Xb[QF[t]].mean(axis=0)[:2] for t in idb])
            for q in Qs:
                if np.linalg.norm(cb_ - X[q].mean(axis=0)[:2], axis=1).min() > 1e-6:
                    raise ValueError(f"hole_mesh 'tri': bolt {bolt}: a cavity quad of body {a} is not a quad of body {b_}")
        # the boundary loop: the edges used once
        cnt = {}
        for q in Qs:
            for i in range(4):
                e = (int(q[i]), int(q[(i + 1) % 4]))
                if e[0] == e[1]:
                    continue
                key = (min(e), max(e))
                cnt.setdefault(key, []).append(e)
        bnd = [v[0] for v in cnt.values() if len(v) == 1]
        nxt = {}
        for x, y in bnd:
            if x in nxt:
                raise ValueError(f"hole_mesh 'tri': bolt {bolt}: the cavity boundary is not one simple loop")
            nxt[x] = y
        loop = [bnd[0][0]]
        while True:
            y = nxt[loop[-1]]
            if y == loop[0]:
                break
            loop.append(y)
            if len(loop) > len(bnd):
                raise ValueError(f"hole_mesh 'tri': bolt {bolt}: the cavity boundary does not close")
        if len(loop) != len(bnd):
            raise ValueError(f"hole_mesh 'tri': bolt {bolt}: the cavity has {len(bnd)} boundary edges in more than one loop")
        B = q2[loop]
        area = 0.5 * float(np.sum(B[:, 0] * np.roll(B[:, 1], -1) - np.roll(B[:, 0], -1) * B[:, 1]))
        if area < 0:
            loop, B, area = loop[::-1], B[::-1], -area
        K = len(B)
        if g is not None:                                             # the recorded loop: the same boundary, from the same node
            if sorted(loop) != sorted(int(v) for v in g["loop"]):
                raise PlanChanged(f"hole_mesh 'tri': bolt {bolt}: the cavity boundary is not the recorded one", "arrangement")
            k0 = loop.index(int(g["loop"][0]))
            loop = loop[k0:] + loop[:k0]
            if [int(v) for v in g["loop"]] != loop:
                raise PlanChanged(f"hole_mesh 'tri': bolt {bolt}: the cavity boundary runs otherwise than recorded", "arrangement")
            B = q2[loop]
        elif not graded and min(_cross2(B[i], B[(i + 1) % K]) for i in range(K)) <= 0:
            raise ValueError(f"hole_mesh 'tri': bolt {bolt}: the cavity is not star-shaped from the hole centre")
        l_h = float(hole_size) if hole_size else r
        M = 4 * max(2, int(math.ceil(2 * math.pi * r / (4 * l_h))))
        phi = 2 * math.pi * np.arange(M) / M
        C = R_out * np.column_stack([np.cos(phi), np.sin(phi)])
        # the score of a triangle: the worst scaled Jacobian of its wedge in the two plates (straight Hex20; the circle nodes on columns
        # along u, the boundary nodes on vertical columns), over the three corners that can be collapsed
        u = np.asarray(by[a]["holes"][ka]["p1"], float) - np.asarray(by[a]["holes"][ka]["p0"], float)
        u = u / np.linalg.norm(u)
        u = u if u[2] >= 0 else -u
        ez = np.array([0.0, 0.0, 1.0])
        cols = []
        for (bi, kb_, _m) in hs:
            t_, sgn = _plate_column(by[bi], cs, u)
            nn = np.cross(e1, e2)
            cols.append((sgn * t_ * u, sgn * t_ * abs(nn @ u) / abs(nn @ ez) * ez))
        I = np.zeros((0, 2))                                                  # the inner nodes of a graded patch (contact frame)
        P3 = lambda v: cs + (B[v[1]] if v[0] == 0 else C[v[1]] if v[0] == 1 else I[v[1]]) @ E2.T            # noqa: E731

        def _blend(v, du, dz):
            """The column of a node: vertical on the boundary, blended towards the axis inside a graded patch (swept_mesh._tri_registered)."""
            if v[0] != 2:
                return dz
            R1 = float(np.linalg.norm(B, axis=1).min())
            w = float(np.clip((R1 - np.linalg.norm(I[v[1]])) / max(R1 - r, 1e-9), 0.0, 1.0))
            w = w * w * (3 - 2 * w)
            return w * du + (1 - w) * dz

        def score(tri):
            Xc = np.array([P3(v) for v in tri])
            if (Xc[1, 0] - Xc[0, 0]) * (Xc[2, 1] - Xc[0, 1]) - (Xc[1, 1] - Xc[0, 1]) * (Xc[2, 0] - Xc[0, 0]) < 0:
                order = [1, 0, 2]                                             # counter-clockwise in plan
            else:
                order = [0, 1, 2]
            bots, tops, mids = [], [], []
            for k in range(3):                                                # corner k collapsed: [a, b, t, t]
                o_ = [order[(order.index(k) + 1) % 3], order[(order.index(k) + 2) % 3], k, k]
                for du, dz in cols:
                    D = np.array([du if tri[i][0] == 1 else _blend(tri[i], du, dz) for i in o_])
                    Y = Xc[o_]
                    lo, hi = (Y, Y + D) if (du if tri[o_[0]][0] == 1 else dz) @ ez > 0 else (Y + D, Y)
                    mid = np.full((12, 3), np.nan)
                    for e_, (a_, b_) in enumerate(_E20[:8]):                  # an edge of two washer-circle nodes: its mid on the arc
                        va, vb = tri[o_[a_ % 4]], tri[o_[b_ % 4]]
                        if va[0] == 1 and vb[0] == 1 and va != vb:
                            ph_ = 0.5 * (phi[va[1]] + phi[vb[1]]) + (math.pi if abs(phi[va[1]] - phi[vb[1]]) > math.pi else 0.0)
                            m_ = cs + R_out * (math.cos(ph_) * e1 + math.sin(ph_) * e2)
                            mid[e_] = m_ if (e_ < 4) == (lo is Y) else m_ + du
                    bots.append(lo); tops.append(hi); mids.append(mid)
            q = _wedge_sj(np.array(bots), np.array(tops), np.array(mids)).reshape(3, len(cols)).min(axis=1)
            k = int(np.argmax(q))
            return float(q[k]), k
        pos = lambda v: B[v[1]] if v[0] == 0 else C[v[1]] if v[0] == 1 else I[v[1]]               # noqa: E731
        if graded:
            tris, I = _graded_patch(B, C, r, M, l_e, grad, g, bolt)
            tris = [_collapsed_last(t, score) for t in tris]
        elif g is None:
            tris = zip_loops(B, C, score)
        else:
            tris = [[tuple(int(x) for x in v) for v in t] for t in g["tris"]]
            if any(_cross2(pos(t[1]) - pos(t[0]), pos(t[2]) - pos(t[0])) <= 0 for t in tris):
                raise PlanChanged(f"hole_mesh 'tri': bolt {bolt}: a recorded triangle turns over at this design", "counts")
        A_t = sum(_cross2(pos(b_) - pos(a_), pos(c_) - pos(a_)) / 2 for a_, b_, c_ in tris)
        A_c = 0.5 * float(np.sum(C[:, 0] * np.roll(C[:, 1], -1) - np.roll(C[:, 0], -1) * C[:, 1]))
        if abs(A_t - (area - A_c)) > 1e-9 * area:
            raise (PlanChanged if g is not None else ValueError)(f"hole_mesh 'tri': bolt {bolt}: the triangles do not tile the cavity ({A_t:.6f} vs {area - A_c:.6f} mm2)")
        amin = min(min(_tri_angles(np.array([pos(v) for v in t]))) for t in tris)
        sj_min = min(score(list(t))[0] for t in tris)
        out[bolt] = dict(B=B, M=M, phi0=0.0, tris=[tuple(tuple(v) for v in t) for t in tris], poly3=X[loop], n_removed=len(sel),
                         sel=[int(t) for t in sel], loop=[int(v) for v in loop],
                         R_cav=float(R_cav), min_angle_deg=float(np.degrees(amin)), sj_wedge_est=float(sj_min), I=I, washer=not graded,
                         B0=B.copy(), mvc=_mean_value_coords([tuple(t) for t in tris], pos, len(I)) if graded and len(I) else None)
    if mode == "graded":
        log(f"hole_mesh graded: {len(out)} bolt patches, no ring, " + ", ".join(f"bolt {b}: {r_['n_removed']} plan cells -> {len(r_['tris'])} "
            f"triangles, {len(r_['I'])} nodes inside (min angle {r_['min_angle_deg']:.1f} deg, wedge sJ {r_['sj_wedge_est']:.2f})" for b, r_ in out.items()))
    else:
        log(f"hole_mesh tri: {len(out)} bolt patches, " + ", ".join(f"bolt {b}: {r_['n_removed']} quads -> {len(r_['tris'])} triangles + "
            f"{r_['M']} quads (min angle {r_['min_angle_deg']:.1f} deg, wedge sJ {r_['sj_wedge_est']:.2f})" for b, r_ in out.items()))
    return out


def _collapsed_last(t, score):
    """The triangle t (node refs, counter-clockwise) turned so that the corner ``score`` collapses comes last."""
    t = list(t)
    k = score(t)[1]
    return tuple(t[(k + 1) % 3:] + t[:(k + 1) % 3])


def _mean_value_coords(tris, pos, n_inner):
    """Per inner node k (refs (2, k)) its mean value coordinates over its neighbours (Floater 2003): lam_j proportional to
    (tan(a_{j-1} / 2) + tan(a_j / 2)) / |x_j - x_k|, a_j the angle at x_k between the neighbours j and j + 1 (counter-clockwise),
    normalised; [(ref, lam)] per inner node."""
    nxt = [dict() for _ in range(n_inner)]
    for t in tris:
        P = [np.asarray(pos(v), float) for v in t]
        if _cross2(P[1] - P[0], P[2] - P[0]) < 0:
            t = (t[0], t[2], t[1])
        for i in range(3):
            if t[i][0] == 2:
                nxt[t[i][1]][t[(i + 1) % 3]] = t[(i + 2) % 3]
    out = []
    for k in range(n_inner):
        xk = np.asarray(pos((2, k)), float)
        ring = list(nxt[k])
        ang = {}
        for j, j2 in nxt[k].items():
            u, v = np.asarray(pos(j), float) - xk, np.asarray(pos(j2), float) - xk
            ang[j] = math.atan2(_cross2(u, v), float(u @ v))           # the angle from j to the next one
        prev = {j2: j for j, j2 in nxt[k].items()}
        lam = {}
        for j in ring:
            a1, a0 = ang[j], ang[prev[j]]
            lam[j] = (math.tan(a0 / 2) + math.tan(a1 / 2)) / float(np.linalg.norm(np.asarray(pos(j), float) - xk))
        S_ = sum(lam.values())
        out.append([(list(j), lam[j] / S_) for j in ring])
    return out


def _graded_patch(B, C, r, M, l_e, grad, g, bolt):
    """The graded triangles of the cavity between the boundary loop B (K, 2) and the hole circle C (M, 2) (contact frame, origin on
    the axis): plan_tri.triangulate with both loops fixed (one edge per chord); refs (0, i) on B, (1, j) on C, (2, k) inside.
    ``g`` (X(p)): the recorded triangles and inner nodes (g["tris"], g["I"]), the inner nodes relaxed to the mean of their neighbours."""
    from shapely.geometry import Polygon
    from .plan_tri import size_field, triangulate
    from .swept_mesh import PlanChanged
    if g is not None:
        tris = [tuple(tuple(int(x) for x in v) for v in t) for t in g["tris"]]
        I0 = np.asarray(g.get("I") or np.zeros((0, 2)), float).reshape(-1, 2)
        B0 = g.get("B0")
        if B0 is not None and np.array_equal(np.asarray(B0, float), B):
            I = I0.copy()                                             # the base design itself: its inner nodes as recorded
        elif g.get("mvc"):
            # the inner nodes from their mean value coordinates (Floater 2003) recorded at the base: x_k = sum_j lam_kj x_j, one linear
            # system, linear precision (the base satisfies it exactly), smooth in the moved boundary
            n = len(I0)
            A = np.eye(n); rhs = np.zeros((n, 2))
            for k, row in enumerate(g["mvc"]):
                for ref, lam in row:
                    ref = tuple(int(x) for x in ref)
                    if ref[0] == 2:
                        A[k, ref[1]] -= lam
                    else:
                        rhs[k] += lam * (B[ref[1]] if ref[0] == 0 else C[ref[1]])
            I = np.linalg.solve(A, rhs)
        else:
            I = I0.copy()
            pos = lambda v: B[v[1]] if v[0] == 0 else C[v[1]] if v[0] == 1 else I[v[1]]      # noqa: E731
            nb = [set() for _ in range(len(I))]
            for t in tris:
                for v in t:
                    if v[0] == 2:
                        nb[v[1]].update(w for w in t if w != v)
            for _ in range(60):
                I = np.array([np.mean([pos(w) for w in nb[k]], axis=0) for k in range(len(I))]).reshape(-1, 2)
        pos = lambda v: B[v[1]] if v[0] == 0 else C[v[1]] if v[0] == 1 else I[v[1]]          # noqa: E731
        if any(_cross2(pos(t[1]) - pos(t[0]), pos(t[2]) - pos(t[0])) <= 0 for t in tris):
            raise PlanChanged(f"hole_mesh 'graded': bolt {bolt}: a recorded triangle turns over at this design", "counts")
        return tris, I
    K = len(B)
    region = Polygon(B, [C[::-1]])
    if not region.is_valid or not Polygon(B).contains(Polygon(C)):
        raise ValueError(f"hole_mesh 'graded': bolt {bolt}: the hole circle does not lie inside the cavity")
    fixed = [(B[i], B[(i + 1) % K]) for i in range(K)] + [(C[j], C[(j + 1) % M]) for j in range(M)]
    h = size_field(float(l_e), [(0.0, 0.0)], h0=2 * math.pi * r / M, r0=r, grad=grad)
    o = triangulate(region, (), h, fixed=fixed)
    P, T = o["P"], o["T"]
    ref, inner = [], []
    for p in P:
        dB = np.linalg.norm(B - p, axis=1); dC = np.linalg.norm(C - p, axis=1)
        if dB.min() < 1e-6:
            ref.append((0, int(dB.argmin())))
        elif dC.min() < 1e-6:
            ref.append((1, int(dC.argmin())))
        else:
            ref.append((2, len(inner))); inner.append(p)
    tris = [tuple(ref[int(i)] for i in t) for t in T]
    return tris, np.array(inner, float).reshape(-1, 2)


def check_face_pairs(mesh, regions, col, info, digits=6):
    """Every slave Quad9 face on a region has a master Quad9 face at the same nine points (compared by position rounded to
    ``digits`` decimals [mm], so coincident nodes of one body, e.g. at its tied step walls, do not confuse the count): counts, and
    the slave faces whose nine nodes all have a partner but no master face (``same_nodes_other_face``)."""
    from .joint_matched import _facet_of, _inside
    X = np.asarray(mesh.nodes, float)
    key = lambda q: frozenset(tuple(np.round(X[a], digits)) for a in q)          # noqa: E731
    pmap = {int(a): int(b) for a, b in np.asarray(info["pairs"], int)}
    n_s = n_ok = n_other = n_elsewhere = 0
    allm = {}
    for r in regions:
        i, _, j, _ = r["pair"]
        m, s = (i, j) if col[i] == 0 else (j, i)
        Qm = np.asarray(mesh.facet_quads[(m, _facet_of(r, m))])
        Qs = np.asarray(mesh.facet_quads[(s, _facet_of(r, s))])
        Qm = Qm[_inside(r, X[Qm[:, :4]].mean(axis=1))]
        Qs = Qs[_inside(r, X[Qs[:, :4]].mean(axis=1))]
        ms = {key(q) for q in Qm}
        for q in Qs:
            n_s += 1
            if key(q) in ms:
                n_ok += 1
            elif all(int(a) in pmap for a in q):
                n_other += 1
                if allm.get(m) is None:                                   # every face of the master body, by position
                    allm[m] = {key(q_) for k_, Q_ in mesh.facet_quads.items() if k_[0] == m for q_ in np.asarray(Q_)}
                n_elsewhere += key(q) in allm[m]
    return dict(slave_faces=n_s, paired=n_ok, same_nodes_other_face=n_other, on_another_facet_of_master=n_elsewhere)


def check_conforming(mesh, regions, col, tol_pair=1e-6):
    """The match of every contact region checked in both directions (review I5, 29 Nov 2026): slave -> master and master -> slave
    (no node of either side without a partner within tol_pair), unique partners (no master node taken by two slave nodes), the
    areas of the two sides' Quad9 faces equal (relative difference), their coverage of the region (the holes are not covered),
    and the faces of the facet that straddle the region edge (kept or dropped by their centroid, but with a corner strictly inside
    the region and another strictly outside: they would cut the region). Returns dict(totals, per_region)."""
    from scipy.spatial import cKDTree
    from shapely.geometry import Point, Polygon
    from .joint_matched import _facet_of, _inside, _q9_area, _region_basis
    X = np.asarray(mesh.nodes, float)
    per = []
    for r in regions:
        i, _, j, _ = r["pair"]
        m, s_ = (i, j) if col[i] == 0 else (j, i)
        Qm_all = np.asarray(mesh.facet_quads[(m, _facet_of(r, m))])
        Qs_all = np.asarray(mesh.facet_quads[(s_, _facet_of(r, s_))])
        km = _inside(r, X[Qm_all[:, :4]].mean(axis=1))
        ks = _inside(r, X[Qs_all[:, :4]].mean(axis=1))
        Qm, Qs = Qm_all[km], Qs_all[ks]
        nm, ns = np.unique(Qm), np.unique(Qs)
        d_sm, k_sm = cKDTree(X[nm]).query(X[ns]) if len(nm) and len(ns) else (np.zeros(0), np.zeros(0, int))
        d_ms, _ = cKDTree(X[ns]).query(X[nm]) if len(nm) and len(ns) else (np.zeros(0), None)
        A_s, A_m = _q9_area(X, Qs), _q9_area(X, Qm)
        pg = Polygon(r["poly2"])
        inner, outer = pg.buffer(-1e-6), pg.buffer(1e-6)
        B = _region_basis(r)
        strad = 0
        for Q_ in (Qm_all, Qs_all):
            C = (X[Q_[:, :4]].reshape(-1, 3) - r["x0"]) @ B
            ins = np.array([inner.contains(Point(*c)) for c in C]).reshape(-1, 4)
            out = np.array([not outer.contains(Point(*c)) for c in C]).reshape(-1, 4)
            strad += int((ins.any(1) & out.any(1)).sum())
        per.append(dict(pair=r["pair"], slave_nodes=int(len(ns)), master_nodes=int(len(nm)),
                        slave_to_master=float(d_sm.max()) if len(d_sm) else 0.0, master_to_slave=float(d_ms.max()) if len(d_ms) else 0.0,
                        slave_unpaired=int((d_sm > tol_pair).sum()), master_unpaired=int((d_ms > tol_pair).sum()),
                        duplicate_partners=int(len(k_sm) - len(np.unique(k_sm))), area_slave=A_s, area_master=A_m,
                        area_rel=abs(A_s - A_m) / max(A_s, A_m, 1e-30), area_region=float(r["area"]), straddling=strad))
    tot = dict(regions=len(per), slave_to_master=max((q["slave_to_master"] for q in per), default=0.0),
               master_to_slave=max((q["master_to_slave"] for q in per), default=0.0),
               slave_unpaired=sum(q["slave_unpaired"] for q in per), master_unpaired=sum(q["master_unpaired"] for q in per),
               duplicate_partners=sum(q["duplicate_partners"] for q in per), area_rel_max=max((q["area_rel"] for q in per), default=0.0),
               area_slave=float(sum(q["area_slave"] for q in per)), area_region=float(sum(q["area_region"] for q in per)),
               straddling=sum(q["straddling"] for q in per))
    return dict(totals=tot, per_region=per)


def _polys_of(g):
    return [g] if g.geom_type == "Polygon" else [q for q in getattr(g, "geoms", []) if q.geom_type == "Polygon"]


# ─── step 7: the assembly at another design p ────────────────────────────────────────────────────

def assembly_at(case, p, base=None, flat=True):
    """X(p): the conforming mesh of the case's assembly at the design p (dict of module parameters; with ``flat`` c follows the flat
    rule geometry.flat_c(a, gamma)), meshed by the same construction. With ``base`` (the mesh at the base design) the topology is
    compared: dict(mesh, same_elements (the element array identical: the nodes of the two meshes correspond by index), mismatch,
    unmatched, faces). The module plan is rebuilt at p (rho_p and the lines move with p); its topology is that of the base when
    the element arrays agree."""
    from .geometry import apply_lines, build_module, flat_c, resolve_instructions
    from .real_assembly import case_bolts, case_solids
    from .run import mesh_case
    par = dict(case["parameters"], **p)
    if flat:
        par["c"] = flat_c(par["a"], par["gamma"])
    c2 = dict(case, parameters=par, joint="conforming")
    m_ = c2.get("material") or {}
    mod = build_module({**par, **{k: m_[k] for k in ("l_x", "l_y", "n_layers") if k in m_}})
    S = apply_lines(case_solids(c2, mod, c2.get("kind", "TMSE"), resolve_instructions(c2.get("assembly", "unit")))[0], c2)
    case_bolts(c2, S)
    mesh = mesh_case(c2, S, float(c2.get("mesh_size", mod.h)))
    out = dict(mesh=mesh, solids=S, mismatch=mesh.joint["mismatch"], unmatched=mesh.joint["unmatched"], faces=mesh.conforming_info["faces"])
    if base is not None:
        out["same_elements"] = bool(np.array_equal(np.asarray(base.hexes), np.asarray(mesh.hexes)) and len(base.nodes) == len(mesh.nodes))
    return out


def _close_dangling(segs, others, Om, Op=None, tol=1e-6):
    """Prolong every line of ``segs`` whose end lies on no other line or only at the corner of another one (a web floor that ends
    inside the quadrant, where the web top meets a sloping facet: WB1.0 at b + 1 %) along its own direction to the next line or to
    the boundary of Omega, so the cells around it stay convex (an L-shaped cell got quads across the line)."""
    from shapely.geometry import LineString, Point
    lines = [LineString([np.asarray(a, float)[:2], np.asarray(b, float)[:2]]) for a, b in list(segs) + list(others)
             if np.linalg.norm(np.subtract(a[:2], b[:2])) > tol]
    if Op is not None:                                                # in the strips only: a line stops at Omega' (no new lines in it)
        lines += [g_.exterior for g_ in _polys_of(Op)]
    lines.append(Om.exterior)
    out = []
    for a, b in segs:
        a, b = np.asarray(a, float)[:2], np.asarray(b, float)[:2]
        if np.linalg.norm(b - a) <= tol:
            continue
        for p, q in ((a, b), (b, a)):
            pt = Point(*p)
            own = LineString([a, b])
            if Om.exterior.distance(pt) < tol or (Op is not None and Op.buffer(tol).contains(pt)):
                continue                                              # on the boundary of the quadrant, or in Omega'
            # an end inside another line (a T junction) is closed; an end that is only the corner of another line (an L corner of a
            # web floor) or on nothing is prolonged
            tee = any(g.distance(pt) < tol and not g.equals(own) and min(Point(*c_).distance(pt) for c_ in np.asarray(g.coords)[[0, -1]]) > tol
                      for g in lines[:-1])
            if tee:
                continue
            u = (p - q) / np.linalg.norm(p - q)
            ray = LineString([p + 1e-7 * u, p + 1e4 * u])
            best = None
            for g in lines:
                x = ray.intersection(g)
                for x_ in (getattr(x, "geoms", None) or ([x] if not x.is_empty else [])):
                    if x_.geom_type != "Point":
                        continue
                    t = (np.asarray(x_.coords, float)[0] - p) @ u
                    if t > tol and (best is None or t < best):
                        best = t
            if best is not None:
                hit = p + best * u
                if Op is not None and any(g_.exterior.distance(Point(*hit)) < 1e-6 for g_ in _polys_of(Op)):
                    continue                                          # it would end on Omega' (a new vertex on its imported edges)
                out.append((p.copy(), hit))
    return out
