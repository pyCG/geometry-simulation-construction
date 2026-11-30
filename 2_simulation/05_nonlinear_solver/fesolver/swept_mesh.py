"""Swept hexahedral mesh of a thick folded module (B1-B6 of 15_GPU_FEM/docs/nvidia_workflow.tex).

An ADDITIONAL mesher next to the gmsh TET10 path of ``mesh.py`` (which stays the reference): the same module
solid of ``geometry.assembly_solids`` is meshed with twenty-node serendipity hexahedra (``hex20.py``).

Geometry fact used.  The package's thick module (``waterbomb.symmetric.TM``) is the zero-thickness folded surface
extruded by ``h_vector = (0, 0, h)``; the slits (TMS) and the extensions (TMSE) cut and extend it with planes.  Every
vertical line therefore meets the solid in at most one segment: the solid is the region between a lower surface
z_lo(x, y) and an upper surface z_hi(x, y), both piecewise planar over the plan domain D, and the vertical faces
(|n_z| ~ 0) are the walls on the boundary of D.  The plane through the lower and the upper crease line of a fold,
the mitre plane of the crease, is the vertical plane through the crease, so the through-thickness lines are
vertical; inside the O-grid of a bolt hole they follow the hole axis (the facet normal) and turn back to the
vertical at the edge of the block.

Steps.
  B1  plan arrangement: the plan polygons of the lower and of the upper faces overlaid into one planar graph (points
      within ``tol`` merged, every segment split at the points on it and at crossings), so every crease, outer edge
      and the boundary between two faces is ONE edge of the graph; every edge is discretised once, so the cells on
      both sides of a crease share its nodes.  On each cell z_lo and z_hi are the planes of one lower and one upper
      face.  The plan of a facet is an affine image of the facet in the flat crease pattern (the flat-to-folded map
      A2 followed by the projection); transfinite interpolation commutes with affine maps, so a cell meshed in plan
      is the flat-pattern mesh mapped by A2.
  B2  quad mesh of every cell: four sides -> transfinite interpolation (Gordon & Hall 1973); three or more than four
      sides -> midpoint subdivision into one quad per corner around the centre (a triangle into three quads at the
      centroid), each patch again transfinite.  The edge counts come from one integer program (interval assignment,
      scipy milp/HiGHS): opposite sides of a four-sided cell equal, n_i = s_{i-1} + s_{i+1} with spoke counts s >= 1
      for the others, counts as close as possible to length / l_e.
  B3  bolt holes: an O-grid block (square in the facet plane, rings at the hole radius and, when given, the head
      radius) inside the cell that holds the hole, four cut lines from its corners to the cell boundary, so the
      block is blended into the cell mesh through four more transfinite cells.  With the conforming joint and the case key
      "hole_mesh": "tri" (29 Nov 2026) the hole cell is a cavity of the plain quad mesh instead: one ring of quads from the hole
      to the washer circle and wedges out to the cavity boundary (_tri_registered, conforming_mesh.tri_patches).
  B4  bottom nodes on the lower plane of their cell, top nodes on the upper plane along the column direction;
      shared plan nodes get one position (the planes of the cells around them agree to ``tol``).
  B5  sweep through the thickness: ``n_layers`` Hex20 layers, node planes at given depths (textile layers).
  B6  scaled Jacobian (Knupp 2001) at the corners and the Gauss points of every element; min <= 0 is refused.

Outputs mirror ``mesh.AssemblyMesh``: nodes, ``hexes`` (E, 20) in VTK_QUADRATIC_HEXAHEDRON order, ``facet_quads``
{(module, facet): (n, 8) quad8, outward} with hole walls as pseudo-facets n_faces + k, ``edge_segs`` {(module, a,
b): (n, 3) LINE3 (end, end, middle)}, ``holes``; ``write_vtk`` for ParaView.

Hex20 node order (VTK 25): corners 0-3 bottom ccw seen from +z, 4-7 top; mid-edge 8:(0,1) 9:(1,2) 10:(2,3) 11:(3,0)
12:(4,5) 13:(5,6) 14:(6,7) 15:(7,4) 16:(0,4) 17:(1,5) 18:(2,6) 19:(3,7).  Quad8 (VTK 23): corners 0-3, mids
4:(0,1) 5:(1,2) 6:(2,3) 7:(3,0).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

WALL_NZ = 1e-3          # |n_z| below this: a wall (vertical face), it projects to an edge of the plan domain
CORNER_DEG = 25.0       # a polygon vertex whose direction turns by more than this is a corner of its cell
MAX_STRETCH = 1.25      # hard bound of the interval assignment: element edges along the cell edges <= MAX_STRETCH l_e
#: how a triangle cell is meshed (user, 22 Nov 2026: "wedge at the 19.4 deg tip"): "split" (the default, the earlier path)
#: cuts it into three quads at its centre, so one quad keeps the tip angle (WB1.0 flank triangle: 19.4 deg in the facet,
#: scaled Jacobian about sin 19.4 deg = 0.33 before the vertical shear); "wedge" meshes a triangle whose sharpest corner,
#: measured in its lower facet, is below TIP_DEG as one transfinite patch with that corner collapsed: rows of quads run
#: from the opposite side to the tip and the last row ends in the tip, so its hexahedra are wedges (Hex20 with one face
#: collapsed to the vertical edge at the tip).  The wedge has no corner at the tip, only the two near-right angles at
#: its base.  Small angles alone do not spoil the interpolation, only angles near 180 deg do (Babuska & Aziz 1976).
#: "wedge" also cuts the sharp triangles and the cells thinner than l_e straight across at the vertices on their sides
#: (_tip_cuts, _strip_cuts), so the rows pair nodes that face each other: at the WB1.0 junction the crease strips end
#: 3.2 and 8.1 mm from the tip and the 2.7 mm ridge strip has a vertex 3 mm from it.  WB1.0 module, l_e 10-40 mm:
#: q_min 0.07-0.12 -> 0.42-0.44, no element below 0.3 (outputs/swept_mesh/tips_wedge_linear.py for the stiffness).
TIPS = ("split", "wedge")
TIP_DEG = 30.0


# ─── B1: plan arrangement ─────────────────────────────────────────────────────────────────────────

def _classify(solid):
    n = np.asarray(solid["normals"], float)
    low = [i for i in range(len(n)) if n[i, 2] < -WALL_NZ]
    up = [i for i in range(len(n)) if n[i, 2] > WALL_NZ]
    wall = [i for i in range(len(n)) if abs(n[i, 2]) <= WALL_NZ]
    return low, up, wall


def _plane_z(solid, fi, xy):
    """z of the plane of face fi at the plan points xy (..., 2)."""
    n = np.asarray(solid["normals"][fi], float)
    c = np.asarray(solid["X"][solid["faces"][fi][0]], float)
    xy = np.asarray(xy, float)
    return c[2] - (n[0] * (xy[..., 0] - c[0]) + n[1] * (xy[..., 1] - c[1])) / n[2]


def _point_in_poly(P, q, tol):
    """q inside the polygon P (k, 2) or within tol of its boundary."""
    x, y = q
    inside = False
    k = len(P)
    for i in range(k):
        a, b = P[i], P[(i + 1) % k]
        d = b - a
        L2 = float(d @ d)
        if L2 > 0:
            t = min(1.0, max(0.0, float((q - a) @ d) / L2))
            if np.linalg.norm(a + t * d - q) <= tol:
                return True
        if (a[1] > y) != (b[1] > y):
            xc = a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
            if x < xc:
                inside = not inside
    return inside


def _poly_dist(P, q):
    """Signed distance of q to the polygon P: > 0 inside."""
    d = min(_seg_dist(P[i], P[(i + 1) % len(P)], q) for i in range(len(P)))
    return d if _point_in_poly(P, q, 0.0) else -d


def _seg_dist(a, b, q):
    d = b - a
    L2 = float(d @ d)
    t = 0.0 if L2 == 0 else min(1.0, max(0.0, float((q - a) @ d) / L2))
    return float(np.linalg.norm(a + t * d - q))


class Arrangement:
    """Planar graph of segments: merged points ``V`` (n, 2), edges (i, j), faces as ccw vertex loops."""

    def __init__(self, segments, tol, fast=False):
        self.tol = tol
        self.fast = bool(fast)
        self.V = np.zeros((0, 2))
        self.edges = set()
        for a, b in segments:
            self.add_segment(a, b)

    def vertex(self, p):
        p = np.asarray(p, float)
        if len(self.V):
            d = np.linalg.norm(self.V - p, axis=1)
            i = int(np.argmin(d))
            if d[i] <= self.tol:
                return i
        self.V = np.vstack([self.V, p])
        return len(self.V) - 1

    def add_segment(self, a, b):
        i, j = self.vertex(a), self.vertex(b)
        if i != j:
            self.edges.add((min(i, j), max(i, j)))

    def node(self):
        """Split every edge at the points on it and at crossings until nothing changes."""
        if self.fast:
            return self._node_fast()
        changed = True
        while changed:
            changed = False
            E = sorted(self.edges)
            for (i, j) in E:                                   # points on edges
                a, b = self.V[i], self.V[j]
                d = b - a
                L2 = float(d @ d)
                t = ((self.V - a) @ d) / L2
                foot = a + t[:, None] * d
                dist = np.linalg.norm(self.V - foot, axis=1)
                on = np.where((dist <= self.tol) & (t * math.sqrt(L2) > self.tol) & ((1 - t) * math.sqrt(L2) > self.tol))[0]
                if len(on):
                    k = int(on[np.argmin(t[on])])
                    self.edges.discard((i, j))
                    self.edges.add((min(i, k), max(i, k)))
                    self.edges.add((min(k, j), max(k, j)))
                    changed = True
                    break
            if changed:
                continue
            E = sorted(self.edges)
            A = self.V[[e[0] for e in E]]
            B = self.V[[e[1] for e in E]]
            for m, (i, j) in enumerate(E):                     # proper crossings
                p, r = A[m], B[m] - A[m]
                q, s = A, B - A
                den = r[0] * s[:, 1] - r[1] * s[:, 0]
                ok = np.abs(den) > 1e-12 * (np.linalg.norm(r) * np.linalg.norm(s, axis=1) + 1e-300)
                with np.errstate(divide="ignore", invalid="ignore"):
                    t = ((q[:, 0] - p[0]) * s[:, 1] - (q[:, 1] - p[1]) * s[:, 0]) / den
                    u = ((q[:, 0] - p[0]) * r[1] - (q[:, 1] - p[1]) * r[0]) / den
                Lr = np.linalg.norm(r)
                Ls = np.linalg.norm(s, axis=1)
                hit = np.where(ok & (t * Lr > self.tol) & ((1 - t) * Lr > self.tol) & (u * Ls > self.tol) & ((1 - u) * Ls > self.tol))[0]
                if len(hit):
                    n_ = int(hit[0])
                    self.vertex(p + t[n_] * r)
                    changed = True
                    break

    def _node_fast(self):
        """node() for arrangements with thousands of edges (the matched joint, 28 Nov 2026: a slave takes the master's quads as plan
        lines): every edge split at all the points on it at once, then every crossing added at once, until nothing changes; the
        same graph as node() (which splits one edge per scan), in passes over all edges with a box filter."""
        tol = self.tol
        while True:
            V = self.V
            changed = False
            out = set()
            for (i, j) in sorted(self.edges):
                a, b = V[i], V[j]
                d = b - a
                L2 = float(d @ d)
                L = math.sqrt(L2)
                lo, hi = np.minimum(a, b) - tol, np.maximum(a, b) + tol
                cand = np.where((V[:, 0] >= lo[0]) & (V[:, 0] <= hi[0]) & (V[:, 1] >= lo[1]) & (V[:, 1] <= hi[1]))[0]
                t = ((V[cand] - a) @ d) / L2
                dist = np.linalg.norm(V[cand] - (a + t[:, None] * d), axis=1)
                ok = (dist <= tol) & (t * L > tol) & ((1 - t) * L > tol)
                if ok.any():
                    chain = [i] + [int(k) for k in cand[ok][np.argsort(t[ok])]] + [j]
                    for u, v in zip(chain, chain[1:]):
                        if u != v:
                            out.add((min(u, v), max(u, v)))
                    changed = True
                else:
                    out.add((i, j))
            self.edges = out
            E = sorted(self.edges)
            A = self.V[[e[0] for e in E]]
            B = self.V[[e[1] for e in E]]
            lo, hi = np.minimum(A, B) - tol, np.maximum(A, B) + tol
            pts = []
            for m in range(len(E)):
                near = np.where((lo[:, 0] <= hi[m, 0]) & (hi[:, 0] >= lo[m, 0]) & (lo[:, 1] <= hi[m, 1]) & (hi[:, 1] >= lo[m, 1]))[0]
                near = near[near > m]
                if not len(near):
                    continue
                p, r = A[m], B[m] - A[m]
                q, s_ = A[near], B[near] - A[near]
                den = r[0] * s_[:, 1] - r[1] * s_[:, 0]
                okd = np.abs(den) > 1e-12 * (np.linalg.norm(r) * np.linalg.norm(s_, axis=1) + 1e-300)
                with np.errstate(divide="ignore", invalid="ignore"):
                    t = ((q[:, 0] - p[0]) * s_[:, 1] - (q[:, 1] - p[1]) * s_[:, 0]) / den
                    u = ((q[:, 0] - p[0]) * r[1] - (q[:, 1] - p[1]) * r[0]) / den
                Lr, Ls = np.linalg.norm(r), np.linalg.norm(s_, axis=1)
                hit = okd & (t * Lr > tol) & ((1 - t) * Lr > tol) & (u * Ls > tol) & ((1 - u) * Ls > tol)
                pts += [p + tt * r for tt in t[hit]]
            n0 = len(self.V)
            for p in pts:
                self.vertex(p)
            if not changed and len(self.V) == n0:
                return

    def faces(self):
        """Bounded faces as ccw loops of vertex indices (the face lies left of every half-edge)."""
        nbr = {}
        for i, j in self.edges:
            nbr.setdefault(i, []).append(j)
            nbr.setdefault(j, []).append(i)
        order = {}
        for i, js in nbr.items():
            ang = [math.atan2(*(self.V[j] - self.V[i])[::-1]) for j in js]
            order[i] = [js[k] for k in np.argsort(ang)]
        seen, out = set(), []
        for i, j in self.edges:
            for u, v in ((i, j), (j, i)):
                if (u, v) in seen:
                    continue
                loop = []
                a, b = u, v
                while (a, b) not in seen:
                    seen.add((a, b))
                    loop.append(a)
                    lst = order[b]
                    k = lst.index(a)
                    a, b = b, lst[(k - 1) % len(lst)]
                area = _shoelace(self.V[loop])
                if area > 0:
                    out.append(loop)
        return out


def _shoelace(P):
    P = np.asarray(P, float)
    return 0.5 * float(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]))


def _segments_of(solid, faces):
    X = np.asarray(solid["X"], float)
    out = []
    for fi in faces:
        P = X[solid["faces"][fi]][:, :2]
        for k in range(len(P)):
            a, b = P[k], P[(k + 1) % len(P)]
            if np.linalg.norm(a - b) > 0:
                out.append((a, b))
    return out


def plan_arrangement(solid, tol=1e-3, extra=(), upper_polys=None, fast=None):
    """Plan cells of a z-monotone solid: (Arrangement, cells) with cells = [{loop, low, up}]; ``extra`` segments (the
    hole blocks and their cut lines) are added before the noding.  ``upper_polys`` {face: (k, 2)}: the plan of the upper
    faces sent down along the columns (sweep "normal", _ColumnMap) instead of their vertical projection."""
    low, up, _ = _classify(solid)
    if fast is None:
        fast = solid.get("joint_segs") is not None                    # the matched joint: thousands of plan lines (28 Nov 2026)
    X = np.asarray(solid["X"], float)
    polys = {fi: X[solid["faces"][fi]][:, :2] for fi in low + up}
    if upper_polys is not None:
        polys.update(upper_polys)
    segs = _segments_of(solid, low)
    for fi in up:
        P = polys[fi]
        segs += [(P[k], P[(k + 1) % len(P)]) for k in range(len(P)) if np.linalg.norm(P[k] - P[(k + 1) % len(P)]) > 0]
    arr = Arrangement(segs, tol, fast=fast)
    for a, b in extra:
        arr.add_segment(a, b)
    arr.node()
    cells = []
    for loop in arr.faces():
        P = arr.V[loop]
        q = _inner_point(P)
        lo = max(low, key=lambda fi: _poly_dist(polys[fi], q))
        hi = max(up, key=lambda fi: _poly_dist(polys[fi], q))
        if _poly_dist(polys[lo], q) < -tol or _poly_dist(polys[hi], q) < -tol:
            raise ValueError(f"module {solid['index']}: a plan cell near {np.round(q, 2).tolist()} lies under no lower or no upper face: "
                             "the solid is not z-monotone, it cannot be swept along z")
        cells.append(dict(loop=loop, low=lo, up=hi))
    return arr, cells


def _inner_point(P):
    """A point well inside the polygon P: the centroid when it is inside, else the best of a few candidates."""
    c = P.mean(axis=0)
    cands = [c] + [(P[i] + P[(i + 1) % len(P)] + P[(i + 2) % len(P)]) / 3 for i in range(len(P))]
    return max(cands, key=lambda q: _poly_dist(P, q))


# ─── B3: hole blocks (O-grid) ─────────────────────────────────────────────────────────────────────

def _facet_axes(n):
    e1 = np.cross(n, [0.0, 0.0, 1.0])
    e1 = e1 / np.linalg.norm(e1) if np.linalg.norm(e1) > 1e-9 else np.array([1.0, 0.0, 0.0])
    return e1, np.cross(n, e1)


def _hole_blocks(solid, arr, cells, hole_size):
    """For every hole: the cell whose lower plane the axis pierces inside the cell, the circle centre on that plane,
    the square of the O-grid block (half width w, in the facet plane) and the four cut lines from its corners to the
    cell boundary.  Returns (blocks, segments)."""
    blocks, segs = [], []
    X = np.asarray(solid["X"], float)
    for k, h in enumerate(solid.get("holes") or []):
        p0, p1 = np.asarray(h["p0"], float), np.asarray(h["p1"], float)
        u = (p1 - p0) / np.linalg.norm(p1 - p0)
        u = u if u[2] >= 0 else -u
        hit = None
        for ci, c in enumerate(cells):
            n = np.asarray(solid["normals"][c["low"]], float)
            q0 = X[solid["faces"][c["low"]][0]]
            den = n @ u
            if abs(den) < 1e-9:
                continue
            cb = p0 + ((q0 - p0) @ n) / den * u
            P = arr.V[c["loop"]]
            if _poly_dist(P, cb[:2]) > 0:
                hit = (ci, cb, n)
                break
        if hit is None:
            raise ValueError(f"module {solid['index']}: hole {k} pierces no lower facet")
        ci, cb, n = hit
        n_up = np.asarray(solid["normals"][cells[ci]["up"]], float)
        if abs(abs(n @ u) - 1) > 1e-3 or abs(abs(n_up @ u) - 1) > 1e-3:
            raise ValueError(f"module {solid['index']}: hole {k} is not normal to the plates of its cell (swept O-grid needs it)")
        r = float(h["r"])
        r_head = float(h.get("r_head") or 0.0)
        P = arr.V[cells[ci]["loop"]]
        room = _poly_dist(P, cb[:2])                                     # plan distance to the cell boundary
        x_up = X[solid["faces"][cells[ci]["up"]][0]]
        mt = h.get("matched")
        if mt is not None:
            # the matched joint (fesolver/joint_matched.py, 28 Nov 2026): the square given in the contact plane, centred where the axis
            # pierces it, the same in both plates; reg says whether that plane is the lower or the upper face of this plate
            cs, w = np.asarray(mt["cs"], float), float(mt["w"])
            e1, e2 = np.asarray(mt["e1"], float), np.asarray(mt["e2"], float)
            x_low = X[solid["faces"][cells[ci]["low"]][0]]
            reg = "low" if abs((cs - x_low) @ n) < abs((cs - x_up) @ n_up) else "up"
            cut = bool(mt.get("cuts", True))
            tri = mt.get("tri")
        else:
            reg, cut, tri = None, True, None
            lam = ((x_up - cb) @ n_up) / (n_up @ u)                          # length of the hole through the plate
            shift = 0.5 * lam * u - 0.5 * lam * u[2] * np.array([0.0, 0.0, 1.0])   # plan offset of the mid-thickness point
            cs = cb + shift - ((shift @ n) / n[2]) * np.array([0.0, 0.0, 1.0])     # the square centred under the mid-thickness point
            w = max(3.0 * r, 1.5 * r_head) if r_head else 3.0 * r
            need = 1.15 * max(r, r_head) + np.linalg.norm(shift[:2])
            d_cs = _poly_dist(P, cs[:2])
            w = min(w, 0.6 * d_cs)
            if w <= need and 1.05 * need <= 0.8 * d_cs:               # a washer circle close to the edge of its cell: the square just around it,
                w = 1.05 * need                                       # at most 0.8 of the room (the WB1.0 assembly pieces, 21 Nov 2026)
            if w <= need:
                raise ValueError(f"module {solid['index']}: hole {k} is {room:.1f} mm from the edge of its cell, no room for an O-grid")
            e1, e2 = _facet_axes(n)
        if tri is not None:
            # hole_mesh "tri" (user, 29 Nov 2026: "you can do an hexa dominated mesh and near the holes you can add triangles"): no
            # square and no cut lines; the cavity around the hole (the quads of the module plan removed there, conforming_mesh.
            # tri_patches) is a cell of the arrangement already, bounded by the imported quad edges, and _tri_registered fills it
            blocks.append(dict(k=k, cell_seed=cs[:2].copy(), cb=cb, n=n, u=u, e1=e1, e2=e2, r=r, r_head=r_head, w=w,
                               l_h=float(hole_size) if hole_size else r, tri=tri, cs=cs.copy(), reg=reg, x_up=x_up, n_up=n_up))
            continue
        sq = [cs + w * (a * e1 + b * e2) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        if _shoelace(np.array(sq)[:, :2]) < 0:
            sq = sq[::-1]
        for i in range(4):
            segs.append((sq[i][:2], sq[(i + 1) % 4][:2]))
            if not cut:
                continue
            a = sq[i][:2]
            d = a - cs[:2]
            d /= np.linalg.norm(d)
            best = None
            for j in range(len(P)):                                       # first crossing of the ray with the cell boundary
                b0, b1 = P[j], P[(j + 1) % len(P)]
                M = np.column_stack([d, b0 - b1])
                if abs(np.linalg.det(M)) < 1e-12:
                    continue
                t, s = np.linalg.solve(M, b0 - a)
                if t > 1e-9 and -1e-9 <= s <= 1 + 1e-9 and (best is None or t < best[0]):
                    best = (t, b0 + s * (b1 - b0))
            end = best[1]
            near = np.linalg.norm(P - end, axis=1)
            if near.min() < 0.35 * w:                                     # a corner of the cell close by: the cut line ends there
                end = P[int(np.argmin(near))]
            segs.append((a, end))
        blocks.append(dict(k=k, cell_seed=cs[:2].copy(), cb=cb, n=n, u=u, e1=e1, e2=e2, r=r, r_head=r_head, w=w,
                           l_h=float(hole_size) if hole_size else r))
        if reg is not None:
            blocks[-1].update(reg=reg, x_up=x_up, n_up=n_up)
    return blocks, segs


# ─── B2: interval assignment and quad primitives ─────────────────────────────────────────────────

def _corners(V, loop):
    P = V[loop]
    k = len(P)
    turn = []
    for i in range(k):
        a, b = P[i] - P[i - 1], P[(i + 1) % k] - P[i]
        c = np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1)
        turn.append(math.degrees(math.acos(c)))
    turn = np.array(turn)
    idx = [i for i in range(k) if turn[i] > CORNER_DEG]
    if len(idx) < 3:
        idx = sorted(np.argsort(-turn)[:3].tolist())
    return idx


def _lift_to_plane(solid, face, p):
    """The 3-D point of the plan point p on the plane of the face ``face`` of the solid."""
    n = np.asarray(solid["normals"][face], float)
    x0 = np.asarray(solid["X"][solid["faces"][face][0]], float)
    z = x0[2] - (n[0] * (p[0] - x0[0]) + n[1] * (p[1] - x0[1])) / n[2]
    return np.array([p[0], p[1], z])


def _tip_corner(solid, V, cell):
    """The index of the sharp corner of a triangle cell (the corner between sides[k - 1] and sides[k]), or None when every
    corner is at least TIP_DEG.  The angle is measured in the lower facet of the cell (the plan squeezes it)."""
    sides = cell["sides"]
    best_k = None
    best_angle = TIP_DEG
    for k in range(3):
        corner = sides[k][0][0]                    # the vertex where side k starts
        after = sides[k][0][1]                     # the next vertex along side k
        before = sides[k - 1][-1][0]               # the vertex before the corner along side k - 1
        C = _lift_to_plane(solid, cell["low"], V[corner])
        A = _lift_to_plane(solid, cell["low"], V[after])
        B = _lift_to_plane(solid, cell["low"], V[before])
        a = A - C
        b = B - C
        cos_angle = (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
        angle = math.degrees(math.acos(min(1.0, max(-1.0, cos_angle))))
        if angle < best_angle:
            best_angle = angle
            best_k = k
    return best_k


def _sides(loop, corners):
    """Sides as lists of directed edges (i, j) between consecutive corners."""
    k = len(loop)
    out = []
    for m in range(len(corners)):
        a, b = corners[m], corners[(m + 1) % len(corners)]
        steps, i = [], a
        while True:
            steps.append((loop[i], loop[(i + 1) % k]))
            i = (i + 1) % k
            if i == b:
                break
        out.append(steps)
    return out


def _prescribed_divisions(arr, E, prescribed):
    """{edge index in E: n} of the prescribed divisions [(p, q, n)]: every plan edge on the segment p-q gets its share of n."""
    fixed = {}
    EA = arr.V[[a for a, _ in E]] if E else np.zeros((0, 2))
    EB = arr.V[[b for _, b in E]] if E else np.zeros((0, 2))
    for p, q, n_pq in prescribed or ():                               # (28 Nov 2026) the same test on all edges at once (thousands of
        p, q = np.asarray(p, float)[:2], np.asarray(q, float)[:2]     # prescribed edges of the matched joint)
        d = q - p
        Lpq = float(np.linalg.norm(d))
        ta, tb = (EA - p) @ d / Lpq ** 2, (EB - p) @ d / Lpq ** 2
        on = ((np.linalg.norm(p + ta[:, None] * d - EA, axis=1) < arr.tol) & (np.linalg.norm(p + tb[:, None] * d - EB, axis=1) < arr.tol)
              & (np.minimum(ta, tb) > -1e-9) & (np.maximum(ta, tb) < 1 + 1e-9))
        for i in np.where(on)[0]:
            v = n_pq * abs(tb[i] - ta[i])
            if abs(v - round(v)) > 1e-6 or round(v) < 1:
                raise ValueError(f"the prescribed division {n_pq} of {p.tolist()}-{q.tolist()} does not fall on the plan vertices")
            fixed[int(i)] = int(round(v))
    return fixed


# ─── recorded plan topology: the counts of another design given again (fesolver/param_mesh.py) ───────────────────────────
# (user, 28 Nov 2026: "do all points"): the parametric mesh X(p) gives the interval counts of the base design to the mesher as an
# argument (``counts`` of mesh_solid_swept / mesh_assembly_swept / run.mesh_case); the arrangement is checked against the recorded
# one and the integer program is skipped. Without the argument the mesher chooses the counts as before.

class PlanChanged(ValueError):
    """The recorded plan topology given as ``counts`` does not fit the solid: ``reason`` "arrangement" (the plan arrangement
    differs: a cut appeared or went, a cell got another corner, a tip is no longer sharp) or "counts" (the recorded counts break
    a cell's rule or a prescribed division)."""

    def __init__(self, msg, reason):
        super().__init__(msg)
        self.reason = reason


def _cell_record(c):
    return dict(loop=[int(v) for v in c["loop"]], low=int(c["low"]), up=int(c["up"]),
                tip=None if c.get("tip") is None else int(c["tip"]), hole=None if c.get("hole") is None else int(c["hole"]),
                sides=[[(int(a), int(b)) for a, b in side] for side in c["sides"]])


def plan_record(arr, cells):
    """What fixes the plan arrangement: dict(n_V, edges, cells [loop, low, up, tip, hole, sides])."""
    return dict(n_V=int(len(arr.V)), edges=sorted((int(a), int(b)) for a, b in arr.edges),
                cells=[_cell_record(c) for c in cells])


def _norm(v):
    if isinstance(v, (list, tuple)):
        return [_norm(x) for x in v]
    return v


def plan_difference(ref, arr, cells):
    """A sentence on the first difference between the recorded arrangement ``ref`` (plan_record) and (arr, cells), else ""."""
    new = plan_record(arr, cells)
    if new["n_V"] != ref["n_V"]:
        return f"{ref['n_V']} plan vertices at the base design, {new['n_V']} here (a cut line appeared or went)"
    if new["edges"] != ref["edges"]:
        gone = sorted(set(map(tuple, ref["edges"])) - set(map(tuple, new["edges"])))[:3]
        come = sorted(set(map(tuple, new["edges"])) - set(map(tuple, ref["edges"])))[:3]
        return f"the plan edges differ (base only {gone}, here only {come})"
    if len(new["cells"]) != len(ref["cells"]):
        return f"{len(ref['cells'])} plan cells at the base design, {len(new['cells'])} here"
    for i, (a, b) in enumerate(zip(ref["cells"], new["cells"])):
        for key, what in (("loop", "its boundary"), ("low", "its lower facet"), ("up", "its upper facet"), ("hole", "its hole"),
                          ("tip", "its sharp tip (TIP_DEG)"), ("sides", "its corners (CORNER_DEG)")):
            if _norm(a[key]) != _norm(b[key]):
                return f"plan cell {i} changed {what}: {a[key]!r} -> {b[key]!r}" if key in ("low", "up", "hole", "tip") \
                    else f"plan cell {i} changed {what}"
    return ""


def plan_topology(part):
    """The recorded plan topology of a meshed part (a result of mesh_solid_swept, or m.parts[i]): dict(arrangement, counts
    [(a, b, n)], spokes), what ``counts`` of mesh_solid_swept takes."""
    return dict(arrangement=plan_record(part["arrangement"], part["cells"]),
                counts=sorted((int(a), int(b), int(n)) for (a, b), n in part["counts"].items()),
                spokes=[None if c.get("spoke_n") is None else [int(s) for s in c["spoke_n"]] for c in part["cells"]])


def given_intervals(arr, cells, rec, blocks=(), prescribed=None):
    """The edge and spoke counts of the recorded plan topology ``rec`` (plan_topology) instead of the integer program of
    assign_intervals: the arrangement must be the recorded one, the counts must keep the rules of every cell (opposite sides equal,
    the two sides at a wedge tip equal, sum(side_i) = s_{i-1} + s_{i+1} with spokes >= 1, O-grid sides >= 2) and the
    ``prescribed`` divisions. Raises PlanChanged with the reason; sets c["side_eids"] and c["spoke_n"] like assign_intervals."""
    why = plan_difference(rec["arrangement"], arr, cells)
    if why:
        raise PlanChanged(f"the plan arrangement changed: {why}", "arrangement")
    E = sorted({(min(a, b), max(a, b)) for c in cells for a, b in zip(c["loop"], c["loop"][1:] + c["loop"][:1])})
    counts = {(int(a), int(b)): int(n) for a, b, n in rec["counts"]}
    if set(counts) != set(E):
        raise PlanChanged("the recorded counts are not on the edges of the plan cells", "counts")
    spokes = rec["spokes"]
    if len(spokes) != len(cells):
        raise PlanChanged(f"{len(spokes)} recorded spoke lists for {len(cells)} plan cells", "counts")
    eid = {e: i for i, e in enumerate(E)}
    n_of = lambda side: sum(counts[(min(a, b), max(a, b))] for a, b in side)          # noqa: E731
    # as assign_intervals: an O-grid side edge has at least 2 intervals unless a prescribed division fixes it (the conforming joint
    # imports its plan quads with one interval each, also on the sides of the hole blocks: conforming_mesh, 29 Nov 2026)
    fixed_e = {E[i] for i in _prescribed_divisions(arr, E, prescribed)}
    for ci, (c, s) in enumerate(zip(cells, spokes)):
        sides = c["sides"]
        c["side_eids"] = [[eid[(min(a, b), max(a, b))] for a, b in side] for side in sides]
        n = [n_of(side) for side in sides]
        if c.get("hole") is not None:
            ok = all(counts[(min(a, b), max(a, b))] >= 2 or (min(a, b), max(a, b)) in fixed_e for side in sides for a, b in side) and s is None
        elif c.get("plain_tri"):
            ok = all(v == 1 for v in n) and s is None
        elif c.get("tip") is not None:
            ok = n[c["tip"]] == n[c["tip"] - 1] and s is None
        elif len(sides) == 4:
            ok = n[0] == n[2] and n[1] == n[3] and s is None
        else:
            k = len(sides)
            ok = s is not None and len(s) == k and min(s) >= 1 and all(n[i] == s[(i - 1) % k] + s[(i + 1) % k] for i in range(k))
        if not ok:
            raise PlanChanged(f"plan cell {ci}: the recorded counts break its rule", "counts")
        if s is not None:
            c["spoke_n"] = [int(v) for v in s]
    for i, v in _prescribed_divisions(arr, E, prescribed).items():
        if counts[E[i]] != v:
            raise PlanChanged(f"the recorded count {counts[E[i]]} of plan edge {E[i]} is not the prescribed {v}", "counts")
    return counts


def assign_intervals(arr, cells, l_e, blocks=(), prescribed=None):
    """The interval counts (see _assign_intervals_once). With prescribed divisions (the imported quads of a conforming or matched joint)
    the rules of a few free cells may have no solution: a sharp triangle next to the imported region with one side fixed at one
    interval and the other split into two or three (the WB2.0 periodic unit, 29 Nov 2026: user "all meshs of the assemblies should be
    conforming"). Such a cell is then freed of its rule (``free_tri``) and meshed in triangles, wedges in the sweep (mesh_cells);
    every cell that has a solution keeps its quads, and a mesh without the conflict is the mesh of before."""
    try:
        return _assign_intervals_once(arr, cells, l_e, blocks, prescribed)
    except ValueError as e:
        if not prescribed or "interval assignment failed" not in str(e):
            raise
    for _ in range(6):
        bad = _rule_conflicts(arr, cells, prescribed)
        if not bad:
            break
        for ci in bad:
            cells[ci]["free_tri"] = True
        try:
            return _assign_intervals_once(arr, cells, l_e, blocks, prescribed)
        except ValueError as e:
            if "interval assignment failed" not in str(e):
                raise
    return _assign_intervals_once(arr, cells, l_e, blocks, prescribed)


def _rule_conflicts(arr, cells, prescribed):
    """The cells whose count rule cannot hold with the prescribed divisions: per side the range of its count (a fixed edge its count,
    a free edge 1 or more); a wedge needs its two sides at the tip equal, a four-sided cell its opposite sides equal, a k-sided cell
    every side at least 2 (two spokes of at least 1)."""
    E = sorted({(min(a, b), max(a, b)) for c in cells for a, b in zip(c["loop"], c["loop"][1:] + c["loop"][:1])})
    eid = {e: i for i, e in enumerate(E)}
    fixed = _prescribed_divisions(arr, E, prescribed)
    BIG = 10 ** 6
    out = []
    for ci, c in enumerate(cells):
        if c.get("hole") is not None or c.get("free_tri") or c.get("plain_tri"):
            continue
        S = [[eid[(min(a, b), max(a, b))] for a, b in side] for side in c["sides"]]
        rng = lambda side: (sum(fixed.get(e, 1) for e in side), sum(fixed.get(e, BIG) for e in side))      # noqa: E731
        apart = lambda u, v: u[1] < v[0] or v[1] < u[0]                                                      # noqa: E731
        if c.get("tip") is not None:
            k = c["tip"]
            if apart(rng(S[k]), rng(S[k - 1])):
                out.append(ci)
        elif len(S) == 4:
            if apart(rng(S[0]), rng(S[2])) or apart(rng(S[1]), rng(S[3])):
                out.append(ci)
        elif any(rng(side)[1] < 2 for side in S):
            out.append(ci)
    return out


def _assign_intervals_once(arr, cells, l_e, blocks=(), prescribed=None):
    """Edge counts n_e and spoke counts by one integer program (scipy milp, HiGHS): for a four-sided cell opposite sides
    equal, for the others sum(side_i) = s_{i-1} + s_{i+1} with spokes s >= 1; an O-grid block side at least 2 and its
    target from the hole size; minimise sum |n_e - t_e| / t_e with t_e = length / l_e.  ``prescribed`` [(p, q, n)]
    fixes the division of the plan segment p-q into n equal parts (the edges of the arrangement on it get their share),
    so that a facet shared with a neighbouring module is divided as the neighbour divides it (B1 from outside)."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    E = sorted({(min(a, b), max(a, b)) for c in cells for a, b in zip(c["loop"], c["loop"][1:] + c["loop"][:1])})
    eid = {e: i for i, e in enumerate(E)}
    ne = len(E)
    L = np.array([np.linalg.norm(arr.V[a] - arr.V[b]) for a, b in E])
    t = L / l_e
    lb = np.maximum(1.0, np.ceil(L / (MAX_STRETCH * l_e) - 1e-9))   # no element edge along a cell edge longer than MAX_STRETCH l_e
    fixed = _prescribed_divisions(arr, E, prescribed)                 # prescribed divisions from outside (a shared facet of a neighbour)
    rows, rhs, spokes = [], [], []                                    # equality rows over [n, s]
    ns = 0
    for ci, c in enumerate(cells):
        sides = c["sides"]
        S = [[eid[(min(a, b), max(a, b))] for a, b in side] for side in sides]
        c["side_eids"] = S
        if c.get("hole") is not None:
            blk = next(b for b in blocks if b["k"] == c["hole"])
            tb = max(2.0, 2 * math.pi * blk["r"] / (4 * blk["l_h"]))
            for side in S:
                for e in side:
                    lb[e] = max(lb[e], 2)
                    t[e] = max(t[e], tb)
            c["spokes"] = None
            continue
        if c.get("free_tri") or c.get("plain_tri"):                   # no rule: meshed in triangles (assign_intervals, mesh_cells)
            c["spokes"] = None
            continue
        if c.get("tip") is not None:                                  # a wedge triangle: the two sides at the tip are opposite sides
            k = c["tip"]
            row = {}
            for e in S[k]:                                            # side k runs from the tip
                row[e] = row.get(e, 0) + 1
            for e in S[k - 1]:                                        # side k - 1 runs into the tip
                row[e] = row.get(e, 0) - 1
            rows.append(row)
            rhs.append(0.0)
            c["spokes"] = None
            continue
        if len(S) == 4:
            for p, q in ((0, 2), (1, 3)):
                r = {}
                for e in S[p]:
                    r[e] = r.get(e, 0) + 1
                for e in S[q]:
                    r[e] = r.get(e, 0) - 1
                rows.append(r)
                rhs.append(0.0)
            c["spokes"] = None
        else:
            k = len(S)
            base = ns
            ns += k
            cen = arr.V[c["loop"]].mean(axis=0)
            for i in range(k):
                mid = 0.5 * (arr.V[sides[i][0][0]] + arr.V[sides[i][-1][1]])
                spokes.append(np.linalg.norm(mid - cen) / l_e)
            c["spokes"] = list(range(base, base + k))
            for i in range(k):
                r = {}
                for e in S[i]:
                    r[e] = r.get(e, 0) + 1
                r[("s", base + (i - 1) % k)] = r.get(("s", base + (i - 1) % k), 0) - 1
                r[("s", base + (i + 1) % k)] = r.get(("s", base + (i + 1) % k), 0) - 1
                rows.append(r)
                rhs.append(0.0)
    ts = np.array(spokes) if ns else np.zeros(0)
    nv = 2 * ne + 2 * ns                                              # [n, s, d_n, d_s]

    def col(key):
        return ne + key[1] if isinstance(key, tuple) else key
    A = np.zeros((len(rows) + 2 * ne + 2 * ns, nv))
    lo = np.zeros(len(A))
    hi = np.zeros(len(A))
    for r_, (row, b) in enumerate(zip(rows, rhs)):
        for key, v in row.items():
            A[r_, col(key)] += v
        lo[r_] = hi[r_] = b
    r0 = len(rows)
    tt = np.concatenate([t, ts])
    for j in range(ne + ns):                                         # d_j >= |x_j - t_j|
        A[r0 + 2 * j, j], A[r0 + 2 * j, ne + ns + j] = 1, -1
        lo[r0 + 2 * j], hi[r0 + 2 * j] = -np.inf, tt[j]
        A[r0 + 2 * j + 1, j], A[r0 + 2 * j + 1, ne + ns + j] = -1, -1
        lo[r0 + 2 * j + 1], hi[r0 + 2 * j + 1] = -np.inf, -tt[j]
    w = np.concatenate([1 / np.maximum(t, 1.0), 0.5 / np.maximum(ts, 1.0)])
    cost = np.concatenate([np.zeros(ne + ns), w])
    lbs = np.concatenate([lb, np.ones(ns), np.zeros(ne + ns)])
    ubs = np.concatenate([np.maximum(np.ceil(4 * t + 8), lb + 8), np.ceil(4 * ts + 8), np.full(ne + ns, np.inf)])
    for i, v in fixed.items():
        lbs[i] = ubs[i] = v
    integ = np.concatenate([np.ones(ne + ns), np.zeros(ne + ns)])
    if fixed:
        # prescribed divisions (the matched joint, fesolver/joint_matched.py, 28 Nov 2026: a slave takes the master's quads), which
        # the stretch bound often cannot meet next to them: the bound gives way (every free edge at least one division), the
        # divisions stay
        free_e = np.array([i not in fixed for i in range(ne)])
        lbs[:ne][free_e] = 1.0
    res = milp(cost, constraints=LinearConstraint(A, lo, hi), integrality=integ, bounds=Bounds(lbs, ubs),
               options=dict(time_limit=60.0))
    if res.x is None:
        raise ValueError(f"interval assignment failed: {res.message}")
    x = np.round(res.x).astype(int)
    counts = {e: int(x[i]) for i, e in enumerate(E)}
    spk = x[ne:ne + ns]
    for c in cells:
        if c.get("spokes") is not None:
            c["spoke_n"] = [int(spk[i]) for i in c["spokes"]]
    return counts


class _Plan:
    """The quad mesh of the plan: node positions, per cell its quads (ccw node ids)."""

    def __init__(self, V, D=None):
        self.P = [np.asarray(p, float) for p in V]
        self.D = [None] * len(self.P) if D is None else [np.asarray(d, float) for d in D]   # column vectors (sweep "normal")
        self.edge_nodes = {}

    def add(self, p, d=None):
        self.P.append(np.asarray(p, float))
        self.D.append(None if d is None else np.asarray(d, float))
        return len(self.P) - 1

    def _lerp_d(self, i, j, t):
        di, dj = self.D[i], self.D[j]
        return None if di is None or dj is None else di + t * (dj - di)

    def edge(self, a, b, n):
        key = (min(a, b), max(a, b))
        if key not in self.edge_nodes:
            i, j = key
            ids = [i] + [self.add(self.P[i] + (k / n) * (self.P[j] - self.P[i]), self._lerp_d(i, j, k / n)) for k in range(1, n)] + [j]
            self.edge_nodes[key] = ids
        ids = self.edge_nodes[key]
        return ids if a < b else ids[::-1]

    def line(self, a, b, n):
        """Nodes on the straight line from node a to node b, n segments (new interior nodes)."""
        return [a] + [self.add(self.P[a] + (k / n) * (self.P[b] - self.P[a]), self._lerp_d(a, b, k / n)) for k in range(1, n)] + [b]

    def tfi(self, bottom, right, top, left):
        """Transfinite interpolation (Gordon & Hall 1973) of the patch with the four node lists (bottom P00->Pn0,
        right Pn0->Pnm, top P0m->Pnm, left P00->P0m); returns the (n+1, m+1) grid of node ids."""
        n, m = len(bottom) - 1, len(left) - 1
        assert len(top) == n + 1 and len(right) == m + 1, "opposite sides of a patch need equal counts"
        X = lambda ids: np.array([self.P[i] for i in ids])                       # noqa: E731
        B, T, Lf, R = X(bottom), X(top), X(left), X(right)

        def s(Q):
            d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))])
            if d[-1] <= 0.0:                                          # a side collapsed to one point (the tip of a wedge cell)
                return None
            return d / d[-1]
        sb, st, sl, sr = s(B), s(T), s(Lf), s(R)
        if st is None:                                                # collapsed top: take the spacing of the bottom
            st = sb
        if sb is None:
            sb = st
        G = np.empty((n + 1, m + 1), dtype=int)
        G[:, 0], G[:, m], G[0, :], G[n, :] = bottom, top, left, right
        P00, Pn0, P0m, Pnm = B[0], B[n], T[0], T[n]
        ids = list(bottom) + list(right) + list(top) + list(left)
        withd = all(self.D[k] is not None for k in ids)                         # the column vectors, blended like the points
        if withd:
            Dv = lambda q: np.array([self.D[k] for k in q])                     # noqa: E731
            DB, DT, DL, DR = Dv(bottom), Dv(top), Dv(left), Dv(right)
        for i in range(1, n):
            for j in range(1, m):
                du, dv = st[i] - sb[i], sr[j] - sl[j]
                u = (sb[i] + sl[j] * du) / (1 - du * dv)
                v = (1 - u) * sl[j] + u * sr[j]
                p = ((1 - v) * B[i] + v * T[i] + (1 - u) * Lf[j] + u * R[j]
                     - ((1 - u) * (1 - v) * P00 + u * (1 - v) * Pn0 + (1 - u) * v * P0m + u * v * Pnm))
                d = ((1 - v) * DB[i] + v * DT[i] + (1 - u) * DL[j] + u * DR[j]
                     - ((1 - u) * (1 - v) * DB[0] + u * (1 - v) * DB[n] + (1 - u) * v * DT[0] + u * v * DT[n])) if withd else None
                G[i, j] = self.add(p, d)
        return G


def _wedge_fan(plan, S, k):
    """The quads of a triangle cell with its sharp corner k collapsed (tips "wedge"): one transfinite patch whose bottom is
    the side opposite the tip, whose two sides run to the tip and whose top is the tip itself, repeated.  The quads of the
    last row have their two top corners at the tip, [a, b, tip, tip], and become wedges in the sweep."""
    to_tip_left = S[k][::-1]                       # side k runs tip -> corner k + 1; reversed: corner k + 1 -> tip
    bottom = S[(k + 1) % 3]                        # corner k + 1 -> corner k + 2, the side opposite the tip
    to_tip_right = S[(k + 2) % 3]                  # corner k + 2 -> tip
    tip = to_tip_left[-1]
    top = [tip] * len(bottom)                      # the collapsed side: every node is the tip
    G = plan.tfi(bottom, to_tip_right, top, to_tip_left)
    quads = _grid_quads(G)
    return quads


def _tri_cell(plan, S):
    """A cell freed of its count rule (assign_intervals): its boundary nodes in one ring, cut into triangles by ear clipping in the
    plan, each triangle a quad collapsed at its last corner [a, b, c, c] (a wedge in the sweep, as the tips of _wedge_fan). No node
    inside, so the imported edges around it keep their nodes."""
    ring = []
    for side in S:
        ring += side if not ring else side[1:]
    if len(ring) > 1 and ring[0] == ring[-1]:
        ring = ring[:-1]
    P = {i: np.asarray(plan.P[i], float)[:2] for i in ring}
    area = lambda a, b, c: (P[b][0] - P[a][0]) * (P[c][1] - P[a][1]) - (P[b][1] - P[a][1]) * (P[c][0] - P[a][0])   # noqa: E731
    if sum(area(ring[0], ring[k], ring[k + 1]) for k in range(1, len(ring) - 1)) < 0:
        ring = ring[::-1]                                             # counter-clockwise
    # a fan from a node at the centroid when every triangle of it turns the right way (a node on a straight side, the end of a
    # divided edge, is then a corner of two triangles and of no flat one); else ear clipping
    R = np.array([P[i] for i in ring]); x, y = R[:, 0], R[:, 1]; xn, yn = np.roll(x, -1), np.roll(y, -1)
    cr = x * yn - xn * y; A2 = cr.sum()
    if abs(A2) > 1e-12:
        C = np.array([((x + xn) * cr).sum(), ((y + yn) * cr).sum()]) / (3.0 * A2)
        tri_ok = all((P[ring[k]][0] - C[0]) * (P[ring[(k + 1) % len(ring)]][1] - C[1]) - (P[ring[k]][1] - C[1]) * (P[ring[(k + 1) % len(ring)]][0] - C[0]) > 1e-9
                     for k in range(len(ring)))
        if tri_ok:
            Dc = [plan.D[i] for i in ring]
            c_id = plan.add(C, None if any(d is None for d in Dc) else np.mean(Dc, axis=0))
            return [[ring[k], ring[(k + 1) % len(ring)], c_id, c_id] for k in range(len(ring))]
    quads, V = [], list(ring)
    def inside(q, a, b, c):
        return area(a, b, q) > 1e-12 and area(b, c, q) > 1e-12 and area(c, a, q) > 1e-12
    guard = 0
    while len(V) > 3 and guard < 10 * len(ring):
        guard += 1
        best = None
        for k in range(len(V)):                                       # the ear with the largest smallest angle
            a, b, c = V[k - 1], V[k], V[(k + 1) % len(V)]
            if area(a, b, c) <= 1e-12 or any(inside(q, a, b, c) for q in V if q not in (a, b, c)):
                continue
            ang = []
            for u, v, w in ((a, b, c), (b, c, a), (c, a, b)):
                x, y = P[v] - P[u], P[w] - P[u]
                ang.append(math.acos(max(-1.0, min(1.0, x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-300)))))
            if best is None or min(ang) > best[0]:
                best = (min(ang), k)
        if best is None:
            raise ValueError("a free cell could not be cut into triangles")
        k = best[1]
        a, b, c = V[k - 1], V[k], V[(k + 1) % len(V)]
        quads.append([a, b, c, c])
        del V[k]
    if len(V) == 3:
        if area(V[0], V[1], V[2]) <= 1e-12:
            raise ValueError("a free cell left a flat triangle")
        quads.append([V[0], V[1], V[2], V[2]])
    return quads


def _plain_tri(plan, S):
    """A cell of the triangle plan (plan_mesh "tri"): its three sides of one interval each as one quad collapsed at its smallest
    angle, [a, b, t, t] (a wedge in the sweep, cut into tetrahedra by tet10_of). Raises when a side is divided."""
    ring = []
    for side in S:
        if len(side) != 2:
            raise ValueError(f"plan_mesh 'tri': a triangle side is divided into {len(side) - 1} intervals")
        ring.append(side[0])
    P = np.array([plan.P[i][:2] for i in ring], float)
    if (P[1, 0] - P[0, 0]) * (P[2, 1] - P[0, 1]) - (P[1, 1] - P[0, 1]) * (P[2, 0] - P[0, 0]) < 0:
        ring, P = ring[::-1], P[::-1]
    ang = []
    for k in range(3):
        u, v = P[(k + 1) % 3] - P[k], P[(k + 2) % 3] - P[k]
        ang.append(math.acos(max(-1.0, min(1.0, float(u @ v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-300)))))
    k = int(np.argmin(ang))
    a, b, t = ring[(k + 1) % 3], ring[(k + 2) % 3], ring[k]
    return [[a, b, t, t]]


def _grid_quads(G):
    n, m = G.shape[0] - 1, G.shape[1] - 1
    return [[G[i, j], G[i + 1, j], G[i + 1, j + 1], G[i, j + 1]] for i in range(n) for j in range(m)]


def _side_nodes(plan, side, counts):
    ids = []
    for a, b in side:
        seg = plan.edge(a, b, counts[(min(a, b), max(a, b))])
        ids += seg if not ids else seg[1:]
    return ids


def mesh_cells(arr, cells, counts, blocks, solid, D=None):
    """Quads of every cell: transfinite patch (4 sides), midpoint subdivision (other), O-grid (hole block).
    Returns the plan and, per cell, its quads; the block nodes carry their 3-D bottom point and column direction.
    ``D``: the column vectors of the arrangement vertices (sweep "normal"), carried to every plan node."""
    plan = _Plan(arr.V, D)
    special = {}                                                      # node -> (bottom point 3D, direction)
    walls = {}                                                        # hole k -> ring-0 node ids (ccw)
    for c in cells:
        S = [_side_nodes(plan, side, counts) for side in c["sides"]]
        if c.get("hole") is not None:
            blk = next(b for b in blocks if b["k"] == c["hole"])
            if blk.get("tri") is not None:                            # hole_mesh "tri": quads at the hole, triangles out to the cavity
                c["quads"] = _tri_registered(plan, S, blk, solid, c, special, walls)
                continue                                              # oriented on the contact plane (not by the plan of the bases)
            c["quads"] = _ogrid(plan, S, blk, solid, c, special, walls)
        elif c.get("plain_tri"):
            c["quads"] = _plain_tri(plan, S)
        elif c.get("free_tri"):
            c["quads"] = _tri_cell(plan, S)
        elif c.get("tip") is not None:
            c["quads"] = _wedge_fan(plan, S, c["tip"])
        elif len(S) == 4:
            G = plan.tfi(S[0], S[1], S[2][::-1], S[3][::-1])
            c["quads"] = _grid_quads(G)
        else:
            k = len(S)
            s = c["spoke_n"]
            split = [S[i][s[(i - 1) % k]] for i in range(k)]
            wts = np.array([1.0 / s[i] for i in range(k)])                 # short spokes pull the centre (needle triangles)
            Dc = [plan.D[q] for q in split]
            C = plan.add(np.sum([w_ * plan.P[q] for w_, q in zip(wts, split)], axis=0) / wts.sum(),
                         None if any(d is None for d in Dc) else np.sum([w_ * d for w_, d in zip(wts, Dc)], axis=0) / wts.sum())
            spoke = [plan.line(split[i], C, s[i]) for i in range(k)]
            quads = []
            for i in range(k):
                a_i = s[(i - 1) % k]
                bottom = S[i][:a_i + 1]
                right = spoke[i]
                top = spoke[(i - 1) % k]
                left = S[(i - 1) % k][s[(i - 2) % k]:][::-1]
                G = plan.tfi(bottom, right, top, left)
                quads += _grid_quads(G)
            c["quads"] = quads
        for q in c["quads"]:                                          # ccw in plan
            if _shoelace(np.array([plan.P[i] for i in q])) < 0:
                q.reverse()
    fixed = set(range(len(arr.V))) | {i for ids in plan.edge_nodes.values() for i in ids} | set(special)
    for c in cells:
        if c.get("hole") is None:
            _smooth(plan, c, fixed, solid)
    return plan, special, walls


def _quad_sj_on_plane(P3):
    """Minimum corner scaled Jacobian of quads (n, 4, 3) lying in a plane.  A corner on a collapsed edge (the tip of a
    wedge quad [a, b, tip, tip]) has no angle and is left out."""
    out = np.inf * np.ones(len(P3))
    n = np.cross(P3[:, 2] - P3[:, 0], P3[:, 3] - P3[:, 1])
    n /= np.linalg.norm(n, axis=1)[:, None]
    for i in range(4):
        a, b = P3[:, (i + 1) % 4] - P3[:, i], P3[:, (i - 1) % 4] - P3[:, i]
        length_product = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        has_angle = length_product > 0.0
        sj = np.full(len(P3), np.inf)
        sj[has_angle] = np.einsum("ti,ti->t", np.cross(a, b), n)[has_angle] / length_product[has_angle]
        out = np.minimum(out, sj)
    return out


def _smooth(plan, cell, fixed, solid, sweeps=20):
    """Laplacian smoothing of the interior plan nodes of a cell, measured in its lower facet plane (the plan is an
    affine image of it); Jacobi sweeps, a node's move is kept only when the worst scaled Jacobian of the quads around
    it does not drop."""
    import scipy.sparse as sp
    quads = np.array(cell["quads"])
    ids = np.unique(quads)
    loc = {int(g): i for i, g in enumerate(ids)}
    Ql = np.vectorize(loc.get)(quads)
    free = np.array([i for i, g in enumerate(ids) if int(g) not in fixed], dtype=int)
    if not len(free):
        return
    nl = np.asarray(solid["normals"][cell["low"]], float)
    x0 = np.asarray(solid["X"][solid["faces"][cell["low"]][0]], float)
    P = np.array([plan.P[g] for g in ids])
    P = np.column_stack([P, x0[2] - (nl[0] * (P[:, 0] - x0[0]) + nl[1] * (P[:, 1] - x0[1])) / nl[2]])
    e = np.vstack([Ql[:, [0, 1]], Ql[:, [1, 2]], Ql[:, [2, 3]], Ql[:, [3, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    n = len(ids)
    A = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    deg = np.asarray(A.sum(axis=1)).ravel()

    def node_min(P_):
        q = _quad_sj_on_plane(P_[Ql])
        m = np.full(n, np.inf)
        for k in range(4):
            np.minimum.at(m, Ql[:, k], q)
        return m
    m_old = node_min(P)
    for _ in range(sweeps):
        Pn = P.copy()
        Pn[free] = (A @ P)[free] / deg[free, None]
        m_new = node_min(Pn)
        ok = free[m_new[free] >= m_old[free] - 1e-12]
        if not len(ok):
            break
        Pt = P.copy()
        Pt[ok] = Pn[ok]
        m_t = node_min(Pt)
        if m_t.min() < m_old.min() - 1e-12:                           # simultaneous moves made a quad worse: stop
            break
        moved = np.abs(Pt - P).max()
        P, m_old = Pt, m_t
        if moved < 1e-6:
            break
    for i in free:
        plan.P[int(ids[i])] = P[i, :2].copy()


def _ogrid(plan, S, blk, solid, cell, special, walls):
    ring = []
    for side in S:
        ring += side[:-1]
    M = len(ring)
    cb, e1, e2, u = blk["cb"], blk["e1"], blk["e2"], blk["u"]
    n_low = np.asarray(solid["normals"][cell["low"]], float)
    X0 = np.asarray(solid["X"][solid["faces"][cell["low"]][0]], float)
    Q = np.array([[plan.P[i][0], plan.P[i][1], 0.0] for i in ring])
    Q[:, 2] = X0[2] - (n_low[0] * (Q[:, 0] - X0[0]) + n_low[1] * (Q[:, 1] - X0[1])) / n_low[2]
    if blk.get("reg") is not None:
        return _ogrid_registered(plan, ring, Q, blk, n_low, X0, special, walls)
    phi = np.arctan2((Q - cb) @ e2, (Q - cb) @ e1)
    grow = 1 + 2 * math.pi / M                                        # square elements: radial step = arc step
    r, rh = blk["r"], blk["r_head"]
    radii = [r]
    if rh > r:
        J1 = max(1, int(math.ceil(math.log(rh / r) / math.log(grow))))
        radii = list(r * (rh / r) ** (np.arange(J1 + 1) / J1))
    Rc = radii[-1]
    span = np.linalg.norm(Q - cb, axis=1).mean()
    J2 = max(1, int(math.ceil(math.log(span / Rc) / math.log(grow))))
    tb = (np.cumsum(grow ** np.arange(J2)) / np.sum(grow ** np.arange(J2)))   # blend parameters, finer at the circle
    rings = []
    blk["circles"] = []
    for rho in radii:
        pts = cb + rho * (np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2)
        ids = [plan.add(p[:2]) for p in pts]
        for i, p in zip(ids, pts):
            special[i] = (p, u)
        rings.append(ids)
        blk["circles"].append((ids, rho))
    circ = cb + Rc * (np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2)
    for t in tb[:-1]:
        pts = (1 - t) * circ + t * Q
        d = (1 - t) * u + t * np.array([0.0, 0.0, 1.0])
        d /= np.linalg.norm(d)
        ids = [plan.add(p[:2]) for p in pts]
        for i, p in zip(ids, pts):
            special[i] = (p, d)
        rings.append(ids)
    rings.append(ring)
    walls[blk["k"]] = rings[0]
    quads = []
    for j in range(len(rings) - 1):
        for i in range(M):
            quads.append([rings[j][i], rings[j][(i + 1) % M], rings[j + 1][(i + 1) % M], rings[j + 1][i]])
    return quads


def _ogrid_registered(plan, ring, Q_low, blk, n_low, X0, special, walls):
    """The O-grid of the matched joint (fesolver/joint_matched.py, 28 Nov 2026): the rings laid out on the contact plane
    (blk["reg"]: the lower or the upper face of this plate) around the point where the axis pierces it, so the two plates of a
    joint have the same rings there.  The ring columns run along the axis; a blend ring at the parameter t between the outer
    circle and the square runs along d_t = (1 - t) l_u u + t l_z e_z (l_u, l_z: the axial and the vertical length through the
    plate), the affine blend of the axial and the vertical column, so its node on the contact plane is the same blend of the two
    in both plates.  The base of every column (its plan node) is where it meets the lower face."""
    cb, e1, e2, u = blk["cb"], blk["e1"], blk["e2"], blk["u"]
    M = len(ring)
    ez = np.array([0.0, 0.0, 1.0])
    n_up, x_up = np.asarray(blk["n_up"], float), np.asarray(blk["x_up"], float)
    thick = float((x_up - X0) @ n_up)                                  # the plate between its lower and upper planes, along n_up
    l_u, l_z = thick / float(n_up @ u), thick / float(n_up @ ez)
    up = blk["reg"] == "up"
    Q = Q_low + l_z * ez if up else Q_low                              # the square ring on the contact plane (vertical columns)
    c = cb + l_u * u if up else cb                                     # the axis on the contact plane
    phi = np.arctan2((Q - c) @ e2, (Q - c) @ e1)
    grow = 1 + 2 * math.pi / M
    r, rh = blk["r"], blk["r_head"]
    radii = [r]
    if rh > r:
        J1 = max(1, int(math.ceil(math.log(rh / r) / math.log(grow))))
        radii = list(r * (rh / r) ** (np.arange(J1 + 1) / J1))
    Rc = radii[-1]
    span = np.linalg.norm(Q - c, axis=1).mean()
    J2 = max(1, int(math.ceil(math.log(span / Rc) / math.log(grow))))
    tb = (np.cumsum(grow ** np.arange(J2)) / np.sum(grow ** np.arange(J2)))
    rings = []
    blk["circles"] = []
    for rho in radii:
        pts = c + rho * (np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2)
        base = pts - l_u * u if up else pts
        ids = [plan.add(p[:2]) for p in base]
        for i, p in zip(ids, base):
            special[i] = (p, u)
        rings.append(ids)
        blk["circles"].append((ids, rho))
    circ = c + Rc * (np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2)
    for t in tb[:-1]:
        d = (1 - t) * l_u * u + t * l_z * ez
        pts = (1 - t) * circ + t * Q
        base = pts - d if up else pts
        ids = [plan.add(p[:2]) for p in base]
        for i, p in zip(ids, base):
            special[i] = (p, d / np.linalg.norm(d))
        rings.append(ids)
    rings.append(ring)
    walls[blk["k"]] = rings[0]
    quads = []
    for j in range(len(rings) - 1):
        for i in range(M):
            quads.append([rings[j][i], rings[j][(i + 1) % M], rings[j + 1][(i + 1) % M], rings[j + 1][i]])
    return quads


def _tri_registered(plan, S, blk, solid, cell, special, walls):
    """The hole patch of hole_mesh "tri" (user, 29 Nov 2026: "the mesh does not look good because of this O ring, I dont think we
    need that" and "you can do an hexa dominated mesh and near the holes you can add triangles"): the cavity cell (the plan quads
    of the module plan removed around the hole, conforming_mesh.tri_patches) holds one ring of quads between the hole circle r
    and the washer circle r_head and the triangles of blk["tri"] from the washer circle out to the cavity boundary; the sweep
    makes the quads Hex20/Hex27 and the triangles wedges (the quad [a, b, t, t] collapsed at its sharpest corner t, the element
    form of tips "wedge").  As the registered O-grid (_ogrid_registered), the circles are laid out on the contact plane (blk["reg"])
    around cs, the point where the axis pierces it, and their columns run along the axis u; the cavity boundary keeps the
    vertical columns of the imported quads.  The triangles are given once per bolt in the contact frame (cs, e1, e2), so both
    plates of a joint carry the same triangles on the contact plane, node for node; the cavity boundary nodes are found by
    position.  Returns the quads (oriented on the contact plane, counter-clockwise in plan)."""
    rec = blk["tri"]
    ring = []
    for side in S:
        ring += side[:-1]
    cs, e1, e2, u = (np.asarray(blk[k], float) for k in ("cs", "e1", "e2", "u"))
    n_low = np.asarray(solid["normals"][cell["low"]], float)
    X0 = np.asarray(solid["X"][solid["faces"][cell["low"]][0]], float)
    ez = np.array([0.0, 0.0, 1.0])
    n_up, x_up = np.asarray(blk["n_up"], float), np.asarray(blk["x_up"], float)
    thick = float((x_up - X0) @ n_up)
    l_u, l_z = thick / float(n_up @ u), thick / float(n_up @ ez)
    up = blk["reg"] == "up"
    Q = np.array([[plan.P[i][0], plan.P[i][1], 0.0] for i in ring])
    Q[:, 2] = X0[2] - (n_low[0] * (Q[:, 0] - X0[0]) + n_low[1] * (Q[:, 1] - X0[1])) / n_low[2]
    if up:
        Q = Q + l_z * ez                                               # the cavity boundary on the contact plane (vertical columns)
    E2 = np.column_stack([e1, e2])
    q2 = (Q - cs) @ E2
    B = np.asarray(rec["B"], float)
    if len(ring) != len(B):
        raise ValueError(f"module {solid['index']}: hole {blk['k']} (hole_mesh 'tri'): the cavity cell has {len(ring)} boundary nodes, "
                         f"the patch {len(B)} (a line of the body crosses the cavity)")
    D = np.linalg.norm(q2[:, None, :] - B[None, :, :], axis=2)
    perm = np.argmin(D, axis=0)
    if len(set(perm.tolist())) != len(B) or D[perm, np.arange(len(B))].max() > 1e-6:
        raise ValueError(f"module {solid['index']}: hole {blk['k']} (hole_mesh 'tri'): the cavity boundary is not the patch's "
                         f"(off by {D[perm, np.arange(len(B))].max():.2e} mm)")
    bnode = [ring[int(i)] for i in perm]
    bxy = Q[perm][:, :2]                                               # their contact-plane points in plan
    M = int(rec["M"])
    phi = float(rec["phi0"]) + 2 * math.pi * np.arange(M) / M
    r, rh = float(blk["r"]), float(blk["r_head"])
    # hole_mesh "graded" (29 Nov 2026, user: "they still have the O around"): no washer circle, the triangles start at the hole
    radii = [r] + ([rh] if rh > r and rec.get("washer", True) else [])
    rings, cxy = [], None
    blk["circles"] = []
    for rho in radii:
        pts = cs + rho * (np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2)
        base = pts - l_u * u if up else pts
        ids = [plan.add(p[:2]) for p in base]
        for i, p in zip(ids, base):
            special[i] = (p, u)
        rings.append(ids)
        blk["circles"].append((ids, rho))
        cxy = pts[:, :2]
    walls[blk["k"]] = rings[0]
    quads = []
    if len(rings) == 2:                                                # one ring of quads between the hole and the washer circle
        for j in range(M):
            q = [rings[0][j], rings[0][(j + 1) % M], rings[1][(j + 1) % M], rings[1][j]]
            P = np.array([plan.P[i] for i in q])
            quads.append(q if _shoelace(P) > 0 else q[::-1])
    # inner nodes of a graded patch (contact plane): their columns turn from the hole axis u at the hole circle to the vertical at the
    # cavity boundary, w = smoothstep((R1 - rho) / (R1 - r)), R1 the nearest boundary node; the column of weight w ends on the other face
    # (a convex combination of the two columns that do), so a small triangle at the hole is not sheared over by the tilt of u
    I2 = np.asarray(rec.get("I", np.zeros((0, 2))), float).reshape(-1, 2)
    I3 = cs + I2 @ E2.T
    inner = []
    if len(I2):
        R1 = float(np.linalg.norm(np.asarray(rec["B"], float), axis=1).min())
        w = np.clip((R1 - np.linalg.norm(I2, axis=1)) / max(R1 - r, 1e-9), 0.0, 1.0)
        w = w * w * (3 - 2 * w)
        for p, wk in zip(I3, w):
            d = wk * l_u * u + (1 - wk) * l_z * ez                    # through the plate, contact plane to the other face
            base = p - d if up else p
            i = plan.add(base[:2])
            special[i] = (base, d)
            inner.append(i)
    node = lambda v: bnode[v[1]] if v[0] == 0 else rings[-1][v[1]] if v[0] == 1 else inner[v[1]]        # noqa: E731
    xy = lambda v: bxy[v[1]] if v[0] == 0 else cxy[v[1]] if v[0] == 1 else I3[v[1], :2]                 # noqa: E731
    for a, b, t in rec["tris"]:
        if _shoelace(np.array([xy(a), xy(b), xy(t)])) < 0:
            a, b = b, a
        quads.append([node(a), node(b), node(t), node(t)])
    return quads


# ─── B4, B5: columns and the sweep ──────────────────────────────────────────────────────────────

def layer_levels(n_layers, planes=()):
    """Column fractions 0 = z_0 < ... < z_L = 1 with node planes at the fractions ``planes`` (textile layers); the
    n_layers elements are shared out over the intervals in proportion to their length, at least one each."""
    br = [0.0] + sorted(float(p) for p in planes if 0 < p < 1) + [1.0]
    gaps = np.diff(br)
    n = max(int(n_layers), len(gaps))
    k = np.maximum(1, np.round(gaps / gaps.sum() * n).astype(int))
    while k.sum() < n:                                                # the thickest elements get one more
        k[np.argmax(gaps / k)] += 1
    while k.sum() > n and (k > 1).any():
        j = np.flatnonzero(k > 1)
        k[j[np.argmin(gaps[j] / k[j])]] -= 1
    lev = [0.0]
    for g0, g, m in zip(br[:-1], gaps, k):
        lev += [g0 + g * (j + 1) / m for j in range(m)]
    return np.array(lev)


#: the direction of the columns: "vertical" (the default) along z, "normal" along the plate (21 Nov 2026, behind this switch:
#: fewer sheared hexahedra, but a worse worst element, outputs/swept_mesh/sweep_normal_check.json)
SWEEPS = ("vertical", "normal")


def _on_face(solid, fi, P, tol):
    """P (3-D) on the face fi: in its plane and inside its polygon (to tol)."""
    X = np.asarray(solid["X"], float)
    n = np.asarray(solid["normals"][fi], float)
    c0 = X[solid["faces"][fi][0]]
    if abs((P - c0) @ n) > tol:
        return False
    e1, e2 = _facet_frame(n)
    Q = np.array([[(p - c0) @ e1, (p - c0) @ e2] for p in X[solid["faces"][fi]]])
    return _point_in_poly(Q, np.array([(P - c0) @ e1, (P - c0) @ e2]), tol)


class _ColumnMap:
    """The columns along the plate (sweep "normal", user 21 Nov 2026, option 2 of the quality study).  With vertical columns
    a hexahedron on a plate of slope theta is sheared: its scaled Jacobian is about cos(theta) times the quality of its plan
    quad (WB1.0: the steep flanks at 58 deg, 0.53, about 1200 hexahedra between 0.3 and 0.5, and at the 19.4 deg tip of the
    flank triangle 0.53 x sin 19.4 deg = 0.17, the poor ones).  Here the columns run along the normal of the upper face inside
    every plate and turn to the columns the geometry fixes at its edges:

      vertex columns: every vertex U of the upper surface is sent down onto the planes of the lower faces across its upper
      faces (partner: the lower face whose plan overlaps the upper one, the most antiparallel) and stays in the walls at it,
      v the minimum-norm solution (Moore-Penrose) of n_l . v = n_l . U - n_l . x_l, n_w . v = 0; its plan position q = U - v.
      A vertex of the lower surface too (a knife edge) keeps v = 0.  A WB1.0 module is its lower surface lifted by 15 mm, so
      every vertex column is vertical there; a plate offset along its normal gets tilted vertex columns.  An upper face whose
      mapped plan would turn over (a taper narrower than its plate is thick, the chamfers at the slits) keeps vertical
      columns, and so do the faces it then turns over (iterated).
      field: a plan point p under the upper face u (its mapped polygon) has B on its lower plane, the normal column
      v_n = gap n_u (gap = n_u . (x_u - B)) and the boundary column v_b, the vertex columns interpolated along the nearest
      edge of the mapped polygon of u; D = (1 - w) v_n + w v_b with w = (1 - x)^2 (1 + 2 x), x = d / (BLEND |gap|), d the
      plan distance to that edge: the columns of the edges and the vertices, normal from BLEND plate thicknesses inward
      (C1, so the map stays one to one).  The top node is where B + s D meets the upper plane.
      points of the upper surface (the floor of a web, the lines on facets): their plan position solves B(p) + s D(p) = P
      (fixed point); their segments, split at the edges of the upper faces, are targets: a plan node on one has T on the
      3-D segment.

    ``ok`` is False (``reason``) when the mapped polygons do not tile the plan of the lower ones: the mesh is then swept
    vertically."""
    BLEND = 2.5

    def __init__(self, solid, tol):
        self.solid, self.tol = solid, tol
        self.low, self.up, self.wall = _classify(solid)
        self.X = np.asarray(solid["X"], float)
        self.N = np.asarray(solid["normals"], float)
        self.size = float(np.linalg.norm(np.ptp(self.X, axis=0)))
        F = solid["faces"]
        self.lowpoly = {fi: self.X[F[fi]][:, :2] for fi in self.low}
        self.lower_vertices = {v for fi in self.low for v in F[fi]}
        self.wall_seg = {}
        for w in self.wall:                                               # the plan of a wall: a segment
            P = self.X[F[w]][:, :2]
            d = P - P.mean(axis=0)
            e = np.linalg.svd(d)[2][0]
            t = d @ e
            self.wall_seg[w] = (P.mean(axis=0) + t.min() * e, P.mean(axis=0) + t.max() * e)
        from shapely.geometry import Polygon
        lp = {l: Polygon(self.lowpoly[l]).buffer(0) for l in self.low}
        self.partner = {}                                                 # upper face -> the lower face across the plate
        for u in self.up:
            pu = Polygon(self.X[F[u]][:, :2]).buffer(0)
            cand = [(round(-float(self.N[l] @ self.N[u]), 6), lp[l].intersection(pu).area, l) for l in self.low]
            cand = [c for c in cand if c[1] > 1e-6 * max(pu.area, 1e-12)]
            if cand:
                self.partner[u] = max(cand)[2]
        self.ok, self.reason = True, ""
        self.inconsistent = []                                            # upper vertices whose planes do not meet: kept vertical
        self.vertical_faces = set()                                       # upper faces kept on vertical columns (a taper)
        vmap = {v: self._vertex(self.X[v], v) for fi in self.up for v in F[fi]}
        for _ in range(len(self.up) + 1):                                 # a face that turns over keeps vertical columns at its vertices
            worse = [fi for fi in self.up if fi not in self.vertical_faces and
                     _shoelace(np.array([vmap[v] for v in F[fi]])) < 0.2 * _shoelace(self.X[F[fi]][:, :2])]
            if not worse:
                break
            for fi in worse:
                self.vertical_faces.add(fi)
                for v in F[fi]:
                    vmap[v] = self.X[v][:2].copy()
        self.vmap = vmap
        self.upper_polys, self.vvec = {}, {}
        a_low = sum(abs(_shoelace(P)) for P in self.lowpoly.values())
        a_up = 0.0
        for fi in self.up:
            P0 = self.X[F[fi]][:, :2]
            P1 = np.array([vmap[v] for v in F[fi]])
            s0, s1 = _shoelace(P0), _shoelace(P1)
            if abs(s0) > tol ** 2 and s0 * s1 <= 0:
                self.ok, self.reason = False, f"the mapped plan of upper face {fi} turns over"
            a_up += abs(s1)
            self.upper_polys[fi] = P1
            self.vvec[fi] = np.array([self.X[v] - np.array([q[0], q[1], self.z_lower(q)]) for v, q in zip(F[fi], P1)])
        if self.ok and abs(a_up - a_low) > 1e-6 * max(a_low, 1.0):
            self.ok, self.reason = False, f"the mapped upper faces cover {a_up:.1f} mm2 of plan, the lower ones {a_low:.1f} mm2"
        self.points, self.segs = [], []                                   # targets: (plan, 3-D) and (plan a, plan b, 3-D A, 3-D B)

    def _vertex(self, P, vertex):
        """The plan position of the column of the upper vertex P (see the class doc)."""
        F = self.solid["faces"]
        if vertex in self.lower_vertices:
            return P[:2].copy()                                           # a knife edge: the column has no height
        rows, rhs, seen = [], [], set()
        for u in self.up:
            l = self.partner.get(u)
            if l is None or l in seen or vertex not in F[u]:
                continue
            seen.add(l)
            rows.append(self.N[l])
            rhs.append(self.N[l] @ P - self.N[l] @ self.X[F[l][0]])
        if not rows:
            return P[:2].copy()                                           # nothing across the plate: vertical
        for w in self.wall:
            if vertex in F[w]:
                rows.append(self.N[w])
                rhs.append(0.0)
        A, b = np.array(rows), np.array(rhs)
        v = np.linalg.lstsq(A, b, rcond=None)[0]
        if np.abs(A @ v - b).max() > 10 * self.tol:                      # the planes do not meet at one point
            self.inconsistent.append(P.copy())
            return P[:2].copy()
        return (P - v)[:2]

    def z_lower(self, q):
        l = max(self.low, key=lambda f: _poly_dist(self.lowpoly[f], q))
        return float(_plane_z(self.solid, l, q))

    def up_of(self, q):
        return max(self.up, key=lambda f: _poly_dist(self.upper_polys[f], q))

    def field(self, p, low=None, up=None):
        """(B, D): the bottom point of the column at the plan point p and its vector (see the class doc)."""
        p = np.asarray(p, float)[:2]
        l = low if low is not None else max(self.low, key=lambda f: _poly_dist(self.lowpoly[f], p))
        u = up if up is not None else self.up_of(p)
        B = np.array([p[0], p[1], float(_plane_z(self.solid, l, p))])
        n = self.N[u]
        gap = float(n @ (self.X[self.solid["faces"][u][0]] - B))
        if u in self.vertical_faces:
            return B, np.array([0.0, 0.0, gap / n[2]])
        P, V = self.upper_polys[u], self.vvec[u]
        best = None
        for k in range(len(P)):
            a, b = P[k], P[(k + 1) % len(P)]
            d = b - a
            L2 = float(d @ d)
            t = 0.0 if L2 == 0 else min(1.0, max(0.0, float((p - a) @ d) / L2))
            dist = float(np.linalg.norm(a + t * d - p))
            if best is None or dist < best[0]:
                best = (dist, k, t)
        dist, k, t = best
        vb = (1 - t) * V[k] + t * V[(k + 1) % len(P)]
        x = min(1.0, dist / max(self.BLEND * abs(gap), 1e-12))
        w = (1 - x) ** 2 * (1 + 2 * x)
        return B, (1 - w) * gap * n + w * vb

    def top(self, p, low=None, up=None):
        u = up if up is not None else self.up_of(np.asarray(p, float)[:2])
        B, D = self.field(p, low, u)
        n = self.N[u]
        gap, den = float(n @ (self.X[self.solid["faces"][u][0]] - B)), float(n @ D)
        return B + (gap / den) * D if abs(den) > 1e-12 * max(np.linalg.norm(D), 1e-30) else B.copy()

    def preimage(self, P):
        """The plan position of the column that ends at the point P of the upper surface: a vertex by its vertex column, a
        point of a lower face too (knife) in place, else the fixed point of p -> p + (P - top(p))_xy on its upper face; kept as
        a target."""
        P = np.asarray(P, float)
        F = self.solid["faces"]
        hit = [v for v in self.vmap if np.linalg.norm(self.X[v] - P) <= self.tol]
        if hit:
            q = self.vmap[hit[0]].copy()
        elif any(_on_face(self.solid, l, P, self.tol) for l in self.low):
            q = P[:2].copy()
        else:
            us = [u for u in self.up if _on_face(self.solid, u, P, 10 * self.tol)]
            q = P[:2].copy()
            if us:
                u = us[0]
                for _ in range(100):
                    e = P - self.top(q, up=u)
                    q = q + e[:2]
                    if np.linalg.norm(e) <= 1e-9 * self.size:
                        break
                else:
                    raise ValueError(f"the column of {np.round(P, 3).tolist()} was not found (no fixed point)")
        self.points.append((q.copy(), P.copy()))
        return q

    def add_segment(self, a, b, A, B):
        if np.linalg.norm(np.asarray(b) - np.asarray(a)) > self.tol:
            self.segs.append((np.asarray(a, float), np.asarray(b, float), np.asarray(A, float), np.asarray(B, float)))

    def map_segment(self, A, B):
        """A segment of the upper surface (3-D ends) in plan: split where it crosses an edge of the upper faces (the columns
        turn there, the plan of the segment kinks), every piece by its ends (``preimage``), kept as targets.  Returns the plan
        pieces [(a, b)]."""
        A, B = np.asarray(A, float), np.asarray(B, float)
        a2, d2 = A[:2], B[:2] - A[:2]
        ts = {0.0, 1.0}
        F = self.solid["faces"]
        for u in self.up:
            P = self.X[F[u]][:, :2]
            for k in range(len(P)):
                b0, b1 = P[k], P[(k + 1) % len(P)]
                M = np.column_stack([d2, b0 - b1])
                if abs(np.linalg.det(M)) < 1e-12:
                    continue
                t, s_ = np.linalg.solve(M, b0 - a2)
                if 1e-9 < t < 1 - 1e-9 and -1e-9 <= s_ <= 1 + 1e-9:
                    ts.add(float(t))
        ts = sorted(ts)
        Ps = [A + t * (B - A) for t in ts]
        qs = [self.preimage(P) for P in Ps]
        out = []
        for k in range(len(Ps) - 1):
            if np.linalg.norm(Ps[k + 1] - Ps[k]) > self.tol:
                self.add_segment(qs[k], qs[k + 1], Ps[k], Ps[k + 1])
                out.append((qs[k], qs[k + 1]))
        return out

    def walls_at(self, P2):
        """{plan node: [wall normals]} for the nodes on the plan of a wall: their columns must stay in it."""
        out = {}
        P2 = np.asarray(P2, float)
        for w, (a, b) in self.wall_seg.items():
            d = b - a
            L2 = float(d @ d)
            if L2 == 0:
                continue
            s = np.clip((P2 - a) @ d / L2, 0.0, 1.0)
            for i in np.flatnonzero(np.linalg.norm(a + s[:, None] * d - P2, axis=1) <= self.tol):
                out.setdefault(int(i), []).append(self.N[w])
        return out

    def targets_for(self, P2):
        """{plan node: its 3-D top point} for the nodes on a target (an end or a segment of a mapped point set)."""
        out = {}
        P2 = np.asarray(P2, float)
        for q, P in self.points:
            for i in np.flatnonzero(np.linalg.norm(P2 - q, axis=1) <= self.tol):
                out.setdefault(int(i), P)
        for a, b, A, B in self.segs:
            d = b - a
            s = (P2 - a) @ d / (d @ d)
            on = (s > 0) & (s < 1) & (np.linalg.norm(a + s[:, None] * d - P2, axis=1) <= self.tol)
            for i in np.flatnonzero(on):
                out.setdefault(int(i), A + s[i] * (B - A))
        return out


def mesh_solid_swept(solid, l_e, n_layers=2, planes=(), hole_size=None, prescribed=None, tol=1e-3, check=True, caps=(), sweep="vertical",
                     tips="split", element="HEX20", counts=None):
    """Swept Hex20 or Hex27 mesh of one module solid; returns a dict with nodes, hexes, facet_quads, edge_segs, ties, walls,
    quality and the plan (see the module doc).

    ``caps``: solids standing on the upper faces of this one (the web of a module), meshed CONFORMING with it (user,
    20 Nov 2026: "the nodes should be consistent across the module ... like an hexa dominated mesh"): the plan edges of
    their floors enter the arrangement, so the module's quad mesh follows the footprint, and every covered plan column is
    continued above the module's top node up to the cap's top face, with its own number of layers (height / l_e).  The cap
    and the module share the nodes of the footprint; where a cap runs out to a knife edge (its floor meets its top) the
    columns have zero height and the hexahedra collapse to wedges.  out["caps"] holds, per cap, its hexes, facet_quads and
    edge_segs (node ids of this part).

    ``sweep``: "vertical" (the default) sweeps along z; "normal" (21 Nov 2026, behind the switch) runs the columns along the
    normal of the plate inside every face and turns them to the vertex columns at its edges (_ColumnMap).  When the column
    map of a solid is not valid (a mapped face turns over) or the normal sweep refuses an element, the solid is meshed with
    vertical columns and out["sweep"] says so.

    ``tips``: "split" (the default) or "wedge" (22 Nov 2026, behind the switch): a triangle cell whose sharpest corner is below
    TIP_DEG in its lower facet is meshed as a fan collapsed at that corner, so the elements at the tip are wedges (see TIPS).

    ``element``: "HEX20" (default, 20-node serendipity) or "HEX27" (27-node triquadratic Lagrange with true-quadratic
    cylindrical face-centre projection on bolt holes).

    ``counts``: None (default) chooses the interval counts by the integer program (assign_intervals); a recorded plan topology
    (plan_topology of a part meshed before, the parametric mesh of fesolver/param_mesh.py, user 28 Nov 2026: "do all points")
    gives them again: the plan arrangement is checked against the recorded one and the integer program is skipped
    (given_intervals; PlanChanged when the recorded topology does not fit)."""
    if sweep not in SWEEPS:
        raise ValueError(f"sweep {sweep!r}: one of {SWEEPS}")
    if tips not in TIPS:
        raise ValueError(f"tips {tips!r}: one of {TIPS}")
    element = str(element).upper()
    if element not in ("HEX20", "HEX27"):
        raise ValueError(f"element {element!r}: one of ('HEX20', 'HEX27')")
    if sweep == "normal":
        cmap = _ColumnMap(solid, tol)
        if not cmap.ok:
            out = mesh_solid_swept(solid, l_e, n_layers, planes, hole_size, prescribed, tol, check, caps, sweep="vertical", tips=tips, element=element,
                                   counts=counts)
            out["sweep"] = f"vertical (the normal sweep was not possible: {cmap.reason})"
            return out
        try:
            return _mesh_solid(solid, l_e, n_layers, planes, hole_size, prescribed, tol, check, caps, cmap, tips, element, counts)
        except PlanChanged:
            raise
        except ValueError as e:
            out = mesh_solid_swept(solid, l_e, n_layers, planes, hole_size, prescribed, tol, check, caps, sweep="vertical", tips=tips, element=element,
                                   counts=counts)
            out["sweep"] = f"vertical (the normal sweep failed: {e})"
            return out
    return _mesh_solid(solid, l_e, n_layers, planes, hole_size, prescribed, tol, check, caps, None, tips, element, counts)


def _sides_and_tips(solid, arr, cells, blocks, tips):
    """Per cell: the hole it holds, its sides (between its corners) and, for tips "wedge", its sharp corner (or None)."""
    for b in blocks:
        ci = max(range(len(cells)), key=lambda i: _poly_dist(arr.V[cells[i]["loop"]], b["cell_seed"]))
        cells[ci]["hole"] = b["k"]
        if b.get("tri") is not None:
            cells[ci]["hole_tri"] = True
    for c in cells:
        if c.get("hole") is None:
            cor = _corners(arr.V, c["loop"])
        elif c.get("hole_tri"):                                       # a hole_mesh "tri" cavity: every edge its own side
            cor = list(range(len(c["loop"])))
        else:
            cor = _corners_block(arr.V, c["loop"])
        c["sides"] = _sides(c["loop"], cor)
    for c in cells:
        c["tip"] = None
        # the triangle plan (plan_mesh "tri", user 29 Nov 2026: "the parametrized mesh should look like similar the tetmesh from gmesh"):
        # a cell of three vertices, its edges imported, is one wedge as it stands (mesh_cells), no rule, no node inside
        if solid.get("plan_tri") and c.get("hole") is None and len(c["loop"]) == 3:
            c["plain_tri"] = True
            continue
        if tips == "wedge" and c.get("hole") is None and len(c["sides"]) == 3:
            c["tip"] = _tip_corner(solid, arr.V, c)


def _side_from_tip(side, from_tip):
    """The vertex ids of a side (a list of directed edges), ordered from the tip: ``from_tip`` says whether the side
    already starts at the tip (side k) or ends there (side k - 1)."""
    verts = [side[0][0]]
    for a, b in side:
        verts.append(b)
    if not from_tip:
        verts.reverse()
    return verts


def _arc_lengths(solid, face, V, verts):
    """3-D points (on the plane of ``face``) of the vertices and their distance from the first one along the side."""
    points = []
    for v in verts:
        points.append(_lift_to_plane(solid, face, V[v]))
    lengths = [0.0]
    for i in range(1, len(points)):
        lengths.append(lengths[-1] + float(np.linalg.norm(points[i] - points[i - 1])))
    return points, lengths


def _point_at(points, lengths, d):
    """The plan point at distance d along the side (points, lengths from _arc_lengths)."""
    for i in range(1, len(points)):
        if d <= lengths[i]:
            t = (d - lengths[i - 1]) / (lengths[i] - lengths[i - 1])
            p = points[i - 1] + t * (points[i] - points[i - 1])
            return p[:2]
    return points[-1][:2]


def _tip_cuts(solid, V, cells, l_e):
    """Cut lines across the sharp triangles (tips "wedge"): a vertex on one side of the tip (where a crease strip or a line
    ends, WB1.0: 3.2 and 8.1 mm from the junction) is joined to the point at the same distance from the tip on the other
    side.  Without the cut the fan joins the vertex to the node of the other side's own vertex, a line almost along the
    sliver; with it the rows run straight across, the tip keeps one small wedge and the rest are four-sided cells.  A vertex
    with a partner within 0.1 l_e on the other side, or beyond the other side's end, gets no cut."""
    min_gap = 0.1 * l_e
    cuts = []
    for c in cells:
        if c.get("tip") is None:
            continue
        k = c["tip"]
        side_a = _side_from_tip(c["sides"][k], from_tip=True)         # tip -> corner k + 1
        side_b = _side_from_tip(c["sides"][k - 1], from_tip=False)    # tip -> corner k - 1
        pts_a, len_a = _arc_lengths(solid, c["low"], V, side_a)
        pts_b, len_b = _arc_lengths(solid, c["low"], V, side_b)
        for verts, lens, other_pts, other_lens in ((side_a, len_a, pts_b, len_b), (side_b, len_b, pts_a, len_a)):
            for i in range(1, len(verts) - 1):                        # the vertices between the tip and the far corner
                d = lens[i]
                if d > other_lens[-1] - min_gap:                     # the other side ends before: no partner
                    continue
                has_partner = False
                for d_other in other_lens[1:-1]:
                    if abs(d_other - d) < min_gap:
                        has_partner = True
                if has_partner:
                    continue
                cuts.append((V[verts[i]].copy(), _point_at(other_pts, other_lens, d)))
    return cuts


def _closest_on_side(V, verts, p):
    """The closest point to the plan point p on the polyline through the vertices ``verts``, and its distance."""
    best_point = None
    best_dist = np.inf
    for i in range(len(verts) - 1):
        a = V[verts[i]]
        b = V[verts[i + 1]]
        ab = b - a
        t = ((p - a) @ ab) / (ab @ ab)
        t = min(1.0, max(0.0, t))
        q = a + t * ab
        dist = float(np.linalg.norm(p - q))
        if dist < best_dist:
            best_dist = dist
            best_point = q
    return best_point, best_dist


def _strip_cuts(V, cells, l_e):
    """Cut lines across thin four-sided cells (tips "wedge"): a vertex on one side of a strip narrower than l_e is joined to
    its closest point on the opposite side.  Without the cut the transfinite patch pairs it with an evenly spaced node of
    the opposite side (WB1.0: the 2.7 mm strip of the ridge crease, a vertex 3 mm from the junction paired with a node
    20-40 mm away, so the cross line ran along the strip, scaled Jacobian 0.08-0.16).  No cut when the opposite side has
    a vertex within 0.1 l_e of that point."""
    min_gap = 0.1 * l_e
    cuts = []
    for c in cells:
        if c.get("hole") is not None or c.get("tip") is not None or len(c["sides"]) != 4:
            continue
        sides = []
        for side in c["sides"]:
            sides.append(_side_from_tip(side, from_tip=True))      # the vertex ids along the side, in loop order
        for i in range(4):
            opposite = sides[(i + 2) % 4]
            for v in sides[i][1:-1]:                                # the vertices inside side i (not its corners)
                p = V[v]
                q, width = _closest_on_side(V, opposite, p)
                if width >= l_e:                                    # a wide cell: its patch spreads the offset over many rows
                    continue
                has_partner = False
                for w in opposite:
                    if np.linalg.norm(V[w] - q) < min_gap:
                        has_partner = True
                if has_partner:
                    continue
                cuts.append((p.copy(), q))
    return cuts


class _Kept:
    """The cuts of a slave of the matched joint (fesolver/joint_matched.py, 28 Nov 2026): its plan cells on a contact region are
    the master's quads, so a cut (reflex, tip, strip) inside a region is dropped, and a cut that ends on the boundary of a region
    ends at the nearest imported vertex instead, so no new vertex splits an imported edge."""

    def __init__(self, solid, tol):
        from shapely.geometry import Polygon
        self.polys = [Polygon(np.asarray(P, float)[:, :2]).buffer(0) for P in solid["joint_keep"]]
        self.inner = [P.buffer(-float(tol)) for P in self.polys]
        V = [np.asarray(p, float)[:2] for ab in solid.get("joint_segs") or () for p in ab]
        self.V = np.array(V) if V else np.zeros((0, 2))
        self.tol = float(tol)

    def __call__(self, cuts):
        from shapely.geometry import LineString, Point
        out = []
        for a, b in cuts:
            a, b = np.asarray(a, float), np.asarray(b, float)
            seg = LineString([a, b]) if np.linalg.norm(a - b) > self.tol else Point(*a)
            if any(P.intersects(seg) for P in self.inner):              # inside a region or across it
                continue
            ends = []
            for p in (a, b):
                if len(self.V) and any(P.exterior.distance(Point(*p)) < self.tol for P in self.polys):
                    p = self.V[int(np.argmin(np.linalg.norm(self.V - p, axis=1)))].copy()
                ends.append(p)
            if np.linalg.norm(ends[0] - ends[1]) > self.tol:
                out.append((ends[0], ends[1]))
        return out

    def fix_cells(self, arr, cells):
        """An imported cell is one quad of the master: its four vertices are its corners (the corner test by angle would merge
        two sides where the master's quad has an angle near 180 deg), a three-vertex cell is a quad of the master collapsed at
        a tip (a wedge), the tip at its sharpest corner."""
        from shapely.geometry import Point
        for c in cells:
            if c.get("hole") is not None:
                continue
            P = arr.V[c["loop"]]
            if not any(pg.contains(Point(*_inner_point(P))) for pg in self.polys):
                continue
            k = len(c["loop"])
            if k == 4:
                c["sides"], c["tip"] = _sides(c["loop"], [0, 1, 2, 3]), None
            elif k == 3:
                ang = []
                for i in range(3):
                    a, b = P[(i + 1) % 3] - P[i], P[i - 1] - P[i]
                    ang.append(math.acos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1.0, 1.0)))
                c["sides"], c["tip"] = _sides(c["loop"], [0, 1, 2]), int(np.argmin(ang))


def _band_frame(solid):
    """(own, cur) maps between the plan of the body as meshed and its module's own frame (mid-span y = 0, symmetry plane x = 0):
    p_cur = R p_own + t, ``solid["mid_band"]`` = dict(rows, R, t)."""
    mb = solid["mid_band"]
    R = np.asarray(mb.get("R", np.eye(2)), float)
    t = np.asarray(mb.get("t", np.zeros(2)), float)
    own = lambda P: (np.asarray(P, float)[..., :2] - t) @ R              # noqa: E731  (R orthogonal)
    cur = lambda P: np.asarray(P, float) @ R.T + t                        # noqa: E731
    return own, cur


def _band_plan(solid, own):
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    X = np.asarray(solid["X"], float)
    return unary_union([Polygon(own(X[solid["faces"][fi]])).buffer(0) for fi in _classify(solid)[0]]).buffer(0)


def _band_clip(plan, cur, a, b, tol):
    from shapely.geometry import LineString
    part = LineString([a, b]).intersection(plan)
    geoms = [part] if part.geom_type == "LineString" else [q for q in getattr(part, "geoms", []) if q.geom_type == "LineString"]
    return [(cur(np.asarray(q.coords[0])), cur(np.asarray(q.coords[-1]))) for q in geoms if q.length > tol]


def _band_lines(solid, l_e, tol):
    """The rows of the mid-span band (user, 29 Nov 2026: "the tailored mesh should be symmetric and a bit more structured in the
    middle", answered "square to mid-span" and "band of l_e rows"): in the module's own frame the lines y = +-j l_e, j = 1..rows,
    across the plan.  A body whose plan does not reach y = 0 of its own frame gets none."""
    own, cur = _band_frame(solid)
    plan = _band_plan(solid, own)
    x0, y0, x1, y1 = plan.bounds
    if not (y0 - tol <= 0.0 <= y1 + tol):
        return []
    g = 0.3 * float(l_e)
    segs = []
    for j in range(1, int(solid["mid_band"]["rows"]) + 1):
        for y in (j * float(l_e), -j * float(l_e)):
            if y0 + g < y < y1 - g:
                segs += _band_clip(plan, cur, (x0 - 1.0, y), (x1 + 1.0, y), tol)
    return segs


def _band_columns(solid, arr, counts, l_e, tol):
    """The columns of the mid-span band, second pass: every node that the interval assignment put on the outer row line
    y = +-rows l_e is joined to the mid-span plane by a line x = const, so the band takes over the counts that the plan above it
    needs (no count changes across the band) and its columns meet the mid-span plane at a right angle.  A column that comes within
    0.3 l_e of an edge of the arrangement other than a line y = const (a crease, a slit, the boundary) is left out, so no cell
    thinner than 0.3 l_e appears; the cell next to a crease stays a trapezoid."""
    from shapely.geometry import LineString
    own, cur = _band_frame(solid)
    plan = _band_plan(solid, own)
    x0, y0, x1, y1 = plan.bounds
    if not (y0 - tol <= 0.0 <= y1 + tol):
        return []
    Y = int(solid["mid_band"]["rows"]) * float(l_e)
    g = 0.3 * float(l_e)
    E = [(own(arr.V[a]), own(arr.V[b])) for a, b in arr.edges]
    E_slant = [LineString([a, b]) for a, b in E if abs(b[1] - a[1]) > tol]
    xs = []
    for (a, b), n in zip(E, [counts[(min(i, j), max(i, j))] for i, j in arr.edges]):
        for yb in (Y, -Y):
            if abs(a[1] - yb) < tol and abs(b[1] - yb) < tol:          # an edge of the outer row line: its nodes
                for k in range(0, n + 1):
                    xs.append((a[0] + (k / n) * (b[0] - a[0]), yb))
    segs, seen = [], []
    for x, yb in sorted(xs):
        if any(abs(x - xo) < tol and yo == yb for xo, yo in seen):
            continue
        seen.append((x, yb))
        if not (x0 + g <= x <= x1 - g):
            continue
        y_lo, y_hi = (0.0, yb) if yb > 0 else (yb, 0.0)
        cut = LineString([(x, y_lo), (x, y_hi)])
        if any(cut.distance(e) < g for e in E_slant):
            continue
        segs += _band_clip(plan, cur, (x, y_lo), (x, y_hi), tol)
    return segs


def _mesh_solid(solid, l_e, n_layers, planes, hole_size, prescribed, tol, check, caps, cmap, tips="split", element="HEX20", given=None):
    """mesh_solid_swept with the columns of ``cmap`` (sweep "normal") or vertical ones (cmap None)."""
    up_polys = cmap.upper_polys if cmap is not None else None
    arr0, cells0 = plan_arrangement(solid, tol, upper_polys=up_polys)
    blocks, segs = _hole_blocks(solid, arr0, cells0, hole_size) if solid.get("holes") else ([], [])
    if solid.get("cuts"):                                             # the lines on facets: plan edges, so element edges and nodes lie on them
        if solid.get("holes"):
            raise ValueError(f"module {solid['index']}: lines on facets and bolt holes in one module are not supported on the swept Hex20 mesh")
        up_f = set(_classify(solid)[1])
        for a, b, fi in _line_segments(solid, tol, with_facet=True):
            if cmap is not None and fi in up_f:                       # a line on an upper facet: sent down along the columns
                A, B = (np.array([q[0], q[1], float(_plane_z(solid, fi, q))]) for q in (a, b))
                segs = list(segs) + cmap.map_segment(A, B)
                continue
            segs = list(segs) + [(a, b)]
    for cap in caps:                                                  # the footprint of a cap: plan edges of the module mesh
        if cmap is None:
            segs = list(segs) + _segments_of(cap, _classify(cap)[0])
            continue
        Xc = np.asarray(cap["X"], float)
        for fi in _classify(cap)[0]:
            f = cap["faces"][fi]
            for k in range(len(f)):
                A, B = Xc[f[k]], Xc[f[(k + 1) % len(f)]]
                if np.linalg.norm(A - B) > 0:
                    segs = list(segs) + cmap.map_segment(A, B)
    if solid.get("joint_segs"):                                       # the matched joint (fesolver/joint_matched.py): its plan lines
        segs = list(segs) + [(np.asarray(a, float)[:2], np.asarray(b, float)[:2]) for a, b in solid["joint_segs"]]
    if solid.get("mid_band"):                                         # the mid-span band (29 Nov 2026, _band_segments)
        if cmap is not None:
            raise ValueError("mid_band: only with the vertical sweep")
        segs = list(segs) + _band_lines(solid, l_e, tol)
    keep = _Kept(solid, tol) if solid.get("joint_keep") else None     # a slave of the matched joint: no cut inside the imported quads
    def plan_of(segs, given_):
        arr, cells = plan_arrangement(solid, tol, extra=segs, upper_polys=up_polys) if segs else (arr0, cells0)
        for _ in range(4):                                                # non-convex cells: cut at the reflex corners
            cuts = _reflex_cuts(arr, cells, tol, shorter=bool(caps))
            if keep is not None:
                cuts = keep(cuts)
            if not cuts:
                break
            segs = list(segs) + cuts
            arr, cells = plan_arrangement(solid, tol, extra=segs, upper_polys=up_polys)
        _sides_and_tips(solid, arr, cells, blocks, tips)
        if tips == "wedge":                                               # cut the sharp triangles and the thin strips across at their vertices
            for _ in range(4):                                            # a cut ends on a new vertex, which may need a cut in the next cell
                cuts = _tip_cuts(solid, arr.V, cells, l_e) + _strip_cuts(arr.V, cells, l_e)
                if keep is not None:
                    cuts = keep(cuts)
                if not cuts:
                    break
                segs = list(segs) + cuts
                arr, cells = plan_arrangement(solid, tol, extra=segs, upper_polys=up_polys)
                _sides_and_tips(solid, arr, cells, blocks, tips)
        if keep is not None:
            keep.fix_cells(arr, cells)
        if given_ is None:
            counts = assign_intervals(arr, cells, l_e, blocks, prescribed)
        else:                                                             # the recorded counts (param_mesh, user 28 Nov 2026: "do all points")
            try:
                counts = given_intervals(arr, cells, given_, blocks, prescribed)
            except PlanChanged as e:
                raise PlanChanged(f"module {solid['index']}: {e}", e.reason) from e
        return arr, cells, counts, segs

    arr, cells, counts, segs = plan_of(segs, None if solid.get("mid_band") else given)
    if solid.get("mid_band"):                                         # second pass: the columns of the band from the counts (_band_columns)
        segs = list(segs) + _band_columns(solid, arr, counts, l_e, tol)
        arr, cells, counts, segs = plan_of(segs, given)
    plan, special, walls = mesh_cells(arr, cells, counts, blocks, solid)
    P2 = np.array(plan.P)
    lev = layer_levels(n_layers, planes)
    L = len(lev) - 1
    size = float(np.linalg.norm(np.ptp(np.asarray(solid["X"], float), axis=0)))
    zero_tol = 1e-9 * size

    # columns: one per (plan node, interval); cells with the same interval at a node share it
    tgt = cmap.targets_for(P2) if cmap is not None else {}
    in_wall = cmap.walls_at(P2) if cmap is not None else {}
    cols_B, cols_T, col_of = [], [], {}
    seen = {}
    ez = np.array([0.0, 0.0, 1.0])
    X = np.asarray(solid["X"], float)
    for ci, c in enumerate(cells):
        nl, nu = np.asarray(solid["normals"][c["low"]], float), np.asarray(solid["normals"][c["up"]], float)
        xl, xu = X[solid["faces"][c["low"]][0]], X[solid["faces"][c["up"]][0]]
        for p in {i for q in c["quads"] for i in q}:
            if p in special:
                B, d = special[p]
            else:
                B = np.array([P2[p, 0], P2[p, 1], xl[2] - (nl[0] * (P2[p, 0] - xl[0]) + nl[1] * (P2[p, 1] - xl[1])) / nl[2]])
                d = ez
                if cmap is not None:                                  # the column of the node: on a target, else the field
                    d = tgt[p] - B if p in tgt else cmap.field(P2[p], c["low"], c["up"])[1]
                    if p in in_wall and p not in tgt:                 # a node on a wall: its column stays in the wall(s)
                        Nw = np.array(in_wall[p])
                        d = d - Nw.T @ np.linalg.lstsq(Nw.T, d, rcond=None)[0] if len(Nw) > 1 else d - (d @ Nw[0]) * Nw[0]
            gap, den = (xu - B) @ nu, nu @ d
            if abs(den) <= 1e-12 * max(np.linalg.norm(d), 1e-30):
                if abs(gap) > tol:                                    # a vector along the upper face that misses it: vertical
                    d, den = ez, nu @ ez
                    T = B + gap / den * d
                else:
                    T = B.copy()                                      # a knife point: no height
            else:
                T = B + gap / den * d
            for k in seen.get(p, []):
                if np.linalg.norm(cols_B[k] - B) < tol and np.linalg.norm(cols_T[k] - T) < tol:
                    col_of[(ci, p)] = k
                    break
            else:
                cols_B.append(B)
                cols_T.append(T)
                seen.setdefault(p, []).append(len(cols_B) - 1)
                col_of[(ci, p)] = len(cols_B) - 1
    cols_B, cols_T = np.array(cols_B), np.array(cols_T)
    flat = np.linalg.norm(cols_T - cols_B, axis=1) < max(zero_tol, 5 * tol)        # knife edge: zero height (to the geometry's tolerance)
    mid_bt = 0.5 * (cols_B[flat] + cols_T[flat])
    cols_B[flat], cols_T[flat] = mid_bt, mid_bt
    if (cols_T[:, 2] < cols_B[:, 2] - tol).any():
        raise ValueError(f"module {solid['index']}: a column runs downward (top below bottom)")

    # 3-D nodes: corners (col, 2k), vertical mids (col, 2k + 1); a knife column is one node
    nodes, vid = [], {}
    for k in range(len(cols_B)):
        if flat[k]:
            vid[(k, 0)] = len(nodes)
            nodes.append(cols_B[k])
            for j in range(1, 2 * L + 1):
                vid[(k, j)] = vid[(k, 0)]
            continue
        for j in range(2 * L + 1):
            z = lev[j // 2] if j % 2 == 0 else 0.5 * (lev[j // 2] + lev[j // 2 + 1])
            vid[(k, j)] = len(nodes)
            nodes.append(cols_B[k] + z * (cols_T[k] - cols_B[k]))
    mids = {}

    def mid(ka, kb, j):
        if ka == kb:                                                  # a collapsed edge (the tip of a wedge): its mid node is the node itself
            return vid[(ka, j)]
        key = (min(ka, kb), max(ka, kb), 0 if (flat[ka] and flat[kb]) else j)
        if key not in mids:
            mids[key] = len(nodes)
            nodes.append(0.5 * (nodes[vid[(ka, j)]] + nodes[vid[(kb, j)]]))
        return mids[key]

    hexes, hex_cell, hex_layer, hex_quad = [], [], [], []
    for ci, c in enumerate(cells):
        for q in c["quads"]:
            K = [col_of[(ci, p)] for p in q]
            for l in range(L):
                j0, j1, jm = 2 * l, 2 * l + 2, 2 * l + 1
                e = [vid[(k, j0)] for k in K] + [vid[(k, j1)] for k in K]
                e += [mid(K[i], K[(i + 1) % 4], j0) for i in range(4)]
                e += [mid(K[i], K[(i + 1) % 4], j1) for i in range(4)]
                e += [vid[(k, jm)] for k in K]
                hexes.append(e)
                hex_cell.append(ci)
                hex_layer.append(l)
                hex_quad.append(q)
    cap_parts = [_stack_cap(cap, cells, arr, col_of, cols_T, vid, mid, nodes, L, l_e, tol, zero_tol, special) for cap in caps]
    nodes, hexes = np.array(nodes), np.array(hexes)
    hole_cell = {c.get("hole"): ci for ci, c in enumerate(cells) if c.get("hole") is not None}
    for b in blocks:                                                  # mid-edge nodes along the circles: on the cylinder (quadratic wall)
        ci = hole_cell[b["k"]]
        for ids, rho in b.get("circles", []):
            ring_cols = {col_of[(ci, p)] for p in ids}
            for (ka, kb, j), m_ in mids.items():
                if ka in ring_cols and kb in ring_cols:
                    v = nodes[m_] - b["cb"]
                    ax = (v @ b["u"]) * b["u"]
                    rad = v - ax
                    nodes[m_] = b["cb"] + ax + rho * rad / np.linalg.norm(rad)
    out = dict(sweep="normal" if cmap is not None else "vertical", nodes=nodes, hexes=hexes, hex_cell=np.array(hex_cell), hex_layer=np.array(hex_layer), levels=lev,
               arrangement=arr, cells=cells, counts=counts, plan=P2, blocks=blocks, walls=walls, solid=solid,
               n_collapsed=int(sum(len(set(h[:8])) < 8 for h in hexes)))
    cap_hexes = np.vstack([np.asarray(c["hexes"]) for c in cap_parts]) if cap_parts else None
    _boundary(out, np.array(hex_quad), L, tol, extra_hexes=cap_hexes)
    out["edge_segs"] = _edge_segs(out, tol)
    if solid.get("cuts"):
        out["edge_segs"].update(_line_segs(out, tol))
    out["quality"] = quality(nodes, hexes)
    if check and out["quality"]["refused"]:
        raise ValueError(f"module {solid['index']}: {out['quality']['refused']} elements with min scaled Jacobian <= 0")
    for c in cap_parts:
        c["hexes"] = np.asarray(c["hexes"])
        c["facet_quads"] = _cap_boundary(nodes, c["hexes"], hexes, c["solid"], tol)
        c["edge_segs"] = _edge_segs(dict(nodes=nodes, solid=c["solid"], facet_quads=c["facet_quads"]), tol)
        c["quality"] = quality(nodes, c["hexes"])
        c["n_collapsed"] = int(sum(len(set(h[:8])) < 8 for h in c["hexes"]))
        if check and c["quality"]["refused"]:
            raise ValueError(f"web {c['solid']['index']}: {c['quality']['refused']} elements with min scaled Jacobian <= 0")
    out["caps"] = cap_parts
    if element == "HEX27":
        _upgrade_part_hex27(out, blocks, hole_cell, col_of, vid, L, check=check)
    return out


def _upgrade_part_hex27(out, blocks, hole_cell, col_of, vid, L, check=True):
    """Upgrade a swept Hex20 part (module + conforming caps + facet_quads + ties) in place to 27-node Lagrange Hex27
    (VTK 29), projecting cylindrical bolt-hole face-centre nodes onto the exact cylinder radius for true quadratic walls."""
    from .hex20 import FACES as F20
    # VTK 29 face-centre order: 20:-x (F5), 21:+x (F3), 22:-y (F2), 23:+y (F4), 24:-z (F0), 25:+z (F1)
    _VTK29_FACE_ORDER = (5, 3, 2, 4, 0, 1)
    nodes_list = list(out["nodes"])
    # precompute cylinder node sets for true-quadratic radial projection of bolt-hole wall face centres
    cyl_specs = []
    for b in blocks:
        ci = hole_cell[b["k"]]
        for ids, rho in b.get("circles", []):
            ring_cols = {col_of[(ci, p)] for p in ids}
            ring_nodes = {vid[(k, j)] for k in ring_cols for j in range(2 * L + 1)}
            cyl_specs.append((ring_nodes, b["cb"], b["u"], rho))

    fc_map = {}

    def face_centre(h, f_idx):
        F = F20[f_idx]
        c4 = [int(h[F[i]]) for i in range(4)]
        key = tuple(sorted(c4))
        if key not in fc_map:
            # Quad8 evaluated at (0, 0): 0.5 * sum(mids) - 0.25 * sum(corners)
            p = (0.5 * sum(nodes_list[int(h[F[4 + i]])] for i in range(4))
                 - 0.25 * sum(nodes_list[c] for c in c4))
            # if all 4 corners lie on a bolt-hole cylinder ring, project onto the exact cylinder radius
            for ring_nodes, cb, u, rho in cyl_specs:
                if all(c in ring_nodes for c in c4):
                    v = p - cb
                    ax = (v @ u) * u
                    rad = v - ax
                    nr = float(np.linalg.norm(rad))
                    if nr > 1e-12:
                        p = cb + ax + rho * rad / nr
                    break
            fc_map[key] = len(nodes_list)
            nodes_list.append(p)
        return fc_map[key]

    def upgrade_hex_array(H20):
        H27 = np.empty((len(H20), 27), dtype=int)
        H27[:, :20] = H20
        for t, h in enumerate(H20):
            for slot, f_idx in enumerate(_VTK29_FACE_ORDER):
                H27[t, 20 + slot] = face_centre(h, f_idx)
            # Hex20 evaluated at (0, 0, 0): 0.25 * sum(mids) - 0.25 * sum(corners)
            p_bc = (0.25 * sum(nodes_list[int(h[i])] for i in range(8, 20))
                    - 0.25 * sum(nodes_list[int(h[i])] for i in range(8)))
            H27[t, 26] = len(nodes_list)
            nodes_list.append(p_bc)
        return H27

    def upgrade_quads(Q8):
        Q9 = np.empty((len(Q8), 9), dtype=int)
        Q9[:, :8] = Q8
        for i, q in enumerate(Q8):
            Q9[i, 8] = fc_map[tuple(sorted(int(v) for v in q[:4]))]
        return Q9

    out["hexes"] = upgrade_hex_array(out["hexes"])
    cap_ranges = []
    for c in out.get("caps", ()):
        n0 = len(nodes_list)
        c["hexes"] = upgrade_hex_array(c["hexes"])
        cap_ranges.append((c, n0, len(nodes_list)))
    nodes = np.asarray(nodes_list, dtype=float)
    out["nodes"] = nodes
    out["element"] = "HEX27"
    out["facet_quads"] = {f: upgrade_quads(q) for f, q in out["facet_quads"].items()}
    for t in out.get("ties", ()):
        t["master_faces"] = upgrade_quads(t["master_faces"])
        t["slave_faces"] = upgrade_quads(t["slave_faces"])
        t["slave"] = np.setdiff1d(np.unique(t["slave_faces"]), np.unique(t["master_faces"]))
    out["quality"] = quality(nodes, out["hexes"])
    if check and out["quality"]["refused"]:
        raise ValueError(f"module {out['solid']['index']} (Hex27): {out['quality']['refused']} elements with min scaled Jacobian <= 0")
    for c, n0, n1 in cap_ranges:
        c["facet_quads"] = {f: upgrade_quads(q) for f, q in c["facet_quads"].items()}
        c["quality"] = quality(nodes, c["hexes"])
        c["extra_node_range"] = (n0, n1)
        if check and c["quality"]["refused"]:
            raise ValueError(f"web {c['solid']['index']} (Hex27): {c['quality']['refused']} elements with min scaled Jacobian <= 0")


def _stack_cap(cap, cells, arr, col_of, cols_T, vid, mid, nodes, L, l_e, tol, zero_tol, special):
    """The hexahedra of a cap (a web standing on the module's upper faces) on the module's plan mesh: every plan cell under
    the cap's floor gets a column from the module's top node (shared) to the cap's top face, n_w = round(max height / l_e)
    layers; a column of zero height (the cap's knife edge) is one node, so its hexahedra collapse to wedges, and a quad
    whose four columns are all of zero height has no element.  Appends the new nodes to ``nodes``."""
    lo_f, up_f, _ = _classify(cap)
    Xc = np.asarray(cap["X"], float)
    poly_lo = {fi: Xc[cap["faces"][fi]][:, :2] for fi in lo_f}
    poly_up = {fi: Xc[cap["faces"][fi]][:, :2] for fi in up_f}
    covered = []
    for ci, c in enumerate(cells):
        q = _inner_point(np.array([cols_T[col_of[(ci, p)]][:2] for p in c["loop"]]))   # the plan of the cell's top (oblique columns)
        fl = max(lo_f, key=lambda fi: _poly_dist(poly_lo[fi], q))
        if _poly_dist(poly_lo[fl], q) <= 0:
            continue
        if c.get("hole") is not None:
            raise ValueError(f"web {cap['index']}: it stands on a bolt hole block, not supported on the swept Hex20 mesh")
        fu = max(up_f, key=lambda fi: _poly_dist(poly_up[fi], q))
        if _poly_dist(poly_up[fu], q) < -tol:
            raise ValueError(f"web {cap['index']}: a plan cell near {np.round(q, 2).tolist()} lies under no top face of the web")
        covered.append((ci, fl, fu))
    if not covered:
        raise ValueError(f"web {cap['index']}: it stands on no plan cell of its module")
    top = {}                                                          # module column -> the top point of the cap column
    for ci, fl, fu in covered:
        for p in {i for q in cells[ci]["quads"] for i in q}:
            k = col_of[(ci, p)]
            if k in top:
                continue
            if p in special:
                raise ValueError(f"web {cap['index']}: a column of a bolt hole block under the web")
            B = cols_T[k]
            z_floor = float(_plane_z(cap, fl, B[:2]))
            if abs(z_floor - B[2]) > 10 * tol:
                raise ValueError(f"web {cap['index']}: its floor is {z_floor - B[2]:.3g} mm off the module's upper face at "
                                 f"{np.round(B, 2).tolist()}; it must stand on it to be meshed conforming")
            top[k] = np.array([B[0], B[1], max(float(_plane_z(cap, fu, B[:2])), B[2])])
    h = {k: float(T[2] - cols_T[k][2]) for k, T in top.items()}
    flat = {k: v < max(zero_tol, 5 * tol) for k, v in h.items()}
    n_w = max(1, int(round(max(h.values()) / l_e)))
    start = len(nodes)
    wvid = {}
    for k, T in top.items():
        B = cols_T[k]
        for j in range(2 * n_w + 1):
            if j == 0 or flat[k]:
                wvid[(k, j)] = vid[(k, 2 * L)]
            else:
                wvid[(k, j)] = len(nodes)
                nodes.append(B + (j / (2 * n_w)) * (T - B))
    wm = {}

    def wmid(ka, kb, j):
        if ka == kb:                                                  # a collapsed edge (the tip of a wedge)
            return wvid[(ka, j)]
        if j == 0 or (flat[ka] and flat[kb]):
            return mid(ka, kb, 2 * L)
        key = (min(ka, kb), max(ka, kb), j)
        if key not in wm:
            wm[key] = len(nodes)
            nodes.append(0.5 * (nodes[wvid[(ka, j)]] + nodes[wvid[(kb, j)]]))
        return wm[key]
    hexes, hex_cell, n_skip = [], [], 0
    for ci, fl, fu in covered:
        for q in cells[ci]["quads"]:
            K = [col_of[(ci, p)] for p in q]
            if all(flat[k] for k in K):
                n_skip += 1
                continue
            for l in range(n_w):
                j0, j1, jm = 2 * l, 2 * l + 2, 2 * l + 1
                e = [wvid[(k, j0)] for k in K] + [wvid[(k, j1)] for k in K]
                e += [wmid(K[i], K[(i + 1) % 4], j0) for i in range(4)]
                e += [wmid(K[i], K[(i + 1) % 4], j1) for i in range(4)]
                e += [wvid[(k, jm)] for k in K]
                hexes.append(e)
                hex_cell.append(ci)
    return dict(solid=cap, hexes=hexes, hex_cell=np.array(hex_cell), n_layers=n_w, node_start=start, node_end=len(nodes),
                n_cells=len(covered), n_flat_columns=int(sum(flat.values())), n_flat_quads=n_skip)


def _cap_boundary(nodes, cap_hexes, module_hexes, cap, tol):
    """Boundary quad8 faces of a cap's hexahedra (faces shared with the module are inside), each tagged by the face of the cap
    (plane and polygon) that holds its centre; a face of zero area (the knife edge) is dropped."""
    from .hex20 import FACES, quad8_areas
    from collections import defaultdict
    cnt = defaultdict(list)
    for t, h in enumerate(cap_hexes):
        for f, F in enumerate(FACES):
            key = frozenset(h[F[:4]].tolist())
            if len(key) >= 3:
                cnt[key].append((t, f))
    for h in module_hexes:
        for F in FACES:
            key = frozenset(h[F[:4]].tolist())
            if key in cnt:
                cnt[key].append((-1, 0))
    single = [v[0] for v in cnt.values() if len(v) == 1]
    Q = np.array([cap_hexes[t][FACES[f]] for t, f in single])
    A = quad8_areas(nodes, Q)
    Q = Q[A > 1e-9 * max(A.max(), 1.0)]
    cen = nodes[Q[:, :4]].mean(axis=1)
    X = np.asarray(cap["X"], float)
    tags = np.full(len(Q), -1)
    for i, x in enumerate(cen):
        bd = 10 * tol
        for fi in range(len(cap["faces"])):
            nrm = np.asarray(cap["normals"][fi], float)
            c0 = X[cap["faces"][fi][0]]
            dist = abs((x - c0) @ nrm)
            if dist > bd:
                continue
            e1, e2 = _facet_frame(nrm)
            P = np.array([[(p - c0) @ e1, (p - c0) @ e2] for p in X[cap["faces"][fi]]])
            if _point_in_poly(P, np.array([(x - c0) @ e1, (x - c0) @ e2]), tol):
                tags[i], bd = fi, dist
    if (tags < 0).any():
        bad = np.flatnonzero(tags < 0)
        raise ValueError(f"web {cap['index']}: {len(bad)} boundary faces lie on no face of the web, e.g. at "
                         f"{np.round(cen[bad[0]], 2).tolist()}")
    return {int(f): Q[tags == f] for f in np.unique(tags)}


def _line_segments(solid, tol, with_facet=False):
    """Plan segments of the lines on facets (``solid["cuts"]``: {facet, p0, p1}, from geometry.apply_lines): the plan of the
    line, extended along itself to the boundary of its facet's plan polygon (a chord, so that no edge of the arrangement ends
    inside a cell), split at the two ends of the line, which become plan vertices and so nodes of the mesh.  A line on a wall
    (a vertical facet) has no plan and is refused."""
    from shapely.geometry import LineString, Point, Polygon
    X = np.asarray(solid["X"], float)
    out = []
    for c in solid["cuts"]:
        fi = int(c["facet"])
        if abs(float(solid["normals"][fi][2])) <= WALL_NZ:
            raise ValueError(f"module {solid['index']}: the line on facet {fi} lies on a vertical facet, which the swept Hex20 mesh "
                             "cannot follow (its element edges run vertically there); use Gmsh TET10")
        a, b = np.asarray(c["p0"], float)[:2], np.asarray(c["p1"], float)[:2]
        d = b - a
        L = float(np.linalg.norm(d))
        if L <= tol:
            continue
        poly = Polygon(X[solid["faces"][fi]][:, :2]).buffer(0)
        far = 4.0 * (L + poly.length)
        u = d / L
        ext = LineString([a - far * u, b + far * u]).intersection(poly)
        geoms = [ext] if ext.geom_type == "LineString" else [g for g in getattr(ext, "geoms", []) if g.geom_type == "LineString"]
        mid = Point(*(0.5 * (a + b)))
        g = min(geoms, key=lambda q: q.distance(mid)) if geoms else None
        if g is None or g.distance(mid) > 10 * tol:
            raise ValueError(f"module {solid['index']}: the line {np.round(c['p0'], 3).tolist()} - {np.round(c['p1'], 3).tolist()} "
                             f"does not lie on facet {fi}")
        P = np.asarray(g.coords, float)
        c0, c1 = (P[0], P[-1]) if (P[-1] - P[0]) @ u > 0 else (P[-1], P[0])
        pts = [c0] + [q for q in (a, b) if np.linalg.norm(q - c0) > tol and np.linalg.norm(q - c1) > tol] + [c1]
        out += [(pts[k].copy(), pts[k + 1].copy()) + ((fi,) if with_facet else ()) for k in range(len(pts) - 1)]
    return out


def _line_segs(out, tol):
    """LINE3 segments (end, end, middle) of the boundary quads of every line's facet that lie on the line: {("line", k): (n, 3)}."""
    nodes, solid = out["nodes"], out["solid"]
    res = {}
    for k, c in enumerate(solid.get("cuts") or []):
        Q = out["facet_quads"].get(int(c["facet"]))
        if Q is None:
            continue
        segs = np.vstack([Q[:, [0, 1, 4]], Q[:, [1, 2, 5]], Q[:, [2, 3, 6]], Q[:, [3, 0, 7]]])
        segs = segs[np.unique(np.sort(segs[:, :2], axis=1), axis=0, return_index=True)[1]]
        p0, p1 = np.asarray(c["p0"], float), np.asarray(c["p1"], float)
        Ln = float(np.linalg.norm(p1 - p0))
        u = (p1 - p0) / Ln
        ok = np.ones(len(segs), dtype=bool)
        for j in range(3):
            P = nodes[segs[:, j]]
            t = (P - p0) @ u
            ok &= (np.linalg.norm(P - p0 - t[:, None] * u, axis=1) < 10 * tol) & (t > -10 * tol) & (t < Ln + 10 * tol)
        if not ok.any():
            raise ValueError(f"module {solid['index']}: no element edge of facet {c['facet']} lies on the line "
                             f"{np.round(p0, 3).tolist()} - {np.round(p1, 3).tolist()}")
        res[("line", k)] = segs[ok]
    return res


def _reflex_cuts(arr, cells, tol, deg=1.0, shorter=False):
    """Segments that split the non-convex cells: from every reflex vertex the edge entering it is extended to the
    first crossing with the cell boundary (snapped to a cell vertex nearby), so both parts are convex there.
    ``shorter`` (meshes with a conforming web, 20 Nov 2026): both edges at the vertex are tried, the entering one forward
    and the leaving one backward, and the shorter cut is taken, so that a cut does not run across the module and leave a
    needle cell (the knife line at the end of the WB1.0 web did)."""
    out = []
    for c in cells:
        P = arr.V[c["loop"]]
        k = len(P)
        for i in range(k):
            a, b = P[i] - P[i - 1], P[(i + 1) % k] - P[i]
            cr = a[0] * b[1] - a[1] * b[0]
            if cr >= -math.sin(math.radians(deg)) * np.linalg.norm(a) * np.linalg.norm(b):
                continue
            best = None
            for d in ([a / np.linalg.norm(a), -b / np.linalg.norm(b)] if shorter else [a / np.linalg.norm(a)]):
                for j in range(k):
                    if j in (i, (i - 1) % k):
                        continue
                    b0, b1 = P[j], P[(j + 1) % k]
                    M = np.column_stack([d, b0 - b1])
                    if abs(np.linalg.det(M)) < 1e-12:
                        continue
                    t, s_ = np.linalg.solve(M, b0 - P[i])
                    if t > tol and -1e-9 <= s_ <= 1 + 1e-9 and (best is None or t < best[0]):
                        best = (t, b0 + s_ * (b1 - b0))
            if best is None:
                continue
            end = best[1]
            near = np.linalg.norm(P - end, axis=1)
            near[i] = np.inf
            if near.min() < 0.1 * best[0]:
                end = P[int(np.argmin(near))]
            out.append((P[i].copy(), end))
    return out


def _corners_block(V, loop):
    """The four corners of an O-grid square (its loop may hold more vertices where cut lines start)."""
    P = V[loop]
    k = len(P)
    turn = []
    for i in range(k):
        a, b = P[i] - P[i - 1], P[(i + 1) % k] - P[i]
        turn.append(math.degrees(math.acos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))))
    return sorted(np.argsort(-np.array(turn))[:4].tolist())


# ─── boundary faces, tags, ties ──────────────────────────────────────────────────────────────────

def _boundary(out, hex_quad, L, tol, extra_hexes=None):
    """Boundary quad8 faces of the swept mesh tagged by facet: the bottom of layer 0 by the lower face of its cell, the
    top of layer L-1 by the upper face, the side faces by the wall (or hole) that holds them.  A side face across a plan
    edge whose cells have different but overlapping columns (a step wall at the slits of TMS / TMSE) is not conforming:
    the face with the shorter column is tied to the other one (``ties``: slave nodes, master quad8 faces)."""
    from .hex20 import FACES, quad8_areas
    from collections import defaultdict
    nodes, hexes, solid = out["nodes"], out["hexes"], out["solid"]
    cells, walls = out["cells"], out["walls"]
    n_f = len(solid["faces"])
    cnt = defaultdict(list)
    for t, h in enumerate(hexes):
        for f, F in enumerate(FACES):
            key = frozenset(h[F[:4]].tolist())
            if len(key) >= 3:
                cnt[key].append((t, f))
    for h in (extra_hexes if extra_hexes is not None else ()):          # a conforming cap (web): the faces it shares are inside
        for F in FACES:
            key = frozenset(h[F[:4]].tolist())
            if key in cnt:
                cnt[key].append((-1, 0))
    single = [v[0] for v in cnt.values() if len(v) == 1]
    T = np.array([s[0] for s in single])
    Fi = np.array([s[1] for s in single])
    Q = np.array([hexes[t][FACES[f]] for t, f in single])
    A = quad8_areas(nodes, Q)
    keep = A > 1e-9 * max(A.max(), 1.0)
    T, Fi, Q, A = T[keep], Fi[keep], Q[keep], A[keep]
    lay = out["hex_layer"][T]
    cell = out["hex_cell"][T]
    tags = np.full(len(Q), -1)
    bot, top = (Fi == 0) & (lay == 0), (Fi == 1) & (lay == L - 1)
    tags[bot] = [cells[c]["low"] for c in cell[bot]]
    tags[top] = [cells[c]["up"] for c in cell[top]]
    wall_of = {}
    for k, ring in walls.items():
        for i in range(len(ring)):
            wall_of[frozenset((ring[i], ring[(i + 1) % len(ring)]))] = n_f + k
    side = np.flatnonzero(tags < 0)
    # plan edge of each side face: the two plan nodes of its hex's quad
    SIDE_PLAN = {2: (0, 1), 3: (1, 2), 4: (2, 3), 5: (3, 0)}
    plan_edge = {}
    for i in side:
        a, b = SIDE_PLAN[int(Fi[i])]
        q = hex_quad[T[i]]
        plan_edge[i] = (int(q[a]), int(q[b]))
        w = wall_of.get(frozenset(plan_edge[i]))
        if w is not None:
            tags[i] = w
    # step walls: two side faces over the same plan edge from different cells
    by_edge = defaultdict(list)
    for i in side:
        if tags[i] < 0:
            by_edge[frozenset(plan_edge[i])].append(i)
    ties, tied = [], set()
    for grp in by_edge.values():
        by_cell = defaultdict(list)
        for i in grp:
            by_cell[int(cell[i])].append(i)
        if len(by_cell) < 2:
            continue
        span = {c: (nodes[Q[v][:, :4], 2].min(), nodes[Q[v][:, :4], 2].max(), A[v].sum()) for c, v in by_cell.items()}
        cs = sorted(by_cell, key=lambda c: span[c][2])
        lo_, hi_ = cs[0], cs[-1]
        if min(span[lo_][1], span[hi_][1]) - max(span[lo_][0], span[hi_][0]) > tol:
            ties.append(dict(slave_faces=Q[by_cell[lo_]], master_faces=Q[[i for c in cs[1:] for i in by_cell[c]]]))
            tied.update(grp)
    for i in tied:
        tags[i] = -2
    # the other side faces: the wall facet (plane and polygon) that holds the face centre
    rest = [i for i in side if tags[i] == -1]
    if rest:
        cen = nodes[Q[rest][:, :4]].mean(axis=1)
        for i, x in zip(rest, cen):
            best, bd = -1, tol * 10
            for fi in range(n_f):
                nrm = np.asarray(solid["normals"][fi], float)
                c0 = np.asarray(solid["X"][solid["faces"][fi][0]], float)
                dist = abs((x - c0) @ nrm)
                if dist > bd:
                    continue
                e1, e2 = _facet_frame(nrm)
                P = np.array([[(p - c0) @ e1, (p - c0) @ e2] for p in np.asarray(solid["X"], float)[solid["faces"][fi]]])
                if _point_in_poly(P, np.array([(x - c0) @ e1, (x - c0) @ e2]), tol):
                    best, bd = fi, dist
            tags[i] = best
    if (tags == -1).any():
        bad = np.flatnonzero(tags == -1)
        raise ValueError(f"module {solid['index']}: {len(bad)} boundary faces lie on no facet, e.g. at {np.round(nodes[Q[bad[0]][:4]].mean(axis=0), 2).tolist()}")
    out["facet_quads"] = {int(f): Q[tags == f] for f in np.unique(tags) if f >= 0}
    out["ties"] = []
    for t in ties:
        s_nodes = np.setdiff1d(np.unique(t["slave_faces"]), np.unique(t["master_faces"]))
        out["ties"].append(dict(slave=s_nodes, master_faces=t["master_faces"], slave_faces=t["slave_faces"]))


def _facet_frame(n):
    t = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(n, t)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1)


def _edge_segs(out, tol):
    """LINE3 segments (end, end, middle) of the boundary quads along every polygon edge (a, b) of the solid."""
    nodes, solid = out["nodes"], out["solid"]
    Q = np.vstack(list(out["facet_quads"].values()))
    segs = np.vstack([Q[:, [0, 1, 4]], Q[:, [1, 2, 5]], Q[:, [2, 3, 6]], Q[:, [3, 0, 7]]])
    key = np.sort(segs[:, :2], axis=1)
    _, first = np.unique(key, axis=0, return_index=True)
    segs = segs[first]
    Pa, Pb = nodes[segs[:, 0]], nodes[segs[:, 1]]
    X = np.asarray(solid["X"], float)
    edges = {(min(f[k], f[(k + 1) % len(f)]), max(f[k], f[(k + 1) % len(f)])) for f in solid["faces"] for k in range(len(f))}
    res = {}
    for a, b in sorted(edges):
        d = X[b] - X[a]
        Ln = float(np.linalg.norm(d))
        u = d / Ln
        ta, tb = (Pa - X[a]) @ u, (Pb - X[a]) @ u
        da = np.linalg.norm(Pa - X[a] - ta[:, None] * u, axis=1)
        db = np.linalg.norm(Pb - X[a] - tb[:, None] * u, axis=1)
        on = (da < tol) & (db < tol) & (np.minimum(ta, tb) > -tol) & (np.maximum(ta, tb) < Ln + tol)
        if on.any():
            res[(a, b)] = segs[on]
    return res


# ─── B6: quality ─────────────────────────────────────────────────────────────────────────────────

def quality(nodes, hexes):
    """Scaled Jacobian (Knupp 2001) per element: min over the 8 corners (corners of a collapsed edge, a knife-edge
    wedge, are left out) and min over the 27 Gauss points; an element is refused when either is <= 0."""
    if np.asarray(hexes).shape[1] == 27:
        from .hex27 import scaled_jacobian
    else:
        from .hex20 import scaled_jacobian
    sc = scaled_jacobian(nodes, hexes, "corners")
    sg = scaled_jacobian(nodes, hexes, "gauss")
    c_min = np.nanmin(np.where(np.isnan(sc), np.inf, sc), axis=1)
    g_min = np.nanmin(np.where(np.isnan(sg), -1.0, sg), axis=1)
    collapsed = np.array([len(set(h[:8])) < 8 for h in hexes])
    e_min = np.minimum(c_min, g_min)
    full = ~collapsed
    return dict(sj_min=float(c_min[full].min()) if full.any() else float("nan"),
                sj_mean=float(c_min[full].mean()) if full.any() else float("nan"),
                sj_gauss_min=float(g_min.min()),
                sj_collapsed_min=float(e_min[collapsed].min()) if collapsed.any() else float("nan"),
                n_collapsed=int(collapsed.sum()), refused=int((e_min <= 0).sum()), per_element=e_min,
                hist=np.histogram(c_min[full], bins=[0, .2, .4, .6, .8, .9, 1.0001])[0].tolist() if full.any() else [])


# ─── the assembly mesh (the form of mesh.AssemblyMesh) ───────────────────────────────────────────

@dataclass
class SweptMesh:
    nodes: np.ndarray
    node_module: np.ndarray
    hexes: np.ndarray                                    # (E, 20) VTK_QUADRATIC_HEXAHEDRON
    hex_module: np.ndarray
    facet_quads: dict = field(default_factory=dict)      # (module, facet) -> (n, 8) quad8, outward; holes: facet n_faces + k
    edge_segs: dict = field(default_factory=dict)        # (module, a, b) -> (n, 3) LINE3
    solids: list = field(default_factory=list)
    l_e: float = 0.0
    holes: dict = field(default_factory=dict)
    ties: list = field(default_factory=list)             # [{slave, master_faces, module}] step walls of TMS / TMSE
    quality: dict = field(default_factory=dict)
    parts: dict = field(default_factory=dict)            # module -> the dict of mesh_solid_swept
    n_layers: int = 2
    hole_size: float = 0.0
    symmetric = False
    element = "HEX20"
    conforming = frozenset()                             # {frozenset((web, module))}: pairs meshed conforming, no tie (webs="conforming")
    webs = "tied"
    sweep = "vertical"                                   # the columns: "vertical" (default) or "normal" along the plate
    tips = "split"                                       # the triangle cells: "split" (default) or "wedge" at a sharp tip
    sweeps = {}                                          # {module: the sweep used}

    @property
    def n_dofs(self):
        return 3 * len(self.nodes)

    #: the triangles of ``facet_tris`` are straight three-node ones (constraints._tri_N: barycentric weights, not the tri6 functions)
    tri_linear = True

    @property
    def facet_tris(self):
        """The surface as triangles for the interface, proximity and bolt rows written for the six-node faces of the TET10 mesh
        (fesolver/constraints.py; 21 Nov 2026, the bolted assemblies on Hex20): every quad8 face as its six straight sub-triangles
        through its eight nodes (_QSUB, in the winding of the face), each in the six-node form [a, b, c, a, b, c] with the weights
        of its three corners (``tri_linear``). {(module, facet): (<= 6 n, 6)}, hole walls included (facet n_faces + k).
        A face of a wedge (tips "wedge") has a collapsed edge, one node at both ends: its sub-triangles with a repeated node
        have no area and are left out (22 Nov 2026: their zero determinant broke the contact projection of the assembly)."""
        if "_facet_tris" not in self.__dict__:
            out = {}
            for key, q in self.facet_quads.items():
                sub = _Q9SUB if q.shape[1] == 9 else _QSUB
                t = np.vstack([q[:, list(abc)] for abc in sub])
                keep = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])
                t = t[keep]
                out[key] = np.hstack([t, t])
            self.__dict__["_facet_tris"] = out
        return self.__dict__["_facet_tris"]

    def facet_nodes(self, module, facet):
        return np.unique(self.facet_quads[(module, facet)])

    def edge_nodes(self, module, a, b):
        return np.unique(self.edge_segs[(module, min(a, b), max(a, b))])

    def line_key(self, module, facet, p0, p1, tol=1e-6):
        """The entry of edge_segs of the line (p0, p1) on the facet of the module (as mesh.AssemblyMesh.line_key)."""
        s = next(q for q in self.solids if q["index"] == module)
        for k, c in enumerate(s.get("cuts") or []):
            if int(c["facet"]) == int(facet) and np.linalg.norm(np.subtract(c["p0"], p0)) < tol and np.linalg.norm(np.subtract(c["p1"], p1)) < tol:
                return (module, "line", k)
        raise ValueError(f"the line {p0} - {p1} on facet {facet} of module {module} is not in the mesh")

    def line_nodes(self, module, facet, p0, p1):
        return np.unique(self.edge_segs[self.line_key(module, facet, p0, p1)])

    def band_nodes(self, module, facet, p0, p1, width):
        """The nodes of a facet within width / 2 of the segment p0 - p1 (as mesh.AssemblyMesh.band_nodes)."""
        n = np.unique(self.facet_quads[(module, facet)]); X = self.nodes[n]
        a, b = np.asarray(p0, float), np.asarray(p1, float); d = b - a
        t = np.clip(((X - a) @ d) / max(d @ d, 1e-30), 0.0, 1.0)
        near = n[np.linalg.norm(X - (a + t[:, None] * d), axis=1) <= width / 2.0]
        if len(near) == 0:
            raise ValueError(f"no node of facet {facet} of module {module} within {width / 2:g} mm of the support line")
        return near

    def surface_quads(self):
        q, tags = [], []
        for (m, f), t in self.facet_quads.items():
            q.append(t)
            tags.append(np.repeat([[m, f]], len(t), axis=0))
        return np.vstack(q), np.vstack(tags)


WEB_MESH = ("conforming", "tied")


def web_hosts(solids, tol=1e-3):
    """{web index: module index}: the solid every web stands on (``of`` of real_assembly, else the one module whose upper
    facets its floor touches, the web of a single module of geometry.web_solid)."""
    from .geometry import touching_facets
    webs = [s for s in solids if s.get("role") == "web" or s.get("type") == "W"]
    if not webs:
        return {}
    pairs = touching_facets(solids, tol_plane=tol)
    out = {}
    for w in webs:
        if "of" in w:
            out[w["index"]] = int(w["of"])
            continue
        hosts = {j if i == w["index"] else i for i, fi, j, fj in pairs if w["index"] in (i, j)}
        hosts -= {s["index"] for s in webs}
        if len(hosts) != 1:
            raise ValueError(f"web {w['index']}: it touches {sorted(hosts) or 'no'} modules; a conforming web needs exactly one")
        out[w["index"]] = hosts.pop()
    return out


def check_overlap(m, solids, host=None, tol=0.05):
    """Refuse bodies that overlap (27 Nov 2026; the fragment of the gmsh mesher refused them until 26 Nov 2026): a node of one body
    deeper than ``tol`` inside another one (inside its plan domain and between its lower and upper face there, in its own frame)
    means the stacking is wrong (a pad, a lattice step or a placement off). Bodies that share nodes (a web with its module) are
    skipped. Raises ValueError naming the pair, the number of nodes and the depth."""
    from matplotlib.path import Path as MPath
    host = host or {}
    X = np.asarray(m.nodes, float); NM = np.asarray(m.node_module)
    by_index = {s["index"]: s for s in solids}
    main = [s for s in solids if s["index"] in m.parts and s["index"] not in host]
    lo_hi = {}
    for s in main:
        X_ = X[NM == s["index"]]
        lo_hi[s["index"]] = (X_.min(axis=0), X_.max(axis=0))
    for s in main:
        part = m.parts[s["index"]]
        arr, cells, ls = part["arrangement"], part["cells"], part["solid"]
        A, b = _placement(by_index[s["index"]])
        for o in main:
            if o["index"] == s["index"] or frozenset((s["index"], o["index"])) in m.conforming:
                continue
            (a0, a1), (b0, b1) = lo_hi[s["index"]], lo_hi[o["index"]]
            if np.any(b0 > a1 + tol) or np.any(a0 > b1 + tol):
                continue
            P = X[NM == o["index"]]
            if A is not None:
                P = (P - b) @ A
            Xs = np.asarray(ls["X"], float); depth, n_in = 0.0, 0
            for c in cells:
                poly = arr.V[c["loop"]]
                inside = MPath(poly).contains_points(P[:, :2], radius=-1e-9) if len(P) else np.zeros(0, bool)
                if not inside.any():
                    continue
                Q = P[inside]
                z = []
                for fi in (c["low"], c["up"]):
                    n_ = np.asarray(ls["normals"][fi], float); x0 = Xs[ls["faces"][fi][0]]
                    z.append(x0[2] - (n_[0] * (Q[:, 0] - x0[0]) + n_[1] * (Q[:, 1] - x0[1])) / n_[2])
                d = np.minimum(Q[:, 2] - z[0], z[1] - Q[:, 2])
                # a node strictly inside in plan, and deeper than tol between the faces (the shared faces of touching bodies are at 0)
                cand = d > tol
                if cand.any():
                    dist_edge = np.array([_poly_dist(poly, q) for q in Q[cand, :2]])
                    sel = dist_edge > tol
                    n_in += int(sel.sum()); depth = max(depth, float(d[cand][sel].max()) if sel.any() else 0.0)
            if n_in:
                raise ValueError(f"bodies {s['index']} and {o['index']} overlap: {n_in} nodes of {o['index']} lie inside {s['index']}, "
                                 f"up to {depth:.3f} mm deep")


def _placement(s, tol=1e-12):
    """(A, b) of a body placed tilted (x' = A x + b with A not a rotation about z: the pieces of a curved module, whose fold turns
    them about x), else (None, None). Such a body is meshed in its own frame, where it is z-monotone like every piece of the
    package, and its nodes are moved back (27 Nov 2026; before, the tilted pieces of the catalogue unit of the default module,
    21 deg, gave columns that run downward)."""
    tr = s.get("transform")
    if tr is None:
        return None, None
    A, b = (np.asarray(v, float) for v in tr)
    if np.allclose(A[2], [0.0, 0.0, 1.0], atol=tol) and np.allclose(A[:2, 2], 0.0, atol=tol):
        return None, None
    if np.linalg.det(A) < 0:
        raise ValueError(f"body {s['index']}: its placement mirrors it (det A < 0); the swept mesher needs a proper rotation")
    return A, b


def _localise(s, A, b):
    """A copy of the body s in its own frame (x = A^T (x' - b)): points, centroids, normals, holes and lines."""
    f = lambda Y: (np.asarray(Y, float) - b) @ A                          # noqa: E731
    q = dict(s, X=f(s["X"]), centroids=f(s["centroids"]), normals=np.asarray(s["normals"], float) @ A)
    if s.get("holes"):
        q["holes"] = [dict(h, p0=f(h["p0"]), p1=f(h["p1"])) for h in s["holes"]]
        for h in q["holes"]:                                              # the matched joint (fesolver/joint_matched.py): its O-grid square
            if h.get("matched"):
                m = h["matched"]
                h["matched"] = dict(m, cs=f(m["cs"]), e1=np.asarray(m["e1"], float) @ A, e2=np.asarray(m["e2"], float) @ A)
    if s.get("cuts"):
        q["cuts"] = [dict(c, p0=f(c["p0"]), p1=f(c["p1"])) for c in s["cuts"]]
    if s.get("joint_segs") is not None:                                   # the matched joint: plan lines and imported regions (3-D points)
        q["joint_segs"] = [(f(a), f(b)) for a, b in s["joint_segs"]]
    if s.get("joint_keep") is not None:
        q["joint_keep"] = [f(P) for P in s["joint_keep"]]
    return q


def mesh_assembly_swept(solids, l_e, n_layers=2, planes=(), hole_size=None, prescribed=None, tol=1e-3, webs="conforming", sweep="vertical",
                        tips="split", element="HEX20", counts=None, mid_band=0):
    """The swept Hex20/Hex27 counterpart of ``mesh.mesh_assembly``: every module meshed on its own (node indices offset per
    module).  ``prescribed`` {module: [(p, q, n)]} fixes edge divisions (a facet shared with a neighbour).

    ``webs``: "conforming" (default since 20 Nov 2026) meshes every web with its module in one part, sharing the nodes of its
    footprint (mesh_solid_swept caps); its pairs with the module need no tie (``conforming``). "tied" is the earlier path: the
    web meshed on its own and bonded by the node-to-surface tie of its touching facets.

    ``sweep``: "vertical" (the default, along z) or "normal" (columns along the plate, 21 Nov 2026), see
    mesh_solid_swept; ``m.sweep`` is the sweep asked for, ``m.sweeps`` {module: the sweep used} (a module falls back to
    vertical columns when its column map is not valid).  A web meshed on its own ("tied") is always swept vertically.

    ``tips``: "split" (the default) or "wedge" (22 Nov 2026): the sharp corners of triangle cells as wedges, see TIPS.
    ``element``: "HEX20" (default), "HEX27" (27-node Lagrange brick with true quadratic hole walls) or "TET10" (27 Nov 2026: the
    Hex20 mesh cut into tetrahedra, tet10_of; the TET10 mesh of the solver since Gmsh was removed).
    ``counts``: None (default, the integer program) or {module: recorded plan topology (plan_topology)} for every body meshed
    on its own (not the webs meshed with their module), see mesh_solid_swept (param_mesh, user 28 Nov 2026: "do all points").
    ``mid_band``: 0 (default, the mesh of before) or the number of l_e rows of the mid-span band of every module body (_band_segments,
    user 29 Nov 2026: "symmetric and a bit more structured in the middle"); the webs get none."""
    if sweep not in SWEEPS:
        raise ValueError(f"sweep {sweep!r}: one of {SWEEPS}")
    if tips not in TIPS:
        raise ValueError(f"tips {tips!r}: one of {TIPS}")
    if webs not in WEB_MESH:
        raise ValueError(f"webs {webs!r}: one of {WEB_MESH}")
    element = str(element).upper()
    if element not in ("HEX20", "HEX27", "TET10"):
        raise ValueError(f"element {element!r}: one of ('HEX20', 'HEX27', 'TET10')")
    if element == "TET10":
        return tet10_of(mesh_assembly_swept(solids, l_e, n_layers, planes, hole_size, prescribed, tol, webs, sweep, tips, "HEX20", counts, mid_band))
    host = web_hosts(solids, tol) if webs == "conforming" else {}
    by_index = {s["index"]: s for s in solids}
    caps_of = {}
    for w, mi in host.items():
        caps_of.setdefault(mi, []).append(by_index[w])
    nodes, nm, hexes, hm, fq, es, ties, parts, off = [], [], [], [], {}, {}, [], {}, 0
    if counts is not None:                                                  # the recorded plan topologies: one per body meshed on its own
        own_bodies = {s["index"] for s in solids if s["index"] not in host}
        if set(counts) != own_bodies:
            raise PlanChanged(f"recorded plan topologies for the bodies {sorted(counts)}, meshed here {sorted(own_bodies)}", "arrangement")
    for s in solids:
        if s["index"] in host:
            continue
        own_sweep = sweep if s.get("type") != "W" else "vertical"           # a web on its own: a vertical slab
        A, b = _placement(s)
        loc = lambda q: _localise(q, A, b) if A is not None else q          # noqa: E731
        pre = (prescribed or {}).get(s["index"])
        if pre and A is not None:
            pre = [((np.asarray(p_, float) - b) @ A, (np.asarray(q_, float) - b) @ A, n_) for p_, q_, n_ in pre]
        sl = loc(s)
        if mid_band and s.get("type") != "W":                               # the band in the module's own frame (_band_segments)
            if A is not None:                                               # meshed in its own frame already
                sl = dict(sl, mid_band=dict(rows=int(mid_band)))
            else:
                tr = s.get("transform")
                At, bt = (np.asarray(v, float) for v in tr) if tr is not None else (np.eye(3), np.zeros(3))
                sl = dict(sl, mid_band=dict(rows=int(mid_band), R=At[:2, :2], t=bt[:2]))
        r = mesh_solid_swept(sl, l_e, n_layers, planes, hole_size, pre, tol, caps=[loc(c) for c in caps_of.get(s["index"], ())],
                             sweep=own_sweep, tips=tips, element=element, counts=None if counts is None else counts[s["index"]])
        if A is not None:                                                   # back from the body's own frame to the assembly
            r["nodes"] = np.asarray(r["nodes"], float) @ A.T + b
            for c in r.get("caps", ()):
                c["solid"] = by_index[c["solid"]["index"]]
        parts[s["index"]] = r
        nodes.append(r["nodes"])
        own = np.full(len(r["nodes"]), s["index"])
        for c in r.get("caps", ()):
            own[c["node_start"]:c["node_end"]] = c["solid"]["index"]         # the footprint nodes stay the module's
            if "extra_node_range" in c:
                n0, n1 = c["extra_node_range"]
                own[n0:n1] = c["solid"]["index"]
        nm.append(own)
        hexes.append(r["hexes"] + off)
        hm.append(np.full(len(r["hexes"]), s["index"]))
        for f, q in r["facet_quads"].items():
            fq[(s["index"], f)] = q + off
        for k, v in r["edge_segs"].items():
            es[(s["index"],) + tuple(k)] = v + off
        for t in r["ties"]:
            ties.append(dict(module=s["index"], slave=t["slave"] + off, master_faces=t["master_faces"] + off))
        for c in r.get("caps", ()):
            wi = c["solid"]["index"]
            hexes.append(c["hexes"] + off)
            hm.append(np.full(len(c["hexes"]), wi))
            for f, q in c["facet_quads"].items():
                fq[(wi, f)] = q + off
            for k, v in c["edge_segs"].items():
                es[(wi,) + tuple(k)] = v + off
            parts[wi] = dict(c, nodes=r["nodes"], ties=[], host=s["index"])
        off += len(r["nodes"])
    m = SweptMesh(np.vstack(nodes), np.concatenate(nm), np.vstack(hexes), np.concatenate(hm), fq, es, solids, float(l_e), ties=ties, parts=parts,
                  n_layers=int(n_layers), hole_size=float(hole_size or 0.0))
    m.element = element
    m.n_gauss = 3 if element == "HEX27" else 2
    m.conforming = {frozenset((w, mi)) for w, mi in host.items()}
    m.tips = tips
    m.webs = webs
    m.sweep = sweep
    m.sweeps = {i: r["sweep"] for i, r in parts.items() if "sweep" in r}
    m.geom_tol = 2.0 * float(tol)                                    # how far touching facets may be apart (constraints.contact_specs)
    check_overlap(m, solids, host, tol=max(10 * float(tol), 0.05))
    for s in solids:
        for k, h in enumerate(s.get("holes") or []):
            m.holes[(s["index"], k)] = dict(h, facet=len(s["faces"]) + k)
    q = [p["quality"] for p in parts.values()]
    m.quality = dict(sj_min=min(x["sj_min"] for x in q), sj_mean=float(np.mean([x["sj_mean"] for x in q])),
                     sj_gauss_min=min(x["sj_gauss_min"] for x in q), n_collapsed=sum(x["n_collapsed"] for x in q),
                     refused=sum(x["refused"] for x in q))
    return m


# ─── checks and export ───────────────────────────────────────────────────────────────────────────

def check_solid(part, tol_rel=1e-6):
    """Volume of the elements against the polyhedron (minus the hole cylinders, polygonal as the mesh) and the area of
    every facet against the area of its tagged quads; boundary nodes on their facet planes."""
    from .hex20 import quad8_areas, volumes
    s, nodes = part["solid"], part["nodes"]
    V = float(volumes(nodes, part["hexes"]).sum())
    V_ref = float(s["volume"])
    holes = s.get("holes") or []
    V_holes = 0.0
    for k, h in enumerate(holes):
        V_holes += float(np.pi * h["r"] ** 2 * np.linalg.norm(np.subtract(h["p1"], h["p0"])))
    area = {}
    plane_dev = 0.0
    for f, Q in part["facet_quads"].items():
        area[f] = float(quad8_areas(nodes, Q).sum())
        if f < len(s["faces"]):
            n = np.asarray(s["normals"][f], float)
            c0 = np.asarray(s["X"][s["faces"][f][0]], float)
            plane_dev = max(plane_dev, float(np.abs((nodes[np.unique(Q)] - c0) @ n).max()))
    ref = {f: float(s["areas"][f]) for f in range(len(s["faces"]))}
    for h in holes:                                                   # the hole's circle is cut out of the facets at both ends
        for q in (np.asarray(h["p0"], float), np.asarray(h["p1"], float)):
            for f in range(len(s["faces"])):
                n = np.asarray(s["normals"][f], float)
                c0 = np.asarray(s["X"][s["faces"][f][0]], float)
                if abs((q - c0) @ n) < 1e-3:
                    e1, e2 = _facet_frame(n)
                    P = np.array([[(p - c0) @ e1, (p - c0) @ e2] for p in np.asarray(s["X"], float)[s["faces"][f]]])
                    if _point_in_poly(P, np.array([(q - c0) @ e1, (q - c0) @ e2]), 1e-3):
                        ref[f] -= math.pi * h["r"] ** 2
    dA = {f: (area.get(f, 0.0) - ref[f]) / ref[f] for f in range(len(s["faces"]))}
    tie_wall = sum(float(quad8_areas(nodes, t["master_faces"]).sum() - quad8_areas(nodes, t["slave_faces"]).sum()) for t in part["ties"])
    untagged = [f for f in range(len(s["faces"])) if f not in part["facet_quads"]]
    return dict(volume=V, volume_solid=float(s["volume"]), volume_holes_cyl=V_holes, tie_wall_area=tie_wall,
                untagged=untagged, untagged_area=float(sum(s["areas"][f] for f in untagged)),
                volume_rel=(V - (s["volume"] - V_holes)) / s["volume"], facet_area_rel=dA, plane_dev=plane_dev,
                facets_off=[f for f, v in dA.items() if abs(v) > tol_rel])


def write_vtk(path, nodes, hexes, cell_data=None, point_data=None, quads=None, quad_data=None):
    """Legacy ASCII VTK (ParaView): Hex20 as VTK_QUADRATIC_HEXAHEDRON (25), Hex27 as VTK_TRIQUADRATIC_HEXAHEDRON (29),
    or with ``quads`` the boundary quad8 (23) / quad9 (28) faces."""
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cells = quads if quads is not None else hexes
    k = cells.shape[1]
    ctype = (28 if k == 9 else 23) if quads is not None else (29 if k == 27 else 25)
    data = quad_data if quads is not None else cell_data
    with open(path, "w") as fh:
        fh.write(f"# vtk DataFile Version 3.0\nswept hex{k} mesh\nASCII\nDATASET UNSTRUCTURED_GRID\n")
        fh.write(f"POINTS {len(nodes)} double\n")
        np.savetxt(fh, nodes, fmt="%.9g")
        fh.write(f"CELLS {len(cells)} {len(cells) * (k + 1)}\n")
        np.savetxt(fh, np.column_stack([np.full(len(cells), k), cells]), fmt="%d")
        fh.write(f"CELL_TYPES {len(cells)}\n")
        np.savetxt(fh, np.full(len(cells), ctype), fmt="%d")
        if data:
            fh.write(f"CELL_DATA {len(cells)}\n")
            for name, v in data.items():
                fh.write(f"SCALARS {name} double 1\nLOOKUP_TABLE default\n")
                np.savetxt(fh, np.asarray(v, float), fmt="%.6g")
        if point_data:
            fh.write(f"POINT_DATA {len(nodes)}\n")
            for name, v in point_data.items():
                v = np.asarray(v, float)
                if v.ndim == 2:
                    fh.write(f"VECTORS {name} double\n")
                    np.savetxt(fh, v, fmt="%.6g")
                else:
                    fh.write(f"SCALARS {name} double 1\nLOOKUP_TABLE default\n")
                    np.savetxt(fh, v, fmt="%.6g")


def tie_constraints(nodes, ties, tol=1e-3):
    """The step-wall ties as rows u_s = sum_a N_a(xi, eta) u_a: for every slave node the master quad8/quad9 that holds it
    and its parent coordinates (Gauss-Newton on the quad map).  Returns [(slave, masters, weights)]."""
    from .hex20 import quad8_shape
    from .hex27 import quad9_shape
    out, seen = [], set()
    masters_all = {int(i) for t in ties for i in np.unique(t["master_faces"])}
    for t in ties:
        M = t["master_faces"]
        if M.shape[1] == 6:                                          # TET10 of the swept mesh (27 Nov 2026): straight six-node triangles
            for s_ in t["slave"]:
                if int(s_) in seen or int(s_) in masters_all:
                    continue
                seen.add(int(s_))
                p = nodes[s_]
                best = None
                for q in M:
                    A = nodes[q[:3]]
                    e1, e2 = A[1] - A[0], A[2] - A[0]
                    G = np.array([[e1 @ e1, e1 @ e2], [e1 @ e2, e2 @ e2]])
                    l1, l2 = np.linalg.solve(G, np.array([e1 @ (p - A[0]), e2 @ (p - A[0])]))
                    L = np.array([1.0 - l1 - l2, l1, l2])
                    d = float(np.linalg.norm(L @ A - p))
                    if L.min() >= -0.01 and (best is None or d < best[0]):
                        N = np.array([L[0] * (2 * L[0] - 1), L[1] * (2 * L[1] - 1), L[2] * (2 * L[2] - 1),
                                      4 * L[0] * L[1], 4 * L[1] * L[2], 4 * L[2] * L[0]])        # tri6, mids (0,1) (1,2) (2,0)
                        best = (d, q, N)
                if best is None or best[0] > 5 * tol:
                    raise ValueError(f"tie: slave node {s_} at {np.round(p, 3).tolist()} lies on no master face")
                out.append((int(s_), best[1].copy(), best[2].copy()))
            continue
        qshape = quad9_shape if M.shape[1] == 9 else quad8_shape
        for s_ in t["slave"]:
            if int(s_) in seen or int(s_) in masters_all:
                continue
            seen.add(int(s_))
            p = nodes[s_]
            best = None
            for q in M:
                X = nodes[q]
                xi = np.zeros(2)
                for _ in range(25):
                    N, dN = qshape(xi[None])
                    r = N[0] @ X - p
                    Jt = dN[0].T @ X                                    # (2, 3)
                    step = np.linalg.lstsq(Jt.T, -r, rcond=None)[0]
                    xi = xi + step
                    if np.linalg.norm(step) < 1e-12:
                        break
                N, _ = qshape(xi[None])
                d = float(np.linalg.norm(N[0] @ X - p))
                if np.abs(xi).max() <= 1.01 and (best is None or d < best[0]):        # a knife point sits on a face corner to the geometry's 1e-3
                    best = (d, q, N[0])
            if best is None or best[0] > 5 * tol:
                raise ValueError(f"tie: slave node {s_} at {np.round(p, 3).tolist()} lies on no master face")
            out.append((int(s_), best[1].copy(), best[2].copy()))
    return out


# ─── TET10 on the swept mesh (user, 27 Nov 2026: "Why the geometry goes to gmesh, if we have our own mesh? ... Remove Gmsh") ─────
# Every swept hexahedron is a column cell: its top face (corners 4-7) lies straight above its bottom face (0-3). A column is
# cut into two triangular prisms by one diagonal of its plan quad, the same for all its layers (and for a conforming web
# standing on it), and every prism into three tetrahedra with the diagonal of each side quad through its smallest global
# node number (Dompierre, Labbe, Vallet, Camarero 1999), so two prisms that share a side quad split it the same way and the
# mesh is conforming without extra points. The corners and the mid-edge nodes of the hexahedra are kept; the diagonals get
# new nodes at their midpoints (straight edges). A wedge (a corner repeated, a collapsed edge) gives tetrahedra with a
# repeated corner, which are left out. Node order of gmsh's TET10 (mesh.py): mids 4:(0,1) 5:(1,2) 6:(0,2) 7:(0,3) 8:(2,3) 9:(1,3).
_HEX20_EDGES = [(0, 1, 8), (1, 2, 9), (2, 3, 10), (3, 0, 11), (4, 5, 12), (5, 6, 13), (6, 7, 14), (7, 4, 15),
                (0, 4, 16), (1, 5, 17), (2, 6, 18), (3, 7, 19)]
_TET10_MIDS = [(0, 1), (1, 2), (0, 2), (0, 3), (2, 3), (1, 3)]
_PRISMS = {0: ((0, 1, 2), (0, 2, 3)), 1: ((0, 1, 3), (1, 2, 3))}       # the two prisms of a column by its plan diagonal (0-2 or 1-3)


def _prism_tets(v):
    """Three tetrahedra (corner ids) of the prism v = (a, b, c, A, B, C), A above a: the diagonal of every side quad through
    its smallest id. The smallest of the six is put first (top and bottom swapped when it is on top, then rotated)."""
    v = [int(x) for x in v]
    i = int(np.argmin(v))
    if i >= 3:
        v, i = v[3:] + v[:3], i - 3
    r = (i, (i + 1) % 3, (i + 2) % 3)
    a, b, c, A, B, C = v[r[0]], v[r[1]], v[r[2]], v[3 + r[0]], v[3 + r[1]], v[3 + r[2]]
    if min(b, C) < min(c, B):                                         # the side quad (b, c, C, B) cut by b-C
        return [(a, b, c, C), (a, b, C, B), (a, B, C, A)]
    return [(a, b, c, B), (a, B, c, C), (a, B, C, A)]


@dataclass
class SweptTetMesh:
    """The TET10 of a swept mesh, with the fields of mesh.AssemblyMesh (so every TET10 routine reads it) and of SweptMesh
    (step-wall ties on tri6 master faces, the webs meshed with their module)."""
    nodes: np.ndarray
    node_module: np.ndarray
    tets: np.ndarray                                     # (T, 10) gmsh TET10 order
    tet_module: np.ndarray
    facet_tris: dict = field(default_factory=dict)       # (module, facet) -> (n, 6) TRI6, outward; holes: facet n_faces + k
    edge_segs: dict = field(default_factory=dict)
    solids: list = field(default_factory=list)
    l_e: float = 0.0
    holes: dict = field(default_factory=dict)
    hole_size: float = 0.0
    ties: list = field(default_factory=list)             # [{slave, master_faces (n, 6), module}]
    quality: dict = field(default_factory=dict)
    n_layers: int = 2
    symmetric = False
    element = "TET10"
    mesher = "swept"
    conforming = frozenset()
    webs = "conforming"
    sweep = "vertical"
    tips = "split"
    sweeps = {}
    geom_tol = 2e-3

    @property
    def n_dofs(self):
        return 3 * len(self.nodes)

    def facet_nodes(self, module, facet):
        return np.unique(self.facet_tris[(module, facet)])

    def edge_nodes(self, module, a, b):
        return np.unique(self.edge_segs[(module, min(a, b), max(a, b))])

    line_key = SweptMesh.line_key
    line_nodes = SweptMesh.line_nodes

    def band_nodes(self, module, facet, p0, p1, width):
        n = np.unique(self.facet_tris[(module, facet)]); X = self.nodes[n]
        a, b = np.asarray(p0, float), np.asarray(p1, float); d = b - a
        tt = np.clip(((X - a) @ d) / max(d @ d, 1e-30), 0.0, 1.0)
        near = n[np.linalg.norm(X - (a + tt[:, None] * d), axis=1) <= width / 2.0]
        if len(near) == 0:
            raise ValueError(f"no node of facet {facet} of module {module} within {width / 2:g} mm of the support line")
        return near

    def surface_tris(self):
        tris, tags = [], []
        for (m, f), tr in self.facet_tris.items():
            tris.append(tr)
            tags.append(np.repeat([[m, f]], len(tr), axis=0))
        return np.vstack(tris), np.vstack(tags)


def tets_of_hexes(X, H, NM=None, canon=None):
    """The TET10 of a column Hex20 mesh (nodes X, hexes H in VTK order, the body of every node NM): (nodes, tets (T, 10),
    hex of every tet, mids {(lo, hi): mid node}, the body of every node). The nodes are X and the new diagonal mid nodes; every
    mid node at the midpoint of its edge."""
    H, X = np.asarray(H, int), np.asarray(X, float)
    NM = np.zeros(len(X), int) if NM is None else np.asarray(NM, int)
    mids = {}                                                         # (lo, hi) corner ids -> mid node
    for h in H:
        for a, b, k in _HEX20_EDGES:
            p, q = int(h[a]), int(h[b])
            if p != q:
                mids[(min(p, q), max(p, q))] = int(h[k])
    # the plan diagonal of every column, carried from the bottom hexahedron up through the faces it shares
    bottom = {frozenset(map(int, h[:4])): e for e, h in enumerate(H)}
    above = {}
    for e, h in enumerate(H):
        g = bottom.get(frozenset(map(int, h[4:8])))
        if g is not None and g != e:
            above[e] = g
    has_below = set(above.values())
    pat = -np.ones(len(H), int)

    # ``canon`` (conforming joint, 29 Nov 2026: user "all meshs of the assemblies should be conforming"): the id of a node and of its
    # partner on the touching body made one, so the two faces of a contact pair take the same diagonal; a column whose top face lies
    # on a contact takes its diagonal from that face and carries it down
    cid = (lambda q: int(canon[q])) if canon is not None else (lambda q: int(q))          # noqa: E731

    def rule(f):                                                     # the diagonal through the smallest id of the face f (4 ids)
        f = [cid(q) for q in f]
        return 0 if min(f[0], f[2]) < min(f[1], f[3]) else 1
    for e in range(len(H)):
        if e in has_below or pat[e] >= 0:
            continue
        chain = [e]
        while chain[-1] in above:
            chain.append(above[chain[-1]])
        top = chain[-1]
        if canon is not None and all(cid(H[top, k]) != int(H[top, k]) for k in range(4, 8)) and \
                not all(cid(H[e, k]) != int(H[e, k]) for k in range(4)):   # the face wholly on the contact decides (a wedge at a knife edge
                                                                            # shares two bottom nodes with its top)
            pat[top] = rule([int(x) for x in H[top, 4:8]])               # the top face on the contact: its diagonal, carried down
            for cur, nxt in zip(chain[::-1], chain[-2::-1]):
                d = {int(H[cur, 0]), int(H[cur, 2])} if pat[cur] == 0 else {int(H[cur, 1]), int(H[cur, 3])}
                f = [int(x) for x in H[nxt, 4:8]]
                pat[nxt] = 0 if {f[0], f[2]} == d else 1 if {f[1], f[3]} == d else rule(f)
            continue
        pat[e] = rule([int(x) for x in H[e, :4]])
        cur = e
        while cur in above:
            nxt = above[cur]
            d = {int(H[cur, 4]), int(H[cur, 6])} if pat[cur] == 0 else {int(H[cur, 5]), int(H[cur, 7])}
            f = [int(x) for x in H[nxt, :4]]
            pat[nxt] = 0 if {f[0], f[2]} == d else 1 if {f[1], f[3]} == d else rule(f)
            cur = nxt
    for e in np.where(pat < 0)[0]:
        pat[e] = rule([int(x) for x in H[e, :4]])
    extra, extra_mod = [], []                                        # new mid nodes of the diagonals, and their body

    def mid(p, q):
        key = (min(p, q), max(p, q))
        if key not in mids:
            mids[key] = len(X) + len(extra)
            extra.append(0.5 * (X[p] + X[q])); extra_mod.append(int(NM[p]))
        return mids[key]
    tets, te = [], []
    for e, h in enumerate(H):
        for tri in _PRISMS[int(pat[e])]:
            prism = [h[tri[0]], h[tri[1]], h[tri[2]], h[4 + tri[0]], h[4 + tri[1]], h[4 + tri[2]]]
            for c in _prism_tets(prism):
                if len(set(c)) < 4:
                    continue
                c = list(c)
                P = X[c]
                v6 = float(np.dot(P[1] - P[0], np.cross(P[2] - P[0], P[3] - P[0])))
                if abs(v6) < 1e-9 * max(1.0, float(np.ptp(P, axis=0).max())) ** 3:
                    continue                                             # a sliver of a wedge: no volume
                if v6 < 0:
                    c[1], c[2] = c[2], c[1]
                tets.append(c + [mid(c[a], c[b]) for a, b in _TET10_MIDS]); te.append(e)
    Xall = np.vstack([X] + ([np.asarray(extra)] if extra else []))
    # the TET10 of the solver is straight-sided (elements.jacobians takes the corners), so every mid node sits at the midpoint of
    # its edge: the curved mid nodes of the Hex20 hole walls are put on their chords (the hole a polygon of the element edges)
    for (p_, q_), k in mids.items():
        Xall[k] = 0.5 * (Xall[p_] + Xall[q_])
    return Xall, np.asarray(tets, int), np.asarray(te, int), mids, np.concatenate([NM, np.asarray(extra_mod, int)])


def tet10_of(m, canon=None):
    """The TET10 mesh of the swept Hex20 mesh ``m`` (see above). Raises when a tetrahedron has no volume or the volume of the
    tetrahedra differs from that of the hexahedra by more than the chords of the curved hole walls (0.1 %)."""
    H, X = np.asarray(m.hexes, int), np.asarray(m.nodes, float)
    Xall, T, te, mids, nm_all = tets_of_hexes(X, H, m.node_module, canon=canon)
    tm = np.asarray(m.hex_module)[te]
    # the facet triangles: the faces of the tetrahedra under every facet quad, in the winding of the quad
    faces = set()
    for c in T[:, :4]:
        for f in ((0, 1, 2), (0, 1, 3), (1, 2, 3), (0, 2, 3)):
            faces.add(frozenset(int(c[i]) for i in f))

    def tri6(q8):
        c = [int(x) for x in q8[:4]]
        for opt in (((0, 1, 2), (0, 2, 3)), ((0, 1, 3), (1, 2, 3))):
            tris = [[c[i] for i in tr] for tr in opt if len({c[i] for i in tr}) == 3]
            if tris and all(frozenset(tr) in faces for tr in tris):
                return [tr + [mids[(min(tr[0], tr[1]), max(tr[0], tr[1]))], mids[(min(tr[1], tr[2]), max(tr[1], tr[2]))],
                              mids[(min(tr[2], tr[0]), max(tr[2], tr[0]))]] for tr in tris]
        if len(set(c)) < 3:
            return []
        raise ValueError(f"tet10_of: the face {c} is no pair of tetrahedron faces")
    ft = {}
    for key, Q in m.facet_quads.items():
        rows = [r for q in Q for r in tri6(q)]
        if rows:
            ft[key] = np.asarray(rows, int)
    ties = []
    for tie in m.ties:
        sl = set(int(x) for x in tie["slave"])
        ms = np.asarray([r for q in tie["master_faces"] for r in tri6(q)], int)
        mn = set(int(x) for x in np.unique(tie["master_faces"]))
        wall = sl | mn                                               # a new diagonal on the slave wall: both ends on it, one a slave
        new = [k for (p, q), k in mids.items() if k >= len(X) and p in wall and q in wall and (p in sl or q in sl) and k not in mn]
        ties.append(dict(module=tie["module"], slave=np.asarray(sorted(sl | set(new)), int), master_faces=ms))
    # only the nodes the tetrahedra use (a collapsed edge of a wedge leaves its mid node alone)
    used = np.unique(T)
    new_id = -np.ones(len(Xall), int); new_id[used] = np.arange(len(used))
    ren = lambda a: new_id[np.asarray(a, int)]                       # noqa: E731
    out = SweptTetMesh(Xall[used], nm_all[used], ren(T), np.asarray(tm, int), {k: ren(v) for k, v in ft.items()},
                       {k: ren(v) for k, v in m.edge_segs.items() if (new_id[np.asarray(v)] >= 0).all()},
                       m.solids, m.l_e, dict(m.holes), m.hole_size,
                       [dict(t_, slave=ren([s for s in t_["slave"] if new_id[s] >= 0]), master_faces=ren(t_["master_faces"])) for t_ in ties],
                       n_layers=m.n_layers)
    out.conforming, out.webs, out.sweep, out.tips, out.sweeps = m.conforming, m.webs, m.sweep, m.tips, m.sweeps
    out.geom_tol = getattr(m, "geom_tol", 2e-3)
    from . import elements as el
    from .hex20 import volumes as hex_volumes
    v = el.jacobians(out.nodes, out.tets)[2]                         # the volume of every tetrahedron (straight sides, constant J)
    vh = float(np.sum(hex_volumes(X, H)))                            # the Hex20 volume, its hole walls curved
    Xs = X.copy()                                                    # the Hex20 with straight edges: the same solid as the tetrahedra
    for h in H:
        for a_, b_, k in _HEX20_EDGES:
            Xs[h[k]] = 0.5 * (X[h[a_]] + X[h[b_]])
    vs = float(np.sum(hex_volumes(Xs, H)))
    out.quality = dict(m.quality, tet_vol_min=float(v.min()), tets=int(len(v)), volume_tets=float(v.sum()), volume_hexes=vh,
                       volume_hexes_straight=vs, volume_rel_diff=float(v.sum() / vh - 1.0))
    # the straight-edged hexahedra (hole walls as chords; a warped face is split flat).  Tolerance 1e-4 (was 1e-6; 29 Nov 2026): on the
    # WB2.0 unit with hole_mesh "tri" (the default since the user's "remove the O ring") a wedge at the slanted edge of an inclined plate
    # has one column tilted 3 mm, its side face warped; split flat it changes the total by 1.1e-5 (37 mm3 of 3.24e6, every tetrahedron
    # positive, no face shared by more than two).  A gap or an overlap of an element is orders larger.
    if v.min() <= 0 or abs(v.sum() - vs) > 1e-4 * vs:
        raise ValueError(f"tet10_of: volume of the tetrahedra {v.sum():.9g} vs the straight-edged hexahedra {vs:.9g}, smallest {v.min():.3g} mm3")
    return out


def tie_rows_by_dof(rows):
    """The step-wall ties of ``tie_constraints`` as master-slave rows {slave dof: {master dof: w}} (constraints.build_T)."""
    out = {}
    for s, ms, w in rows:
        for k in range(3):
            row = {}
            for m, v in zip(ms, w):
                if abs(v) > 1e-14:
                    row[3 * int(m) + k] = row.get(3 * int(m) + k, 0.0) + float(v)
            out[3 * int(s) + k] = row
    return out


def _quad8_invert(P2, q, iters=30):
    """Parent coordinates (xi, eta) of the plan point q (2,) in the planar quad8/quad9 with nodes P2 (k, 2) (Newton)."""
    xi = np.zeros(2)
    if len(P2) == 9:
        from .hex27 import quad9_shape as qshape
    else:
        from .hex20 import quad8_shape as qshape
    for _ in range(iters):
        N, dN = qshape(xi[None])
        r = N[0] @ P2 - q
        J = P2.T @ dN[0]                                                 # (2, 2)
        try:
            step = np.linalg.solve(J, -r)
        except np.linalg.LinAlgError:
            return None
        xi = xi + step
        if np.linalg.norm(step) < 1e-13:
            break
    return xi


def quad_tie_rows(mesh, by_index, pair, tol=1e-6):
    """Node-to-surface tie rows of one touching facet pair (i, fi, j, fj) on the swept Hex20/Hex27 mesh, the quad8/quad9
    counterpart of constraints.tie_rows: the facet of the module with the larger index is the slave, every slave node is
    written by the shape functions of the master quad under it, a slave node outside the master facet (partial overlap)
    stays free and counts as a miss.  Returns ({slave dof: {master dof: w}}, info)."""
    from .hex20 import quad8_shape
    from .hex27 import quad9_shape
    from .constraints import _frame
    i, fi, j, fj = (int(v) for v in pair)
    if frozenset((i, j)) in getattr(mesh, "conforming", ()):          # a web meshed with its module: shared nodes, nothing to tie
        return {}, dict(slave_nodes=0, misses=0, pair=(i, fi, j, fj), conforming=True)
    q_i, q_j = mesh.facet_quads[(i, fi)], mesh.facet_quads[(j, fj)]
    if i > j:
        s_nodes, m_quads, normal, o = np.unique(q_i), q_j, by_index[i]["normals"][fi], by_index[i]["centroids"][fi]
    else:
        s_nodes, m_quads, normal, o = np.unique(q_j), q_i, by_index[j]["normals"][fj], by_index[j]["centroids"][fj]
    nq = m_quads.shape[1]
    qshape = quad9_shape if nq == 9 else quad8_shape
    e1, e2, n = _frame(np.asarray(normal, float))
    X = mesh.nodes
    P2 = np.stack([(X[m_quads] - o) @ e1, (X[m_quads] - o) @ e2], axis=2)          # (n_q, nq, 2)
    lo, hi = P2.min(axis=1), P2.max(axis=1)
    size = float(np.sqrt(np.prod(hi - lo, axis=1)).max())
    eps = 1e-6 * max(size, 1.0)
    rows, off_plane, misses = {}, 0.0, 0
    for P in s_nodes:
        p = X[P] - o
        off_plane = max(off_plane, abs(p @ n))
        q = np.array([p @ e1, p @ e2])
        cand = np.flatnonzero((lo[:, 0] - eps <= q[0]) & (hi[:, 0] + eps >= q[0]) & (lo[:, 1] - eps <= q[1]) & (hi[:, 1] + eps >= q[1]))
        best = None
        for k in cand:
            xi = _quad8_invert(P2[k], q)
            if xi is None:
                continue
            out_ = float(np.abs(xi).max())
            if best is None or out_ < best[0]:
                best = (out_, k, xi)
        if best is None or best[0] > 1 + 1e-6:
            misses += 1
            continue
        N = qshape(np.clip(best[2], -1, 1)[None])[0][0]
        masters = m_quads[best[1]]
        for c in range(3):
            row = {}
            for a in range(nq):
                if abs(N[a]) > 1e-12:
                    row[3 * int(masters[a]) + c] = row.get(3 * int(masters[a]) + c, 0.0) + float(N[a])
            rows[3 * int(P) + c] = row
    if off_plane > max(tol * max(1.0, size), float(getattr(mesh, "geom_tol", 0.0))):    # the facets agree to the mesh's geom_tol, as in
        raise ValueError(f"interface ({i},{fi})-({j},{fj}) is not coincident: {off_plane:.3g} mm off the plane")   # constraints.tie_rows (27 Nov 2026)
    return rows, dict(slave_nodes=len(s_nodes), misses=misses, pair=(i, fi, j, fj))


def reduction(n_nodes, rows, fixed_dofs):
    """T (3N x n_r) with u = T u_r: the slave dofs of the ties written by their masters, the fixed dofs dropped;
    returns T and the retained dof indices."""
    import scipy.sparse as sp
    n = 3 * n_nodes
    slave_dofs = np.array([3 * s + k for s, _, _ in rows for k in range(3)], dtype=int)
    gone = np.zeros(n, dtype=bool)
    gone[slave_dofs] = True
    gone[np.asarray(fixed_dofs, dtype=int)] = True
    keep = np.flatnonzero(~gone)
    col = -np.ones(n, dtype=int)
    col[keep] = np.arange(len(keep))
    r_, c_, v_ = [keep], [np.arange(len(keep))], [np.ones(len(keep))]
    for s, ms, w in rows:
        for k in range(3):
            cm = col[3 * ms + k]
            ok = cm >= 0                                              # a fixed master dof contributes zero
            r_.append(np.full(ok.sum(), 3 * s + k)); c_.append(cm[ok]); v_.append(w[ok])
    T = sp.csr_matrix((np.concatenate(v_), (np.concatenate(r_), np.concatenate(c_))), shape=(n, len(keep)))
    return T, keep


#: the six sub-triangles of a quad8 face (VTK order: corners 0-3, mid-edge nodes 4 = 0-1, 5 = 1-2, 6 = 2-3, 7 = 3-0), in its winding
_QSUB = ((0, 4, 7), (4, 1, 5), (5, 2, 6), (6, 3, 7), (4, 5, 7), (5, 6, 7))
#: the eight sub-triangles of a quad9 face radiating from the face-centre node 8, in its outward winding
_Q9SUB = ((8, 0, 4), (8, 4, 1), (8, 1, 5), (8, 5, 2), (8, 2, 6), (8, 6, 3), (8, 3, 7), (8, 7, 0))
_QEDGES = ((0, 4), (4, 1), (1, 5), (5, 2), (2, 6), (6, 3), (3, 7), (7, 0))


def skin_of_swept(mesh):
    """Display skin of a swept Hex20/Hex27 mesh in the form of ``run.skin_of`` (the setup page draws it the same way):
    surface nodes only, every outward quad8 (6 triangles) or quad9 (8 triangles) face through its quadratic nodes, the
    element edges corner to mid-edge node to corner, all tagged by module and facet (hole walls are facets n_faces + k)."""
    tris, tags, melist, metags = [], [], [], []
    for (m, fi), q in mesh.facet_quads.items():
        sub = _Q9SUB if q.shape[1] == 9 else _QSUB
        for a, b, c in sub:
            tris.append(q[:, [a, b, c]]); tags.append(np.repeat([[m, fi]], len(q), axis=0))
        for a, b in _QEDGES:
            melist.append(q[:, [a, b]]); metags.append(np.repeat([[m, fi]], len(q), axis=0))
    tris, tags = np.vstack(tris), np.vstack(tags)
    mesh_edges, metags = np.vstack(melist), np.vstack(metags)
    mesh_edges, keep = np.unique(np.sort(mesh_edges, axis=1), axis=0, return_index=True)
    metags = metags[keep]
    used = np.unique(tris.ravel())
    new = -np.ones(len(mesh.nodes), dtype=int)
    new[used] = np.arange(len(used))
    return dict(index=used, nodes=mesh.nodes[used], node_module=mesh.node_module[used], tris=new[tris], tri_module=tags[:, 0],
                tri_facet=tags[:, 1], mesh_edges=new[mesh_edges], mesh_edge_module=metags[:, 0], mesh_edge_facet=metags[:, 1],
                n_faces=int(sum(len(q) for q in mesh.facet_quads.values())))
