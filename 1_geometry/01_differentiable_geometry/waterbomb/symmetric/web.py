"""
Webs of the module: vertical plates on the upper side of the module, inside
the module bounding box, in the two symmetry planes

    xz web   in the plane y = 0, thickness t_xz measured in y
    yz web   in the plane x = 0, thickness t_yz measured in x

alone or crossing, for flat (theta = 0) and curved (theta != 0) modules.

The plate over facets I, II, IV and V, lifted by (0, 0, h), forms a pocket.
Its rim is the edge between facets II and III at c cos(gamma) + h, the fold
line V - U, which rises from c cos(gamma) + h to z_folded + h, and the edge
U - H at z_folded + h.  The cap of the pocket is the surface through the rim
that is horizontal in x, two planes: z = c cos(gamma) + h over |y| <= e_y and
the plane through the fold lines over |y| >= e_y, inclined by theta/2 about x
since tan(theta/2) = (z_folded - c cos(gamma)) / w.  A flat module,
c cos(gamma) = z_folded, has one cap plane, the top of the bounding box.
Each web is the part of the pocket over a strip of the plan, |y| <= t_xz/2 or
|x| <= t_yz/2, both webs the part over the union of the strips.  Floor and cap
are one plane each per facet, so the solid over any plan region is built facet
by facet and its volume is the sum of |P| d(centroid of P) over the clipped
facet polygons P, the depth d = cap - floor being linear on each.

Closed forms on the UR quarter (w = y_folded fold width, z = z_folded,
d_c = c cos(gamma) depth over the central zone, x_V = e_x + c sin(gamma),
x_U = a + e_x, y_U = w + e_y):

    xz web, section in the plane y (s = max(|y| - e_y, 0) / w), a trapezoid
        x_1 = e_x + a s,  x_2 = x_V + (x_U - x_V) s,  z_1 = h + z s,
        z_2 = h + d_c + (z - d_c) s  (the cap)
    yz web, section in the plane x, u = |x| - e_x, L_V = h + d_c, L_U = h + z
        0   <= |x| <= e_x  (0, h) (e_y, h) (y_U, L_U) (e_y, L_V) (0, L_V)
        e_x <= |x| <= x_V  (0, z_II) (e_y, z_II) (y_CU, z_CU) (y_U, L_U) (e_y, L_V) (0, L_V)
        x_V <= |x| <= x_U  (y_FL, cap(y_FL)) (y_CU, z_CU) (y_U, L_U)
    with z_II = h + u cot(gamma), y_CU = e_y + w u / a, z_CU = h + z u / a,
    y_FL = e_y + w (|x| - x_V) / (x_U - x_V).

Derivation and figures: notebooks/wb_web_sandwich.ipynb; checks web_checks.py,
figures web_figures.py, 3D viewer view3d.py.
"""
from collections import Counter

import numpy as np

from .mapping import orient_faces


# ── plan geometry helpers ─────────────────────────────────────────────────────

def _clip_rect(poly, x0, x1, y0, y1):
    """Sutherland-Hodgman clip of a polygon (k x 2) by a rectangle."""
    out = [np.asarray(p, dtype=float) for p in poly]
    for axis, val, keep_hi in ((0, x0, True), (0, x1, False), (1, y0, True), (1, y1, False)):
        if not out:
            break
        inside = (lambda p: p[axis] >= val) if keep_hi else (lambda p: p[axis] <= val)
        src, out = out, []
        for k in range(len(src)):
            P, Q = src[k - 1], src[k]
            if inside(Q):
                if not inside(P):
                    out.append(P + (val - P[axis]) / (Q[axis] - P[axis]) * (Q - P))
                out.append(Q)
            elif inside(P):
                out.append(P + (val - P[axis]) / (Q[axis] - P[axis]) * (Q - P))
    return np.array(out)


def _area_centroid(poly):
    """Signed area and centroid of a planar polygon (k x 2)."""
    x, y = poly[:, 0], poly[:, 1]
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    cr = x * yn - xn * y
    A = cr.sum() / 2.0
    if abs(A) < 1e-300:
        return 0.0, poly.mean(axis=0)
    return A, np.array([((x + xn) * cr).sum(), ((y + yn) * cr).sum()]) / (6.0 * A)


class Web:
    """Mixin: the webs of the module, their sections, volumes and limits."""

    PLANES = ("xz", "yz")

    # ── checks ────────────────────────────────────────────────────────────────

    def _require_pocket(self):
        """The pocket needs the fold line to run outward, x_U > x_V, and a
        positive depth c cos(gamma) over the central zone."""
        if self.a - self.c * self.sg <= 0 or self.c * self.cg <= 0:
            raise ValueError(
                f"no pocket for a webs: the fold line must run outward, a - c sin(gamma) = "
                f"{self.a - self.c * self.sg:.4g}, and c cos(gamma) = {self.c * self.cg:.4g} must be positive"
            )

    def web_t_max(self, plane="xz"):
        """Largest thickness of a web inside the pocket: 2 (y_folded + e_y) for
        the xz web, 2 (a + e_x) for the yz web; both fill the pocket."""
        if plane not in self.PLANES:
            raise ValueError(f"plane must be one of {self.PLANES}")
        return 2.0 * (self.y_folded + self.e_y) if plane == "xz" else 2.0 * (self.a + self.e_x)

    def _check_t(self, plane, t):
        t = 0.0 if t is None else float(t)
        t_max = self.web_t_max(plane)
        if not 0.0 <= t <= t_max * (1.0 + 1e-12):
            raise ValueError(f"t_{plane} = {t:.6g} must lie in [0, {t_max:.6g}]; a thicker web leaves the pocket")
        return min(t, t_max)

    # ── cap and closed forms ──────────────────────────────────────────────────

    def web_cap(self, y):
        """Height of the cap of the pocket at |y| (vectorised): h + c cos(gamma)
        over the central zone, then linear to h + z_folded at |y| = y_U."""
        s = np.clip((np.abs(np.asarray(y, dtype=float)) - self.e_y) / self.y_folded, 0.0, None)
        d_c = self.c * self.cg
        return self.h + d_c + (self.z_folded - d_c) * s

    def web_section_xz(self, y):
        """Pocket section in the plane y (vectorised, |y| <= y_folded + e_y):
        (x_1, x_2, z_1, z_2), the bottom and top half-widths and heights."""
        self._require_pocket()
        y = np.abs(np.asarray(y, dtype=float))
        w = self.y_folded
        if np.any(y > w + self.e_y + 1e-9):
            raise ValueError(f"the pocket ends at |y| = y_folded + e_y = {w + self.e_y:.6g}")
        s = np.clip((y - self.e_y) / w, 0.0, 1.0)
        x_1 = self.e_x + self.a * s
        x_2 = self.e_x + self.c * self.sg + (self.a - self.c * self.sg) * s
        z_1 = self.h + self.z_folded * s
        return x_1, x_2, z_1, self.web_cap(y)

    def web_area_xz(self, y):
        """Area of the pocket section in the plane y, (x_1 + x_2)(z_2 - z_1)."""
        x_1, x_2, z_1, z_2 = self.web_section_xz(y)
        return (x_1 + x_2) * (z_2 - z_1)

    def web_section_yz(self, x):
        """Corners (y, z) of the pocket section in the plane x on the side
        y >= 0, counter-clockwise from the floor: five for 0 <= |x| <= e_x,
        six for e_x <= |x| <= x_V, three for x_V <= |x| <= x_U."""
        self._require_pocket()
        x = abs(float(x))
        e_x, e_y, a = self.e_x, self.e_y, self.a
        w, z, h = self.y_folded, self.z_folded, self.h
        x_V, x_U, y_U = e_x + self.c * self.sg, a + e_x, w + e_y
        L_V, L_U = h + self.c * self.cg, h + z
        if x > x_U + 1e-9:
            raise ValueError(f"the pocket ends at |x| = a + e_x = {x_U:.6g}")
        u = max(x - e_x, 0.0)
        y_CU, z_CU = e_y + w * u / a, h + z * u / a
        if x <= e_x:
            return np.array([[0.0, h], [e_y, h], [y_U, L_U], [e_y, L_V], [0.0, L_V]])
        if x <= x_V:
            z_II = h + u * self.cg / self.sg
            return np.array([[0.0, z_II], [e_y, z_II], [y_CU, z_CU], [y_U, L_U], [e_y, L_V], [0.0, L_V]])
        y_FL = e_y + w * (x - x_V) / (x_U - x_V)
        return np.array([[y_FL, float(self.web_cap(y_FL))], [y_CU, z_CU], [y_U, L_U]])

    def web_area_yz(self, x):
        """Area of the pocket section in the plane x (vectorised), closed form
        with d_c = c cos(gamma): d_c (2 e_y + w) for |x| <= e_x,
        2 e_y (d_c - u cot) + w (d_c - u^2 cot / a) for e_x <= |x| <= x_V with
        u = |x| - e_x, w d_c (x_U - |x|)^2 / (a (x_U - x_V)) for x_V <= |x| <= x_U."""
        self._require_pocket()
        x = np.abs(np.asarray(x, dtype=float))
        e_x, e_y, a = self.e_x, self.e_y, self.a
        w, d_c, cot = self.y_folded, self.c * self.cg, self.cg / self.sg
        x_V, x_U = e_x + self.c * self.sg, a + e_x
        u = np.clip(x - e_x, 0.0, None)
        A_B = 2.0 * e_y * (d_c - u * cot) + w * (d_c - u**2 * cot / a)
        A_C = w * d_c * np.clip(x_U - x, 0.0, None) ** 2 / (a * (x_U - x_V))
        return np.where(x <= e_x, d_c * (2.0 * e_y + w), np.where(x <= x_V, A_B, A_C))

    def web_floor(self, x, y):
        """Height of the pocket floor (upper surface of facets I, II, IV, V) at
        plan point (x, y), nan outside the pocket (vectorised)."""
        self._require_pocket()
        x = np.abs(np.asarray(x, dtype=float))
        y = np.abs(np.asarray(y, dtype=float))
        inside = y <= self.y_folded + self.e_y + 1e-9
        y_c = np.where(inside, y, 0.0)
        x_1, x_2, z_1, z_2 = self.web_section_xz(y_c)
        inside &= x <= x_2 + 1e-9
        # flat over I / IV, linear in x over II / V up to the rim, where floor = cap
        ramp = np.clip((x - x_1) / np.where(x_2 > x_1, x_2 - x_1, 1.0), 0.0, 1.0)
        z = z_1 + (z_2 - z_1) * ramp
        return np.where(inside, z, np.nan)

    def web_volume_xz(self, t_xz):
        """Volume of the xz web (closed form).  With d_c = c cos(gamma),
        p = 2 e_x + c sin(gamma), q = 2a - c sin(gamma), s = (t/2 - e_y) / w:
        t <= 2 e_y: t p d_c;  t > 2 e_y: 2 e_y p d_c + 2 w d_c (p s + (q - p) s^2/2 - q s^3/3)."""
        self._require_pocket()
        t = self._check_t("xz", t_xz)
        p = 2.0 * self.e_x + self.c * self.sg
        q = 2.0 * self.a - self.c * self.sg
        d_c, w, e_y = self.c * self.cg, self.y_folded, self.e_y
        if t <= 2.0 * e_y:
            return t * p * d_c
        s = (t / 2.0 - e_y) / w
        return 2.0 * e_y * p * d_c + 2.0 * w * d_c * (p * s + (q - p) * s**2 / 2.0 - q * s**3 / 3.0)

    def web_volume_yz(self, t_yz):
        """Volume of the yz web (closed form), the integral of web_area_yz over
        |x| <= t / 2 in the three ranges of the section."""
        self._require_pocket()
        t = self._check_t("yz", t_yz)
        e_x, e_y, a = self.e_x, self.e_y, self.a
        w, d_c, cot = self.y_folded, self.c * self.cg, self.cg / self.sg
        x_V, x_U = e_x + self.c * self.sg, a + e_x
        V_A = 2.0 * e_x * d_c * (2.0 * e_y + w)
        if t / 2.0 <= e_x:
            return t * d_c * (2.0 * e_y + w)
        if t / 2.0 <= x_V:
            u = t / 2.0 - e_x
            return V_A + 2.0 * (2.0 * e_y * (d_c * u - u**2 * cot / 2.0) + w * (d_c * u - u**3 * cot / (3.0 * a)))
        U = self.c * self.sg
        V_B = V_A + 2.0 * d_c * U * (e_y + w * (1.0 - U / (3.0 * a)))
        return V_B + 2.0 * w * d_c * ((x_U - x_V) ** 3 - (x_U - t / 2.0) ** 3) / (3.0 * a * (x_U - x_V))

    # ── facet-wise geometry over a plan region ────────────────────────────────

    def pocket_facets(self):
        """Plan polygons (counter-clockwise) of facets I, II, IV and V of the UR
        quarter with the coefficients (f_0, f_x, f_y) of their floor planes
        f = f_0 + f_x x + f_y y (the facet plane lifted by h) and of the cap
        plane over them, (g_0, g_x, g_y)."""
        self._require_pocket()
        e_x, e_y, h, a = self.e_x, self.e_y, self.h, self.a
        w, z, cot = self.y_folded, self.z_folded, self.cg / self.sg
        d_c = self.c * self.cg
        x_V, x_U, y_U = e_x + self.c * self.sg, a + e_x, w + e_y
        b_V = (z - a * cot) / w                      # slope of facet V in y
        cap_mid = (h + d_c, 0.0, 0.0)
        cap_fold = (h + d_c - (z - d_c) * e_y / w, 0.0, (z - d_c) / w)
        return {
            "I": (np.array([[0.0, 0.0], [e_x, 0.0], [e_x, e_y], [0.0, e_y]]), (h, 0.0, 0.0), cap_mid),
            "II": (np.array([[e_x, 0.0], [x_V, 0.0], [x_V, e_y], [e_x, e_y]]), (h - e_x * cot, cot, 0.0), cap_mid),
            "IV": (np.array([[0.0, e_y], [e_x, e_y], [x_U, y_U], [0.0, y_U]]), (h - z * e_y / w, 0.0, z / w), cap_fold),
            "V": (np.array([[e_x, e_y], [x_V, e_y], [x_U, y_U]]), (h - e_x * cot - b_V * e_y, cot, b_V), cap_fold),
        }

    def web_rects(self, t_xz=None, t_yz=None):
        """Quarter plan region of the webs as disjoint rectangles (x0, x1, y0, y1)."""
        t_xz, t_yz = self._check_t("xz", t_xz), self._check_t("yz", t_yz)
        big = 10.0 * (self.a + self.c + self.y_folded + self.e_x + self.e_y)
        rects = []
        if t_xz > 0:
            rects.append((0.0, big, 0.0, t_xz / 2.0))
        if t_yz > 0:
            rects.append((0.0, t_yz / 2.0, t_xz / 2.0, big))
        return rects

    def web_pieces(self, rects):
        """Facet polygons of the UR quarter clipped by the plan rectangles:
        list of (facet, polygon k x 2, floor plane, cap plane), zero areas dropped."""
        scale = (self.a + self.y_folded) ** 2
        pieces = []
        for x0, x1, y0, y1 in rects:
            for name, (poly, floor, cap) in self.pocket_facets().items():
                P = _clip_rect(poly, x0, x1, y0, y1)
                if len(P) >= 3 and abs(_area_centroid(P)[0]) > 1e-12 * scale:
                    pieces.append((name, P, floor, cap))
        return pieces

    def pocket_volume(self, rects):
        """Volume of the pocket over the mirror images of the quarter rectangles
        in the full module: 4 sum |P| d(centroid of P), exact."""
        vol = 0.0
        for _, P, (f0, fx, fy), (g0, gx, gy) in self.web_pieces(rects):
            A, c = _area_centroid(P)
            vol += abs(A) * ((g0 - f0) + (gx - fx) * c[0] + (gy - fy) * c[1])
        return 4.0 * vol

    def web_volume_overlap(self, t_xz, t_yz):
        """Volume of the pocket over |x| <= t_yz / 2, |y| <= t_xz / 2, where the
        two webs cross (facet-wise exact integral)."""
        t_xz, t_yz = self._check_t("xz", t_xz), self._check_t("yz", t_yz)
        if t_xz == 0 or t_yz == 0:
            return 0.0
        return self.pocket_volume([(0.0, t_yz / 2.0, 0.0, t_xz / 2.0)])

    def web_volume(self, t_xz=None, t_yz=None):
        """Volume of the webs of the full module: V_xz + V_yz - V_overlap."""
        t_xz, t_yz = self._check_t("xz", t_xz), self._check_t("yz", t_yz)
        v = self.web_volume_xz(t_xz) if t_xz > 0 else 0.0
        v += self.web_volume_yz(t_yz) if t_yz > 0 else 0.0
        return v - self.web_volume_overlap(t_xz, t_yz)

    def _pocket_solid(self, rects, tol=1e-7):
        """Closed solid of the pocket over the quarter plan rectangles."""
        return self._column_solid(self.web_pieces(rects), tol)

    def _column_solid(self, pieces, tol=1e-7):
        """Closed solid over plan pieces (name, polygon k x 2, bottom plane,
        top plane), planes as (c_0, c_x, c_y): one bottom face and one top face
        per polygon, and a vertical wall on every edge that no other polygon
        shares.  Vertices lying on another polygon's edge are inserted into that
        edge first, so that shared edges match; walls of zero height (where top
        and bottom meet) are welded away."""

        class Snap:
            """Point ids with the tolerance tol: a point within tol of a known
            point (any coordinate) takes its id (grid hash, neighbour cells)."""

            def __init__(self, dim):
                self.pts, self.grid, self.dim = [], {}, dim

            def __call__(self, p):
                p = np.asarray(p, dtype=float)
                cell = tuple(np.floor(p / tol).astype(np.int64))
                for off in np.ndindex(*(3,) * self.dim):
                    for i in self.grid.get(tuple(c + o - 1 for c, o in zip(cell, off)), ()):
                        if np.all(np.abs(self.pts[i] - p) < tol):
                            return i
                self.pts.append(p)
                self.grid.setdefault(cell, []).append(len(self.pts) - 1)
                return len(self.pts) - 1

        vid = Snap(2)
        polys = []
        for _, P, _, _ in pieces:
            loop = []
            for p in P:
                i = vid(p)
                if not loop or loop[-1] != i:
                    loop.append(i)
            if len(loop) > 1 and loop[0] == loop[-1]:
                loop.pop()
            polys.append(loop)
        Q = np.array(vid.pts)

        # T-junctions: vertices on the interior of another polygon's edge
        for k, loop in enumerate(polys):
            out = []
            for i in range(len(loop)):
                a, b = loop[i], loop[(i + 1) % len(loop)]
                out.append(a)
                d = Q[b] - Q[a]
                L2 = d @ d
                r = Q - Q[a]
                t = (r @ d) / L2
                dist = np.abs(d[0] * r[:, 1] - d[1] * r[:, 0]) / np.sqrt(L2)
                on = np.where((t > 1e-9) & (t < 1 - 1e-9) & (dist < tol))[0]
                on = on[(on != a) & (on != b)]
                out += [int(j) for j in on[np.argsort(t[on])]]
            polys[k] = out

        xid = Snap(3)
        plane = lambda c, j: c[0] + c[1] * Q[j, 0] + c[2] * Q[j, 1]
        edges = Counter(frozenset((loop[i], loop[(i + 1) % len(loop)])) for loop in polys for i in range(len(loop)))
        faces, sides = [], {}

        def quad(v):
            v = [x for k, x in enumerate(v) if x != v[k - 1]]               # welded corners
            if len(set(v)) >= 3:
                faces.append(v)

        for loop, (_, _, floor, cap) in zip(polys, pieces):
            if len(loop) < 3:
                continue
            fl = [xid((*Q[j], plane(floor, j))) for j in loop]
            tp = [xid((*Q[j], plane(cap, j))) for j in loop]
            faces += [fl, tp[::-1]]
            n = len(loop)
            for i in range(n):
                e = frozenset((loop[i], loop[(i + 1) % n]))
                if edges[e] == 1:
                    quad([fl[i], fl[(i + 1) % n], tp[(i + 1) % n], tp[i]])
                else:
                    sides.setdefault(e, []).append({loop[i]: (fl[i], tp[i]), loop[(i + 1) % n]: (fl[(i + 1) % n], tp[(i + 1) % n])})
        # a step of the bottom (or of the top) between two pieces along their shared edge
        for e, (A, B) in ((e, v) for e, v in sides.items() if len(v) == 2):
            u, w = tuple(e)
            for k in (0, 1):
                if A[u][k] != B[u][k] or A[w][k] != B[w][k]:
                    quad([A[u][k], A[w][k], B[w][k], B[u][k]])
        X = np.array(xid.pts)
        # vertical edges of walls and steps pass the vertices stacked between their ends
        stacks = {}
        for v, p in enumerate(X):
            stacks.setdefault(vid(p[:2]), []).append(v)
        def fill(face):
            out = []
            for k, a in enumerate(face):
                b = face[(k + 1) % len(face)]
                out.append(a)
                ka, kb = vid(X[a, :2]), vid(X[b, :2])
                if ka == kb and len(stacks[ka]) > 2:
                    z0, z1 = X[a, 2], X[b, 2]
                    mid = [v for v in stacks[ka] if min(z0, z1) + tol < X[v, 2] < max(z0, z1) - tol]
                    out += sorted(mid, key=lambda v: X[v, 2], reverse=z1 < z0)
            return out
        faces = [fill(f) for f in faces]
        return X, orient_faces(X, faces)

    # ── geometry ──────────────────────────────────────────────────────────────

    def build_web(self, t_xz=None, t_yz=None):
        """Build the webs on the UR quarter: the xz web of thickness t_xz, the
        yz web of thickness t_yz, or both (0 or None leaves one out).  Sets
        X_ur_WEB, I_ur_SURFACES_WEB, t_xz, t_yz."""
        self._require_pocket()
        t_xz, t_yz = self._check_t("xz", t_xz), self._check_t("yz", t_yz)
        if t_xz == 0 and t_yz == 0:
            raise ValueError("give a positive t_xz or t_yz")
        self.t_xz, self.t_yz = t_xz, t_yz
        self.X_ur_WEB, self.I_ur_SURFACES_WEB = self._pocket_solid(self.web_rects(t_xz, t_yz))
        return self.X_ur_WEB, self.I_ur_SURFACES_WEB

    def catalogue_web(self, part=0, tol=1e-6):
        """(X, I) of the webs for one catalogue type (E, quarters, halves);
        faces in a mirrored symmetry plane become interior and are dropped."""
        if not hasattr(self, "X_ur_WEB"):
            raise ValueError("no web yet, call build_web(t_xz, t_yz) first")
        _, quarters = self._catalogue_signs(part)
        return self._mirror_mesh(self.X_ur_WEB, self.I_ur_SURFACES_WEB, quarters, tol)

    # ── bolts of the TMSEB stage ──────────────────────────────────────────────

    def web_bolt_heads(self, tol=1e-6):
        """Bolt heads of the TMSEB stage that stand on the upper side and dip
        below the cap, i.e. into the pocket.  Each is a dict with the exit
        point, the unit axis n (out of the upper surface) and x_min, y_min, the
        smallest |x| and |y| the head reaches: the base disc of radius d_head/2
        reaches r sqrt(1 - n_k^2) along k, the head of height h_head leans by
        h_head n_k.  A web of half-thickness below y_min (xz) or x_min (yz)
        leaves the head free.  Requires thick_module_slits_extended_bolts."""
        self._require_pocket()
        if not getattr(self, "bolt_entries", None):
            raise ValueError("no bolts yet, call thick_module_slits_extended_bolts first")
        r, h_head = self.d_head / 2.0, self.h_head
        heads = []
        for k, entry in enumerate(self.bolt_entries):
            for side in ("outer", "inner"):
                base, exit_ = entry[f"c_{side}"], entry[f"c_{side}_proj"]
                n = (exit_ - base) / np.linalg.norm(exit_ - base)
                if n[2] <= tol:                           # exit on the lower side
                    continue
                if exit_[2] - r * np.sqrt(max(0.0, 1.0 - n[2] ** 2)) >= float(self.web_cap(exit_[1])) - tol:
                    continue                              # head stays above the cap
                if abs(exit_[0]) - r > self.a + self.e_x or abs(exit_[1]) - r > self.y_folded + self.e_y:
                    continue                              # head beside the pocket
                reach = {}
                for ax_, name in ((0, "x_min"), (1, "y_min")):
                    s = np.sign(exit_[ax_]) or 1.0
                    reach[name] = max(0.0, abs(exit_[ax_]) - r * np.sqrt(max(0.0, 1.0 - n[ax_] ** 2))
                                      + min(0.0, h_head * n[ax_] * s))
                heads.append({"bolt": k, "side": side, "exit": exit_, "n": n, **reach})
        return heads

    def web_t_bolts(self, plane="xz"):
        """Largest thickness of the web in the plane that leaves every bolt head
        on the upper side free: 2 min(y_min) (xz) or 2 min(x_min) (yz)."""
        heads = self.web_bolt_heads()
        key = {"xz": "y_min", "yz": "x_min"}[plane]
        return 2.0 * min(h[key] for h in heads) if heads else np.inf
