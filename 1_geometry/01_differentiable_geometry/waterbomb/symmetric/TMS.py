"""
Thick Module with Slits (TMS) — mesh intersection geometry and slit computation.
"""
import numpy as np
from itertools import product

from .. import dual as D


class TMS:

    def unit(self, v, eps=1e-6):
        n = D.norm(v)
        if n < eps:
            raise ValueError("Zero-length vector.")
        return v / n

    def tri_normal(self, tri, eps=1e-6):
        tri = D.asarr(tri)
        return self.unit(np.cross(tri[1] - tri[0], tri[2] - tri[0]), eps)

    def point_in_triangle(self, p, tri, eps=1e-6):
        v0, v1, v2 = tri
        u, v = v1 - v0, v2 - v0
        w = p - v0
        uu, uv, vv = np.dot(u, u), np.dot(u, v), np.dot(v, v)
        wu, wv = np.dot(w, u), np.dot(w, v)
        denom = uu * vv - uv * uv
        if abs(denom) < eps:
            return False
        s = (uu * wv - uv * wu) / denom
        t = (vv * wu - uv * wv) / denom
        return (s >= -eps) and (t >= -eps) and (s + t <= 1 + eps)

    def edge_plane_intersections(self, tri, n_plane, p_plane, eps=1e-6):
        pts, edges = [], [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])]
        for a, b in edges:
            da, db = np.dot(n_plane, a - p_plane), np.dot(n_plane, b - p_plane)
            if abs(da) <= eps and abs(db) <= eps:
                pts.extend([a, b])
                continue
            if da * db < -eps:
                t = da / (da - db)
                pts.append(a + t * (b - a))
            if abs(da) <= eps:
                pts.append(a)
            if abs(db) <= eps:
                pts.append(b)
        return pts

    def intersect_triangles_oriented(self, tri_a, tri_b, eps=1e-6, ref_idx=0):
        tri_a, tri_b = map(np.asarray, (tri_a, tri_b))
        nA, nB = self.tri_normal(tri_a), self.tri_normal(tri_b)

        dir_vec = np.cross(nA, nB)
        if D.norm(dir_vec) < eps:
            return None

        cand = (
            self.edge_plane_intersections(tri_a, nB, tri_b[0], eps)
            + self.edge_plane_intersections(tri_b, nA, tri_a[0], eps)
        )

        inside = []
        for p in cand:
            if self.point_in_triangle(p, tri_a, eps) and self.point_in_triangle(p, tri_b, eps):
                if not any(D.norm(p - q) < 1e-6 for q in inside):
                    inside.append(p)

        if len(inside) < 2:
            return None

        inside.sort(key=lambda x: np.dot(x, dir_vec))
        p0, p1 = inside[0], inside[-1]

        if D.norm(p0 - tri_a[ref_idx]) > D.norm(p1 - tri_a[ref_idx]):
            p0, p1 = p1, p0

        return p0, p1

    def compute_mesh_intersections(
        self, points_a, conn_a, points_b, conn_b,
        *, eps=1e-6, global_ref_direction=None, factor=1.0
    ):
        points_a = D.asarr(points_a)
        points_b = D.asarr(points_b)
        conn_a = np.asarray(conn_a, dtype=np.uint32)
        conn_b = np.asarray(conn_b, dtype=np.uint32)

        segs_a, segs_b, dirs, all_seg_pts = [], [], [], []
        ref_dir = self.unit(global_ref_direction) if global_ref_direction is not None else None

        for ia, ib in product(range(len(conn_a)), range(len(conn_b))):
            seg = self.intersect_triangles_oriented(
                points_a[conn_a[ia]], points_b[conn_b[ib]], eps
            )
            if seg is None:
                continue

            p0, p1 = seg
            v = p1 - p0
            if D.norm(v) < eps:
                continue
            d = self.unit(v)

            if ref_dir is None:
                ref_dir = d

            if np.dot(d, ref_dir) > 0:
                d = -d
                p0, p1 = p1, p0

            p_end = p0 + factor * (p1 - p0)

            dist_a = abs(np.dot(p0 - points_a[conn_a[ia, 0]], self.tri_normal(points_a[conn_a[ia]])))
            dist_b = abs(np.dot(p0 - points_b[conn_b[ib, 0]], self.tri_normal(points_b[conn_b[ib]])))
            (segs_a if dist_a <= dist_b else segs_b).append((p0, p_end))

            dirs.append(d)
            all_seg_pts.extend((p0, p_end))

        seg_points_array = D.asarr(all_seg_pts)
        return seg_points_array, D.asarr(dirs)

    def slit_lambdas(self):
        """Parameters of the eight plane-edge intersections that bound the slit
        (02_JP_Geometry, Sec. interlocking joint): the edge D -> U (W -> U here) of
        the lower and of the upper interface facet of each module against the
        planes of the lower and the upper interface facet of the other module,
        lambda = n . (P - A) / n . (B - A)."""
        tri = lambda X, up: X[[0, 1, 2]] if up else X[[3, 4, 5]]
        lam = []
        for Xa, Xb in ((self.X_slit_i, self.X_slit_j), (self.X_slit_j, self.X_slit_i)):
            for up_e in (False, True):
                A, B = tri(Xa, up_e)[1], tri(Xa, up_e)[2]
                for up_p in (False, True):
                    T = tri(Xb, up_p)
                    n = np.cross(T[1] - T[0], T[2] - T[0])
                    den = n @ (B - A)
                    lam.append(np.inf if abs(den) < 1e-12 else float(n @ (T[0] - A) / den))
        return np.array(lam)

    def check_slit(self, tol=1e-9, collect=None):
        """Raise ValueError unless the slit is valid: the four pairs of interface
        facets (lower and upper facet of the module against lower and upper facet
        of its diagonal neighbour) intersect inside both triangles, and every
        plane-edge intersection lies on its edge, 0 <= lambda <= 1. With a list
        ``collect`` every violation is appended to it instead, one per point."""
        n_seg = len(self.X_slit_points) // 2
        if n_seg != 4:
            msg = (f"TMS slit not valid: {n_seg} of the 4 pairs of interface facets intersect inside both "
                   f"facets, so the neighbours do not interlock (change a, b, c, gamma, e_x, e_y or h)")
            if collect is None:
                raise ValueError(msg)
            collect.append(msg)
            return
        lam = self.slit_lambdas()
        bad = np.where((lam < -tol) | (lam > 1 + tol))[0]
        if len(bad):
            if collect is None:
                raise ValueError(
                    "TMS slit not valid: the plane-edge intersections " + ", ".join(f"lambda_{k + 1} = {lam[k]:.4f}" for k in bad)
                    + " leave their edges D-U, 0 <= lambda <= 1 (change a, b, c, gamma, e_x, e_y or h)")
            collect.extend(f"TMS slit: lambda_{k + 1} = {lam[k]:.4f} leaves its edge D-U, 0 <= lambda <= 1" for k in bad)

    def thick_module_slits(self, factor=0.5):
        """Compute slit intersection points between mirrored upper/lower nodes."""
        self.X_slit_i = np.array(
            [
                self.V_ur + self.h_vector,
                self.W_ur + self.h_vector,
                self.U_ur + self.h_vector,
                self.V_ur,
                self.W_ur,
                self.U_ur,
            ]
        )
        self.X_slit_i = D.asarr(self.X_slit_i)

        self.X_slit_j = (self.X_slit_i * self.s_ll) @ self.R_x.T + self.s_h_ij

        self.I_slit_i = np.array([[3, 4, 5], [0, 1, 2]])
        self.I_slit_j = np.array([[3, 4, 5], [0, 1, 2]])

        self.X_slit_points, dirs = self.compute_mesh_intersections(
            self.X_slit_i, self.I_slit_i,
            self.X_slit_j, self.I_slit_j,
            factor=factor,                                  # was 0.5, which ignored the argument (fixed 28 Nov 2026)
        )
        if not D.has_dual(self.X_slit_points):        # a Dual run follows a checked float run (derivatives.py)
            self.check_slit()

        self.X_slit = self.X_slit_points + self.e_x_y_vector
        self.X_ur_TMS = np.vstack(
            [self.X_ur_TM, self.X_slit[0], self.X_slit[1], self.X_slit[3], self.X_slit[4:]]
        )

        self.I_ur_SURFACES_TMS = self.I_ur_SURFACES_TM.copy()
        self.I_ur_SURFACES_TMS[4] = [1, 4, 5, 26]
        self.I_ur_SURFACES_TMS[5] = [2, 5, 26, 25, 24]
        self.I_ur_SURFACES_TMS[12] = [17, 14, 27, 28, 30, 29, 13]
        self.I_ur_SURFACES_TMS[20] = [14, 2, 24, 27]
        self.I_ur_SURFACES_TMS.append([27, 24, 25, 28])
        self.I_ur_SURFACES_TMS.append([25, 26, 30, 28])
        self.I_ur_SURFACES_TMS.append([26, 1, 29, 30])
        self.I_ur_SURFACES_TMS.append([1, 13, 29])
