"""
Thick Module with Slits Extended - Bolts (TMSEB) — extends TMSE.
"""
import numpy as np
import k3d

from .mapping import newell_normal
from .. import dual as D


def _next_distinct(pts, i, step, tol=1e-9):
    """Unit direction from ``pts[i]`` to the next DISTINCT vertex, walking in
    direction *step* (+1 forward, -1 backward) around the polygon.

    Two corners of a facet merge when a slit is closed, because ``e_x`` and
    ``e_y`` are in-plane shifts and setting one to zero removes the strip it
    opens without touching the fold.  The edge to the merged vertex then has
    zero length and no direction, while the polygon still has a well-defined
    corner there.  Walking on to the next distinct vertex recovers it.
    """
    n = len(pts)
    for k in range(1, n):
        v = pts[(i + step * k) % n] - pts[i]
        nv = D.norm(v)
        if nv > tol:
            return v / nv
    raise ValueError("facet has no two distinct vertices")


class TMSEB:

    def _pierce_face(self, origin, direction, faces, nodes, t_min=None):
        """First face pierced by the ray origin + t·direction (t > t_min,
        default 0.1·h): smallest t whose face POLYGON contains the
        intersection point.  Returns (t_hit, point) or None — the exact
        projection of a bolt centre onto the surface it exits through."""
        t_min = 0.1 * self.h if t_min is None else t_min
        direction = D.asarr(direction)
        direction = direction / D.norm(direction)
        best = None
        for f in faces:
            pts = D.asarr([nodes[j] for j in f])
            # Newell over every edge: a face whose first and last vertices are
            # collinear with pts[0] still has a normal, and only a face that
            # has genuinely collapsed reports none
            n = newell_normal(pts)
            nn = D.norm(n)
            if nn < 1e-12:
                continue
            n /= nn
            denom = direction @ n
            if abs(denom) < 1e-8:
                continue
            t = ((pts[0] - origin) @ n) / denom
            if t < t_min or (best is not None and t >= best[0]):
                continue
            x = origin + t * direction
            e1 = _next_distinct(pts, 0, +1)
            e2 = np.cross(n, e1)
            px, py = D.primal((pts - pts[0]) @ e1), D.primal((pts - pts[0]) @ e2)
            if self._polygon_contains(px, py,
                                      D.primal((x - pts[0]) @ e1), D.primal((x - pts[0]) @ e2)):
                best = (t, x)
        return best

    def bolt_clearance(self, p, tol=1e-6):
        """The facet of the TMSE that holds the point p, its coplanar faces
        taken together, and the distance from p to the boundary edges of that
        facet: (face ids, distance), or None when no face holds p."""
        nodes = np.asarray(self.X_ur_TMSE, float)
        faces = self.I_ur_SURFACES_TMSE
        unit, edge_faces = [], {}
        for k, f in enumerate(faces):
            n = newell_normal(nodes[list(f)])
            L = np.linalg.norm(n)
            unit.append(n / L if L > 1e-12 else n)
            for i in range(len(f)):
                edge_faces.setdefault(frozenset((f[i], f[(i + 1) % len(f)])), []).append(k)

        def holds(k):
            P = nodes[list(faces[k])]
            n = unit[k]
            if abs(n @ (p - P.mean(axis=0))) > tol:
                return False
            e1 = P[1] - P[0]
            e1 = e1 / (np.linalg.norm(e1) or 1.0)
            e2 = np.cross(n, e1)
            Q = np.c_[(P - p) @ e1, (P - p) @ e2]
            a = np.arctan2(Q[:, 1], Q[:, 0])
            d = (np.diff(np.r_[a, a[0]]) + np.pi) % (2 * np.pi) - np.pi
            return abs(d.sum()) > np.pi

        start = [k for k in range(len(faces)) if holds(k)]
        if not start:
            return None
        n0 = unit[start[0]]
        facet, todo = set(start), list(start)
        while todo:                                               # coplanar neighbours: the same facet
            f = faces[todo.pop()]
            for i in range(len(f)):
                for o in edge_faces[frozenset((f[i], f[(i + 1) % len(f)]))]:
                    if o not in facet and abs(abs(unit[o] @ n0) - 1.0) < 1e-9 \
                            and abs(unit[o] @ (nodes[faces[o][0]] - p)) < tol:
                        facet.add(o)
                        todo.append(o)
        dist = np.inf
        for k in facet:
            f = faces[k]
            for i in range(len(f)):
                a, b = f[i], f[(i + 1) % len(f)]
                if all(o in facet for o in edge_faces[frozenset((a, b))]):
                    continue                                       # inner edge of the facet
                A, B = nodes[a], nodes[b]
                if np.linalg.norm(B - A) < 1e-9:
                    continue
                s = np.clip((p - A) @ (B - A) / ((B - A) @ (B - A)), 0.0, 1.0)
                dist = min(dist, float(np.linalg.norm(p - (A + s * (B - A)))))
        return sorted(facet), dist

    def check_bolts(self, tol=1e-6, collect=None):
        """Raise ValueError unless every bolt lies inside the module: its centre
        and its exits on the opposite surface, of this module and of the
        neighbour's flap, each lie on one facet with the head radius d_head/2
        clear of the facet boundary; the centre keeps the edge distance e_b to
        the two edges of its reference corner; no two bolt heads overlap. With
        d_min set, the edge of both holes also keeps d_min to the whole border of the facet. With a list
        ``collect`` every violation is appended to it instead of the first one raised."""
        def fail(msg):
            if collect is None:
                raise ValueError(msg)
            collect.append(msg)
        r = 0.5 * self.d_head
        for k, e in enumerate(self.bolt_entries):
            where = f"TMSEB bolt {k} (node {e['ref_node']}, facet {e['facet_id']})"
            for key, label in (("c_outer", "centre"), ("c_outer_proj", "exit on the opposite surface"),
                               ("c_inner", "centre of the neighbour's bolt"),
                               ("c_inner_proj", "exit of the neighbour's bolt")):
                hold = self.bolt_clearance(e[key])
                if hold is None:
                    fail(f"{where}: the {label} lies on no facet of the module (change e_b, d1, d2)")
                    continue
                if hold[1] < r - tol:
                    fail(f"{where}: the {label} lies {hold[1]:.1f} mm from the edge of its facet, less than the head "
                         f"radius d_head/2 = {r:.1f} mm, so the bolt leaves the facet (change e_b, d1, d2 or d_b)")
            # d_min, the concrete cover of the paper: the edge of the hole, radius d_b/2, keeps it to the whole border of the facet, fold lines included
            d_min = getattr(self, "d_min", None)
            if d_min is not None:
                for key, label in (("c_outer", "hole"), ("c_inner", "hole of the neighbour's bolt")):
                    hold = self.bolt_clearance(e[key])
                    if hold is None:
                        continue
                    cover = hold[1] - 0.5 * self.d_b
                    if cover < d_min - tol:
                        fail(f"{where}: the {label} lies {cover:.1f} mm from the border of its facet, less than "
                             f"the minimum edge distance d_min = {d_min:.1f} mm (change d1, d2)")
            q = e["c_outer"] - e["x_ref"]
            for v, name in ((e["v1"], "first"), (e["v2"], "second")):
                d = float(np.linalg.norm(q - (q @ v) * v))
                if d < e["e_b"] - tol:
                    fail(f"{where}: the centre lies {d:.1f} mm from the {name} edge of its reference "
                         f"corner, less than the edge distance e_b = {e['e_b']:.1f} mm (raise d1, d2)")
        C = [(k, key, e[key]) for k, e in enumerate(self.bolt_entries) for key in ("c_outer", "c_inner")]
        for i in range(len(C)):
            for j in range(i + 1, len(C)):
                d = float(np.linalg.norm(C[i][2] - C[j][2]))
                if d < self.d_head - tol:
                    fail(f"TMSEB bolts {C[i][0]} and {C[j][0]}: the centres lie {d:.1f} mm apart, less "
                         f"than the head diameter d_head = {self.d_head:.1f} mm (change e_b, d1, d2)")

    def _flap_involution(self, p):
        """T: a point of this module's flap in the frame of the neighbour
        it is bolted to (T is its own inverse), so c_inner = T(c_outer)."""
        return (
            self.rotate_point(p * self.s_ll, self.R_x, self.e_x_y_vector * self.s_ll)
            + self.s_h_ij + 2 * self.e_x_y_vector
        )

    def thick_module_slits_extended_bolts(self, bolt_config=None, e_b=None,
                                          d1=None, d2=None, collect=None):
        """Compute bolt positions for each entry in bolt_config.

        Every parameter defaults to the value given to the WaterbombModule
        constructor (bolt_config, e_b, d1, d2).

        Parameters
        ----------
        bolt_config : list of [ref_node_id, facet_id, proj_sign] or
            [ref_node_id, facet_id, proj_sign, e_b, d1, d2] — the long form
            shifts THAT bolt alone (any of the three may be None to keep
            the global value)
        e_b  : edge distance from the reference corner to the bolt centre
        d1, d2 : offsets along the two edge unit vectors (v1, v2)
        collect : None (raise at the first bolt that cannot be placed) or a list:
            every bolt that cannot be placed is appended to it and left out, then
            the checks of the others are appended as well (check_bolts)
        """
        def fail(msg):
            if collect is None:
                raise ValueError(msg)
            collect.append(msg)
        bolt_config = bolt_config if bolt_config is not None else self.bolt_config
        e_b = e_b if e_b is not None else self.e_b
        d1 = d1 if d1 is not None else self.d1
        d2 = d2 if d2 is not None else self.d2
        nodes = self.X_ur_TMSE
        faces = self.I_ur_SURFACES_TMSE
        self.bolt_entries = []
        self.X_ur_TMSEB = self.X_ur_TMSE.copy()
        self.I_ur_SURFACES_TMSEB = list(self.I_ur_SURFACES_TMSE)

        for k_b, entry in enumerate(bolt_config):
            ref_node_id, facet_id, sign = entry[:3]
            # per-bolt positioning overrides (long-form entries)
            extra = list(entry[3:]) + [None] * (3 - len(entry[3:]))
            e_b_i = extra[0] if extra[0] is not None else e_b
            d1_i  = extra[1] if extra[1] is not None else d1
            d2_i  = extra[2] if extra[2] is not None else d2

            face  = list(faces[facet_id])
            pts   = D.asarr([nodes[i] for i in face])
            i     = face.index(ref_node_id)
            x_ref = pts[i]
            # the two edges leaving the reference corner; a closed slit
            # merges the next vertex into x_ref, so step past any repeat
            v1    = _next_distinct(pts, i, -1)
            v2    = _next_distinct(pts, i, +1)
            phi   = np.arccos(np.clip(np.dot(v1, v2), -1.0, 1.0))
            if np.sin(phi / 2) < 1e-9:
                fail(
                    f"TMSEB bolt {k_b} (node {ref_node_id}, facet {facet_id}): the two edges at node "
                    f"{ref_node_id} are parallel, so the corner has no "
                    f"bisector to set the edge distance along"
                )
                continue
            b     = v1 + v2;  b = b / D.norm(b)
            c_outer = x_ref + (e_b_i / np.sin(phi / 2)) * b + d1_i * v1 + d2_i * v2

            # facet normal — the bolt axis is PERPENDICULAR to the facet
            n = newell_normal(pts);  n = n / D.norm(n)

            # exit on the module's own free surface: project c_outer along
            # the facet normal onto the face the ray actually pierces
            hit = self._pierce_face(c_outer, sign * n, faces, nodes)
            if hit is None:
                fail(
                    f"TMSEB bolt {k_b} (node {ref_node_id}, facet {facet_id}): the perpendicular "
                    f"axis pierces no opposite face — move the bolt "
                    f"(e_b / d1 / d2)"
                )
                continue
            c_outer_proj = hit[1]

            # transform outer points to inner module
            _transform = self._flap_involution

            # the neighbour's flap bolt piercing THIS module: interface and
            # axis direction come from the involution T, but the exit is the
            # projection of c_inner through THIS module's own plate — the two
            # plates differ in thickness along the axis, so mirroring
            # T(c_outer_proj) through c_inner would land inside/outside the
            # free surface
            c_inner = _transform(c_outer)
            u_inner = _transform(c_outer_proj) - c_inner
            u_inner = u_inner / D.norm(u_inner)
            hit = (self._pierce_face(c_inner, -u_inner, faces, nodes)
                   or self._pierce_face(c_inner, u_inner, faces, nodes))
            if hit is None:
                fail(
                    f"TMSEB bolt {k_b} (node {ref_node_id}, facet {facet_id}), the neighbour's bolt: the perpendicular axis pierces "
                    f"no face of the module — move the bolt (e_b / d1 / d2)"
                )
                continue
            c_inner_proj = hit[1]

            # far exits (through the OTHER module of the connection) via the
            # involution: T maps the neighbour's plate onto this module's, so
            # each far exit is the image of the other side's projected exit
            c_outer_far = _transform(c_inner_proj)
            c_inner_far = _transform(c_outer_proj)

            self.bolt_entries.append({
                "c_outer":      c_outer,
                "c_outer_proj": c_outer_proj,
                "c_outer_far":  c_outer_far,
                "c_inner":      c_inner,
                "c_inner_proj": c_inner_proj,
                "c_inner_far":  c_inner_far,
                "facet_pts":    pts,
                "facet_id": facet_id, "ref_node": ref_node_id, "x_ref": x_ref,
                "v1": v1, "v2": v2,               # edge unit vectors at x_ref
                "e_b": e_b_i, "d1": d1_i, "d2": d2_i,
            })
            self.X_ur_TMSEB = np.vstack(
                [self.X_ur_TMSEB, c_outer, c_outer_proj, c_inner, c_inner_proj]
            )
        if D.has_dual(self.X_ur_TMSEB):                  # a Dual run follows a checked float run (derivatives.py)
            return
        if collect is None:
            self.check_bolts()
        else:
            self.check_bolts(collect=collect)

    def plot_TMSEB(self, show_point_labels=False, show_facet_labels=False,
                   surface_opacity=1, point_size=5):
        """Plot the TMSEB surface together with all computed bolt positions."""
        plot = self.plot_surfaces(
            [
                [self.X_ur_TMSEB, self.I_ur_SURFACES_TMSEB,
                 {"name": "TMSEB", "point_color": 0xff4444, "surface_color": 0x4488ff}],
            ],
            show_point_labels=show_point_labels,
            show_facet_labels=show_facet_labels,
            surface_opacity=surface_opacity,
            point_size=point_size,
        )

        for entry in self.bolt_entries:
            c_o  = entry["c_outer"]
            c_op = entry["c_outer_proj"]
            c_i  = entry["c_inner"]
            c_ip = entry["c_inner_proj"]
            pts  = entry["facet_pts"]

            # highlighted facet outline
            loop = np.vstack([pts, pts[0]]).astype(np.float32)
            plot += k3d.line(loop, color=0x4488ff, width=1.5)
            # bolt points
            plot += k3d.points(c_o.reshape(1, 3).astype(np.float32),   point_size=point_size, color=0xff0000)
            plot += k3d.points(c_op.reshape(1, 3).astype(np.float32),  point_size=point_size, color=0xffff00)
            plot += k3d.points(c_i.reshape(1, 3).astype(np.float32),   point_size=point_size, color=0x00ff00)
            plot += k3d.points(c_ip.reshape(1, 3).astype(np.float32),  point_size=point_size, color=0x00ffff)
            # bolt shaft lines
            plot += k3d.line(np.vstack([c_o,  c_op]).astype(np.float32), color=0xff8800, width=1.0)
            plot += k3d.line(np.vstack([c_i,  c_ip]).astype(np.float32), color=0x00ff88, width=1.0)

        return plot

