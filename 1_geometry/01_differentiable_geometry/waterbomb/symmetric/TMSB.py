"""
Thick Module with Slits - Bolts (TMSB) — the TMS module with bolts.

The TMS plates end at the slits as cut, so the TMSEB bolt positions (on
the TMSE facets: bolt_config, e_b, d1, d2) may lie on the slit extension,
where TMS has no plate.  TMSB therefore places its own bolts: every
TMSEB bolt axis is moved, in its plane, into the contact region of the
two TMS plates it joins (this module's plate ∩ the neighbour's plate
mapped by the flap involution T), to the point nearest its TMSEB
position that lies at least e_b from every border of that region.  A
TMSEB bolt already that far inside stays where it is.  d1 / d2 play no
part.  The axis direction (normal to the plate), the exits through both
plates and the pairing c_inner = T(c_outer) are recomputed as in TMSEB.

The TMSB positions are kept in bolt_entries_TMSB, apart from the TMSEB
bolt_entries, so TMSEB is unaffected.  TMSB is the TMS surface plus these
bolt points, built like X_ur_TMSEB on X_ur_TMSE.
"""
import numpy as np

from .mapping import newell_normal
from .TMSEB import _next_distinct

_AXES = (("c_outer", "c_outer_proj"), ("c_inner", "c_inner_proj"))


class TMSB:

    def _on_face(self, p, faces, nodes, tol):
        """True when *p* lies in the plane (within *tol*) and inside the
        polygon of one of *faces*."""
        return self._face_containing(p, faces, nodes, tol) is not None

    def _face_containing(self, p, faces, nodes, tol):
        """Index of the first of *faces* whose plane (within *tol*) and
        polygon contain *p*, or None."""
        for fi, f in enumerate(faces):
            pts = np.asarray([nodes[j] for j in f], dtype=float)
            n = newell_normal(pts)
            nn = np.linalg.norm(n)
            if nn < 1e-12:
                continue
            n /= nn
            if abs((p - pts[0]) @ n) > tol:
                continue
            e1 = _next_distinct(pts, 0, +1)
            e2 = np.cross(n, e1)
            px, py = (pts - pts[0]) @ e1, (pts - pts[0]) @ e2
            if self._polygon_contains(px, py, (p - pts[0]) @ e1, (p - pts[0]) @ e2):
                return fi
        return None

    @staticmethod
    def _coplanar_face(p, faces, nodes, tol=1e-6):
        """(points, unit normal) of the face whose plane holds *p* and whose
        polygon is nearest to it — the plate the TMSEB bolt point belongs
        to, also when the point lies beyond the TMS plate edge."""
        from shapely.geometry import Point, Polygon
        best = None
        for f in faces:
            pts = np.asarray([nodes[j] for j in f], dtype=float)
            n = newell_normal(pts)
            nn = np.linalg.norm(n)
            if nn < 1e-12:
                continue
            n /= nn
            if abs((p - pts[0]) @ n) > tol:
                continue
            e1 = _next_distinct(pts, 0, +1)
            e2 = np.cross(n, e1)
            d = Polygon((pts - pts[0]) @ np.column_stack([e1, e2])).distance(
                Point((p - pts[0]) @ e1, (p - pts[0]) @ e2))
            if best is None or d < best[0]:
                best = (d, pts, n)
        if best is None:
            raise ValueError(f"no TMS face lies in the plane of the bolt point {p}")
        return best[1], best[2]

    def _tmsb_entry(self, entry, e_b, faces, nodes):
        """The TMSEB bolt *entry* moved into the TMS contact region (see
        the module docstring)."""
        from shapely.geometry import Point, Polygon
        from shapely.ops import nearest_points

        T = self._flap_involution
        A, n = self._coplanar_face(entry["c_outer"], faces, nodes)
        B, _ = self._coplanar_face(entry["c_inner"], faces, nodes)
        o = A[0]
        e1 = _next_distinct(A, 0, +1)
        e2 = np.cross(n, e1)
        to2 = lambda P: (np.atleast_2d(P) - o) @ np.column_stack([e1, e2])
        region = Polygon(to2(A)).intersection(Polygon(to2([T(p) for p in B])))
        inset = region.buffer(-e_b)
        if inset.is_empty:
            raise ValueError(
                f"the TMS plates of the bolt at {entry['c_outer']} overlap in "
                f"a region with no point {e_b} from its border — reduce e_b")
        c2 = Point(*to2(entry["c_outer"])[0])
        q = c2 if inset.contains(c2) else nearest_points(inset, c2)[0]
        c_outer = o + q.x * e1 + q.y * e2

        # the axis keeps its TMSEB direction (normal to the plate, towards
        # this module's free surface); the exits are recomputed as in TMSEB
        u = entry["c_outer_proj"] - entry["c_outer"]
        u /= np.linalg.norm(u)
        hit = self._pierce_face(c_outer, u, faces, nodes)
        if hit is None:
            raise ValueError(f"TMSB bolt at {c_outer}: the axis pierces no opposite face")
        c_outer_proj = hit[1]
        c_inner = T(c_outer)
        u_inner = T(c_outer_proj) - c_inner
        u_inner /= np.linalg.norm(u_inner)
        hit = (self._pierce_face(c_inner, -u_inner, faces, nodes)
               or self._pierce_face(c_inner, u_inner, faces, nodes))
        if hit is None:
            raise ValueError(f"TMSB inner bolt at {c_inner}: the axis pierces no face")
        c_inner_proj = hit[1]
        return dict(entry, c_outer=c_outer, c_outer_proj=c_outer_proj,
                    c_outer_far=T(c_inner_proj), c_inner=c_inner,
                    c_inner_proj=c_inner_proj, c_inner_far=T(c_outer_proj),
                    facet_pts=A, e_b=e_b, d1=0.0, d2=0.0,
                    shift=float(np.linalg.norm(c_outer - entry["c_outer"])))

    def thick_module_slits_bolts(self, bolt_config=None, e_b=None, d1=None,
                                 d2=None, tol=1e-6):
        """X_ur_TMSB / I_ur_SURFACES_TMSB: the TMS surface plus the TMSB bolt
        points (c_outer, c_outer_proj, c_inner, c_inner_proj per entry).

        thick_module_slits_extended_bolts runs first with the same
        arguments and defaults (it also refreshes the TMSEB bolt_entries);
        each of its entries is then moved into the TMS contact region at
        edge distance e_b (the entry's own e_b in the long form) and kept
        in bolt_entries_TMSB.  bolt_axes_TMSB lists every axis as (point on
        the lower sheet, point on the upper sheet) for the layer crossings.
        Two hole circles (head diameter) on one face that overlap raise."""
        self.thick_module_slits_extended_bolts(bolt_config, e_b, d1, d2)
        nodes, faces = self.X_ur_TMS, self.I_ur_SURFACES_TMS
        self.bolt_entries_TMSB = [
            self._tmsb_entry(entry, entry["e_b"], faces, nodes)
            for entry in self.bolt_entries
        ]

        n_lower = len(self.X_ur_ZTM)
        markers, self.bolt_axes_TMSB, on_face = [], [], {}
        for k, entry in enumerate(self.bolt_entries_TMSB):
            for keys in _AXES:
                sheet = []
                for key in keys:
                    fi = self._face_containing(entry[key], faces, nodes, tol)
                    if fi is None:
                        raise ValueError(f"TMSB bolt {k}: {key} {entry[key]} lies on no TMS face")
                    markers.append(entry[key])
                    on_face.setdefault(fi, []).append(entry[key])
                    sheet.append(all(i < n_lower for i in faces[fi]))
                lower, upper = (keys if sheet[0] else keys[::-1])
                self.bolt_axes_TMSB.append((entry[lower], entry[upper]))
        for fi, pts in on_face.items():
            for i in range(len(pts)):
                for j in range(i + 1, len(pts)):
                    if np.linalg.norm(pts[i] - pts[j]) < self.d_head:
                        raise ValueError(
                            f"two TMSB bolt holes on TMS face {fi} overlap "
                            f"({pts[i]}, {pts[j]}) — change e_b or bolt_config")
        self.X_ur_TMSB = np.vstack([self.X_ur_TMS, *markers])
        self.I_ur_SURFACES_TMSB = list(self.I_ur_SURFACES_TMS)
