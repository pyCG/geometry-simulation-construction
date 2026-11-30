"""
Reinforcement (LR — Layered Reinforcement) — rebar grids on the sheet layers.

Pipeline, per layer height t (mixin over SheetLayers + WaterbombMapper):

  1. UNFOLD   each layer node p on facet plane k:  p ↦ φ_k⁻¹(p − s·e_z),
              s = extrusion height (= t for layer nodes); a bolt-hole centre
              is the bolt axis at the layer, unfolded by the same map
  2. GRID     warp (x = x_i) / weft (y = y_j) lines over the flat footprint,
              Cyrus-Beck-clipped per layer face (non-convex faces via
              ear-clipping + interval union), MINUS bolt-hole circles
              (exact line–circle intervals), MINUS the boundary setback
              c_reinf at endpoints on external edges (fold lines and the
              quarter-model symmetry axes stay exact); a grid line falling
              exactly ON an external boundary edge is dropped there
  3. FOLD     each surviving sub-segment endpoint:  p ↦ φ_{m(f)}(p) + t·e_z

Attributes set by each compute call (● = with bolts: TMSB / TMSEB)
-------------------------------------------------------------------
X_ur_TMS_L_flat   / rebar_TMS_LR
X_ur_TMSB_L_flat  / rebar_TMSB_LR / holes_TMSB_LR ●
X_ur_TMSE_L_flat  / rebar_TMSE_LR
X_ur_TMSEB_L_flat / rebar_TMSEB_LR / holes_TMSEB_LR ●

rebar_*_LR : dict {t: [segment, ...]} with segment keys
             kind ('warp'|'weft'), coord, face, facet, flat (p_a, p_b),
             folded (q_a, q_b)

Each compute call also extracts node arrays + 2-node connectivity per
bar direction (warp: x = x_i lines running along y; weft: y = y_j
lines running along x):

X_ur_*_LR      folded points   dct[t]['warp'] = layer t, (N, 3)
X_ur_*_LR_flat flat points     same per-layer keys
I_ur_*_LR      (M, 2) node index pairs, same per-layer keys
               (one connectivity for both states; indices are local to
               that layer's point array)

TMS/TMSB/TMSE/TMSEB_LR_points_connectivity(state, tol) return the per-layer
(X, I) pairs on demand: {t: {'warp': (X, I), 'weft': (X, I)}}.
"""
from collections import Counter

import numpy as np
import k3d

from .mapping import WaterbombMapper, newell_normal

E_Z = np.array([0.0, 0.0, 1.0])

LAYER_COLORS = [0xff0000, 0x00cc00, 0x0088ff, 0xffaa00, 0xaa00ff]
WARP_FLAT, WARP_FOLD = 0xee3333, 0xff9999
WEFT_FLAT, WEFT_FOLD = 0x2244bb, 0x99bbff
BOLT_COLOR = 0x111111
OUTLINE_COLOR = 0xaaaaaa


# ── interval algebra on the line parameter τ ──────────────────────────────────

def merge_intervals(ivals, eps=1e-9):
    """Union of parameter intervals (e.g. coming from the face triangles)."""
    out = []
    for lo, hi in sorted(ivals):
        if out and lo <= out[-1][1] + eps:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return [(lo, hi) for lo, hi in out if hi - lo > eps]


def subtract_interval(intervals, hole, eps=1e-9):
    """Remove [h_lo, h_hi] from a list of disjoint intervals."""
    h_lo, h_hi = hole
    out = []
    for a, b in intervals:
        lo, hi = max(a, h_lo), min(b, h_hi)
        if lo >= hi - eps:
            out.append((a, b))          # no overlap — keep intact
        else:
            if lo - a > eps:
                out.append((a, lo))     # piece before the hole
            if b - hi > eps:
                out.append((hi, b))     # piece after the hole
    return out


# ── clipping primitives (XY plane) ────────────────────────────────────────────

def signed_area2(verts):
    """Signed area × 2 in XY (positive = CCW)."""
    pts = np.asarray(verts)[:, :2]
    n = len(pts)
    return float(sum(
        pts[i, 0] * pts[(i + 1) % n, 1] - pts[i, 1] * pts[(i + 1) % n, 0]
        for i in range(n)
    ))


def line_facet_clip(P1, P2, poly_verts, eps=1e-10):
    """Cyrus-Beck clip of the segment P1 → P2 (XY used) against a CONVEX
    polygon.  Returns (τ_lo, τ_hi) with point(τ) = P1 + τ·(P2 − P1) inside,
    or None.  Polygon winding is normalised to CCW."""
    verts = np.asarray(poly_verts, dtype=float)
    if signed_area2(verts) < 0:
        verts = verts[::-1]

    p1, p2 = P1[:2], P2[:2]
    d = p2 - p1
    n = len(verts)
    t_lo, t_hi = 0.0, 1.0

    for i in range(n):
        v0 = verts[i, :2]
        v1 = verts[(i + 1) % n, :2]
        edge = v1 - v0
        inward = np.array([-edge[1], edge[0]])   # CCW inward normal

        denom = float(inward @ d)
        numer = float(inward @ (v0 - p1))

        if abs(denom) < eps:
            if numer > eps:                      # parallel and outside
                return None
        elif denom > 0:                          # entering half-plane
            t_lo = max(t_lo, numer / denom)
        else:                                    # exiting half-plane
            t_hi = min(t_hi, numer / denom)

        if t_lo > t_hi + eps:
            return None

    return (t_lo, t_hi) if t_lo <= t_hi + eps else None


def line_circle_interval(P1, P2, C, r):
    """Parameter interval (τ_lo, τ_hi) of P1 → P2 inside the circle (C, r)
    in XY, or None.  Roots of |P1 + τ·d − C|² = r²."""
    d = (P2 - P1)[:2]
    m = (P1 - C)[:2]
    a = d @ d
    b = 2.0 * (m @ d)
    c = m @ m - r * r
    disc = b * b - 4.0 * a * c
    if disc <= 0.0:
        return None
    sq = np.sqrt(disc)
    return ((-b - sq) / (2.0 * a), (-b + sq) / (2.0 * a))


class Reinforcement:
    """Mixin that adds layered-reinforcement (LR) computation and
    visualisation to WaterbombModule.  Requires the SheetLayers layer
    attributes (X_ur_*_L / I_ur_*_L); each compute_*_LR calls the matching
    compute_*_L automatically when the layers are missing."""

    #: layer face f → ZTM facet k (identical for TMS / TMSE / TMSEB layers)
    LR_MAPPING = [0, 1, 2, 3, 4, 5, 6]

    # ── flat ↔ folded maps ────────────────────────────────────────────────────

    def compute_mapper(self):
        """Per-facet affine maps via a flat-limit twin (γ = π/2 − ε).
        Cached; also caches the folded facet normals."""
        if getattr(self, "_LR_mapper", None) is None:
            wb_flat = type(self)(
                a=self.a, b=self.b, c=self.c, e_x=self.e_x, e_y=self.e_y,
                gamma=np.pi / 2 - 1e-6, h=self.h, s_width=self.s_width, s_depth=self.s_depth,
                layers=self.layers,
            )
            wb_flat.zero_thickness_module()
            self._LR_mapper = WaterbombMapper(self, wb_flat)
            # Newell over every vertex, not the first three: a facet whose
            # first three vertices are collinear still has a well-defined
            # normal, and a collapsed one honestly reports the zero vector.
            self._LR_normals = [newell_normal(B) for B in self._LR_mapper.B]
        return self._LR_mapper

    def _extrusion_height(self, p, k):
        """Height s such that p − s·e_z lies on the plane of folded facet k."""
        n = self._LR_normals[k]
        B0 = self._LR_mapper.B[k][0]
        denom = n @ E_Z
        if abs(denom) <= 1e-12 * (np.linalg.norm(n) or 1.0):
            # facet standing vertically, or collapsed to a line: there is no
            # vertical extrusion to undo, so leave the point where it is
            return 0.0
        return ((p - B0) @ n) / denom

    # ── step 1: unfold ────────────────────────────────────────────────────────

    def _unfold_layers(self, X_L, I_L, mapping_list):
        """Unfold the FACE nodes of each layer (nodes referenced by I_L).
        Returns dict {t: (n_face_nodes, 3)} with z ≈ 0."""
        mapper = self.compute_mapper()
        facet_of_node = {}
        for f, face in enumerate(I_L):
            for i in face:
                facet_of_node.setdefault(i, mapping_list[f])
        n_face_nodes = max(max(face) for face in I_L) + 1

        X_L_flat = {}
        for t, X_layer in X_L.items():
            X_flat = np.empty((n_face_nodes, 3))
            for i in range(n_face_nodes):
                k = facet_of_node[i]
                s = self._extrusion_height(X_layer[i], k)
                X_flat[i] = mapper.unfold_k[k](X_layer[i] - s * E_Z)
            X_L_flat[t] = X_flat
        return X_L_flat

    def _bolt_holes(self, X_L, I_L, r, tol=1e-3):
        """Flat hole centres from the bolt-axis layer nodes (the nodes NOT
        referenced by any face).  A bolt node of layer t is the point where
        the bolt axis, perpendicular to its plate, crosses the layer, so it is
        unfolded like every other layer node (paper, Eq. layerflat): lowered
        by its extrusion height s along e_z onto the facet plane, then mapped
        by φ_k⁻¹.  The rovings of the layer fold back with the same vertical
        offset, so the circle of radius r around this centre is the opening
        at the layer.  The axis is inclined to e_z, so the centre moves by
        t·sin α between layers on a facet inclined by α; lowering the node
        along the facet normal instead would put every layer's hole at the
        lower face and let the rovings run into the opening.  The facet is
        the one the node sits above (argmin_k |s(p, k) − t|); *tol* guards
        that s stays within the plate.  Returns dict
        {t: [{node, facet, center, r}, ...]}."""
        mapper = self.compute_mapper()
        n_face_nodes = max(max(face) for face in I_L) + 1

        holes = {}
        for t, X_layer in X_L.items():
            holes_t = []
            for i in range(n_face_nodes, len(X_layer)):
                p = X_layer[i]
                # only a facet that still has area can carry a hole: a strip
                # collapses to a line when e_x or e_y is zero, and its
                # extrusion height is reported as 0, which would otherwise win
                # the search for the layer t = 0
                live = [k for k in range(mapper.K) if not mapper.degenerate[k]]
                k = min(live, key=lambda k: abs(self._extrusion_height(p, k) - t))
                s = self._extrusion_height(p, k)
                assert -tol <= s <= self.h + tol, (
                    f"bolt node {i} off facet {k}: height {s:.2e} "
                    f"outside [0, {self.h}]"
                )
                holes_t.append({
                    "node": i, "facet": k, "r": r,
                    "center": mapper.unfold_k[k](p - s * E_Z),
                })
            holes[t] = holes_t
        return holes

    # ── step 2 helpers: clipping and boundary classification ─────────────────

    def _clip_line_on_face(self, P1, P2, poly):
        """Clip P1 → P2 against a possibly NON-convex flat face polygon:
        ear-clip the polygon, Cyrus-Beck each triangle, merge the intervals."""
        ivals = []
        for tri in self._triangulate_face(poly[:, :2]):
            res = line_facet_clip(P1, P2, poly[list(tri)])
            if res is not None:
                ivals.append(res)
        return merge_intervals(ivals)

    @staticmethod
    def _boundary_edges(I_L):
        """Split the layer-face edges into fold lines (shared by two faces)
        and external boundaries (used by one face only — outer edge, slit,
        extension edge).  Returns (internal, external) node-pair lists."""
        count = Counter()
        for face in I_L:
            for a, b in zip(face, face[1:] + face[:1]):
                count[frozenset((a, b))] += 1
        return ([tuple(e) for e, c in count.items() if c >= 2],
                [tuple(e) for e, c in count.items() if c == 1])

    @staticmethod
    def _on_edges(p, X_flat, edges, tol=1e-6):
        """True if the flat point p lies on one of the given node-pair edges."""
        for i, j in edges:
            u = X_flat[j][:2] - X_flat[i][:2]
            w = p[:2] - X_flat[i][:2]
            uu = u @ u
            if uu <= tol * tol:
                # the two nodes coincide, so this "edge" is a point: that
                # happens on the strips that collapse when e_x or e_y is zero
                if np.linalg.norm(w) < tol:
                    return True
                continue
            s = np.clip((w @ u) / uu, 0.0, 1.0)
            if np.linalg.norm(w - s * u) < tol:
                return True
        return False

    @staticmethod
    def _along_edges(p_a, p_b, X_flat, edges, tol=1e-6):
        """True if the flat segment (p_a, p_b) runs ALONG one of the given
        node-pair edges — midpoint on the edge and directions parallel —
        as opposed to merely ending on it."""
        m = 0.5 * (p_a + p_b)[:2]
        v = (p_b - p_a)[:2]
        for i, j in edges:
            u = X_flat[j][:2] - X_flat[i][:2]
            w = m - X_flat[i][:2]
            uu = u @ u
            if uu <= tol * tol:
                # a collapsed edge has no direction, so nothing runs along it
                continue
            s = np.clip((w @ u) / uu, 0.0, 1.0)
            if (np.linalg.norm(w - s * u) < tol
                    and abs(u[0] * v[1] - u[1] * v[0]) < tol * np.linalg.norm(u)):
                return True
        return False

    @staticmethod
    def _on_symmetry_axis(p, tol=1e-3):
        """True on the quarter-model symmetry axes x = 0 / y = 0 (origin =
        module centre).  These edges are free only because the UR quarter is
        modelled — the rebar continues into the mirrored quarter, so no
        setback is applied there."""
        return abs(p[0]) < tol or abs(p[1]) < tol

    # ── steps 2 + 3: grid, clip, setback, fold ────────────────────────────────

    def _compute_LR(self, X_L, I_L, mapping_list, l_x, l_y,
                    c_reinf=0.0, holes=None, margin=1.0):
        """Generic LR engine.  Returns (X_L_flat, segments)."""
        mapper = self.compute_mapper()
        X_L_flat = self._unfold_layers(X_L, I_L, mapping_list)
        internal_edges, external_edges = self._boundary_edges(I_L)

        # rebar grid over the flat footprint of the unfolded layers
        X_all = np.vstack(list(X_L_flat.values()))
        x_min, y_min = X_all[:, :2].min(axis=0)
        x_max, y_max = X_all[:, :2].max(axis=0)
        x_coords = [x_min + l_x / 2 + i * l_x
                    for i in range(int(np.floor((x_max - x_min) / l_x)) + 1)]
        y_coords = [y_min + l_y / 2 + j * l_y
                    for j in range(int(np.floor((y_max - y_min) / l_y)) + 1)]

        segments = {}
        for t, X_flat in X_L_flat.items():
            holes_t = holes.get(t, []) if holes else []
            segs = []
            lines = ([("warp", x_i, np.array([x_i, y_min - margin, 0.0]),
                                    np.array([x_i, y_max + margin, 0.0]))
                      for x_i in x_coords] +
                     [("weft", y_j, np.array([x_min - margin, y_j, 0.0]),
                                    np.array([x_max + margin, y_j, 0.0]))
                      for y_j in y_coords])
            for kind, cval, P1, P2 in lines:
                d = P2 - P1
                delta = c_reinf / np.linalg.norm(d)   # setback in τ units
                circle_ivals = [line_circle_interval(P1, P2, h["center"], h["r"])
                                for h in holes_t]
                circle_ivals = [iv for iv in circle_ivals if iv is not None]
                for f, face in enumerate(I_L):
                    k = mapping_list[f]
                    ivals = self._clip_line_on_face(P1, P2, X_flat[face])
                    for hole in circle_ivals:
                        ivals = subtract_interval(ivals, hole)
                    for lo, hi in ivals:
                        p_lo, p_hi = P1 + lo * d, P1 + hi * d
                        # a grid line falling exactly ON an external boundary
                        # is not considered — symmetry-axis bars stay (they
                        # continue into the mirrored quarter)
                        if (self._along_edges(p_lo, p_hi, X_flat, external_edges)
                                and not self._on_symmetry_axis(0.5 * (p_lo + p_hi))):
                            continue
                        # setback at external endpoints only — fold-line and
                        # symmetry-axis ends stay exact
                        if not (self._on_edges(p_lo, X_flat, internal_edges)
                                or self._on_symmetry_axis(p_lo)):
                            lo += delta
                        if not (self._on_edges(p_hi, X_flat, internal_edges)
                                or self._on_symmetry_axis(p_hi)):
                            hi -= delta
                        if hi - lo <= 1e-9:
                            continue      # shorter than its setbacks — dropped
                        p_a, p_b = P1 + lo * d, P1 + hi * d
                        segs.append({
                            "kind":   kind,
                            "coord":  cval,
                            "face":   f,
                            "facet":  k,
                            "flat":   (p_a, p_b),
                            "folded": (mapper.fold_k[k](p_a) + t * E_Z,
                                       mapper.fold_k[k](p_b) + t * E_Z),
                        })
            segments[t] = segs
        return X_L_flat, segments

    # ── public compute methods ────────────────────────────────────────────────

    def _lr_params(self, l_x, l_y, c_reinf, margin):
        """Fall back to the constructor's reinforcement inputs — grid
        spacings l_x / l_y, boundary setback c_reinf (the shift keeping the
        bar ends off the external boundaries), grid-line margin."""
        return (l_x if l_x is not None else self.l_x,
                l_y if l_y is not None else self.l_y,
                c_reinf if c_reinf is not None else self.c_reinf,
                margin if margin is not None else self.margin)

    def compute_TMS_LR(self, l_x=None, l_y=None, c_reinf=None,
                       mapping_list=None, margin=None):
        """l_x / l_y / c_reinf / margin default to the constructor's values."""
        l_x, l_y, c_reinf, margin = self._lr_params(l_x, l_y, c_reinf, margin)
        if not hasattr(self, "X_ur_TMS_L"):
            self.compute_TMS_L()
        self.X_ur_TMS_L_flat, self.rebar_TMS_LR = self._compute_LR(
            self.X_ur_TMS_L, self.I_ur_TMS_L,
            mapping_list if mapping_list is not None else self.LR_MAPPING,
            l_x, l_y, c_reinf=c_reinf, margin=margin,
        )
        self._set_LR_points("TMS", self.rebar_TMS_LR)

    def compute_TMSE_LR(self, l_x=None, l_y=None, c_reinf=None,
                        mapping_list=None, margin=None):
        """l_x / l_y / c_reinf / margin default to the constructor's values."""
        l_x, l_y, c_reinf, margin = self._lr_params(l_x, l_y, c_reinf, margin)
        if not hasattr(self, "X_ur_TMSE_L"):
            self.compute_TMSE_L()
        self.X_ur_TMSE_L_flat, self.rebar_TMSE_LR = self._compute_LR(
            self.X_ur_TMSE_L, self.I_ur_TMSE_L,
            mapping_list if mapping_list is not None else self.LR_MAPPING,
            l_x, l_y, c_reinf=c_reinf, margin=margin,
        )
        self._set_LR_points("TMSE", self.rebar_TMSE_LR)

    def compute_TMSEB_LR(self, l_x=None, l_y=None, d_b=None, c_reinf=None,
                         mapping_list=None, margin=None):
        """l_x / l_y / c_reinf / margin default to the constructor's values;
        d_b (bolt-hole diameter) defaults to the constructor's d_b, so the
        holes always match the bolt shafts built by the Bolts mixin."""
        l_x, l_y, c_reinf, margin = self._lr_params(l_x, l_y, c_reinf, margin)
        if not hasattr(self, "X_ur_TMSEB_L"):
            self.compute_TMSEB_L()
        mapping = mapping_list if mapping_list is not None else self.LR_MAPPING
        d_b = d_b if d_b is not None else self.d_b
        self.holes_TMSEB_LR = self._bolt_holes(
            self.X_ur_TMSEB_L, self.I_ur_TMSEB_L, r=d_b / 2,
        )
        self.X_ur_TMSEB_L_flat, self.rebar_TMSEB_LR = self._compute_LR(
            self.X_ur_TMSEB_L, self.I_ur_TMSEB_L, mapping,
            l_x, l_y, c_reinf=c_reinf, holes=self.holes_TMSEB_LR, margin=margin,
        )
        self._set_LR_points("TMSEB", self.rebar_TMSEB_LR)

    def compute_TMSB_LR(self, l_x=None, l_y=None, d_b=None, c_reinf=None,
                        mapping_list=None, margin=None):
        """As compute_TMSEB_LR on the TMS layers: the rebars of TMSB with
        the holes of the shared bolt axes."""
        l_x, l_y, c_reinf, margin = self._lr_params(l_x, l_y, c_reinf, margin)
        if not hasattr(self, "X_ur_TMSB_L"):
            self.compute_TMSB_L()
        mapping = mapping_list if mapping_list is not None else self.LR_MAPPING
        d_b = d_b if d_b is not None else self.d_b
        self.holes_TMSB_LR = self._bolt_holes(
            self.X_ur_TMSB_L, self.I_ur_TMSB_L, r=d_b / 2,
        )
        self.X_ur_TMSB_L_flat, self.rebar_TMSB_LR = self._compute_LR(
            self.X_ur_TMSB_L, self.I_ur_TMSB_L, mapping,
            l_x, l_y, c_reinf=c_reinf, holes=self.holes_TMSB_LR, margin=margin,
        )
        self._set_LR_points("TMSB", self.rebar_TMSB_LR)

    # ── points + connectivity extraction ──────────────────────────────────────

    @staticmethod
    def _LR_points_connectivity(segments, state="folded", tol=1e-6):
        """Node array + 2-node connectivity per layer and bar direction.

        Returns {t: {'warp': (X, I), 'weft': (X, I)}} — warp bars run along
        the y-axis (lines x = x_i), weft bars along the x-axis (lines
        y = y_j).  X is a (N, 3) float array of unique points, I a (M, 2)
        int array of segment node indices.  Endpoints closer than *tol*
        share a node, so the pieces of one bar chain up across fold lines
        while setbacks and bolt holes stay open gaps.
        """
        out = {}
        for t, segs in segments.items():
            out_t = {}
            for kind in ("warp", "weft"):
                pts, index, conn = [], {}, []
                for s in segs:
                    if s["kind"] != kind:
                        continue
                    edge = []
                    for p in s[state]:
                        key = tuple(np.round(np.asarray(p, float) / tol)
                                    .astype(np.int64))
                        i = index.get(key)
                        if i is None:
                            i = index[key] = len(pts)
                            pts.append(np.asarray(p, dtype=float))
                        edge.append(i)
                    conn.append(edge)
                out_t[kind] = (
                    np.asarray(pts, dtype=float).reshape(-1, 3),
                    np.asarray(conn, dtype=int).reshape(-1, 2),
                )
            out[t] = out_t
        return out

    def _set_LR_points(self, name, segments, tol=1e-6):
        """Store the extracted rebar nodes + connectivity as attributes
        X_ur_<name>_LR (folded points), X_ur_<name>_LR_flat (flat points)
        and I_ur_<name>_LR, each keyed per layer:

            dct[t]['warp'] / dct[t]['weft'] layer t alone (indices local to
                                            that layer's point array)

        Flat and folded states share the same connectivity (the facet maps
        agree along the fold lines, so node merging is identical)."""
        folded = self._LR_points_connectivity(segments, "folded", tol)
        flat = self._LR_points_connectivity(segments, "flat", tol)
        X_fold = {t: {d: X for d, (X, I) in per.items()}
                  for t, per in folded.items()}
        X_flat = {t: {d: X for d, (X, I) in per.items()}
                  for t, per in flat.items()}
        I_dict = {t: {d: I for d, (X, I) in per.items()}
                  for t, per in folded.items()}
        setattr(self, f"X_ur_{name}_LR", X_fold)
        setattr(self, f"X_ur_{name}_LR_flat", X_flat)
        setattr(self, f"I_ur_{name}_LR", I_dict)

    def TMS_LR_points_connectivity(self, state="folded", tol=1e-6):
        if not hasattr(self, "rebar_TMS_LR"):
            self.compute_TMS_LR()
        return self._LR_points_connectivity(self.rebar_TMS_LR, state, tol)

    def TMSB_LR_points_connectivity(self, state="folded", tol=1e-6):
        if not hasattr(self, "rebar_TMSB_LR"):
            self.compute_TMSB_LR()
        return self._LR_points_connectivity(self.rebar_TMSB_LR, state, tol)

    def TMSE_LR_points_connectivity(self, state="folded", tol=1e-6):
        if not hasattr(self, "rebar_TMSE_LR"):
            self.compute_TMSE_LR()
        return self._LR_points_connectivity(self.rebar_TMSE_LR, state, tol)

    def TMSEB_LR_points_connectivity(self, state="folded", tol=1e-6):
        if not hasattr(self, "rebar_TMSEB_LR"):
            self.compute_TMSEB_LR()
        return self._LR_points_connectivity(self.rebar_TMSEB_LR, state, tol)

    # ── visualisation ─────────────────────────────────────────────────────────

    def _plot_LR(self, X_ref, I_surf_ref, X_L, I_L, X_L_flat, segments,
                 holes=None, folded_only=False, flat_only=False, top_view=False):
        """Module outline + layer face contours + rebars (+ bolt circles),
        flat and folded, or folded only, or flat only. ``top_view`` frames the
        scene from straight above, looking down the z-axis onto the x-y plane."""
        if folded_only and flat_only:
            raise ValueError("folded_only and flat_only are mutually exclusive")
        show_folded = not flat_only
        show_flat = not folded_only
        single = folded_only or flat_only

        mapper = self.compute_mapper()
        theta = np.linspace(0.0, 2 * np.pi, 65)

        plot = k3d.plot(camera_auto_fit=not top_view, grid_visible=False)

        # folded module outline for orientation
        if show_folded:
            for face in I_surf_ref:
                loop = np.vstack([X_ref[i] for i in face] + [X_ref[face[0]]])
                plot += k3d.line(loop.astype(np.float32), color=OUTLINE_COLOR, width=0.1)

        for idx, t in enumerate(segments):
            color = LAYER_COLORS[idx % len(LAYER_COLORS)]

            # layer face contours
            states = []
            if show_folded:
                states.append((X_L[t], "folded"))
            if show_flat:
                states.append((X_L_flat[t], "unfolded"))
            for X, tag in states:
                for f, face in enumerate(I_L):
                    loop = np.vstack([X[face], X[face[:1]]]).astype(np.float32)
                    plot += k3d.line(loop, shader='thick', width=0.3, color=color,
                                     name=f'layer t={t} ∂f={f} ({tag})')

            # bolt circles
            for h in (holes.get(t, []) if holes else []):
                circ = np.column_stack([
                    h["center"][0] + h["r"] * np.cos(theta),
                    h["center"][1] + h["r"] * np.sin(theta),
                    np.zeros_like(theta),
                ])
                if show_folded:
                    folded = np.array([mapper.fold_k[h["facet"]](q) + t * E_Z
                                       for q in circ])
                    plot += k3d.line(folded.astype(np.float32), shader='thick',
                                     width=0.4, color=BOLT_COLOR,
                                     name=f'bolt {h["node"]} t={t} (folded)')
                if show_flat:
                    plot += k3d.line(circ.astype(np.float32), shader='thick',
                                     width=0.4, color=BOLT_COLOR,
                                     name=f'bolt {h["node"]} t={t} (flat)')

            # rebars
            for s in segments[t]:
                warp = s["kind"] == "warp"
                if show_folded:
                    col_fold = (WARP_FLAT if warp else WEFT_FLAT) if single \
                        else (WARP_FOLD if warp else WEFT_FOLD)
                    plot += k3d.line(np.array(s["folded"], dtype=np.float32),
                                     shader='thick', width=0.1, color=col_fold,
                                     name=f'{s["kind"]} {s["coord"]:.1f} fold (Ω_{s["facet"]})')
                if show_flat:
                    col_flat = WARP_FLAT if warp else WEFT_FLAT
                    plot += k3d.line(np.array(s["flat"], dtype=np.float32),
                                     shader='thick', width=0.1, color=col_flat,
                                     name=f'{s["kind"]} {s["coord"]:.1f} flat (f={s["face"]})')

        if top_view:
            # look straight down the z-axis onto the x-y plane, +y up in view
            pts = [np.asarray(o.vertices, dtype=float).reshape(-1, 3)
                   for o in plot.objects if getattr(o, "vertices", None) is not None]
            if pts:
                P = np.vstack(pts)
                lo, hi = P.min(0), P.max(0)
                cx, cy, cz = 0.5 * (lo + hi)
                span = max(hi[0] - lo[0], hi[1] - lo[1], 1e-6)
                plot.camera_auto_fit = False
                plot.camera = [cx, cy, cz + span, cx, cy, cz, 0.0, 1.0, 0.0]

        return plot

    def plot_TMS_LR(self, folded_only=False, flat_only=False, top_view=False):
        return self._plot_LR(self.X_ur_TMS, self.I_ur_SURFACES_TMS,
                             self.X_ur_TMS_L, self.I_ur_TMS_L,
                             self.X_ur_TMS_L_flat, self.rebar_TMS_LR,
                             folded_only=folded_only, flat_only=flat_only,
                             top_view=top_view)

    def plot_TMSB_LR(self, folded_only=False, flat_only=False, top_view=False):
        return self._plot_LR(self.X_ur_TMSB, self.I_ur_SURFACES_TMSB,
                             self.X_ur_TMSB_L, self.I_ur_TMSB_L,
                             self.X_ur_TMSB_L_flat, self.rebar_TMSB_LR,
                             holes=self.holes_TMSB_LR,
                             folded_only=folded_only, flat_only=flat_only,
                             top_view=top_view)

    def plot_TMSE_LR(self, folded_only=False, flat_only=False, top_view=False):
        return self._plot_LR(self.X_ur_TMSE, self.I_ur_SURFACES_TMSE,
                             self.X_ur_TMSE_L, self.I_ur_TMSE_L,
                             self.X_ur_TMSE_L_flat, self.rebar_TMSE_LR,
                             folded_only=folded_only, flat_only=flat_only,
                             top_view=top_view)

    def plot_TMSEB_LR(self, folded_only=False, flat_only=False, top_view=False):
        return self._plot_LR(self.X_ur_TMSEB, self.I_ur_SURFACES_TMSEB,
                             self.X_ur_TMSEB_L, self.I_ur_TMSEB_L,
                             self.X_ur_TMSEB_L_flat, self.rebar_TMSEB_LR,
                             holes=self.holes_TMSEB_LR,
                             folded_only=folded_only, flat_only=flat_only,
                             top_view=top_view)
