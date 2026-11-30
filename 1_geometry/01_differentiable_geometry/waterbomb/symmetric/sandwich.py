"""
Sandwich of a module assembly, flat or curved: a lower and an upper layer that
close the core of modules like the skins of a sandwich panel, bolted to the
modules in the zones that the offsets e_x and e_y open, with lower webs under
the quarter facets.

Levels in the module frame (the TMSE tabs stand h proud of the thick module):

    lower layer, top face       z_lo = -h
    upper layer, bottom face    z_up = c cos(gamma) + 2h

Each row of an assembly (modules with the same orientation) has its layer
faces in these planes of its own frame.  In a flat assembly all rows share
them; in a curved one neighbouring rows are turned by theta about x and the
layers are faceted, with kinks along the intersections of the row planes.

    pad        under the central zone, |x| <= e_x, |y| <= e_y - max(0, z tan(theta)),
               -h <= z <= 0, cast with the lower layer, bolted through facet I
    rib        over the strip of facet III, x_V <= |x| <= S_x,
               |y| <= e_y - max(0, (z - L_V) tan(theta)), L_V <= z <= L_V + h,
               cast with the upper layer, bolted through facet III
    upper web  the webs of web.py (planes y = 0 and x = 0) from the floor of the
               pocket up to the upper layer, u(y) = z_up + max(0, |y| - y_k) tan(theta)
    lower web  plane x = +-x_w, thickness t, from the lower layer up to the lower
               face of facets III and VII (translatable, x_w is free)

The side faces of pads and ribs follow the end faces of the neighbours' tabs,
which lean by theta.  Derivation and figures: notebooks/wb_web_sandwich.ipynb;
checks sandwich_checks.py, figures sandwich_figures.py, 3D viewer view3d.py.
"""
import numpy as np

from .mapping import newell_normal
from .web import _area_centroid, _clip_rect
from .web_envelope import covered_by_module, envelope_at, envelope_pieces, envelope_volume

#: module O, its four diagonal neighbours and the four of the next ring (rows -2 .. 2)
PATCH = [[0, 1, 1, "E"], [0, 2, 2, "E"], [0, 3, 3, "E"], [0, 4, 4, "E"],
         [1, 5, 4, "E"], [1, 6, 2, "E"], [3, 7, 2, "E"], [3, 8, 4, "E"]]


def _box(X0, X1):
    """Faces of a hexahedron with bottom ring X0 (4 nodes) and top ring X1."""
    X = np.vstack([X0, X1])
    F = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
    return X, F


class Sandwich:
    """Mixin: layers, pads, ribs, lower webs and bolts of the sandwich."""

    # ── levels and layer surfaces in the module frame ─────────────────────────

    def sandwich_levels(self):
        """Heights in the module frame: z_lo (top of the lower layer), L_V (top
        of the strips of facet III), z_up (bottom of the upper layer)."""
        L_V = self.c * self.cg + self.h
        return {"z_lo": -float(self.h), "L_V": float(L_V), "z_up": float(L_V + self.h)}

    def strip_end(self):
        """x of the end of the strip of facet III of the TMSE, S_x."""
        return float(self._quadrant_transforms()[1][1][0])

    def _patch_transforms(self):
        T = self.__dict__.get("_sw_patch")
        if T is None:
            T = {m["index"]: m["transform"] for m in self.assemble_instructions("ZTM", PATCH)}
            self.__dict__["_sw_patch"] = T
        return T

    def layer_segments(self, which="lower"):
        """The layer face in the module frame on the side y >= 0, as segments
        (y_0, y_1, plane) with plane = (c_0, 0, c_y), z = c_0 + c_y y: the own
        row up to the kink with the row at +y (module 1), that row up to the
        kink with the next one (module 6), then the latter."""
        z0 = self.sandwich_levels()["z_lo" if which == "lower" else "z_up"]
        T = self._patch_transforms()
        lines = []
        for k in (0, 1, 6):
            A, b = T[k]
            n = A @ np.array([0.0, 0.0, 1.0])
            d = n @ (A @ np.array([0.0, 0.0, z0]) + b)
            lines.append((d / n[2], -n[1] / n[2]))          # z = c0 + cy y
        segs, y0 = [], 0.0
        for (c0, cy), (c0n, cyn) in zip(lines[:-1], lines[1:]):
            if abs(cy - cyn) < 1e-12:
                continue
            yk = (c0n - c0) / (cy - cyn)
            if yk > y0:
                segs.append((y0, yk, (c0, 0.0, cy)))
                y0 = yk
        c0, cy = lines[-1] if segs else lines[0]
        segs.append((y0, np.inf, (c0, 0.0, cy)))
        return segs

    def layer_height(self, which, y):
        """Height of the layer face in the module frame at |y| (vectorised)."""
        y = np.abs(np.asarray(y, dtype=float))
        z = np.zeros_like(y)
        for y0, y1, (c0, _, cy) in self.layer_segments(which):
            m = (y >= y0) & (y <= y1)
            z = np.where(m, c0 + cy * y, z)
        return z

    # ── pads and ribs ─────────────────────────────────────────────────────────

    def pad_quarter(self):
        """Pad under the central zone, UR quarter: |x| <= e_x, -h <= z <= 0,
        |y| <= e_y - max(0, z tan(theta)) along the leaning tab ends."""
        z_lo = self.sandwich_levels()["z_lo"]
        s = max(0.0, z_lo * np.tan(self.theta))
        e_x, e_y = self.e_x, self.e_y
        return _box(np.array([[0, 0, z_lo], [e_x, 0, z_lo], [e_x, e_y - s, z_lo], [0, e_y - s, z_lo]], float),
                    np.array([[0, 0, 0], [e_x, 0, 0], [e_x, e_y, 0], [0, e_y, 0]], float))

    def rib_quarter(self):
        """Rib over the strip of facet III, UR quarter: x_V <= x <= S_x,
        L_V <= z <= L_V + h, |y| <= e_y - max(0, (z - L_V) tan(theta))."""
        lv = self.sandwich_levels()
        L_V, z_up = lv["L_V"], lv["z_up"]
        s = max(0.0, (z_up - L_V) * np.tan(self.theta))
        x_V, S_x, e_y = self.e_x + self.c * self.sg, self.strip_end(), self.e_y
        return _box(np.array([[x_V, 0, L_V], [S_x, 0, L_V], [S_x, e_y, L_V], [x_V, e_y, L_V]], float),
                    np.array([[x_V, 0, z_up], [S_x, 0, z_up], [S_x, e_y - s, z_up], [x_V, e_y - s, z_up]], float))

    # ── upper webs up to the upper layer and the end of the module ───────────

    def module_ends(self):
        """(S_x, S_y): the half spacing of the modules, the end of module O
        along the planes y = 0 and x = 0 of its webs."""
        b = self._quadrant_transforms()[1][1]
        return float(b[0]), float(b[1])

    def upper_web_rects(self, t_xz=None, t_yz=None):
        """Plan rectangles of the upper webs on the UR quarter, up to the end of
        the module: |y| <= t_xz/2 for x <= S_x, |x| <= t_yz/2 for y <= S_y."""
        S_x, S_y = self.module_ends()
        return [(x0, min(x1, S_x), y0, min(y1, S_y)) for x0, x1, y0, y1 in self.web_rects(t_xz, t_yz)]

    def upper_web_pieces(self, t_xz=None, t_yz=None):
        """Plan pieces of the upper webs (UR quarter), from the highest top face
        of the plates and ribs (web_envelope) up to the face of the upper layer,
        over the plan of module O: (name, P, envelope plane, layer plane)."""
        segs = self.layer_segments("upper")
        return [pc for rect in self.upper_web_rects(t_xz, t_yz) for pc in envelope_pieces(self, "upper", rect, segs)]

    def build_upper_web(self, t_xz=None, t_yz=None):
        """Upper webs of thickness t_xz (plane y = 0) and t_yz (plane x = 0) on
        the UR quarter, from the plates up to the upper layer and to the end of
        the module, so that their top faces bear on the layer.  Sets X_ur_UWEB,
        I_ur_SURFACES_UWEB."""
        self._require_pocket()
        t_xz, t_yz = self._check_t("xz", t_xz), self._check_t("yz", t_yz)
        if t_xz == 0 and t_yz == 0:
            raise ValueError("give a positive t_xz or t_yz")
        self.X_ur_UWEB, self.I_ur_SURFACES_UWEB = self._column_solid(self.upper_web_pieces(t_xz, t_yz))
        return self.X_ur_UWEB, self.I_ur_SURFACES_UWEB

    def upper_web_volume(self, t_xz=None, t_yz=None):
        """Volume of the upper webs of the module, 4 sum |P| (u - f_up)(centroid
        of P) over the pieces, exact."""
        return 4.0 * envelope_volume(self.upper_web_pieces(t_xz, t_yz))

    def upper_web_volume_pocket(self, t_xz=None, t_yz=None):
        """The part of upper_web_volume over the pocket, 4 sum |P| (u - f)(centroid
        of P) over the pocket pieces of web.py split at the kinks of the layer."""
        scale = (self.a + self.y_folded) ** 2
        vol = 0.0
        for _, P, floor, _ in self.web_pieces(self.web_rects(t_xz, t_yz)):
            x0, x1 = P[:, 0].min() - 1.0, P[:, 0].max() + 1.0
            for y0, y1, top in self.layer_segments("upper"):
                Q = _clip_rect(P, x0, x1, y0, min(y1, P[:, 1].max() + 1.0))
                if len(Q) >= 3 and abs(_area_centroid(Q)[0]) > 1e-12 * scale:
                    A, c = _area_centroid(Q)
                    g = np.subtract(top, floor)
                    vol += abs(A) * (g[0] + g[1] * c[0] + g[2] * c[1])
        return 4.0 * vol

    def upper_web_plan_area(self, t_xz=None, t_yz=None, pocket=False):
        """Plan area of the upper webs of the module (pocket=True: over the
        pocket only), the area over which they bear on the upper layer."""
        if pocket:
            return 4.0 * sum(abs(_area_centroid(P)[0]) for _, P, _, _ in self.web_pieces(self.web_rects(t_xz, t_yz)))
        return 4.0 * sum(abs(_area_centroid(P)[0]) for _, P, _, _ in self.upper_web_pieces(t_xz, t_yz))

    def web_space_bolts(self, side):
        """TMSEB bolts of the patch that reach into the web space of a side on
        the UR quarter (above the highest top face and under the upper layer,
        or under the lowest bottom face and over the lower layer, in the plan
        of module O): list of (ref, new, x_min, x_max, y_min, y_max) of their
        parts in that space, from the bolt solids."""
        key = f"_web_space_bolts_{side}"
        if key in self.__dict__:
            return self.__dict__[key]
        import contextlib
        import io
        patch = self.assemble_instructions("TMSE", PATCH)
        with contextlib.redirect_stdout(io.StringIO()):
            bolts = self.assembly_bolts(assembled=patch, n_seg=48)
        S_x, S_y = self.module_ends()
        out = []
        for bo in bolts:
            X = np.asarray(bo["X"], float)
            X = X[(X[:, 0] >= -1e-9) & (X[:, 1] >= -1e-9) & (X[:, 0] <= S_x) & (X[:, 1] <= S_y)]
            if not len(X):
                continue
            env, _ = envelope_at(self, side, X[:, :2])
            mine = covered_by_module(self, side, X[:, :2])
            lay = self.layer_height(side, X[:, 1])
            with np.errstate(invalid="ignore"):
                if side == "upper":
                    m = mine & (X[:, 2] > env + 1e-6) & (X[:, 2] < lay - 1e-6)
                else:
                    m = mine & (X[:, 2] < env - 1e-6) & (X[:, 2] > lay + 1e-6)
            if m.any():
                Y = X[m]
                out.append((bo["ref"], bo["new"], Y[:, 0].min(), Y[:, 0].max(), Y[:, 1].min(), Y[:, 1].max()))
        self.__dict__[key] = out
        return out

    def upper_web_t_bolts(self):
        """Thicknesses at which the upper webs reach a TMSEB bolt anywhere along
        their length: (2 min |y|, 2 min |x|) over the bolts in the upper web space."""
        b = self.web_space_bolts("upper")
        return (2.0 * min((y0 for *_, y0, _ in b), default=np.inf),
                2.0 * min((x0 for _, _, x0, _, _, _ in b), default=np.inf))

    # ── lower webs ────────────────────────────────────────────────────────────

    def ceiling_facets(self):
        """Plan polygons of facets III and VII of the TMSE quarter with the
        planes (c_0, c_x, c_y) of their lower faces, the ceiling of the lower
        webs; VII reaches the central zone of the diagonal neighbour."""
        X = np.asarray(self.X_ur_TMSE, float)
        out = {}
        for name, k in (("III", 2), ("VII", 6)):
            P = X[self.I_ur_SURFACES_TMSE[k]]
            n = newell_normal(P)
            n /= np.linalg.norm(n)
            c = P.mean(axis=0)
            plane = ((n @ c) / n[2], -n[0] / n[2], -n[1] / n[2])
            if name == "VII":                                # V, M', Q', W' (the slit node is collinear)
                Q = np.array([X[5, :2], X[6, :2], X[11, :2], X[2, :2]])
            else:
                Q = np.array([X[9, :2], X[10, :2], X[6, :2], X[5, :2]])
            out[name] = (Q, plane)
        return out

    def lower_web_pieces(self, x_w, t):
        """Plan pieces of the lower web at x = x_w (UR quarter): the slab
        |x - x_w| <= t/2 up to the end of the module, y <= S_y, from the lower
        layer up to the lowest bottom face of the plates and pads
        (web_envelope), over the plan of module O."""
        _, S_y = self.module_ends()
        rect = (x_w - t / 2.0, x_w + t / 2.0, 0.0, S_y)
        return envelope_pieces(self, "lower", rect, self.layer_segments("lower"))

    def build_lower_web(self, x_w, t):
        """Lower webs in the planes x = +-x_w of thickness t on the UR quarter
        (mirrored by the catalogue).  Sets X_ur_LWEB, I_ur_SURFACES_LWEB."""
        x_V, S_x = self.e_x + self.c * self.sg, self.strip_end()
        if not (t > 0 and x_V <= x_w <= S_x):
            raise ValueError(f"lower web: t > 0 and x_V = {x_V:.4g} <= x_w <= S_x = {S_x:.4g}")
        self.x_w, self.t_lw = float(x_w), float(t)
        self.X_ur_LWEB, self.I_ur_SURFACES_LWEB = self._column_solid(self.lower_web_pieces(x_w, t))
        return self.X_ur_LWEB, self.I_ur_SURFACES_LWEB

    def lower_web_volume(self, x_w, t):
        """Volume of the four lower webs of the module (both planes, both sides
        of y = 0), 4 sum |P| (f_lo - l)(centroid of P), exact."""
        return 4.0 * envelope_volume(self.lower_web_pieces(x_w, t))

    def mirror_quarter(self, X, F, part=0, tol=1e-6):
        """Quarter mesh mirrored into a catalogue type (E, halves, quarters)."""
        _, quarters = self._catalogue_signs(part)
        return self._mirror_mesh(X, F, quarters, tol)

    # ── bolts ─────────────────────────────────────────────────────────────────

    def set_layer_bolts(self, lower=(0.0, 0.0), n_upper=2, d_b=None, d_head=None, h_head=None):
        """Layout of the bolts of the layers on the UR quarter, mirrored into
        the module like every quarter: the lower bolt at `lower` = (x, y) in the
        central zone (one bolt at the centre, two on an axis, four elsewhere),
        n_upper bolts on each rib, always on its centre line y = 0, evenly spaced
        between x_V and S_x, with their own shaft and head (default those of the
        TMSEB bolts).  n_upper = 0 leaves the upper bolts out, lower=None the
        lower bolt."""
        self.layer_bolt_config = dict(lower=None if lower is None else (float(lower[0]), float(lower[1])),
                                      n_upper=int(n_upper), d_b=d_b, d_head=d_head, h_head=h_head)
        for key in ("_web_space_bolts_lower", "_web_space_bolts_upper"):
            self.__dict__.pop(key, None)
        return self.layer_bolt_config

    def layer_bolt_size(self):
        """(d_b, d_head, h_head) of the bolts of the layers."""
        cfg = getattr(self, "layer_bolt_config", {}) or {}
        d_b = cfg.get("d_b") or self.d_b
        d_head = cfg.get("d_head") or (self.d_head if not cfg.get("d_b") else 2.0 * d_b)
        h_head = cfg.get("h_head") or (self.h_head if not cfg.get("d_b") else 0.6 * d_b)
        return float(d_b), float(d_head), float(h_head)

    def default_sandwich_bolts(self):
        """Bolt positions on the UR quarter from the layout of set_layer_bolts,
        by default one at the centre of the central zone (lower layer) and two
        on the centre line of each rib at its third points between x_V and S_x
        (upper layer)."""
        cfg = getattr(self, "layer_bolt_config", None) or {}
        x_V, S_x = self.e_x + self.c * self.sg, self.strip_end()
        lower = cfg.get("lower", (0.0, 0.0))
        n = cfg.get("n_upper", 2)
        return {"lower": [] if lower is None else [tuple(lower)],
                "upper": [(x_V + k * (S_x - x_V) / (n + 1.0), 0.0) for k in range(1, n + 1)]}

    def sandwich_bolts(self, t_lo, t_up, bolts=None, t_xz=0.0, t_yz=0.0, x_w=None, t_lw=0.0):
        """Bolts of the sandwich on the UR quarter, vertical in the module frame.
        Lower bolts run from the bottom of the lower layer through the pad and
        facet I, with the nut on facet I, or through the upper web and the
        upper layer when an upper web covers the nut; upper bolts run from the
        top of the upper layer through the rib and facet III, with the nut under
        facet III, or through the lower web to the bottom of the lower layer.  A
        nut that a web covers only in part is a conflict, and so is a washer that
        leaves its seat, the central zone |x| <= e_x, |y| <= e_y for a lower bolt
        and the strip x_V <= x <= S_x, |y| <= e_y for an upper bolt."""
        bolts = self.default_sandwich_bolts() if bolts is None else bolts
        lv = self.sandwich_levels()
        r = self.layer_bolt_size()[1] / 2.0
        h, d_c = self.h, self.c * self.cg
        out = []
        x_V, S_x = self.e_x + self.c * self.sg, self.strip_end()
        for x, y in bolts.get("lower", []):
            covered = self._disc_cover_upper_web(x, y, r, t_xz, t_yz)
            if abs(x) + r > self.e_x + 1e-9 or abs(y) + r > self.e_y + 1e-9:
                top, seat = h, "conflict, the washer leaves the central zone"
            elif covered == "free":
                top, seat = h, "nut on facet I"
            elif covered == "inside":
                top, seat = float(self.layer_height("upper", y)) + t_up, "through the upper web, nut on the upper layer"
            else:
                top, seat = h, "conflict with an upper web"
            bottom = lv["z_lo"] - t_lo
            out.append({"layer": "lower", "x": x, "y": y, "z_head": bottom, "z_nut": top,
                        "grip": top - bottom, "seat": seat})
        for x, y in bolts.get("upper", []):
            covered = "free"
            if x_w is not None and t_lw > 0:
                lo, hi = x_w - t_lw / 2.0, x_w + t_lw / 2.0
                if lo <= x - r and x + r <= hi:
                    covered = "inside"
                elif x + r > lo and x - r < hi:
                    covered = "partial"
            top = lv["z_up"] + t_up
            if abs(y) + r > self.e_y + 1e-9 or x - r < x_V - 1e-9 or x + r > S_x + 1e-9:
                bottom, seat = d_c, "conflict, the washer leaves the strip"
            elif covered == "free":
                bottom, seat = d_c, "nut under facet III"
            elif covered == "inside":
                bottom, seat = float(self.layer_height("lower", y)) - t_lo, "through the lower web, nut under the lower layer"
            else:
                bottom, seat = d_c, "conflict with a lower web"
            out.append({"layer": "upper", "x": x, "y": y, "z_head": top, "z_nut": bottom,
                        "grip": top - bottom, "seat": seat})
        return out

    def check_sandwich(self, t_lo, t_up, t_xz=0.0, t_yz=0.0, x_w=None, t_lw=0.0, bolts=None, tol=1e-9):
        """Raise ValueError unless the sandwich of the module is valid: the
        upper webs stay clear of the TMSEB bolts along their length, the lower
        webs stand on a free position (lower_web_free), and every bolt of the
        layers has its seat (no washer half under a web, none beyond the central
        zone or the strip).  The module itself is valid once it is built (the
        checks of TMS and TMSEB)."""
        if t_lo <= 0 or t_up <= 0:
            raise ValueError(f"layers: t_lo = {t_lo:g} and t_up = {t_up:g} mm must be positive")
        if t_xz > 0 or t_yz > 0:
            self._require_pocket()
            tb_xz, tb_yz = self.upper_web_t_bolts()
            if t_xz > tb_xz + tol or t_yz > tb_yz + tol:
                raise ValueError(f"upper webs: t_xz = {t_xz:.1f} mm and t_yz = {t_yz:.1f} mm reach a TMSEB bolt, the webs "
                                 f"stay clear of them up to t_xz = {tb_xz:.1f} mm and t_yz = {tb_yz:.1f} mm")
        if t_lw > 0:
            if x_w is None:
                raise ValueError("lower webs: give x_w")
            free = self.lower_web_free(t_lw, bolts)
            if not any(a - 1e-6 <= x_w <= b + 1e-6 for a, b in free):
                raise ValueError(f"lower webs: x_w = {x_w:.1f} mm meets a bolt, the free positions for t_lw = {t_lw:.1f} mm "
                                 "are " + (", ".join(f"[{a:.1f}, {b:.1f}]" for a, b in free) or "none"))
        bad = [b for b in self.sandwich_bolts(t_lo, t_up, bolts, t_xz, t_yz, x_w if t_lw > 0 else None, t_lw)
               if b["seat"].startswith("conflict")]
        if bad:
            raise ValueError("bolts of the layers: " + "; ".join(
                f"{b['layer']} bolt at [{b['x']:.1f}, {b['y']:.1f}], {b['seat']}" for b in bad)
                + " (a web as wide as the washer lets the bolt run through it, or move the bolt or the web)")

    def _disc_cover_upper_web(self, x, y, r, t_xz, t_yz):
        """'free', 'inside' or 'partial': the disc of radius r at (x, y) against
        the plan region of the upper webs (|y| <= t_xz/2 or |x| <= t_yz/2)."""
        def inside_strip(c, half):
            return half > 0 and abs(c) + r <= half

        def touches_strip(c, half):
            return half > 0 and abs(c) - r < half

        if inside_strip(y, t_xz / 2.0) or inside_strip(x, t_yz / 2.0):
            return "inside"
        if touches_strip(y, t_xz / 2.0) or touches_strip(x, t_yz / 2.0):
            return "partial"
        return "free"

    # ── free positions of the lower webs ──────────────────────────────────────

    def lower_pocket_heads(self, bolts=None):
        """Obstacles of the lower webs on the UR quarter, (name, x_min, x_max):
        the nuts of the upper bolts under facet III and the TMSEB bolts that
        reach into the lower web space anywhere along the module
        (web_space_bolts)."""
        r = self.layer_bolt_size()[1] / 2.0
        bolts = self.default_sandwich_bolts() if bolts is None else bolts
        obst = [(f"upper bolt {k}", x - r, x + r) for k, (x, _) in enumerate(bolts.get("upper", []))]
        obst += [(f"TMSEB bolt m{ref}-m{new} at y {y0:.0f} to {y1:.0f}", x0, x1)
                 for ref, new, x0, x1, y0, y1 in self.web_space_bolts("lower")]
        return obst

    @staticmethod
    def _near_polygon(p, P, r):
        """True when the point p lies in the convex polygon P or within r of it."""
        n = len(P)
        inside = all((P[(i + 1) % n][0] - P[i][0]) * (p[1] - P[i][1])
                     - (P[(i + 1) % n][1] - P[i][1]) * (p[0] - P[i][0]) >= 0 for i in range(n))
        if inside:
            return True
        for i in range(n):
            a, b = P[i], P[(i + 1) % n]
            ab = b - a
            s = np.clip((p - a) @ ab / (ab @ ab), 0.0, 1.0)
            if np.linalg.norm(p - (a + s * ab)) <= r:
                return True
        return False

    def lower_web_free(self, t, bolts=None):
        """Intervals of x_w where a lower web of thickness t stays clear of all
        obstacles of lower_pocket_heads, within x_V + t/2 <= x_w <= S_x - t/2."""
        x_V, S_x = self.e_x + self.c * self.sg, self.strip_end()
        lo, hi = x_V + t / 2.0, S_x - t / 2.0
        blocked = sorted((a - t / 2.0, b + t / 2.0) for _, a, b in self.lower_pocket_heads(bolts))
        free, cur = [], lo
        for a, b in blocked:
            if b <= cur:
                continue
            if a > cur:
                free.append((cur, min(a, hi)))
            cur = max(cur, b)
            if cur >= hi:
                break
        if cur < hi:
            free.append((cur, hi))
        return [(a, b) for a, b in free if b > a]


# ── assembly level ────────────────────────────────────────────────────────────

def assembly_rows(wb, modules, z_local):
    """Rows of an assembly (modules of one orientation) with the line of the
    plane z = z_local of their frame in the world yz plane, sorted by angle:
    list of (angle, n, d, [module indices]), n . p = d."""
    rows = {}
    for m in modules:
        A, b = m["transform"]
        n = A @ np.array([0.0, 0.0, 1.0])
        key = round(float(np.arctan2(-n[1], n[2])), 9)
        d = float(n @ (A @ np.array([0.0, 0.0, z_local]) + b))
        rows.setdefault(key, [n, d, []])[2].append(m["index"])
    return [(k, *rows[k]) for k in sorted(rows)]


def layer_section(wb, modules, which, t):
    """Cross-section of a layer in the world yz plane, a closed polygon: the
    face towards the modules through the kinks of consecutive rows, the outer
    face offset by t, both ending where the material of the assembly ends."""
    lv = wb.sandwich_levels()
    z_in = lv["z_lo"] if which == "lower" else lv["z_up"]
    z_out = z_in - t if which == "lower" else z_in + t
    inner, outer = assembly_rows(wb, modules, z_in), assembly_rows(wb, modules, z_out)
    pts = np.vstack([np.asarray(m["X"], float) for m in modules])[:, 1:]

    def polyline(rows):
        P = []
        for (_, n0, d0, _), (_, n1, d1, _) in zip(rows[:-1], rows[1:]):
            M = np.array([[n0[1], n0[2]], [n1[1], n1[2]]])
            P.append(np.linalg.solve(M, [d0, d1]))
        return P

    def end_point(row, kinks, at_start):
        """End of an end row: along the row, outward from its kink, as far as
        the material of the assembly beyond that kink reaches."""
        _, n, d, _ = row
        tvec = np.array([n[2], -n[1]])                    # in-plane direction of the row, across x
        base = np.array([n[1], n[2]]) * d                 # point of the line closest to the origin
        if len(kinks) >= 2:
            K, K_next = (kinks[0], kinks[1]) if at_start else (kinks[-1], kinks[-2])
            sign = np.sign((K - K_next) @ tvec)
            beyond = pts[(pts - K) @ (sign * tvec) >= 0.0]
            s_end = (beyond @ tvec).max() if sign > 0 else (beyond @ tvec).min()
        elif len(kinks) == 1:
            other = inner[1] if at_start else inner[-2]
            sign = -np.sign((np.array([other[1][1], other[1][2]]) * other[2] - kinks[0]) @ tvec) or 1.0
            beyond = pts[(pts - kinks[0]) @ (sign * tvec) >= 0.0]
            s_end = (beyond @ tvec).max() if sign > 0 else (beyond @ tvec).min()
        else:
            s_end = (pts @ tvec).min() if at_start else (pts @ tvec).max()
        return base + (s_end - base @ tvec) * tvec

    kinks = polyline(inner)
    P_in = [end_point(inner[0], kinks, True)] + kinks + [end_point(inner[-1], kinks, False)]
    # the outer face ends on the normals of the end rows through the inner end points
    P_out = polyline(outer)
    for at_start, row in ((True, outer[0]), (False, outer[-1])):
        _, n, d, _ = row
        p = P_in[0] if at_start else P_in[-1]
        q = p + (d - np.array([n[1], n[2]]) @ p) * np.array([n[1], n[2]])
        P_out = [q] + P_out if at_start else P_out + [q]
    return np.array(P_in + P_out[::-1])


def layer_solid(wb, modules, which, t):
    """The layer as a prism along x over the length of the assembly material."""
    S = layer_section(wb, modules, which, t)
    xs = np.vstack([np.asarray(m["X"], float) for m in modules])[:, 0]
    x0, x1 = xs.min(), xs.max()
    n = len(S)
    X = np.vstack([np.c_[np.full(n, x0), S], np.c_[np.full(n, x1), S]])
    F = [list(range(n))[::-1], list(range(n, 2 * n))]
    F += [[k, (k + 1) % n, n + (k + 1) % n, n + k] for k in range(n)]
    return X, F


def place_parts(wb, modules, X_q, F_q, tol=1e-6):
    """A quarter mesh mirrored into the catalogue type of every module and moved
    to its place: list of (X, F) in the world frame."""
    out = []
    for m in modules:
        X, F = wb.mirror_quarter(X_q, F_q, m["type"], tol)
        A, b = m["transform"]
        out.append((np.asarray(X, float) @ A.T + b, F))
    return out
