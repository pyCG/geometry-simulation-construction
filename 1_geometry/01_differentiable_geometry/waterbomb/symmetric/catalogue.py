"""
Module catalogue — quarters, halves, and the full module derived from the
UR quarter geometry by mirror symmetry.

The whole parametrization is built on the upper-right (UR) quarter; the
folded module is mirror-symmetric about the planes x = 0 and y = 0 (origin
= module centre), so every other portion is a signed copy of that quarter:

    Q_ul = X * [-1,  1, 1]      H_u = Q_ur + Q_ul
    Q_lr = X * [ 1, -1, 1]      V_r = Q_ur + Q_lr
    Q_ll = X * [-1, -1, 1]      E   = all four

Types (Q = quarter, V/H = vertical/horizontal half, E = entire module)
----------------------------------------------------------------------
0: E                      5: V_r (ur + lr)
1: Q_ur                   6: V_l (ul + ll)
2: Q_ll                   7: H_u (ur + ul)
3: Q_ul                   8: H_l (lr + ll)
4: Q_lr

Mirror rules
------------
* nodes lying ON a mirrored symmetry plane are shared between the original
  and the mirrored copy — never duplicated;
* faces lying entirely IN a mirrored symmetry plane (the thickness-direction
  closure faces of the quarter model) are dropped — after mirroring they
  would be interior, so ignoring them keeps every remaining surface exterior;
* reflected copies (det(diag(s_x, s_y, 1)) < 0) get reversed winding so the
  face normals keep a consistent outward orientation.

Works generically for the ZTM / TM / TMS / TMSB / TMSE / TMSEB / ZTMSEB surfaces,
the sheet layers (L) and the layered reinforcement (LR).
"""
import numpy as np
import k3d

# plot appearance for every catalogue plot — change the values here
SURFACE_OPACITY = 0.5   # module surfaces
LAYER_OPACITY = 0.7     # sheet-layer overlays

LAYER_COLORS = [0xff0000, 0x00cc00, 0x0088ff, 0xffaa00, 0xaa00ff]
WARP_COLOR, WEFT_COLOR = 0xee3333, 0x2244bb


class Catalogue:
    """Mixin that derives any catalogue type (quarters, halves, full module)
    of any geometry kind — surfaces, sheet layers and reinforcement — from
    the UR quarter attributes (X_ur_*, X_ur_*_L, X_ur_*_LR)."""

    CATALOGUE_TYPES = {
        0: "E",       # entire module
        1: "Q_ur",    # quarters
        2: "Q_ll",
        3: "Q_ul",
        4: "Q_lr",
        5: "V_r",     # vertical halves
        6: "V_l",
        7: "H_u",     # horizontal halves
        8: "H_l",
    }

    #: sign pairs (s_x, s_y) of the UR-quarter copies contained in each type
    CATALOGUE_QUARTERS = {
        "E":    [(1, 1), (-1, 1), (1, -1), (-1, -1)],
        "Q_ur": [(1, 1)],
        "Q_ll": [(-1, -1)],
        "Q_ul": [(-1, 1)],
        "Q_lr": [(1, -1)],
        "V_r":  [(1, 1), (1, -1)],
        "V_l":  [(-1, 1), (-1, -1)],
        "H_u":  [(1, 1), (-1, 1)],
        "H_l":  [(1, -1), (-1, -1)],
    }

    #: compute pipeline — each geometry attribute with the method providing it
    _CAT_PIPELINE = (
        ("X_ur_ZTM", "zero_thickness_module"),
        ("X_ur_TM", "thick_module"),
        ("s_h_ij", "compute_translation_vector"),
        ("X_ur_TMS", "thick_module_slits"),
        ("X_ur_TMSE", "thick_module_slits_extended"),
        ("X_ur_TMSEB", "thick_module_slits_extended_bolts"),
        ("X_ur_TMSB", "thick_module_slits_bolts"),
        ("X_ur_ZTMSEB", "zero_thick_module_slits_extended_bolts"),
    )
    _CAT_LAYER_KINDS = ("TM", "TMS", "TMSB", "TMSE", "TMSEB")
    _CAT_LR_KINDS = ("TMS", "TMSB", "TMSE", "TMSEB")

    # ── type resolution and compute-on-demand ─────────────────────────────────

    def _catalogue_signs(self, part):
        """Resolve a type id (0-8) or type name into (name, quarter signs)."""
        name = self.CATALOGUE_TYPES.get(part, part)
        if name not in self.CATALOGUE_QUARTERS:
            raise ValueError(
                f"unknown catalogue type {part!r} — use one of {self.CATALOGUE_TYPES}"
            )
        return name, self.CATALOGUE_QUARTERS[name]

    def _catalogue_ensure(self, kind):
        """Run the compute pipeline until X_ur_<kind> exists."""
        target = f"X_ur_{kind}"
        if all(attr != target for attr, _ in self._CAT_PIPELINE):
            kinds = [a[5:] for a, _ in self._CAT_PIPELINE if a.startswith("X_ur_")]
            raise ValueError(f"unknown geometry kind {kind!r} — use one of {kinds}")
        for attr, method in self._CAT_PIPELINE:
            if not hasattr(self, attr):
                getattr(self, method)()
            if attr == target:
                return

    # ── mirror-and-merge core ─────────────────────────────────────────────────

    @staticmethod
    def _cat_key(p, tol):
        return tuple(np.round(np.asarray(p, dtype=float) / tol).astype(np.int64))

    def _merge_copy(self, Xq, pts, index, tol):
        """Append the nodes of one quarter copy to the global point list,
        merging nodes that already exist (the symmetry-plane nodes).
        Returns the local → global index lookup."""
        lut = np.empty(len(Xq), dtype=int)
        for i, p in enumerate(Xq):
            key = self._cat_key(p, tol)
            j = index.get(key)
            if j is None:
                j = index[key] = len(pts)
                pts.append(np.asarray(p, dtype=float))
            lut[i] = j
        return lut

    def _mirror_mesh(self, X, faces, quarters, tol=1e-6):
        """Mirror-and-merge one (X, faces) mesh into the requested quarters."""
        X = np.asarray(X, dtype=float)
        mirror_x = len({sx for sx, _ in quarters}) > 1
        mirror_y = len({sy for _, sy in quarters}) > 1

        def in_plane(face, axis):
            return len(face) >= 3 and all(abs(X[i, axis]) < tol for i in face)

        # thickness closure faces in a mirrored plane become interior — drop
        keep = [
            list(face) for face in faces
            if not (mirror_x and in_plane(face, 0))
            and not (mirror_y and in_plane(face, 1))
        ]

        pts, index, out_faces = [], {}, []
        for sx, sy in quarters:
            lut = self._merge_copy(X * np.array([sx, sy, 1.0]), pts, index, tol)
            flip = sx * sy < 0          # reflection — restore outward winding
            for face in keep:
                g = [int(lut[i]) for i in face]
                out_faces.append(g[::-1] if flip else g)
        return np.asarray(pts), out_faces

    def _mirror_bars(self, X, I, quarters, tol=1e-6):
        """Mirror-and-merge one rebar point/segment set.  Endpoints on a
        mirrored symmetry plane merge, so bars chain up continuously across
        it; a segment lying in the plane itself is kept only once."""
        X = np.asarray(X, dtype=float).reshape(-1, 3)
        pts, index, conn, seen = [], {}, [], set()
        for sx, sy in quarters:
            lut = self._merge_copy(X * np.array([sx, sy, 1.0]), pts, index, tol)
            for a, b in np.asarray(I, dtype=int).reshape(-1, 2):
                edge = (int(lut[a]), int(lut[b]))
                key = (min(edge), max(edge))
                if key in seen:
                    continue
                seen.add(key)
                conn.append(list(edge))
        return (np.asarray(pts, dtype=float).reshape(-1, 3),
                np.asarray(conn, dtype=int).reshape(-1, 2))

    # ── public catalogue methods ──────────────────────────────────────────────

    def catalogue_surfaces(self, kind="TMSE", part=0, tol=1e-6):
        """(X, I) of one catalogue type of X_ur_<kind> / I_ur_SURFACES_<kind>."""
        _, quarters = self._catalogue_signs(part)
        self._catalogue_ensure(kind)
        return self._mirror_mesh(
            getattr(self, f"X_ur_{kind}"),
            getattr(self, f"I_ur_SURFACES_{kind}"),
            quarters, tol,
        )

    def catalogue_layers(self, kind="TMSE", part=0, tol=1e-6):
        """(X_L, I_L) of one catalogue type of the sheet layers — X_L is
        {t: (N, 3)}, I_L a single face list shared by every layer (the merge
        pattern is identical at every height t)."""
        _, quarters = self._catalogue_signs(part)
        if kind not in self._CAT_LAYER_KINDS:
            raise ValueError(
                f"no sheet layers for {kind!r} — available: {self._CAT_LAYER_KINDS}"
            )
        self._catalogue_ensure(kind)
        if not hasattr(self, f"X_ur_{kind}_L"):
            getattr(self, f"compute_{kind}_L")()
        I_ref = getattr(self, f"I_ur_{kind}_L")
        X_out, I_out = {}, None
        for t, X in getattr(self, f"X_ur_{kind}_L").items():
            X_out[t], I_t = self._mirror_mesh(X, I_ref, quarters, tol)
            I_out = I_t if I_out is None else I_out
        return X_out, I_out

    def catalogue_reinforcement(self, kind="TMSE", part=0, state="folded", tol=1e-6):
        """{t: {'warp': (X, I), 'weft': (X, I)}} of one catalogue type of the
        layered reinforcement, in the folded or flat state."""
        _, quarters = self._catalogue_signs(part)
        if kind not in self._CAT_LR_KINDS:
            raise ValueError(
                f"no reinforcement for {kind!r} — available: {self._CAT_LR_KINDS}"
            )
        self._catalogue_ensure(kind)
        if not hasattr(self, f"rebar_{kind}_LR"):
            getattr(self, f"compute_{kind}_LR")()
        suffix = {"folded": "", "flat": "_flat"}[state]
        X_LR = getattr(self, f"X_ur_{kind}_LR{suffix}")
        I_LR = getattr(self, f"I_ur_{kind}_LR")
        return {
            t: {
                direction: self._mirror_bars(X, I_LR[t][direction], quarters, tol)
                for direction, X in per_dir.items()
            }
            for t, per_dir in X_LR.items()
        }

    def catalogue(self, kind="TMSE", part=0, tol=1e-6):
        """Everything the catalogue knows about one (kind, type) entry, as a
        dict: surfaces always, sheet layers and reinforcement when the kind
        has them.  Missing inputs are computed with default parameters —
        call compute_<kind>_L / compute_<kind>_LR first for custom ones."""
        name, _ = self._catalogue_signs(part)
        out = {"kind": kind, "type": name}
        out["X"], out["I"] = self.catalogue_surfaces(kind, part, tol)
        if kind in self._CAT_LAYER_KINDS:
            out["X_L"], out["I_L"] = self.catalogue_layers(kind, part, tol)
        if kind in self._CAT_LR_KINDS:
            out["X_LR"] = self.catalogue_reinforcement(kind, part, "folded", tol)
            out["X_LR_flat"] = self.catalogue_reinforcement(kind, part, "flat", tol)
        return out

    # ── visualisation ─────────────────────────────────────────────────────────

    def plot_catalogue(self, kind="TMSE", part=0,
                       show_point_labels=False, show_facet_labels=False,
                       layers=False, reinforcement=False,
                       point_size=5, tol=1e-6):
        """k3d plot of one catalogue entry; optionally overlay the sheet
        layers and the folded reinforcement.  The opacities are the module
        parameters SURFACE_OPACITY / LAYER_OPACITY at the top of
        catalogue.py."""
        name, _ = self._catalogue_signs(part)
        X, I = self.catalogue_surfaces(kind, part, tol)
        plot = self.plot_surfaces(
            [[X, I, {"name": f"{kind} {name}",
                     "point_color": 0xff4444, "surface_color": 0x4488ff}]],
            show_point_labels=show_point_labels,
            show_facet_labels=show_facet_labels,
            surface_opacity=SURFACE_OPACITY,
            point_size=point_size,
        )

        if layers:
            X_L, I_L = self.catalogue_layers(kind, part, tol)
            for idx, (t, X_layer) in enumerate(X_L.items()):
                color = LAYER_COLORS[idx % len(LAYER_COLORS)]
                tris = self._triangulate_faces(X_layer, I_L)
                if tris is not None:
                    plot += k3d.mesh(X_layer.astype(np.float32), tris,
                                     color=color, opacity=LAYER_OPACITY,
                                     side="double",
                                     name=f"{kind} {name} layer t={t}")

        if reinforcement:
            LR = self.catalogue_reinforcement(kind, part, "folded", tol)
            for t, per_dir in LR.items():
                for direction, (Xb, Ib) in per_dir.items():
                    if len(Ib) == 0:
                        continue
                    color = WARP_COLOR if direction == "warp" else WEFT_COLOR
                    plot += k3d.lines(Xb.astype(np.float32), Ib.astype(np.uint32),
                                      indices_type="segment", shader="simple",
                                      color=color,
                                      name=f"{kind} {name} {direction} t={t}")
        return plot
