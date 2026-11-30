"""
Interactive folding-angle control (k3d + ipywidgets slider) and GIF export,
generalised over every pipeline stage: ZTM, TM, TMS, TMSE, TMSEB, ZTMSEB.

ZTM and TM are pure closed-form kinematics: rebuilding them at an arbitrary
gamma is exact and cheap at every angle, including the flat limit.

TMS / TMSE / TMSEB / ZTMSEB additionally depend on a triangle-triangle slit
intersection (see TMS.thick_module_slits) that is only geometrically defined
once the module is folded past a threshold — rebuilding the full pipeline
fails as gamma approaches the flat limit (pi/2). For these stages every point
is instead pinned to whichever of the 7 rigid ZTM facets it belongs to (exact
match at the reference gamma, i.e. self.gamma) and re-evaluated at any other
gamma from that facet's own rigid pose, which is always well defined. This
keeps vertex count and face connectivity fixed across the whole gamma range,
which is what makes live k3d updates and GIF export possible in the first
place.
"""
import io

import numpy as np

_STAGES = ["ZTM", "TM", "TMS", "TMSE", "TMSEB", "ZTMSEB"]
_DIRECT_SAFE = {"ZTM", "TM"}
_BOLT_STAGES = {"TMSEB", "ZTMSEB"}

#: E = entire module, Q/V/H = the quarter / vertical / horizontal half that
#: contains the UR quarter (the one this class always builds directly) — see
#: catalogue.py's own "Q = quarter, V/H = vertical/horizontal half" shorthand.
_PART_MAP = {"E": "E", "Q": "Q_ur", "V": "V_r", "H": "H_u"}

_SURF_COLOR = 0x4488FF
_EDGE_COLOR = 0x0044CC
_POINT_COLOR = 0xFF4444
_BOLT_COLOR = 0xFF8800


def _facet_frame(X, idx):
    pts = np.asarray([X[j] for j in idx], dtype=float)
    origin = pts[0]
    e1 = pts[1] - pts[0]
    e1 = e1 / np.linalg.norm(e1)
    n = np.cross(pts[1] - pts[0], pts[-1] - pts[0])
    n = n / np.linalg.norm(n)
    e2 = np.cross(n, e1)
    return origin, np.array([e1, e2, n])


def _hexcol(c):
    return (((c >> 16) & 255) / 255, ((c >> 8) & 255) / 255, (c & 255) / 255)


def _view_axes(elev, azim):
    """Orthographic camera of matplotlib's view_init: direction to the camera, screen right, screen up."""
    e, a = np.radians(elev), np.radians(azim)
    view = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    right = np.array([-np.sin(a), np.cos(a), 0.0])
    return view, right, np.cross(view, right)


def _solid_faces(X, faces, view, right, up, crease_deg=1.0, light=(-0.35, -0.45, 0.82)):
    """Faces of a closed, outward-wound mesh as seen by the camera, far to near.

    Returns ``[(polygon_2d, crease_edges_2d, shade)]``: back faces are dropped, and an edge is
    drawn only where the two faces meeting at it are not coplanar, so a flat region split into
    several faces shows no seam.
    """
    X = np.asarray(X, dtype=float)
    normals = []
    for f in faces:
        P = X[f]
        Q = np.roll(P, -1, axis=0)                                   # Newell normal: any planar polygon
        n = np.array([np.sum((P[:, 1] - Q[:, 1]) * (P[:, 2] + Q[:, 2])),
                      np.sum((P[:, 2] - Q[:, 2]) * (P[:, 0] + Q[:, 0])),
                      np.sum((P[:, 0] - Q[:, 0]) * (P[:, 1] + Q[:, 1]))])
        nl = np.linalg.norm(n)
        normals.append(n / nl if nl > 1e-12 else n)
    edge_faces = {}
    for fi, f in enumerate(faces):
        for k in range(len(f)):
            a, b = f[k], f[(k + 1) % len(f)]
            edge_faces.setdefault((min(a, b), max(a, b)), []).append(fi)
    cos_tol = np.cos(np.radians(crease_deg))
    crease = {e for e, fs in edge_faces.items()
              if len(fs) != 2 or np.dot(normals[fs[0]], normals[fs[1]]) < cos_tol}
    light = np.asarray(light) / np.linalg.norm(light)
    S = np.column_stack([X @ right, X @ up])
    depth = X @ view
    out = []
    for fi, f in enumerate(faces):
        n = normals[fi]
        if np.dot(n, view) <= 1e-9:
            continue
        edges = [S[[f[k], f[(k + 1) % len(f)]]] for k in range(len(f))
                 if (min(f[k], f[(k + 1) % len(f)]), max(f[k], f[(k + 1) % len(f)])) in crease]
        out.append((depth[f].mean(), S[f], edges, 0.55 + 0.45 * abs(np.dot(n, light))))
    out.sort(key=lambda t: t[0])
    return [(P2, E2, shade) for _, P2, E2, shade in out]


class Interactive:

    # ── build one module state through the steps a given stage needs ────────
    def _build_kind(self, kind, gamma, factor=0.5, **overrides):
        kind = kind.upper()
        if kind not in _STAGES:
            raise ValueError(f"kind={kind!r} not in {_STAGES}")

        ctor_kwargs = dict(
            a=self.a, b=self.b, c=self.c, e_x=self.e_x, e_y=self.e_y, gamma=gamma,
            h=self.h, s_width=self.s_width, s_depth=self.s_depth, layers=list(self.layers),
            l_x=self.l_x, l_y=self.l_y, c_reinf=self.c_reinf, margin=self.margin,
            bolt_config=self.bolt_config, e_b=self.e_b, d1=self.d1, d2=self.d2,
            d_b=self.d_b, d_head=self.d_head, h_head=self.h_head, n_seg=self.n_seg,
        )
        ctor_kwargs.update(overrides)
        wb = type(self)(**ctor_kwargs)

        wb.zero_thickness_module()
        if kind == "ZTM":
            return wb, wb.X_ur_ZTM, wb.I_ur_SURFACES_ZTM
        wb.thick_module()
        if kind == "TM":
            return wb, wb.X_ur_TM, wb.I_ur_SURFACES_TM
        wb.compute_translation_vector()
        wb.thick_module_slits(factor=factor)
        if kind == "TMS":
            return wb, wb.X_ur_TMS, wb.I_ur_SURFACES_TMS
        wb.thick_module_slits_extended()
        if kind == "TMSE":
            return wb, wb.X_ur_TMSE, wb.I_ur_SURFACES_TMSE
        wb.thick_module_slits_extended_bolts()
        if kind == "TMSEB":
            return wb, wb.X_ur_TMSEB, wb.I_ur_SURFACES_TMSEB
        wb.zero_thick_module_slits_extended_bolts()
        return wb, wb.X_ur_ZTMSEB, wb.I_ur_SURFACES_ZTMSEB

    # ── bolt shaft segments: last 4 * n_bolts rows, (c_outer, c_outer_proj),
    #    (c_inner, c_inner_proj) per entry, for TMSEB / ZTMSEB only ─────────
    def _bolt_pairs(self, kind, N):
        if kind not in _BOLT_STAGES:
            return []
        n_bolts = len(self.bolt_config)
        if n_bolts == 0:
            return []
        start = N - 4 * n_bolts
        pairs = []
        for idx0 in range(start, N, 4):
            pairs.append((idx0, idx0 + 1))
            pairs.append((idx0 + 2, idx0 + 3))
        return pairs

    # ── ZTM / TM: exact rebuild at any gamma, no approximation needed ───────
    def _direct_reconstructor(self, kind, factor, overrides):
        wb_ref, X_ref, I_surf = self._build_kind(kind, self.gamma, factor=factor, **overrides)

        def positions_at(gamma):
            _, X, _ = self._build_kind(kind, gamma, factor=factor, **overrides)
            return X

        return positions_at, I_surf, X_ref

    # ── TMS / TMSE / TMSEB / ZTMSEB: rigid-facet mapping (see module docstring) ─
    def _mapped_reconstructor(self, kind, factor, overrides):
        wb_ref, X_ref, I_surf = self._build_kind(kind, self.gamma, factor=factor, **overrides)
        X_ZTM_ref = wb_ref.X_ur_ZTM
        I_ZTM = wb_ref.I_ur_SURFACES_ZTM
        h_vector = wb_ref.h_vector
        N = X_ref.shape[0]
        K = len(I_ZTM)

        pure_TM = np.vstack([X_ZTM_ref, X_ZTM_ref + h_vector])
        n_tm = pure_TM.shape[0]

        robust = np.zeros(N, dtype=bool)
        for i in range(min(n_tm, N)):
            robust[i] = np.allclose(X_ref[i], pure_TM[i], atol=1e-9)

        frames_ref = [_facet_frame(X_ZTM_ref, idx) for idx in I_ZTM]
        assign = np.full(N, -1, dtype=int)
        local_coords = np.zeros((N, 3))
        for i in range(N):
            if robust[i]:
                continue
            p = X_ref[i]
            best_k, best_d, best_local = 0, np.inf, None
            for k in range(K):
                origin, M = frames_ref[k]
                local = M @ (p - origin)
                d = abs(local[2])
                if d < best_d:
                    best_d, best_k, best_local = d, k, local
            assign[i] = best_k
            local_coords[i] = best_local

        base_kwargs = dict(
            a=self.a, b=self.b, c=self.c, e_x=self.e_x, e_y=self.e_y,
            h=self.h, s_width=self.s_width, s_depth=self.s_depth, layers=list(self.layers),
        )

        def positions_at(gamma):
            wb_g = type(self)(gamma=gamma, **base_kwargs)
            wb_g.zero_thickness_module()
            X_ZTM_g = wb_g.X_ur_ZTM
            frames_g = [_facet_frame(X_ZTM_g, idx) for idx in I_ZTM]
            X = np.empty((N, 3))
            for i in range(N):
                if i < n_tm and robust[i]:
                    X[i] = X_ZTM_g[i] if i < 12 else X_ZTM_g[i - 12] + h_vector
                else:
                    origin, M = frames_g[assign[i]]
                    X[i] = origin + M.T @ local_coords[i]
            return X

        return positions_at, I_surf, X_ref

    def _reconstructor(self, kind, factor=0.5, **overrides):
        kind = kind.upper()
        if kind not in _STAGES:
            raise ValueError(f"kind={kind!r} must be one of {_STAGES}")
        if kind in _DIRECT_SAFE:
            return self._direct_reconstructor(kind, factor, overrides)
        return self._mapped_reconstructor(kind, factor, overrides)

    # ── mirror the UR quarter into E / Q / V / H (see catalogue.py) ────────
    def _apply_part(self, X, I_surf, bolt_pairs, part, tol=1e-6):
        part = part.upper()
        if part not in _PART_MAP:
            raise ValueError(f"part={part!r} must be one of {sorted(_PART_MAP)}")
        quarters = self.CATALOGUE_QUARTERS[_PART_MAP[part]]

        X_mesh, I_mesh = self._mirror_mesh(X, I_surf, quarters, tol)
        if bolt_pairs:
            I_bolt_in = np.asarray(bolt_pairs, dtype=int).reshape(-1, 2)
            X_bolt, I_bolt = self._mirror_bars(X, I_bolt_in, quarters, tol)
        else:
            X_bolt, I_bolt = np.zeros((0, 3)), np.zeros((0, 2), dtype=int)
        return X_mesh, I_mesh, X_bolt, I_bolt

    # ── one combined triangle buffer for a live-updatable k3d.mesh ─────────
    def _triangulate(self, X_ref, I_surf):
        tris = []
        for face in I_surf:
            if len(face) < 3:
                continue
            pts = X_ref[face]
            n = np.cross(pts[1] - pts[0], pts[-1] - pts[0])
            nl = np.linalg.norm(n)
            if nl < 1e-10:
                continue
            n = n / nl
            e1 = pts[1] - pts[0]
            e1l = np.linalg.norm(e1)
            if e1l < 1e-10:
                continue
            e1 = e1 / e1l
            e2 = np.cross(n, e1)
            origin = pts[0]
            pts2d = np.column_stack([(pts - origin) @ e1, (pts - origin) @ e2])
            for a, b, c in self._triangulate_face(pts2d):
                tris.append([face[a], face[b], face[c]])
        return np.array(tris, dtype=np.uint32)

    # ── interactive k3d plot + ipywidgets folding-angle slider ─────────────
    def plot_folding(self, kind="TMSEB", part="Q", gamma_min=0.524, gamma_max=None,
                      step=0.005, factor=0.5, surface_opacity=1.0, point_size=4,
                      show_points=True, **overrides):
        """Interactive k3d view of `kind` with a live folding-angle (gamma) slider.

        `kind` : one of "ZTM", "TM", "TMS", "TMSE", "TMSEB", "ZTMSEB".
        `part` : "E" (entire module), "Q" (the UR quarter), "V" (vertical
        half), "H" (horizontal half) — mirrored from the UR quarter as in
        catalogue.py. Includes an "Export GIF" button that sweeps the same
        slider range with `save_folding_gif`. Returns the (plot, ui) widgets.
        """
        import ipywidgets as widgets
        import k3d
        from IPython.display import display

        kind = kind.upper()
        part = part.upper()
        if gamma_max is None:
            gamma_max = np.pi / 2 - 1e-6

        positions_at, I_surf, X_ref = self._reconstructor(kind, factor=factor, **overrides)
        N = X_ref.shape[0]
        bolt_pairs = self._bolt_pairs(kind, N)

        X_mesh, I_mesh, X_bolt, I_bolt = self._apply_part(X_ref, I_surf, bolt_pairs, part)
        tris = self._triangulate(X_mesh, I_mesh)

        plot = k3d.plot(grid_visible=True)
        mesh = k3d.mesh(X_mesh.astype(np.float32), tris, color=_SURF_COLOR,
                         opacity=surface_opacity, side="double", name=f"{kind} {part}")
        plot += mesh

        pts_obj = None
        if show_points:
            pts_obj = k3d.points(X_mesh.astype(np.float32), point_size=point_size,
                                  color=_POINT_COLOR, shader="3d", name=f"{kind} {part} - nodes")
            plot += pts_obj

        bolt_lines = None
        if len(I_bolt):
            bolt_lines = k3d.lines(X_bolt.astype(np.float32), I_bolt.astype(np.uint32),
                                    indices_type="segment", shader="thick", width=0.4,
                                    color=_BOLT_COLOR, name="bolts")
            plot += bolt_lines

        gamma0 = float(np.clip(self.gamma, gamma_min, gamma_max))
        slider = widgets.FloatSlider(
            value=gamma0, min=gamma_min, max=gamma_max, step=step,
            description="γ (rad)", continuous_update=True, readout_format=".3f",
            layout=widgets.Layout(width="480px"),
        )
        deg_label = widgets.Label(value=f"{np.degrees(gamma0):.1f}°")

        def on_change(change):
            g = change["new"]
            X = positions_at(g)
            X_m, _, X_b, _ = self._apply_part(X, I_surf, bolt_pairs, part)
            mesh.vertices = X_m.astype(np.float32)
            if pts_obj is not None:
                pts_obj.positions = X_m.astype(np.float32)
            if bolt_lines is not None:
                bolt_lines.vertices = X_b.astype(np.float32)
            deg_label.value = f"{np.degrees(g):.1f}°"

        slider.observe(on_change, names="value")

        export_btn = widgets.Button(description="Export GIF", icon="download")
        export_out = widgets.Output()

        def on_export(_):
            with export_out:
                export_out.clear_output()
                path = f"{kind}_{part}_folding.gif"
                print(f"Rendering {kind} ({part}) folding GIF ({gamma_min:.3f}–{gamma_max:.3f} rad)...")
                self.save_folding_gif(path, kind=kind, part=part, gamma_min=gamma_min,
                                       gamma_max=gamma_max, factor=factor, **overrides)
                print(f"Saved: {path}")

        export_btn.on_click(on_export)

        ui = widgets.VBox([widgets.HBox([slider, deg_label]), export_btn, export_out])
        display(plot, ui)
        return plot, ui

    # ── matplotlib-rendered GIF export (no live browser required) ──────────
    def save_folding_gif(self, path, kind="TMSEB", part="Q", gamma_min=0.524, gamma_max=None,
                          factor=0.5, n_frames=45, duration=60, pingpong=True,
                          elev=22, azim=-55, figsize=6.0, dpi=140, **overrides):
        """Render a flat<->folded (or gamma_min<->gamma_max) GIF of `kind` to `path`.

        `part` : "E" (entire module), "Q" (the UR quarter), "V" (vertical
        half), "H" (horizontal half) — same meaning as in `plot_folding`.
        """
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection
        from matplotlib.patches import Polygon
        from PIL import Image

        from .atena import Atena

        kind = kind.upper()
        part = part.upper()
        if gamma_max is None:
            gamma_max = np.pi / 2 - 1e-6

        positions_at, I_surf, X_ref = self._reconstructor(kind, factor=factor, **overrides)
        N = X_ref.shape[0]
        bolt_pairs = self._bolt_pairs(kind, N)

        gammas = np.linspace(gamma_max, gamma_min, n_frames)  # flat -> folded
        parted = [self._apply_part(positions_at(g), I_surf, bolt_pairs, part) for g in gammas]
        all_X = np.array([p[0] for p in parted])
        all_X_bolt = [p[2] for p in parted]
        I_bolt = parted[0][3]
        # one outward winding for all frames (fixed connectivity), taken from the most folded state
        I_mesh = Atena._orient_faces_outward(all_X[-1], [[int(i) for i in f] for f in parted[0][1] if len(f) >= 3])

        surf_c, edge_c, bolt_c = _hexcol(_SURF_COLOR), _hexcol(_EDGE_COLOR), _hexcol(_BOLT_COLOR)

        # the module is drawn as the closed solid it is: outward faces only, painted far to near,
        # and only the crease edges (the seams of coplanar faces, e.g. the quarter planes x = 0
        # and y = 0, are not edges of the solid); orthographic view along (elev, azim)
        view, right, up = _view_axes(elev, azim)
        screen = [np.column_stack([X @ right, X @ up]) for X in all_X]
        lo = np.min([S.min(axis=0) for S in screen], axis=0)
        hi = np.max([S.max(axis=0) for S in screen], axis=0)
        pad = 0.04 * (hi - lo).max()
        lo, hi = lo - pad, hi + pad

        frame_imgs = []
        for X, X_bolt, g in zip(all_X, all_X_bolt, gammas):
            fig = plt.figure(figsize=(figsize, figsize * (hi[1] - lo[1]) / (hi[0] - lo[0])), dpi=dpi)
            ax = fig.add_axes([0, 0, 1, 1])
            ax.text(0.01, 0.99, f"{kind} ({part})   γ = {g:.3f} rad ({np.degrees(g):.1f}°)", transform=ax.transAxes,
                    fontsize=9, color="0.15", va="top")
            for z, (P2, E2, shade) in enumerate(_solid_faces(X, I_mesh, view, right, up)):
                col = tuple(np.clip(np.asarray(surf_c) * shade, 0, 1))
                ax.add_patch(Polygon(P2, closed=True, facecolor=col, edgecolor=col, linewidth=0.4, zorder=2 * z))
                if E2:
                    ax.add_collection(LineCollection(E2, colors=[edge_c], linewidths=0.8, zorder=2 * z + 1))
            for a, b in I_bolt:
                seg = X_bolt[[a, b]]
                ax.plot(seg @ right, seg @ up, color=bolt_c, linewidth=1.5, zorder=10 ** 6)
            ax.set_xlim(lo[0], hi[0])
            ax.set_ylim(lo[1], hi[1])
            ax.set_aspect("equal")
            ax.set_axis_off()
            buf = io.BytesIO()
            fig.savefig(buf, format="png", facecolor="white")
            plt.close(fig)
            buf.seek(0)
            frame_imgs.append(Image.open(buf).convert("RGB"))

        # crop the shared whitespace border (fixed camera -> identical border every frame)
        rmin = cmin = 10 ** 9
        rmax = cmax = 0
        for im in frame_imgs:
            arr = np.array(im)
            nonwhite = ~np.all(arr > 250, axis=2)
            rows = np.where(np.any(nonwhite, axis=1))[0]
            cols = np.where(np.any(nonwhite, axis=0))[0]
            if len(rows) == 0:
                continue
            rmin, rmax = min(rmin, rows[0]), max(rmax, rows[-1])
            cmin, cmax = min(cmin, cols[0]), max(cmax, cols[-1])
        m = 20
        rmin, cmin = max(0, rmin - m), max(0, cmin - m)
        rmax, cmax = rmax + m, cmax + m

        cropped = [im.crop((cmin, rmin, cmax, rmax)) for im in frame_imgs]

        sequence = cropped[:]
        if pingpong:
            sequence = cropped + cropped[-2:0:-1]

        sequence[0].save(path, save_all=True, append_images=sequence[1:],
                          duration=duration, loop=0)
        return path
