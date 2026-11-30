"""
Formwork — mould for the TMSEB module's slit, built the way wb_formwork/
(the hand-built Rhino reference) actually works: a bolted frame block
straddling the slit, with the slit's own shape cut through it as an open
channel, plus a sliding core that plugs the channel during casting and is
pulled back out along the slit's own diagonal afterward. Not a thin shell
offset around the whole module surface — the slit is the one feature that
needs a mould at all (removable rather than cast permanently in place); the
module's other free surfaces are cast open-faced.

    compute_slit_channel()  the slit's own diamond cross-section (from
                             X_slit, thick_module_slits' intersection
                             result), swept along its diagonal length and
                             extended past both ends -- the shape that
                             both the core and the frame's cut share.
    compute_slit_core()      the sliding core: the channel shape shrunk by
                             a clearance so it slides freely.
    compute_slit_frame()     a bolted block spanning the module's own local
                             width and a y/z band around the slit, with the
                             (unshrunk, slightly enlarged) channel cut
                             through it and bolt clearance holes added.
    export_stl(...)          write any of the above (trimesh objects) to
                             STL, single file or a dict of named files.
    plot_formwork(...)       k3d view of the frame + core together.

Geometry is built with trimesh + the manifold3d boolean engine (real CSG,
not hand-rolled mesh surgery) — install with
``pip install trimesh manifold3d rtree`` if missing.
"""
import numpy as np
import trimesh
import k3d

FRAME_COLOR = 0x88aacc
CORE_COLOR = 0xffaa00


class Formwork:

    # ── the slit's own swept shape ──────────────────────────────────────────

    def _slit_stations(self, extend_lo=0.0, extend_hi=0.0):
        """(4, N, 3) array: for each of the slit's 2 natural end cross-
        sections (from X_slit, clustered on y) plus one extended station
        past each end (if extend_* > 0), the 4 diamond corner points --
        same relative (x, z) offset from the station's own centroid,
        translated along the slit's own diagonal (its x/y slope) so an
        extended station continues the same straight sweep. Requires
        thick_module_slits() to already have set self.X_slit."""
        def perimeter_order(pts):
            """Sort a station's 4 corners into a proper (non-self-
            intersecting) loop around their own centroid, by angle in the
            station's own (x, z) plane -- X_slit's row order groups them
            [bottom, left, right, top], which connected as-is winds a
            bowtie, not a diamond."""
            c = pts.mean(axis=0)
            angle = np.arctan2(pts[:, 2] - c[2], pts[:, 0] - c[0])
            return pts[np.argsort(angle)]

        y = self.X_slit[:, 1]
        y_lo, y_hi = y.min(), y.max()
        lo_pts = perimeter_order(self.X_slit[np.isclose(y, y_lo)])
        hi_pts = perimeter_order(self.X_slit[np.isclose(y, y_hi)])
        c_lo, c_hi = lo_pts.mean(axis=0), hi_pts.mean(axis=0)
        slope = (c_hi - c_lo) / (c_hi[1] - c_lo[1])  # d(x,y,z)/dy, y-component is 1

        stations_y = [y_lo, y_hi]
        pts_by_station = [lo_pts, hi_pts]
        if extend_lo > 0:
            stations_y.insert(0, y_lo - extend_lo)
            pts_by_station.insert(0, lo_pts + slope * (-extend_lo))
        if extend_hi > 0:
            stations_y.append(y_hi + extend_hi)
            pts_by_station.append(hi_pts + slope * extend_hi)
        return pts_by_station

    def compute_slit_channel(self, extend_lo=60.0, extend_hi=60.0):
        """Watertight solid of the slit's own diamond cross-section swept
        along its diagonal, extended `extend_lo`/`extend_hi` mm past its
        natural ends so the shape reaches clean through a surrounding
        frame block (compute_slit_frame) rather than stopping in a blind
        pocket the sliding core could never exit. Sets self.slit_channel;
        returns it."""
        stations = self._slit_stations(extend_lo, extend_hi)
        n = len(stations)
        X = np.vstack(stations)
        m = stations[0].shape[0]  # 4 diamond corners

        faces = []
        for s in range(n - 1):
            a0 = s * m
            b0 = (s + 1) * m
            for k in range(m):
                a, an = a0 + k, a0 + (k + 1) % m
                b, bn = b0 + k, b0 + (k + 1) % m
                faces.append([a, an, bn])
                faces.append([a, bn, b])
        # end caps (diamond -> 2 triangles, split across opposite corners)
        faces.append([0, 1, 2]); faces.append([0, 2, 3])
        last = (n - 1) * m
        faces.append([last, last + 2, last + 1]); faces.append([last, last + 3, last + 2])

        mesh = trimesh.Trimesh(vertices=X, faces=np.array(faces), process=True)
        trimesh.repair.fix_normals(mesh)
        self.slit_channel = mesh
        return mesh

    def compute_slit_core(self, clearance=0.3, handle_length=30.0):
        """The sliding core: compute_slit_channel's shape shrunk by
        `clearance` (per side) so it slides freely in the frame's cut, with
        `handle_length` of extra material at the low-y end (outside the
        frame) to grip when pulling it out. Sets self.slit_core; returns
        it. Call compute_slit_channel() first."""
        if not hasattr(self, "slit_channel"):
            self.compute_slit_channel()
        core = self.slit_channel.copy()
        core.vertices = core.vertices - clearance * core.vertex_normals
        if handle_length > 0:
            stations = self._slit_stations(handle_length, 0.0)
            handle = trimesh.Trimesh(
                vertices=np.vstack(stations[:2]),
                faces=np.array([[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6],
                                [0, 4, 5], [0, 5, 1], [1, 5, 6], [1, 6, 2],
                                [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0]]),
                process=True,
            )
            core = trimesh.util.concatenate([core, handle])
            core.process(validate=True)
            trimesh.repair.fix_normals(core)
        self.slit_core = core
        return core

    # ── the bolted frame around it ──────────────────────────────────────────

    def compute_slit_frame(self, kind="TMSEB", part=1, margin_x=25.0,
                           margin_y_lo=90.0, margin_y_hi=30.0, margin_z=25.0,
                           slot_clearance=0.4, d_bolt=6.5, bolt_inset=25.0,
                           n_bolts=2, tol=1e-6):
        """Bolted block straddling the slit: a box spanning the module's
        own local x-extent (+ margin_x per side) and a y/z band around
        X_slit (margin_y_lo below and margin_y_hi above its y-range,
        margin_z beyond its z-range both ways), with the slit channel
        (enlarged by slot_clearance so compute_slit_core's shrunk core
        actually clears it) cut all the way through, and n_bolts
        clearance holes -- inset `bolt_inset` from the block's y ends,
        centred in x and z -- for the two plates (however you choose to
        split this block for printing) to clamp together. Sets
        self.slit_frame; returns it.
        """
        self._catalogue_ensure(kind)
        X, _ = self.catalogue_surfaces(kind, part, tol)
        x_min, x_max = X[:, 0].min() - margin_x, X[:, 0].max() + margin_x

        y = self.X_slit[:, 1]; z = self.X_slit[:, 2]
        y_lo, y_hi = y.min() - margin_y_lo, y.max() + margin_y_hi
        z_lo, z_hi = z.min() - margin_z, z.max() + margin_z

        extents = np.array([x_max - x_min, y_hi - y_lo, z_hi - z_lo])
        center = np.array([x_min, y_lo, z_lo]) + extents / 2
        block = trimesh.creation.box(extents=extents)
        block.apply_translation(center)

        # always sized to THIS call's own margins -- reusing a pre-existing
        # self.slit_channel computed with different (possibly smaller)
        # extend_lo/hi would leave a blind pocket instead of a through cut
        cut = self.compute_slit_channel(extend_lo=margin_y_lo + 10, extend_hi=margin_y_hi + 10)
        cut = cut.copy()
        cut.vertices = cut.vertices + slot_clearance * cut.vertex_normals
        frame = block.difference(cut, engine="manifold")

        bolt_y = np.linspace(y_lo + bolt_inset, y_hi - bolt_inset, n_bolts)
        x_c, z_c = (x_min + x_max) / 2, (z_lo + z_hi) / 2
        for by in bolt_y:
            hole = trimesh.creation.cylinder(radius=d_bolt / 2, height=extents[2] * 1.2,
                                             sections=24)
            hole.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
            hole.apply_translation([x_c, by, z_c])
            frame = frame.difference(hole, engine="manifold")

        self.slit_frame = frame
        return frame

    # ── export / visualisation ──────────────────────────────────────────────

    @staticmethod
    def export_stl(path, mesh):
        """Write one trimesh mesh (e.g. self.slit_frame) to `path` (binary
        STL, inferred from the .stl extension). Returns `path`."""
        mesh.export(path)
        return path

    @staticmethod
    def export_stl_pieces(folder, meshes):
        """Write {name: trimesh mesh} to `folder`/name.stl each. Returns
        the dict of paths written."""
        import os
        os.makedirs(folder, exist_ok=True)
        paths = {}
        for name, mesh in meshes.items():
            p = os.path.join(folder, f"{name}.stl")
            mesh.export(p)
            paths[name] = p
        return paths

    def plot_formwork(self, meshes=None, opacity=1.0):
        """k3d view of {name: trimesh mesh} (default: self.slit_frame /
        self.slit_core if present), one colour per mesh."""
        if meshes is None:
            meshes = {}
            if hasattr(self, "slit_frame"):
                meshes["frame"] = self.slit_frame
            if hasattr(self, "slit_core"):
                meshes["core"] = self.slit_core
        colors = [FRAME_COLOR, CORE_COLOR, 0x44cc44, 0xff4444, 0xaa44ff]
        plot = k3d.plot(grid_visible=True)
        for idx, (name, mesh) in enumerate(meshes.items()):
            plot += k3d.mesh(
                mesh.vertices.astype(np.float32), mesh.faces.astype(np.uint32),
                color=colors[idx % len(colors)], opacity=opacity, side="double",
                name=name,
            )
        return plot
