"""
k3d visualisation helpers for the Waterbomb module.
"""
import numpy as np
import k3d


class Plot:

    @staticmethod
    def _triangulate_face(pts2d):
        """Ear-clipping triangulation of a 2D polygon."""
        def cross2(o, a, b):
            return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

        def pt_in_tri(p, a, b, c):
            d1, d2, d3 = cross2(p, a, b), cross2(p, b, c), cross2(p, c, a)
            return not ((d1 < 0 or d2 < 0 or d3 < 0) and (d1 > 0 or d2 > 0 or d3 > 0))

        n = len(pts2d)
        if n < 3:
            return []
        if n == 3:
            return [[0, 1, 2]]

        area2 = sum(cross2(pts2d[0], pts2d[i], pts2d[i + 1]) for i in range(1, n - 1))
        remaining = list(range(n)) if area2 > 0 else list(range(n - 1, -1, -1))

        tris = []
        max_iter = n * n + n
        it = 0
        i = 0
        while len(remaining) > 3 and it < max_iter:
            it += 1
            m = len(remaining)
            a, b, c = remaining[(i - 1) % m], remaining[i % m], remaining[(i + 1) % m]
            pa, pb, pc = pts2d[a], pts2d[b], pts2d[c]
            if cross2(pa, pb, pc) > 1e-10:
                if not any(
                    pt_in_tri(pts2d[remaining[j]], pa, pb, pc)
                    for j in range(m) if remaining[j] not in (a, b, c)
                ):
                    tris.append([a, b, c])
                    remaining.pop(i % m)
                    i = max(0, i - 1)
                    continue
            i = (i + 1) % len(remaining)

        if len(remaining) == 3:
            tris.append(list(remaining))
        return tris

    def plot_surfaces(
        self,
        geometries,
        point_size=8.0,
        surface_opacity=1,
        label_size=1.0,
        show_point_labels=False,
        show_facet_labels=False,
    ):
        """Plot one or more meshes in a single k3d scene."""
        default_colors = [
            (0xff4444, 0xff8800),
            (0x4488ff, 0x0044cc),
            (0x44cc44, 0x228822),
            (0xff44ff, 0xaa00aa),
        ]

        plot = k3d.plot(grid_visible=True)

        for idx, entry in enumerate(geometries):
            pts = np.asarray(entry[0], dtype=np.float64)
            surfaces = entry[1]
            opts = entry[2] if len(entry) > 2 else {}

            pc, sc = default_colors[idx % len(default_colors)]
            point_color = opts.get("point_color", pc)
            surface_color = opts.get("surface_color", sc)
            name = opts.get("name", f"geometry {idx}")

            plot += k3d.points(
                pts.astype(np.float32), point_size=point_size, color=point_color,
                shader="3d", name=f"{name} - nodes",
            )

            if show_point_labels:
                for i, p in enumerate(pts):
                    plot += k3d.text(
                        str(i), position=p.tolist(),
                        color=point_color, size=label_size, label_box=True,
                    )

            for f_idx, face in enumerate(surfaces):
                if len(face) < 3:
                    continue
                face_pts = pts[face]
                n = len(face_pts)
                centroid = face_pts.mean(axis=0)

                # Newell normal
                nrm = np.zeros(3)
                for kk in range(n):
                    p1, p2 = face_pts[kk], face_pts[(kk + 1) % n]
                    nrm += np.cross(p1, p2)
                nrm_len = np.linalg.norm(nrm)
                if nrm_len < 1e-10:
                    continue
                nrm /= nrm_len
                e1 = face_pts[1] - face_pts[0]
                e1_len = np.linalg.norm(e1)
                if e1_len < 1e-10:
                    continue
                u_ax = e1 / e1_len
                v_ax = np.cross(nrm, u_ax)

                origin = face_pts[0]
                pts2d = np.column_stack(
                    [
                        face_pts @ u_ax - origin @ u_ax,
                        face_pts @ v_ax - origin @ v_ax,
                    ]
                )

                tris_local = self._triangulate_face(pts2d)
                if not tris_local:
                    continue
                tris = np.array(tris_local, dtype=np.uint32)

                plot += k3d.mesh(
                    face_pts.astype(np.float32), tris,
                    color=surface_color, opacity=surface_opacity,
                    side="double", name=f"{name} - face {f_idx}",
                )
                if show_facet_labels:
                    plot += k3d.text(
                        str(f_idx), position=centroid.tolist(),
                        color=surface_color, size=label_size, label_box=True,
                    )

        return plot

    def plot_intersection_k3d(
        self,
        points_a, conn_a, points_b, conn_b,
        seg_points_array=None, domain_points=None,
        colors=(0xff7043, 0x1565c0, 0xaa00ff),
        point_size=10,
    ):
        plot = k3d.plot(grid_visible=True)

        plot += k3d.mesh(points_a.astype(np.float64), conn_a.astype(np.uint32), color=colors[0], opacity=0.25)
        plot += k3d.mesh(points_b.astype(np.float64), conn_b.astype(np.uint32), color=colors[1], opacity=0.25)

        for i in np.unique(conn_a):
            p = points_a[i]
            plot += k3d.points(p[np.newaxis].astype(np.float64), point_size=point_size, color=colors[0])
            plot += k3d.text(str(i), position=p.astype(np.float64), color=colors[0], size=1.0)

        for j in np.unique(conn_b):
            p = points_b[j]
            plot += k3d.points(p[np.newaxis].astype(np.float64), point_size=point_size, color=colors[1])
            plot += k3d.text(str(j), position=p.astype(np.float64), color=colors[1], size=1.0)

        if seg_points_array is not None and len(seg_points_array) >= 2:
            assert seg_points_array.shape[1] == 3
            assert seg_points_array.shape[0] % 2 == 0
            for i in range(0, len(seg_points_array), 2):
                p0, p1 = seg_points_array[i], seg_points_array[i + 1]
                plot += k3d.line(np.array([p0, p1], dtype=np.float64), color=colors[2], width=0.03)

        if domain_points is not None:
            for kk, pt in enumerate(domain_points):
                plot += k3d.points(pt[np.newaxis].astype(np.float64), point_size=point_size, color=0x006400)
                plot += k3d.text(f"d{kk}", position=pt.astype(np.float64), color=0x006400, size=1)

        if seg_points_array is not None and len(seg_points_array) >= 2:
            for i in range(0, len(seg_points_array), 2):
                p0, p1 = seg_points_array[i], seg_points_array[i + 1]
                plot += k3d.line(np.array([p0, p1], dtype=np.float64), color=colors[2], width=0.03)
                plot += k3d.points(p0[np.newaxis].astype(np.float64), color=0x00ff00, point_size=point_size)
                plot += k3d.text(f"s{i}", position=p0.astype(np.float64), color=0x00ff00, size=1)
                plot += k3d.points(p1[np.newaxis].astype(np.float64), color=0x00ff00, point_size=point_size)
                plot += k3d.text(f"s{i+1}", position=p1.astype(np.float64), color=0x00ff00, size=1)

        return plot
