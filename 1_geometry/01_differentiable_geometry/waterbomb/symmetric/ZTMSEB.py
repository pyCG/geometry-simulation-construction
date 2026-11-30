"""
Zero-Thickness Module with Slits Extended Bolts (ZTMSEB) — reads bolt data from TMSEB.

Stores bolt positions as structured arrays and provides a combined plot.
"""
import numpy as np
import k3d


class ZTMSEB:

    def zero_thick_module_slits_extended_bolts(self):
        """Build X_ur_ZTMSEB and I_ur_SURFACES_ZTMSEB from TMSEB bolt data.

        Requires thick_module_slits_extended_bolts() to have been called first.
        Appends the four bolt points per entry to the TMSEB node array and
        stores a flat list of all bolt shaft pairs for easy iteration.
        """
        self.X_ur_ZTMSEB = self.X_ur_TMSEB.copy()
        self.I_ur_SURFACES_ZTMSEB = list(self.I_ur_SURFACES_TMSEB)

        self.bolt_shafts = []   # list of (c_outer, c_outer_proj, c_inner, c_inner_proj)

        for entry in self.bolt_entries:
            c_o  = entry["c_outer"]
            c_op = entry["c_outer_proj"]
            c_i  = entry["c_inner"]
            c_ip = entry["c_inner_proj"]

            base = len(self.X_ur_ZTMSEB)
            self.X_ur_ZTMSEB = np.vstack([self.X_ur_ZTMSEB, c_o, c_op, c_i, c_ip])

            # connectivity: outer shaft quad, inner shaft quad
            self.I_ur_SURFACES_ZTMSEB.append([base, base + 1])      # outer shaft
            self.I_ur_SURFACES_ZTMSEB.append([base + 2, base + 3])  # inner shaft

            self.bolt_shafts.append((c_o, c_op, c_i, c_ip))

    def plot_ztmseb(self, show_point_labels=False, show_facet_labels=False,
                    surface_opacity=1, point_size=5):
        """Plot ZTMSEB surface with bolt shafts and points."""
        plot = self.plot_surfaces(
            [
                [self.X_ur_ZTMSEB, self.I_ur_SURFACES_ZTMSEB,
                 {"name": "ZTMSEB", "point_color": 0xff4444, "surface_color": 0x4488ff}],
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
