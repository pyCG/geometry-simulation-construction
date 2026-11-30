import numpy as np
import k3d

LAYER_COLORS = [0xff0000, 0x00cc00, 0x0088ff, 0xffaa00, 0xaa00ff]


class SheetLayers:
    """
    Mixin that adds cross-sectional layer node computation and visualisation
    to WaterbombModule.

    Each compute_*_L method accepts an optional ``layers`` argument (list of
    z-heights).  When omitted, ``self.layers`` is used.

    Attributes set by each compute_* call
    --------------------------------------
    X_ur_TM_L    / I_ur_TM_L
    X_ur_TMS_L   / I_ur_TMS_L
    X_ur_TMSB_L  / I_ur_TMSB_L
    X_ur_TMSE_L  / I_ur_TMSE_L
    X_ur_TMSEB_L / I_ur_TMSEB_L
    """

    # ── internal helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _compute_layer_nodes(X_ref, N_base, layers, h, node_pairs=None):
        """
        Interpolate layer nodes between lower (X_ref[:N_base]) and upper
        (X_ref[N_base:2*N_base]).  Optionally append extra nodes from
        node_pairs (list of [i, j] indices into X_ref).
        Returns dict {t: node_array}.
        """
        X_lower = X_ref[:N_base]
        X_upper = X_ref[N_base:2 * N_base]
        X_L = {}
        for t in layers:
            alpha = t / h
            X_base = (X_lower + alpha * (X_upper - X_lower)).copy()
            if node_pairs:
                extra = [X_ref[i] + alpha * (X_ref[j] - X_ref[i]) for i, j in node_pairs]
                X_base = np.vstack([X_base, extra])
            X_L[t] = X_base
        return X_L

    def _triangulate_faces(self, X_layer, I_L):
        """Return a (M, 3) uint32 triangle index array, or None if I_L is empty."""
        tris = []
        for face in I_L:
            fp = X_layer[face]
            nrm = np.zeros(3)
            for kk in range(len(fp)):
                nrm += np.cross(fp[kk], fp[(kk + 1) % len(fp)])
            nrm /= np.linalg.norm(nrm)
            u_ax = (fp[1] - fp[0]) / np.linalg.norm(fp[1] - fp[0])
            v_ax = np.cross(nrm, u_ax)
            pts2d = np.column_stack([fp @ u_ax - fp[0] @ u_ax, fp @ v_ax - fp[0] @ v_ax])
            for tri in self._triangulate_face(pts2d):
                tris.append([face[tri[0]], face[tri[1]], face[tri[2]]])
        return np.array(tris, dtype=np.uint32) if tris else None

    def _plot(self, X_ref, I_surfaces_ref, X_L, I_L, label):
        """Build and display a k3d plot; return the plot object."""
        plot = k3d.plot(grid_visible=False)

        for face in I_surfaces_ref:
            face = list(face)
            loop = np.vstack([X_ref[i] for i in face] + [X_ref[face[0]]]).astype(np.float32)
            plot += k3d.line(loop, color=0xaaaaaa, width=0.5)
        plot += k3d.points(X_ref.astype(np.float32), point_size=3, color=0xaaaaaa)
        for i, p in enumerate(X_ref):
            plot += k3d.text(str(i), position=p.tolist(), color=0xaaaaaa, size=0.8, label_box=True)

        for idx, t in enumerate(self._layers):
            color = LAYER_COLORS[idx % len(LAYER_COLORS)]
            X_layer = X_L[t]

            plot += k3d.points(X_layer.astype(np.float32), point_size=5, color=color,
                               name=f"{label} layer t={t} nodes")
            for i, p in enumerate(X_layer):
                plot += k3d.text(str(i), position=p.tolist(), color=color, size=0.8, label_box=True)

            tris = self._triangulate_faces(X_layer, I_L)
            if tris is not None:
                plot += k3d.mesh(X_layer.astype(np.float32), tris, color=color, opacity=0.7,
                                 side='double', name=f"{label} layer t={t}")
                for fi, face in enumerate(I_L):
                    centroid = np.mean(X_layer[face], axis=0)
                    plot += k3d.text(str(fi), position=centroid.tolist(), color=color,
                                     size=1.0, label_box=True)

        return plot

    # ── public compute methods ────────────────────────────────────────────────

    def compute_TM_L(self, layers=None):
        self._layers = layers if layers is not None else self.layers
        N = len(self.X_ur_ZTM)
        self.X_ur_TM_L = self._compute_layer_nodes(self.X_ur_TM, N, self._layers, self.h)
        self.I_ur_TM_L = list(self.I_ur_SURFACES_ZTM)

    def compute_TMS_L(self, layers=None, factor=0.5, node_pairs=None, I_L=None):
        self._layers = layers if layers is not None else self.layers
        self.thick_module_slits(factor=factor)
        N = len(self.X_ur_ZTM)
        if node_pairs is None:
            node_pairs = [
                [24, 27],
                [25, 28],
                [26, 30],
                [1, 29],
            ]
        self.X_ur_TMS_L = self._compute_layer_nodes(self.X_ur_TMS, N, self._layers, self.h,
                                                     node_pairs=node_pairs)
        self.I_ur_TMS_L = I_L if I_L is not None else [
            [7, 8, 4, 3],               # 0
            [8, 9, 5, 4],               # 1
            [9, 10, 6, 5],              # 2
            [3, 4, 1, 0],               # 3
            [4, 5, 1],                  # 4
            [2, 12, 13, 14, 15, 1, 5],  # 5
            [5, 6, 11, 2],              # 6
        ]

    def compute_TMSE_L(self, layers=None, node_pairs=None, I_L=None):
        self._layers = layers if layers is not None else self.layers
        self.thick_module_slits_extended()
        N = len(self.X_ur_ZTM)
        if node_pairs is None:
            node_pairs = [
                [24, 27],
                [25, 28],
                [26, 30],
                [31, 32],
                [1, 29],
            ]
        self.X_ur_TMSE_L = self._compute_layer_nodes(self.X_ur_TMSE, N, self._layers, self.h,
                                                      node_pairs=node_pairs)
        self.I_ur_TMSE_L = I_L if I_L is not None else [
            [7, 8, 4, 3],               # 0
            [8, 9, 5, 4],               # 1
            [9, 10, 6, 5],              # 2
            [3, 4, 1, 15, 0],           # 3
            [4, 5, 1],                  # 4
            [2, 12, 13, 14, 16, 1, 5],  # 5
            [5, 6, 11, 2],              # 6
        ]

    def compute_TMSEB_L(self, layers=None, node_pairs=None, I_L=None, **bolt_kwargs):
        self._layers = layers if layers is not None else self.layers
        self.thick_module_slits_extended_bolts(**bolt_kwargs)
        N = len(self.X_ur_ZTM)
        if node_pairs is None:
            node_pairs = [
                [24, 27],
                [25, 28],
                [26, 30],
                [31, 32],
                [1, 29],
                [40, 39],
                [43, 44],
                [41, 42],
                [46, 45],
            ]
        self.X_ur_TMSEB_L = self._compute_layer_nodes(self.X_ur_TMSEB, N, self._layers, self.h,
                                                       node_pairs=node_pairs)
        self.I_ur_TMSEB_L = I_L if I_L is not None else [
            [7, 8, 4, 3],               # 0
            [8, 9, 5, 4],               # 1
            [9, 10, 6, 5],              # 2
            [3, 4, 1, 15, 0],           # 3
            [4, 5, 1],                  # 4
            [2, 12, 13, 14, 16, 1, 5],  # 5
            [5, 6, 11, 2],              # 6
        ]

    def compute_TMSB_L(self, layers=None, node_pairs=None, I_L=None, **bolt_kwargs):
        """TMS layers plus the crossings of the TMSB bolt axes with each
        layer (bolt_axes_TMSB, lower-sheet point first), interpolated like
        the node pairs of the other kinds."""
        self._layers = layers if layers is not None else self.layers
        self.thick_module_slits_bolts(**bolt_kwargs)
        self.compute_TMS_L(self._layers, node_pairs=node_pairs, I_L=I_L)
        self.X_ur_TMSB_L = {
            t: np.vstack([X] + [lo + (t / self.h) * (up - lo)
                                for lo, up in self.bolt_axes_TMSB])
            for t, X in self.X_ur_TMS_L.items()
        }
        self.I_ur_TMSB_L = list(self.I_ur_TMS_L)

    # ── public plot methods ───────────────────────────────────────────────────

    def plot_TM_L(self):
        return self._plot(self.X_ur_TM, self.I_ur_SURFACES_TM,
                          self.X_ur_TM_L, self.I_ur_TM_L, "TM")

    def plot_TMS_L(self):
        return self._plot(self.X_ur_TMS, self.I_ur_SURFACES_TMS,
                          self.X_ur_TMS_L, self.I_ur_TMS_L, "TMS")

    def plot_TMSE_L(self):
        return self._plot(self.X_ur_TMSE, self.I_ur_SURFACES_TMSE,
                          self.X_ur_TMSE_L, self.I_ur_TMSE_L, "TMSE")

    def plot_TMSEB_L(self):
        return self._plot(self.X_ur_TMSEB, self.I_ur_SURFACES_TMSEB,
                          self.X_ur_TMSEB_L, self.I_ur_TMSEB_L, "TMSEB")
