"""
Assembly instructions — placing catalogue modules on the quadrants of a
reference module.

A neighbour module sits on the UR corner (quadrant 1) of a reference
module through the rigid motion used by the TMSE extension construction:

    T_1(p) = rotate_point(p * s_ll, R_x, e_x_y_vector * s_ll)
             + s_h_ij + 2 * e_x_y_vector

T_1 is an involution — a 2-fold rotation about an axis through the shared
corner (its linear part squares to the identity and A_1 b_1 + b_1 = 0), so
the corner relation is mutual: seen from the attached module, the
reference module sits on ITS ur corner as well.  The other quadrants are
the conjugates of T_1 by the module's own symmetries:

    quadrant 2 (ul):  T_2 = M_x . T_1 . M_x    (x-mirror)
    quadrant 3 (ll):  T_3 = S_z . T_1 . S_z    (180 deg about z = s_ll)
    quadrant 4 (lr):  T_4 = M_y . T_1 . M_y    (y-mirror)

each again an involution about the respective corner axis.  A diagonal
strip therefore alternates quadrants ([0,1,1], [1,2,3], [2,3,1], ...);
repeating the same quadrant twice returns to the reference position.

An assembly is described by a list called ``instructions``; each entry is

    [ref, new, quadrant, type]

    ref       index of the reference module — module 0 is the main E
              module: always present, always plotted as standard
    new       index of the module being placed (any not yet used)
    quadrant  corner of the reference module: 1 = ur, 2 = ul, 3 = ll, 4 = lr
    type      catalogue type of the new module (id 0-8 or name, e.g. "Q_ur")

With an empty (or missing) list only module 0 is produced.  Every placed
module carries its layered reinforcement when the kind has one
(TMS / TMSE / TMSEB) — the zero-thickness Z* kinds and TM have none.

rectangle_instructions(n_x, n_y) gives the list of the rectangle of
n_x x n_y units (quarters at the corners, halves on the edges, full modules
inside), the same list as the assembly finder and the Grasshopper model.
"""
from collections import deque

import numpy as np
import k3d
import ipywidgets

from .catalogue import SURFACE_OPACITY, WARP_COLOR, WEFT_COLOR

#: quadrant of the new piece seen from the reference, by the world direction (sign x, sign y) between them
QUADRANT_OF = {(1, 1): 1, (-1, 1): 2, (-1, -1): 3, (1, -1): 4}
#: catalogue type seen after a half turn about z (rotated lattice sites)
_TURN = {"Q_ur": "Q_ll", "Q_ll": "Q_ur", "Q_ul": "Q_lr", "Q_lr": "Q_ul",
         "V_r": "V_l", "V_l": "V_r", "H_u": "H_l", "H_l": "H_u", "E": "E"}


def lattice_pieces(n_x, n_y):
    """Pieces of the n_x x n_y rectangle of units on the module lattice.

    Sites (i, j) with 0 <= i <= 2 n_x, 0 <= j <= 2 n_y and i + j even carry
    one piece each: quarters at the four corners, halves on the edges, full
    modules inside.  type_global names the piece in the world frame (the part
    of a full module that lies inside the rectangle), type is the catalogue
    type in the piece's own frame, which differs on the rotated sites (odd
    i - 1, module 0 sits at (1, 1)).  Returns dicts (i, j, type, type_global,
    rotated)."""
    pieces = []
    for i in range(0, 2 * n_x + 1):
        for j in range(0, 2 * n_y + 1):
            if (i + j) % 2:
                continue
            left, right = i == 0, i == 2 * n_x
            bottom, top = j == 0, j == 2 * n_y
            if (left or right) and (bottom or top):
                t = {(True, True): "Q_ur", (False, True): "Q_ul",
                     (True, False): "Q_lr", (False, False): "Q_ll"}[(left, bottom)]
            elif left:
                t = "V_r"
            elif right:
                t = "V_l"
            elif bottom:
                t = "H_u"
            elif top:
                t = "H_l"
            else:
                t = "E"
            rotated = (i - 1) % 2 == 1
            pieces.append(dict(i=i, j=j, type=_TURN[t] if rotated else t, type_global=t, rotated=rotated))
    return pieces


def rectangle_instructions(n_x, n_y):
    """Instruction list [ref, new, quadrant, type] of the n_x x n_y rectangle.

    Breadth-first over the lattice from module 0 at site (1, 1); every site is
    reached from a diagonal neighbour, the quadrant being the world direction
    from the reference to the new piece.  Returns (instructions, pieces) with
    the pieces in module-index order (module 0 first)."""
    n_x, n_y = int(n_x), int(n_y)
    if n_x < 1 or n_y < 1:
        raise ValueError("n_x and n_y must be >= 1")
    by_site = {(p["i"], p["j"]): p for p in lattice_pieces(n_x, n_y)}
    start = (1, 1)
    index = {start: 0}
    order = [by_site[start]]
    instructions = []
    queue = deque([start])
    while queue:
        i, j = queue.popleft()
        for (sx, sy), q in QUADRANT_OF.items():
            s = (i + sx, j + sy)
            if s in by_site and s not in index:
                index[s] = len(order)
                order.append(by_site[s])
                instructions.append([index[(i, j)], index[s], q, by_site[s]["type"]])
                queue.append(s)
    for k, p in enumerate(order):
        p["index"] = k
    return instructions, order


#: (point_color, surface_color) per module index — module 0 is standard
MODULE_COLORS = [
    (0xff4444, 0x4488ff),
    (0x44cc44, 0xff8800),
    (0xff44ff, 0x00bbbb),
    (0xffaa00, 0xaa00ff),
    (0x4488ff, 0x228822),
    (0xcc4444, 0x886600),
]


class AssemblyInstructions:
    """Mixin that assembles catalogue modules from an ``instructions``
    list and visualises the result (with reinforcement for the
    non-zero-thickness kinds that have it)."""

    QUADRANTS = {1: "ur", 2: "ul", 3: "ll", 4: "lr"}

    #: world-frame (x, y) sign of each quadrant and the reverse lookup —
    #: the quadrant of an instruction always names this GLOBAL direction
    #: from the reference to the new module, for every catalogue type
    QUADRANT_SIGNS = {1: (1, 1), 2: (-1, 1), 3: (-1, -1), 4: (1, -1)}
    QUADRANT_SIGNS_INV = {v: k for k, v in QUADRANT_SIGNS.items()}

    # ── quadrant transforms ───────────────────────────────────────────────────

    def _quadrant_transforms(self):
        """Affine maps {quadrant: (A, b)} placing a neighbour module on
        each corner of a reference module, in the reference module's own
        frame (global position = A @ p + b)."""
        if not hasattr(self, "s_h_ij"):
            if not hasattr(self, "X_ur_ZTM"):
                self.zero_thickness_module()
            self.compute_translation_vector()

        S_z = np.diag([-1.0, -1.0, 1.0])    # 180 deg about z (= diag(s_ll))
        M_x = np.diag([-1.0, 1.0, 1.0])
        M_y = np.diag([1.0, -1.0, 1.0])
        c = (self.e_x_y_vector * self.s_ll).astype(float)

        # quadrant 1 — the given UR rule
        A_1 = self.R_x @ S_z
        b_1 = c - self.R_x @ c + self.s_h_ij + 2 * self.e_x_y_vector

        # quadrants 2-4 — conjugates by the module's own symmetries
        def conjugate(M):
            return M @ A_1 @ M, M @ b_1

        A_2, b_2 = conjugate(M_x)
        A_3, b_3 = conjugate(S_z)
        A_4, b_4 = conjugate(M_y)

        return {1: (A_1, b_1), 2: (A_2, b_2), 3: (A_3, b_3), 4: (A_4, b_4)}

    # ── assembly ──────────────────────────────────────────────────────────────

    def assemble_instructions(self, kind="TMSE", instructions=None, tol=1e-6):
        """Assemble modules of *kind* according to *instructions*.

        Returns a list of module dicts (module 0 first, then instruction
        order) with keys:

            index, type      module index and catalogue type name
            ref, quadrant    how it was placed (None for module 0)
            transform        (A, b) global rigid motion of the module
            X, I             transformed surface nodes + face loops
            X_LR             {t: {'warp': (X, I), 'weft': (X, I)}} folded
                             reinforcement, transformed — only for kinds
                             that have one (TMS / TMSE / TMSEB)
        """
        instructions = instructions if instructions is not None else []
        T_q = self._quadrant_transforms()

        modules = {0: {"index": 0, "type": "E", "ref": None, "quadrant": None,
                       "transform": (np.eye(3), np.zeros(3))}}
        order = [0]

        for entry in instructions:
            if len(entry) != 4:
                raise ValueError(f"instruction {entry!r} must be [ref, new, quadrant, type]")
            ref, new, quadrant, part = entry
            if ref not in modules:
                raise ValueError(f"instruction {entry!r}: reference module {ref} not defined yet")
            if new in modules:
                raise ValueError(f"instruction {entry!r}: module index {new} already used")
            if quadrant not in self.QUADRANTS:
                raise ValueError(f"instruction {entry!r}: quadrant must be one of {self.QUADRANTS}")
            name, _ = self._catalogue_signs(part)

            A_ref, b_ref = modules[ref]["transform"]
            # the quadrant names a WORLD direction from the reference to the
            # new module: re-express it as the reference-local quadrant that
            # points there, instead of composing it with the reference's own
            # rotation (which would flip the direction for a rotated
            # reference).  The new module attaches at the reference's global
            # quadrant corner, so its catalogue type must be the quarter/half
            # that mates there (e.g. a global-q1 corner takes a Q_ll filler).
            v = np.array([*self.QUADRANT_SIGNS[quadrant], 0.0])
            sx, sy = np.sign(A_ref.T @ v)[:2]
            q_local = self.QUADRANT_SIGNS_INV.get((int(sx), int(sy)), quadrant)
            A_q, b_q = T_q[q_local]
            modules[new] = {"index": new, "type": name, "ref": ref,
                            "quadrant": quadrant, "quadrant_local": q_local,
                            "transform": (A_ref @ A_q, A_ref @ b_q + b_ref)}
            order.append(new)

        assembled = []
        for idx in order:
            m = modules[idx]
            A, b = m["transform"]
            X, I = self.catalogue_surfaces(kind, m["type"], tol)
            m["X"] = X @ A.T + b
            m["I"] = I
            if kind in self._CAT_LR_KINDS:
                LR = self.catalogue_reinforcement(kind, m["type"], "folded", tol)
                m["X_LR"] = {
                    t: {d: (Xb @ A.T + b, Ib) for d, (Xb, Ib) in per_dir.items()}
                    for t, per_dir in LR.items()
                }
            assembled.append(m)
        return assembled

    def assembly_connections(self, assembled, tol=1e-6):
        """Every corner connection of an assembly, instruction-explicit or
        not.  Modules i and j are connected iff j's placement equals i's
        quadrant-q transform (transform_j = transform_i ∘ T_q) — the same
        relation assemble_instructions uses to place a module.  Because
        T_q is an involution the relation is mutual with the SAME local
        quadrant on both sides, so neighbours that merely share a corner
        without being each other's instruction reference (a grid module
        touches up to four corners, its instruction names one) are found
        too.  Returns [(ref_index, new_index, quadrant), ...] with each
        unordered pair once (lower index as reference) and *quadrant* the
        corner in BOTH modules' local frames."""
        T_q = self._quadrant_transforms()
        by_index = sorted(assembled, key=lambda m: m["index"])
        conns = []
        for a, mi in enumerate(by_index):
            A_i, b_i = mi["transform"]
            for mj in by_index[a + 1:]:
                A_j, b_j = mj["transform"]
                for q, (A_q, b_q) in T_q.items():
                    if (np.allclose(A_j, A_i @ A_q, atol=tol)
                            and np.allclose(b_j, A_i @ b_q + b_i, atol=tol)):
                        conns.append((mi["index"], mj["index"], q))
                        break
        return conns

    # ── visualisation ─────────────────────────────────────────────────────────

    def plot_instructions(self, kind="TMSE", instructions=None,
                          show_point_labels=False, show_facet_labels=False,
                          show_module_labels=True, module_label_size=3.0,
                          reinforcement=True, point_size=5, tol=1e-6):
        """k3d plot of an instruction assembly, with a slider controlling
        the surface opacity.  Module 0 is always drawn; the reinforcement
        is drawn for the kinds that have one unless *reinforcement* is
        False.  Point / facet index labels are off unless
        *show_point_labels* / *show_facet_labels* is True.  Each module's
        index (the ``new`` value of its instruction) is labelled at the
        module centroid unless *show_module_labels* is False —
        *module_label_size* scales that text."""
        assembled = self.assemble_instructions(kind, instructions, tol)

        geometries = []
        for m in assembled:
            pc, sc = MODULE_COLORS[m["index"] % len(MODULE_COLORS)]
            geometries.append([m["X"], m["I"],
                               {"name": f"module {m['index']} ({m['type']})",
                                "point_color": pc, "surface_color": sc}])
        plot = self.plot_surfaces(
            geometries,
            show_point_labels=show_point_labels,
            show_facet_labels=show_facet_labels,
            surface_opacity=SURFACE_OPACITY,
            point_size=point_size,
        )

        if show_module_labels:
            for m in assembled:
                pc, _ = MODULE_COLORS[m["index"] % len(MODULE_COLORS)]
                centroid = np.asarray(m["X"], dtype=np.float64).mean(axis=0)
                plot += k3d.text(
                    str(m["index"]), position=centroid.tolist(),
                    color=pc, size=module_label_size, label_box=True,
                    name=f"module {m['index']} index label",
                )

        if reinforcement and kind in self._CAT_LR_KINDS:
            for m in assembled:
                for t, per_dir in m["X_LR"].items():
                    for direction, (Xb, Ib) in per_dir.items():
                        if len(Ib) == 0:
                            continue
                        color = WARP_COLOR if direction == "warp" else WEFT_COLOR
                        plot += k3d.lines(
                            Xb.astype(np.float32), Ib.astype(np.uint32),
                            indices_type="segment", shader="simple", color=color,
                            name=f"module {m['index']} {direction} t={t}",
                        )

        slider = ipywidgets.FloatSlider(
            value=SURFACE_OPACITY, min=0.0, max=1.0, step=0.05,
            description="opacity",
        )
        for obj in plot.objects:
            if isinstance(obj, k3d.objects.Mesh):
                ipywidgets.jslink((slider, "value"), (obj, "opacity"))
        return ipywidgets.VBox([slider, plot])
