"""
Kinematic parameters and folded-state geometry for the Waterbomb module.
"""
import warnings

import numpy as np

from .. import dual as D


class Kinematics:

    def __init__(
        self,
        a=150,
        b=400,
        c=100,
        e_x=40,
        e_y=20,
        gamma=0.524,
        h=15,
        s_width=12.7,
        s_depth=28,
        layers=None,
        l_x=12.7,
        l_y=12.7,
        c_reinf=0.0,
        margin=1.0,
        bolt_config=None,
        e_b=20,
        d_min=None,
        d1=0,
        d2=0,
        d_b=12.0,
        d_head=None,
        h_head=None,
        n_seg=32,
        s_x=None,
        s_y=None,
    ):
        self.a = a
        self.b = b
        self.c = c
        self.e_x = e_x
        self.e_y = e_y
        self.e_y_vector = np.array([0, self.e_y, 0])
        self.e_x_vector = np.array([self.e_x, 0, 0])
        self.e_x_y_vector = np.array([self.e_x, self.e_y, 0])
        self.gamma = gamma
        self.h = h
        # slit width (x) and depth (y) of the design record; stored on the module and
        # carried into the exports, not used by the geometric construction (the slits
        # come from the intersection with the neighbour, TMS.py, opened by e_x, e_y)
        if s_x is not None or s_y is not None:
            warnings.warn("s_x / s_y were renamed s_width / s_depth (slit width and depth)",
                          DeprecationWarning, stacklevel=2)
            s_width = s_x if s_x is not None else s_width
            s_depth = s_y if s_y is not None else s_depth
        self.s_width = s_width
        self.s_depth = s_depth
        self.layers = layers if layers is not None else [7.5]

        # layered reinforcement (LR): grid spacings l_x / l_y, boundary
        # setback c_reinf shifting the bar ends off the external boundaries
        # (fold lines and symmetry axes stay exact), grid-line margin —
        # defaults for compute_<kind>_LR, overridable per call
        self.l_x = l_x
        self.l_y = l_y
        self.c_reinf = c_reinf
        self.margin = margin
        if self.l_x <= 0 or self.l_y <= 0:
            raise ValueError(f"l_x = {self.l_x}, l_y = {self.l_y} must be positive")
        if self.c_reinf < 0:
            raise ValueError(f"c_reinf = {self.c_reinf} must be non-negative")

        # bolt positioning (TMSEB): per-bolt [ref_node_id, facet_id, proj_sign]
        # or the long form [ref_node_id, facet_id, proj_sign, e_b, d1, d2] to
        # shift one bolt alone; e_b = edge distance from the reference corner,
        # d1/d2 = offsets along the two corner edge unit vectors (v1, v2)
        self.bolt_config = (list(bolt_config) if bolt_config is not None
                            else [[23, 13, -1], [31, 3, +1]])
        self.e_b = e_b
        # minimum edge distance: when set, the edge of every bolt hole keeps it to the whole border of its facet (TMSEB.check_bolts)
        self.d_min = d_min
        self.d1 = d1
        self.d2 = d2

        # bolt solid geometry (Bolts / TMSEB_LR holes): shaft diameter d_b,
        # head diameter / height, ring discretisation
        self.d_b = d_b
        self.d_head = d_head if d_head is not None else 2.0 * d_b
        self.h_head = h_head if h_head is not None else 0.6 * d_b
        self.n_seg = n_seg
        if self.d_b <= 0:
            raise ValueError(f"d_b = {self.d_b} must be positive")
        if self.d_head <= self.d_b:
            raise ValueError(
                f"d_head = {self.d_head} must exceed the shaft diameter d_b = {self.d_b}"
            )
        if self.h_head <= 0:
            raise ValueError(f"h_head = {self.h_head} must be positive")

        self.h_vector = np.array([0, 0, self.h])

        # Validate that all layers are within (0, h]
        invalid = [l for l in self.layers if l <= 0 or l > self.h]
        if invalid:
            raise ValueError(
                f"layers {invalid} must be in range (0, {self.h}] (thickness domain)"
            )

        self.cg = np.cos(gamma)
        self.sg = np.sin(gamma)

        # folded geometry
        self.x_folded = a
        self.y_folded = (
            np.sqrt((b**2 * self.cg**2) - a**2 * (1 - self.sg)**2) / self.cg
        )
        self.z_folded = a * (1 - self.sg) / self.cg

        # folding angle.  Seen along x, the ridge fold V-U rises by
        # z_folded - c cos(gamma) over the fold width y_folded, and the rotation
        # that makes the ridge of the neighbouring cell parallel to it turns it
        # through twice that inclination.  The former arccos form returned only
        # the magnitude and so had the wrong sign whenever c < c_flat.
        self.theta = 2.0 * np.arctan2(self.z_folded - c * self.cg, self.y_folded)

        # np.cos of a float64 is float64 (the former dtype argument); a Dual parameter keeps its derivative
        ct = np.cos(self.theta)
        st = np.sin(self.theta)

        # high-precision rotation matrix
        self.R_x = D.asarr(
            [
                [1.0, 0.0, 0.0],
                [0.0, ct, -st],
                [0.0, st, ct],
            ]
        )

        # mirror signs
        self.s_ll = np.array([-1, -1, 1])
        self.s_lr = np.array([1, -1, 1])
        self.s_ul = np.array([-1, 1, 1])

    # ── legacy names ────────────────────────────────────────────────────────
    @property
    def s_x(self):
        """Deprecated alias of s_width."""
        warnings.warn("s_x was renamed s_width", DeprecationWarning, stacklevel=2)
        return self.s_width

    @property
    def s_y(self):
        """Deprecated alias of s_depth."""
        warnings.warn("s_y was renamed s_depth", DeprecationWarning, stacklevel=2)
        return self.s_depth
