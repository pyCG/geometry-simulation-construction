"""
Textile spacer clip for the casting formwork of a waterbomb module.

Two square pyramids stand base to base on the normal of a facet.  The lower
one rests with its apex on the formwork face, the upper one points at the
free face, and their bases clamp the textile at the depth of the
reinforcement layer.  A split pin on the lower piece passes through a mesh
opening of the textile and clicks into a socket of the upper piece, so the
two pieces hold the textile like a clip and stay in the concrete.  Each
pyramid is an open frame (TextileClip.frame): four ribs along its edges, a
ring at its base over the rovings, and on the axis the pin continued to the
lower apex or the housing of the socket, so the concrete fills the pyramids
through the open faces.

The thickness of a facet of the thick module is not h.  TM.py extrudes the
zero-thickness facets vertically by h, so a facet with unit normal n is
t = h |n_z| thick in its normal direction (the effective thickness), and the
reinforcement layer at the vertical height h/2 lies in its mid-plane, t/2
from either face.  The clip of a facet is built from its t: the two pyramids
are (t - t_x)/2 high, with the textile of thickness t_x between the bases.

    TextileClip        one clip design for a facet thickness t (checks raise)
    pin_faces, socket_faces   planar faces (outer and inner loops of shared vertices) of the
                       two pieces, the connectivity a CAD kernel closes into a solid without
                       a Boolean operation (Rhino side in GH-Rhino/gh_spacers.py)
    facet_thickness    {I..VII: t} of the upper-right quarter (TMSE facets), with an optional
                       vertical tolerance dz of the upper formwork per facet, t = (h - dz) |n_z|
    facet_textile_height  {I..VII: z_t}, the textile above the formwork face, z_m |n_z|
    place_clips        clips at mesh openings of the folded reinforcement grid
    fig_section        section through the axis, open and clicked, dimensioned
    fig_clip_3d        shaded 3D view, exploded and clicked, on a textile patch
    fig_module         the module with textile and clips (matplotlib)
    view_clip          k3d view of one clip on a textile patch
    view_module        k3d view of the module with textile and clips
    export_stl         pin and socket of every clip size used

Local frame of a clip: origin on the axis in the textile mid-plane, z along
the facet normal from the formwork face to the free face, x along the warp
rovings.  All lengths in mm.

Only numpy is imported at the top, so the module also runs in Rhino's Python
(trimesh, shapely and matplotlib are imported by the functions that need them).
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from waterbomb.symmetric.mapping import newell_normal

FACETS = ("I", "II", "III", "IV", "V", "VI", "VII")
E_Z = np.array([0.0, 0.0, 1.0])
RHO_PLA = 1.24e-3   # g/mm3

COLOUR = dict(pin=(0.93, 0.55, 0.15), socket=(0.25, 0.50, 0.80), textile=(0.12, 0.12, 0.12),
              module=(0.72, 0.72, 0.72), formwork=(0.55, 0.55, 0.55), band=(0.86, 0.86, 0.86))
K3D = dict(pin=0xed8c26, socket=0x4080cc, textile=0x202020, module=0xb8b8b8)


# ── one clip ─────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class TextileClip:
    """Spacer clip of a facet of thickness t.

    t       effective thickness of the facet (normal direction)
    marks   facet names engraved as Roman numerals on the +y face (marks[0]) and the -y face
            (marks[1], or marks[0] again) of both pieces, mark_depth deep, mark_height high,
            mark_stroke wide, mark_offset above the base edge along the slant
    z_t     depth of the textile mid-plane below the free face is t - z_t;
            z_t is its distance from the formwork face, default t/2
    t_x     textile thickness clamped between the two bases
    w_c     base side of both pyramids
    w_a     diameter of the rounded point of the cone (the pyramid ends in its apex, a point):
            the concave cone blends tangentially into a tip circle
            of radius w_a/2 whose pole lies on the formwork face (pin piece) or the free face
            (socket piece), so the spacer touches the formwork in one point; 0 for a sharp point
    d_p     pin diameter
    u       undercut of the hook head per side
    l_h     height of the lead-in cone of the hook head, the triangle that does the click
    l_c     land of the head: the full diameter d_p + 2u kept for l_c above the catch face
    d_t     tip diameter of the lead-in cone (default d_p - 2u), smaller for a longer, sharper head
    t_l     lip thickness of the socket, the hooks catch behind it
    s_p     slot width splitting the pin into two hooks
    l_s     slot depth below the base of the pin piece
    cl      radial clearance between pin and hole
    p       axial play of the head inside the cavity
    w_min   minimum wall around slot and cavity
    eps_lim strain limit of the hooks at the click
    frame   True opens the four faces of both pyramids: each pyramid is a
            frame of four ribs along its edges, a ring at its base over the
            rovings and the pin or the socket housing on its axis, so the
            concrete fills the pyramids; with marks set the two marked faces
            stay closed as plates of thickness w_e; False keeps the solid
            pyramids
    w_e     width of the ribs (square section)
    w_b     width of the base ring, measured inward from the base side
    b_z     thickness of the base ring and of the socket spokes along the axis
    a_p     printable slope, degrees over the bed (cone and pyramid): with a_p > 0 no face of a
            piece looks down at the bed flatter than a_p in its print orientation (pin piece tip
            down, socket piece base down), so the pieces print without support.  The pin piece
            gets the underside of its ring chamfered at a_p from the bore to the cone or the
            pyramid faces and its windows (between the ribs, or in the open sides of the pyramid,
            which are then plates) a pointed top of two planes at a_p under the ring; the socket
            piece gets a conical cavity roof at a_p, its housing up to the solid tip, and where
            its faces leave the bed flatter than a_p the ribs become fins and the plates solid
            sectors standing on the bed.  The catch faces of the hooks (u wide) stay flat.  0
            keeps the frame as drawn (flat ring underside and cavity ceiling)
    """
    t: float
    z_t: float | None = None
    t_x: float = 1.3
    w_c: float = 17.0
    w_a: float = 1.5
    d_p: float = 4.0
    u: float = 1.0
    l_h: float = 1.8
    l_c: float = 0.0           # cylindrical land of the head above the catch face, before the lead-in
    d_t: float | None = None   # tip diameter of the lead-in cone (default d_p - 2u)
    t_l: float = 1.2
    s_p: float = 2.0
    l_s: float = 5.0
    cl: float = 0.15
    p: float = 0.3
    w_min: float = 0.8
    eps_lim: float = 0.025
    n_seg: int = 48
    frame: bool = True
    w_e: float = 1.2
    w_b: float = 3.4
    b_z: float = 0.8
    shape: str = "cone"        # "cone": concave cone of revolution (base diameter w_c) blending into the rounded point;
                               # "pyramid": the square pyramid (base side w_c) ending in its apex, a point
    c_c: float = 0.03          # concavity of the cone, sagitta of the profile arc over its straight generatrix
    n_rib: int = 4             # ribs of the cone frame, at 45 deg to the axes so that the +-y sectors are the plates
    t_tip: float = 1.5         # solid tip of the cone frame at the formwork, along the axis (holds the tip ball)
    a_p: float = 0.0           # printable slope over the bed, degrees, both shapes (0 = the frame as drawn)
    marks: tuple = ()          # facet names engraved on the +y and -y faces (plates) of both pieces
    mark_depth: float = 0.5
    mark_height: float = 3.0
    mark_stroke: float = 0.8
    mark_offset: float = 1.2   # glyph bottom above the base edge, along the slant
    strict: bool = True        # False builds the geometry without raising on the checks (reference solids)

    def __post_init__(self):
        if self.z_t is None:
            object.__setattr__(self, "z_t", self.t / 2)
        if self.shape not in ("cone", "pyramid"):
            raise ValueError(f"shape {self.shape!r} is not 'cone' or 'pyramid'")
        if isinstance(self.marks, str):
            object.__setattr__(self, "marks", (self.marks,))
        object.__setattr__(self, "marks", tuple(self.marks))
        if self.strict:
            self.check()

    # derived lengths
    @property
    def h_1(self):
        """Height of the lower pyramid, formwork face to the textile."""
        return self.z_t - self.t_x / 2

    @property
    def h_2(self):
        """Height of the upper pyramid, textile to the free face."""
        return self.t - self.z_t - self.t_x / 2

    @property
    def z_formwork(self):
        return -self.z_t

    @property
    def z_free(self):
        return self.t - self.z_t

    @property
    def z_h(self):
        """Catch face of the hooks, the top of the lip."""
        return self.t_x / 2 + self.t_l

    @property
    def r_top(self):
        """Top radius of the lead-in cone, d_t / 2 or d_p / 2 - u."""
        return self.d_t / 2 if self.d_t is not None else self.d_p / 2 - self.u

    @property
    def z_land(self):
        """Top of the land of the head, where the lead-in cone starts."""
        return self.z_h + self.l_c

    @property
    def z_top(self):
        """Tip of the hook head."""
        return self.z_land + self.l_h

    @property
    def r_cavity(self):
        """Radius of the socket cavity, the head d_p/2 + u with the clearance cl."""
        return self.d_p / 2 + self.u + self.cl

    @property
    def z_roof(self):
        """Top of the cylindrical wall of the cavity.  The flat ceiling (a_p = 0) lies play p above
        the head tip; the conical roof at a_p keeps the play p over the head at its two corners,
        the catch edge (d_p/2 + u, z_land) and the tip edge (r_top, z_top)."""
        if self.a_p <= 0:
            return self.z_top + self.p
        k = math.tan(math.radians(self.a_p))
        r_c = self.r_cavity
        return max(self.z_h, self.z_land + self.p - (r_c - self.d_p / 2 - self.u) * k,
                   self.z_top + self.p - (r_c - self.r_top) * k)

    @property
    def z_cavity(self):
        """Ceiling of the socket cavity on the axis: play p above the head tip, or the apex of the
        conical roof at a_p."""
        if self.a_p <= 0:
            return self.z_roof
        return self.z_roof + self.r_cavity * math.tan(math.radians(self.a_p))

    @property
    def r_housing(self):
        """Radius of the socket housing, w_min around the cavity."""
        return self.r_cavity + self.w_min

    @property
    def z_housing(self):
        """Top of the socket housing, w_min above the cavity ceiling."""
        return self.z_cavity + self.w_min

    @property
    def slot_half(self):
        """Half length of the slot along x (the head passes through it)."""
        return (self.d_p + 2 * self.u + 2.0) / 2

    @property
    def w_tip(self):
        """Diameter of the rounded point: w_a on the cone; the pyramid ends in its apex, a point (0)."""
        return self.w_a if self.shape == "cone" else 0.0

    @property
    def r_tip(self):
        """Radius of the rounded point of the cone (the tip circle), 0 on the pyramid."""
        return self.w_tip / 2

    def z_apex(self, piece):
        """Plane of the centre of the tip circle of a piece, in the local z: r_tip below the formwork
        face for the pin piece, r_tip under the free face for the socket (the apex of the pyramid
        lies on these faces)."""
        return self.z_formwork + self.r_tip if piece == "pin" else self.z_free - self.r_tip

    def profile_parts(self, h, m=None):
        """(generatrix, tip) arrays of points (r, zeta) of the profile of one half.  The generatrix
        runs from the base rim (w_c/2, 0) to its tangent point on the tip circle: a circular arc bowed
        towards the axis by the sagitta c_c L over the chord of length L from the rim to the pole
        (c_c = 0 gives the straight tangent from the rim to the circle).  The tip is the circle of
        radius w_a/2 about (0, h - w_a/2), followed from the tangent point to the pole (0, h), so the
        concave cone blends smoothly into a rounded point whose pole is the contact with the formwork.
        With w_a = 0 the generatrix runs straight into the pole (a sharp point)."""
        m = max(8, self.n_seg // 3) if m is None else m
        r_t = self.r_tip
        p0, pole = np.array([self.w_c / 2, 0.0]), np.array([0.0, h])
        O_t = np.array([0.0, h - r_t])
        L = float(np.linalg.norm(pole - p0))
        sag = self.c_c * L
        R_g = (L * L / 4 + sag * sag) / (2 * sag) if sag > 1e-9 else float("inf")

        def tangent_straight():
            # tangent from the rim to the tip circle, the touching point on the right half of the circle
            d = p0 - O_t
            D = float(np.linalg.norm(d))
            if r_t <= 1e-9 or D <= r_t:
                return pole
            beta = math.acos(r_t / D)
            a0 = math.atan2(d[1], d[0])
            cands = [O_t + r_t * np.array([math.cos(a0 + sgn * beta), math.sin(a0 + sgn * beta)]) for sgn in (1, -1)]
            cands = [c for c in cands if c[0] > 0] or cands
            return max(cands, key=lambda c: c[1])

        T, O_g = None, None
        if r_t > 1e-9 and np.isfinite(R_g):
            # generatrix circle through the rim, externally tangent to the tip circle, centre outside the body
            D = float(np.linalg.norm(O_t - p0))
            Ra, Rb = R_g, R_g + r_t
            if D < Ra + Rb and D > abs(Ra - Rb):
                a = (Ra * Ra - Rb * Rb + D * D) / (2 * D)
                hh = math.sqrt(max(Ra * Ra - a * a, 0.0))
                e = (O_t - p0) / D
                n = np.array([-e[1], e[0]])
                cands = [p0 + a * e + hh * n, p0 + a * e - hh * n]
                O_g = max(cands, key=lambda c: c[0])            # outside: away from the axis
                T = O_t + r_t * (O_g - O_t) / np.linalg.norm(O_g - O_t)
        if T is None:
            T = tangent_straight()
            gen = p0 + np.outer(np.linspace(0, 1, m + 1), T - p0)
        else:
            a0 = math.atan2(p0[1] - O_g[1], p0[0] - O_g[0])
            a1 = math.atan2(T[1] - O_g[1], T[0] - O_g[0])
            if a1 - a0 > math.pi:
                a1 -= 2 * math.pi
            elif a0 - a1 > math.pi:
                a1 += 2 * math.pi
            ang = np.linspace(a0, a1, m + 1)
            gen = O_g + R_g * np.c_[np.cos(ang), np.sin(ang)]
        if r_t <= 1e-9 or np.allclose(T, pole):
            return gen, np.zeros((0, 2))
        b0, b1 = math.atan2(T[1] - O_t[1], T[0] - O_t[0]), math.pi / 2
        k = max(6, m // 2)
        ang = np.linspace(b0, b1, k + 1)[1:]
        tip = O_t + r_t * np.c_[np.cos(ang), np.sin(ang)]
        return gen, tip

    def profile(self, h, m=None):
        """Points (r, zeta) of the whole profile of one half, base rim to pole (see profile_parts)."""
        gen, tip = self.profile_parts(h, m)
        return np.vstack([gen, tip]) if len(tip) else gen

    def radius_at(self, zeta, h):
        """Local radius of the cone (half width of the pyramid) at the height zeta above the base."""
        if self.shape == "pyramid":
            return (self.w_c - (self.w_c - self.w_tip) * zeta / h) / 2
        pr = self.profile(h, 48)
        return float(np.interp(zeta, pr[:, 1], pr[:, 0]))

    def rib_slope(self, h):
        """Shallowest angle over the base plane of a rib: along an edge of the pyramid of height h (the
        diagonal of the plan), or at the base of the cone profile where the arc is flattest, degrees."""
        if self.shape == "pyramid":
            return math.degrees(math.atan2(h, math.sqrt(2) * (self.w_c - self.w_tip) / 2))
        pr = self.profile(h)
        return math.degrees(math.atan2(pr[1, 1] - pr[0, 1], pr[0, 0] - pr[1, 0]))

    def face_slope(self, h):
        """Shallowest angle over the base plane of the surface: a pyramid face, or the cone at its base."""
        if self.shape == "pyramid":
            return math.degrees(math.atan2(h, (self.w_c - self.w_tip) / 2))
        return self.rib_slope(h)

    def print_slope(self, h):
        """Slope over the bed of the faces of a half of height h that look down in print: the cone at
        its base, or a pyramid face, which ends at the equator of the tip ball (the ribs of the
        pyramid lie in two faces, their edge is no face)."""
        if self.shape == "pyramid":
            return math.degrees(math.atan2(h - self.r_tip, (self.w_c - self.w_tip) / 2))
        return self.rib_slope(h)

    @property
    def socket_filled(self):
        """True when the socket half leaves the bed flatter than a_p: its ribs are then fins and its
        plates solid sectors, both standing on the bed."""
        return self.frame and self.a_p > 0 and self.print_slope(self.h_2) < self.a_p

    def ring_depth(self, h, tip_down):
        """Depth below the base at which the ring meets the cone surface: b_z, or on a piece printed
        tip down with a_p > 0 the depth at which the chamfer of slope a_p, running from the bore edge
        (w_c/2 - w_b, b_z) outward and down, reaches the cone (r_in + (zeta - b_z)/tan a_p = r(zeta))."""
        if not (tip_down and self.a_p > 0):
            return self.b_z
        r_in, k = self.w_c / 2 - self.w_b, math.tan(math.radians(self.a_p))
        if self.shape == "pyramid":
            # middle of a face of the envelope (hull of the base square and the tip ball): the line from
            # the base edge tangent to the ball, whose centre lies r_tip under the pole
            T = _tangent_point((self.w_c / 2, 0.0), (0.0, h - self.r_tip), self.r_tip)
            half = lambda zeta: self.w_c / 2 + (T[0] - self.w_c / 2) * zeta / T[1]
        else:
            half = lambda zeta: self.radius_at(zeta, h)
        f = lambda zeta: half(zeta) - r_in - (zeta - self.b_z) / k
        lo, hi = self.b_z, (T[1] if self.shape == "pyramid" else h)
        if f(lo) <= 0:
            return self.b_z
        if f(hi) > 0:
            return h
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
        return (lo + hi) / 2

    @property
    def L_hook(self):
        """Cantilever length of a hook, slot bottom to catch face."""
        return self.l_s + self.t_x + self.t_l

    @property
    def hook_strain(self):
        """Bending strain of a hook deflected by u - cl at the click
        (rectangular cantilever of thickness (d_p - s_p)/2 and length L_hook)."""
        c = (self.d_p - self.s_p) / 4
        return 3 * (self.u - self.cl) * c / self.L_hook ** 2

    def width_lower(self, depth):
        """Side (diameter) of the lower pyramid (cone) at `depth` below its base."""
        return 2 * self.radius_at(depth, self.h_1)

    def width_upper(self, height):
        """Side (diameter) of the upper pyramid (cone) at `height` above its base."""
        return 2 * self.radius_at(height, self.h_2)

    def violations(self):
        bad = []
        if self.h_1 <= 0 or self.h_2 <= 0:
            bad.append(f"no room for the pyramids: h_1 = {self.h_1:.2f}, h_2 = {self.h_2:.2f}")
            return bad
        if not 0 <= self.w_a < self.w_c:
            bad.append("apex flat w_a must be smaller than the base w_c")
        if self.s_p >= self.d_p:
            bad.append("slot s_p wider than the pin d_p")
        if self.r_top <= 0:
            bad.append("head tip radius must be positive (undercut u or tip diameter d_t)")
        if self.r_top > self.d_p / 2 + self.cl:
            bad.append(f"head tip d_t = {2 * self.r_top:.2f} does not enter the hole of {self.d_p + 2 * self.cl:.2f}")
        if self.l_c < 0 or self.l_h <= 0:
            bad.append("head land l_c must not be negative and the lead-in l_h must be positive")
        if self.cl >= self.u:
            bad.append("clearance cl larger than the undercut u, the hooks catch nothing")
        if self.l_s >= self.h_1 - self.w_min:
            bad.append(f"slot l_s = {self.l_s} reaches the tip of the lower pyramid (h_1 = {self.h_1:.2f})")
        elif self.frame and self.l_s > self.h_1 - self.t_tip:
            bad.append(f"slot l_s = {self.l_s} cuts into the solid tip (h_1 - t_tip = {self.h_1 - self.t_tip:.2f})")
        elif not self.frame and self.width_lower(self.l_s) < self.d_p + 2 * self.u + 2 * self.w_min:
            bad.append("lower pyramid too narrow around the slot bottom")
        z_c = self.z_cavity - self.t_x / 2
        if z_c > self.h_2 - self.w_min:
            bad.append(f"cavity ceiling at {z_c:.2f} above the base reaches the apex of the upper pyramid (h_2 = {self.h_2:.2f})")
        elif self.a_p > 0:
            wall = self.cavity_wall()
            if wall < self.w_min - 1e-9:
                bad.append(f"cavity roof at a_p = {self.a_p:g} deg leaves a wall of {wall:.2f} under the upper cone (w_min = {self.w_min})")
        elif self.width_upper(z_c) < self.d_p + 2 * (self.u + self.cl) + 2 * self.w_min:
            bad.append("upper pyramid too narrow around the cavity")
        if self.a_p > 0:
            if not self.a_p < 90:
                bad.append(f"printable slope a_p = {self.a_p:g} must lie below 90 deg")
            if self.print_slope(self.h_1) < self.a_p:
                bad.append(f"pin {self.shape} leaves the bed at {self.print_slope(self.h_1):.1f} deg, flatter than "
                           f"a_p = {self.a_p:g} (printed tip down it needs support)")
        if self.hook_strain > self.eps_lim:
            bad.append(f"hook strain {100 * self.hook_strain:.1f} % above the limit {100 * self.eps_lim:.1f} %")
        if self.marks:
            for text in self.marks:
                if not text or any(ch not in "IV" for ch in text):
                    bad.append(f"mark {text!r} is not a Roman numeral of I and V")
            H, st = self.mark_height, self.mark_stroke
            phi = math.atan2(H, 0.375 * H)
            if st / math.cos(phi) > 0.8 * H or st / math.sin(phi) > 0.45 * 0.75 * H:
                bad.append(f"mark stroke {st} too wide for the mark height {H}")
            for piece in ("pin", "socket"):
                h_p, r_in = (self.h_1, 0.0) if piece == "pin" else (self.h_2, self.d_p / 2 + self.u + self.cl)
                half = (self.w_c - self.w_tip) / 2
                top = self.mark_offset + H
                if self.shape == "pyramid":
                    L_s = math.hypot(half, h_p - self.r_tip)
                    alpha = math.atan2(h_p - self.r_tip, half)
                    half_face = self.w_c / 2 - top * half / L_s
                    floor = self.w_c / 2 - top * math.cos(alpha) - self.mark_depth * math.sin(alpha)
                else:
                    pr = self.profile_parts(h_p, 48)[0]                     # the generatrix, not the point
                    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pr, axis=0), axis=1))]
                    L_s = float(arc[-1])
                    r_top = float(np.interp(top, arc, pr[:, 0]))
                    half_face = r_top * math.sin(math.pi / self.n_rib)       # chord of the sector between two ribs
                    floor = r_top - self.mark_depth
                if top > L_s - 0.8:
                    bad.append(f"mark of {top:.1f} along the slant exceeds the {piece} face of {L_s:.1f}")
                    continue
                width = max(_glyph_width(t, H, st) for t in self.marks)
                if width / 2 + 0.6 > half_face:
                    bad.append(f"mark {width:.1f} wide does not fit the {piece} face ({2 * half_face:.1f} at its top)")
                if piece == "socket" and floor < r_in + self.w_min:
                    bad.append(f"mark pocket of the socket reaches the cavity wall ({floor:.2f} < {r_in + self.w_min:.2f})")
        if self.frame:
            if not 0 < self.w_b < self.w_c / 2:
                bad.append("ring w_b must be positive and narrower than half the base w_c")
            if not 0 < self.w_e < (self.w_c - self.w_tip) / 2:
                bad.append("rib w_e must be positive and narrower than the half span of a face")
            if self.b_z >= min(self.h_1, self.h_2):
                bad.append(f"ring thickness b_z = {self.b_z} not lower than a pyramid")
            if self.slot_half >= self.w_c / 2 - self.w_b:
                bad.append("slot reaches the base ring")
            if self.r_housing >= self.w_c / 2 - self.w_b:
                bad.append("socket housing reaches the base ring")
        return bad

    def cavity_wall(self):
        """Smallest wall between the socket cavity (cylinder and roof) and the surface of the upper
        cone, in the meridian plane (r, height above the base)."""
        z_h, z_w, z_c = self.z_h - self.t_x / 2, self.z_roof - self.t_x / 2, self.z_cavity - self.t_x / 2
        cav = np.r_[np.c_[np.full(20, self.r_cavity), np.linspace(z_h, z_w, 20)],
                    np.c_[np.linspace(self.r_cavity, 0.0, 40), np.linspace(z_w, z_c, 40)]]
        zs = np.linspace(0.0, self.h_2, 241)
        env = np.c_[[self.radius_at(z, self.h_2) for z in zs], zs]
        return _polyline_distance(cav, env)

    def check(self):
        bad = self.violations()
        if bad:
            raise ValueError(f"TextileClip(t = {self.t:.2f}): " + "; ".join(bad))
        return self

    def params(self):
        return {f.name: getattr(self, f.name) for f in fields(self)}

    # solids
    def _frustum(self, w_b, z_b, w_a, z_a):
        """Square pyramid: base square w_b at z_b, apex square w_a at the equator plane of the tip ball
        (r_tip short of z_a) and the ball of diameter w_a whose pole is at z_a; a convex hull."""
        import trimesh
        s_b, s_a, r_a = w_b / 2, max(w_a, 1e-3) / 2, w_a / 2
        sign = 1.0 if z_a > z_b else -1.0
        z_e = z_a - sign * r_a
        pts = [[sx * s_b, sy * s_b, z_b] for sx in (-1, 1) for sy in (-1, 1)]
        pts += [[sx * s_a, sy * s_a, z_e] for sx in (-1, 1) for sy in (-1, 1)]
        if r_a > 1e-9:
            ball = trimesh.creation.icosphere(subdivisions=2, radius=r_a)
            pts += (ball.vertices + [0.0, 0.0, z_e]).tolist()
        return trimesh.convex.convex_hull(np.array(pts, float))

    def _ball(self, z_a, sign):
        """The tip ball: a sphere of radius r_tip whose pole is at z_a (sign = direction base -> tip)."""
        import trimesh
        ball = trimesh.creation.icosphere(subdivisions=3, radius=max(self.r_tip, 1e-3))
        ball.apply_translation([0.0, 0.0, z_a - sign * self.r_tip])
        return ball

    def _cylinder(self, r, z0, z1):
        import trimesh
        c = trimesh.creation.cylinder(radius=r, height=z1 - z0, sections=self.n_seg)
        c.apply_translation([0.0, 0.0, (z0 + z1) / 2])
        return c

    def _cone(self, r0, z0, r1, z1):
        import trimesh
        a = np.linspace(0, 2 * np.pi, self.n_seg, endpoint=False)
        ring = np.c_[np.cos(a), np.sin(a)]
        pts = np.vstack([np.c_[r0 * ring, np.full(self.n_seg, z0)],
                         np.c_[r1 * ring, np.full(self.n_seg, z1)]])
        return trimesh.convex.convex_hull(pts)

    def _revolve_loop(self, rz):
        """Solid of revolution of the closed (r, z) polygon rz, off the axis (a ring with its bore)."""
        import trimesh
        rz = np.asarray(rz, float)
        m = trimesh.creation.revolve(np.vstack([rz, rz[:1]]), sections=self.n_seg)
        m.merge_vertices()
        if m.volume < 0:
            m.invert()
        return m

    def _ring(self, z_b, z_a):
        """The base ring of a cone frame: the band of the cone between the base and the depth
        ring_depth, from the bore of diameter w_c - 2 w_b out to the cone; its underside is flat at
        b_z, or chamfered at a_p on a piece printed tip down."""
        sign = 1.0 if z_a > z_b else -1.0
        h, r_in = abs(z_a - z_b), self.w_c / 2 - self.w_b
        zeta_c = self.ring_depth(h, tip_down=sign < 0)
        outer = self._cone_profile(z_b, z_a, 0.0, zeta_c)
        return self._revolve_loop(np.vstack([[r_in, z_b], outer, [[r_in, z_b + sign * self.b_z]]]))

    def _windows(self, z_b, z_a, zeta_r, n=None):
        """Cutters of the windows of a frame printed tip down (the pin piece): in each of the n open
        sectors between two ribs (n_rib of the cone, the four sides of the pyramid, whose edges lie
        on the diagonals) the region off the ribs (w_e/2 from their mid-planes) under a pointed top of
        two planes at a_p over the bed, whose ridge is the horizontal radius of the sector middle at
        the depth zeta_r below the base.  The sectors of the plates (marks) stay closed."""
        n = self.n_rib if n is None else n
        k = math.tan(math.radians(self.a_p))
        half = math.pi / n
        sign = 1.0 if z_a > z_b else -1.0
        z_r, z_lo, z_hi = z_b + sign * zeta_r, min(z_a, z_b) - 1.0, max(z_a, z_b) + 1.0
        out = []
        for j in range(n):
            th = 2 * math.pi * j / n
            if self.marks and min(abs(math.remainder(th - s, 2 * math.pi)) for s in (math.pi / 2, -math.pi / 2)) < half - 1e-9:
                continue
            t1, t2 = th - half, th + half
            e_c, e_t = np.array([math.cos(th), math.sin(th)]), np.array([-math.sin(th), math.cos(th)])
            A = [[math.sin(t1), -math.cos(t1), 0.0], [-math.sin(t2), math.cos(t2), 0.0],
                 [k * e_t[0], k * e_t[1], 1.0], [-k * e_t[0], -k * e_t[1], 1.0],
                 [0.0, 0.0, -1.0], [0.0, 0.0, 1.0], [e_c[0], e_c[1], 0.0]]
            b = [-self.w_e / 2, -self.w_e / 2, z_r, z_r, -z_lo, z_hi, self.w_c]
            r0 = (self.w_e / 2 + 0.2) / math.sin(half) + 0.1
            out.append(_polytope(A, b, [r0 * e_c[0], r0 * e_c[1], z_r - 0.3]))
        return out

    def _revolve(self, rz):
        """Solid of revolution of the (r, z) polyline rz about the axis (closed by the axis points)."""
        import trimesh
        rz = np.asarray(rz, float)
        pts = np.vstack([[0.0, rz[0, 1]], rz, [0.0, rz[-1, 1]]])
        m = trimesh.creation.revolve(pts, sections=self.n_seg)
        m.update_faces(m.nondegenerate_faces())                  # the axis points give degenerate triangles
        m.merge_vertices()
        trimesh.repair.fix_normals(m)
        if m.volume < 0:
            m.invert()
        return m

    def _cone_profile(self, z_b, z_a, zeta0=0.0, zeta1=None):
        """(r, z) polyline of the cone surface between the heights zeta0 and zeta1 above the base z_b
        (towards z_a), in the local z of the piece."""
        h = abs(z_a - z_b)
        sign = 1.0 if z_a > z_b else -1.0
        zeta1 = h if zeta1 is None else zeta1
        pr = self.profile(h, 48)
        zs = np.linspace(zeta0, zeta1, max(2, int(round((zeta1 - zeta0) / h * 60)) + 1))
        rs = np.interp(zs, pr[:, 1], pr[:, 0])
        return np.c_[rs, z_b + sign * zs]

    def _body(self, z_b, z_a):
        """Envelope of one half: the square frustum or the concave cone frustum between the base plane
        z_b (side or diameter w_c) and the tip plane z_a (w_a)."""
        if self.shape == "pyramid":
            return self._frustum(self.w_c, z_b, self.w_tip, z_a)
        return self._revolve(self._cone_profile(z_b, z_a))

    def _wedge(self, theta, z0, z1, L=None):
        """Triangular prism of the sector |angle - theta| <= pi / n_rib between z0 and z1."""
        import trimesh
        L = self.w_c + 2.0 if L is None else L
        half = math.pi / self.n_rib
        pts = []
        for z in (z0, z1):
            pts += [[0.0, 0.0, z], [L * math.cos(theta - half), L * math.sin(theta - half), z],
                    [L * math.cos(theta + half), L * math.sin(theta + half), z]]
        return trimesh.convex.convex_hull(np.array(pts, float))

    def _frame_cone(self, z_b, z_a, spokes=False):
        """Solids of the frame of one cone: the base ring (the band b_z of the cone at the base minus the
        bore of diameter w_c - 2 w_b), the solid tip t_tip high at the formwork, n_rib ribs of width w_e
        cut from the shell of thickness w_e (at 45 deg to the axes for four ribs), with marks the +-y
        sectors of the shell kept as plates, and with `spokes` the diagonal bars of the base plane
        joining the ring across the axis.  With a_p > 0 (see the class) a piece printed tip down keeps
        the shell but for the windows of _windows under its chamfered ring, and the socket cone, when
        flatter than a_p, has fins (the envelope under each rib) and solid plate sectors."""
        import trimesh
        sign = 1.0 if z_a > z_b else -1.0
        h = abs(z_a - z_b)
        env = self._body(z_b, z_a)
        parts = [self._ring(z_b, z_a)]
        r_in = self.w_c / 2 - self.w_b
        parts.append(self._revolve(self._cone_profile(z_b, z_a, max(0.0, h - self.t_tip), h)))   # solid tip
        pr = self._cone_profile(z_b, z_a)
        tang = np.gradient(pr, axis=0)
        tang /= np.linalg.norm(tang, axis=1)[:, None]
        nrm = np.c_[tang[:, 1], -tang[:, 0]]
        nrm *= -np.sign(nrm[:, 0] + 1e-12)[:, None]                 # towards the axis
        inner = pr + self.w_e * nrm
        inner[:, 0] = np.maximum(inner[:, 0], 0.05)
        shell = env.difference(self._revolve(inner), engine="manifold")
        angles = [2 * math.pi * (k + 0.5) / self.n_rib for k in range(self.n_rib)]
        if self.a_p > 0 and sign < 0:
            # printed tip down: the shell with pointed windows, the ridge w_e/2 under the ring
            zeta_r = self.ring_depth(h, tip_down=True) + self.w_e / 2
            windows = self._windows(z_b, z_a, zeta_r)
            parts.append(trimesh.boolean.difference([shell] + windows, engine="manifold") if windows else shell)
            return parts
        member = env if (sign > 0 and self.socket_filled) else shell       # fins and solid plates on the bed
        for th in angles:
            bar = trimesh.creation.box(extents=[2 * self.w_c, self.w_e, h + 2.0])
            bar.apply_transform(trimesh.transformations.rotation_matrix(th, [0, 0, 1]))
            bar.apply_translation([0.0, 0.0, (z_b + z_a) / 2])
            parts.append(trimesh.boolean.intersection([member, bar], engine="manifold"))
        if self.marks:
            for th in (math.pi / 2, -math.pi / 2):
                parts.append(trimesh.boolean.intersection(
                    [member, self._wedge(th, min(z_b, z_a) - 1.0, max(z_b, z_a) + 1.0)], engine="manifold"))
        if spokes:
            z_r = z_b + sign * self.b_z
            L = 2 * r_in + 2 * self.w_e
            for th in (angles[:self.n_rib // 2] if self.n_rib % 2 == 0 else angles):
                bar = trimesh.creation.box(extents=[L, self.w_e, self.b_z])
                bar.apply_transform(trimesh.transformations.rotation_matrix(th, [0, 0, 1]))
                bar.apply_translation([0.0, 0.0, (z_b + z_r) / 2])
                parts.append(bar)
        return parts

    def _slab(self, z0, z1, w=None):
        """Box |x|, |y| <= w/2 between z0 and z1 (default wider than the base)."""
        import trimesh
        w = self.w_c + 2.0 if w is None else w
        b = trimesh.creation.box(extents=[w, w, abs(z1 - z0)])
        b.apply_translation([0.0, 0.0, (z0 + z1) / 2])
        return b

    def _frame(self, z_b, z_a, spokes=False):
        """Solids of the frame of one pyramid with its base square w_c at z_b
        and its apex at z_a: the four ribs along the edges (square
        section w_e, outer faces in the face planes of the pyramid), the base
        ring (the band b_z of the pyramid envelope at the base minus the inner
        square of side w_c - 2 w_b) and, with `spokes`, the two diagonal bars
        of the base plane (w_e wide, b_z thick) that join the ring corners
        across the axis.  With marks set, the sides of _MARK_SIDES stay closed
        as plates of thickness w_e behind the face (the engraving of _engrave
        cuts into them), the other sides open.  Everything lies inside the
        pyramid envelope.  With a_p > 0 (see the class) the piece printed tip
        down has its ring chamfered at a_p under the inner square and plates
        on all four sides, the open sides cut by the windows of _windows with
        their pointed top; the socket half, when flatter than a_p, has fins
        under the edges and solid side sectors instead of ribs and plates."""
        import trimesh
        s_b, s_a = self.w_c / 2, self.w_tip / 2
        sign = 1.0 if z_a > z_b else -1.0
        h = abs(z_a - z_b)
        tip_down = sign < 0 and self.a_p > 0
        filled = sign > 0 and self.socket_filled
        z_pole, z_a = z_a, z_a - sign * self.r_tip           # the ribs and plates end at the equator of the ball
        parts = [self._ball(z_pole, sign)] if self.r_tip > 1e-9 else []
        env = self._frustum(self.w_c, z_b, self.w_tip, z_pole)
        if filled:                                           # fins: the envelope under the two diagonals
            for ang in (45.0, -45.0):
                bar = trimesh.creation.box(extents=[2 * self.w_c, self.w_e, h + 2.0])
                bar.apply_transform(trimesh.transformations.rotation_matrix(math.radians(ang), [0, 0, 1]))
                bar.apply_translation([0.0, 0.0, (z_b + z_pole) / 2])
                parts.append(trimesh.boolean.intersection([env, bar], engine="manifold"))
        else:
            for sx, sy in _SQUARE:
                pts = []
                for sq, z in ((s_b, z_b), (s_a, z_a)):
                    if sq < self.w_e:                        # the rib runs into the apex
                        pts += [[sx * sq, sy * sq, z]]
                        continue
                    pts += [[sx * sq, sy * sq, z], [sx * (sq - self.w_e), sy * sq, z],
                            [sx * sq, sy * (sq - self.w_e), z], [sx * (sq - self.w_e), sy * (sq - self.w_e), z]]
                parts.append(trimesh.convex.convex_hull(np.array(pts, float)))
        z_r = z_b + sign * self.b_z
        zeta_c = self.ring_depth(h, tip_down=sign < 0)
        chamfer = zeta_c > self.b_z + 1e-9                   # with the chamfer the ring ends on it, the band runs deeper
        band = trimesh.boolean.intersection([env, self._slab(z_b - sign * 0.01, z_b + sign * (zeta_c + (1.0 if chamfer else 0.0)))],
                                            engine="manifold")
        w_in = self.w_c - 2 * self.w_b
        ring = band.difference(self._slab(z_b - sign, z_r + sign * (0.01 if chamfer else 1.0), w_in), engine="manifold")
        if chamfer:                                          # the inner square widening at a_p downwards
            zeta_f = zeta_c + 1.0
            w_f = w_in + 2 * (zeta_f - self.b_z) / math.tan(math.radians(self.a_p))
            sq = lambda w, z: [[sx * w / 2, sy * w / 2, z] for sx, sy in _SQUARE]
            cut = trimesh.convex.convex_hull(np.array(sq(w_in, z_r) + sq(w_f, z_b + sign * zeta_f), float))
            ring = ring.difference(cut, engine="manifold")
        parts.append(ring)
        sides = (0, 1, 2, 3) if tip_down else (_MARK_SIDES if self.marks else ())
        plates = []
        if sides:
            # closed sides: plates of thickness w_e behind the face (inner surface
            # parallel to it), inside the envelope, or solid sectors on a flat socket
            base_pts, apex_pts = _pyramid_corners(self.w_c, z_b, self.w_tip, z_a)
            for side in sides:
                c0, c1 = base_pts[side], base_pts[(side + 1) % 4]
                a0, a1 = apex_pts[side], apex_pts[(side + 1) % 4]
                mid = np.array([(c0[0] + c1[0]) / 2, (c0[1] + c1[1]) / 2, 0.0])
                if filled:
                    plates.append(trimesh.boolean.intersection(
                        [env, self._wedge(math.atan2(mid[1], mid[0]), min(z_b, z_pole) - 1.0, max(z_b, z_pole) + 1.0)],
                        engine="manifold"))
                    continue
                n = np.cross(c1 - c0, a0 - c0)
                n = n / np.linalg.norm(n)
                if n @ mid < 0:
                    n = -n
                face = np.array([c0, c1, a1, a0])
                plate = trimesh.convex.convex_hull(np.vstack([face, face - self.w_e * n]))
                plates.append(trimesh.boolean.intersection([env, plate], engine="manifold"))
        if tip_down:
            windows = self._windows(z_b, z_pole, zeta_c + self.w_e / 2, n=4)
            shell = trimesh.boolean.union(plates, engine="manifold")
            plates = [trimesh.boolean.difference([shell] + windows, engine="manifold") if windows else shell]
        parts += plates
        if spokes:
            L = math.sqrt(2) * (self.w_c - 2 * self.w_b) + 2 * self.w_e
            for ang in (45.0, -45.0):
                bar = trimesh.creation.box(extents=[L, self.w_e, self.b_z])
                bar.apply_transform(trimesh.transformations.rotation_matrix(math.radians(ang), [0, 0, 1]))
                bar.apply_translation([0.0, 0.0, (z_b + z_r) / 2])
                parts.append(bar)
        return parts

    def pin_mesh(self):
        """Lower piece: pyramid on the formwork (solid, or the frame with the
        pin continued to the apex as its core), split pin with the hook head."""
        import trimesh
        z_base = -self.t_x / 2
        env = self._body(z_base, self.z_formwork)
        if self.frame:
            core = trimesh.boolean.intersection(
                [env, self._cylinder(self.d_p / 2, self.z_formwork - 0.01, z_base + 0.01)], engine="manifold")
            frame = (self._frame(z_base, self.z_formwork) if self.shape == "pyramid"
                     else self._frame_cone(z_base, self.z_formwork))
            body = frame + [core]
            z_pin = z_base - 0.5
        else:
            body = [env]
            z_pin = z_base - min(1.0, self.h_1 / 2)
        pin = self._cylinder(self.d_p / 2, z_pin, self.z_h + 0.05)
        head = [self._cone(self.d_p / 2 + self.u, self.z_land, self.r_top, self.z_top)]
        if self.l_c > 0:
            head.append(self._cylinder(self.d_p / 2 + self.u, self.z_h, self.z_land + 0.02))
        piece = trimesh.boolean.union(body + [pin] + head, engine="manifold")
        z_lo, z_hi = z_base - self.l_s, self.z_h + self.l_h + 2.0
        slot = trimesh.creation.box(extents=[2 * self.slot_half, self.s_p, z_hi - z_lo])
        slot.apply_translation([0.0, 0.0, (z_lo + z_hi) / 2])
        return self._engrave(piece.difference(slot, engine="manifold"), "pin")

    def socket_mesh(self):
        """Upper piece: pyramid to the free face (solid, or the frame with the
        housing of the hole and the cavity on its axis), hole through the lip,
        cavity for the head."""
        import trimesh
        z_base = self.t_x / 2
        env = self._body(z_base, self.z_free)
        if self.frame:
            z_hs = self.z_housing
            if self.a_p > 0:
                z_hs = max(z_hs, self.z_free - self.t_tip + 0.05)        # the solid tip stands on the housing
            housing = trimesh.boolean.intersection(
                [env, self._cylinder(self.r_housing, z_base - 0.01, z_hs)], engine="manifold")
            frame = (self._frame(z_base, self.z_free, spokes=True) if self.shape == "pyramid"
                     else self._frame_cone(z_base, self.z_free, spokes=True))
            body = trimesh.boolean.union(frame + [housing], engine="manifold")
        else:
            body = env
        hole = self._cylinder(self.d_p / 2 + self.cl, z_base - 1.0, self.z_h + 0.02)
        cavity = [self._cylinder(self.r_cavity, self.z_h, self.z_roof + (0.02 if self.a_p > 0 else 0.0))]
        if self.a_p > 0:                                                 # the conical roof, apex z_cavity
            cavity.append(self._cone(self.r_cavity, self.z_roof, 1e-3, self.z_cavity))
        return self._engrave(trimesh.boolean.difference([body, hole] + cavity, engine="manifold"), "socket")

    def _engrave(self, mesh, piece):
        """The mark pockets cut out of a piece (prisms of the glyphs along the inward face normal)."""
        import trimesh
        from shapely.geometry import Polygon
        cutters = []
        for side, text, (origin, e_u, e_v, n), polys in mark_polygons(self, piece):
            T = np.eye(4)
            T[:3, 0], T[:3, 1], T[:3, 2] = e_u, e_v, -n
            T[:3, 3] = origin + n * 0.3
            for poly in polys:
                prism = trimesh.creation.extrude_polygon(Polygon(poly), height=self.mark_depth + 0.3)
                prism.apply_transform(T)
                cutters.append(prism)
        return trimesh.boolean.difference([mesh] + cutters, engine="manifold") if cutters else mesh

    def meshes(self):
        """{'pin': mesh, 'socket': mesh}, built once per parameter set."""
        key = tuple(sorted(self.params().items()))
        if key not in _MESH_CACHE:
            _MESH_CACHE[key] = {"pin": self.pin_mesh(), "socket": self.socket_mesh()}
        return {k: m.copy() for k, m in _MESH_CACHE[key].items()}

    def section(self, piece):
        """Section of a piece in the plane x = 0 as a shapely (Multi)Polygon in
        (y, z): the closed-form polygons of section_pin and section_socket for
        the solid pyramids, the section of the mesh for the frame."""
        if not self.frame:
            return self.section_pin() if piece == "pin" else self.section_socket()
        return _section_x0(self.meshes()[piece])

    def silhouettes(self, piece):
        """Outlines in (y, z) of the frame members behind the plane x = 0, for
        a section drawing: the two ribs at x < 0, the far side of the ring and,
        on the socket piece, the two spokes.  Empty for the solid pyramids."""
        from shapely.geometry import Polygon
        if not self.frame:
            return []
        if piece == "pin":
            z_b, z_a, h = -self.t_x / 2, self.z_formwork, self.h_1
        else:
            z_b, z_a, h = self.t_x / 2, self.z_free, self.h_2
        s_b, s_a = self.w_c / 2, self.w_tip / 2
        sign = 1.0 if z_a > z_b else -1.0
        z_r = z_b + sign * self.b_z
        if self.shape == "cone":
            return self._silhouettes_cone(piece, z_b, z_a, h, z_r)
        zeta_c = self.ring_depth(h, tip_down=z_a < z_b)
        z_a, h = z_a - sign * self.r_tip, h - self.r_tip            # the ribs end at the equator of the ball
        s_r, z_c = s_b - zeta_c * (s_b - s_a) / h, z_b + sign * zeta_c
        out = [Polygon([(-s_b, z_b), (s_b, z_b), (s_r, z_c), (-s_r, z_c)])]           # ring, far side
        fins = piece == "socket" and self.socket_filled
        for sy in (1, -1):
            if fins:                                                 # fin under the edge at x < 0
                out.append(Polygon([(0.0, z_b), (sy * s_b, z_b), (sy * s_a, z_a), (0.0, z_a)]))
                continue
            out.append(Polygon([(sy * s_b, z_b), (sy * (s_b - self.w_e), z_b),
                                (sy * max(s_a - self.w_e, 0.0), z_a), (sy * s_a, z_a)]))      # rib at x < 0
        if piece == "socket":
            y0, y1 = self.r_housing / math.sqrt(2), s_b - self.w_b + self.w_e / math.sqrt(2)
            for sy in (1, -1):
                out.append(Polygon([(sy * y0, z_b), (sy * y1, z_b), (sy * y1, z_r), (sy * y0, z_r)]))
        return out

    def _silhouettes_cone(self, piece, z_b, z_a, h, z_r):
        """Members of the cone frame behind the plane x = 0: the far half of the ring band, the solid
        tip, the ribs at x < 0 (their meridians projected, w_e wide) and the spokes of the socket."""
        from shapely.geometry import Polygon
        ring = self._cone_profile(z_b, z_a, 0.0, self.ring_depth(h, tip_down=z_a < z_b))
        out = [Polygon([(r, z) for r, z in ring] + [(-r, z) for r, z in ring[::-1]])]
        tip = self._cone_profile(z_b, z_a, max(0.0, h - self.t_tip), h)
        out.append(Polygon([(r, z) for r, z in tip] + [(-r, z) for r, z in tip[::-1]]))
        pr = self._cone_profile(z_b, z_a)
        fins = piece == "socket" and self.socket_filled
        for k in range(self.n_rib):
            th = 2 * math.pi * (k + 0.5) / self.n_rib
            if math.cos(th) >= -1e-9:
                continue                                              # rib in front of the plane
            y = pr[:, 0] * math.sin(th)
            if fins:                                                  # the fin, from the base plane up to the cone
                out.append(Polygon([(0.0, z_b)] + [(yy, z) for yy, z in zip(y, pr[:, 1])]))
                continue
            band = [(yy - self.w_e / 2, z) for yy, z in zip(y, pr[:, 1])] + \
                   [(yy + self.w_e / 2, z) for yy, z in zip(y[::-1], pr[::-1, 1])]
            out.append(Polygon(band))
        if piece == "socket":
            for k in range(self.n_rib // 2):
                th = 2 * math.pi * (k + 0.5) / self.n_rib
                y0 = self.r_housing * abs(math.sin(th))
                y1 = (self.w_c / 2 - self.w_b) * abs(math.sin(th)) + self.w_e / 2
                for sy in (1, -1):
                    out.append(Polygon([(sy * y0, z_b), (sy * y1, z_b), (sy * y1, z_r), (sy * y0, z_r)]))
        return out

    def _body_section(self, z_b, z_a):
        """Section of the envelope of one half in the plane x = 0 as a shapely polygon in (y, z)."""
        from shapely.geometry import Polygon
        if self.shape == "pyramid":
            sign = 1.0 if z_a > z_b else -1.0
            r_a, z_e = self.r_tip, z_a - sign * self.r_tip
            if r_a < 1e-9:                                           # the apex, a point
                return Polygon([(-self.w_c / 2, z_b), (self.w_c / 2, z_b), (0.0, z_a)])
            ang = np.linspace(0, math.pi, 25)
            arc = [(r_a * math.cos(a), z_e + sign * r_a * math.sin(a)) for a in ang]
            return Polygon([(-self.w_c / 2, z_b), (self.w_c / 2, z_b)] + arc)
        pr = self._cone_profile(z_b, z_a)
        return Polygon([(r, z) for r, z in pr] + [(-r, z) for r, z in pr[::-1]])

    # sections in the plane x = 0 (the slot is seen as the gap between the two hooks)
    def section_pin(self):
        from shapely.geometry import Polygon, box
        from shapely.ops import unary_union
        pyr = self._body_section(-self.t_x / 2, self.z_formwork)
        pin = box(-self.d_p / 2, -self.t_x / 2 - 0.01, self.d_p / 2, self.z_h)
        r_h = self.d_p / 2 + self.u
        head = Polygon([(-r_h, self.z_h), (r_h, self.z_h), (r_h, self.z_land), (self.r_top, self.z_top),
                        (-self.r_top, self.z_top), (-r_h, self.z_land)])
        slot = box(-self.s_p / 2, -self.t_x / 2 - self.l_s, self.s_p / 2, self.z_top + 1.0)
        return unary_union([pyr, pin, head]).difference(slot)

    def section_socket(self, lift=0.0):
        from shapely.affinity import translate
        from shapely.geometry import Polygon, box
        pyr = self._body_section(self.t_x / 2, self.z_free)
        hole = box(-(self.d_p / 2 + self.cl), self.t_x / 2 - 1.0, self.d_p / 2 + self.cl, self.z_h)
        r_c = self.r_cavity
        cav = Polygon([(-r_c, self.z_h), (r_c, self.z_h), (r_c, self.z_roof), (0.0, self.z_cavity), (-r_c, self.z_roof)])
        return translate(pyr.difference(hole).difference(cav), 0.0, lift)


_MESH_CACHE = {}


def _tangent_point(p, c, r):
    """Point where the line from p touches the circle of centre c and radius r, on the side away
    from the axis (x > 0) and nearer the pole (larger second coordinate); (r, zeta) half-plane."""
    p, c = np.asarray(p, float), np.asarray(c, float)
    d = p - c
    D = float(np.linalg.norm(d))
    if r <= 1e-9 or D <= r:
        return c
    beta, a0 = math.acos(r / D), math.atan2(d[1], d[0])
    cands = [c + r * np.array([math.cos(a0 + sg * beta), math.sin(a0 + sg * beta)]) for sg in (1, -1)]
    cands = [q for q in cands if q[0] > 0] or cands
    return max(cands, key=lambda q: q[1])


def _polyline_distance(P, Q):
    """Smallest distance from the points P to the polyline Q, both (n, 2)."""
    P, Q = np.asarray(P, float), np.asarray(Q, float)
    a, d = Q[:-1], np.diff(Q, axis=0)
    L2 = np.maximum((d * d).sum(axis=1), 1e-18)
    s = np.clip(((P[:, None, :] - a[None]) * d[None]).sum(axis=2) / L2[None], 0.0, 1.0)
    foot = a[None] + s[..., None] * d[None]
    return float(np.sqrt(((P[:, None, :] - foot) ** 2).sum(axis=2)).min())


def _polytope(A, b, inner):
    """Convex solid {x : A x <= b} (rows of A the outward normals) from a point strictly inside."""
    import trimesh
    from scipy.spatial import HalfspaceIntersection
    hs = HalfspaceIntersection(np.c_[np.asarray(A, float), -np.asarray(b, float)], np.asarray(inner, float))
    return trimesh.convex.convex_hull(hs.intersections)


def _section_x0(mesh):
    """Section of a mesh in the plane x = 0 as a shapely (Multi)Polygon in (y, z)."""
    import trimesh
    from shapely.geometry import MultiPolygon
    from shapely.ops import unary_union
    sec = mesh.section(plane_origin=[0.0, 0.0, 0.0], plane_normal=[1.0, 0.0, 0.0])
    if sec is None:
        return MultiPolygon()
    path = trimesh.path.Path2D(entities=[e.copy() for e in sec.entities], vertices=sec.vertices[:, 1:3].copy())
    return unary_union(list(path.polygons_full))


def textile_patch(t_x, w_r=3.0, l_x=12.7, l_y=12.7, n=2, lift=0.0):
    """Rovings around the clip as boxes: weft along x at y = (j + 1/2) l_y in the
    upper half of the textile, warp along y at x = (i + 1/2) l_x in the lower half
    (the convention of compute_*_LR, see Textile).  The clip axis passes through
    the centre of a mesh opening."""
    import trimesh
    L_x, L_y = (2 * n + 1) * l_x, (2 * n + 1) * l_y
    out = []
    for j in range(-n, n):
        b = trimesh.creation.box(extents=[L_x, w_r, t_x / 2])
        b.apply_translation([0.0, (j + 0.5) * l_y, t_x / 4 + lift])
        out.append(b)
    for i in range(-n, n):
        b = trimesh.creation.box(extents=[w_r, L_y, t_x / 2])
        b.apply_translation([(i + 0.5) * l_x, 0.0, -t_x / 4 + lift])
        out.append(b)
    return out


# ── the textile ──────────────────────────────────────────────────────────────

#: impregnated strand geometry read off the solidian GRID data sheets v2411 (references/): the Q85-CCE-21
#: grid of 3300 tex strands (fibre area 1.81 mm2, nominal composite area 4.4 mm2, strands 3.4 x 1.8 mm
#: longitudinal and 4.2 x 1.5 mm transversal, grid height 2.1 mm) and the Q95-CCE-38 grid of 3.62 mm2
#: strands (nominal 8.8 mm2, 4.8 x 2.6 and 5.5 x 2.5 mm, grid height 3.3 mm).  V_f = A_f / A_nm is the
#: fibre volume fraction of the strand (0.41 on both sheets), fill = A_nm / (w h) the fill of the lens
#: shaped section (0.64 .. 0.72), the aspect ratios w / h of the stitched warp strands (1.9, 1.85) and of
#: the laid-in weft strands (2.8, 2.2), and nest the part of the smaller strand height lost at the
#: crossing, h_G = h_warp + h_weft - nest min(h) (0.80, 0.72).  The two grids scale with sqrt(A_f).
STRAND = dict(V_f=0.41, fill=0.70, aspect_warp=1.9, aspect_weft=2.6, nest=0.75)
RHO_CARBON = 1.78   # g/cm3, SIGRAFIL C30 1.8, Tenax STS40 1.77


@dataclass(frozen=True)
class Textile:
    """The reinforcement grid: warp rovings along y spaced l_x apart, weft rovings along x spaced l_y
    apart (the convention of compute_*_LR), their fineness in tex, and the strand geometry estimated
    from the tex with the data-sheet constants of STRAND unless measured values are given
    (w_warp, h_warp, w_weft, h_weft, t_x).  The weft layer lies on top of the warp layer."""
    tex_warp: float = 3200.0
    tex_weft: float = 800.0
    l_x: float = 12.7
    l_y: float = 12.7
    rho_f: float = RHO_CARBON
    V_f: float = STRAND["V_f"]
    fill: float = STRAND["fill"]
    aspect_warp: float = STRAND["aspect_warp"]
    aspect_weft: float = STRAND["aspect_weft"]
    nest: float = STRAND["nest"]
    w_warp: float | None = None
    h_warp: float | None = None
    w_weft: float | None = None
    h_weft: float | None = None
    t_x: float | None = None

    def __post_init__(self):
        measured_w = self.w_warp is not None and self.w_weft is not None
        no_h = self.h_warp is None and self.h_weft is None
        if measured_w and no_h and self.t_x is not None:
            # measured widths and grid height: the heights follow from the strand areas, h = A_f / (V_f fill w),
            # with the fibre fraction V_f calibrated so that the nesting rule returns the measured grid height
            c = {kind: self.fibre_area(kind) / (self.fill * getattr(self, "w_" + kind)) for kind in ("warp", "weft")}
            V_f = (c["warp"] + c["weft"] - self.nest * min(c.values())) / self.t_x
            object.__setattr__(self, "V_f", V_f)
            for kind in ("warp", "weft"):
                object.__setattr__(self, "h_" + kind, c[kind] / V_f)
            return
        est = {}
        for kind, aspect in (("warp", self.aspect_warp), ("weft", self.aspect_weft)):
            A_nm = self.fibre_area(kind) / self.V_f           # composite section of the strand
            wh = A_nm / self.fill                              # envelope w h of the lens section
            w_given = getattr(self, "w_" + kind)
            if w_given is not None:                            # measured width: the height from the area
                est["w_" + kind], est["h_" + kind] = w_given, wh / w_given
            else:
                h = math.sqrt(wh / aspect)
                est["w_" + kind], est["h_" + kind] = aspect * h, h
        for key, val in est.items():
            if getattr(self, key) is None:
                object.__setattr__(self, key, val)
        if self.t_x is None:
            object.__setattr__(self, "t_x", self.h_warp + self.h_weft - self.nest * min(self.h_warp, self.h_weft))

    def fibre_area(self, kind):
        """Fibre cross-section A_f = tex / (1000 rho_f) in mm2 (tex = g/km)."""
        tex = self.tex_warp if kind == "warp" else self.tex_weft
        return tex / (1000.0 * self.rho_f)

    @property
    def clear_x(self):
        """Clear opening between the warp rovings, measured along x."""
        return self.l_x - self.w_warp

    @property
    def clear_y(self):
        """Clear opening between the weft rovings, measured along y."""
        return self.l_y - self.w_weft

    def table(self):
        """Rows of the estimate per direction (for a DataFrame)."""
        rows = {}
        for kind in ("warp", "weft"):
            A_f = self.fibre_area(kind)
            rows[kind] = {"tex": getattr(self, "tex_" + kind), "A_f [mm2]": round(A_f, 3), "V_f": round(self.V_f, 2),
                          "A_nm [mm2]": round(A_f / self.V_f, 2), "width w [mm]": round(getattr(self, "w_" + kind), 2),
                          "height h [mm]": round(getattr(self, "h_" + kind), 2),
                          "spacing [mm]": self.l_x if kind == "warp" else self.l_y,
                          "clear opening [mm]": round(self.clear_x if kind == "warp" else self.clear_y, 2)}
        return rows

    def clip_violations(self, clip):
        """The clip against the grid: the head passes the smaller opening with 1 mm to spare and the base
        covers the four rovings around the opening."""
        bad = []
        head = clip.d_p + 2 * clip.u
        if head + 1.0 > min(self.clear_x, self.clear_y):
            bad.append(f"head {head:.1f} does not pass the opening {min(self.clear_x, self.clear_y):.1f}")
        need = max(self.l_x + self.w_warp, self.l_y + self.w_weft)
        if clip.w_c < need:
            bad.append(f"base w_c = {clip.w_c} narrower than {need:.1f} needed to cover the rovings")
        if abs(clip.t_x - self.t_x) > 0.05:
            bad.append(f"clip gap t_x = {clip.t_x} differs from the grid height {self.t_x:.2f}")
        return bad

    def rovings(self, n=1, lift=0.0, L=None):
        """[(axis, centre, w, h, length)] of the rovings around the opening at the origin: warp along y at
        x = (i + 1/2) l_x in the lower layer, weft along x at y = (j + 1/2) l_y in the upper layer."""
        L_x = (2 * n + 1) * self.l_x if L is None else L
        L_y = (2 * n + 1) * self.l_y if L is None else L
        out = []
        for i in range(-n, n):
            out.append(("y", np.array([(i + 0.5) * self.l_x, 0.0, -self.t_x / 2 + self.h_warp / 2 + lift]),
                        self.w_warp, self.h_warp, L_y))
        for j in range(-n, n):
            out.append(("x", np.array([0.0, (j + 0.5) * self.l_y, self.t_x / 2 - self.h_weft / 2 + lift]),
                        self.w_weft, self.h_weft, L_x))
        return out


def roving_meshes(textile, n=1, lift=0.0, sections=24):
    """Rovings around the clip as elliptical prisms (trimesh), see Textile.rovings."""
    import trimesh
    out = []
    for axis, c, w, h, length in textile.rovings(n, lift):
        m = trimesh.creation.cylinder(radius=1.0, height=length, sections=sections)
        S = np.diag([w / 2, h / 2, 1.0, 1.0]) if axis == "x" else np.diag([w / 2, h / 2, 1.0, 1.0])
        m.apply_transform(S)                                     # ellipse in the xy plane, length along z
        R = np.eye(4)                                            # columns: images of width, height, length
        if axis == "x":                                          # width -> y, height -> z, length -> x
            R[:3, :3] = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)
        else:                                                    # width -> x, height -> z, length -> y
            R[:3, :3] = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]], float)
        m.apply_transform(R)
        m.apply_translation(c)
        out.append(m)
    return out


# ── planar faces of the two pieces (connectivity, no Boolean) ───────────────

class _Points:
    """Shared vertices: the same coordinates give the same index."""

    def __init__(self):
        self.X, self._key = [], {}

    def idx(self, p):
        k = tuple(round(float(v), 9) + 0.0 for v in p)
        if k not in self._key:
            self._key[k] = len(self.X)
            self.X.append([float(v) for v in p])
        return self._key[k]

    def array(self):
        return np.array(self.X, float)


_SQUARE = ((1, 1), (-1, 1), (-1, -1), (1, -1))
_MARK_SIDES = (0, 2)       # pyramid sides carrying the marks: +y face (corners 0-1) and -y face (corners 2-3)


def _glyphs(text, H, s, gap=0.8):
    """Polygons (u, v) of the Roman numeral `text` from I bars and V chevrons of stroke s and height H,
    centred on u = 0, v from 0 (bottom) to H (top)."""
    W_V = 0.75 * H
    widths = [s if ch == "I" else W_V for ch in text]
    u = -(sum(widths) + gap * (len(text) - 1)) / 2
    polys = []
    for ch, w in zip(text, widths):
        if ch == "I":
            polys.append([(u, 0.0), (u + s, 0.0), (u + s, H), (u, H)])
        else:
            phi = math.atan2(H, w / 2)
            a, t_v = s / math.sin(phi), s / math.cos(phi)
            polys.append([(u, H), (u + w / 2, 0.0), (u + w, H), (u + w - a, H), (u + w / 2, t_v), (u + a, H)])
        u += w + gap
    return polys


def _glyph_width(text, H, s, gap=0.8):
    return sum(s if ch == "I" else 0.75 * H for ch in text) + gap * (len(text) - 1)


def _pyramid_corners(w_c, z_c, w_a, z_a):
    base = [np.array([sx * w_c / 2, sy * w_c / 2, z_c]) for sx, sy in _SQUARE]
    apex = [np.array([sx * w_a / 2, sy * w_a / 2, z_a]) for sx, sy in _SQUARE]
    return base, apex


def mark_frame(clip, piece, side):
    """Frame of the mark on pyramid side `side` of a piece: (origin, e_u, e_v, n) such that a glyph point
    (u, v) lies at origin + u e_u + v e_v on the face, n the outward normal, e_v the service-up direction
    along the slant (towards the apex of the socket, towards the base of the pin piece), e_u the reader's
    right seen from outside."""
    if clip.shape == "cone":
        return _mark_frame_cone(clip, piece, side)
    if piece == "pin":
        base, apex = _pyramid_corners(clip.w_c, -clip.t_x / 2, clip.w_tip, clip.z_apex("pin"))
    else:
        base, apex = _pyramid_corners(clip.w_c, clip.t_x / 2, clip.w_tip, clip.z_apex("socket"))
    c0, c1 = base[side], base[(side + 1) % 4]
    a0, a1 = apex[side], apex[(side + 1) % 4]
    m_c, m_a = (c0 + c1) / 2, (a0 + a1) / 2
    e_s = (m_a - m_c) / np.linalg.norm(m_a - m_c)
    e = (c1 - c0) / np.linalg.norm(c1 - c0)
    n = np.cross(e, e_s)
    if n @ np.array([m_c[0], m_c[1], 0.0]) < 0:
        n = -n
    n = n / np.linalg.norm(n)
    if piece == "pin":
        e_v, origin = -e_s, m_c + e_s * (clip.mark_offset + clip.mark_height)
    else:
        e_v, origin = e_s, m_c + e_s * clip.mark_offset
    e_u = np.cross(e_v, n)
    return origin, e_u, e_v, n


def _mark_frame_cone(clip, piece, side):
    """Frame of the mark on the cone: the tangent plane at the middle of the mark on the meridian of
    the side (+y for side 0, -y for side 2), e_v the meridian tangent in the service-up direction,
    n the outward normal, e_u the reader's right; the glyph point (u, v), v from 0 to mark_height,
    lies at origin + u e_u + v e_v with the plane touching the cone at v = mark_height / 2."""
    z_b, z_a = (-clip.t_x / 2, clip.z_formwork) if piece == "pin" else (clip.t_x / 2, clip.z_free)
    pr = clip._cone_profile(z_b, z_a)
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pr, axis=0), axis=1))]
    s_mid = clip.mark_offset + clip.mark_height / 2
    r_m, z_m = float(np.interp(s_mid, arc, pr[:, 0])), float(np.interp(s_mid, arc, pr[:, 1]))
    dr, dz = np.gradient(pr[:, 0], arc), np.gradient(pr[:, 1], arc)
    t_r, t_z = float(np.interp(s_mid, arc, dr)), float(np.interp(s_mid, arc, dz))
    norm = math.hypot(t_r, t_z)
    t_r, t_z = t_r / norm, t_z / norm                           # meridian tangent towards the tip
    theta = math.pi / 2 if side == 0 else -math.pi / 2
    e_r = np.array([math.cos(theta), math.sin(theta), 0.0])
    e_z = np.array([0.0, 0.0, 1.0])
    n = t_z * e_r - t_r * e_z                                     # normal in the meridian plane
    if n @ e_r < 0:
        n = -n
    n = n / np.linalg.norm(n)
    tangent = t_r * e_r + t_z * e_z
    e_v = tangent if piece == "socket" else -tangent             # service-up: to the tip (socket), to the base (pin)
    P_mid = r_m * e_r + z_m * e_z
    origin = P_mid - (clip.mark_height / 2) * e_v
    e_u = np.cross(e_v, n)
    return origin, e_u, e_v, n


def mark_polygons(clip, piece):
    """[(side, text, frame, [glyph polygons (u, v)])] of the marks of a piece."""
    if not clip.marks:
        return []
    out = []
    for k, side in enumerate(_MARK_SIDES):
        text = clip.marks[min(k, len(clip.marks) - 1)]
        out.append((side, text, mark_frame(clip, piece, side), _glyphs(text, clip.mark_height, clip.mark_stroke)))
    return out


def _pyramid_faces(P, faces, w_c, z_c, w_a, z_a, clip=None, piece=None):
    """Base square w_c at z_c, apex flat w_a at z_a: the apex face and four sides (triangles for a sharp
    apex), the marks of the clip engraved into the sides of _MARK_SIDES as pockets (inner loop of the
    side, walls, floor).  Returns the base corner indices."""
    base_pts, apex_pts = _pyramid_corners(w_c, z_c, w_a, z_a)
    base = [P.idx(p) for p in base_pts]
    side_faces = {}
    if w_a > 0:
        apex = [P.idx(p) for p in apex_pts]
        faces.append([apex])
        for i in range(4):
            faces.append([[base[i], base[(i + 1) % 4], apex[(i + 1) % 4], apex[i]]])
            side_faces[i] = len(faces) - 1
    else:
        tip = P.idx((0.0, 0.0, z_a))
        for i in range(4):
            faces.append([[base[i], base[(i + 1) % 4], tip]])
            side_faces[i] = len(faces) - 1
    if clip is not None and clip.marks:
        for side, text, (origin, e_u, e_v, n), polys in mark_polygons(clip, piece):
            for poly in polys:
                top = [P.idx(origin + u * e_u + v * e_v) for u, v in poly]
                floor = [P.idx(origin + u * e_u + v * e_v - clip.mark_depth * n) for u, v in poly]
                faces[side_faces[side]].append(top)
                for k in range(len(top)):
                    faces.append([[top[k], top[(k + 1) % len(top)], floor[(k + 1) % len(top)], floor[k]]])
                faces.append([floor])
    return base


def _cone_faces(P, faces, clip, z_b, z_a, exact=False):
    """Faces of the concave cone frustum between the base plane z_b and the tip plane z_a.  Polygonal
    (exact=False): planar trapezoids between the rings of the sampled profile (same angles on two
    coaxial circles) and the tip n-gon, returning the base ring indices.  Exact (for a CAD kernel):
    one entry ("revolve", profile) for the surface of revolution of the (r, z) profile, the tip cap
    as the loop [("circle", r_a, z_a)] and the base returned as the loop marker ("circle", r_c, z_b),
    which the caller uses as the outer loop of the base face.  The marks are not engraved on the
    cone (no planar face carries them)."""
    pr = clip._cone_profile(z_b, z_a)
    if exact:
        faces.append(("revolve", pr))
        if pr[-1, 0] > 1e-6:
            faces.append([("circle", float(pr[-1, 0]), float(pr[-1, 1]))])   # tip flat (a ball closes on its pole)
        return ("circle", float(pr[0, 0]), float(pr[0, 1]))
    n = clip.n_seg
    pr = pr[np.unique(np.linspace(0, len(pr) - 1, 13).round().astype(int))]   # 12 bands keep the Brep light
    pole = pr[-1, 0] < 1e-6
    body = pr[:-1] if pole else pr
    rings = [[P.idx((r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n), z)) for i in range(n)]
             for r, z in body]
    for a, b in zip(rings[:-1], rings[1:]):
        for i in range(n):
            faces.append([[a[i], a[(i + 1) % n], b[(i + 1) % n], b[i]]])
    if pole:                                                                # the ball closes on its pole
        tip = P.idx((0.0, 0.0, float(pr[-1, 1])))
        for i in range(n):
            faces.append([[rings[-1][i], rings[-1][(i + 1) % n], tip]])
    else:
        faces.append([rings[-1]])                                           # tip flat
    return rings[0]


def pin_faces(clip, m=None, exact=False):
    """Planar faces of the pin piece as (X, faces): X the shared vertices,
    faces a list of loop lists, loops[0] the outer loop and loops[1:] inner
    loops (vertex indices).  The pin is two hooks, each a half prism with the
    arc of the pin sampled by m segments from the slot plane to the slot
    plane, the head a half annulus at the catch face, a ring of triangles up
    the lead-in cone and a half disc on top.  The slot runs l_s into the
    pyramid as a pocket of three faces, and each slot plane y = +-s_p/2 is one
    planar face from the pocket floor up to the head top.  The base top face
    carries the keyhole of the two pin halves and the pocket as its inner
    loop.  The marks are pockets in the +-y pyramid faces.  With exact=True the cone comes as a
    surface of revolution and circle loops (see _cone_faces) for a CAD kernel."""
    m = max(8, clip.n_seg // 2) if m is None else m
    s = clip.s_p / 2
    half = (clip.d_p + 2 * clip.u + 2.0) / 2
    z_floor, z_base = -clip.t_x / 2 - clip.l_s, -clip.t_x / 2
    z_h, z_land, z_top = clip.z_h, clip.z_land, clip.z_top
    r_s, r_h, r_t = clip.d_p / 2, clip.d_p / 2 + clip.u, clip.r_top
    P, faces = _Points(), []

    def arc(r, z, sign):
        th0 = math.asin(s / r)
        return [P.idx((r * math.cos(th0 + (math.pi - 2 * th0) * i / m),
                       sign * r * math.sin(th0 + (math.pi - 2 * th0) * i / m), z)) for i in range(m + 1)]

    def F(sx, sy):
        return P.idx((sx * half, sy * s, z_floor))

    def G(sx, sy):
        return P.idx((sx * half, sy * s, z_base))

    if clip.shape == "cone":
        base = _cone_faces(P, faces, clip, z_base, clip.z_formwork, exact)
    else:
        base = _pyramid_faces(P, faces, clip.w_c, z_base, clip.w_tip, clip.z_apex("pin"), clip, "pin")
        if exact and clip.r_tip > 1e-6:
            faces.append(("sphere", float(clip.r_tip), float(clip.z_apex("pin"))))   # the tip ball, a separate solid
    faces.append([[F(1, -1), F(1, 1), F(-1, 1), F(-1, -1)]])                 # pocket floor
    faces.append([[F(1, -1), F(1, 1), G(1, 1), G(1, -1)]])                   # pocket end wall x = +half
    faces.append([[F(-1, 1), F(-1, -1), G(-1, -1), G(-1, 1)]])               # pocket end wall x = -half
    S_of = {}
    pointed = r_t <= s + 1e-9                                                # the slot takes the whole lead-in tip
    for sign in (1, -1):
        S, B, H = arc(r_s, z_base, sign), arc(r_s, z_h, sign), arc(r_h, z_h, sign)
        L_ = arc(r_h, z_land, sign) if clip.l_c > 0 else H                  # top of the land
        T = [P.idx((0.0, sign * s, z_top))] * (m + 1) if pointed else arc(r_t, z_top, sign)
        S_of[sign] = S
        for i in range(m):
            faces.append([[S[i], S[i + 1], B[i + 1], B[i]]])                 # shaft wall
            if clip.l_c > 0:
                faces.append([[H[i], H[i + 1], L_[i + 1], L_[i]]])           # land, cylindrical
            faces.append([[L_[i], L_[i + 1], T[i]]])                         # lead-in cone (a fan to the edge when pointed)
            if not pointed:
                faces.append([[L_[i + 1], T[i + 1], T[i]]])
        faces.append([H + B[::-1]])                                          # catch face, half annulus
        if not pointed:
            faces.append([T])                                                # head top, half disc
        plane = [F(-1, sign), F(1, sign), G(1, sign), S[0], B[0], H[0]]
        if clip.l_c > 0:
            plane += [L_[0]]
        plane += [T[0]] if pointed else [T[0], T[m]]
        if clip.l_c > 0:
            plane += [L_[m]]
        plane += [H[m], B[m], S[m], G(-1, sign)]
        faces.append([plane])                                                # slot plane y = sign s
    keyhole = [G(1, 1)] + S_of[1] + [G(-1, 1), G(-1, -1)] + S_of[-1][::-1] + [G(1, -1)]
    faces.append([base, keyhole])                                            # base top with the keyhole
    return P.array(), faces


def socket_faces(clip, n=None, exact=False):
    """Planar faces of the socket piece as (X, faces), see pin_faces: the
    base square with the hole as inner loop, the hole wall through the lip,
    the lip top as an annulus, the cavity wall and ceiling, and the pyramid
    with the marks."""
    n = clip.n_seg if n is None else n
    z_base, z_h, z_c = clip.t_x / 2, clip.z_h, clip.z_roof
    r_hole, r_cav = clip.d_p / 2 + clip.cl, clip.r_cavity
    P, faces = _Points(), []

    def ring(r, z):
        return [P.idx((r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n), z)) for i in range(n)]

    if clip.shape == "cone":
        base = _cone_faces(P, faces, clip, z_base, clip.z_free, exact)
    else:
        base = _pyramid_faces(P, faces, clip.w_c, z_base, clip.w_tip, clip.z_apex("socket"), clip, "socket")
        if exact and clip.r_tip > 1e-6:
            faces.append(("sphere", float(clip.r_tip), float(clip.z_apex("socket"))))
    Hb, Ht, Cb, Ct = ring(r_hole, z_base), ring(r_hole, z_h), ring(r_cav, z_h), ring(r_cav, z_c)
    faces.append([base, Hb])                                                 # base with the hole
    for i in range(n):
        faces.append([[Hb[i], Hb[(i + 1) % n], Ht[(i + 1) % n], Ht[i]]])     # hole wall
        faces.append([[Cb[i], Cb[(i + 1) % n], Ct[(i + 1) % n], Ct[i]]])     # cavity wall
    faces.append([Cb, Ht])                                                   # lip top, annulus
    if clip.a_p > 0:                                                         # conical roof at a_p
        apex = P.idx((0.0, 0.0, clip.z_cavity))
        for i in range(n):
            faces.append([[Ct[i], Ct[(i + 1) % n], apex]])
    else:
        faces.append([Ct])                                                   # cavity ceiling
    return P.array(), faces


def check_faces(X, faces, tol=1e-6):
    """Topology and planarity of a face set: every edge of every loop must be
    shared by exactly two loops and every face must be planar.  Returns the
    list of violations (empty for a closed shell)."""
    from collections import Counter
    bad, edges = [], Counter()
    for f, loops in enumerate(faces):
        pts = np.vstack([X[list(loop)] for loop in loops])
        n = newell_normal(X[list(loops[0])])
        nn = np.linalg.norm(n)
        if nn < 1e-12:
            bad.append(f"face {f} has no area")
            continue
        d = (pts - pts[0]) @ (n / nn)
        if np.abs(d).max() > tol:
            bad.append(f"face {f} is not planar ({np.abs(d).max():.2e})")
        for loop in loops:
            for i in range(len(loop)):
                a, b = loop[i], loop[(i + 1) % len(loop)]
                if a == b:
                    bad.append(f"face {f} repeats vertex {a}")
                edges[(min(a, b), max(a, b))] += 1
    for e, k in edges.items():
        if k != 2:
            bad.append(f"edge {e} is used {k} times")
    return bad


# ── the facets of the module ─────────────────────────────────────────────────

def facet_thickness(wb, dz=None):
    """Effective thickness t = (h - dz) |n_z| of the seven facets of the UR quarter.  dz = {facet: mm}
    is a vertical tolerance of the upper formwork, an offset along z of the free face only that leaves
    the facet dz thinner in the vertical direction (WB 2.0: 3 mm on VII), so its normal thickness drops
    by dz |n_z|; facets that are not named keep t = h |n_z|.  The reinforcement layer keeps its height,
    so the textile of such a facet is no longer at t/2 (facet_textile_height)."""
    if not hasattr(wb, "X_ur_ZTM"):
        wb.zero_thickness_module()
    dz = dz or {}
    bad = set(dz) - set(FACETS)
    if bad:
        raise ValueError(f"unknown facets {sorted(bad)} in the tolerance, use {FACETS}")
    X = wb.X_ur_ZTM
    out = {}
    for name, f in zip(FACETS, wb.I_ur_SURFACES_ZTM):
        n = newell_normal(X[f])
        nn = np.linalg.norm(n)
        h = wb.h - float(dz.get(name, 0.0))
        if h <= 0:
            raise ValueError(f"tolerance {dz[name]} mm leaves no thickness on facet {name} (h = {wb.h})")
        out[name] = float(h * abs(n[2]) / nn) if nn > 1e-12 else math.nan
    return out


def facet_textile_height(wb, layer=None):
    """Normal distance z_t = z_m |n_z| of the textile mid-plane from the formwork face of the seven facets,
    for the layer at the vertical height z_m above the lower face (default h/2).  It equals t/2 without a
    tolerance and is the z_t of the clip of a facet whose upper formwork is offset by dz."""
    if not hasattr(wb, "X_ur_ZTM"):
        wb.zero_thickness_module()
    z_m = wb.h / 2 if layer is None else float(layer)
    X = wb.X_ur_ZTM
    out = {}
    for name, f in zip(FACETS, wb.I_ur_SURFACES_ZTM):
        n = newell_normal(X[f])
        nn = np.linalg.norm(n)
        out[name] = float(z_m * abs(n[2]) / nn) if nn > 1e-12 else math.nan
    return out


def facet_slope(wb):
    """Slope of the seven facets against the horizontal, in degrees."""
    if not hasattr(wb, "X_ur_ZTM"):
        wb.zero_thickness_module()
    X = wb.X_ur_ZTM
    out = {}
    for name, f in zip(FACETS, wb.I_ur_SURFACES_ZTM):
        n = newell_normal(X[f])
        nn = np.linalg.norm(n)
        out[name] = float(np.degrees(np.arccos(min(1.0, abs(n[2]) / nn)))) if nn > 1e-12 else math.nan
    return out


def _ensure_reinforcement(wb, kind):
    wb._catalogue_ensure(kind)
    if not hasattr(wb, f"rebar_{kind}_LR"):
        getattr(wb, f"compute_{kind}_LR")()


def mesh_openings(wb, kind="TMSE"):
    """Centres of the mesh openings of the flat reinforcement grid, between the
    warp lines x_min + l_x/2 + i l_x and the weft lines y_min + l_y/2 + j l_y of
    compute_*_LR."""
    _ensure_reinforcement(wb, kind)
    X_all = np.vstack(list(getattr(wb, f"X_ur_{kind}_L_flat").values()))
    x_min, y_min = X_all[:, :2].min(axis=0)
    x_max, y_max = X_all[:, :2].max(axis=0)
    xs = x_min + wb.l_x * np.arange(1, int(np.floor((x_max - x_min) / wb.l_x)) + 1)
    ys = y_min + wb.l_y * np.arange(1, int(np.floor((y_max - y_min) / wb.l_y)) + 1)
    return xs, ys


def _inside_with_margin(poly, pts, margin):
    """Points (k, 2) inside the polygon (n, 2) and at least `margin` from its boundary."""
    poly = np.asarray(poly, float)[:, :2]
    pts = np.asarray(pts, float)[:, :2]
    A, B = poly, np.roll(poly, -1, axis=0)
    inside = np.zeros(len(pts), bool)
    dist = np.full(len(pts), np.inf)
    for a, b in zip(A, B):
        crosses = (a[1] > pts[:, 1]) != (b[1] > pts[:, 1])
        x_at = a[0] + (pts[:, 1] - a[1]) * (b[0] - a[0]) / ((b[1] - a[1]) if b[1] != a[1] else 1e-300)
        inside ^= crosses & (pts[:, 0] < x_at)
        ab = b - a
        t = np.clip(((pts - a) @ ab) / max(ab @ ab, 1e-300), 0.0, 1.0)
        dist = np.minimum(dist, np.linalg.norm(pts - (a + t[:, None] * ab), axis=1))
    return inside & (dist >= margin)


def place_clips(wb, clip_of, pitch=6, margin=None, part=0, kind="TMSE", layer=None, dz=None):
    """Clips of a catalogue part at mesh openings of the reinforcement grid.

    clip_of(t) returns the TextileClip of a facet of thickness t, or None for
    no clip on that facet.  An opening is admissible when the whole base lies
    on the facet (distance to the facet boundary at least `margin`, default
    the half diagonal w_c / sqrt 2).  Of the admissible openings every
    `pitch`-th one in both grid directions is taken, with the lattice phase
    that puts the most clips on the facet.  Each placement holds the facet
    name, t, the clip, the flat opening centre p_flat, the folded centre q on
    the textile mid-plane and the rotation R = [e_1 e_2 n] of the clip frame
    (e_1 along the warp rovings, n the facet normal to the free face).
    dz = {facet: mm} lowers the upper formwork of those facets (facet_thickness), so their clips are
    built for t = (h - dz) |n_z|; the textile and the clip centre stay at the layer."""
    _ensure_reinforcement(wb, kind)
    layer = wb.layers[0] if layer is None else layer
    X_flat = getattr(wb, f"X_ur_{kind}_L_flat")[layer]
    I_L = getattr(wb, f"I_ur_{kind}_L")
    mapper = wb.compute_mapper()
    t_facet = facet_thickness(wb, dz)
    xs, ys = mesh_openings(wb, kind)
    quarters = wb.CATALOGUE_QUARTERS[wb.CATALOGUE_TYPES.get(part, part)]
    placements = []
    for f, face in enumerate(I_L):
        k = wb.LR_MAPPING[f]
        name = FACETS[k]
        t = round(t_facet[name], 2)       # facets of equal thickness share one clip design
        clip = clip_of(t)
        if clip is None:
            continue
        m = clip.w_c / math.sqrt(2) if margin is None else margin
        grid = [(i, j) for i in range(len(xs)) for j in range(len(ys))]
        ok = _inside_with_margin(X_flat[list(face)], [(xs[i], ys[j]) for i, j in grid], m)
        adm = [ij for ij, o in zip(grid, ok) if o]
        if not adm:
            continue
        phases = [(i0, j0) for i0 in range(pitch) for j0 in range(pitch)]
        count = {ph: sum(1 for i, j in adm if (i % pitch, j % pitch) == ph) for ph in phases}
        best = max(phases, key=count.get)
        n = newell_normal(mapper.B[k])
        n = n / np.linalg.norm(n)
        n = n if n[2] >= 0 else -n
        for i, j in adm:
            if (i % pitch, j % pitch) != best:
                continue
            p = np.array([xs[i], ys[j], 0.0])
            q = mapper.fold_k[k](p) + layer * E_Z
            e1 = mapper.fold_k[k](p + np.array([1.0, 0.0, 0.0])) - mapper.fold_k[k](p)
            e1 = e1 - n * (e1 @ n)
            e1 = e1 / np.linalg.norm(e1)
            for sx, sy in quarters:
                S = np.diag([sx, sy, 1.0])
                n_s, e1_s = S @ n, S @ e1
                R = np.c_[e1_s, np.cross(n_s, e1_s), n_s]
                placements.append(dict(facet=name, k=k, t=t, clip=clip, quarter=(sx, sy),
                                       p_flat=p, q=S @ q, R=R))
    return placements


def placement_table(wb, placements, clip_of, dz=None):
    """One row per facet: slope, t, the clip heights and the clip count of the placed part (dz as in
    place_clips)."""
    import pandas as pd
    t_facet, slope = facet_thickness(wb, dz), facet_slope(wb)
    rows = []
    for name in FACETS:
        t = t_facet[name]
        clip = clip_of(t)
        n_clips = sum(1 for pl in placements if pl["facet"] == name)
        rows.append({"facet": name, "slope [deg]": round(slope[name], 1), "t [mm]": round(t, 2),
                     "h_1 [mm]": round(clip.h_1, 2) if clip else None,
                     "h_2 [mm]": round(clip.h_2, 2) if clip else None,
                     "d_p [mm]": clip.d_p if clip else None,
                     "hook strain [%]": round(100 * clip.hook_strain, 2) if clip else None,
                     "clips": n_clips})
    return pd.DataFrame(rows).set_index("facet")


def transform(mesh, pl):
    """Copy of a local-frame mesh placed at pl['q'] with rotation pl['R']."""
    T = np.eye(4)
    T[:3, :3] = pl["R"]
    T[:3, 3] = pl["q"]
    return mesh.copy().apply_transform(T)


def clip_meshes(placements):
    """{clip: {'pin': mesh, 'socket': mesh}} built once per distinct clip design."""
    out = {}
    for pl in placements:
        if pl["clip"] not in out:
            out[pl["clip"]] = pl["clip"].meshes()
    return out


def placed_meshes(placements):
    """[(piece, mesh in module coordinates)] of every placement."""
    cache = clip_meshes(placements)
    out = []
    for pl in placements:
        for piece, m in cache[pl["clip"]].items():
            out.append((piece, transform(m, pl)))
    return out


# ── export ───────────────────────────────────────────────────────────────────

def export_stl(placements, folder, stem="clip"):
    """Pin and socket STL of every distinct clip design of the placements,
    named by t: <stem>_pin_t14.67.stl, <stem>_socket_t14.67.stl.  Returns a list
    of records with the file names, volumes and PLA masses."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    for clip, pieces in clip_meshes(placements).items():
        n_clips = sum(1 for pl in placements if pl["clip"] == clip)
        rec = {"t [mm]": round(clip.t, 2), "clips": n_clips}
        for piece, m in pieces.items():
            path = folder / f"{stem}_{piece}_t{clip.t:.2f}.stl"
            m.export(path)
            rec[f"{piece} file"] = path.name
            rec[f"{piece} volume [mm3]"] = round(float(m.volume), 1)
            rec[f"{piece} mass [g]"] = round(float(m.volume) * RHO_PLA, 2)
            if not m.is_watertight:
                raise ValueError(f"{path.name} is not watertight")
        records.append(rec)
    return records


def bed_overhang(mesh, angle):
    """Faces of a piece in its print orientation (+z up) that look down at the bed flatter than
    `angle` degrees and are not on the bed: a boolean mask over the faces."""
    n = mesh.face_normals
    z = mesh.triangles[:, :, 2]
    on_bed = z.max(axis=1) < mesh.bounds[0, 2] + 0.02
    return (n[:, 2] < -math.cos(math.radians(angle))) & ~on_bed


def catch_faces(clip, mesh):
    """Faces of the pin piece that are the catch faces of the hooks (the plane z_h, r <= d_p/2 + u)."""
    c = mesh.triangles.mean(axis=1)
    return (np.abs(c[:, 2] - clip.z_h) < 1e-3) & (np.hypot(c[:, 0], c[:, 1]) <= clip.d_p / 2 + clip.u + 1e-3)


def print_table(clips, l_z=0.1, w_n=0.4, kappa=0.5):
    """Printability of the pieces of each clip design, one row per piece.
    The socket piece prints base down, the pin piece apex down (its pin
    above the base).  The overhanging members are the ribs of a frame (both
    pieces) or the faces of a solid pin piece; a member at the angle alpha
    over the bed moves by l_z / tan(alpha) per layer of height l_z, and a
    line of width w_n still carries a step of kappa w_n (0.2 mm, the 45
    degree rule of a 0.2 mm layer), beyond it the member needs support.
    The ring of a frame pin piece prints as bridges of w_c - 2 w_e between
    the rib tops, unless a_p > 0 chamfers it; a socket cone flatter than
    a_p stands on fins.  The faces under the limit are measured on the mesh:
    the area of the faces that look down flatter than atan(l_z / (kappa w_n))
    off the bed, the catch faces of the hooks counted apart.  The smallest
    feature is the thinner of a rib, the ring and a hook."""
    import pandas as pd
    rows = []
    limit = math.degrees(math.atan2(l_z, kappa * w_n))
    for clip in clips:
        hook = (clip.d_p - clip.s_p) / 2
        tip = "tip down" if clip.shape == "cone" else "apex down"
        meshes = clip.meshes()
        for piece, h, orientation in (("pin", clip.h_1, tip), ("socket", clip.h_2, "base down")):
            if clip.frame and piece == "socket" and clip.socket_filled:
                member, slope = "fins", 90.0
            elif clip.frame:
                member, slope = "ribs", clip.rib_slope(h)
            elif piece == "pin":
                member, slope = "faces", clip.face_slope(h)
            else:
                member, slope = "none", 90.0
            step = l_z / math.tan(math.radians(slope))
            m = meshes[piece]
            down = bed_overhang(m, limit)
            catch = catch_faces(clip, m) if piece == "pin" else np.zeros(len(m.faces), bool)
            rows.append({"t [mm]": round(clip.t, 2), "piece": piece, "orientation": orientation,
                         "overhang": member, "slope over the bed [deg]": round(slope, 1),
                         "step per layer [mm]": round(step, 2), "step limit [mm]": kappa * w_n,
                         "support": bool(step > kappa * w_n + 1e-9),
                         "ring bridge [mm]": round(clip.w_c - 2 * clip.w_e, 1) if clip.frame and piece == "pin" and clip.a_p <= 0 else 0.0,
                         "faces under the limit [mm2]": round(float(m.area_faces[down & ~catch].sum()), 1),
                         "catch faces [mm2]": round(float(m.area_faces[down & catch].sum()), 1),
                         "smallest feature [mm]": round(min(clip.w_e, clip.b_z, hook) if clip.frame else hook, 2)})
    return pd.DataFrame(rows).set_index(["t [mm]", "piece"])


def volume_table(clips):
    """PLA of the pieces of each clip design as a frame and as the solid
    pyramids of the same parameters (frame=False, built without the checks,
    since a solid body does not hold the deep slot of the frame's core), the
    share saved, the volume of the pyramids that the concrete fills (solid
    minus frame) and the PLA of one clip."""
    import pandas as pd
    rows = []
    for clip in clips:
        solid = TextileClip(**{**clip.params(), "frame": False, "strict": False})   # reference, checks off
        v_f = {k: float(m.volume) for k, m in clip.meshes().items()}
        v_s = {k: float(m.volume) for k, m in solid.meshes().items()}
        tot_f, tot_s = sum(v_f.values()), sum(v_s.values())
        rows.append({"t [mm]": round(clip.t, 2),
                     "pin solid [mm3]": round(v_s["pin"], 1), "pin frame [mm3]": round(v_f["pin"], 1),
                     "socket solid [mm3]": round(v_s["socket"], 1), "socket frame [mm3]": round(v_f["socket"], 1),
                     "PLA saved [%]": round(100 * (1 - tot_f / tot_s), 1),
                     "concrete in the halves [mm3]": round(tot_s - tot_f, 1),
                     "PLA per clip [g]": round(tot_f * RHO_PLA, 2)})
    return pd.DataFrame(rows).set_index("t [mm]")


# ── figures ──────────────────────────────────────────────────────────────────

TEX_RC = {"text.usetex": True, "font.family": "serif", "font.size": 8,
          "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}"}
LW = dict(outline=0.9, thin=0.45, hatch=0.3)
_ARROW = dict(arrowstyle="-|>", mutation_scale=6, lw=0.45, color="k", shrinkA=0, shrinkB=0)


def _halo():
    import matplotlib.patheffects as pe
    return [pe.Stroke(linewidth=2.2, foreground="w"), pe.Normal()]


def _outline(ax, poly, lw=None, fill="w", z=3, edge="k"):
    """Outline (and fill) of a shapely polygon with its holes."""
    lw = LW["outline"] if lw is None else lw
    for g in getattr(poly, "geoms", [poly]):
        if g.is_empty:
            continue
        if fill:
            ax.fill(*g.exterior.xy, color=fill, lw=0, zorder=z - 1)
        ax.plot(*g.exterior.xy, color=edge, lw=lw, zorder=z, solid_joinstyle="miter")
        for ring in g.interiors:
            if fill:
                ax.fill(*ring.xy, color="w", lw=0, zorder=z - 1)
            ax.plot(*ring.xy, color=edge, lw=lw, zorder=z, solid_joinstyle="miter")


def _hatch(ax, poly, angle=45.0, spacing=0.9, colour="k", lw=None, z=2.5):
    """Section hatching: parallel lines at `angle` degrees clipped to the polygon."""
    from shapely.geometry import LineString
    lw = LW["hatch"] if lw is None else lw
    minx, miny, maxx, maxy = poly.bounds
    a = math.radians(angle)
    d = np.array([math.cos(a), math.sin(a)])
    nrm = np.array([-d[1], d[0]])
    corners = np.array([[minx, miny], [maxx, miny], [maxx, maxy], [minx, maxy]])
    c_lo, c_hi = (corners @ nrm).min(), (corners @ nrm).max()
    L = 2 * math.hypot(maxx - minx, maxy - miny)
    centre = np.array([(minx + maxx) / 2, (miny + maxy) / 2])
    c0 = centre @ nrm
    for c in np.arange(c_lo, c_hi + spacing, spacing):
        base = centre + (c - c0) * nrm
        cut = LineString([base - d * L, base + d * L]).intersection(poly)
        for g in getattr(cut, "geoms", [cut]):
            if g.geom_type == "LineString" and not g.is_empty:
                x, y = g.xy
                ax.plot(x, y, color=colour, lw=lw, zorder=z, solid_capstyle="butt")


def _ext(ax, p_obj, p_dim, gap=0.5, over=0.9):
    """Extension line from just off the object point to just past the dimension line."""
    p_obj, p_dim = np.asarray(p_obj, float), np.asarray(p_dim, float)
    d = p_dim - p_obj
    n = np.linalg.norm(d)
    if n < 1e-9:
        return
    d = d / n
    a, b = p_obj + d * gap, p_dim + d * over
    ax.plot([a[0], b[0]], [a[1], b[1]], color="k", lw=LW["thin"], zorder=6, path_effects=_halo())


def _dimension(ax, p0, p1, text, offset=0.0, obj0=None, obj1=None, text_at="mid", fs=8, min_inside=3.2):
    """Linear dimension of the object points obj0, obj1 (default p0, p1), the dimension line through
    p0, p1 shifted by `offset` along the left normal of p0 -> p1, text parallel above the line (left of a
    vertical line, read from the right).  Arrows inside when the length allows, outside otherwise;
    text_at = 'mid', 'left' or 'right' of the dimension line."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    obj0 = p0 if obj0 is None else np.asarray(obj0, float)
    obj1 = p1 if obj1 is None else np.asarray(obj1, float)
    d = p1 - p0
    if d[0] < -1e-9 or (abs(d[0]) < 1e-9 and d[1] < 0):            # read left to right, bottom to top
        p0, p1, obj0, obj1, d = p1, p0, obj1, obj0, -d
        offset = -offset
    L = np.linalg.norm(d)
    d = d / L
    nrm = np.array([-d[1], d[0]])
    q0, q1 = p0 + nrm * offset, p1 + nrm * offset
    _ext(ax, obj0, q0)
    _ext(ax, obj1, q1)
    if L >= min_inside:
        ax.annotate("", xy=q1, xytext=q0, zorder=6, arrowprops=dict(_ARROW, arrowstyle="<|-|>"))
    else:
        ax.plot([q0[0], q1[0]], [q0[1], q1[1]], color="k", lw=LW["thin"], zorder=6)
        ax.annotate("", xy=q0, xytext=q0 - d * 2.4, zorder=6, arrowprops=_ARROW)
        ax.annotate("", xy=q1, xytext=q1 + d * 2.4, zorder=6, arrowprops=_ARROW)
    angle = math.degrees(math.atan2(d[1], d[0]))
    c = (q0 + q1) / 2 + nrm * 0.75
    ha = "center"
    if text_at == "right":
        c = q1 + d * (2.8 if L < min_inside else 0.8) + nrm * 0.0
        ha = "left"
    elif text_at == "left":
        c = q0 - d * (2.8 if L < min_inside else 0.8)
        ha = "right"
    ax.text(c[0], c[1], text, fontsize=fs, ha=ha, va="center", rotation=angle, rotation_mode="anchor",
            zorder=7, bbox=dict(fc="w", ec="none", pad=0.3))


def _leader(ax, p_obj, p_text, text, fs=8, ha="left"):
    """Leader with the arrowhead on the object and the text at p_text."""
    ax.annotate(text, xy=p_obj, xytext=p_text, fontsize=fs, ha=ha, va="center", zorder=7,
                arrowprops=_ARROW, bbox=dict(fc="w", ec="none", pad=0.4))


def _centre_line(ax, x, z0, z1):
    ax.plot([x, x], [z0, z1], color="k", lw=LW["thin"], dashes=(7, 1.5, 1.2, 1.5), zorder=1.5)


def _axes_mm(fig, left, bottom, xr, zr, s):
    """Axes placed at (left, bottom) inches showing the mm ranges xr, zr at the scale s inch/mm."""
    W, H = fig.get_size_inches()
    ax = fig.add_axes([left / W, bottom / H, (xr[1] - xr[0]) * s / W, (zr[1] - zr[0]) * s / H])
    ax.set_xlim(*xr)
    ax.set_ylim(*zr)
    ax.set_aspect("equal")
    ax.set_axis_off()
    return ax


def _caption(ax, text, fs=8):
    ax.text(0.5, -0.02, text, fontsize=fs, ha="center", va="top", transform=ax.transAxes)


def fig_section(clip, path=None, w_r=3.0, l_x=12.7, l_y=12.7, t_fw=4.0, scale=0.085):
    """Technical drawing of the clip with LaTeX labels: (a) the pin piece and (b) the socket
    piece in section at twice the scale of (c) the clicked clip between the lower and the upper
    formwork, section A-A through a mesh opening with the weft rovings cut and the warp rovings
    behind the plane, and (d) the plan of the textile at the clip with the section line and the
    marks of the socket piece.  (a) stands over (c) and (b) over (d), the captions of a row on
    one line.  Saves PNG and PDF and returns the PNG path; the figure is closed."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle
    from shapely.geometry import box

    s, s2 = scale, 2 * scale
    z_fw, z_top = clip.z_formwork, clip.z_free
    r_s, r_h, r_t = clip.d_p / 2, clip.d_p / 2 + clip.u, clip.r_top
    r_hole, r_cav = r_s + clip.cl, r_h + clip.cl
    z_base, z_sbase = -clip.t_x / 2, clip.t_x / 2
    z_h, z_land, z_head = clip.z_h, clip.z_land, clip.z_top
    z_floor = z_base - clip.l_s
    sq = clip.w_c / 2
    xw = 0.5 * max(2 * l_y + w_r + 4.0, clip.w_c + 6.0)
    xa = (-sq - 7.0, sq + 12.0)
    za = (z_fw - 8.0, z_head + 4.5)
    zb = (z_sbase - 4.5, z_top + 9.0)
    xc = (-xw - 9.0, xw + 9.0)
    zc = (z_fw - t_fw - 3.0, z_top + t_fw + 3.0)
    L = max(l_x, l_y) + 2.5
    xd = (-L - 7.0, L + 7.0)
    zd = (-L - 9.0, L + 6.0)
    gap, cap = 0.45, 0.42
    wa, wb = [(xa[1] - xa[0]) * s2] * 2
    wc, wd = (xc[1] - xc[0]) * s, (xd[1] - xd[0]) * s
    ha_, hb = (za[1] - za[0]) * s2, (zb[1] - zb[0]) * s2
    hc, hd = (zc[1] - zc[0]) * s, (zd[1] - zd[0]) * s
    row1, row2 = max(ha_, hb) + cap, max(hc, hd) + cap
    x1, x2 = gap, gap + max(wa, wc) + gap                 # the two columns: (a) over (c), (b) over (d)
    W = x2 + max(wb, wd) + gap
    H = gap + row2 + gap + row1 + 0.1

    with plt.rc_context(TEX_RC):
        fig = plt.figure(figsize=(W, H))
        y1, y2 = gap + row2 + gap + cap, gap + cap        # axes bottoms: the captions of a row on one line

        # (a) pin piece
        ax = _axes_mm(fig, x1, y1, xa, za, s2)
        piece = clip.section("pin")
        _outline(ax, piece)
        _hatch(ax, piece, 45.0, spacing=0.8)
        _centre_line(ax, 0.0, z_fw - 3.0, z_head + 2.0)
        if clip.frame:
            _dimension(ax, (sq - clip.w_b, z_base), (sq, z_base), r"$w_b$", offset=-3.0)
            _dimension(ax, (sq - clip.w_e, z_base), (sq, z_base), r"$w_e$", offset=2.2, text_at="right")
            y_r = sq - clip.b_z * (sq - clip.w_tip / 2) / clip.h_1
            _dimension(ax, (-sq - 1.4, z_base - clip.b_z), (-sq - 1.4, z_base), r"$b_z$", offset=0.0,
                       obj0=(-y_r, z_base - clip.b_z), obj1=(-sq, z_base), text_at="left")
        if clip.shape == "cone":                                  # the rounded point (the pyramid ends in its apex)
            _dimension(ax, (-clip.w_a / 2, z_fw), (clip.w_a / 2, z_fw), r"$w_a$", offset=-2.4,
                       obj0=(-clip.w_a / 2, z_fw + clip.r_tip), obj1=(clip.w_a / 2, z_fw + clip.r_tip))
        _dimension(ax, (-sq, z_fw), (sq, z_fw), r"$w_c$", offset=-5.4, obj0=(-sq, z_base), obj1=(sq, z_base))
        _dimension(ax, (-sq, z_fw), (-sq, z_base), r"$h_1$", offset=3.2, obj0=(0.0, z_fw))
        _dimension(ax, (-r_h, z_land), (-r_h, z_head), r"$l_h$", offset=2.6, obj1=(-r_t, z_head))
        if clip.l_c > 0:
            _dimension(ax, (-r_h, z_h), (-r_h, z_land), r"$l_c$", offset=2.6)
        _leader(ax, (-r_t + 0.1, z_head), (-r_h - 3.4, z_head + 2.4), r"$\varnothing d_t$", ha="right")
        _dimension(ax, (-clip.s_p / 2, z_head), (clip.s_p / 2, z_head), r"$s_p$", offset=2.4)
        x_r = sq + 3.4
        _dimension(ax, (x_r, z_floor), (x_r, z_base), r"$l_s$", offset=0.0,
                   obj0=(clip.s_p / 2, z_floor), obj1=(clip.s_p / 2, z_base))
        _dimension(ax, (x_r + 3.6, z_base), (x_r + 3.6, z_h), r"$t_x + t_l$", offset=0.0,
                   obj0=(r_s, z_base), obj1=(r_h, z_h))
        _dimension(ax, (r_s, z_h), (r_h, z_h), r"$u$", offset=-1.5, text_at="right")
        _leader(ax, (-r_s, (z_base + z_h) / 2), (-r_h - 2.2, (z_base + z_h) / 2 - 0.2), r"$\varnothing d_p$", ha="right")
        _leader(ax, (r_h, z_h + 0.15), (r_h + 3.0, z_head + 1.6), r"$\varnothing\,(d_p + 2u)$")
        _caption(ax, "(a) pin piece, section, 2:1 of (c)")

        # (b) socket piece
        ax = _axes_mm(fig, x2, y1, xa, zb, s2)
        piece = clip.section("socket")
        _outline(ax, piece)
        _hatch(ax, piece, 135.0, spacing=0.8)
        _centre_line(ax, 0.0, z_sbase - 3.0, z_top + 2.5)
        if clip.frame:
            _leader(ax, (clip.r_housing - 0.2, clip.z_housing - 0.5), (sq + 2.0, clip.z_housing + 1.4),
                    r"$\varnothing\,(d_p + 2(u + c_l + w_{min}))$")
        if clip.shape == "cone":
            _dimension(ax, (-clip.w_a / 2, z_top), (clip.w_a / 2, z_top), r"$w_a$", offset=2.4,
                       obj0=(-clip.w_a / 2, z_top - clip.r_tip), obj1=(clip.w_a / 2, z_top - clip.r_tip))
        _dimension(ax, (-sq, z_top), (sq, z_top), r"$w_c$", offset=5.4, obj0=(-sq, z_sbase), obj1=(sq, z_sbase))
        _dimension(ax, (-sq, z_sbase), (-sq, z_top), r"$h_2$", offset=3.2, obj1=(0.0, z_top))
        x_r = sq + 3.4
        _dimension(ax, (x_r, z_sbase), (x_r, z_h), r"$t_l$", offset=0.0, obj0=(r_hole, z_sbase), obj1=(r_cav, z_h))
        if clip.a_p > 0:                                          # conical roof, apex on the axis
            _dimension(ax, (x_r + 3.6, z_h), (x_r + 3.6, clip.z_cavity), r"roof at $a_p$", offset=0.0,
                       obj0=(r_cav, z_h), obj1=(0.0, clip.z_cavity))
        else:
            _dimension(ax, (x_r + 3.6, z_h), (x_r + 3.6, clip.z_cavity), r"$l_c + l_h + p$" if clip.l_c > 0 else r"$l_h + p$",
                       offset=0.0, obj0=(r_cav, z_h), obj1=(r_cav, clip.z_cavity))
        _leader(ax, (-r_hole, z_sbase + clip.t_l / 2), (-r_hole - 2.5, z_sbase - 2.6), r"$\varnothing\,(d_p + 2c_l)$", ha="right")
        _leader(ax, (r_cav, (z_h + clip.z_roof) / 2), (sq - 1.0, clip.z_cavity + 3.6), r"$\varnothing\,(d_p + 2(u + c_l))$")
        _caption(ax, "(b) socket piece, section, 2:1 of (c)")

        # (c) the clicked clip between the formworks, section A-A
        ax = _axes_mm(fig, x1, y2, xc, zc, s)
        ax.add_patch(Rectangle((-xw, z_fw), 2 * xw, z_top - z_fw, fc=(0.93, 0.93, 0.93), ec="none", zorder=0.5))
        for z0 in (z_fw - t_fw, z_top):
            fw = box(-xw, z0, xw, z0 + t_fw)
            _outline(ax, fw, lw=LW["outline"], fill="w", z=1.2)
            _hatch(ax, fw, 45.0, spacing=1.4, colour=(0.35, 0.35, 0.35), z=1.1)
        ax.add_patch(Rectangle((-xw, z_base), 2 * xw, clip.t_x / 2, fc=(0.80, 0.80, 0.80), ec="k", lw=LW["thin"], zorder=1.3))
        for y in (-l_y / 2, l_y / 2):
            ax.add_patch(Rectangle((y - w_r / 2, 0.0), w_r, clip.t_x / 2, fc="k", ec="k", lw=0.3, zorder=1.4))
        pin, sock = clip.section("pin"), clip.section("socket")
        _outline(ax, pin)
        _hatch(ax, pin, 45.0)
        _outline(ax, sock)
        _hatch(ax, sock, 135.0)
        _centre_line(ax, 0.0, z_fw - t_fw - 1.5, z_top + t_fw + 1.5)
        x_l = -xw - 3.2
        _dimension(ax, (x_l, z_fw), (x_l, 0.0), r"$z_t = t/2$", offset=0.0, obj0=(-xw, z_fw), obj1=(-xw, 0.0))
        _dimension(ax, (x_l - 3.6, z_fw), (x_l - 3.6, z_top), r"$t$", offset=0.0, obj0=(-xw, z_fw), obj1=(-xw, z_top))
        _dimension(ax, (xw + 3.2, z_base), (xw + 3.2, z_sbase), r"$t_x$", offset=0.0, text_at="right",
                   obj0=(xw, z_base), obj1=(xw, z_sbase))
        for z0, name in ((z_fw - t_fw / 2, "lower formwork"), (z_top + t_fw / 2, "upper formwork")):
            ax.text(0.0, z0, name, fontsize=7, ha="center", va="center", zorder=7, bbox=dict(fc="w", ec="none", pad=0.5))
        ax.text(-sq - 1.5, z_top - 0.8, "concrete", fontsize=7, ha="right", va="top", zorder=7)
        _leader(ax, (-l_y / 2, clip.t_x / 4), (-xw + 1.0, z_top - 3.4), "weft roving, cut")
        _leader(ax, (-l_y / 2 - w_r / 2 - 1.2, -clip.t_x / 4), (-xw + 1.0, z_fw + 2.6), "warp roving behind")
        _leader(ax, (sq - 2.5, z_base - 1.6), (xw - 1.0, z_fw + 2.6), "pin piece", ha="right")
        _leader(ax, (sq - 2.5, z_sbase + 1.6), (xw - 1.0, z_top - 3.4), "socket piece", ha="right")
        _caption(ax, "(c) clip clicked in the formwork, section A--A")

        # (d) plan of the textile at the clip
        ax = _axes_mm(fig, x2, y2, xd, zd, s)
        for j in (-1, 0):                                                     # warp along y, lower layer
            x = (j + 0.5) * l_x
            ax.add_patch(Rectangle((x - w_r / 2, -L), w_r, 2 * L, fc=(0.62, 0.62, 0.62), ec="k", lw=0.3, zorder=1))
        for j in (-1, 0):                                                     # weft along x, upper layer
            y = (j + 0.5) * l_y
            ax.add_patch(Rectangle((-L, y - w_r / 2), 2 * L, w_r, fc=(0.25, 0.25, 0.25), ec="k", lw=0.3, zorder=1.2))
        from matplotlib.patches import Circle
        if clip.shape == "cone":
            ea = clip.w_a / 2
            ax.add_patch(Circle((0, 0), sq, fc="w", ec="k", lw=LW["outline"], alpha=0.85, zorder=2))
            ax.add_patch(Circle((0, 0), ea, fc="w", ec="k", lw=LW["thin"], zorder=2.2))
            if clip.frame:                                                    # ring bore, ribs, plate sectors
                ax.add_patch(Circle((0, 0), sq - clip.w_b, fc="none", ec="k", lw=LW["thin"], zorder=2.2))
                for k in range(clip.n_rib):
                    th = 2 * math.pi * (k + 0.5) / clip.n_rib
                    for dth in (-1, 1):
                        off = dth * clip.w_e / 2
                        ax.plot([ea * math.cos(th) - off * math.sin(th), sq * math.cos(th) - off * math.sin(th)],
                                [ea * math.sin(th) + off * math.cos(th), sq * math.sin(th) + off * math.cos(th)],
                                color="k", lw=LW["thin"], zorder=2.2)
        else:
            ax.add_patch(Rectangle((-sq, -sq), 2 * sq, 2 * sq, fc="w", ec="k", lw=LW["outline"], alpha=0.85, zorder=2))
            for sx, sy in _SQUARE:                                            # pyramid edges to the apex
                ax.plot([sx * sq, 0.0], [sy * sq, 0.0], color="k", lw=LW["thin"], zorder=2.2)
            if clip.frame:                                                    # ring opening and rib inner edges
                si = sq - clip.w_b
                ax.add_patch(Rectangle((-si, -si), 2 * si, 2 * si, fc="none", ec="k", lw=LW["thin"], zorder=2.2))
                for sx, sy in _SQUARE:
                    ax.plot([sx * (sq - clip.w_e), 0.0], [sy * sq, 0.0], color="k", lw=LW["thin"], zorder=2.2)
                    ax.plot([sx * sq, 0.0], [sy * (sq - clip.w_e), 0.0], color="k", lw=LW["thin"], zorder=2.2)
        for side, text, (origin, e_u, e_v, n), polys in mark_polygons(clip, "socket"):   # marks, seen from above
            for poly in polys:
                pts = np.array([origin + u * e_u + v * e_v for u, v in poly])
                ax.fill(pts[:, 0], pts[:, 1], color=(0.3, 0.3, 0.3), lw=0, zorder=2.4)
        th = np.linspace(0, 2 * np.pi, 90)
        ax.plot(r_h * np.cos(th), r_h * np.sin(th), color="k", lw=LW["thin"], dashes=(3, 1.5), zorder=2.3)
        y_a = L + 4.2
        ax.plot([0, 0], [-y_a - 2.0, y_a], color="k", lw=0.9, dashes=(7, 1.5, 1.2, 1.5), zorder=2.5)
        for y0 in (-y_a - 2.0, y_a):
            ax.annotate("", xy=(-3.2, y0), xytext=(0.0, y0), zorder=6, arrowprops=dict(_ARROW, lw=0.8, mutation_scale=8))
            ax.text(1.0, y0, "A", fontsize=8, ha="left", va="center", zorder=7)
        _dimension(ax, (-0.5 * l_x, -L), (0.5 * l_x, -L), r"$l_x$", offset=-3.0)
        _dimension(ax, (-L, -0.5 * l_y), (-L, 0.5 * l_y), r"$l_y$", offset=3.0)
        _dimension(ax, (0.5 * l_x - w_r / 2, -L), (0.5 * l_x + w_r / 2, -L), r"$w_r$", offset=-3.0, text_at="right")
        _dimension(ax, (L, -sq), (L, sq), r"$w_c$", offset=-3.0, obj0=(sq, -sq), obj1=(sq, sq))
        _leader(ax, (r_h * 0.7071, -r_h * 0.7071), (sq + 1.0, -sq - 3.6), r"$\varnothing\,(d_p + 2u)$ hidden")
        _caption(ax, "(d) plan of the textile at a clip, weft over warp, marks of the socket piece")

        paths = []
        if path:
            path = Path(path)
            for suffix in (path.suffix or ".png", ".pdf"):
                out = path.with_suffix(suffix)
                fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.05)
                paths.append(out)
        plt.close(fig)
    return paths[0] if paths else None


def _shaded(meshes_colours, alpha=1.0):
    """Triangles and RGBA colours of [(mesh, colour)] shaded by the face normal."""
    from waterbomb.symmetric.web_figures import LIGHT
    tris, cols = [], []
    for m, colour in meshes_colours:
        T = m.triangles
        k = 0.62 + 0.38 * np.abs(m.face_normals @ LIGHT)
        tris.append(T)
        cols.append(np.c_[np.clip(np.asarray(colour)[None] * k[:, None], 0, 1), np.full(len(T), alpha)])
    return np.concatenate(tris), np.concatenate(cols)


def fig_clip_3d(clip, path=None, w_r=3.0, l_x=12.7, l_y=12.7, lift=None, figsize=(11, 5), elev=16, azim=-55, n=1):
    """Shaded 3D view of one clip on a textile patch, exploded and clicked."""
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from waterbomb.symmetric.web_figures import set_3d

    lift = clip.h_2 + 6.0 if lift is None else lift
    pieces = clip.meshes()
    fig = plt.figure(figsize=figsize)
    for col, (title, dz, dz_tex) in enumerate((("exploded", 2 * lift, lift), ("clicked", 0.0, 0.0))):
        ax = fig.add_subplot(1, 2, col + 1, projection="3d")
        socket = pieces["socket"].copy()
        socket.apply_translation([0.0, 0.0, dz])
        items = [(pieces["pin"], COLOUR["pin"]), (socket, COLOUR["socket"])]
        items += [(b, COLOUR["textile"]) for b in textile_patch(clip.t_x, w_r, l_x, l_y, n=n, lift=dz_tex)]
        T, C = _shaded(items)
        ax.add_collection3d(Poly3DCollection(T, facecolors=C, edgecolors="none"))
        r = (n + 0.5) * max(l_x, l_y)
        set_3d(ax, [-r, -r, clip.z_formwork - 2.0], [r, r, clip.z_free + 2 * lift + 2.0], elev=elev, azim=azim)
        ax.set_title(title, fontsize=9)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig


def _polygons_to_triangles(X, I):
    from waterbomb.symmetric.web_figures import ear_clip
    tri = []
    for face in I:
        face = list(face)
        ears, _ = ear_clip(X[face])
        tri += [[face[a], face[b], face[c]] for a, b, c in ears]
    return np.array(tri, dtype=np.uint32)


def fig_module(wb, placements, path=None, part=0, kind="TMSE", layer=None, elev=35, azim=-58,
               figsize=(10, 7), size=40.0, module_alpha=0.22, title=None):
    """The catalogue part with its textile (rovings of the layer) and the clips
    of the placements that belong to it, one shaded collection."""
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
    from waterbomb.symmetric.web_figures import LIGHT, set_3d, tessellate

    layer = wb.layers[0] if layer is None else layer
    name = wb.CATALOGUE_TYPES.get(part, part)
    quarters = set(wb.CATALOGUE_QUARTERS[name])
    X, I = wb.catalogue_surfaces(kind, part)
    T, N = tessellate(X, I, size)
    k = 0.62 + 0.38 * np.abs(N @ LIGHT)
    tris = [T]
    cols = [np.c_[np.tile(COLOUR["module"], (len(T), 1)) * k[:, None], np.full(len(T), module_alpha)]]
    cache = clip_meshes(placements)
    for pl in placements:
        if pl["quarter"] not in quarters:
            continue
        for piece, m in cache[pl["clip"]].items():
            t, c = _shaded([(transform(m, pl), COLOUR[piece])])
            tris.append(t)
            cols.append(c)
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(projection="3d")
    ax.add_collection3d(Poly3DCollection(np.concatenate(tris), facecolors=np.concatenate(cols), edgecolors="none"))
    bars = wb.catalogue_reinforcement(kind, part, "folded")[layer]
    segs = np.concatenate([Xr[np.asarray(Ir)] for Xr, Ir in bars.values()])
    ax.add_collection3d(Line3DCollection(segs, colors=[COLOUR["textile"]], linewidths=0.5, alpha=0.8))
    lo, hi = X.min(axis=0) - 5.0, X.max(axis=0) + 5.0
    set_3d(ax, lo, hi, elev=elev, azim=azim)
    ax.set_title(title or f"{name}: textile at the layer {layer} and {sum(1 for pl in placements if pl['quarter'] in quarters)} clips", fontsize=9)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig


FACET_COLOURS = {"I": (0.55, 0.63, 0.80), "II": (0.93, 0.70, 0.35), "III": (0.60, 0.78, 0.55), "IV": (0.80, 0.55, 0.60),
                 "V": (0.70, 0.60, 0.85), "VI": (0.95, 0.85, 0.45), "VII": (0.55, 0.78, 0.82)}


def fig_facets(wb, path=None, figsize=(14, 5.0)):
    """Where the thicknesses t_I .. t_VII are.  (a) The upper-right quarter
    with its seven facets coloured and labelled on the upper face, (b) their
    plan with slope and t, (c) the vertical extrusion by h against the normal
    thickness t = h cos(phi) on the slopes phi of IV and V."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MplPolygon
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from waterbomb.symmetric.web_figures import LIGHT, set_3d, tessellate

    wb._catalogue_ensure("TM")
    t, slope = facet_thickness(wb), facet_slope(wb)
    Xz, h = wb.X_ur_ZTM, wb.h
    X, I = wb.catalogue_surfaces("TM", 1)
    fig = plt.figure(figsize=figsize)
    grid = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.0, 0.95])
    box = dict(fc="w", ec="none", alpha=0.75, pad=0.5)

    ax = fig.add_subplot(grid[0], projection="3d")
    T, N = tessellate(X, I, 30.0)
    k = 0.62 + 0.38 * np.abs(N @ LIGHT)
    cols = np.c_[np.tile(COLOUR["module"], (len(T), 1)) * k[:, None], np.full(len(T), 0.35)]
    ax.add_collection3d(Poly3DCollection(T, facecolors=cols, edgecolors="none"))
    for name, f in zip(FACETS, wb.I_ur_SURFACES_ZTM):
        Pf = Xz[list(f)] + np.array([0.0, 0.0, h + 0.3])
        ax.add_collection3d(Poly3DCollection([Pf], facecolors=[FACET_COLOURS[name] + (0.95,)], edgecolors="k", linewidths=0.4))
        c = Pf.mean(axis=0)
        ax.text(c[0], c[1], c[2] + 4.0, name, fontsize=9, ha="center", va="center", weight="bold", bbox=box)
    lo, hi = X.min(axis=0) - 5.0, X.max(axis=0) + 5.0
    set_3d(ax, lo, hi, elev=42, azim=-62)
    ax.set_title("(a) upper-right quarter, facets on the upper face", fontsize=9)

    ax = fig.add_subplot(grid[1])
    for name, f in zip(FACETS, wb.I_ur_SURFACES_ZTM):
        Pf = Xz[list(f)][:, :2]
        ax.add_patch(MplPolygon(Pf, closed=True, fc=FACET_COLOURS[name], ec="k", lw=0.5))
        c = Pf.mean(axis=0)
        if name in ("I", "II", "III"):
            ax.text(c[0], c[1], name, fontsize=7.5, ha="center", va="center")
        else:
            ax.text(c[0], c[1], "%s\n$\\varphi$ = %.0f$^\\circ$\n$t_{\\mathrm{%s}}$ = %.2f" % (name, slope[name], name, t[name]),
                    fontsize=7.5, ha="center", va="center", bbox=box)
    strips = ",   ".join("%s: $\\varphi$ = %.0f$^\\circ$, $t_{\\mathrm{%s}}$ = %.2f" % (n, slope[n], n, t[n]) for n in ("I", "II", "III"))
    ax.text(0.5, -0.14, "strips " + strips, fontsize=7.5, ha="center", va="top", transform=ax.transAxes)
    ax.set_xlim(Xz[:, 0].min() - 10, Xz[:, 0].max() + 10)
    ax.set_ylim(Xz[:, 1].min() - 10, Xz[:, 1].max() + 10)
    ax.set_aspect("equal")
    ax.set_xlabel("x [mm]", fontsize=8)
    ax.set_ylabel("y [mm]", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title("(b) plan of the quarter, slope $\\varphi$ and t in mm", fontsize=9)

    ax = fig.add_subplot(grid[2])
    x0 = 0.0
    for name in ("IV", "V"):
        phi = math.radians(slope[name])
        L = 46.0
        d = np.array([math.cos(phi), math.sin(phi)]) * L
        lower = np.array([[x0, 0.0], [x0 + d[0], d[1]]])
        upper = lower + np.array([0.0, h])
        ax.add_patch(MplPolygon(np.vstack([lower, upper[::-1]]), closed=True, fc=FACET_COLOURS[name], ec="k", lw=0.6))
        mid = lower.mean(axis=0)
        ax.annotate("", xy=(mid[0], mid[1] + h), xytext=(mid[0], mid[1]),
                    arrowprops=dict(arrowstyle="<->", lw=0.7, shrinkA=0, shrinkB=0))
        ax.text(mid[0] - 1.2, mid[1] + h / 2, "$h$", fontsize=9, ha="right", va="center")
        nrm = np.array([-math.sin(phi), math.cos(phi)])
        p0 = mid + d / L * 10.0
        ax.annotate("", xy=p0 + nrm * t[name], xytext=p0,
                    arrowprops=dict(arrowstyle="<->", lw=0.7, color="k", shrinkA=0, shrinkB=0))
        ax.text(*(p0 + nrm * t[name] / 2 + d / L * 2.0), "$t_{\\mathrm{%s}}$" % name, fontsize=9, ha="left", va="center")
        ax.text(x0 + d[0] / 2, -5.5, "%s, $\\varphi$ = %.1f$^\\circ$\n$t_{\\mathrm{%s}} = h\\cos\\varphi$ = %.2f" % (name, slope[name], name, t[name]),
                fontsize=8, ha="center", va="top")
        x0 += d[0] + 30.0
    ax.set_xlim(-8, x0 - 20)
    ax.set_ylim(-18, 62)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title("(c) vertical extrusion h = %.0f, normal thickness $t = h\\cos\\varphi$" % h, fontsize=9)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig


# ── k3d ──────────────────────────────────────────────────────────────────────

def _k3d_mesh(m, color, **kw):
    import k3d
    warnings.filterwarnings("ignore", message="Given trait value dtype")   # traittypes and numpy 2
    return k3d.mesh(m.vertices.astype(np.float32), m.faces.astype(np.uint32), color=color, side="double", **kw)


def view_clip(clip, textile=None, lift=0.0):
    """k3d view of one clip on a textile patch (the rovings of `textile`, or plain bars without
    it); lift > 0 raises the socket piece."""
    import k3d
    import trimesh
    pieces = clip.meshes()
    socket = pieces["socket"].copy()
    socket.apply_translation([0.0, 0.0, lift])
    rovings = roving_meshes(textile, n=1) if textile is not None else textile_patch(clip.t_x)
    plot = k3d.plot(grid_visible=False)
    plot += _k3d_mesh(pieces["pin"], K3D["pin"], name="pin piece")
    plot += _k3d_mesh(socket, K3D["socket"], name="socket piece")
    plot += _k3d_mesh(trimesh.util.concatenate(rovings), K3D["textile"], name="textile")
    return plot


def view_module(wb, placements, part=0, kind="TMSE", layer=None, module_opacity=0.3):
    """k3d view of the catalogue part, its rovings and the clips."""
    import k3d
    import trimesh
    warnings.filterwarnings("ignore", message="Given trait value dtype")
    layer = wb.layers[0] if layer is None else layer
    name = wb.CATALOGUE_TYPES.get(part, part)
    quarters = set(wb.CATALOGUE_QUARTERS[name])
    X, I = wb.catalogue_surfaces(kind, part)
    plot = k3d.plot(grid_visible=False)
    plot += k3d.mesh(X.astype(np.float32), _polygons_to_triangles(X, I), color=K3D["module"],
                     opacity=module_opacity, side="double", name=name)
    bars = wb.catalogue_reinforcement(kind, part, "folded")[layer]
    for direction, (Xr, Ir) in bars.items():
        Ir = np.asarray(Ir, dtype=np.uint32)
        plot += k3d.lines(Xr.astype(np.float32), Ir, indices_type="segment", color=K3D["textile"],
                          width=0.6, shader="simple", name=f"{direction} rovings")
    cache = clip_meshes(placements)
    for piece in ("pin", "socket"):
        ms = [transform(cache[pl["clip"]][piece], pl) for pl in placements if pl["quarter"] in quarters]
        if ms:
            plot += _k3d_mesh(trimesh.util.concatenate(ms), K3D[piece], name=f"{piece} pieces")
    return plot


# ── rendering (z-buffer rasteriser, no OpenGL needed) ───────────────────────

def _raster_loop(px, py, F, W, H, attr):
    """Rasterise the triangles F (pixel coordinates px, py) into a depth buffer with the
    per-vertex attribute `attr` (depth-like, the largest value wins when `attr` is a light
    depth, the smallest when it is a camera 1/z).  Returns (buffer, face id, barycentrics)."""
    best = np.full((H, W), np.inf)
    fid = np.full((H, W), -1, int)
    bary = np.zeros((H, W, 3))
    for k in range(len(F)):
        i0, i1, i2 = F[k]
        x0, y0, x1, y1, x2, y2 = px[i0], py[i0], px[i1], py[i1], px[i2], py[i2]
        xmin, xmax = int(max(0, math.floor(min(x0, x1, x2)))), int(min(W - 1, math.ceil(max(x0, x1, x2))))
        ymin, ymax = int(max(0, math.floor(min(y0, y1, y2)))), int(min(H - 1, math.ceil(max(y0, y1, y2))))
        if xmin > xmax or ymin > ymax:
            continue
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(area) < 1e-9:
            continue
        X, Y = np.meshgrid(np.arange(xmin, xmax + 1) + 0.5, np.arange(ymin, ymax + 1) + 0.5)
        w0 = ((x1 - X) * (y2 - Y) - (x2 - X) * (y1 - Y)) / area
        w1 = ((x2 - X) * (y0 - Y) - (x0 - X) * (y2 - Y)) / area
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
        if not inside.any():
            continue
        inv = w0 * attr[i0] + w1 * attr[i1] + w2 * attr[i2]          # 1/z interpolates linearly in the image
        sub = best[ymin:ymax + 1, xmin:xmax + 1]
        upd = inside & (inv < sub)
        if not upd.any():
            continue
        sub[upd] = inv[upd]
        fid[ymin:ymax + 1, xmin:xmax + 1][upd] = k
        bsub = bary[ymin:ymax + 1, xmin:xmax + 1]
        bsub[upd] = np.stack([w0[upd], w1[upd], w2[upd]], axis=1)
    return best, fid, bary


def render(items, eye, target, up=(0.0, 0.0, 1.0), fov=22.0, size=(1500, 1100), ss=2,
           light=(-0.5, -0.4, 1.0), key=0.95, fill_dir=(0.7, 0.9, 0.25), fill=0.28, ambient=0.24,
           spec=0.22, shininess=36.0, shadow=0.5, shadow_res=2048, bg=(1.0, 1.0, 1.0)):
    """PIL image of [(mesh, colour, gloss)]: perspective camera at `eye` looking at `target`, flat
    shading with a key light (direction towards the light) casting a shadow map, a fill light and
    Blinn specular highlights, rendered at `ss` times the size and downsampled."""
    from PIL import Image
    W, H = int(size[0] * ss), int(size[1] * ss)
    V, F, C, G, off = [], [], [], [], 0
    for m, colour, gloss in items:
        V.append(np.asarray(m.vertices, float))
        F.append(np.asarray(m.faces, int) + off)
        C.append(np.tile(np.asarray(colour, float), (len(m.faces), 1)))
        G.append(np.full(len(m.faces), float(gloss)))
        off += len(m.vertices)
    V, F, C, G = np.vstack(V), np.vstack(F), np.vstack(C), np.concatenate(G)
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    f = target - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, np.asarray(up, float))
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    D = V - eye
    xv, yv, zv = D @ r, D @ u, D @ f
    focal = (H / 2) / math.tan(math.radians(fov) / 2)
    px, py = W / 2 + focal * xv / zv, H / 2 - focal * yv / zv
    P0, P1, P2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    N = np.cross(P1 - P0, P2 - P0)
    N /= np.linalg.norm(N, axis=1)[:, None] + 1e-12
    view = eye - (P0 + P1 + P2) / 3
    view /= np.linalg.norm(view, axis=1)[:, None]
    N = np.where((N * view).sum(1)[:, None] < 0, -N, N)
    l = np.asarray(light, float)
    l /= np.linalg.norm(l)
    l2 = np.asarray(fill_dir, float)
    l2 /= np.linalg.norm(l2)
    diff, diff2 = np.clip(N @ l, 0, 1), np.clip(N @ l2, 0, 1)
    hv = l + view
    hv /= np.linalg.norm(hv, axis=1)[:, None]
    spec_f = np.clip((N * hv).sum(1), 0, 1) ** shininess

    _, fid, bary = _raster_loop(px, py, F, W, H, 1.0 / zv)
    hit = fid >= 0
    k = fid[hit]
    b = bary[hit]
    w = b / zv[F[k]]                                             # perspective-correct weights
    w /= w.sum(1)[:, None]
    Pw = w[:, 0:1] * V[F[k, 0]] + w[:, 1:2] * V[F[k, 1]] + w[:, 2:3] * V[F[k, 2]]
    lit = np.ones(len(k))
    if shadow > 0:
        a = np.cross(l, [0.0, 0.0, 1.0] if abs(l[2]) < 0.9 else [1.0, 0.0, 0.0])
        a /= np.linalg.norm(a)
        bb = np.cross(l, a)
        la, lb, ld = V @ a, V @ bb, V @ l
        lo_a, hi_a, lo_b, hi_b = la.min() - 1, la.max() + 1, lb.min() - 1, lb.max() + 1
        res = shadow_res
        sx, sy = (la - lo_a) / (hi_a - lo_a) * (res - 1), (lb - lo_b) / (hi_b - lo_b) * (res - 1)
        smap, _, _ = _raster_loop(sx, sy, F, res, res, -ld)       # smallest -ld = closest to the light
        pa, pb, pd = Pw @ a, Pw @ bb, Pw @ l
        ix = np.clip(((pa - lo_a) / (hi_a - lo_a) * (res - 1)).round().astype(int), 0, res - 1)
        iy = np.clip(((pb - lo_b) / (hi_b - lo_b) * (res - 1)).round().astype(int), 0, res - 1)
        occl = np.zeros(len(k))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                jx, jy = np.clip(ix + dx, 0, res - 1), np.clip(iy + dy, 0, res - 1)
                occl += (-smap[jy, jx] > pd + 0.12)
        lit = 1.0 - shadow * occl / 9.0
    shade = ambient + key * diff[k] * lit + fill * diff2[k]
    col = C[k] * shade[:, None] + (spec * G[k] * spec_f[k] * lit)[:, None]
    img = np.ones((H, W, 3)) * np.asarray(bg, float)
    img[hit] = np.clip(col, 0, 1)
    im = Image.fromarray((img * 255).round().astype(np.uint8))
    return im.resize((int(size[0]), int(size[1])), Image.LANCZOS)


RENDER_COLOUR = dict(pin=(0.96, 0.58, 0.18), socket=(0.30, 0.56, 0.86), carbon=(0.16, 0.16, 0.17))


def fig_render(clip, textile, path=None, lift=None, elev=18.0, azim=55.0, distance=None, size=(1500, 1100),
               figsize=(12, 4.6)):
    """Rendered views of the clip on the textile, exploded (textile lifted by `lift`, socket by 2 lift)
    and clicked, the warp rovings along y and the weft rovings along x at their own width and
    height, the marks on the +y faces towards the camera.  Saves PNG and returns the path."""
    import matplotlib.pyplot as plt
    lift = clip.h_2 + 6.0 if lift is None else lift
    pieces = clip.meshes()
    views = []
    for name, dz_s, dz_t in (("exploded", 2 * lift, lift), ("clicked", 0.0, 0.0)):
        socket = pieces["socket"].copy()
        socket.apply_translation([0.0, 0.0, dz_s])
        items = [(pieces["pin"], RENDER_COLOUR["pin"], 0.35), (socket, RENDER_COLOUR["socket"], 0.35)]
        items += [(m, RENDER_COLOUR["carbon"], 0.7) for m in roving_meshes(textile, n=1, lift=dz_t)]
        z_lo, z_hi = clip.z_formwork, clip.z_free + dz_s
        target = np.array([0.0, 0.0, (z_lo + z_hi) / 2])
        span = max(3 * max(textile.l_x, textile.l_y), z_hi - z_lo)
        dist = 2.6 * span if distance is None else distance
        el, az = math.radians(elev), math.radians(azim)
        eye = target + dist * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
        views.append((name, render(items, eye, target, size=size)))
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    for ax, (name, im) in zip(axes, views):
        ax.imshow(im)
        ax.set_axis_off()
        ax.set_title(name, fontsize=9)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=220, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return path
