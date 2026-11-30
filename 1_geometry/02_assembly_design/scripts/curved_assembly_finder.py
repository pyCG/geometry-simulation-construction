"""
Curved assembly finder: module parameters of a cylindrical (barrel-vault) assembly
of symmetric waterbomb modules from its global size, in closed form.

Notation of the geometry papers: GP = 02_JP_Geometry (base cell, shifted rotation
R*_ij, rays, s_h,ij, lattice), SP = 04_JP_SemiSymmetric (placement T^ur, half-turn
G^ur = T^ur Z with rotation H^ur about the axis direction m^ur).  The derivation
is in notebooks/curved_assembly_finder.ipynb and docs/curved_assembly_finder.tex.

The flat finder (``assembly_finder.py``) fixes the crease line by the flatness
condition ``c cos g = z_corner`` (GP flat).  Here ``c`` is free, the dihedral angle
``theta`` is not zero, and the rectangle of ``n_x x n_y`` units bends about an
axis parallel to ``x`` into a sector of a cylinder.

Forward model
-------------
Two heights set the curvature, the fold height of U and the crease height of V,
the vertical component of the crease line V - C::

    z_corner = a (1 - sin g) / cos g,        c_z = c cos g
    w = sqrt(b^2 - z_corner^2),              tan(theta / 2) = (z_corner - c_z) / w

``H^ur = R_ij R_z(pi)`` is the half-turn about ``m^ur = (0, -sin(theta/2), cos(theta/2))``,
both ray conditions of the placement hold with the one parameter
``lam = 1 + h / c_z`` (``assembly.py`` stores ``lam - 1`` as lambda_1 = lambda_2), the
slide is ``Delta s_ij = (h/c_z) u^ur - R_ij h`` and the module spacing
``s^ur_h = O_j - O_i = (S_x, S_y, S_z)`` has::

    S_x  = lam a + c_z tan g + 2 e_x
    (S_y, S_z) = S_yz (cos(theta/2), sin(theta/2)),
    S_yz = lam w / cos(theta/2) + 2 (c_z + h) sin(theta/2) + 2 e_y cos(theta/2)

The lattice is ``O_kl = (k S_x, r_A sin(l theta), r_A (1 - cos(l theta)))``, k + l even,
with the signed radius ``r_A = S_yz / (2 sin(theta/2))`` of the reference circle
(positive when the cylinder axis lies on the side of the fold nodes).  The
rectangle of units spans::

    L_x = 2 n_x S_x,   opening theta_A = 2 n_y |theta|,
    span = 2 |r_A| sin(theta_A/2),   rise = |r_A| (1 - cos(theta_A/2))

between two radial end planes.  The four-module cycle closes for every design.

Inverse problem
---------------
From the length, span, rise and depth, the side of the fold nodes, ``h``, the
counts and the offsets: ``theta = -+theta_A/(2 n_y)``, ``S_yz = 2 |r_A| sin(|theta|/2)``,
``S_x = L_x / (2 n_x)``, and with ``S_bar = S_yz - 2 e_y cos(theta/2)``::

    depth at the crease node (default, depth = c_z + h):
        c_z = depth - h,   lam = depth / c_z
        w = cos(theta/2) (S_bar / lam - 2 c_z sin(theta/2))          linear in e_y
        z_corner = c_z + w tan(theta/2)
    depth at the fold node (depth = z_corner + h):
        z_corner = depth - h
        cos(theta) c_z^2 + (S_bar sin(theta/2) - z_corner + h cos(theta)) c_z - h z_corner = 0
        c_z = the one positive root,  lam = 1 + h/c_z,  w as above
    then, for both,
        (S_x - 2 e_x) cos g - (lam z_corner + c_z) sin g = lam z_corner
        gamma = arccos(lam z_corner / hypot(S_x - 2 e_x, lam z_corner + c_z))
                - arctan2(lam z_corner + c_z, S_x - 2 e_x)
        a = z_corner (1 + sin g) / cos g,   c = c_z / cos g,   b = hypot(w, z_corner)

At ``theta = 0`` both reduce to the flat closed form (GP inverse).  The y-chain
depends on ``e_y`` only and feeds ``z_corner`` and ``c_z`` into the x-chain.
(The code keeps the abbreviations P = S_x - 2 e_x, Q = lam z_corner, B = Q + c_z.)

Facet thicknesses.  ``TM.py`` extrudes the facets by ``h e_z``, so ``t = h n_z``.
Facets VI and VII of the neighbour quarter have the normals ``H^ur n_V`` and
``H^ur n_IV``::

    t_I = t_III = h,   t_II = h sin g,   t_IV = h w/b,   t_V = h sin g w/b
    t_VI  = h (sin g w cos(theta) - z_corner sin(theta)) / b
    t_VII = h (w cos(theta) + z_corner sin(theta)) / b

(signed, a negative value is a facet turned past the vertical, for which the
extrusion is no longer a solid).

``verify`` builds the rectangle with ``WaterbombModule.assemble_instructions``
and measures the circle, the turn per row, the length, the opening, the span,
the rise and the radial envelope on the package geometry.
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import assembly_finder as af    # flat finder: lattice, instruction list, package on sys.path

DEFAULT_H = af.DEFAULT_H
FACETS = af.FACETS
#: where the prescribed depth is measured: at the crease node V (c_z + h) or at the fold node U (z + h)
DEPTH_AT = ("crease", "fold")
#: side of the fold nodes relative to the cylinder axis, and the sign of theta it gives
FOLD_NODES = {"outside": -1.0, "inside": +1.0}
#: dihedral angles below this are the flat assembly (the flat rule leaves theta ~ 1e-16 in floating point)
FLAT_TOL = 1e-12


# ─── forward model ──────────────────────────────────────────────────────────

def fold_state(a, b, c, gamma, h=DEFAULT_H):
    """Folded-state quantities of ``kinematics.py`` with a free crease line ``c``.

    Returns ``dict(z_corner, w_corner, c_z, theta, lam, slide, t, t_min)``: the
    fold height ``z_corner`` of U, the fold width ``w_corner``, the crease height
    ``c_z = c cos g`` of V, the dihedral angle ``theta`` (the turn per row),
    the ray parameter ``lam = 1 + h / c_z`` of the placed nodes, the slide
    coefficient ``slide = lam - 1`` (``lambda_1`` of ``assembly.py``), the signed
    normal thicknesses ``t`` of the seven facets of the upper-right quarter
    (``t = h n_z`` of the TM extrusion) and the smallest of them, ``t_min``.
    """
    g = float(gamma)
    if not 0.0 < g < math.pi / 2:
        raise ValueError(f"gamma = {g} must lie in (0, pi/2)")
    sg, cg = math.sin(g), math.cos(g)
    z = a * (1.0 - sg) / cg
    rad = b * b * cg * cg - a * a * (1.0 - sg) ** 2
    if rad <= 0.0:
        raise ValueError(f"b = {b:.3f} must exceed z_corner = {z:.3f} (radicand of w)")
    w = math.sqrt(rad) / cg
    c_z = c * cg
    if c_z <= 0.0:
        raise ValueError(f"c = {c} must be positive")
    theta = 2.0 * math.atan2(z - c_z, w)
    st, ct = math.sin(theta), math.cos(theta)
    t = dict(I=h, II=h * sg, III=h, IV=h * w / b, V=h * sg * w / b,
             VI=h * (sg * w * ct - z * st) / b, VII=h * (w * ct + z * st) / b)
    return dict(z_corner=z, w_corner=w, c_z=c_z, theta=theta, lam=1.0 + h / c_z, slide=h / c_z,
                t=t, t_min=min(t.values()))


def spacing(a, b, c, gamma, e_x, e_y, h=DEFAULT_H):
    """Module spacing ``(S_x, S_yz, theta)``: the translation from a module centre to
    its quadrant-1 neighbour is ``(S_x, S_yz cos(theta/2), S_yz sin(theta/2))``."""
    f = fold_state(a, b, c, gamma, h)
    c_z, w, th = f["c_z"], f["w_corner"], f["theta"]
    lam = 1.0 + h / c_z
    S_x = a * lam + c_z * math.tan(gamma) + 2.0 * e_x
    S_yz = lam * w / math.cos(th / 2) + 2.0 * (c_z + h) * math.sin(th / 2) + 2.0 * e_y * math.cos(th / 2)
    return S_x, S_yz, th


def neighbour_translation(a, b, c, gamma, e_x, e_y, h=DEFAULT_H):
    """Translation ``b_1`` of the quadrant-1 map of ``assembly_instructions.py`` (closed form)."""
    S_x, S_yz, th = spacing(a, b, c, gamma, e_x, e_y, h)
    return np.array([S_x, S_yz * math.cos(th / 2), S_yz * math.sin(th / 2)])


def reference_radius(S_yz, theta):
    """Signed radius of the circle through the module centres, ``S_yz / (2 sin(theta/2))``.

    Positive when the cylinder axis lies on the side of the fold nodes (local +z
    of the module), ``inf`` for the flat assembly.
    """
    if theta == 0.0:
        return math.inf
    return S_yz / (2.0 * math.sin(theta / 2))


def vault_dimensions(a, b, c, gamma, e_x, e_y, h=DEFAULT_H, n_x=1, n_y=1):
    """Closed-form size of the ``n_x x n_y`` rectangle of units.

    Returns ``dict(L_x, radius, opening, span, rise, theta, S_x, S_yz,
    depth_crease, depth_fold)``.  ``radius`` is signed (see
    ``reference_radius``), ``opening = 2 n_y |theta|`` is the angle between the
    two radial end planes, ``span`` and ``rise`` are the chord and the height of
    the reference circle between the centres of the two end rows.  The two
    depths are ``c_z + h``, measured on the radial symmetry plane of a module, and
    ``z_corner + h``, measured at the fold node, which coincide when flat.
    ``envelope`` is the radial distance from the reference circle to the farthest
    point on the side of the fold nodes: the upper crease node V at
    ``sqrt((|r| + c_z + h)^2 + e_y^2) - |r|`` when the fold nodes are outside, the
    upper fold line H-U at ``|r| - sqrt((w + e_y)^2 + (|r| - z_corner - h)^2)``
    when they are inside, ``z_corner + h`` when flat.
    """
    f = fold_state(a, b, c, gamma, h)
    S_x, S_yz, th = spacing(a, b, c, gamma, e_x, e_y, h)
    if abs(th) < FLAT_TOL:                          # the flat rule evaluated in floating point
        th = 0.0
    r = reference_radius(S_yz, th)
    half = abs(th) / 2
    if half == 0.0:
        span, rise, envelope = 2.0 * n_y * S_yz, 0.0, f["z_corner"] + h
    else:
        span = S_yz * math.sin(n_y * abs(th)) / math.sin(half)
        rise = S_yz * math.sin(n_y * half) ** 2 / math.sin(half)
        R = abs(r)
        if th < 0.0:                                # hypot(R + d, e_y) - R without cancellation
            d = f["c_z"] + h
            envelope = (2.0 * R * d + d * d + e_y * e_y) / (math.hypot(R + d, e_y) + R)
        else:                                       # R - hypot(w + e_y, R - d) without cancellation
            d, q = f["z_corner"] + h, f["w_corner"] + e_y
            envelope = (2.0 * R * d - d * d - q * q) / (R + math.hypot(q, R - d))
    return dict(L_x=2.0 * n_x * S_x, radius=r, opening=2.0 * n_y * abs(th),
                span=span, rise=rise, theta=th, S_x=S_x, S_yz=S_yz,
                depth_crease=f["c_z"] + h, depth_fold=f["z_corner"] + h, envelope=envelope)


# ─── inverse: the vault targets ─────────────────────────────────────────────

def vault_from_span_rise(span, rise):
    """Radius and opening angle of the circular arc with the given chord and height.

    ``tan(phi / 4) = 2 rise / span`` and ``r = (span^2 + 4 rise^2) / (8 rise)``;
    ``rise = 0`` returns ``(inf, 0)``, the flat assembly.
    """
    span, rise = float(span), float(rise)
    if span <= 0.0 or rise < 0.0:
        raise ValueError(f"span = {span} must be positive and rise = {rise} non-negative")
    if rise == 0.0:
        return math.inf, 0.0
    return (span * span + 4.0 * rise * rise) / (8.0 * rise), 4.0 * math.atan(2.0 * rise / span)


def row_chord(n_y, *, span=None, rise=None, radius=None, opening=None):
    """Turn per row ``|theta| = opening / (2 n_y)`` and the chord ``S_yz`` between row centres.

    Either ``span`` and ``rise`` or ``radius`` and ``opening`` are given.  From the
    span the chord is ``span sin(phi/(4 n_y)) / sin(phi/2)``, which tends to
    ``span / (2 n_y)`` for the flat assembly.
    """
    if span is not None:
        if radius is not None or opening is not None:
            raise ValueError("give either span and rise or radius and opening")
        _, phi = vault_from_span_rise(span, 0.0 if rise is None else rise)
        if phi == 0.0:
            return 0.0, float(span) / (2.0 * n_y)
        return phi / (2.0 * n_y), float(span) * math.sin(phi / (4.0 * n_y)) / math.sin(phi / 2.0)
    if radius is None or opening is None:
        raise ValueError("give either span and rise or radius and opening")
    if opening == 0.0:
        raise ValueError("a flat assembly has no radius, give span and rise = 0")
    return float(opening) / (2.0 * n_y), 2.0 * abs(float(radius)) * math.sin(float(opening) / (4.0 * n_y))


def y_chain(S_yz, theta, depth, h=DEFAULT_H, e_y=0.0, depth_at="crease"):
    """Crease height ``c_z``, fold height ``z_corner`` and fold width ``w`` of the vault.

    ``depth_at="crease"`` reads the depth as ``c_z + h`` and the chain is linear,
    ``depth_at="fold"`` reads it as ``z_corner + h`` and ``c_z`` is the one positive
    root of a quadratic (see the module docstring).  Raises ``ValueError`` with
    the violated existence condition (``w > 0``, ``z_corner > 0``).
    """
    if depth_at not in DEPTH_AT:
        raise ValueError(f"depth_at must be one of {DEPTH_AT}")
    if depth <= h:
        raise ValueError(f"depth = {depth} must exceed the thickening parameter h = {h}")
    C2, S2 = math.cos(theta / 2), math.sin(theta / 2)
    D = S_yz - 2.0 * e_y * C2
    if depth_at == "crease":
        c_z = depth - h
        w = C2 * c_z * (D / (c_z + h) - 2.0 * S2)
        z = c_z + w * math.tan(theta / 2)
    else:
        z = depth - h
        ct = math.cos(theta)
        if ct <= 0.0:
            raise ValueError(f"|theta| = {abs(theta):.3f} must stay below pi/2 per row")
        p = D * S2 - z + h * ct
        disc = math.sqrt(p * p + 4.0 * ct * h * z)
        c_z = 2.0 * h * z / (p + disc) if p > 0.0 else (disc - p) / (2.0 * ct)   # cancellation-free root
        w = C2 * c_z * (D / (c_z + h) - 2.0 * S2)
    if w <= 0.0:
        raise ValueError(f"no fold width left: e_y = {e_y:.2f} reaches the bound "
                         f"{e_y_supremum(S_yz, theta, depth):.2f} where w = 0")
    if z <= 0.0:
        raise ValueError(f"the fold height z = {z:.2f} is not positive: e_y = {e_y:.2f} is below "
                         f"the bound {e_y_infimum(S_yz, theta, depth, h):.2f}")
    return c_z, z, w


def e_y_supremum(S_yz, theta, depth):
    """Largest y-offset, at which the fold width vanishes (both depth conventions).

    ``w = 0`` makes the ridge a point, ``z_corner = c_z``, and ``D = 2 sin(theta/2) depth``,
    so ``e_y < (S_yz - 2 depth sin(theta/2)) / (2 cos(theta/2))``; ``S_yz / 2`` when flat.
    """
    return (S_yz - 2.0 * depth * math.sin(theta / 2)) / (2.0 * math.cos(theta / 2))


def e_y_infimum(S_yz, theta, depth, h=DEFAULT_H, depth_at="crease"):
    """Smallest y-offset at which the fold height stays positive.

    With the depth at the crease node, ``z_corner = c_z (cos theta + sin(theta/2) D / depth)``,
    which can only vanish when the fold nodes are outside (``theta < 0``), and then
    ``e_y > (S_yz - depth cos(theta) / |sin(theta/2)|) / (2 cos(theta/2))``.  With the
    depth at the fold node ``z_corner`` is the target itself, so there is no such bound.
    Returns ``-inf`` when the bound does not apply.
    """
    if depth_at == "fold" or theta >= 0.0:
        return -math.inf
    return (S_yz - depth * math.cos(theta) / abs(math.sin(theta / 2))) / (2.0 * math.cos(theta / 2))


def gamma_from_x(S_x, e_x, c_z, z_corner, h=DEFAULT_H):
    """Fold angle from the length row, ``P cos g - B sin g = Q`` (closed form).

    ``P = S_x - 2 e_x``, ``Q = z_corner (1 + h/c_z)``, ``B = Q + c_z``; the root lies in
    ``(0, pi/2)`` exactly when ``P > Q``, i.e. ``e_x < e_x_supremum``.
    """
    Q = z_corner * (1.0 + h / c_z)
    B = Q + c_z
    P = S_x - 2.0 * e_x
    if P <= Q:
        raise ValueError(f"no fold angle gives e_x = {e_x:.2f}: the length row reaches at most "
                         f"e_x = {(S_x - Q) / 2:.2f} (gamma -> 0)")
    return math.acos(Q / math.hypot(P, B)) - math.atan2(B, P)


def e_x_supremum(S_x, c_z, z_corner, h=DEFAULT_H):
    """Largest x-offset of the length row, ``(S_x - z_corner (1 + h/c_z)) / 2`` (gamma -> 0)."""
    return 0.5 * (S_x - z_corner * (1.0 + h / c_z))


def e_x_of_gamma(S_x, gamma, c_z, z_corner, h=DEFAULT_H):
    """Inverse of ``gamma_from_x``: ``e_x = (S_x - (Q + (Q + c_z) sin g) / cos g) / 2``."""
    Q = z_corner * (1.0 + h / c_z)
    return 0.5 * (S_x - (Q + (Q + c_z) * math.sin(gamma)) / math.cos(gamma))


@dataclass
class VaultDesign:
    """One module of a cylindrical assembly, with everything derived from it."""
    a: float
    b: float
    c: float
    gamma: float
    e_x: float
    e_y: float
    h: float = DEFAULT_H
    n_x: int = 1
    n_y: int = 1
    method: str = ""

    @property
    def fold(self):
        return fold_state(self.a, self.b, self.c, self.gamma, self.h)

    @property
    def theta(self):
        return self.fold["theta"]

    @property
    def c_z(self):
        return self.fold["c_z"]

    @property
    def z_corner(self):
        return self.fold["z_corner"]

    @property
    def w_corner(self):
        return self.fold["w_corner"]

    @property
    def t(self):
        return self.fold["t"]

    @property
    def t_min(self):
        return self.fold["t_min"]

    @property
    def c_flat(self):
        return float(af.c_flat(self.a, self.gamma))

    @property
    def dimensions(self):
        return vault_dimensions(self.a, self.b, self.c, self.gamma, self.e_x, self.e_y,
                                self.h, self.n_x, self.n_y)

    def kwargs(self):
        """Constructor arguments of WaterbombModule."""
        return dict(a=self.a, b=self.b, c=self.c, e_x=self.e_x, e_y=self.e_y, gamma=self.gamma, h=self.h)

    def module(self, **extra):
        from waterbomb import WaterbombModule
        return WaterbombModule(**self.kwargs(), **extra)

    def as_row(self):
        f, v = self.fold, self.dimensions
        return dict(**asdict(self), c_z=f["c_z"], z_corner=f["z_corner"],
                    w_corner=f["w_corner"], c_flat=self.c_flat, **v,
                    **{f"t_{n}": x for n, x in f["t"].items()}, t_min=f["t_min"])

    def __str__(self):
        v = self.dimensions
        return (f"VaultDesign[{self.method}] a={self.a:.2f} b={self.b:.2f} c={self.c:.2f} "
                f"(flat {self.c_flat:.2f}) gamma={self.gamma:.4f} e_x={self.e_x:.2f} e_y={self.e_y:.2f} "
                f"h={self.h:g} | theta={self.theta:+.4f} t_min={self.t_min:.2f} | {self.n_x}x{self.n_y} units "
                f"-> L_x={v['L_x']:.2f} r={v['radius']:.1f} opening={v['opening']:.4f} "
                f"span={v['span']:.2f} rise={v['rise']:.2f}")


def solve_vault(L_x, depth, h=DEFAULT_H, n_x=1, n_y=1, e_x=0.0, e_y=0.0, *, span=None, rise=None,
                radius=None, opening=None, fold_nodes="outside", depth_at="crease"):
    """Exact module of the vault, in closed form.

    The vault is ``L_x`` long, has the given ``depth`` and either ``span`` and
    ``rise`` or ``radius`` and ``opening`` (of the reference circle through the
    module centres); ``fold_nodes`` is ``"outside"`` (the fold nodes on the
    convex side, ``theta < 0``) or ``"inside"`` (``theta > 0``), ``depth_at`` is
    ``"crease"`` (depth ``c_z + h``) or ``"fold"`` (depth ``z_corner + h``).
    Returns a ``VaultDesign`` that reproduces the targets exactly; raises
    ``ValueError`` naming the existence condition a target violates.
    """
    if fold_nodes not in FOLD_NODES:
        raise ValueError(f"fold_nodes must be one of {tuple(FOLD_NODES)}")
    turn, S_yz = row_chord(n_y, span=span, rise=rise, radius=radius, opening=opening)
    theta = FOLD_NODES[fold_nodes] * turn
    S_x = float(L_x) / (2.0 * n_x)
    c_z, z, w = y_chain(S_yz, theta, float(depth), h, float(e_y), depth_at)
    g = gamma_from_x(S_x, float(e_x), c_z, z, h)
    sg, cg = math.sin(g), math.cos(g)
    return VaultDesign(a=z * (1.0 + sg) / cg, b=math.hypot(w, z), c=c_z / cg, gamma=g,
                       e_x=float(e_x), e_y=float(e_y), h=float(h), n_x=int(n_x), n_y=int(n_y),
                       method=f"closed form, depth at the {depth_at} node, fold nodes {fold_nodes}")


# ─── bounds ─────────────────────────────────────────────────────────────────

def existence_bounds(L_x, depth, h=DEFAULT_H, n_x=1, n_y=1, e_y=0.0, *, span=None, rise=None,
                     radius=None, opening=None, fold_nodes="outside", depth_at="crease"):
    """Closed-form existence interval of each offset.

    ``e_y`` lies in ``[max(0, e_y_inf), e_y_sup)`` (the fold width and the fold
    height positive); at the given ``e_y`` the x-offset lies in ``[0, e_x_sup)``
    (the fold angle positive).  Returns a dict with the four ends.
    """
    turn, S_yz = row_chord(n_y, span=span, rise=rise, radius=radius, opening=opening)
    theta = FOLD_NODES[fold_nodes] * turn
    S_x = float(L_x) / (2.0 * n_x)
    out = dict(theta=theta, S_x=S_x, S_yz=S_yz,
               e_y_lo=max(0.0, e_y_infimum(S_yz, theta, depth, h, depth_at)),
               e_y_hi=e_y_supremum(S_yz, theta, depth), e_x_lo=0.0, e_x_hi=math.nan)
    try:
        c_z, z, _ = y_chain(S_yz, theta, depth, h, e_y, depth_at)
        out["e_x_hi"] = e_x_supremum(S_x, c_z, z, h)
    except ValueError:
        pass
    return out


def gamma_for_t_cast(t_cast, w_corner, z_corner, theta, h=DEFAULT_H):
    """Smallest fold angle that keeps facets V and VI at least ``t_cast`` thick.

    ``t_V >= t_cast`` is ``sin g >= t_cast b / (h w)`` and ``t_VI >= t_cast`` is
    ``sin g >= (t_cast b / h + z sin theta) / (w cos theta)``; both are arcsine
    bounds at the fold width of the y-chain.  Facet VII does not depend on the
    fold angle (see ``t_VII_ok``).  Raises when no fold angle meets them.
    """
    b = math.hypot(w_corner, z_corner)
    s = max(t_cast * b / (h * w_corner),
            (t_cast * b / h + z_corner * math.sin(theta)) / (w_corner * math.cos(theta)))
    if s >= 1.0:
        raise ValueError(f"t_cast = {t_cast:g} needs sin(gamma) >= {s:.3f}: open the fold width instead")
    return math.asin(max(s, 0.0))


def family(L_x, depth, h=DEFAULT_H, n_x=1, n_y=1, e_x=(), e_y=(), t_cast=None, **vault):
    """Evaluate the family on a grid of offsets; one row per member (pandas DataFrame).

    Every member is the closed form of ``solve_vault``; ``exists`` is False where
    an existence condition fails (``reason``), ``castable`` compares the thinnest
    facet with ``t_cast``.
    """
    import pandas as pd
    rows = []
    for ey in np.atleast_1d(e_y):
        for ex in np.atleast_1d(e_x):
            try:
                d = solve_vault(L_x, depth, h, n_x, n_y, float(ex), float(ey), **vault)
                r = d.as_row()
                r.update(exists=True, reason="",
                         castable=(t_cast is None) or bool(d.t_min >= t_cast - 1e-9))
            except ValueError as err:
                r = dict(e_x=float(ex), e_y=float(ey), exists=False, castable=False, reason=str(err))
            rows.append(r)
    return pd.DataFrame(rows)


# ─── the assembly built by the package ──────────────────────────────────────

def assemble(design, kind="TM", tol=1e-6):
    """Build the ``n_x x n_y`` rectangle of units with the package.

    Returns ``(module, assembled, instructions, pieces)``, the pieces of
    ``assembly_finder.rectangle_instructions`` in module-index order.
    """
    wb = design.module()
    instructions, pieces = af.rectangle_instructions(design.n_x, design.n_y)
    return wb, wb.assemble_instructions(kind, instructions, tol), instructions, pieces


def angle_about_axis(P, radius):
    """Angle of the points ``P`` about the cylinder axis, measured from module 0.

    The axis runs parallel to x through ``(y, z) = (0, radius)`` of the frame of
    module 0, whose centre sits at angle 0; a row ``j`` sits at ``(j - 1) theta``.
    """
    P = np.atleast_2d(P)
    s = math.copysign(1.0, radius)
    return np.arctan2(s * P[:, 1], -s * (P[:, 2] - radius))


def vault_frame(design):
    """Rigid map ``(A, b)`` from the frame of module 0 to the vault frame.

    In the vault frame the axis is the x axis, the crown row stands on top
    (``+z``), the reference circle has radius ``|r|`` and the vault spans
    ``0 <= x <= L_x``.  Flat designs keep their orientation and are only shifted.
    """
    v = design.dimensions
    r, th, S_x = v["radius"], v["theta"], v["S_x"]
    if not math.isfinite(r):                        # flat: crown row j = n_y moved onto y = 0
        return np.eye(3), np.array([S_x, -(design.n_y - 1) * v["S_yz"], 0.0])
    psi = (design.n_y - 1) * th                     # crown row j = n_y
    ct, st = math.cos(psi), math.sin(psi)
    R = np.array([[1, 0, 0], [0, ct, -st], [0, st, ct]])
    crown = R @ np.array([0.0, 0.0, -r])            # from the axis to the crown centre
    alpha = math.atan2(crown[1], crown[2])
    ca, sa = math.cos(alpha), math.sin(alpha)
    A = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
    b = A @ np.array([0.0, 0.0, -r]) + np.array([S_x, 0.0, 0.0])
    return A, b


def verify(design, kind="TM", tol=1e-6):
    """Measure the package assembly and compare it with the closed forms.

    Checks the dihedral angle and the neighbour translation of the package,
    that every module centre lies on the reference circle and every row turns
    by ``theta``, that the centres sit on the x lattice ``S_x``, that the
    nodes fill exactly ``L_x`` and the opening between the end planes, and
    measures the span and the rise on the end and crown centres.  Returns a
    dict of the measured values, the deviations and ``ok`` (all below ``tol``)
    together with the radial envelope of the nodes about the reference circle.
    """
    wb, asm, instructions, pieces = assemble(design, kind, tol)
    v = design.dimensions
    r, th, S_x, S_yz = v["radius"], v["theta"], v["S_x"], v["S_yz"]
    dev = {}
    dev["theta"] = wb.theta - th
    b1 = wb._quadrant_transforms()[1][1]
    dev["translation"] = float(np.abs(b1 - neighbour_translation(**design.kwargs())).max())
    C = np.array([m["transform"][1] for m in asm])
    j = np.array([p["j"] for p in pieces])
    i = np.array([p["i"] for p in pieces])
    dev["lattice_x"] = float(np.abs(C[:, 0] - (i - 1) * S_x).max())
    X = np.vstack([m["X"] for m in asm])
    out = dict(pieces=len(asm), instructions=instructions)
    dev["length"] = float(np.ptp(X[:, 0]) - v["L_x"])
    if math.isfinite(r):
        R_c = np.hypot(C[:, 1], C[:, 2] - r)
        dev["circle"] = float(np.abs(R_c - abs(r)).max())
        dev["row_turn"] = float(np.abs(angle_about_axis(C, r) - (j - 1) * th).max())
        psi = angle_about_axis(X, r)
        dev["opening"] = float(np.ptp(psi) - v["opening"])
        R = np.hypot(X[:, 1], X[:, 2] - r)
        out["envelope"] = (float(R.min() - abs(r)), float(R.max() - abs(r)))
        fold_side = out["envelope"][1] if th < 0.0 else -out["envelope"][0]
    else:
        dev["circle"] = dev["row_turn"] = dev["opening"] = 0.0
        out["envelope"] = (float(X[:, 2].min()), float(X[:, 2].max()))
        fold_side = float(np.ptp(X[:, 2]))
    if kind == "TM":                                # the slit tabs of TMSE/TMSEB stand proud by h
        dev["envelope"] = fold_side - v["envelope"]
    ends = [C[j == 0][0, 1:], C[j == 2 * design.n_y][0, 1:]]
    crown = C[j == design.n_y][0, 1:]
    chord = ends[1] - ends[0]
    span = float(np.linalg.norm(chord))
    u = chord / span
    rise = float(abs((crown - ends[0])[0] * u[1] - (crown - ends[0])[1] * u[0]))
    dev["span"] = span - v["span"]
    dev["rise"] = rise - v["rise"]
    out.update(measured=dict(length=float(np.ptp(X[:, 0])), span=span, rise=rise), deviation=dev,
               max_abs_dev=max(abs(x) for x in dev.values()))
    out["ok"] = out["max_abs_dev"] < tol * max(1.0, abs(v["span"]))
    return out


def facet_thickness_from_package(design):
    """``{"I": h |n_z|, ...}`` from the unit normals of the seven faces of the package's
    zero-thickness quarter (Newell normals), to check the closed forms of ``fold_state``."""
    wb = design.module()
    wb.zero_thickness_module()
    X = wb.X_ur_ZTM
    out = {}
    for name, f in zip(FACETS, wb.I_ur_SURFACES_ZTM):
        P = X[f]
        n = sum(np.cross(P[q], P[(q + 1) % len(P)]) for q in range(len(P)))
        norm = np.linalg.norm(n)
        out[name] = float(design.h * abs(n[2]) / norm) if norm > 1e-12 else math.nan
    return out


# ─── command line ───────────────────────────────────────────────────────────

def _cli(argv=None):
    import argparse
    p = argparse.ArgumentParser(description="Closed-form module of a cylindrical waterbomb assembly.")
    p.add_argument("L_x", type=float)
    p.add_argument("span", type=float)
    p.add_argument("rise", type=float)
    p.add_argument("depth", type=float)
    p.add_argument("--h", type=float, default=DEFAULT_H)
    p.add_argument("--nx", type=int, default=2)
    p.add_argument("--ny", type=int, default=3)
    p.add_argument("--ex", type=float, default=40.0)
    p.add_argument("--ey", type=float, default=20.0)
    p.add_argument("--fold-nodes", choices=tuple(FOLD_NODES), default="outside")
    p.add_argument("--depth-at", choices=DEPTH_AT, default="crease")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args(argv)
    d = solve_vault(a.L_x, a.depth, a.h, a.nx, a.ny, a.ex, a.ey, span=a.span, rise=a.rise,
                    fold_nodes=a.fold_nodes, depth_at=a.depth_at)
    print(d)
    print("WaterbombModule(" + ", ".join(f"{k}={v:.6g}" for k, v in d.kwargs().items()) + ")")
    if a.verify:
        r = verify(d)
        print("verify:", "ok" if r["ok"] else "FAILED", {k: f"{v:.2e}" for k, v in r["deviation"].items()})


if __name__ == "__main__":
    _cli()
