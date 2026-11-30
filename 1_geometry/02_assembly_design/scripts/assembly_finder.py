"""
Assembly finder: module parameters of a flat waterbomb assembly from its global size.

Problem
-------
Given the global dimensions ``L = (L_x, L_y, L_z)`` of a rectangular, flat
assembly of symmetric waterbomb modules (full modules ``E`` inside, half
modules ``V_*``/``H_*`` on the edges, quarter modules ``Q_*`` at the corners),
find the module parameters

    a, b, gamma, e_x, e_y        (c follows from the flat rule, h is the thickness)

and the number of periodic units ``(n_x, n_y)`` such that the assembly built by
``WaterbombModule.assemble_instructions`` measures exactly ``L``.

Everything geometric comes from the ``waterbomb`` package in
``PhD/01_Symmetric_Waterbomb``.  The closed forms below are read off its
source files and are checked against the package by ``verify`` and by the
tests.

Forward model, read off the package
-----------------------------------
``kinematics.py``::

    z_corner = a (1 - sin g) / cos g
    w = sqrt(b^2 cos^2 g - a^2 (1 - sin g)^2) / cos g          (b^2 = w^2 + z_corner^2)
    theta = 2 arctan( (z_corner - c cos g) / w )   (the ridge V-U rises by half of it)

Flat rule.  ``theta = 0`` needs the arccos argument to be -1, i.e.
``z_corner = c cos g``, hence ``c = a (1 - sin g) / cos^2 g``.  The ridge node V
and the fold nodes H, U then share the height ``z_corner``, the module top is a
plane, and the neighbour transform of ``assembly_instructions.py`` carries no
rotation about x (``A_1 = R_x S_z = S_z``, a half turn about z).

``assembly.py``.  With ``theta = 0`` the least-squares coupling reduces to
``lambda_1 = lambda_2 = h / z_corner`` and
``s_h_ij = (a (1 + h/z_corner) + c sin g,  w (1 + h/z_corner),  0)``.

``assembly_instructions.py``.  ``b_1 = s_h_ij + 2 e`` gives the diagonal
neighbour pitch::

    P_x = a (1 + h/z_corner) + c sin g + 2 e_x
    P_y = w (1 + h/z_corner) + 2 e_y

Lattice.  Module centres sit at ``(i P_x, j P_y)`` with ``i + j`` even, every
odd-``i`` module turned by 180 degrees about z.  A rectangle of ``n_x x n_y``
periodic units (one E plus its four quarter neighbours) filled with full
modules inside, halves on the edges and quarters at the corners spans::

    L_x = 2 n_x P_x,     L_y = 2 n_y P_y,     L_z = z_corner + h

(``TM`` envelope; the slit tabs of ``TMSE`` protrude ``h`` above and below),
valid for ``e_x, e_y >= 0``: the offsets open the central zone, and a negative one
lets the boundary pieces protrude by its magnitude.

Facet thicknesses (``ZTM.py``, ``TM.py``).  ``TM.py`` makes the thick module
by the vertical extrusion ``X + (0, 0, h)`` of the zero-thickness facets, so a
facet with unit normal ``n`` has the thickness ``t = h |n_z|`` measured in its
normal direction: ``h`` for a horizontal facet, less for an inclined one.
For the seven facets of the upper-right quarter, numbered I to VII in the
order of ``I_ur_SURFACES_ZTM`` (under the flat rule ``a - c sin g = c``)::

    t_I   = h                O-C_mr-C_ur-C_mu     central panel (z = 0)
    t_II  = h sin g          C_mr-V_mr-V_ur-C_ur  strip rising from C to the ridge node V
    t_III = h                V_mr-M_mr-M_ur-V_ur  ridge strip (z = z_corner)
    t_IV  = h w / b          C_mu-C_ur-U-H        fold facet from C up to the line H-U
    t_V   = h sin g  w / b   C_ur-V-U             facet between the crease C-U and the ridge V-U
    t_VI  = h sin g  w / b   V-W-U                facet from the ridge V-U down to W (carries the slit)
    t_VII = h w / b          V-M-Q-W              outer facet from the ridge V-M down to W-Q

The geometry paper names two facet *types* rather than seven facets, and its
two thicknesses are the two distinct values above::

    paper t_I  = h w / b        = t_IV = t_VII   (trapezoidal facet)
    paper t_II = h sin g  w / b = t_V  = t_VI    (triangular facet, the thinnest)

The numbering here is finer, not different: it follows ``I_ur_SURFACES_ZTM``.

``t_V = t_VI`` is the smallest: the two facets meeting at the ridge that
carries the slit become vertical walls for ``g -> 0`` and their thickness
vanishes.  The thicknesses are reported for every member (``Design.t``) and
left to the designer's judgement; they are not a limit of the finder.

Inverse problem
---------------
Once ``gamma``, ``e_y``, ``h``, ``n_x``, ``n_y`` are fixed the three equations
are triangular::

    L_z -> a      z_corner = L_z - h,   a = z_corner (1 + sin g) / cos g,   c = z_corner / cos g
    L_x -> e_x    e_x = ( L_x / (2 n_x) - (L_z + (L_z + z_corner) sin g) / cos g ) / 2
    L_y -> b      w = ( L_y / (2 n_y) - 2 e_y ) z_corner / L_z,   b = sqrt(w^2 + z_corner^2)

so the solutions form a two-parameter family in ``(gamma, e_y)`` in which
``z_corner`` is a constant of the target: ``a``, ``c``, ``e_x`` and the module
width depend on ``gamma`` alone, ``w``, ``b`` and the module depth on
``e_y`` alone, and only the facet thicknesses ``t_V, t_VI`` on both.  Every quantity
is monotone in its arguments, so every limit is a bound on ``gamma`` or on
``e_y`` with a closed form: the admissible set is an interval in ``gamma``
(``admissible_gamma_interval``) times an interval in ``e_y``
(``admissible_ey_interval``), and a count ``(n_x, n_y)`` is admissible when
both are non-empty.  ``solve_closed_form`` evaluates one member,
``solve_fixed_offsets`` inverts ``e_x(gamma)`` in closed form,
``solve_least_squares`` picks a member under bounds and a preference,
``solution_family`` maps the family on a grid, ``enumerate_module_counts``
and ``suggest_counts`` scan ``(n_x, n_y)`` and list the admissible counts
with their intervals, fewest pieces first.  Nothing is scored: a member is
admissible or it is not.
"""
from __future__ import annotations

import math
import sys
from collections import deque
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PACKAGE_DIR = HERE.parent                        # 01_Symmetric_Waterbomb, which holds scripts/
if PACKAGE_DIR.exists() and str(PACKAGE_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGE_DIR))

#: fold angles the package pipeline handles (TMS and later stages break near
#: the flat state gamma = pi/2 and below about 0.5)
#: The fold angle is bounded only by its own geometry: at gamma = 0 the fold
#: closes and at gamma = pi/2 the sheet is flat and the panel half-length runs
#: away.  Everything strictly between builds and measures exactly, checked over
#: the whole range on all four package kinds, so the margins here are numerical
#: guards against the two degeneracies and NOT a property of the construction.
#: Pass ``gamma_bounds`` explicitly to impose a narrower range of your own.
GAMMA_BOUNDS = (1e-3, math.pi / 2 - 1e-3)
DEFAULT_H = 15.0
PARAM_NAMES = ("a", "b", "gamma", "e_x", "e_y")
#: names of the limits accepted by Design.violations and the interval functions
LIMIT_NAMES = ("e_min", "gamma_bounds", "a_max", "b_max", "box_max", "t_min")
#: facet numbers of the UR quarter, in the order of ZTM.I_ur_SURFACES_ZTM
FACETS = ("I", "II", "III", "IV", "V", "VI", "VII")

#: quadrant id of a world direction (sign_x, sign_y), as assembly_instructions uses it
QUADRANT_OF = {(1, 1): 1, (-1, 1): 2, (-1, -1): 3, (1, -1): 4}
#: catalogue type seen after a half turn about z (rotated lattice sites)
_TURN = {"Q_ur": "Q_ll", "Q_ll": "Q_ur", "Q_ul": "Q_lr", "Q_lr": "Q_ul",
         "V_r": "V_l", "V_l": "V_r", "H_u": "H_l", "H_l": "H_u", "E": "E"}
#: module-equivalents per catalogue type
_WEIGHT = {"E": 1.0, "V_r": 0.5, "V_l": 0.5, "H_u": 0.5, "H_l": 0.5,
           "Q_ur": 0.25, "Q_ul": 0.25, "Q_ll": 0.25, "Q_lr": 0.25}


# ─── forward model ──────────────────────────────────────────────────────────

def c_flat(a, gamma):
    """Flat rule c = a (1 - sin g) / cos^2 g (theta = 0 in kinematics.py)."""
    a = np.asarray(a, dtype=float)
    g = np.asarray(gamma, dtype=float)
    return a * (1.0 - np.sin(g)) / np.cos(g) ** 2


def fold_state(a, b, gamma, h=DEFAULT_H):
    """Folded-state quantities of kinematics.py under the flat rule.

    Returns ``dict(z_corner, w, c, lam, t, t_min)`` with ``lam = h / z_corner`` the
    coupling coefficient of assembly.py, ``t`` the normal thickness of the
    seven facets of the UR quarter (``{"I": ..., "VII": ...}``, TM module,
    ``t = h |n_z|``) and ``t_min = t_V = t_VI`` the thinnest (a reported
    value, not a limit).  Raises
    ``ValueError`` when ``b <= z_corner`` (the radicand of ``w`` is not
    positive: the crease b is shorter than the fold height it has to span).
    """
    g = float(gamma)
    sg, cg = math.sin(g), math.cos(g)
    if not 0.0 < g < math.pi / 2:
        raise ValueError(f"gamma = {g} must lie in (0, pi/2)")
    z_corner = a * (1.0 - sg) / cg
    rad = b * b * cg * cg - a * a * (1.0 - sg) ** 2
    if rad <= 0.0:
        raise ValueError(f"b = {b:.3f} must exceed z_corner = {z_corner:.3f} (radicand of w)")
    w_corner = math.sqrt(rad) / cg
    c = float(c_flat(a, g))
    lam = h / z_corner
    r = w_corner / math.hypot(w_corner, z_corner)                               # w / b = |n_z| of the facets inclined along y
    t = dict(I=h, II=h * sg, III=h, IV=h * r, V=h * sg * r, VI=h * sg * r, VII=h * r)
    return dict(z_corner=z_corner, w_corner=w_corner, c=c, lam=lam, t=t, t_min=h * sg * r)


def corner_nodes(a, b, gamma, e_x, e_y, h=DEFAULT_H):
    """The paper's folded corner coordinates ``(x_corner, y_corner, z_corner)``.

    The fold node U of the upper-right quarter, measured from the cell origin,
    so these carry the offsets that open the central zone::

        x_corner = a + e_x,   y_corner = w + e_y,   z_corner = a (1 - sin g) / cos g

    ``w`` is the fold width, measured from the corner node C rather than from
    the origin, so it carries no offset and it is ``w``, not ``y_corner``, that
    closes the crease identity ``b^2 = w^2 + z_corner^2``.
    """
    f = fold_state(a, b, gamma, h)
    return (a + float(e_x), f["w_corner"] + float(e_y), f["z_corner"])


def facet_thickness(a, b, gamma, h=DEFAULT_H):
    """Normal thickness of the seven facets of the UR quarter, ``{"I": t_I, ...}``.

    The TM module is the vertical extrusion of the facets by ``h``, so a
    facet with unit normal ``n`` is ``t = h |n_z|`` thick in its normal
    direction: ``t_I = t_III = h``, ``t_II = h sin g``,
    ``t_IV = t_VII = h w/b``, ``t_V = t_VI = h sin g w/b``.
    """
    return fold_state(a, b, gamma, h)["t"]


def pitch(a, b, gamma, e_x, e_y, h=DEFAULT_H):
    """Diagonal neighbour pitch (P_x, P_y) = b_1[:2] of the quadrant-1 transform."""
    f = fold_state(a, b, gamma, h)
    P_x = a * (1.0 + f["lam"]) + f["c"] * math.sin(gamma) + 2.0 * e_x
    P_y = f["w_corner"] * (1.0 + f["lam"]) + 2.0 * e_y
    return P_x, P_y


def gamma_for_t_min(t_min, w_corner, z_corner, h=DEFAULT_H):
    """Smallest fold angle that keeps the ridge facets at least ``t_min`` thick.

    The thinnest facets are the two at the ridge,
    ``t_V = t_VI = h sin(gamma) w / b`` with ``b = hypot(w, z_corner)``, so the
    condition ``t_V >= t_min`` reads ``sin(gamma) >= t_min b / (h w)`` and
    inverts in one arcsine.  Returns ``None`` when the condition is vacuous
    and raises when no fold angle can meet it at this ``w``, which happens
    once the right-hand side passes one: the y-chain alone has already made
    the ridge facets too thin and only a smaller y-offset can help.
    """
    if t_min is None or t_min <= 0.0:
        return None
    if w_corner <= 0.0:
        raise ValueError("t_min cannot be met: the fold width has vanished")
    S = t_min * math.hypot(w_corner, z_corner) / (h * w_corner)
    if S > 1.0:
        raise ValueError(f"t_min = {t_min:g} needs sin(gamma) >= {S:.3f} > 1 "
                         f"at w = {w_corner:.1f}: close the y-offset instead")
    return math.asin(S)


def w_corner_for_t_min(t_min, gamma, z_corner, h=DEFAULT_H):
    """Smallest fold width that keeps the ridge facets at least ``t_min`` thick.

    The mirror of ``gamma_for_t_min`` on the other chain: with the fold angle
    fixed, ``t_V >= t_min`` is ``w / hypot(w, z_corner) >= T`` with
    ``T = t_min / (h sin gamma)``, and squaring gives
    ``w >= T z_corner / sqrt(1 - T^2)``.
    """
    if t_min is None or t_min <= 0.0:
        return None
    T = t_min / (h * math.sin(gamma))
    if T >= 1.0:
        raise ValueError(f"t_min = {t_min:g} cannot be met at gamma = {gamma:.3f}: "
                         f"open the fold instead")
    return T * z_corner / math.sqrt(1.0 - T * T)


def module_box(a, b, gamma, e_x, e_y, h=DEFAULT_H, kind="TM"):
    """Envelope of one full module E: (width, depth, height), in closed form.

    ``TM`` is the plate envelope, set by the ZTM nodes M_mr in x, U/H in y and
    the top plane in z, and ``TMS`` shares it because the slit only removes
    material.  ``TMSE`` adds the slit extensions, which reach into
    the neighbour's slit and therefore end exactly one pitch away, so the
    module spans the whole unit in x; in y the extension starts from a node
    that already carries ``e_y``, so one offset is taken back; in z the
    extensions stand one plate proud above and below.
    """
    f = fold_state(a, b, gamma, h)
    if kind in ("TM", "TMS"):
        return (2.0 * (a + f["c"] * math.sin(gamma) + 2.0 * e_x),
                2.0 * (f["w_corner"] + e_y),
                f["z_corner"] + h)
    if kind in ("TMSE", "TMSEB"):
        P_x, P_y = pitch(a, b, gamma, e_x, e_y, h)
        return (2.0 * P_x, 2.0 * (P_y - e_y), f["z_corner"] + 3.0 * h)
    raise ValueError(f"module_box: unknown kind {kind!r}")


def assembly_dimensions(a, b, gamma, e_x, e_y, h=DEFAULT_H, n_x=1, n_y=1):
    """Closed-form global size (L_x, L_y, L_z) of an n_x x n_y rectangle of units."""
    P_x, P_y = pitch(a, b, gamma, e_x, e_y, h)
    return 2.0 * n_x * P_x, 2.0 * n_y * P_y, fold_state(a, b, gamma, h)["z_corner"] + h


# ─── manufacturing take-off ─────────────────────────────────────────────────

#: fine-grained / textile-reinforced concrete, kg/mm^3 (2400 kg/m^3)
RHO_CONCRETE = 2400e-9

#: loose parts that go with one bolt
PARTS_PER_BOLT = {"nuts": 1, "washers": 2, "rubber_inlays": 1}

#: bolts per connected interface, from the module's bolt_config
BOLTS_PER_CONNECTION = 4


def n_connections(n_x, n_y):
    """Interfaces between neighbouring pieces in the rectangle: 4 n_x n_y.

    Every unit of the checkerboard contributes four diagonal adjacencies, and
    the count is therefore independent of which spanning tree the assembly
    instructions happen to use.  Verified against
    ``WaterbombModule.assembly_connections``.
    """
    return 4 * int(n_x) * int(n_y)


def n_bolts(n_x, n_y):
    """Bolts in the rectangle, four per interface of Eq. n_connections."""
    return BOLTS_PER_CONNECTION * n_connections(n_x, n_y)


def module_flat_area(a, b, gamma, e_x, e_y, h=DEFAULT_H):
    """Flat pattern area of one full module, in closed form.

    Unfolding is an isometry, so the flat area is the sum of the seven facet
    areas of a quarter, times four.  Those seven sum to a rectangle:

        I   = e_x e_y            II  = c e_y             III = (a + e_x) e_y
        IV  = VII = (a/2 + e_x) b                        V   = VI  = c b / 2

    which add to ``(a + c + 2 e_x)(b + e_y)``, so the flat pattern of a
    quarter is a rectangle of exactly those sides.  This is the sheet the
    textile is cut from, before the slit extensions are added.
    """
    f = fold_state(a, b, gamma, h)
    return 4.0 * (a + f["c"] + 2.0 * e_x) * (b + e_y)


def module_volume(design, kind="TM"):
    """Concrete volume of one full module for a package kind, in mm^3.

    ``TM`` is a vertical extrusion of the folded plate, so its volume is the
    plan footprint times the plate thickness and is closed form.  The slit and
    the extensions of the other kinds are not extrusions, so those are
    measured on the kernel's own mesh, whose faces must first be wound
    consistently: the package builds each face in its own order, and a signed
    volume over the raw list counts cells with the wrong sign.
    """
    if kind == "TM":
        w_corner, d_y, _ = module_box(design.a, design.b, design.gamma,
                               design.e_x, design.e_y, design.h, "TM")  # plan x h
        return design.h * w_corner * d_y
    from waterbomb.symmetric.mapping import solid_volume
    wb = design.module()
    wb._catalogue_ensure(kind)
    return solid_volume(*wb.catalogue_surfaces(kind, "E"))


def quantities(design, n_layers=1, n_formworks=None, kind="TM",
               rho_concrete=RHO_CONCRETE):
    """Manufacturing take-off for the whole rectangle of ``design``.

    Everything scales with the module equivalents, because a half piece is
    exactly half a full module and a quarter piece exactly a quarter, which is
    what makes the rectangle's totals independent of how the edge is made up.

    ``n_layers`` is the number of textile layers and ``n_formworks`` the number
    of moulds available; with the latter the castings needed are the pieces
    spread over the moulds, so sixty pieces in six moulds take ten castings.
    """
    n_x, n_y = design.n_x, design.n_y
    pieces = 2 * n_x * n_y + n_x + n_y + 1
    equivalents = 2 * n_x * n_y

    bolts = n_bolts(n_x, n_y)
    flat_one = module_flat_area(design.a, design.b, design.gamma,
                                design.e_x, design.e_y, design.h)
    vol_one = module_volume(design, kind)

    q = {
        "kind": kind,
        "pieces": pieces,
        "module_equivalents": equivalents,
        "connections": n_connections(n_x, n_y),
        "bolts": bolts,
        **{name: bolts * k for name, k in PARTS_PER_BOLT.items()},
        "layers": int(n_layers),
        "flat_area_module_mm2": flat_one,
        "flat_area_total_mm2": flat_one * equivalents,
        "reinforcement_area_module_mm2": flat_one * n_layers,
        "reinforcement_area_module_m2": flat_one * n_layers / 1e6,
        "reinforcement_area_mm2": flat_one * equivalents * n_layers,
        "reinforcement_area_m2": flat_one * equivalents * n_layers / 1e6,
        "volume_module_mm3": vol_one,
        "volume_total_mm3": vol_one * equivalents,
        "volume_total_L": vol_one * equivalents / 1e6,
        "mass_total_kg": vol_one * equivalents * rho_concrete,
    }
    if n_formworks:
        q["formworks"] = int(n_formworks)
        q["castings"] = math.ceil(pieces / int(n_formworks))
    return q


# ─── the answer object ──────────────────────────────────────────────────────

@dataclass
class Design:
    """One member of the solution family, with everything derived from it."""
    a: float
    b: float
    gamma: float
    e_x: float
    e_y: float
    h: float = DEFAULT_H
    n_x: int = 1
    n_y: int = 1
    method: str = ""

    # derived quantities ----------------------------------------------------
    @property
    def c(self):
        return float(c_flat(self.a, self.gamma))

    @property
    def fold(self):
        return fold_state(self.a, self.b, self.gamma, self.h)

    @property
    def z_corner(self):
        return self.fold["z_corner"]

    @property
    def w_corner(self):
        return self.fold["w_corner"]

    @property
    def t(self):
        """Normal thickness of the seven facets of the UR quarter, ``{"I": t_I, ..., "VII": t_VII}``."""
        return self.fold["t"]

    @property
    def t_min(self):
        """Thinnest facet, ``t_V = t_VI = h sin g w/b`` (the facets at the ridge that carries the slit)."""
        return self.fold["t_min"]

    @property
    def pitch(self):
        return pitch(self.a, self.b, self.gamma, self.e_x, self.e_y, self.h)

    @property
    def module_box(self):
        """Size of one full module, L^M = (L^M_x, L^M_y, L^M_z) (TM envelope)."""
        return module_box(self.a, self.b, self.gamma, self.e_x, self.e_y, self.h)

    @property
    def dimensions(self):
        """Closed-form size of the n_x x n_y assembly, L^A = (L^A_x, L^A_y, L^A_z)."""
        return assembly_dimensions(self.a, self.b, self.gamma, self.e_x, self.e_y,
                                   self.h, self.n_x, self.n_y)

    @property
    def n_modules(self):
        """Full-module equivalents in the rectangle (2 n_x n_y)."""
        return 2 * self.n_x * self.n_y

    # admissibility ---------------------------------------------------------
    def violations(self, e_min=0.0, gamma_bounds=GAMMA_BOUNDS, a_max=None, b_max=None,
                   box_max=None, t_min=None):
        """List of violated conditions (empty = admissible).

        e_min      smallest admissible in-plane offset (e_x, e_y >= e_min)
        gamma_bounds  fold-angle range the package pipeline handles
        a_max, b_max  optional upper bounds on the crease lengths
        box_max    optional (width, depth) limit of one full module (mould size)

        t_min      optional floor on the thinnest facet, t_V = t_VI at the ridge

        The facet thicknesses are reported for every member and the designer
        judges them; ``t_min`` is off unless it is given.  It is the one limit
        that reads both chains, since ``t_V = h sin(gamma) w / b`` falls when
        either offset is opened, so imposing it couples them and the admissible
        set stops being a rectangle (see ``admissible_ex_interval``).

        The size equations hold for every member by construction and the
        kinematics are the package's own (c from the flat rule), so neither
        appears here: the conditions are the existence of the geometry
        (offsets non-negative, w > 0) and the design limits.
        """
        out = []
        tol = 1e-9                     # closed-form interval ends are admissible
        if not gamma_bounds[0] - tol <= self.gamma <= gamma_bounds[1] + tol:
            out.append(f"gamma {self.gamma:.3f} outside {gamma_bounds}")
        # the offsets open the central zone: a negative one makes the shifted quarter cross
        # its mirror plane, the boundary pieces protrude and the closed forms no longer
        # describe the assembled geometry (verify() then fails), so e >= 0 is part of
        # the geometric existence condition, e_min only tightens it
        lo = max(e_min, 0.0)
        if self.e_x < lo - tol:
            out.append(f"e_x {self.e_x:.2f} < {lo:g}" + (" (offsets must be non-negative)" if self.e_x < 0 else ""))
        if self.e_y < lo - tol:
            out.append(f"e_y {self.e_y:.2f} < {lo:g}" + (" (offsets must be non-negative)" if self.e_y < 0 else ""))
        if a_max is not None and self.a > a_max + tol:
            out.append(f"a {self.a:.1f} > {a_max}")
        if b_max is not None and self.b > b_max + tol:
            out.append(f"b {self.b:.1f} > {b_max}")
        if box_max is not None:
            LM_x, LM_y, _ = self.module_box
            if LM_x > box_max[0] + tol or LM_y > box_max[1] + tol:
                out.append(f"module L^M {LM_x:.0f} x {LM_y:.0f} exceeds {box_max}")
        if t_min is not None and self.t_min < t_min - tol:
            out.append(f"t_V {self.t_min:.2f} < {t_min:g}")
        return out

    def admissible(self, **limits):
        return not self.violations(**limits)

    # interfaces ------------------------------------------------------------
    def kwargs(self):
        """Constructor arguments of WaterbombModule."""
        return dict(a=self.a, b=self.b, c=self.c, e_x=self.e_x, e_y=self.e_y,
                    gamma=self.gamma, h=self.h)

    def module(self, **extra):
        """A WaterbombModule of this design (extra kwargs go to the constructor)."""
        from waterbomb import WaterbombModule
        return WaterbombModule(**self.kwargs(), **extra)

    def as_row(self):
        LA_x, LA_y, LA_z = self.dimensions
        P_x, P_y = self.pitch
        LM_x, LM_y, LM_z = self.module_box
        f = self.fold
        return dict(**asdict(self), c=self.c, z_corner=f["z_corner"], w_corner=f["w_corner"], P_x=P_x, P_y=P_y,
                    LM_x=LM_x, LM_y=LM_y, LM_z=LM_z, LA_x=LA_x, LA_y=LA_y, LA_z=LA_z,
                    **{f"t_{k}": v for k, v in f["t"].items()}, t_min=f["t_min"], n_modules=self.n_modules)

    def __str__(self):
        LA_x, LA_y, LA_z = self.dimensions
        LM_x, LM_y, LM_z = self.module_box
        return (f"Design[{self.method}] a={self.a:.2f} b={self.b:.2f} c={self.c:.2f} "
                f"gamma={self.gamma:.4f} e_x={self.e_x:.2f} e_y={self.e_y:.2f} h={self.h:g} | "
                f"t_V=t_VI={self.t_min:.2f} | module L^M=({LM_x:.2f}, {LM_y:.2f}, {LM_z:.2f}) | "
                f"{self.n_x}x{self.n_y} units -> L^A=({LA_x:.2f}, {LA_y:.2f}, {LA_z:.2f})")


# ─── inverse: closed forms ──────────────────────────────────────────────────

def solve_closed_form(L, gamma, e_y, h=DEFAULT_H, n_x=1, n_y=1):
    """Exact solution for a chosen fold angle and y-offset.

    ``L_z`` fixes ``a``, ``L_x`` then fixes ``e_x``, ``L_y`` fixes ``b``.  The
    returned design reproduces ``L`` exactly; whether it is admissible (e.g.
    ``e_x >= 0``) is reported by ``Design.violations``.  Raises ``ValueError``
    when no real ``b`` exists (``L_y`` too small for ``e_y``) or ``L_z <= h``.
    """
    L_x, L_y, L_z = (float(v) for v in L)
    z_corner = L_z - h
    if z_corner <= 0.0:
        raise ValueError(f"L_z = {L_z} must exceed the thickness h = {h}")
    g = float(gamma)
    if not 0.0 < g < math.pi / 2:
        raise ValueError(f"gamma = {g} must lie in (0, pi/2)")
    sg, cg = math.sin(g), math.cos(g)
    a = z_corner * cg / (1.0 - sg)
    c = float(c_flat(a, g))
    lam = h / z_corner
    e_x = (L_x / (2.0 * n_x) - a * (1.0 + lam) - c * sg) / 2.0
    w_corner = (L_y / (2.0 * n_y) - 2.0 * e_y) / (1.0 + lam)
    if w_corner <= 0.0:
        raise ValueError(f"L_y / (2 n_y) = {L_y / (2 * n_y):.2f} leaves no room for w "
                         f"with e_y = {e_y} (need > {2 * e_y})")
    b = math.hypot(w_corner, z_corner)
    return Design(a, b, g, e_x, float(e_y), h, int(n_x), int(n_y), method="closed_form")


def e_x_supremum(L, h=DEFAULT_H, n_x=1):
    """Largest offset the family can reach, ``e_x(gamma -> 0) = (L_x/(2 n_x) - L_z)/2``."""
    return 0.5 * (float(L[0]) / (2.0 * n_x) - float(L[2]))


def e_x_of_gamma(L, gamma, h=DEFAULT_H, n_x=1):
    """Offset along the family at the fold angle ``gamma`` (closed form).

    ``e_x(g) = (L_x/(2 n_x) - g(g)) / 2`` with
    ``g(g) = (L_z (1 + sin g) + z_corner sin g) / cos g``; strictly decreasing from
    ``e_x_supremum`` at ``g -> 0`` to ``-inf`` at ``g -> pi/2``.  Inverse of
    ``gamma_from_ex``.
    """
    L_x, L_y, L_z = (float(v) for v in L)
    z_corner = L_z - h
    if z_corner <= 0.0:
        raise ValueError(f"L_z = {L_z} must exceed the thickness h = {h}")
    g = float(gamma)
    if not 0.0 <= g < math.pi / 2:
        raise ValueError(f"gamma = {g} must lie in [0, pi/2)")
    return 0.5 * (L_x / (2.0 * n_x) - (L_z * (1.0 + math.sin(g)) + z_corner * math.sin(g)) / math.cos(g))


def gamma_from_ex(L, e_x, h=DEFAULT_H, n_x=1):
    """Fold angle at which the family has the offset ``e_x`` (closed form).

    Along the family ``e_x(gamma) = (R - g(gamma)) / 2`` with
    ``R = L_x / (2 n_x)`` and ``g = (L_z + (L_z + z_corner) sin g) / cos g``
    strictly increasing, so ``e_x`` is strictly decreasing from
    ``e_x_supremum`` at ``gamma -> 0`` to ``-inf`` at ``gamma -> pi/2``.
    Multiplying by ``cos g`` leaves a linear combination of the two,
    ``(R - 2 e_x) cos g - (L_z + z_corner) sin g = L_z``, with the unique
    solution::

        gamma = arccos( L_z / hypot(R - 2 e_x, L_z + z_corner) )
                - arctan2(L_z + z_corner, R - 2 e_x)

    which lies in ``[0, pi/2)`` exactly when the length the offsets leave the
    module is at least the depth of the slab, ``R - 2 e_x >= L_z``, i.e.
    ``e_x <= e_x_supremum``.  Raises ``ValueError`` otherwise.
    """
    L_x, L_y, L_z = (float(v) for v in L)
    z_corner = L_z - h
    if z_corner <= 0.0:
        raise ValueError(f"L_z = {L_z} must exceed the thickness h = {h}")
    Rp = L_x / (2.0 * n_x) - 2.0 * float(e_x)
    if Rp < L_z:
        raise ValueError(f"no fold angle gives e_x = {e_x}: the family reaches at most "
                         f"e_x = {e_x_supremum(L, h, n_x):.2f} for n_x = {n_x} (gamma -> 0)")
    B = L_z + z_corner
    return math.acos(L_z / math.hypot(Rp, B)) - math.atan2(B, Rp)


def solve_fixed_offsets(L, e_x, e_y, h=DEFAULT_H, n_x=1, n_y=1, gamma_bounds=GAMMA_BOUNDS):
    """Exact solution for prescribed offsets (e_x, e_y): gamma from L_x in closed form.

    ``gamma_from_ex`` inverts ``e_x(gamma)``; the member is then built by
    ``solve_closed_form`` and ``e_x`` set to the prescribed value (exact by
    construction).  Raises ``ValueError`` when no fold angle gives ``e_x``
    (``e_x > e_x_supremum``); a fold angle outside ``gamma_bounds`` is
    returned and reported by ``Design.violations``.
    """
    g = gamma_from_ex(L, e_x, h, n_x)
    if g <= 0.0:
        raise ValueError(f"e_x = {e_x} is reached only at gamma = 0 (degenerate module)")
    d = solve_closed_form(L, g, e_y, h, n_x, n_y)
    d.e_x = float(e_x)          # exact by construction; remove the rounding of the root
    d.method = "fixed_offsets"
    return d


def nearest_admissible(L, e_x, e_y, h=DEFAULT_H, n_x=1, n_y=1, **limits):
    """Admissible member closest to a preferred pair of offsets (closed form).

    The admissible set of a count is the rectangle
    ``admissible_ex_interval x admissible_ey_interval`` in exactly the
    coordinates the preference is expressed in, so the nearest admissible
    member is the componentwise clamp of ``(e_x, e_y)`` into that rectangle;
    no search is involved.  The same holds for a preference on any single
    derived quantity, since each is a monotone function of one coordinate:
    a preferred fold angle, panel half-length or ridge arm becomes a
    preferred ``e_x`` through ``e_x_of_gamma``, and a preferred crease length
    or module depth becomes a preferred ``e_y``.

    Returns ``(design, info)`` with ``info`` naming, per coordinate, whether
    the preference was met or which limit clamped it.  Raises ``ValueError``
    when the count has no admissible member at all.
    """
    ivy = admissible_ey_interval(L, h, n_y, **limits)
    # the preferred y-offset, clamped to its own interval first, is what the
    # thickness floor is read at: t_V depends on both chains
    ey_for_t = min(max(float(e_y), ivy["lo"]), ivy["hi"]) if not ivy["empty"] else float(e_y)
    ivx = admissible_ex_interval(L, h, n_x, n_y=n_y, e_y=ey_for_t, **limits)
    if ivx["empty"] or ivy["empty"]:
        which = "e_x" if ivx["empty"] else "e_y"
        iv = ivx if ivx["empty"] else ivy
        raise ValueError(f"{n_x} x {n_y} has no admissible member: {which} bounded by "
                         f"{iv['binding_lo']} / {iv['binding_hi']}")
    ex, ey = float(e_x), float(e_y)
    # The upper end of E_y is open because the fold width vanishes there, so a
    # member has to sit strictly inside it.  One float step below the bound is
    # not "inside" in any useful sense: the fold width is then a fraction of a
    # nanometre and the crease length is no longer distinguishable from the
    # fold height, so the member fails to build.  Back off by a small fraction
    # of the interval instead, which lands on the largest member that is
    # actually constructible.
    hi_y = (ivy["hi"] - 1e-6 * max(ivy["hi"] - ivy["lo"], 1.0)
            if ivy["hi_open"] else ivy["hi"])
    cx = min(max(ex, ivx["lo"]), ivx["hi"])
    cy = min(max(ey, ivy["lo"]), hi_y)
    info = dict(e_x=("met" if cx == ex else ivx["binding_lo"] if cx > ex else ivx["binding_hi"]),
                e_y=("met" if cy == ey else ivy["binding_lo"] if cy > ey else ivy["binding_hi"]),
                interval_x=(ivx["lo"], ivx["hi"]), interval_y=(ivy["lo"], ivy["hi"]))
    d = solve_fixed_offsets(L, cx, cy, h, n_x, n_y)
    d.method = "nearest_admissible"
    return d, info


# ─── inverse: bounded least squares ─────────────────────────────────────────

DEFAULT_BOUNDS = dict(a=(10.0, 3000.0), b=(10.0, 6000.0), gamma=GAMMA_BOUNDS,
                      e_x=(0.0, 500.0), e_y=(0.0, 500.0))


def solve_least_squares(L, h=DEFAULT_H, n_x=1, n_y=1, x0=None, bounds=None, fixed=None,
                        weights=(1.0, 1.0, 1.0), reference=None, reg=0.0, forward=None,
                        project=True):
    """Pick a family member by bounded nonlinear least squares.

    Minimises the relative size residual ``(L(p) - L) / L`` (weighted) plus,
    with ``reg > 0``, a pull ``sqrt(reg) * (p - reference) / scale`` towards a
    reference design, over the free members of ``(a, b, gamma, e_x, e_y)``
    (``fixed`` is a dict of parameters held constant).  ``forward`` is the
    size model: the closed forms by default, or ``package_dimensions`` to
    measure the assembled package geometry instead (black-box route).

    A reference that is not itself a member makes the two terms compete, so
    the optimum sits slightly off ``L``.  With ``project=True`` (default) the
    result is projected back onto the family through the closed form at its
    ``(gamma, e_y)``: the size is then exact and the preference only chose
    the member.  Returns ``(Design, scipy result)``.
    """
    from scipy.optimize import least_squares

    L = np.asarray(L, dtype=float)
    fixed = dict(fixed or {})
    bounds = {**DEFAULT_BOUNDS, **(bounds or {})}
    free = [n for n in PARAM_NAMES if n not in fixed]
    forward = forward or assembly_dimensions
    reference = dict(reference or {})
    scale = dict(a=100.0, b=100.0, gamma=0.1, e_x=10.0, e_y=10.0)

    if x0 is None:                     # start from a closed-form member
        g0 = fixed.get("gamma", 0.5 * sum(GAMMA_BOUNDS))
        ey0 = fixed.get("e_y", reference.get("e_y", 20.0))
        try:
            d0 = solve_closed_form(L, g0, ey0, h, n_x, n_y)
            x0 = {n: getattr(d0, n) for n in PARAM_NAMES}
        except ValueError:
            x0 = dict(a=150.0, b=400.0, gamma=g0, e_x=40.0, e_y=ey0)
    x0 = {**x0, **fixed}

    def unpack(x):
        p = dict(fixed)
        p.update(zip(free, x))
        return p

    def residual(x):
        p = unpack(x)
        try:
            Lp = np.asarray(forward(p["a"], p["b"], p["gamma"], p["e_x"], p["e_y"], h, n_x, n_y))
            r = list(np.asarray(weights) * (Lp - L) / L)
        except ValueError:            # outside the geometric domain (b <= z_corner, ...)
            r = [1e3] * 3
        if reg > 0.0:
            r += [math.sqrt(reg) * (p[n] - reference[n]) / scale[n] for n in free if n in reference]
        return np.asarray(r)

    lo = [max(bounds[n][0], 1e-9) if n == "gamma" else bounds[n][0] for n in free]
    hi = [bounds[n][1] for n in free]
    start = np.clip([x0[n] for n in free], lo, hi)
    res = least_squares(residual, start, bounds=(lo, hi), x_scale=[scale[n] for n in free],
                        xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=2000)
    p = unpack(res.x)
    d = Design(p["a"], p["b"], p["gamma"], p["e_x"], p["e_y"], h, int(n_x), int(n_y),
               method="least_squares")
    if project:
        try:
            d = solve_closed_form(L, d.gamma, d.e_y, h, n_x, n_y)
            d.method = "least_squares+projection"
        except ValueError:
            pass
    return d, res


# ─── inverse: the admissible set in closed form ─────────────────────────────

def _limits(limits):
    """Fill the limit dict with its defaults."""
    lim = dict(e_min=0.0, gamma_bounds=GAMMA_BOUNDS, a_max=None, b_max=None,
               box_max=None, t_min=None)
    unknown = set(limits) - set(lim)
    if unknown:
        raise TypeError(f"unknown limits {sorted(unknown)}; accepted: {LIMIT_NAMES}")
    lim.update(limits)
    return lim


def admissible_ey_interval(L, h=DEFAULT_H, n_y=1, **limits):
    """Interval of offsets e_y for which a member of the family for ``n_y`` exists
    and satisfies the limits that involve e_y alone.

    Along the family ``w = (L_y/(2 n_y) - 2 e_y) z_corner / L_z`` and
    ``b = sqrt(w^2 + z_corner^2)`` depend on ``e_y`` alone (``z_corner = L_z - h`` is
    a constant of the target) and decrease with it, as does the module depth
    ``L^M_y = 2 (w + e_y)`` when ``z_corner > h``.  The conditions are

    * existence: ``e_y >= max(e_min, 0)`` and ``w > 0``, i.e. ``e_y < L_y / (4 n_y)``;
    * mould: ``L^M_y <= L^M_y,max`` gives ``e_y >= (L_y z_corner / (n_y L_z) - L^M_y,max) L_z / (2 (z_corner - h))``
      for ``z_corner > h`` (an upper bound for ``z_corner < h``, no condition for ``z_corner = h``);
    * crease: ``b <= b_max`` gives ``e_y >= (L_y / (2 n_y) - sqrt(b_max^2 - z_corner^2) L_z / z_corner) / 2``.

    Returns ``dict(lo, hi, hi_open, binding_lo, binding_hi, empty)``;
    ``hi_open`` says whether ``hi`` is excluded (``w = 0`` there).
    """
    lim = _limits(limits)
    L_x, L_y, L_z = (float(v) for v in L)
    z_corner = L_z - h
    if z_corner <= 0.0:
        raise ValueError(f"L_z = {L_z} must exceed the thickness h = {h}")
    lo, binding_lo = max(lim["e_min"], 0.0), "offset e_y >= e_min"
    hi, binding_hi, hi_open = L_y / (4.0 * n_y), "w > 0", True
    if lim["box_max"] is not None:
        LM_y_max = float(lim["box_max"][1])
        base = L_y * z_corner / (n_y * L_z)                 # L^M_y at e_y = 0
        if z_corner > h:
            e_box = (base - LM_y_max) * L_z / (2.0 * (z_corner - h))
            if e_box > lo:
                lo, binding_lo = e_box, "mould L^M_y"
        elif z_corner < h:
            e_box = (LM_y_max - base) * L_z / (2.0 * (h - z_corner))
            if e_box < hi:
                hi, binding_hi, hi_open = e_box, "mould L^M_y", False
        elif base > LM_y_max:
            return dict(lo=lo, hi=-math.inf, hi_open=False, binding_lo=binding_lo, binding_hi="mould L^M_y", empty=True)
    if lim["b_max"] is not None:
        b_max = float(lim["b_max"])
        if b_max <= z_corner:
            return dict(lo=lo, hi=-math.inf, hi_open=False, binding_lo=binding_lo, binding_hi="b_max <= z_corner", empty=True)
        e_b = 0.5 * (L_y / (2.0 * n_y) - math.sqrt(b_max * b_max - z_corner * z_corner) * L_z / z_corner)
        if e_b > lo:
            lo, binding_lo = e_b, "b_max"
    empty = not (lo < hi if hi_open else lo <= hi)
    return dict(lo=lo, hi=hi, hi_open=hi_open, binding_lo=binding_lo, binding_hi=binding_hi, empty=empty)


def admissible_gamma_interval(L, h=DEFAULT_H, n_x=1, n_y=1, e_y=20.0, **limits):
    """Interval of fold angles for which the member of the family at ``e_y``
    satisfies every limit (closed form).

    With ``z_corner = L_z - h`` fixed, ``a = z_corner (1 + sin g)/cos g``, the offset
    ``e_x(g)`` and the module width ``L^M_x(g) = L_x/n_x - 2 h (1 + sin g)/cos g``
    are monotone in ``g``, so each limit is one bound:

    * fold angle range ``gamma_bounds``;
    * ``e_x >= max(e_min, 0)``: ``g <= gamma_from_ex(e_lo)`` (empty when ``e_lo > e_x_supremum``);
    * mould ``L^M_x <= L^M_x,max``: ``g >= 2 arctan(K) - pi/2`` with ``K = (L_x/n_x - L^M_x,max)/(2 h)``
      (no condition when ``K <= 1``), because ``(1 + sin g)/cos g = tan(pi/4 + g/2)``;
    * ``a <= a_max``: ``g <= 2 arctan(a_max / z_corner) - pi/2`` (empty when ``a_max < z_corner``).

    The facet thicknesses are not a condition; ``fold_state`` reports them.

    The conditions on ``e_y`` alone (``admissible_ey_interval``) are checked
    first; if ``e_y`` violates one the result is empty with that reason.
    Returns ``dict(lo, hi, binding_lo, binding_hi, empty, e_y)``.
    """
    lim = _limits(limits)
    L_x, L_y, L_z = (float(v) for v in L)
    z_corner = L_z - h
    ey = float(e_y)
    out = dict(lo=math.inf, hi=-math.inf, binding_lo="", binding_hi="", empty=True, e_y=ey)
    ivy = admissible_ey_interval(L, h, n_y, **limits)
    above = ey >= ivy["hi"] if ivy["hi_open"] else ey > ivy["hi"] + 1e-9
    if ivy["empty"]:
        reason = (ivy["binding_hi"] if ivy["binding_lo"] == ivy["binding_hi"] else
                  f"{ivy['binding_lo']} needs e_y >= {ivy['lo']:.1f}, {ivy['binding_hi']} needs e_y "
                  f"{'<' if ivy['hi_open'] else '<='} {ivy['hi']:.1f}")
        return dict(out, binding_lo=reason, binding_hi=reason)
    if above or ey < ivy["lo"] - 1e-9:
        reason = ivy["binding_hi"] if above else ivy["binding_lo"]
        return dict(out, binding_lo=reason, binding_hi=reason)
    w_corner = (L_y / (2.0 * n_y) - 2.0 * ey) * z_corner / L_z
    b = math.hypot(w_corner, z_corner)
    lo, binding_lo = float(lim["gamma_bounds"][0]), "fold angle range"
    hi, binding_hi = float(lim["gamma_bounds"][1]), "fold angle range"
    e_lo = max(lim["e_min"], 0.0)
    if e_lo > e_x_supremum(L, h, n_x):
        return dict(out, binding_lo="offset e_x >= e_min", binding_hi="offset e_x >= e_min")
    g_ex = gamma_from_ex(L, e_lo, h, n_x)
    if g_ex < hi:
        hi, binding_hi = g_ex, "offset e_x >= e_min"
    if lim["box_max"] is not None:
        K = (L_x / n_x - float(lim["box_max"][0])) / (2.0 * h)
        if K > 1.0:
            g_box = 2.0 * math.atan(K) - math.pi / 2
            if g_box > lo:
                lo, binding_lo = g_box, "mould L^M_x"
    if lim["t_min"] is not None:
        # t_V = h sin(gamma) w / b falls when either offset is opened, so with
        # e_y already chosen the floor on t_V is a floor on the fold angle
        w_corner = (L_y / (2.0 * n_y) - 2.0 * ey) * z_corner / L_z
        try:
            g_t = gamma_for_t_min(lim["t_min"], w_corner, z_corner, h)
        except ValueError:
            return dict(out, binding_lo="t_V >= t_min", binding_hi="t_V >= t_min")
        if g_t is not None and g_t > lo:
            lo, binding_lo = g_t, "t_V >= t_min"
    if lim["a_max"] is not None:
        if float(lim["a_max"]) < z_corner:
            return dict(out, binding_lo="a_max < z_corner", binding_hi="a_max < z_corner")
        g_a = 2.0 * math.atan(float(lim["a_max"]) / z_corner) - math.pi / 2
        if g_a < hi:
            hi, binding_hi = g_a, "a_max"
    return dict(lo=lo, hi=hi, binding_lo=binding_lo, binding_hi=binding_hi, empty=not lo <= hi, e_y=ey)


def admissible_ex_interval(L, h=DEFAULT_H, n_x=1, n_y=None, e_y=None, **limits):
    """Interval of x-offsets for which the member of the family satisfies every
    limit of the x-chain (closed form).

    The family may be parametrised by ``(e_x, e_y)`` instead of
    ``(gamma, e_y)``: ``e_x(gamma)`` is strictly decreasing and
    ``gamma_from_ex`` inverts it in closed form, so the two are the same
    family read in different coordinates.  Because ``e_x`` is the variable,
    the joint condition ``e_x >= max(e_min, 0)`` is the bound itself, and the
    remaining conditions of the x-chain map through ``e_x_of_gamma`` with
    their ends exchanged, the map being decreasing:

    * fold angle range ``[g_lo, g_hi]``  ->  ``e_x in [e_x(g_hi), e_x(g_lo)]``;
    * mould ``L^M_x <= L^M_x,max``, i.e. ``g >= g_mould``  ->  ``e_x <= e_x(g_mould)``
      (no condition when ``K = (L_x/n_x - L^M_x,max)/(2 h) <= 1``);
    * ``a <= a_max``, i.e. ``g <= g_a``  ->  ``e_x >= e_x(g_a)``.

    Depends on ``n_x`` only, so long as every limit belongs to one chain:
    nothing else of the x-chain involves ``n_y`` or ``e_y`` (Fig. "what
    depends on what" of the paper), which is what makes the admissible set a
    rectangle.  A thickness floor is the exception.  ``t_V`` reads both
    chains, so ``t_min`` needs the chosen ``(n_y, e_y)`` and then contributes

    * ``t_V >= t_min``, i.e. ``g >= g_t``  ->  ``e_x <= e_x(g_t)``,

    and the admissible set becomes the part of the rectangle under a curve
    rather than the rectangle itself.  Returns
    ``dict(lo, hi, binding_lo, binding_hi, empty)``.
    """
    lim = _limits(limits)
    L_x, L_y, L_z = (float(v) for v in L)
    z_corner = L_z - h
    if z_corner <= 0.0:
        raise ValueError(f"L_z = {L_z} must exceed the thickness h = {h}")
    g_lo, g_hi = (float(v) for v in lim["gamma_bounds"])
    lo, binding_lo = max(lim["e_min"], 0.0), "offset e_x >= e_min"
    e_at_hi = e_x_of_gamma(L, g_hi, h, n_x)              # gamma <= g_hi  ->  e_x >= e_x(g_hi)
    if e_at_hi > lo:
        lo, binding_lo = e_at_hi, "fold angle range"
    hi, binding_hi = e_x_of_gamma(L, g_lo, h, n_x), "fold angle range"
    if lim["box_max"] is not None:
        K = (L_x / n_x - float(lim["box_max"][0])) / (2.0 * h)
        if K > 1.0:
            g_box = 2.0 * math.atan(K) - math.pi / 2     # gamma >= g_box  ->  e_x <= e_x(g_box)
            if g_box > g_lo:
                e_box = e_x_of_gamma(L, g_box, h, n_x)
                if e_box < hi:
                    hi, binding_hi = e_box, "mould L^M_x"
    if lim["t_min"] is not None:
        # the one limit that reads both chains: it needs the chosen y-offset
        if n_y is None or e_y is None:
            raise TypeError("t_min couples the two chains: pass n_y and e_y as well")
        w_corner = (L_y / (2.0 * n_y) - 2.0 * float(e_y)) * z_corner / L_z
        try:
            g_t = gamma_for_t_min(lim["t_min"], w_corner, z_corner, h)
        except ValueError:                               # unreachable at any e_x
            return dict(lo=lo, hi=-math.inf, binding_lo=binding_lo,
                        binding_hi="t_V >= t_min", empty=True)
        if g_t is not None:
            e_t = e_x_of_gamma(L, g_t, h, n_x)           # g >= g_t  ->  e_x <= e_x(g_t)
            if e_t < hi:
                hi, binding_hi = e_t, "t_V >= t_min"
    if lim["a_max"] is not None:
        a_max = float(lim["a_max"])
        if a_max < z_corner:
            return dict(lo=math.inf, hi=-math.inf, binding_lo="a_max < z_corner",
                        binding_hi="a_max < z_corner", empty=True)
        g_a = 2.0 * math.atan(a_max / z_corner) - math.pi / 2  # gamma <= g_a  ->  e_x >= e_x(g_a)
        if g_a < g_hi:
            e_a = e_x_of_gamma(L, max(g_a, 0.0), h, n_x)
            if e_a > lo:
                lo, binding_lo = e_a, "a_max"
    return dict(lo=lo, hi=hi, binding_lo=binding_lo, binding_hi=binding_hi, empty=not lo <= hi)


# ─── inverse: maps of the family and of the module counts ───────────────────

def solution_family(L, h=DEFAULT_H, n_x=1, n_y=1, gamma=None, e_y=None, e_x=None, e_x_fixed=None, **limits):
    """The family as a DataFrame, one row per grid point.

    Columns: the parameters, ``z_corner``, ``w``, ``P_x``, ``P_y``, the module size
    ``LM_x``/``LM_y``/``LM_z``, the assembly size ``LA_*``, the facet
    thicknesses ``t_I .. t_VII`` and ``t_min``, ``admissible`` and ``reason`` (the first violation, or
    the ``ValueError`` message when no member exists).  ``limits`` go to
    ``Design.violations``.  The map is a picture of the family; the
    admissible region itself is given in closed form by
    ``admissible_gamma_interval`` and ``admissible_ey_interval``.

Pass ``e_x`` to grid the family in the two
    offsets ``(e_x, e_y)``, the coordinates the sizing step is
    parametrised in, in which the admissible set is the rectangle
    ``admissible_ex_interval x admissible_ey_interval``; pass ``gamma``
    instead to grid it in ``(gamma, e_y)``.  The two are the same surface,
    since ``e_x_of_gamma`` is a decreasing bijection.

    With ``e_x_fixed`` the offset e_x is prescribed: the ``gamma`` grid is
    ignored and, for every ``e_y`` of the grid, the fold angle is
    ``gamma_from_ex`` (one member per e_y, or none).
    """
    import pandas as pd

    e_y = np.linspace(0.0, 60.0, 13) if e_y is None else np.atleast_1d(e_y)
    if e_x_fixed is not None:
        first, mode = [None], "fixed"
    elif e_x is not None:
        first, mode = np.atleast_1d(e_x), "e_x"
    else:
        first = np.linspace(*GAMMA_BOUNDS, 35) if gamma is None else np.atleast_1d(gamma)
        mode = "gamma"
    rows = []
    for g in first:
        for ey in e_y:
            try:
                if mode == "fixed":
                    d = solve_fixed_offsets(L, float(e_x_fixed), ey, h, n_x, n_y)
                elif mode == "e_x":
                    d = solve_fixed_offsets(L, float(g), ey, h, n_x, n_y)
                else:
                    d = solve_closed_form(L, g, ey, h, n_x, n_y)
            except ValueError as err:
                rows.append(dict(gamma=np.nan if mode != "gamma" else float(g), e_y=float(ey),
                                 e_x=float(g) if mode == "e_x" else e_x_fixed,
                                 admissible=False, reason=str(err)))
                continue
            v = d.violations(**limits)
            rows.append({**d.as_row(), "admissible": not v, "reason": v[0] if v else ""})
    return pd.DataFrame(rows)


def interval_reason(iv, symbol="gamma", nd=3, open_hi=None):
    """Why an empty interval is empty: the one condition that fails, or the two
    bounds that cross, phrased in the variable the interval is an interval of
    (``gamma`` for ``admissible_gamma_interval``, ``e_x`` for
    ``admissible_ex_interval``, ``e_y`` for ``admissible_ey_interval``)."""
    if iv["binding_lo"] == iv["binding_hi"] or not math.isfinite(iv["lo"]) or not math.isfinite(iv["hi"]):
        return iv["binding_hi"] or iv["binding_lo"]
    le = "<" if (iv.get("hi_open", False) if open_hi is None else open_hi) else "<="
    return (f"{iv['binding_lo']} needs {symbol} >= {iv['lo']:.{nd}f}, "
            f"{iv['binding_hi']} needs {symbol} {le} {iv['hi']:.{nd}f}")


def enumerate_module_counts(L, h=DEFAULT_H, n_x=range(1, 7), n_y=range(1, 7), e_y=20.0,
                            e_x_fixed=None, **limits):
    """Scan (n_x, n_y): the admissible intervals of every count, in closed form.

    One row per count with the unit size ``(L_x/n_x, L_y/n_y)``, the number
    of pieces and module equivalents, and the admissible set of the count as
    the rectangle of the two offsets: ``ex_lo``/``ex_hi`` from
    ``admissible_ex_interval`` with ``binding_ex_lo``/``binding_ex_hi``, and
    ``ey_lo``/``ey_hi`` from ``admissible_ey_interval``.  The equivalent
    interval of fold angles at the given ``e_y`` is kept as
    ``gamma_lo``/``gamma_hi`` with ``binding_lo``/``binding_hi``.
    ``admissible`` says both intervals are non-empty and ``e_y`` lies in
    its own, and the representative member is taken at the **midpoint of**
    ``E_x`` with its ``a, b, c, gamma, t_min, LM_x, LM_y``.  The
    representative is only a starting point; every pair in the rectangle is
    as admissible.

    With ``e_x_fixed`` the offset ``e_x`` is prescribed, the fold angle of a
    count is ``gamma_from_ex`` (or none) and the count is admissible when
    that member satisfies the limits; ``gamma_lo = gamma_hi = gamma``.
    """
    import pandas as pd

    ey = float(np.atleast_1d(e_y)[0])
    rows = []
    for nx in n_x:
        for ny in n_y:
            ivy = admissible_ey_interval(L, h, ny, **limits)
            ivx = admissible_ex_interval(L, h, nx, n_y=ny, e_y=ey, **limits)
            ivg = admissible_gamma_interval(L, h, nx, ny, ey, **limits)
            row = dict(n_x=nx, n_y=ny, n_pieces=2 * nx * ny + nx + ny + 1, n_modules=2 * nx * ny,
                       unit_x=float(L[0]) / nx, unit_y=float(L[1]) / ny,
                       ex_lo=ivx["lo"], ex_hi=ivx["hi"],
                       binding_ex_lo=ivx["binding_lo"], binding_ex_hi=ivx["binding_hi"],
                       ey_lo=ivy["lo"], ey_hi=ivy["hi"], gamma_lo=ivg["lo"], gamma_hi=ivg["hi"],
                       binding_lo=ivg["binding_lo"], binding_hi=ivg["binding_hi"], e_y=ey)
            d = None
            if e_x_fixed is not None:
                try:
                    d = solve_fixed_offsets(L, float(e_x_fixed), ey, h, nx, ny)
                except ValueError as err:
                    row.update(admissible=False, reason=str(err))
                else:
                    v = d.violations(**limits)
                    row.update(admissible=not v, reason=v[0] if v else "",
                               gamma_lo=d.gamma, gamma_hi=d.gamma, binding_lo="e_x prescribed",
                               binding_hi="e_x prescribed")
            elif ivx["empty"] or ivy["empty"] or not (ivy["lo"] - 1e-9 <= ey < ivy["hi"]
                                                       if ivy["hi_open"] else ivy["lo"] - 1e-9 <= ey <= ivy["hi"] + 1e-9):
                # report in the coordinate that failed: the two offsets are independent
                if ivy["empty"]:
                    reason = interval_reason(ivy, "e_y", 1)
                elif not ivx["empty"]:
                    above = ey >= ivy["hi"] if ivy["hi_open"] else ey > ivy["hi"] + 1e-9
                    reason = f"e_y = {ey:g} outside E_y: " + (ivy["binding_hi"] if above else ivy["binding_lo"])
                else:
                    reason = interval_reason(ivx, "e_x", 2)
                row.update(admissible=False, reason=reason)
            else:
                d = solve_fixed_offsets(L, 0.5 * (ivx["lo"] + ivx["hi"]), ey, h, nx, ny)
                row.update(admissible=True, reason="")
            if d is not None:
                row.update({k: getattr(d, k) for k in ("a", "b", "c", "gamma", "e_x", "t_min")},
                           LM_x=d.module_box[0], LM_y=d.module_box[1])
            rows.append(row)
    return pd.DataFrame(rows)


def suggest_counts(L, h=DEFAULT_H, n_x=range(1, 9), n_y=range(1, 9), e_y=20.0, top=None,
                   e_x_fixed=None, **limits):
    """The admissible counts (n_x, n_y), fewest pieces first.

    Every count in the ranges is scanned (``enumerate_module_counts``); the
    counts without an admissible member are dropped and the rest are listed
    in the order of increasing number of pieces ``2 n_x n_y + n_x + n_y + 1``
    (larger modules, fewer joints and castings), ties by ``n_x``.  No score
    enters: the table says for each count which fold angles and offsets are
    admissible and which limit bounds them, and the designer chooses.
    Returns the DataFrame with a ``rank`` column (``top`` rows if given);
    the representative designs are rebuilt with ``suggested_design``.
    """
    df = enumerate_module_counts(L, h, n_x, n_y, e_y, e_x_fixed, **limits)
    ok = df[df["admissible"]].copy()
    if ok.empty:
        return ok
    ok = ok.sort_values(["n_pieces", "n_x", "n_y"], ascending=[True, True, True])
    ok.insert(0, "rank", range(1, len(ok) + 1))
    ok = ok.reset_index(drop=True)
    return ok.head(top) if top else ok


def suggested_design(row, L, h=DEFAULT_H):
    """The Design behind one row of ``suggest_counts`` / ``enumerate_module_counts``."""
    return solve_closed_form(L, float(row["gamma"]), float(row["e_y"]), h, int(row["n_x"]), int(row["n_y"]))


# ─── the assembly itself: instruction list, package build, verification ─────

def lattice_pieces(n_x, n_y):
    """Pieces of the n_x x n_y rectangle on the module lattice.

    Sites ``(i, j)`` with ``0 <= i <= 2 n_x``, ``0 <= j <= 2 n_y`` and
    ``i + j`` even carry one piece each: quarters at the four corners, halves
    on the edges, full modules inside.  ``type_global`` names the piece as
    seen in the world frame (the part of a full module that lies inside the
    rectangle); ``type`` is the catalogue type in the piece's own frame, which
    differs on rotated sites (odd ``i - 1``, module 0 sits at ``(1, 1)``).
    Returns a list of dicts ``(i, j, type, type_global, rotated, weight)``.
    """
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
            pieces.append(dict(i=i, j=j, type=_TURN[t] if rotated else t, type_global=t,
                               rotated=rotated, weight=_WEIGHT[t]))
    return pieces


def rectangle_instructions(n_x, n_y):
    """Instruction list ``[ref, new, quadrant, type]`` for the rectangle.

    Breadth-first over the lattice from module 0 at site ``(1, 1)``; every
    site is reached from a diagonal neighbour, the quadrant being the world
    direction from reference to new piece (assembly_instructions converts it
    to the reference's local corner).  Returns ``(instructions, pieces)`` with
    ``pieces`` in module-index order (module 0 first).
    """
    by_site = {(p["i"], p["j"]): p for p in lattice_pieces(n_x, n_y)}
    start = (1, 1)
    if start not in by_site:
        raise ValueError("n_x and n_y must be >= 1")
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


def assemble(design, kind="TM", tol=1e-6):
    """Build the design's rectangle with the package.

    Returns ``(module, assembled, instructions)`` where ``assembled`` is the
    list of module dicts of ``WaterbombModule.assemble_instructions``.
    """
    wb = design.module()
    instructions, _ = rectangle_instructions(design.n_x, design.n_y)
    return wb, wb.assemble_instructions(kind, instructions, tol), instructions


def package_dimensions(a, b, gamma, e_x, e_y, h=DEFAULT_H, n_x=1, n_y=1, kind="TM"):
    """Global size measured on the assembled package geometry (bounding box).

    Same signature as ``assembly_dimensions`` so it can serve as ``forward`` of
    ``solve_least_squares``.  ``kind="TM"`` measures the plate envelope; the
    slit-extended kinds add the tabs (``h`` above and below).
    """
    d = Design(a, b, gamma, e_x, e_y, h, n_x, n_y)
    _, assembled, _ = assemble(d, kind)
    X = np.vstack([m["X"] for m in assembled])
    return tuple((X.max(axis=0) - X.min(axis=0)).tolist())


def verify(design, kind="TM", tol=1e-6):
    """Compare the closed-form size with the assembled package geometry.

    Returns a dict with the closed-form ``dimensions``, the ``measured``
    bounding box, the ``deviation`` per axis, the largest in-plane deviation
    ``max_abs_dev``, ``pieces`` (count), ``module_equivalents`` and ``ok``
    (in-plane deviation below ``tol``; for ``TM`` the height is checked too).
    Every piece must lie inside the rectangle, which a wrongly turned filler
    would violate (``inside`` flag).
    """
    _, assembled, instructions = assemble(design, kind, tol)
    X = np.vstack([m["X"] for m in assembled])
    lo, hi = X.min(axis=0), X.max(axis=0)
    measured = tuple((hi - lo).tolist())
    closed = design.dimensions
    dev = tuple(m - c for m, c in zip(measured, closed))
    inside = all(np.all(m["X"][:, :2] >= lo[:2] - tol) and np.all(m["X"][:, :2] <= hi[:2] + tol)
                 for m in assembled)
    max_dev = max(abs(dev[0]), abs(dev[1]))
    ok = max_dev < tol and inside and (kind != "TM" or abs(dev[2]) < tol)
    return dict(dimensions=closed, measured=measured, deviation=dev, max_abs_dev=max_dev,
                pieces=len(assembled), module_equivalents=sum(_WEIGHT[m["type"]] for m in assembled),
                inside=inside, ok=ok, instructions=instructions)


def facet_thickness_from_package(design):
    """Read the facet thicknesses off the package: ``{"I": h |n_z|, ...}`` from
    the unit normals of the seven faces of ``zero_thickness_module`` (the TM
    module is their vertical extrusion by ``h``).  A face of zero area gives
    ``nan``: the strips I, II, III vanish when ``e_x = 0`` or ``e_y = 0`` (their
    closed-form thickness is then a limit statement); IV and VII lose a
    vertex but keep their plane and their thickness.  Used by
    the tests and the notebook to check the closed forms of ``fold_state``.
    """
    wb = design.module()
    wb.zero_thickness_module()
    X = wb.X_ur_ZTM
    out = {}
    for name, f in zip(FACETS, wb.I_ur_SURFACES_ZTM):
        P = X[f]
        n = np.zeros(3)                       # Newell normal: valid for a polygon with repeated
        for i in range(len(P)):               # vertices (e_x = 0 or e_y = 0 merge nodes of IV, VII)
            p, q = P[i], P[(i + 1) % len(P)]
            n += np.cross(p, q)
        norm = np.linalg.norm(n)
        out[name] = float(design.h * abs(n[2]) / norm) if norm > 1e-12 else math.nan
    return out


# ─── command line ───────────────────────────────────────────────────────────

def _cli(argv=None):
    import argparse

    ap = argparse.ArgumentParser(description="module parameters of a flat waterbomb assembly "
                                             "from its global size L_x L_y L_z (mm)")
    ap.add_argument("L", nargs=3, type=float, metavar=("L_x", "L_y", "L_z"))
    ap.add_argument("--nx", type=int, default=1)
    ap.add_argument("--ny", type=int, default=1)
    ap.add_argument("--h", type=float, default=DEFAULT_H, help="plate thickness")
    ap.add_argument("--gamma", type=float, help="fold angle (rad); with --ey: closed form")
    ap.add_argument("--ex", type=float, help="x offset; with --ey: fold angle in closed form")
    ap.add_argument("--ey", type=float, default=20.0)
    ap.add_argument("--emin", type=float, default=0.0, help="smallest admissible offset")
    # no --gamma and no --ex: the middle of the admissible fold-angle interval
    ap.add_argument("--verify", action="store_true", help="build the assembly and measure it")
    a = ap.parse_args(argv)
    lim = dict(e_min=a.emin)
    iv = admissible_gamma_interval(a.L, a.h, a.nx, a.ny, a.ey, **lim)
    if a.ex is not None:
        d = solve_fixed_offsets(a.L, a.ex, a.ey, a.h, a.nx, a.ny)
    elif a.gamma is not None:
        d = solve_closed_form(a.L, a.gamma, a.ey, a.h, a.nx, a.ny)
    elif not iv["empty"]:
        d = solve_closed_form(a.L, 0.5 * (iv["lo"] + iv["hi"]), a.ey, a.h, a.nx, a.ny)
        d.method = "interval midpoint"
    else:
        ap.error(f"no admissible fold angle for {a.nx} x {a.ny} units at e_y = {a.ey}: {interval_reason(iv)}")
    print(d)
    print("L^A = assembly size, L^M = size of one full module (TM envelope)")
    print("facet thicknesses (normal direction): " + ", ".join(f"t_{k} = {v:.2f}" for k, v in d.t.items()))
    if not iv["empty"]:
        print(f"admissible fold angles at e_y = {a.ey:g}: [{iv['lo']:.4f}, {iv['hi']:.4f}] rad "
              f"(lower end: {iv['binding_lo']}; upper end: {iv['binding_hi']})")
    v = d.violations(**lim)
    print("admissible" if not v else "violations: " + "; ".join(v))
    if a.verify:
        r = verify(d)
        print(f"package: measured {tuple(round(x, 4) for x in r['measured'])}, "
              f"{r['pieces']} pieces = {r['module_equivalents']:g} modules, ok = {r['ok']}")
    return d


if __name__ == "__main__":
    _cli()
