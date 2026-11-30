"""Material of the linear solver: concrete and textile reinforcement homogenised
by the rule of mixtures (Voigt, parallel coupling).

The reinforcement is given the way the package lays it: the roving
cross-section A_warp and A_weft [mm^2] and the spacings l_x and l_y [mm] of the
two directions (warp = the lines x = x_i at l_x, running along y; weft = the
lines y = y_j at l_y, along x), and the number of layers.  Smeared over a
layer, a direction contributes A/l of roving per unit width, so the nominal
volume fraction of the uncracked module and its moduli are::

    V_f  = n_L (A_warp / l_x + A_weft / l_y) / h
    E    = (1 - V_f) E_c + V_f E_r
    rho  = (1 - V_f) rho_c + V_f rho_r
    nu   = nu_c,   f_ct = f_ct,c

Per module the smearing uses the rovings the reinforcement workflow of the
package actually lays in every layer (clipped to the facets, set back c_reinf
from the external edges): V_f,m = sum over layers and directions of length x
area, divided by the module volume.  The textile is a plane grid in the
facets, so the Voigt mean overstates the stiffening out of the textile plane;
for the one or two percent of stiffness the textile adds before cracking the
isotropic mean is the accepted simplification of this solver.
"""
from __future__ import annotations

import numpy as np

#: seed values: concrete of the WB1.0 calibration record (E_c, f_ct), nu the ATENA
#: default, densities in kg/mm^3; carbon textile E_r of the same record; a 3300 tex
#: carbon roving (1.81 mm^2 at 1.82 g/cm^3) at the recorded spacing 12.7 mm, one layer
CONCRETE = dict(E_c=23800.0, nu_c=0.2, rho_c=2.4e-6, f_ct=2.3, f_c=68.0)
ROVING = dict(include=False, E_r=170000.0, rho_r=1.8e-6, A_warp=1.81, A_weft=1.81, l_x=12.7, l_y=12.7, n_layers=1)
#: steel bolts of grade 8.8: E_b, nu_b, yield strength f_yb [MPa]
BOLT = dict(E_b=210000.0, nu_b=0.3, f_yb=640.0)


def bolt_material(material=None):
    """E_b, nu_b, f_yb of the bolts from the material dict (defaults: steel 8.8)."""
    m = dict(material or {})
    return {k: float(m.get(k, v)) for k, v in BOLT.items()}


#: outer diameter of the large washer under the head and the nut, ISO 7093-1, by the nominal bolt diameter [mm]
#: (user, 19 Nov 2026: "consider the diameter of the M10 as 30 mm as default")
WASHER = {5.0: 15.0, 6.0: 18.0, 8.0: 24.0, 10.0: 30.0, 12.0: 37.0, 14.0: 44.0, 16.0: 50.0, 20.0: 60.0, 24.0: 72.0}


def head_diameter(d_b):
    """The default diameter d_head over which a bolt clamps its plates: the large washer of ISO 7093-1 of the bolt d_b
    (M10: 30 mm), 3 d_b between the sizes of the table."""
    d_b = float(d_b)
    return WASHER.get(round(d_b, 3), 3.0 * d_b)


def _inputs(material):
    m = dict(material or {})
    c = {**CONCRETE, **{k: float(m[k]) for k in CONCRETE if k in m}}
    r = {**ROVING, **{k: m[k] for k in ROVING if k in m}}
    if "A_r" in m and "A_warp" not in m:                 # older cases: one area per metre width, per layer and direction
        r["A_warp"] = r["A_weft"] = float(m["A_r"]) * r["l_x"] / 1000.0
        r["n_layers"] = int(m.get("n_layers", 1))
    r["include"] = bool(r["include"])
    r["n_layers"] = int(r["n_layers"])
    return c, r


def smear(material=None, h=15.0):
    """Nominal smearing of the textile: the isotropic material of the solver
    (E, nu, rho, f_ct), V_f and the roving area per metre width per direction."""
    m = dict(material or {})
    if "E" in m and "E_c" not in m and not m.get("include"):      # a ready isotropic material
        out = dict(E=float(m["E"]), nu=float(m.get("nu", 0.2)), rho=float(m.get("rho", 2.4e-6)), f_ct=float(m.get("f_ct", 2.3)),
                   f_c=float(m.get("f_c", CONCRETE["f_c"])), V_f=0.0)
        return out
    c, r = _inputs(material)
    a_warp, a_weft = r["A_warp"] / r["l_x"], r["A_weft"] / r["l_y"]                # mm^2 per mm width
    V_f = r["n_layers"] * (a_warp + a_weft) / float(h) if r["include"] else 0.0
    if not 0.0 <= V_f < 0.5:
        raise ValueError(f"reinforcement volume fraction V_f = {V_f:.3f} out of range")
    return dict(E=(1 - V_f) * c["E_c"] + V_f * r["E_r"], nu=c["nu_c"], rho=(1 - V_f) * c["rho_c"] + V_f * r["rho_r"],
                f_ct=c["f_ct"], f_c=c["f_c"], V_f=V_f, A_warp_per_m=1000.0 * a_warp, A_weft_per_m=1000.0 * a_weft,
                concrete=c, reinforcement=r,
                note=("rule of mixtures (Voigt): E and rho volume-weighted, nu and f_ct of the concrete; "
                      "nominal V_f = n_L (A_warp/l_x + A_weft/l_y)/h") if r["include"] else "concrete only (reinforcement not included)")


homogenise = smear


def homogenise_modules(material, solids, h):
    """Per-module smearing from the rovings the package lays (``roving_lengths``):
    one dict per module with the roving lengths, the roving volume, V_f, E, rho."""
    from .geometry import roving_lengths
    c, r = _inputs(material)
    nominal = smear(material, h)
    out = []
    for s in solids:
        L = roving_lengths(s)
        L_warp = sum(v.get("warp", 0.0) for v in L.values())
        L_weft = sum(v.get("weft", 0.0) for v in L.values())
        V_rov = (L_warp * r["A_warp"] + L_weft * r["A_weft"]) if r["include"] else 0.0
        V_f = V_rov / s["volume"]
        out.append(dict(module=s["index"], type=s["type"], layers=len(L), L_warp=L_warp, L_weft=L_weft, V_rov=V_rov, V_f=V_f,
                        E=(1 - V_f) * c["E_c"] + V_f * r["E_r"], rho=(1 - V_f) * c["rho_c"] + V_f * r["rho_r"]))
    return nominal, out
