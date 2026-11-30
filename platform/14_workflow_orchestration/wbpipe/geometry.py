"""Stage 1, Geometry: every design built by the waterbomb package, checked, measured, and turned into an FE case.

The case is the test of the WB2.0 module (ATENA deck of WCCM run 000, fesolver.presets.wb20_module) written as a rule on
the corner points of the zero-thickness module, so it holds for every design:

* supports: the end ridge lines H-U at y = +-y_H on the lower facets, fixed in x, y, z (deck: y = +-342.652, z 69.25,
  x -160 to 160 = the points H_mu and U_ur of WB2.0);
* load: an imposed deflection w on the top faces of the central strip, |y| <= e_y, |x| >= x_V, at z = c cos g + h
  (deck: z 84.266, |y| <= 20, |x| >= 80.028 = V_ur);
* span L = 2 y_H, the distance of the support lines, identical to the span of 12_MDO (pareto_common.geometry);
* flat area and volume as 12_MDO (pareto_common.geometry), the input of GWP and cost.

tests/test_geometry.py checks that the rule gives the supports and load faces of the preset exactly.
"""
from __future__ import annotations

import numpy as np

from .design import Design
from .paths import add_thesis_packages

add_thesis_packages()


class InvalidDesign(ValueError):
    pass


def solid_of(d: Design):
    from fesolver.geometry import assembly_solids, build_module, resolve_instructions
    mod = build_module(d.parameters())
    (s,) = assembly_solids(mod, "TMSE", resolve_instructions([]))
    return mod, s


def corner_points(mod) -> dict:
    mod.zero_thickness_module()
    return dict(H=np.asarray(mod.H_mu_i, float), U=np.asarray(mod.U_ur_i, float), V=np.asarray(mod.V_ur_i, float))


def flat_area_volume_span(d: Design) -> tuple[float, float, float]:
    """12_MDO pareto_common.geometry: flat pattern area [m^2], volume [l], span [m]."""
    ef = d.h / (d.c * np.cos(d.gamma))
    qx = d.a * (1 + ef) + d.c + 2 * d.e_x
    qy = d.b * (1 + ef) + d.e_y
    area_mm2 = 4 * qx * qy
    sq = d.b ** 2 - d.a ** 2 * np.tan(np.pi / 4 - d.gamma / 2) ** 2
    if sq <= 0:
        raise InvalidDesign(f"b {d.b} too short for a {d.a}, gamma {d.gamma}: the module does not close")
    return area_mm2 * 1e-6, area_mm2 * d.h * 1e-6, (2 * d.e_y + 2 * np.sqrt(sq)) / 1000.0


def case_of(d: Design, solver, name: str) -> dict:
    """The FE case of one design, in the keys of fesolver.run / fesolver.nlrun."""
    from fesolver.geometry import locate_line
    from fesolver.presets import _analysis, wb20_material

    mod, s = solid_of(d)
    P = corner_points(mod)
    X = np.asarray(s["X"], float)
    y_H, z_H, x_U = float(P["H"][1]), float(P["H"][2]), float(P["U"][0])
    sup = []
    for y in (y_H, -y_H):
        for m, f, a, b in locate_line([s], (-x_U, y, z_H), (x_U, y, z_H), tol=1.0):
            if s["normals"][f][2] >= 0:
                raise InvalidDesign(f"support line y = {y:.2f} found on an upper facet")
            sup.append(dict(module=int(m), facet=int(f), line=[np.round(a, 4).tolist(), np.round(b, 4).tolist()], directions=["x", "y", "z"]))
    if len(sup) < 2:
        raise InvalidDesign("support lines not found on the lower facets")
    z_top, x_V = float(P["V"][2]) + d.h, float(P["V"][0])
    band = [[0, fi] for fi, f in enumerate(s["faces"])
            if all(abs(X[i, 2] - z_top) < 0.05 and abs(X[i, 1]) <= d.e_y + 0.01 and abs(X[i, 0]) >= x_V - 0.01 for i in f)]
    if len(band) != 4:
        raise InvalidDesign(f"{len(band)} load faces instead of 4")
    mat, label = wb20_material()
    case = dict(name=name, kind="TMSE", parameters=d.parameters(), assembly=[], mesh_size=solver.mesh_size, tie="nts", self_weight=True,
                material=mat, supports=sup,
                loads=[dict(type="displacement", u=[0, 0, -solver.w_imposed], directions=["z"], facets=band, edges=[], scale="f_ct")])
    if solver.law != "linear":
        case["analysis"] = dict(_analysis(mat, solver.law, solver.n_steps, label), light=not solver.fields, max_iter=solver.max_iter)
    if getattr(solver, "mesh_profile", "default") != "default":
        case["mesh_profile"] = solver.mesh_profile               # the tailored mesh (fesolver/tailored_mesh.py)
    if case.get("assembly") and getattr(solver, "joint", "interface") != "interface":   # the joint of an assembly (29 Nov 2026)
        case["joint"] = solver.joint
        if "analysis" in case:
            case["analysis"]["interface_law"] = solver.interface_law
    layers = [float(z) for z in getattr(solver, "layers", []) or []]
    if layers:                                                   # the textile layers through the thickness (28 Nov 2026)
        bad = [z for z in layers if not 0.0 < z < d.h]
        if bad:
            raise InvalidDesign(f"textile layers at z = {bad} mm lie outside the plate of h = {d.h:g} mm")
        case["parameters"]["layers"] = sorted(layers)
        case["material"] = dict(case["material"], n_layers=len(layers))   # the count of the smeared (linear) law agrees
    if "analysis" in case:                                       # path following and crack band (fesolver/nonlinear.py, 28 Nov 2026)
        if getattr(solver, "control", "displacement") != "displacement":
            case["analysis"]["control"] = solver.control
        if getattr(solver, "band", "element") != "element":
            case["analysis"]["band"] = solver.band
    return case


def describe(d: Design) -> dict:
    """The measured row of a valid design; raises InvalidDesign otherwise."""
    try:
        mod, s = solid_of(d)
    except Exception as e:                                  # the package raises on a module it cannot build
        raise InvalidDesign(f"{type(e).__name__}: {e}") from e
    area, vol, span = flat_area_volume_span(d)
    X = np.asarray(s["X"], float)
    P = corner_points(mod)
    return dict(d.row(), area_m2=area, volume_l=vol, span_m=span, solid_volume_l=float(s["volume"]) * 1e-6,
                L_x=float(np.ptp(X[:, 0])), L_y=float(np.ptp(X[:, 1])), L_z=float(np.ptp(X[:, 2])),
                y_H=float(P["H"][1]))
