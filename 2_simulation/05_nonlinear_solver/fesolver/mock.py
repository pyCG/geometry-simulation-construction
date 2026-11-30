"""Mock results for the explorer and the tests, before the solver exists.

The geometry is the real one (the TMSE unit assembly of the ATENA export).
The displacement is a plate-bending shape, a double cosine over the plan of
the assembly with the plate kinematics through the depth, the stresses are
the plate-bending stresses of that shape, scaled so that the largest principal
stress stays below the tensile strength.  Everything a solver run would write
is present with the right names and units, and ``meta.mock`` is true, so the
page says so.
"""
from __future__ import annotations

import argparse
import datetime as _dt

import numpy as np

from .geometry import UNIT, assembly_solids, touching_facets, skin
from .results import Case, Results

#: seed material of the WB1.0 calibration record (ATENA TMSE calibration):
#: E_c and f_ct from the record, nu the ATENA default, rho from the inputs file
MATERIAL = dict(E=23800.0, nu=0.2, rho=2400.0e-9, f_ct=2.3, cls="WB1.0",
                note="E, f_ct: calibration record seed; nu: ATENA default; rho in kg/mm^3")


def _plate_fields(X, w0, E, nu, z0, xc, yc, Lx, Ly):
    """Double-cosine deflection with plate kinematics and the bending stresses."""
    kx, ky = np.pi / Lx, np.pi / Ly
    cx, sx = np.cos(kx * (X[:, 0] - xc)), np.sin(kx * (X[:, 0] - xc))
    cy, sy = np.cos(ky * (X[:, 1] - yc)), np.sin(ky * (X[:, 1] - yc))
    w = -w0 * cx * cy
    wx, wy = w0 * kx * sx * cy, w0 * ky * cx * sy
    wxx, wyy, wxy = w0 * kx * kx * cx * cy, w0 * ky * ky * cx * cy, -w0 * kx * ky * sx * sy
    z = X[:, 2] - z0
    u = np.column_stack([-z * wx, -z * wy, w])
    c = -E / (1 - nu * nu) * z
    sxx, syy, sxy = c * (wxx + nu * wyy), c * (wyy + nu * wxx), -E / (1 + nu) * z * wxy
    m = 0.5 * (sxx + syy)
    r = np.sqrt((0.5 * (sxx - syy)) ** 2 + sxy ** 2)
    s1, s3 = m + r, m - r
    svm = np.sqrt(sxx ** 2 - sxx * syy + syy ** 2 + 3 * sxy ** 2)
    return u, s1, s3, svm


def mock_results(kind="TMSE", instructions=UNIT, mod=None, q=0.005, line_load=10.0):
    """``Results`` for the assembly, two unit cases (plan-area load ``q`` in
    N/mm^2 on the top facets, self-weight) and an edge load of ``line_load``
    N/mm on the ridge edges of module 0 as the third."""
    if mod is None:
        from waterbomb.symmetric.inputs import build_module
        mod = build_module()
    solids = assembly_solids(mod, kind, instructions)
    sk = skin(solids)
    X = sk["nodes"]
    lo, hi = X.min(axis=0), X.max(axis=0)
    xc, yc = 0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])
    Lx, Ly = hi[0] - lo[0], hi[1] - lo[1]
    z0 = 0.5 * (lo[2] + hi[2])
    E, nu = MATERIAL["E"], MATERIAL["nu"]

    # facets: top (loaded) and the lowest horizontal bottom facets (supported);
    # the slit extensions reach below them with vertical walls, which are no support
    tops, downs, plan_area = [], [], 0.0
    for s in solids:
        for fi, (n, a, c) in enumerate(zip(s["normals"], s["areas"], s["centroids"])):
            if n[2] > 0.9:
                tops.append([s["index"], fi])
                plan_area += a * abs(n[2])
            if n[2] < -0.9:
                downs.append((c[2], s["index"], fi))
    z_b = min(z for z, _, _ in downs)
    bottoms = [[m, f] for z, m, f in downs if z < z_b + 0.5 * mod.h]
    supports = [dict(module=m, facet=f, directions=["x", "y", "n"]) for m, f in bottoms]

    F = q * plan_area                                   # resultant of the plan load [N]
    u, s1, s3, svm = _plate_fields(X, 1.0, E, nu, z0, xc, yc, Lx, Ly)
    w0 = 0.85 * MATERIAL["f_ct"] / s1.max()             # unit shape scaled to 85 % of f_ct
    volume = sum(s["volume"] for s in solids)
    G = MATERIAL["rho"] * 9.81 * volume                  # self-weight [N]: kg/mm^3 x m/s^2 x mm^3 = kg m/s^2

    def case(name, desc, factor, loads):
        uu, a, b, c = _plate_fields(X, w0 * factor, E, nu, z0, xc, yc, Lx, Ly)
        mag = np.linalg.norm(uu, axis=1)
        fields = {
            "u_x": dict(values=uu[:, 0], unit="mm", signed=True, label="displacement u_x"),
            "u_y": dict(values=uu[:, 1], unit="mm", signed=True, label="displacement u_y"),
            "u_z": dict(values=uu[:, 2], unit="mm", signed=True, label="displacement u_z"),
            "|u|": dict(values=mag, unit="mm", signed=False, label="total displacement |u|"),
            "sigma_1": dict(values=a, unit="MPa", signed=True, label="largest principal stress σ₁"),
            "sigma_3": dict(values=c, unit="MPa", signed=True, label="smallest principal stress σ₃"),
            "sigma_vM": dict(values=b, unit="MPa", signed=False, label="von Mises stress σᵥᴹ"),
        }
        Fc = F * factor
        w = float(-uu[:, 2].min())
        scalars = [
            dict(name="F", value=Fc / 1000, unit="kN", note="resultant of the applied load"),
            dict(name="w", value=w, unit="mm", note="largest downward deflection"),
            dict(name="K_0", value=(Fc / 1000) / w if w > 0 else float("nan"), unit="kN/mm", note="initial stiffness F/w"),
            dict(name="sigma_1,max", value=float(a.max()), unit="MPa", note="largest principal stress"),
            dict(name="F_cr", value=Fc / 1000 * MATERIAL["f_ct"] / a.max(), unit="kN", note="cracking-load estimate F f_ct/sigma_1,max"),
            dict(name="sum R_z", value=-Fc / 1000, unit="kN", note="sum of the vertical reactions (= -F)"),
            dict(name="residual", value=0.0, unit="-", note="|K u - f| / |f| of the reduced system"),
        ]
        return Case(name, desc, uu, fields, scalars, supports, loads)

    cases = [
        case("plan_load", f"vertical load q = {q * 1000:.1f} kN/m² per plan area on the top facets", 1.0,
             [dict(type="plan_load", q=q, unit="N/mm^2", facets=tops)]),
        case("self_weight", f"self-weight, rho g V = {G / 1000:.2f} kN", G / F,
             [dict(type="self_weight", rho=MATERIAL["rho"], g=9.81, unit="kg/mm^3, m/s^2")]),
        case("edge_load", f"edge load {line_load:.0f} N/mm along the ridge edges of module 0", 0.6,
             [dict(type="edge_load", q=line_load, unit="N/mm", module=0, edges="ridge")]),
    ]
    modules = [dict(index=s["index"], type=s["type"], volume=s["volume"], facets=len(s["faces"])) for s in solids]
    meta = dict(mock=True, kind=kind, instructions=instructions, design=dict(a=mod.a, b=mod.b, c=mod.c, e_x=mod.e_x,
                e_y=mod.e_y, gamma=mod.gamma, h=mod.h), date=_dt.date.today().isoformat(),
                note="MOCK: plate-bending shape on the real geometry, no FE solution")
    return Results(X, sk["node_module"], sk["tris"], sk["tri_module"], sk["tri_facet"], sk["edges"], modules,
                   touching_facets(solids), cases, MATERIAL, meta)


def main(argv=None):
    ap = argparse.ArgumentParser(description="write mock results (and optionally the explorer page)")
    ap.add_argument("-o", "--out", default="outputs/mock_results.json")
    ap.add_argument("--html", default=None, help="also write the explorer page here")
    ap.add_argument("--kind", default="TMSE")
    a = ap.parse_args(argv)
    res = mock_results(a.kind)
    p = res.save(a.out)
    print("wrote", p, f"({len(res.nodes)} nodes, {len(res.tris)} triangles, {len(res.interfaces)} interface pairs)")
    if a.html:
        from .explorer import export_explorer
        export_explorer(res, a.html)
        print("wrote", a.html)


if __name__ == "__main__":
    main()
