"""Predefined simulations of the structural page: the modules and assemblies that were tested or modelled, ready to solve
(user, 16 Nov 2026: "did you set the WB1.0 and WB2.0 ... as predefined simulations? so i can analyse it directly").

Every preset is a case of ``fesolver.run`` / ``fesolver.nlrun`` built from the geometry of the package, so the lines and
facets it names are found on the solids of these parameters, not typed. The material is given twice: in the keys of the
page (``material``: E_c, f_ct, ...) and, for a nonlinear law, in the keys of nlrun (``analysis``: E, f_t, ...), so the
same JSON opens on the page and runs from the command line. The sources of every number are in ``SOURCES``.

  wb10_module    WB1.0, test of one module (FOLD-S-24, specimens WB301, WB303, WB304; F-w at LVDT A): the geometry of the ATENA
                 deck WB1.0/wb_module.gid: the TMS module of the measured parameters (WB1.0.stp, the box of the deck to 0.1 mm)
                 and its web along x in the central valley, 15 mm thick, top flat at z 144.6 (the deck's web, reproduced to
                 0.0001 L), a solid of its own bonded to the upper facets, plain concrete. The supports and the load of the deck:
                 the support lines y = +-286.4 on the lower facets (vertical, u_z = 0: the deck's inclined rollers cannot be
                 written as x, y, z or n, and the vertical supports reproduce ATENA's own monitors, outputs/wb10_module.py), the
                 valley bottom held in x and y (the deck holds the two points (+-71.5, 0, 0)); u_z = -12 mm on the deck's load
                 line y = 0: on the web top (its faces, the plate covers the 15 mm) and, the ridge being an edge, on four lines 2.7 mm beside the ridges
                 (|x| 165 to 350). Concrete and rovings of the deck. The module of the package has 0.2 L (1.8 %) more concrete
                 than the deck's at the lateral facets near the ends (the deck's ridge ends of the STEP), not modelled.
  wb20_module    WB2.0, one module (E), no web (user, 16 Nov 2026), with the supports and the load of the ATENA deck of the WCCM
                 run 000 (the WB2.0 module, atena/WCCM2026_runs): the support lines y = +-342.65 on the lower facets fixed in x,
                 y, z, and u_z on the four facets of the load band (z 84.27, |y| <= 20, |x| >= 80.03), 30 steps of 0.6 mm.
                 The WB2.0 module alone has no neighbour and so no bolt holes: TMSE. Concrete and rovings of the final
                 calibration of the LC3 coupons (on the tension coupons only, coupon_jobs.DEFAULTS); its crack spacing law
                 belongs to the coupons and is not used on the module.
  coupon_tension, coupon_bending
                 the coupons of the calibration with the final calibrated parameters (coupon_jobs.DEFAULTS), both laws, run
                 by coupon_jobs and exported to simulations/coupon_<kind>_<law>: the preset opens the run, the geometry
                 of a coupon is not a module.

    python -m fesolver.presets        # writes cases/predefined/<name>.json
"""
from __future__ import annotations

import math
import json
from pathlib import Path

import numpy as np

from .geometry import assembly_solids, build_module, locate_line, resolve_instructions

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "cases" / "predefined"

WB10 = dict(a=250.0, b=403.75, c=161.25, e_x=71.5, e_y=0.0, gamma=0.583, h=15.0)       # WB1.0.stp, presets/WB1.0.json
WB20 = dict(a=120.0, b=330.0, c=120.0 / (1.0 + math.sin(0.524)), e_x=40.0, e_y=20.0, gamma=0.524, h=15.0)   # WB2.0/wb20_parameters.json
# c = c_flat(a, gamma) = a / (1 + sin gamma) = 79.981 mm, not the recorded 80 mm (user, 29 Nov 2026: "use the c that match exactly",
# "use the c_flat"): with c = 80 the WB2.0 module is 0.019 mm off flat, every placement of the assembly turns the vertical by 0.006 deg
# and drops 0.02 mm, and the conforming joint (the standard for assemblies) cannot share one plan; the record keeps the built 80

#: WB1.0 deck (wb_module.inp): concrete E, nu, f_t, f_c, G_F; rovings 1.85 mm2 (y, warp) and 0.67 mm2 (x, weft), E_r, f_ru
MAT_WB10 = dict(E_c=24000.0, nu_c=0.2, rho_c=2.4e-6, f_ct=2.03, f_c=68.2, G_F=0.142, E_r=123880.0, f_ru=1150.0,
                A_warp=1.85, A_weft=0.67, l_x=12.7, l_y=12.7, n_layers=2, include=True)
#: rovings of the coupons; the concrete and E_r, f_ru come from coupon_jobs.DEFAULTS (wb20_material)
MAT_WB20 = dict(E_c=33500.0, nu_c=0.2, rho_c=2.4e-6, f_ct=4.45, f_c=89.5, G_F=0.95, E_r=110000.0, f_ru=1578.6,
                A_warp=1.85, A_weft=0.67, l_x=12.7, l_y=12.7, n_layers=1, include=True)
WEB_WB10 = dict(t_xz=15.0, z_top=144.6)
LAW_TAG = {"c2": "Cem2", "m7": "M7", "linear": "linear"}                             # the run is named after the model and its law                                                  # the web of the deck wb_module.gid

SOURCES = {
    "wb10_module_quarter_tailored": "as wb10_module_quarter; mesh: fesolver/tailored_mesh.py (28 Nov 2026)",
    "wb20_module_tailored": "as wb20_module; mesh: fesolver/tailored_mesh.py (28 Nov 2026)",
    "wb10_assembly_Lprofile": "as wb10_assembly; supports: the outer bottom edges of the last row of E modules, pinned (user, 28 Nov 2026)",
    "wb10_assembly": "geometry WB1.0.stp and wb10_parameters.json (the measured neighbour), fesolver/real_assembly.py; test setup 90_Papers/01_JP_Design/nc_review (make_test_setup.py); tests 09_Experimental/WB1.0/Assembly WB_1, WB_2",
    "coupon_tension": "coupon_jobs.DEFAULTS (outputs/tension_calibration.py), runs in calibration/WB2.0-LC3/coupon_jobs/",
    "coupon_bending": "coupon_jobs.DEFAULTS (outputs/tension_calibration.py), runs in calibration/WB2.0-LC3/coupon_jobs/",
    "wb10_module": "geometry WB1.0.stp and the web of the ATENA deck 10_Modeling/WB1.0/wb_module.gid; supports, load, concrete and rovings: the deck; "
                   "tests FOLD-S-24 WB301/303/304 (F_R 29.9-31.1 kN at w_R 6.9-10.8 mm)",
    "wb20_module": "geometry WB2.0/wb20_parameters.json; supports and load: ATENA deck WCCM run 000; material: final calibration of the LC3 coupons (coupon_jobs.DEFAULTS)",
}


def _solids(kind, params, assembly):
    return assembly_solids(build_module(params), kind, resolve_instructions(assembly))


def _vertex(solid, p, tol=0.05):
    X = np.asarray(solid["X"], float); d = np.linalg.norm(X - np.asarray(p, float), axis=1); i = int(np.argmin(d))
    if d[i] > tol:
        raise ValueError(f"no vertex of module {solid['index']} at {p} (nearest {d[i]:.2f} mm)")
    return i


def _lines(solids, p0, p1, tol=3.0):
    return [[int(m), int(f), np.round(a, 4).tolist(), np.round(b, 4).tolist()] for m, f, a, b in locate_line(solids, p0, p1, tol=tol)]


def _analysis(mat, law, n_steps, set_=""):
    """The analysis entry in nlrun's keys (the page writes the same from its inputs)."""
    a = dict(law=law, n_steps=n_steps, tol=0.05, max_iter=40, piece=10, rupture=True, set=set_)
    if law != "linear":
        a.update(E=mat["E_c"], nu=mat["nu_c"], f_t=mat["f_ct"], f_c=mat["f_c"], G_F=mat["G_F"], E_r=mat["E_r"], f_ru=mat["f_ru"],
                 A_warp=mat["A_warp"], A_weft=mat["A_weft"])
    return a


def wb20_material():
    """The final calibration of the LC3 coupons: the common set of both laws on the tension coupons only (coupon_jobs.DEFAULTS,
    outputs/tension_calibration.py); bending is its blind validation."""
    from .coupon_jobs import DEFAULTS as D
    mat = dict(MAT_WB20, E_c=D["E"], f_ct=D["f_t"], f_c=D["f_c"], G_F=D["G_F"], E_r=D["E_r"], f_ru=D["f_ru"])
    return mat, "LC3 coupons, final calibration (tension only, common set of both laws)"


def wb10_module(law="c2"):
    kind, asm = "TMS", []
    s, web = assembly_solids(build_module(WB10), kind, resolve_instructions(asm), web=WEB_WB10)
    sup = []
    for y in (286.4, -286.4):                                              # deck: lines y = +-286.4, z 101.3, x -259.6 to 259.6
        for m, f, a, b in _lines([s], (-259.6, y, 101.3), (259.6, y, 101.3), tol=2.0):
            assert s["normals"][f][2] < 0, "the support line must lie on a lower facet"
            sup.append(dict(module=m, facet=f, line=[a, b], directions=["z"]))
    v = [_vertex(s, (x, 0.0, 0.0)) for x in (-71.5, 0.0, 71.5)]           # the valley bottom, held in x and y
    sup += [dict(module=0, edge=[v[0], v[1]], directions=["x", "y"]), dict(module=0, edge=[v[1], v[2]], directions=["x", "y"])]
    z_r = max(np.asarray(s["X"])[:, 2])                                    # the ridges at y = 0
    lines = []
    for y in (2.7, -2.7):
        for x0, x1 in ((165.0, 350.0), (-350.0, -165.0)):
            lines += _lines([s], (x0, y, z_r - 0.9), (x1, y, z_r - 0.9))
    assert len(lines) == 4, lines
    Xw = np.asarray(web["X"])                                              # the web top: the plate covers its 15 mm (the deck loads its line y = 0)
    top = [[web["index"], fi] for fi, f in enumerate(web["faces"]) if web["normals"][fi][2] > 0.999 and np.allclose(Xw[f, 2], WEB_WB10["z_top"], atol=1e-6)]
    assert top, "no top face on the web"
    mat = dict(MAT_WB10)
    return dict(name="WB1.0_module_" + LAW_TAG[law], kind=kind, parameters=dict(WB10), assembly=asm, web=dict(WEB_WB10), mesh_size=20.0, tie="nts", self_weight=True,
                material=mat, supports=sup,
                loads=[dict(type="displacement", u=[0, 0, -12.0], directions=["z"], facets=top, edges=[], lines=lines, scale="f_ct")],
                analysis=_analysis(mat, law, 30, "WB1.0 ATENA deck"))


def wb10_module_quarter(law="c2"):
    """wb10_module on its quarter x >= 0, y >= 0 (user, 25 Nov 2026: "I want the perfect module, not an imperfect one, to break
    the symmetry, you can run a quarter symmetry on the single module"): the perfect geometry, the same deck supports and load
    where they fall in the quarter (support line y = 286.4 for x 0 to 259.6, the valley edge 0 to 71.5 held in x and y, the ridge
    line x 165 to 350 at y = 2.7, the web top), u_x = 0 on every facet in x = 0 and u_y = 0 on every facet in y = 0 (module and
    web), the curve the reaction times 4 (``symmetry.factor``). The quarter keeps the deformation symmetric: the four cracks
    the full module opens at once stay one crack here, so its bifurcation into a non-symmetric mode is left out."""
    from .real_assembly import module_quarter_solids
    kind = "TMS"
    s, web = module_quarter_solids(build_module(WB10), kind, WEB_WB10)
    sup = []
    for m, f, a, b in _lines([s], (0.0, 286.4, 101.3), (259.6, 286.4, 101.3), tol=2.0):
        assert s["normals"][f][2] < 0, "the support line must lie on a lower facet"
        sup.append(dict(module=m, facet=f, line=[a, b], directions=["z"]))
    v = [_vertex(s, (x, 0.0, 0.0)) for x in (0.0, 71.5)]
    sup.append(dict(module=0, edge=[v[0], v[1]], directions=["x", "y"]))
    n_sym = 0
    for q in (s, web):
        Xq = np.asarray(q["X"])
        for fi, n in enumerate(q["normals"]):
            for ax, d in ((0, "x"), (1, "y")):
                if abs(abs(n[ax]) - 1.0) < 1e-6 and np.allclose(Xq[q["faces"][fi], ax], 0.0, atol=0.05):
                    sup.append(dict(module=int(q["index"]), facet=int(fi), directions=[d], symmetry=True)); n_sym += 1
    z_r = max(np.asarray(s["X"])[:, 2])
    lines = _lines([s], (165.0, 2.7, z_r - 0.9), (350.0, 2.7, z_r - 0.9), tol=1.0)   # not the cut face y = 0, 2.7 mm away
    assert len(lines) == 1, lines
    Xw = np.asarray(web["X"])
    top = [[web["index"], fi] for fi, f in enumerate(web["faces"]) if web["normals"][fi][2] > 0.999 and np.allclose(Xw[f, 2], WEB_WB10["z_top"], atol=1e-6)]
    assert top and n_sym, (top, n_sym)
    mat = dict(MAT_WB10)
    return dict(name="WB1.0_module_quarter_" + LAW_TAG[law], kind=kind, parameters=dict(WB10), assembly=[], module_quarter=True, web=dict(WEB_WB10),
                symmetry=dict(x=0.0, y=0.0, factor=4), mesh_size=20.0, tie="nts", self_weight=True, material=mat, supports=sup,
                loads=[dict(type="displacement", u=[0, 0, -12.0], directions=["z"], facets=top, edges=[], lines=lines, scale="f_ct")],
                analysis=_analysis(mat, law, 30, "WB1.0 ATENA deck"), facts=dict(symmetry_facets=n_sym))


def wb20_module(law="c2"):
    kind, asm = "TMSE", []
    (s,) = _solids(kind, WB20, asm)
    X = np.asarray(s["X"])
    sup = []
    for y in (342.652, -342.652):                                          # deck: lines y = +-342.652, z 69.25, x -160 to 160
        for m, f, a, b in _lines([s], (-160.0, y, 69.25), (160.0, y, 69.25), tol=1.0):
            assert s["normals"][f][2] < 0, "the support line must lie on a lower facet"
            sup.append(dict(module=m, facet=f, line=[a, b], directions=["x", "y", "z"]))
    band = [[0, fi] for fi, f in enumerate(s["faces"]) if all(abs(X[i, 2] - 84.266) < 0.05 and abs(X[i, 1]) <= 20.01 and abs(X[i, 0]) >= 80.0 for i in f)]
    assert len(band) == 4, band                                            # deck: band z 84.266, |y| <= 20, |x| >= 80.028
    l_e = 22.5                                                             # the deck's mesh of run 000 (wccm_run000.py)
    mat, label = wb20_material()
    return dict(name="WB2.0_module_" + LAW_TAG[law], kind=kind, parameters=dict(WB20), assembly=asm, mesh_size=l_e, tie="nts", self_weight=True,
                material=mat, supports=sup,
                loads=[dict(type="displacement", u=[0, 0, -18.0], directions=["z"], facets=band, edges=[], scale="f_ct")],
                analysis=_analysis(mat, law, 30, label))



REAL_WB10 = dict(t_pad=8.0, web_top=144.6, quarter=True)                       # the tested stacking (fesolver.real_assembly), a quarter of it
F_P_WB10 = 5000.0      # N per bolt: the torque of the test is not recorded; an M10 tightened with a spanner, about 10 Nm, F = T / (0.2 d) = 5 kN
                       # (user, 17 Nov 2026: "what is missing maybe is the pre-stressing in the bolts")


def _underside_lines(S, x0, x1, y, roles=("corner", "centre", "boundary")):
    """The line y = const, x0..x1 on the undersides of the pieces: one piece per facet it crosses, lifted onto the facet plane."""
    from shapely.geometry import LineString, Polygon
    out = []
    for s in S:
        if s.get("role") not in roles:
            continue
        X = np.asarray(s["X"])
        for fi, (f, n, c) in enumerate(zip(s["faces"], s["normals"], s["centroids"])):
            if n[2] > -0.3:
                continue
            seg = Polygon(X[f][:, :2]).buffer(0).intersection(LineString([(x0, y), (x1, y)]))
            for g in ([seg] if seg.geom_type == "LineString" else list(getattr(seg, "geoms", []))):
                if g.is_empty or g.length < 5.0:
                    continue
                (ax, ay), (bx, by) = g.coords[0], g.coords[-1]
                z = lambda x, yy: c[2] - (n[0] * (x - c[0]) + n[1] * (yy - c[1])) / n[2]          # noqa: E731
                out.append([int(s["index"]), int(fi), [round(ax, 4), round(ay, 4), round(z(ax, ay), 4)], [round(bx, 4), round(by, 4), round(z(bx, by), 4)]])
    def lower_than(t, u):                                                     # t lies below u where their x ranges overlap
        lo, hi = max(min(t[2][0], t[3][0]), min(u[2][0], u[3][0])), min(max(t[2][0], t[3][0]), max(u[2][0], u[3][0]))
        if hi - lo < 1.0:
            return False
        zt = lambda q, x: q[2][2] + (q[3][2] - q[2][2]) * (x - q[2][0]) / ((q[3][0] - q[2][0]) or 1.0)     # noqa: E731
        return zt(t, 0.5 * (lo + hi)) < zt(u, 0.5 * (lo + hi)) - 1.0
    out = [u for u in out if not any(lower_than(t, u) for t in out if t is not u)]   # the plate bears on the lowest underside only
    z0 = min(min(u[2][2], u[3][2]) for u in out) if out else 0.0
    return [u for u in out if max(u[2][2], u[3][2]) < z0 + 10.0]                       # and on the plane of the trapezoid, not on a steeper facet beside it


def wb10_assembly(law="c2", quarter=True, F_p=F_P_WB10, stacking="package", mesh_size=30.0, load="webs", load_band=20.0, bolt_model="discrete", d_head=30.0):
    """WB1.0, the assembly tests WB_1 and WB_2: the 2 x 2 assembly with the tested stacking (real lattice, 8 mm pads, webs of
    every piece), a line support along x under the outer trapezoids on each support axis (a band of 50 mm, the bearing plate) (y = centre +- 750, x = column axis
    +- 301, the bearing plates of the rig), and the load imposed on the web tops of the middle row (the centre module and its
    two half pieces), where the beam lay on its mortar bed (user, 16 Nov 2026: "you dont need to model the rig, you can do a
    line load and line support"). The corner modules rest on the pads in frictionless contact, each pad held by its two bolts,
    pretensioned by F_p.

    quarter (default; user, 17 Nov 2026: "simulate a quarter of it with symmetric boundary conditions, so it runs in a 1/4 of
    the time"): the quarter x >= x_c, y >= y_c (real_assembly.build), u_x = 0 on every facet in the plane x = x_c and u_y = 0
    on every facet in y = y_c, the support line y_c + 750 on z (both lines are rollers then); the curve is its reaction times
    4 (``symmetry.factor``). Without quarter: the whole assembly, pinned at y_c - 750 and a roller at y_c + 750.

    stacking "package" (user, 18 Nov 2026: "remove the pad, and use the extruded version with h, so the module is
    compatible"): the TMSB sheets extruded by h along z at the package's lattice, the corner modules directly on the lower
    pieces (no pad), one conforming mesh of all bodies (mesh.mesh_conforming); the name gets "_nopad".

    load "line" (user, 18 Nov 2026: "the load should be continuous along the module width in the middle"): besides the web
    tops, the imposed displacement also on the ridges of the middle row where they cross the midspan line y = y_c (the
    mortar bed under the beam along the whole width), the nodes within load_band / 2 of that line; the name gets "_line".

    bolt_model "discrete" (default since 19 Nov 2026, nlrun.bolt_config): M10 shanks from the head to the nut, the hole = the
    bolt, the head and the nut on the washer circle d_head (30 mm, imprinted in the mesh), all one-sided interface rows;
    "beam": the stiffer model before (a rigid section per plate, the name gets "_beambolts")."""
    from . import real_assembly as ra
    real = dict(REAL_WB10, quarter=bool(quarter), **({"stacking": "package", "t_pad": 0.0} if stacking == "package" else {}))
    kind = "TMSB" if stacking == "package" else "TMS"
    R = ra.build(WB10, grid={"n_x": 2, "n_y": 2}, t_pad=real["t_pad"], web_top=real["web_top"], kind=kind, quarter=real["quarter"], stacking=stacking)
    S = R["solids"]
    X = np.vstack([q["X"] for q in S if q["role"] in ("corner", "centre", "boundary")])
    sym = R.get("symmetry")
    y_c = sym["y"] if sym else 0.5 * (X[:, 1].min() + X[:, 1].max())
    cols = sorted({round(float(q["transform"][1][0]), 1) for q in S if q["role"] == "corner"})
    sup = []
    lines = ((y_c + 750.0, ["z"]),) if sym else ((y_c - 750.0, ["x", "y", "z"]), (y_c + 750.0, ["z"]))
    for y_s, dirs in lines:
        for xa in cols:
            for m, f, a, b in _underside_lines(S, xa - 301.0, xa + 301.0, y_s):
                sup.append(dict(module=m, facet=f, line=[a, b], directions=dirs, band=50.0))     # the bearing plate: 50 mm across the facet
    n_sym = 0
    if sym:                                                                    # the mid-planes: every facet lying in them, normal displacement zero
        for q in S:
            for fi, n in enumerate(q["normals"]):
                for ax, d in ((0, "x"), (1, "y")):
                    if abs(abs(n[ax]) - 1.0) < 1e-6 and np.allclose(np.asarray(q["X"])[q["faces"][fi], ax], sym[d], atol=0.05):
                        sup.append(dict(module=int(q["index"]), facet=int(fi), directions=[d], symmetry=True)); n_sym += 1
    row = {q["index"] for q in S if q["role"] in ("centre", "boundary") and abs(float(q["transform"][1][1]) - y_c) < 1.0}
    top = [[w["index"], fi] for w in S if w["role"] == "web" and w["of"] in row for fi, (f, n) in enumerate(zip(w["faces"], w["normals"]))
           if n[2] > 0.999 and np.allclose(np.asarray(w["X"])[f, 2], np.asarray(w["X"])[f, 2].max(), atol=1e-6)]
    assert sup and top and (n_sym or not sym), (len(sup), len(top), n_sym)
    mat = dict(MAT_WB10)
    an = _analysis(mat, law, 80, "WB1.0 ATENA deck"); an.update(piece=20, stop_after=8, tol=0.01, max_iter=60)   # 1 %: at 5 % the reaction overshoots and drops back (the quarter F is x 4)
    lines = []
    if load == "line":                                                         # the ridges of the middle row on the midspan line
        z_top = max(float(np.asarray(q["X"])[:, 2].max()) for q in S if q["index"] in row)
        for q in S:
            if q["index"] not in row:
                continue
            Xq = np.asarray(q["X"])
            for fi, (f, n) in enumerate(zip(q["faces"], q["normals"])):
                P = Xq[f]; on = P[np.abs(P[:, 1] - y_c) < 0.05]
                if n[2] > 0.5 and len(on) >= 2 and np.all(np.abs(on[:, 2] - z_top) < 1.0):
                    a, b = on[np.argmin(on[:, 0])], on[np.argmax(on[:, 0])]
                    lines.append([int(q["index"]), int(fi), a.tolist(), b.tolist()])
        assert lines, "no ridge of the middle row on the midspan line"
    elif load != "webs":
        raise ValueError(f"load {load!r}: 'webs' or 'line'")
    loads = [dict(type="displacement", u=[0, 0, -40.0], directions=["z"], facets=top, edges=[], lines=lines, scale="f_ct", **({"band": float(load_band)} if lines else {}))]
    if F_p:
        loads.append(dict(type="pretension", F_p=float(F_p)))
    return dict(name="WB1.0_assembly" + ("_quarter" if sym else "") + ("_nopad" if stacking == "package" else "") + ("_line" if load == "line" else "") + ("_beambolts" if bolt_model == "beam" else "") + "_" + LAW_TAG[law], kind=kind,
                parameters=dict(WB10), assembly={"n_x": 2, "n_y": 2}, real=real, symmetry=sym, mesh_size=float(mesh_size), tie="contact", self_weight=True, material=mat, supports=sup, loads=loads, analysis=an,
                bolt=dict(model=bolt_model, d_b=10.0, **({"d_head": float(d_head)} if bolt_model == "discrete" else {})),
                facts=dict(lattice_scale=R["lattice_scale"], dz_corner=round(R["dz_corner"], 3), pads=sum(q["role"] == "pad" for q in S), webs=sum(q["role"] == "web" for q in S),
                           support_lines=sum(not e.get("symmetry") for e in sup), symmetry_facets=n_sym, load_facets=len(top), load_lines=len(lines), y_c=round(y_c, 2), columns=cols, F_p=F_p))


def wb10_assembly_Lprofile(law="c2", quarter=True, **kw):
    """wb10_assembly on L-profiles (user, 28 Nov 2026: "an assembly quarter of WB1.0, but with the supports not in the normal of the facet,
    but as if the structure was supported at its most outter edges on top of an L-profile? bloking xyz movement, but allowing rotation").

    The bearing strips under the outer trapezoids go; the assembly rests instead on the E modules of the last row at each end of the span
    (user, same day: "you need to select the it on the module under, not the one on top, it would be the last row of E modules and support
    on the E edges"): the edges of those E modules at their outer end (largest y; smallest y too for the whole assembly) on their lowest
    level (smallest z), the bottom strips where the module would sit on the horizontal leg of an L-profile across x. Every node of these
    edges is held in x, y and z; a line of solid nodes held in all three directions still turns about the line, so the support is a pin.
    The quarter keeps only its outer end (the other end is the mirror). Everything else (stacking, bolts, interface, symmetry planes,
    load on the web tops, material, mesh) is wb10_assembly, so the two differ only by the
    supports. Not run yet (user: "dont run them, just build and add them, so I can check the boundary conditions first")."""
    from . import real_assembly as ra
    from .constraints import edge_facets
    c = wb10_assembly(law=law, quarter=quarter, **kw)
    real = c["real"]
    S = ra.build(WB10, grid={"n_x": 2, "n_y": 2}, t_pad=real["t_pad"], web_top=real["web_top"], kind=c["kind"], quarter=real["quarter"],
                 stacking=real.get("stacking", "real"))["solids"]
    P = [q for q in S if q.get("type") == "E"]                              # the E modules (the boundary pieces lie on top of them)
    Y = [np.asarray(q["X"], float)[:, 1] for q in P]
    y_hi, y_lo = max(y.max() for y in Y), min(y.min() for y in Y)
    ends = [y_hi] + ([] if c.get("symmetry") else [y_lo])
    tol = 1.0
    pins, seen = [], set()
    for q in P:
        Xq = np.asarray(q["X"], float)
        z_low = float(Xq[:, 2].min())
        for f in q["faces"]:
            for k in range(len(f)):
                a, b = sorted((int(f[k]), int(f[(k + 1) % len(f)])))
                key = (int(q["index"]), a, b)
                if key in seen:
                    continue
                for y_end in ends:
                    if all(abs(Xq[v, 1] - y_end) < tol and abs(Xq[v, 2] - z_low) < tol for v in (a, b)):
                        seen.add(key)
                        pins.append(dict(module=int(q["index"]), edge=[a, b], facet=int(edge_facets(q, a, b)[0]), directions=["x", "y", "z"],
                                         label="outer bottom edge of the last E row pinned (L-profile)"))
    assert pins, "no edge of an E module at the span ends on its lowest level"
    c.update(name=c["name"].replace("WB1.0_assembly", "WB1.0_assembly_Lprofile", 1),
             supports=pins + [e for e in c["supports"] if e.get("symmetry")])
    c["facts"].update(support_lines=0, support_edges=len(pins), support_edge_length=round(sum(
        float(np.linalg.norm(np.subtract(*[np.asarray(next(q for q in P if q["index"] == e["module"])["X"])[v] for v in e["edge"]]))) for e in pins), 1))
    return c


COUPON_RUNS = {k: {"c2": f"coupon_{k}_Cem2", "m7": f"coupon_{k}_M7"} for k in ("tension", "bending")}


def coupon(kind):
    from .coupon_jobs import DEFAULTS as D, ELEMENTS
    return dict(name=f"coupon_{kind}", coupon=kind, runs=COUPON_RUNS[kind], law="c2",
                parameters={k: D[k] for k in ("E", "f_c", "f_t", "G_F", "E_r", "f_ru", "s_T", "G_c")}, element=ELEMENTS[D["element"]][0])


def tailored(base):
    """The case of ``base`` on the tailored mesh (fesolver/tailored_mesh.py, user 28 Nov 2026): Hex27, wedge tips, node planes at the
    textile layers, l_e a whole multiple of the roving spacing (the case's mesh_size snapped by the profile)."""
    def fn():
        c = base()
        c.update(mesh_profile="tailored", name=c["name"] + "_tailored")
        return c
    return fn


PRESETS = {
    "wb10_module": (wb10_module, "WB1.0 · one module with its web, test FOLD-S-24",
                    "TMS module and its web (15 mm, top z 144.6) as in the ATENA deck, the deck's supports and plate load on the web top and the ridges, Cementitious2, 30 steps to 12 mm"),
    "wb20_module": (wb20_module, "WB2.0 · one module, ATENA deck WCCM run 000",
                    "TMSE module alone (no web), support lines and load band of the deck, final LC3 calibration, Cementitious2, 30 steps to 18 mm"),
    "wb10_assembly": (wb10_assembly, "WB1.0 · 2 × 2 assembly as tested (WB_1, WB_2), quarter",
                      "the tested stacking: real lattice (534.1 x 450.0), 8 mm pads, webs of every piece, corner modules in contact on the pads, bolts pretensioned 5 kN; a quarter with symmetry on both mid-planes (F times 4); line support under the outer trapezoid, line load on the web tops of the middle row; WB1.0 deck material."),
    "wb10_assembly_Lprofile": (wb10_assembly_Lprofile, "WB1.0 · 2 × 2 assembly on L-profiles (last E row pinned at its outer bottom edges), quarter",
                               "wb10_assembly with the bearing strips replaced by the outer bottom edges of the E modules of the last row, held in x, y, z and free to "
                               "rotate (an L-profile under the end); stacking, bolts, load on the web tops and material as wb10_assembly. Not run yet."),
    "wb10_module_quarter_tailored": (tailored(wb10_module_quarter), "WB1.0 · module quarter, tailored Hex27 mesh",
                                     "the perfect module quarter with its web on the tailored mesh: Hex27, wedge tips, node planes at the textile layer, "
                                     "l_e 25.4 mm (2 x the roving spacing), Cementitious2, 30 steps to 12 mm"),
    "wb20_module_tailored": (tailored(wb20_module), "WB2.0 · one module, tailored Hex27 mesh",
                             "the WCCM run 000 module on the tailored mesh: Hex27, wedge tips, node planes at the textile layer, l_e 25.4 mm "
                             "(2 x the roving spacing), Cementitious2, 30 steps to 18 mm"),
    "coupon_tension": (lambda: coupon("tension"), "Coupon · tension, final calibration",
                       "the tension coupon with the final calibrated parameters, Cementitious2 or M7 by the model of the Material tab: opens the finished run"),
    "coupon_bending": (lambda: coupon("bending"), "Coupon · three-point bending, final calibration",
                       "the bending coupon with the final calibrated parameters (blind validation), Cementitious2 or M7 by the model of the Material tab: opens the finished run"),
}


def catalogue():
    return [dict(name=k, title=t, note=n, source=SOURCES[k]) for k, (_, t, n) in PRESETS.items()]


def case(name):
    if name not in PRESETS:
        raise KeyError(f"no predefined case {name!r}: {', '.join(PRESETS)}")
    fn, title, note = PRESETS[name]
    c = fn(); c.update(preset=name, title=title, note=note, source=SOURCES[name])
    return c


def write_all(out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    for k in PRESETS:
        (out / f"{k}.json").write_text(json.dumps(case(k), indent=1), encoding="utf-8")
        print("wrote", out / f"{k}.json")


if __name__ == "__main__":
    write_all()
