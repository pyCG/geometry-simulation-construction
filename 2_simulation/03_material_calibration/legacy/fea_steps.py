"""Steps of notebooks/fea_damage.ipynb: the nonlinear FEA of the WB 2.0 module with cracked concrete and textile,
identified on the tension tests of 04_Materials/WB2.0, checked on its three-point bending tests (nothing fitted to
them) and compared with ATENA (run 005 of the 12_MDO campaign).  Cached in outputs/fea/ (switch RECALCULATE)."""
from __future__ import annotations

import json

import numpy as np

from paths import HERE, OUTPUTS, PHD, fesolver_on_path

fesolver_on_path()
import house_style as hs                                                       # noqa: E402

OUT = OUTPUTS / "fea"
STATE = {}
MATERIALS_DIR = PHD / "04_Materials" / "WB2.0"
#: the coupon of 01_tensile_results.ipynb: 7 rovings of 1.85 mm^2 in 15 x 100 mm, LVDTs over 300 mm; 3PBT span 500 mm
COUPON = dict(A_r=1.85, n_r=7, b=100.0, h=15.0, L=300.0, span=500.0, E_c=23800.0)
TENSION = ("LC3-2", "LC3-3", "LC3-4", "LC3-5")
BENDING = {"LC3-1": "WB2-3PBT-LC3-1.ASC", "LC3-3": "WB2-3PBT-LC3-3.txt", "LC3-5": "WB2-3PBT-LC3-5.txt"}   # the three of the overview
L_E = 30.0                                                                       # element size of coupons and module
#: the controlled elongation of the underside of the 3PBT coupon over the span [mm]
OPENINGS = np.r_[np.arange(0.02, 0.2, 0.02), np.arange(0.2, 1.0, 0.05), np.arange(1.0, 12.0001, 0.1)]
#: Gauss points per tetrahedron: the rule of degree 5 (Walkington), the cracked compression zone of a facet in bending
NGP = 14
#: slip at which the bond reaches tanh(1) = 76 % of tau_b p [mm] (numerical, the bond law is rigid-plastic for s0 -> 0)
S0 = 0.01
#: the tolerances of the ATENA deck of run 005 (5 %, at most 10 iterations), the increment halved at most twice
SOLVER = dict(tol=0.05, max_it=10, min_frac=1 / 4)
#: Eq. (11) at 1e-4, for the tolerance study of Section 7
STRICT = dict(tol=1e-4, max_it=30, min_frac=1 / 8)
#: ATENA run 005 altogether: 30 steps of 0.6 mm, at most 10 iterations, 5 % tolerance, no halving
ATENA_SETTINGS = dict(steps=np.arange(0.6, 18.0001, 0.6), tol=0.05, max_it=10, min_frac=1.0)
#: fracture energy [N/mm], not identified (the tension tests do not fix it, Section 5.3): fib Model Code 2010, Sec. 5.1.5.2,
#: 73 f_cm^0.18 N/m with the cylinder strength f_cm = 68 MPa of damage.MATERIAL, 155.6 rounded to 156 N/m; Eq. (16) with
#: the strongest Weibull element (7.4 MPa) and the largest band of the meshes (28.0 mm) needs more than 0.088
G_F = 0.156
hs.use()


def converged(rows):
    """The steps that reached equilibrium (Eq. (11)); a step that did not converge at the smallest increment is no
    equilibrium state and is left out of the plots."""
    return [r for r in rows if r.get("converged", True)]


def _cached(path, compute, recalculate, minutes):
    if not recalculate and not path.exists():
        raise FileNotFoundError(f"{path.name} is not computed yet (about {minutes} min); set RECALCULATE = True to compute it here")
    return hs.cached(path, compute, recalculate)


# ── the tests ─────────────────────────────────────────────────────────────────────────
def tension_tests():
    """Per test the roving stress F/A_f over the mean LVDT strain up to the force peak, the cracks of the
    multiple-cracking stage (the detection of 01_tensile_results.ipynb) and the features of Eqs. (21) to (25)."""
    import pandas as pd
    from damage_steps import _crack_events
    C = COUPON
    A_c, A_f = C["b"] * C["h"], C["n_r"] * C["A_r"]
    out = {}
    for t in TENSION:
        df = pd.read_csv(MATERIALS_DIR / "Rohdaten" / f"WB2-ZUG-{t}.txt", sep="\t", decimal=",", index_col=False)
        df.columns = [c.strip() for c in df.columns]
        F, u = df["Kraft [kN]"].to_numpy(), df["Weg [mm]"].to_numpy()
        k = int(np.argmax(F))
        F, u = 1000 * F[:k + 1], u[:k + 1]
        eps = -np.mean([df[c].to_numpy()[:k + 1] for c in ("links [mm]", "hinten [mm]", "rechts [mm]")], axis=0) / C["L"]
        ev = _crack_events(F / 1000, u)
        sel = (F >= 0.60 * F[-1]) & (F <= 0.85 * F[-1]) & (np.arange(len(F)) > ev[-1])
        kII, F0 = np.polyfit(eps[sel], F[sel], 1)
        out[t] = dict(eps=eps.tolist(), F=F.tolist(), cracks=[int(i) for i in ev], n=len(ev), F_mc=float(np.median(F[ev])),
                      k_IIb=float(kII), F_0=float(F0), F_max=float(F[-1]), A_c=A_c, A_f=A_f)
    return out


def bending_tests():
    """Force over the deflection (machine stroke) of the three bending tests up to the force peak."""
    import pandas as pd
    out = {}
    for t, f in BENDING.items():
        df = pd.read_csv(MATERIALS_DIR / "Rohdaten" / f, sep="\t", decimal=",", index_col=False)
        df.columns = [c.strip() for c in df.columns]
        F, w = -1000 * df["Kraft [kN]"].to_numpy(), -df["Weg [mm]"].to_numpy()
        k = int(np.argmax(F))
        out[t] = dict(w=w[:k + 1].tolist(), F=F[:k + 1].tolist())
    return out


# ── the identification ─────────────────────────────────────────────────────────────────
def coupon_band():
    """Mean crack band h_c along the warp rovings of the tension coupon (length-weighted), the h_c of Eq. (24)."""
    if "h_c" not in STATE:
        import damage as dm
        from fesolver.mesh import mesh_assembly
        s = dm.coupon_solid(0.0, COUPON["L"])
        mesh = mesh_assembly([s], L_E)
        m = dm.material()
        rov = dm.Rovings.embed(mesh, [s], m, log=lambda *a: None)
        body = dm.Body(mesh, m, rov, log=lambda *a: None)
        warp = rov.A > 1.0
        STATE["h_c"] = float(np.average(body.h_c.reshape(-1, body.ng)[rov.tet[warp], 0], weights=rov.w[warp]))
    return STATE["h_c"]


def identify():
    """The material of the FEA from the tension tests, test by test, then the mean: Eq. (21) f_ct, Eq. (22) tau_b p,
    Eq. (23) E_r, Eq. (24) eps_0, Eq. (25) f_ru."""
    C = COUPON
    T = tension_tests()
    h_c = coupon_band()
    rows = []
    for t, r in T.items():
        A_c, A_f = r["A_c"], r["A_f"]
        rho, A_m = A_f / A_c, (A_c - A_f) / C["n_r"]
        E_r = r["k_IIb"] / A_f
        f_ct = r["F_mc"] / (A_c * (1 + rho * (E_r / C["E_c"] - 1)))
        s = C["L"] / r["n"]
        tp = 1.337 * f_ct * A_m / s                                            # Renyi: 1 / 0.7476 (Kimber and Keer 1982)
        eps0 = (tp * s / (4 * C["A_r"]) - r["F_0"] / A_f) / E_r                  # tension chord between cracks s apart
        rows.append(dict(test=t, n=r["n"], s=s, f_ct=f_ct, tp=tp, E_r=E_r, eps0=eps0, f_ru=r["F_max"] / A_f))
    mean = {k: float(np.mean([r[k] for r in rows])) for k in ("s", "f_ct", "tp", "E_r", "eps0", "f_ru")}
    from scipy import stats
    from scipy.special import gamma
    A_f = C["n_r"] * C["A_r"]; rho = A_f / A_c
    fct_all = np.concatenate([np.array(r["F"])[r["cracks"]] / (A_c * (1 + rho * (mean["E_r"] / C["E_c"] - 1))) for r in T.values()])
    wb_m, _, wb_scale = stats.weibull_min.fit(fct_all, floc=0)                   # the strength of every crack, Eq. (21a)
    return dict(rows=rows, h_c=h_c, wb_m=float(wb_m), wb_scale=float(wb_scale), wb_mean=float(wb_scale * gamma(1 + 1 / wb_m)),
                n_cracks=int(len(fct_all)), **mean)


def material(G_F=G_F):
    """The material of Eqs. (21) to (25) with the fracture energy G_F [N/mm] of fib Model Code 2010 (not identified)."""
    import damage as dm
    P = identify()
    return dm.material(E_c=COUPON["E_c"], f_t=P["wb_mean"], G_F=G_F, E_r=P["E_r"], f_ru=P["f_ru"], A_warp=COUPON["A_r"], A_weft=0.67,
                       bond_slip=dict(tp=P["tp"], A0=COUPON["A_r"], eps0=0.0, s0=S0, step=L_E), ngp=NGP,   # no slack, Sec. 5.1
                       f_t_weibull=dict(m=P["wb_m"], scale=P["wb_scale"], seed=0))   # roving pieces as long as the elements


# ── the coupon FEA ──────────────────────────────────────────────────────────────────────
def _bending_one(G_F):
    import damage as dm
    r = dm.coupon_3pbt_path(material(G_F), openings=OPENINGS, span=COUPON["span"], l_e=L_E, log=print, method="implex", fields=True, **SOLVER)
    _save_fields(r, f"bending_{1000 * G_F:.0f}")
    r.pop("fields")
    return r


def bending_fea_one(G_F, recalculate=False):
    """3PBT coupon FEA for one G_F, the cache named by its value in N/m."""
    return _cached(OUT / f"bending_fea_{1000 * G_F:.0f}.json", lambda: _bending_one(G_F), recalculate, 15)


def bending_fea(recalculate=False):
    """The 3PBT coupon with the material of Section 5.1 and G_F of fib MC2010, the check of the identification."""
    r = bending_fea_one(G_F, recalculate)
    STATE["bending"] = r
    return r


def _tension_fea():
    import damage as dm
    r = dm.coupon_tension_path(material(), np.r_[np.arange(0.005, 0.1, 0.005), np.arange(0.1, 6.0001, 0.1)], L=COUPON["L"],
                               l_e=L_E, log=print, method="implex", fields=True, **SOLVER)
    _save_fields(r, "tension")
    r.pop("fields")
    return r


def tension_fea(recalculate=False):
    r = _cached(OUT / "tension_fea.json", _tension_fea, recalculate, 5)
    STATE["tension"] = r
    return r


# ── the module ──────────────────────────────────────────────────────────────────────────
def _module_fea():
    import damage as dm
    import damage_steps as ds
    A = ds.atena_run()
    m = material()
    reinf = dict(ds.ATENA_REINF)
    r = dm.module_test_path(A["params"], m, reinf, A["supports"], A["band"], A["point"], np.arange(0.3, 20.0001, 0.3), l_e=L_E,
                            log=print, method="implex", fields=True, **SOLVER)
    _save_fields(r, "module")
    r.pop("fields")
    return dict(r, run=A["run"])


def module_fea(recalculate=False):
    r = _cached(OUT / "module_fea.json", _module_fea, recalculate, 60)
    STATE["module"] = r
    return r


def _module_deck_fea(settings=SOLVER):
    """The module with the material of the ATENA deck and perfect bond, 0.3 mm increments and the tolerances
    ``settings`` (SOLVER, STRICT), or ATENA_SETTINGS altogether (with its 0.6 mm increments)."""
    import damage as dm
    import damage_steps as ds
    A = ds.atena_run()
    steps = settings.get("steps", np.arange(0.3, 20.0001, 0.3))
    kw = {k: settings[k] for k in ("tol", "max_it", "min_frac")}
    r = dm.module_test_path(A["params"], dm.material(**ds.ATENA_MAT, ngp=NGP), ds.ATENA_REINF, A["supports"], A["band"], A["point"], steps,
                            l_e=L_E, log=print, method="implex", **kw)
    return dict(r, run=A["run"], tol=kw["tol"])


def module_deck_fea(recalculate=False):
    """FEA of the module with the deck material, the tolerances of Eq. (11)."""
    return _cached(OUT / "module_deck.json", _module_deck_fea, recalculate, 60)


def module_deck_strict(recalculate=False):
    """FEA of the module with the deck material, Eq. (11) at 1e-4 (tolerance study)."""
    return _cached(OUT / "module_deck_fea.json", lambda: _module_deck_fea(STRICT), recalculate, 120)


def module_atena_settings(recalculate=False):
    """FEA of the module with the deck material and the solver settings of ATENA run 005 (a numerical study, no
    model parameter changes)."""
    return _cached(OUT / "module_atena_settings.json", lambda: _module_deck_fea(ATENA_SETTINGS), recalculate, 5)


# ── figures ──────────────────────────────────────────────────────────────────────────────
def section_assumptions_figure():
    """The assumptions of the section, drawn: (a) a facet through its thickness, one ten-node tetrahedron, the rovings
    at mid-depth, the strain linear over the element and the stresses of a cracked facet in bending; (b) a roving along a
    cracked element, the crack in the middle of the band h_c, the roving stress of the tension chord (partial and full
    slip) and the band mean of Eq. (18); (c) the band law of Eq. (19) with the slack eps_0 against perfect bond, all
    with the identified values of Eqs. (21) to (25)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as Poly
    import damage as dm
    import fig_style as fstyle
    P = identify()
    hc, tp, A, E, eps0 = P["h_c"], P["tp"], COUPON["A_r"], P["E_r"], P["eps0"]
    fig = plt.figure(figsize=(6.8, 4.9), layout="constrained")
    top, bot = fig.subfigures(2, 1, height_ratios=[0.8, 1.35])
    ax = top.subplots()
    h, l = 15.0, 12.7
    ax.add_patch(plt.Rectangle((0, 0), 3 * l, h, facecolor="#e8e8e8", edgecolor="black", lw=0.8))
    ax.add_patch(Poly([[1.5, 0], [36.6, 0], [17, h]], closed=True, fill=False, edgecolor="#6e6e6e", lw=0.8, ls="--"))
    for k in range(3):
        ax.plot(l / 2 + k * l, h / 2, "o", color="#d55e00", ms=6)
    ax.annotate("", (-2.5, 0), (-2.5, h), arrowprops=dict(arrowstyle="<->", lw=0.7))
    ax.text(-3.5, h / 2, "$h$ = 15", ha="right", va="center", fontsize=7.5)
    ax.annotate("", (l / 2, -2.5), (l / 2 + l, -2.5), arrowprops=dict(arrowstyle="<->", lw=0.7))
    ax.text(l, -3.2, "12.7", ha="center", va="top", fontsize=7.5)
    ax.text(3 * l / 2, h + 1.5, "section: one TET10 through $h$ (dashed), rovings at $h/2$", ha="center", va="bottom", fontsize=7.5)
    xs = 66.0                                                                     # strain, linear over the element (Eq. (2))
    ax.plot([xs, xs], [-1, h + 1], color="black", lw=0.6)
    ax.add_patch(Poly([[xs, 0], [xs + 9, 0], [xs - 6, h], [xs, h]], closed=True, facecolor="#c9d6e3", edgecolor="black", lw=0.6))
    ax.text(xs - 6, h + 0.4, r"$\varepsilon < 0$", ha="center", va="bottom", fontsize=7.5)
    ax.text(xs + 9, -0.4, r"$\varepsilon > 0$", ha="center", va="top", fontsize=7.5)
    ax.text(xs, h + 4.5, "strain: linear in $z$", ha="center", va="bottom", fontsize=7.5)
    xg, zn = 100.0, 0.6 * h                                                       # stresses of the cracked element (Eqs. (12), (19))
    ax.plot([xg, xg], [-1, h + 1], color="black", lw=0.6)
    ax.add_patch(Poly([[xg, zn], [xg - 8, h], [xg, h]], closed=True, facecolor="#9fb8d0", edgecolor="black", lw=0.6))
    ax.plot([xg - 1, xg + 22], [zn, zn], color="#6e6e6e", lw=0.5, ls=":")
    ax.annotate("", (xg + 12, h / 2), (xg, h / 2), arrowprops=dict(arrowstyle="-|>", lw=1.2, color="#d55e00"))
    ax.text(xg + 13, h / 2, r"$A\sigma_r$", fontsize=7.5, color="#d55e00", va="center")
    ax.text(xg - 8.5, h, r"$\sigma_c$", fontsize=7.5, ha="right", va="center")
    ax.text(xg + 1, 1.0, r"$d \to 1$: no tension", fontsize=7.5, va="bottom")
    ax.text(xg + 6, h + 4.5, "stresses: cracked element", ha="center", va="bottom", fontsize=7.5)
    ax.set_xlim(-14, 136); ax.set_ylim(-7, h + 9); ax.set_aspect("equal"); ax.set_axis_off()
    fstyle.letter(ax, 0, x=0.0, y=0.92)
    axs = bot.subplots(1, 2, gridspec_kw=dict(width_ratios=[1.3, 1]))
    ax = axs[0]
    sb = P["s"]                                                                   # mean crack spacing of the tests
    x = np.linspace(0, sb, 401)
    for xc in (0.0, sb):
        ax.axvline(xc, color="black", lw=1.2)
    for sc, ls in ((0.7 * tp * sb / (2 * A), "--"), (tp * sb / (2 * A) + 500, "-")):
        sig = np.maximum(sc - tp * np.minimum(x, sb - x) / A, 0.0)
        ax.plot(x, sig, color="#d55e00", lw=1.3, ls=ls)
        ax.plot([0, sb], [np.trapezoid(sig, x) / sb] * 2, color="#d55e00", lw=0.8, ls=":")
    pk = tp * sb / (2 * A) + 500
    ax.text(0.5, pk, r"$\sigma_c$", fontsize=7.5, va="bottom")
    ax.text(0.02, 1.0, "crack", transform=ax.transAxes, fontsize=7.5, va="bottom")
    ax.text(0.98, 1.0, "crack", transform=ax.transAxes, fontsize=7.5, va="bottom", ha="right")
    ax.text(sb / 2, 0.42 * pk, r"slope $\tau_b p / A$" + "\ndotted: mean, Eq. (19)", fontsize=7, ha="center", va="center")
    ax.annotate("", (0, -60), (sb, -60), arrowprops=dict(arrowstyle="<->", lw=0.7))
    ax.text(sb / 2, -70, rf"$\bar s$ = {sb:.1f} mm", ha="center", va="top", fontsize=7.5)
    ax.set_xlim(-0.08 * sb, 1.08 * sb); ax.set_ylim(-150, 1.15 * pk)
    ax.set_xlabel("position along the roving $x$ [mm]"); ax.set_ylabel(r"roving stress $\sigma(x)$ [MPa]")
    fstyle.letter(ax, 1, x=-0.2)
    ax = axs[1]
    s0 = S0
    sl = np.linspace(-4 * s0, 8 * s0, 400)
    ax.plot(sl, tp * np.tanh(sl / s0), color="#d55e00", lw=1.4, label=f"Eq. (18), $s_0$ = {s0:g} mm")
    ax.plot([sl[0], 0, 0, sl[-1]], [-tp, -tp, tp, tp], color=fstyle.GREY, lw=1.0, ls=":", label="rigid–plastic")
    ax.axvline(s0, color="black", lw=0.5, ls="--")
    ax.set_xlabel("slip $s$ [mm]"); ax.set_ylabel(r"bond force per length $q$ [N/mm]")
    ax.legend(fontsize=7, frameon=False, loc="center right")
    fstyle.letter(ax, 2, x=-0.3)
    hs.save(fig, OUT / "fig_fea_section_assumptions")
    plt.show()


def identification_figure():
    """The parameters of Eqs. (21) to (25) test by test and their mean."""
    import matplotlib.pyplot as plt
    import fig_style as fstyle
    P = identify()
    keys = (("f_ct", r"$f_{ct}$ [MPa]", 1), ("tp", r"$\tau_bp$ [N/mm]", 1), ("E_r", r"$E_r$ [GPa]", 1e-3), ("eps0", r"$\varepsilon_0$ [%]", 100),
            ("f_ru", r"$f_{ru}$ [MPa]", 1))
    fig, axs = plt.subplots(1, 5, figsize=(6.8, 1.9), layout="constrained")
    for ax, (k, lab, sc) in zip(axs, keys):
        v = [sc * r[k] for r in P["rows"]]
        ax.plot(range(len(v)), v, "o", color="black", ms=4)
        ax.axhline(sc * P[k], color="#d55e00", lw=1.0)
        ax.set_xticks(range(len(v)), [r["test"][-1] for r in P["rows"]], fontsize=7)
        ax.set_title(lab, fontsize=8)
        ax.set_xlim(-0.5, len(v) - 0.5)
        ax.set_ylim(0, 1.25 * max(v))
    axs[0].set_xlabel("tension test LC3-", fontsize=7)
    hs.save(fig, OUT / "fig_fea_identification")
    plt.show()


def _mesh_face_edges(solid, keep):
    """The edges of the surface triangles of the meshed ``solid`` for which keep(X of the 3 corners) holds."""
    from fesolver.mesh import mesh_assembly
    mesh = mesh_assembly([solid], L_E)
    X = mesh.nodes
    segs = []
    for tris in mesh.facet_tris.values():
        Xt = X[tris[:, :3]]
        for t in Xt[keep(Xt)]:
            segs += [t[[0, 1]], t[[1, 2]], t[[2, 0]]]
    return segs


def _dim(ax, a, b, off, text, vertical=False, fs=7):
    """Dimension line from a to b (data coordinates), offset ``off`` normal to it, with its text."""
    (x0, y0), (x1, y1) = a, b
    if vertical:
        ax.annotate("", (x0 + off, y0), (x1 + off, y1), arrowprops=dict(arrowstyle="<->", lw=0.6))
        ax.text(x0 + off * 1.15, 0.5 * (y0 + y1), text, ha="right" if off < 0 else "left", va="center", fontsize=fs)
    else:
        ax.annotate("", (x0, y0 + off), (x1, y1 + off), arrowprops=dict(arrowstyle="<->", lw=0.6))
        ax.text(0.5 * (x0 + x1), y0 + off * 1.25, text, ha="center", va="top" if off < 0 else "bottom", fontsize=fs)


def specimens_figure():
    """The two coupons as computed, with their 30 mm mesh, rovings and boundary conditions: (a) the tension coupon in
    plan, the face x = 0 held, the face x = L moved by delta; (b) its cross-section; (c) the 3PBT coupon in elevation
    (vertical scale x4), pin and roller on the underside, the rigid loading roller under F, the slide o of the right
    support controlled."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    import damage as dm
    import fig_style as fstyle
    C = COUPON
    L, b, h, l = C["L"], C["b"], C["h"], 12.7
    fig = plt.figure(figsize=(6.8, 4.3), layout="constrained")
    top, bot = fig.subfigures(2, 1, height_ratios=[1.0, 1.0])
    ax, axc = top.subplots(1, 2, gridspec_kw=dict(width_ratios=[3.2, 1]))
    s = dm.coupon_solid(0.0, L)
    ax.add_collection(LineCollection([e[:, :2] for e in _mesh_face_edges(s, lambda Xt: (np.abs(Xt[..., 2] - h) < 1e-6).all(axis=1))],
                                     colors="#c8c8c8", lw=0.4))
    ax.add_patch(plt.Rectangle((0, -b / 2), L, b, fill=False, edgecolor="black", lw=0.9))
    for (P, I), col, lw in ((s["X_LR"][h / 2]["warp"], "#d55e00", 1.1), (s["X_LR"][h / 2]["weft"], "#e8a070", 0.5)):
        ax.add_collection(LineCollection([P[[i, j], :2] for i, j in I], colors=col, lw=lw))
    for x0, sgn in ((0.0, -1), (L, 1)):
        ax.add_patch(plt.Rectangle((x0, -b / 2 - 6), sgn * 5, b + 12, facecolor="#9a9a9a", edgecolor="black", lw=0.6))
    ax.text(-9, 0, "$u_x = 0$\nfree across", ha="right", va="center", fontsize=7)
    ax.annotate("", (L + 33, 0), (L + 8, 0), arrowprops=dict(arrowstyle="-|>", lw=1.2, color=fstyle.BLUE))
    ax.text(L + 35, 0, r"$u_x = \delta$" + "\nfree across", ha="left", va="center", fontsize=7, color=fstyle.BLUE)
    _dim(ax, (0, -b / 2), (L, -b / 2), -14, f"$L$ = {L:.0f} mm")
    _dim(ax, (0, -b / 2), (0, b / 2), -78, f"$b$ = {b:.0f}", vertical=True)
    ax.set_xlim(-112, L + 95); ax.set_ylim(-b / 2 - 32, b / 2 + 12); ax.set_aspect("equal"); ax.set_axis_off()
    fstyle.letter(ax, 0, x=0.0, y=0.95)
    axc.add_patch(plt.Rectangle((-b / 2, 0), b, h, facecolor="#e8e8e8", edgecolor="black", lw=0.8))
    yw = (np.arange(C["n_r"]) - (C["n_r"] - 1) / 2) * l
    axc.plot(yw, np.full_like(yw, h / 2), "o", color="#d55e00", ms=3.5)
    _dim(axc, (-b / 2, 0), (-b / 2, h), -6, f"{h:.0f}", vertical=True)
    axc.text(0, -6, "7 warp rovings, 1.85 mm²,\nat $h/2$, every 12.7 mm", ha="center", va="top", fontsize=6.5)
    axc.set_xlim(-b / 2 - 22, b / 2 + 5); axc.set_ylim(-30, h + 8); axc.set_aspect("equal"); axc.set_axis_off()
    fstyle.letter(axc, 1, x=0.0, y=0.95)
    ax = bot.subplots()
    k, sp, ov = 4.0, C["span"], 20.0                                              # vertical scale, span, overhang
    lines = [((x, -b / 2, z), (x, b / 2, z)) for x, z in ((-sp / 2, 0.0), (sp / 2, 0.0), (0.0, h))]
    s3 = dm.split_faces(dm.coupon_solid(-sp / 2 - ov, sp / 2 + ov), lines)
    edges = _mesh_face_edges(s3, lambda Xt: (np.abs(Xt[..., 1] + b / 2) < 1e-6).all(axis=1))
    ax.add_collection(LineCollection([np.c_[e[:, 0], k * e[:, 2]] for e in edges], colors="#c8c8c8", lw=0.4))
    ax.add_patch(plt.Rectangle((-sp / 2 - ov, 0), sp + 2 * ov, k * h, fill=False, edgecolor="black", lw=0.9))
    ax.plot([-sp / 2 - ov + 5, sp / 2 + ov - 5], [k * h / 2] * 2, color="#d55e00", lw=1.1)
    tri = 14.0
    for x, roller in ((-sp / 2, False), (sp / 2, True)):
        ax.add_patch(plt.Polygon([[x, 0], [x - tri / 2, -tri], [x + tri / 2, -tri]], closed=True, facecolor="white", edgecolor="black", lw=0.8))
        if roller:
            for dx in (-4, 4):
                ax.add_patch(plt.Circle((x + dx, -tri - 2.5), 2.2, facecolor="white", edgecolor="black", lw=0.6))
            ax.annotate("", (x + 34, -tri - 6), (x + 6, -tri - 6), arrowprops=dict(arrowstyle="-|>", lw=1.2, color=fstyle.BLUE))
            ax.text(x + 36, -tri - 6, "slide $o$\ncontrolled", ha="left", va="center", fontsize=7, color=fstyle.BLUE)
            ax.text(x, -tri - 14, "$u_z = 0$", ha="center", va="top", fontsize=7)
        else:
            ax.add_patch(plt.Rectangle((x - tri / 2 - 2, -tri - 4), tri + 4, 4, facecolor="#9a9a9a", edgecolor="black", lw=0.5, hatch="////"))
            ax.text(x, -tri - 9, "$u_x = u_z = 0$", ha="center", va="top", fontsize=7)
    ax.add_patch(plt.Circle((0, k * h + 4), 4, facecolor="white", edgecolor="black", lw=0.8))
    ax.annotate("", (0, k * h + 9), (0, k * h + 48), arrowprops=dict(arrowstyle="-|>", lw=1.4, color="black"))
    ax.text(4, k * h + 40, r"$F$, rigid roller, deflection $w$", ha="left", va="center", fontsize=7)
    _dim(ax, (-sp / 2, 0), (sp / 2, 0), -42, f"span {sp:.0f} mm")
    _dim(ax, (sp / 2 + ov, 0), (sp / 2 + ov, k * h), 10, f"$h$ = {h:.0f}", vertical=True)
    ax.text(-sp / 2 - ov, k * h + 6, "elevation, vertical scale ×4, rovings at $h/2$", fontsize=6.5, va="bottom")
    ax.set_xlim(-sp / 2 - ov - 10, sp / 2 + ov + 80); ax.set_ylim(-70, k * h + 55); ax.set_aspect("equal"); ax.set_axis_off()
    fstyle.letter(ax, 2, x=0.0, y=0.92)
    hs.save(fig, OUT / "fig_fea_specimens")
    plt.show()


def tension_figure(recalculate=False):
    """Tension coupon, tests and FEA with the identified material: (a) force over the elongation of the 300 mm gauge,
    (b) roving stress F/A_f over strain."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import fig_style as fstyle
    T = tension_tests()
    R = tension_fea(recalculate)
    C = COUPON
    A_f = C["n_r"] * C["A_r"]
    rows = converged(R["rows"])
    d_f, F_f = np.r_[0, [q["delta"] for q in rows]], np.r_[0, [q["F"] for q in rows]]
    greys = ("black", "#555555", "#888888", "#b0b0b0")
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.9), layout="constrained")
    for k, (t, r) in enumerate(T.items()):
        e = np.array(r["eps"])
        axs[0].plot(C["L"] * e, np.array(r["F"]) / 1000, color=greys[k], lw=0.8)
        axs[1].plot(100 * e, np.array(r["F"]) / A_f, color=greys[k], lw=0.8)
    axs[0].plot(d_f, F_f / 1000, **fstyle.FEA_LINE, markevery=fstyle.every(len(d_f)))
    axs[1].plot(100 * d_f / C["L"], F_f / A_f, **fstyle.FEA_LINE, markevery=fstyle.every(len(d_f)))
    axs[1].axhline(identify()["f_ru"], color="black", lw=0.6, ls="--")
    axs[1].text(0.02, identify()["f_ru"], r"$f_{ru}$", transform=axs[1].get_yaxis_transform(), va="bottom", fontsize=7)
    axs[0].set_xlabel(r"elongation $\delta$ over $L$ = 300 mm [mm]"); axs[0].set_ylabel("force $F$ [kN]")
    axs[1].set_xlabel(r"strain $\varepsilon = \delta / L$ [%]"); axs[1].set_ylabel(r"roving stress $F/A_f$ [MPa]")
    for k, ax in enumerate(axs):
        fstyle.letter(ax, k, x=-0.2)
    fig.legend(handles=[Line2D([], [], color="black", lw=0.8, label="tests LC3-2 to LC3-5 (LVDT)"), Line2D([], [], **fstyle.FEA_LINE, label="FEA, identified on these tests")],
               loc="outside upper center", ncol=2, fontsize=7.5, frameon=False)
    hs.save(fig, OUT / "fig_fea_tension")
    plt.show()


def bending_figure(recalculate=False):
    """Three-point bending, the check of the identified material: (a) force over deflection, the three tests and the
    FEA with G_F of fib MC2010; (b) the largest roving stress of the FEA over the deflection, against f_ru."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import fig_style as fstyle
    rows = converged(bending_fea(recalculate)["rows"])
    tests = bending_tests()
    f_ru = identify()["f_ru"]
    w_f, F_f = np.r_[0, [q["delta"] for q in rows]], np.r_[0, [q["F"] for q in rows]]
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.8), layout="constrained", gridspec_kw=dict(width_ratios=[1.4, 1.0]))
    ax = axs[0]
    for k, (t, r) in enumerate(tests.items()):
        ax.plot(r["w"], np.array(r["F"]) / 1000, color=("black", "#666666", "#9a9a9a")[k], lw=0.8)
    ax.plot(w_f, F_f / 1000, **fstyle.FEA_LINE, markevery=fstyle.every(len(w_f)))
    ax.set_xlabel("deflection $w$ [mm]"); ax.set_ylabel("force $F$ [kN]")
    fstyle.letter(ax, 0, x=-0.18)
    ax = axs[1]
    ax.plot(w_f, np.r_[0, [q["sig_r_max"] for q in rows]], **fstyle.FEA_LINE, markevery=fstyle.every(len(w_f)))
    ax.axhline(f_ru, color="black", lw=0.6, ls="--")
    ax.text(0.02, f_ru, r"$f_{ru}$", transform=ax.get_yaxis_transform(), va="bottom", fontsize=7)
    ax.set_xlabel("deflection $w$ [mm]"); ax.set_ylabel(r"largest roving stress [MPa]")
    fstyle.letter(ax, 1, x=-0.3)
    fig.legend(handles=[Line2D([], [], color="black", lw=0.8, label="tests LC3-1, 3, 5"),
                        Line2D([], [], **fstyle.FEA_LINE, label=f"FEA, $G_F$ = {1000 * G_F:.0f} N/m (fib MC2010)")],
               loc="outside upper center", ncol=2, fontsize=7.5, frameon=False)
    hs.save(fig, OUT / "fig_fea_bending")
    plt.show()


def module_band():
    """Mean crack band h_c of the elements of the module mesh."""
    if "h_c_module" not in STATE:
        import damage as dm
        import damage_steps as ds
        from fesolver.geometry import assembly_solids, build_module, flat_c
        from fesolver.mesh import mesh_assembly
        A = ds.atena_run()
        p = dict(A["params"]); p["c"] = flat_c(p["a"], p["gamma"])
        solids = [dm.split_faces(s, A["supports"]) for s in assembly_solids(build_module({**p, **ds.ATENA_REINF}), "TMSE", [[0, 1, 1, "Q_ur"]])
                  if s["type"] == "E"]
        mesh = mesh_assembly(solids, L_E)
        STATE["h_c_module"] = float(dm.mean_width(mesh.nodes[mesh.tets[:, :4]]).mean())
    return STATE["h_c_module"]


def material_figure(recalculate=False):
    """The concrete of the FEA: (a) the softening of Eq. (14) over the crack opening, G_F the area; (b) the stress over
    the strain of a crack band, Eq. (15), for the mean band of the coupons and of the module, linear in compression."""
    import matplotlib.pyplot as plt
    import damage as dm
    import fig_style as fstyle
    G = G_F
    m = material()
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.7), layout="constrained")
    ax = axs[0]
    w = np.linspace(0, m["w_c"], 300)
    s = m["f_t"] * dm.hordijk(w, m["w_c"])
    ax.fill_between(w, s, color="#f0e0d0", lw=0)
    ax.plot(w, s, color="#d55e00", lw=1.4)
    ax.text(0.3 * m["w_c"], 0.25 * m["f_t"], f"$G_F$ = {1000 * G:.0f} N/m", fontsize=7.5)
    ax.text(m["w_c"], 0, f"$w_c$ = {m['w_c']:.3f} mm", ha="right", va="bottom", fontsize=7)
    ax.set_xlabel("crack opening $w$ [mm]"); ax.set_ylabel("tensile stress $s$ [MPa]")
    fstyle.letter(ax, 0, x=-0.17)
    ax = axs[1]
    for hc, ls, lab in ((coupon_band(), "-", "coupons"), (module_band(), "--", "module")):
        k = np.linspace(0, m["eps_0"] + 1.2 * m["w_c"] / hc, 2000)
        sig = (1 - dm.damage(k, hc, m)) * m["E_c"] * k
        ax.plot(100 * k, sig, color="#d55e00", lw=1.3, ls=ls, label=f"{lab}, $h_c$ = {hc:.1f} mm")
    e_c = np.linspace(-2 * m["eps_0"], 0, 10)
    ax.plot(100 * e_c, m["E_c"] * e_c, color="black", lw=1.0, label="compression, linear")
    ax.axhline(0, color="black", lw=0.4)
    ax.set_xlabel(r"strain of the band $\hat\varepsilon$ [%]"); ax.set_ylabel(r"stress $\sigma$ [MPa]")
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    fstyle.letter(ax, 1, x=-0.17)
    hs.save(fig, OUT / "fig_fea_material")
    plt.show()


def module_specimen_figure():
    """The module of ATENA run 005 as computed: (a) in 3D with the two fixed lines, the loaded band and the monitor
    point; (b) in plan."""
    import damage_steps as ds
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    import fig_style as fstyle
    from fesolver.geometry import assembly_solids, build_module, flat_c
    A = ds.atena_run()
    p = dict(A["params"])
    mod = build_module({**{k: p[k] for k in ("a", "b", "e_x", "e_y", "gamma", "h")}, "c": flat_c(p["a"], p["gamma"]), **ds.ATENA_REINF})
    s = next(s_ for s_ in assembly_solids(mod, "TMSE", [[0, 1, 1, "Q_ur"]]) if s_["type"] == "E")
    bd = A["band"]
    xmax = float(np.abs(s["X"][:, 0]).max())
    fig = plt.figure(figsize=(6.8, 3.4), layout="constrained")
    ax = fig.add_subplot(1, 2, 1, projection="3d", computed_zorder=False)
    ax.add_collection3d(Poly3DCollection([s["X"][f] for f in s["faces"]], facecolor="#dcdcdc", edgecolor="#8a8a8a", lw=0.2, alpha=0.45,
                                         zorder=1))
    for a, b in A["supports"]:
        ax.plot(*np.array([a, b]).T, color="black", lw=3.0, zorder=6)
    for sx in (-1, 1):
        x0, x1 = sorted((sx * bd["x0"], sx * xmax))
        quad = np.array([[x0, -bd["y"], bd["z"]], [x1, -bd["y"], bd["z"]], [x1, bd["y"], bd["z"]], [x0, bd["y"], bd["z"]]])
        ax.add_collection3d(Poly3DCollection([quad], facecolor=fstyle.BLUE, alpha=0.9, edgecolor=fstyle.BLUE, zorder=4))
        ax.quiver(0.5 * (x0 + x1), 0, bd["z"] + 70, 0, 0, -60, color=fstyle.BLUE, lw=1.4, arrow_length_ratio=0.3, zorder=5)
    ax.scatter(*A["point"], color="black", s=14, zorder=7)
    X = s["X"]
    ax.set_box_aspect(np.ptp(X, axis=0) + [0, 0, 80])
    ax.set_zlim(X[:, 2].min(), X[:, 2].max() + 80)
    ax.view_init(elev=28, azim=-60)
    ax.set_xlabel("$x$ [mm]", fontsize=7, labelpad=-6); ax.set_ylabel("$y$ [mm]", fontsize=7, labelpad=-6); ax.set_zlabel("$z$", fontsize=7, labelpad=-8)
    ax.tick_params(labelsize=6, pad=-2)
    fstyle.letter(ax, 0, x=0.0, y=0.95)
    ax = fig.add_subplot(1, 2, 2)
    ax.add_collection(PolyCollection([X[f][:, :2] for f, n in zip(s["faces"], s["normals"]) if n[2] > 0.05], facecolor="#e8e8e8",
                                     edgecolor="#9a9a9a", lw=0.3))
    for a, b in A["supports"]:
        ax.plot([a[0], b[0]], [a[1], b[1]], color="black", lw=2.6, solid_capstyle="butt")
    for sx in (-1, 1):
        x0, x1 = sorted((sx * bd["x0"], sx * xmax))
        ax.add_patch(plt.Rectangle((x0, -bd["y"]), x1 - x0, 2 * bd["y"], color=fstyle.BLUE, alpha=0.6, lw=0))
    ax.plot(*A["point"][:2], marker="o", ms=5, color="black", mfc="white", zorder=5)
    ax.text(0, A["supports"][0][0][1] * 1.08, "fixed $u_x = u_y = u_z = 0$", ha="center", va="center", fontsize=6.5)
    ax.text(xmax, bd["y"] + 12, "imposed $u_z = -w_b$", ha="right", va="bottom", fontsize=6.5, color=fstyle.BLUE)
    ax.text(8, -10, "monitor", fontsize=6.5, va="top")
    ax.set_aspect("equal"); ax.autoscale_view(); ax.set_xlabel("$x$ [mm]"); ax.set_ylabel("$y$ [mm]")
    fstyle.letter(ax, 1, x=-0.25)
    hs.save(fig, OUT / "fig_fea_module_specimen")
    plt.show()


def module_figure(recalculate=False):
    """The module against ATENA run 005: (a) force over the deflection of the bottom centre, ATENA, the FEA with the
    material of Section 5 and the FEA with the material of the deck; (b) the largest roving stress of both FEA over the
    deflection, against their f_ru."""
    import damage_steps as ds
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import fig_style as fstyle
    A = ds.atena_run()
    M = module_fea(recalculate)
    D = module_deck_fea(recalculate)
    open_ = fstyle.FEA_LINE_OPEN
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 3.0), layout="constrained", gridspec_kw=dict(width_ratios=[1.3, 1]))
    ax = axs[0]
    Fa, wa = np.array(A["F"]), np.array(A["w"])
    ax.plot(wa, Fa, color="black", lw=1.4, marker="s", ms=3, zorder=4)
    curves = [(wa, Fa, "black")]
    for R, sty in ((M, fstyle.FEA_LINE), (D, open_)):
        rows = converged(R["rows"])
        F, w = np.r_[0, [q["F"] for q in rows]] / 1000, np.r_[0, [q["w"] for q in rows]]
        ax.plot(w, F, **sty, markevery=fstyle.every(len(w)))
        curves.append((w, F, fstyle.BLUE))
        axs[1].plot(w, np.r_[0, [q["sig_r_max"] for q in rows]], **sty, markevery=fstyle.every(len(w)))
    for (w_, F_, col), off in zip(curves, ((4, 5), (4, 5), (6, -14))):
        k = int(np.argmax(F_))
        ax.annotate(f"{F_[k]:.1f} kN", (w_[k], F_[k]), xytext=off, textcoords="offset points", fontsize=7, color=col)
    ax.set_xlim(0, 1.05 * max(c[0].max() for c in curves)); ax.set_ylim(0, 1.2 * max(c[1].max() for c in curves))
    ax.set_xlabel("deflection $w$ of the bottom centre [mm]"); ax.set_ylabel("force $F$ [kN]")
    fstyle.letter(ax, 0, x=-0.15)
    ax = axs[1]
    for f, lab in ((identify()["f_ru"], "identified"), (ds.ATENA_MAT["f_ru"], "deck")):
        ax.axhline(f, color="black", lw=0.6, ls="--")
        ax.text(0.02, f, rf"$f_{{ru}}$, {lab}", transform=ax.get_yaxis_transform(), va="bottom", fontsize=6.5)
    ax.set_xlabel("deflection $w$ [mm]"); ax.set_ylabel("largest roving stress [MPa]")
    fstyle.letter(ax, 1, x=-0.25)
    fig.legend(handles=[Line2D([], [], color="black", lw=1.4, marker="s", ms=3, label="ATENA (deck material)"),
                        Line2D([], [], **fstyle.FEA_LINE, label="FEA, material of Section 5"),
                        Line2D([], [], **open_, label="FEA, deck material, perfect bond")], loc="outside upper center", ncol=3, fontsize=7.5,
               frameon=False)
    hs.save(fig, OUT / "fig_fea_module")
    plt.show()


def solver_figure(recalculate=False):
    """The module with the deck material: (a) force over deflection, ATENA and the FEA with Eq. (11) (0.05), with
    Eq. (11) at 1e-4 and with the settings of ATENA altogether; (b) the residual ratio of every increment against the
    two tolerances; (c) the computing time of the three FEA runs."""
    import damage_steps as ds
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import fig_style as fstyle
    A = ds.atena_run()
    runs = [(module_deck_fea(recalculate), fstyle.FEA, "Eq. (11), 0.05, 0.3 mm"),
            (module_deck_strict(recalculate), dict(color="#6e6e6e", marker="D", ms=4, ls="none", mfc="#6e6e6e", mec="white", mew=0.6, zorder=4),
             "Eq. (11) at $10^{-4}$, 0.3 mm"),
            (module_atena_settings(recalculate), fstyle.FEA_LINE_OPEN, "ATENA settings, 0.6 mm")]
    fig, axs = plt.subplots(1, 3, figsize=(6.8, 2.9), layout="constrained", gridspec_kw=dict(width_ratios=[1.4, 1.1, 0.8]))
    ax = axs[0]
    ax.plot(A["w"], A["F"], color="black", lw=1.4, marker="s", ms=3, zorder=5)
    for R, sty, _ in runs:
        ok = converged(R["rows"])                                                 # each run against its own tolerance
        ax.plot(np.r_[0, [q["w"] for q in ok]], np.r_[0, [q["F"] for q in ok]] / 1000, **{**sty, "ms": 3})
    ax.set_xlabel("deflection $w$ [mm]"); ax.set_ylabel("force $F$ [kN]")
    fstyle.letter(ax, 0, x=-0.2)
    ax = axs[1]
    for R, sty, _ in runs:
        ax.semilogy([q["w"] for q in R["rows"]], [max(q["du"], 1e-12) for q in R["rows"]], **{**sty, "ms": 2.5})
    for t, ls in ((1e-4, ":"), (0.05, "--")):
        ax.axhline(t, color="black", lw=0.7, ls=ls)
        ax.text(0.02, t * 1.4, f"{t:g}", transform=ax.get_yaxis_transform(), fontsize=6.5, va="bottom")
    ax.set_xlabel("deflection $w$ [mm]"); ax.set_ylabel(r"residual $|r| / |f_{int}|$")
    fstyle.letter(ax, 1, x=-0.32)
    ax = axs[2]
    t = [R["rows"][-1]["seconds"] / 60 for R, _, _ in runs]
    for k, ((R, sty, _), tk) in enumerate(zip(runs, t)):
        ax.bar(k, tk, color=sty.get("mfc", sty["color"]), edgecolor=sty.get("mec", sty["color"]) if sty.get("mfc") == "white" else sty["color"], width=0.6)
        ax.text(k, tk, f"{len(R['rows'])} incr.\n{sum(q['it'] for q in R['rows'])} it.", ha="center", va="bottom", fontsize=6)
    ax.set_xticks(range(3), ["0.05", "$10^{-4}$", "ATENA"], fontsize=7)
    ax.set_ylabel("computing time [min]"); ax.set_ylim(0, 1.35 * max(t))
    fstyle.letter(ax, 2, x=-0.45)
    fig.legend(handles=[Line2D([], [], color="black", lw=1.4, marker="s", ms=3, label="ATENA")] + [Line2D([], [], **sty, label=lab) for _, sty, lab in runs],
               loc="outside upper center", ncol=4, fontsize=7, frameon=False)
    hs.save(fig, OUT / "fig_fea_solver")
    plt.show()


# ── fields of the equilibrium states (isolines on the mesh) ───────────────────────────────
def _fields_path(name):
    return OUT / f"fields_{name}.npz"


def _save_fields(r, name):
    """Write the fields of a run with its force and deflection per step to fields_<name>.npz."""
    f = dict(r["fields"])
    rows = r["rows"]
    f["F"] = np.array([q["F"] for q in rows]); f["w"] = np.array([q.get("w", q.get("delta", 0.0)) for q in rows])
    f["delta"] = np.array([q.get("delta", 0.0) for q in rows])
    np.savez_compressed(_fields_path(name), **f)


def compute_fields(name):
    """The run of ``name`` (tension, bending, module) with the fields of every equilibrium state."""
    import damage as dm
    import damage_steps as ds
    m = material()
    if name == "tension":
        r = dm.coupon_tension_path(m, np.r_[np.arange(0.005, 0.1, 0.005), np.arange(0.1, 6.0001, 0.1)], L=COUPON["L"], l_e=L_E, log=print,
                                   method="implex", fields=True, **SOLVER)
    elif name == "bending":
        r = dm.coupon_3pbt_path(m, openings=OPENINGS[OPENINGS <= 8.5 + 1e-9], span=COUPON["span"], l_e=L_E, log=print, method="implex",
                                fields=True, **SOLVER)
    else:
        A = ds.atena_run()
        r = dm.module_test_path(A["params"], m, dict(ds.ATENA_REINF), A["supports"], A["band"], A["point"], np.arange(0.3, 20.0001, 0.3),
                                l_e=L_E, log=print, method="implex", fields=True, **SOLVER)
    _save_fields(r, name)


def fields(name):
    p = _fields_path(name)
    if not p.exists():
        raise FileNotFoundError(f"{p.name} is not computed yet; run fea_steps.compute_fields('{name}') in batch")
    return dict(np.load(p))


def _nodal_damage(F, k):
    """Damage at the nodes: the largest damage of the tetrahedra around a node (state k)."""
    dn = np.zeros(len(F["nodes"]))
    np.maximum.at(dn, F["tets"].ravel(), np.repeat(F["d"][k], 4))
    return dn


def _field_panel(ax, F, k, face, proj, f_ru, value=None, levels=None, cmap="coolwarm", rovings=True, scale=(1.0, 1.0)):
    """Filled isolines of the damage (or of ``value`` at the nodes) on the surface triangles selected by face(X), the
    mesh on top, and the rovings coloured by their stress (broken pieces black)."""
    import matplotlib.tri as mtri
    from matplotlib.collections import LineCollection
    from matplotlib.colors import Normalize
    nodes, tris = F["nodes"], F["tris"]
    T = tris[face(nodes[tris])]
    P = nodes[:, proj] * np.asarray(scale)
    tri = mtri.Triangulation(P[:, 0], P[:, 1], T)
    v = _nodal_damage(F, k) if value is None else value
    levels = np.linspace(0, 1, 11) if levels is None else levels
    cs = ax.tricontourf(tri, v, levels=levels, cmap=cmap, extend="both")
    ax.tricontour(tri, v, levels=levels[1:-1:2], colors="black", linewidths=0.35)
    ax.triplot(tri, color="#262626", lw=0.35)
    lc = None
    if rovings and "rov_nodes" in F:
        segs = (F["rov_nodes"][F["rov_pieces"]][:, :, proj] * np.asarray(scale))
        sig, br = F["sig_r"][k], F["broken"][k]
        lc = LineCollection(segs[~br], array=sig[~br], cmap="viridis", norm=Normalize(0, f_ru), lw=1.3)
        ax.add_collection(lc)
        if br.any():
            ax.add_collection(LineCollection(segs[br], colors="black", lw=2.0))
    ax.set_aspect("equal"); ax.autoscale_view()
    return cs, lc


def _pick(F, targets, key="w"):
    """Indices of the stored states closest to the target values of F[key] (deflection or elongation)."""
    v = F[key][F["steps"]]
    return [int(np.argmin(np.abs(v - t))) for t in targets]


def fields_coupons_figure():
    """Tension coupon (plan of the top face) at half its peak force and at its peak, and the 3PBT coupon (elevation,
    vertical scale x4) at w = 20 mm and at 55 mm: damage isolines on the mesh and the rovings coloured by stress."""
    import matplotlib.pyplot as plt
    import fig_style as fstyle
    f_ru = identify()["f_ru"]
    T, B = fields("tension"), fields(f"bending_{1000 * G_F:.0f}")
    FT = T["F"][T["steps"]]
    kp = int(np.argmax(FT))
    kh = int(np.argmin(np.abs(FT[:kp] - 0.5 * FT[kp]) + 1e9 * (T["delta"][T["steps"]][:kp] < 0.5)))   # past the first crack
    fig, axs = plt.subplots(4, 1, figsize=(6.8, 8.2), layout="constrained", gridspec_kw=dict(height_ratios=[1, 1, 0.75, 0.75]))
    h = COUPON["h"]
    for ax, k in zip(axs[:2], (kh, kp)):
        cs, lc = _field_panel(ax, T, k, lambda X: (np.abs(X[..., 2] - h) < 1e-3).all(axis=1), [0, 1], f_ru)
        ax.set_title(rf"tension, $\delta$ = {T['delta'][T['steps'][k]]:.2f} mm, $F$ = {FT[k] / 1000:.1f} kN (top face)", fontsize=8)
    kb = _pick(B, (20.0, 55.0), key="delta")
    for ax, k in zip(axs[2:], kb):
        cs, lc = _field_panel(ax, B, k, lambda X: (np.abs(X[..., 1] + COUPON["b"] / 2) < 1e-3).all(axis=1), [0, 2], f_ru, scale=(1.0, 4.0))
        ax.set_title(rf"three-point bending, $w$ = {B['delta'][B['steps'][k]]:.1f} mm, $F$ = {B['F'][B['steps'][k]]:.0f} N "
                     "(side face, vertical scale ×4)", fontsize=8)
    for k, ax in enumerate(axs):
        ax.set_xlabel("$x$ [mm]", fontsize=7); ax.tick_params(labelsize=6)
        fstyle.letter(ax, k, x=-0.06, y=1.0)
    fig.colorbar(cs, ax=axs, label="damage $d$", shrink=0.5, location="right")
    if lc is not None:
        fig.colorbar(lc, ax=axs, label=r"roving stress $\sigma_r$ [MPa]", shrink=0.5, location="right")
    hs.save(fig, OUT / "fig_fea_fields_coupons")
    plt.show()


def fields_module_figure():
    """The module with the identified material at w = 3.7 mm (before its second cracking stage), 5.5 mm (after it) and at
    its peak, in plan: (left) isolines of the vertical displacement on the mesh, (middle) damage isolines on the mesh,
    (right) the rovings coloured by their stress (broken black)."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.colors import Normalize
    import fig_style as fstyle
    f_ru = identify()["f_ru"]
    M = fields("module")
    Fm = M["F"][M["steps"]]
    ks = [_pick(M, (3.7,))[0], _pick(M, (5.5,))[0], int(np.argmax(Fm))]
    nrm = lambda X: np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0])                                         # noqa: E731
    top = lambda X: nrm(X)[:, 2] > 0.3 * np.linalg.norm(nrm(X), axis=1)                                   # noqa: E731
    fig, axs = plt.subplots(3, 3, figsize=(6.8, 8.2), layout="constrained")
    for row, k in enumerate(ks):
        uz = -M["u"][k][2:3 * len(M["nodes"]):3].astype(float)
        lv = np.linspace(0, float(uz.max()) * 1.0001, 11)
        cs_u, _ = _field_panel(axs[row, 0], M, k, top, [0, 1], f_ru, value=uz, levels=lv, cmap="viridis", rovings=False)
        cb = fig.colorbar(cs_u, ax=axs[row, 0], label="$-u_z$ [mm]", shrink=0.7, location="bottom")
        cb.set_ticks(lv[::5]); cb.ax.set_xticklabels([f"{t:.1f}" for t in lv[::5]], fontsize=6.5)
        cs, _ = _field_panel(axs[row, 1], M, k, top, [0, 1], f_ru, rovings=False)
        ax = axs[row, 2]
        X = M["nodes"]; T = M["tris"][top(M["nodes"][M["tris"]])]
        ax.add_collection(PolyCollection(X[T][:, :, :2], facecolor="#efefef", edgecolor="#bdbdbd", lw=0.2))
        segs = M["rov_nodes"][M["rov_pieces"]][:, :, :2]
        sig, br = M["sig_r"][k], M["broken"][k]
        lc = LineCollection(segs[~br], array=sig[~br], cmap="viridis", norm=Normalize(0, f_ru), lw=0.9)
        ax.add_collection(lc)
        if br.any():
            ax.add_collection(LineCollection(segs[br], colors="black", lw=2.0))
        ax.set_aspect("equal"); ax.autoscale_view()
        w_k, F_k = M["w"][M["steps"][k]], Fm[k] / 1000
        for ax in axs[row]:
            ax.set_title(f"$w$ = {w_k:.1f} mm, $F$ = {F_k:.1f} kN", fontsize=7.5)
            ax.tick_params(labelsize=5.5)
    for k, ax in enumerate(axs.ravel()):
        fstyle.letter(ax, k, x=-0.12, y=1.0)
    cb = fig.colorbar(cs, ax=axs[:, 1], label="damage $d$", shrink=0.45, location="bottom")
    cb.set_ticks([0, 0.5, 1])
    fig.colorbar(lc, ax=axs[:, 2], label=r"roving stress $\sigma_r$ [MPa]", shrink=0.45, location="bottom")
    hs.save(fig, OUT / "fig_fea_fields_module")
    plt.show()


# ── the crack model: fixed against rotating, module with the deck material ────────────────
def _module_fixed_fea():
    """The module with the material of the ATENA deck and the fixed smeared crack (Section 3.1, s_F = 20)."""
    import damage as dm
    import damage_steps as ds
    A = ds.atena_run()
    r = dm.module_test_path(A["params"], dm.material(**ds.ATENA_MAT, ngp=NGP, crack="fixed", s_F=20.0), ds.ATENA_REINF, A["supports"],
                            A["band"], A["point"], np.arange(0.3, 15.0001, 0.3), l_e=L_E, log=print, method="implex", fields=True, **SOLVER)
    _save_fields(r, "module_fixed")
    r.pop("fields")
    return dict(r, run=A["run"])


def module_fixed_fea(recalculate=False):
    return _cached(OUT / "module_fixed.json", _module_fixed_fea, recalculate, 30)


def _module_fixed_scatter_fea():
    """The module with the deck's f_t = 2.03 MPa as the mean of the measured Weibull scatter (Eq. (21a)), fixed crack."""
    import damage as dm
    import damage_steps as ds
    from scipy.special import gamma
    A, P = ds.atena_run(), identify()
    m = dm.material(**ds.ATENA_MAT, ngp=NGP, crack="fixed", s_F=20.0,
                    f_t_weibull=dict(m=P["wb_m"], scale=ds.ATENA_MAT["f_t"] / gamma(1 + 1 / P["wb_m"]), seed=0))
    r = dm.module_test_path(A["params"], m, ds.ATENA_REINF, A["supports"], A["band"], A["point"], np.arange(0.3, 12.0001, 0.3), l_e=L_E,
                            log=print, method="implex", **SOLVER)
    return dict(r, run=A["run"])


def module_fixed_scatter_fea(recalculate=False):
    return _cached(OUT / "module_fixed_scatter.json", _module_fixed_scatter_fea, recalculate, 30)


def crack_model_figure(recalculate=False):
    """The module with the material of the ATENA deck: (a) force over deflection, ATENA, the FEA with the rotating
    crack (Eq. (12)) and with the fixed crack (Eqs. (16a) to (16d)); (b) the largest roving stress of both FEA."""
    import damage_steps as ds
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import fig_style as fstyle
    A = ds.atena_run()
    runs = ((module_deck_fea(recalculate), fstyle.FEA_LINE_OPEN, "FEA, rotating crack"),
            (module_fixed_fea(recalculate), fstyle.FEA_LINE, "FEA, fixed crack, $s_F$ = 20"),
            (module_fixed_scatter_fea(recalculate), dict(color="#d55e00", lw=1.2, ls=":", marker="^", ms=3.2, mfc="#d55e00", mec="white", mew=0.5, zorder=5),
             "FEA, fixed crack, measured scatter of $f_t$"))
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 3.0), layout="constrained", gridspec_kw=dict(width_ratios=[1.3, 1]))
    ax = axs[0]
    ax.plot(A["w"], A["F"], color="black", lw=1.4, marker="s", ms=3, zorder=4)
    for R, sty, _ in runs:
        rows = converged(R["rows"])
        w, F = np.r_[0, [q["w"] for q in rows]], np.r_[0, [q["F"] for q in rows]] / 1000
        ax.plot(w, F, **sty, markevery=fstyle.every(len(w)))
        axs[1].plot(w, np.r_[0, [q["sig_r_max"] for q in rows]], **sty, markevery=fstyle.every(len(w)))
    ax.set_xlim(0, 18); ax.set_xlabel("deflection $w$ of the bottom centre [mm]"); ax.set_ylabel("force $F$ [kN]")
    fstyle.letter(ax, 0, x=-0.15)
    ax = axs[1]
    ax.axhline(ds.ATENA_MAT["f_ru"], color="black", lw=0.6, ls="--")
    ax.text(0.02, ds.ATENA_MAT["f_ru"], r"$f_{ru}$", transform=ax.get_yaxis_transform(), va="bottom", fontsize=7)
    ax.set_xlim(0, 18); ax.set_xlabel("deflection $w$ [mm]"); ax.set_ylabel("largest roving stress [MPa]")
    fstyle.letter(ax, 1, x=-0.25)
    fig.legend(handles=[Line2D([], [], color="black", lw=1.4, marker="s", ms=3, label="ATENA")] + [Line2D([], [], **sty, label=lab) for _, sty, lab in runs],
               loc="outside upper center", ncol=2, fontsize=7.5, frameon=False)
    hs.save(fig, OUT / "fig_fea_crack_model")
    plt.show()
