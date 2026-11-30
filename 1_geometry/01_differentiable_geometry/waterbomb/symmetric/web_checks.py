"""
Design points and checks of the webs of the module (web.py), as markdown
tables for notebooks/wb_web_sandwich.ipynb.

    wb, source = design("vault")        curved module of the curved assembly finder
    md = floor_check(wb)                each check returns a markdown table

Every check compares a closed form of web.py with an independent quantity of
the kernel: the upper faces of the thick module (rays), the volume of the web
solid (divergence theorem), the numerical integral of a section area, the
winding number of the neighbouring modules of the package's own assembly.
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .inputs import module_inputs
from .mapping import orient_faces, solid_volume

FINDER = Path(__file__).resolve().parents[2] / "outputs"

#: the designs of the notebook: (description, finder export or None for the active design point, impose flatness)
DESIGNS = {
    "flat": ("flat slab 2400 x 3000 x 100 mm, 4 x 3 units (assembly finder)", "design_2400x3000x100_4x3.json", True),
    "vault": ("barrel vault 2400 x 3000 mm, rise 400 mm, 2 x 3 units (curved assembly finder)",
              "design_vault_2400x3000x100_f400.json", False),
    "active": ("active design point of inputs/symmetric_inputs.json", None, False),
}

#: module O, its four diagonal neighbours and the four of the next ring
NEIGHBOURS = [[0, 1, 1, "E"], [0, 2, 2, "E"], [0, 3, 3, "E"], [0, 4, 4, "E"],
              [1, 5, 4, "E"], [1, 6, 2, "E"], [3, 7, 2, "E"], [3, 8, 4, "E"]]


#: bolt offsets of a design where those of the active design point fail check_bolts: the flat slab with
#: d1 = 31, d2 = 14 puts the head of bolt 0 across the fold of its facet (2 mm from it), d1 = 35, d2 = 5 is
#: the nearest pair that keeps 0.5 mm beyond the head radius
BOLTS = {"flat": dict(d1=35.0, d2=5.0)}

#: units n_x x n_y of a design without a finder export (the active design point)
UNITS = {"active": (2, 2)}


def design_units(name="vault"):
    """Units n_x x n_y of the rectangle of a design: those of its finder export,
    else UNITS."""
    export = DESIGNS[name][1]
    path = FINDER / export if export else None
    if path is not None and path.exists():
        d = json.loads(path.read_text())
        return int(d["n_x"]), int(d["n_y"])
    return UNITS.get(name, (2, 2))


def design_inputs(name="vault"):
    """Constructor inputs of one of DESIGNS: the finder exports set a, b, c,
    e_x, e_y, gamma, h and the active design point the rest; the flat design
    gets c = a / (1 + sin gamma).  Returns (inputs, source); a missing export
    falls back to the active design point."""
    text, export, flat = DESIGNS[name]
    path = FINDER / export if export else None
    if path is not None and path.exists():
        params = module_inputs(**json.loads(path.read_text())["WaterbombModule"])
        source = f"{text}, {export}"
    else:
        params = module_inputs()
        source = DESIGNS["active"][0]
    if flat:
        params["c"] = params["a"] / (1.0 + np.sin(params["gamma"]))
    params.update(BOLTS.get(name, {}))
    return params, source


def design(name="vault", **overrides):
    """WaterbombModule of one of DESIGNS (inputs of design_inputs, overrides on
    top) with every stage up to TMSEB built.  Returns (wb, source)."""
    from .module import WaterbombModule

    params, source = design_inputs(name)
    params.update(overrides)
    wb = WaterbombModule(**params)
    wb.compute.all()
    return wb, source


def quantities(wb):
    """Derived lengths in the notation of the notebook, the box from the TM mesh."""
    sg, cg = np.sin(wb.gamma), np.cos(wb.gamma)
    X = wb.catalogue_surfaces("TM", 0)[0]
    q = {"w": wb.y_folded, "z": wb.z_folded, "x_U": wb.a + wb.e_x, "y_U": wb.y_folded + wb.e_y,
         "x_V": wb.e_x + wb.c * sg, "d_c": wb.c * cg, "L_V": wb.h + wb.c * cg, "L_U": wb.h + wb.z_folded,
         "lo": X.min(axis=0), "hi": X.max(axis=0), "flat": abs(wb.theta) < 1e-9}
    q["L_M"] = q["hi"] - q["lo"]
    A_1, b_1 = wb._quadrant_transforms()[1]
    q["S_x"], q["S_y"] = b_1[:2]
    return q


def theta_deg(wb):
    """Dihedral angle in degrees, round-off of a flat module set to zero."""
    return 0.0 if abs(wb.theta) < 1e-12 else float(np.degrees(wb.theta))


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


# ── design and cap ────────────────────────────────────────────────────────────

def design_table(wb, source, t_xz, t_yz):
    q = quantities(wb)
    rows = [
        ("source", source, ""),
        ("$a,\\ b,\\ c$", f"{wb.a:.3f}, {wb.b:.3f}, {wb.c:.3f}", "mm"),
        ("$\\gamma$", f"{wb.gamma:.4f} rad = {np.degrees(wb.gamma):.2f}°", ""),
        ("$e_x,\\ e_y,\\ h$", f"{wb.e_x:.3f}, {wb.e_y:.3f}, {wb.h:.3f}", "mm"),
        ("$\\theta$", f"{np.radians(theta_deg(wb)):.4f} rad = {theta_deg(wb):.2f}°, " + ("flat" if q["flat"] else "curved"), ""),
        ("$a/(1 + \\sin\\gamma)$, Eq. (2)", f"{wb.a / (1 + np.sin(wb.gamma)):.3f}", "mm"),
        ("$c\\cos\\gamma,\\ z^{\\urcorner}$", f"{q['d_c']:.3f}, {q['z']:.3f}", "mm"),
        ("$x^{\\urcorner},\\ y^{\\urcorner},\\ w^{\\urcorner},\\ x_V$",
         f"{q['x_U']:.3f}, {q['y_U']:.3f}, {q['w']:.3f}, {q['x_V']:.3f}", "mm"),
        ("$L^{\\mathrm{M}}_x,\\ L^{\\mathrm{M}}_y,\\ L^{\\mathrm{M}}_z$", ", ".join(f"{v:.3f}" for v in q["L_M"]), "mm"),
        ("box in $z$", f"[{q['lo'][2]:.3f}, {q['hi'][2]:.3f}]", "mm"),
        ("$t_{xz},\\ t_{yz}$", f"{t_xz:.3f}, {t_yz:.3f}", "mm"),
    ]
    return md_table(("quantity", "value", "unit"), rows)


def cap_check(wb):
    """The rim lies on the cap of Eq. (1), the cap slope is tan(theta/2), the box
    top is the higher end of the cap, and for a flat module Eq. (3) holds."""
    q = quantities(wb)
    s = np.linspace(0.0, 1.0, 21)
    fold = wb.V_ur_i[None] + s[:, None] * (wb.U_ur_i - wb.V_ur_i)[None]
    rim = np.vstack([fold, [wb.V_ur_i - [0, wb.e_y, 0], wb.H_mu_i]])
    rows = [
        ("rim on the cap (fold line, edge II/III, $H^{\\urcorner}$)",
         f"{np.abs(wb.web_cap(rim[:, 1]) - rim[:, 2] - wb.h).max():.1e} mm"),
        ("cap slope $(z^{\\urcorner} - c\\cos\\gamma)/w^{\\urcorner}$ minus $\\tan(\\theta/2)$",
         f"{(q['z'] - q['d_c']) / q['w'] - np.tan(wb.theta / 2):.1e}"),
        ("box top minus $\\max(c\\cos\\gamma,\\ z^{\\urcorner}) + h$", f"{q['hi'][2] - max(q['L_V'], q['L_U']):.1e} mm"),
    ]
    if q["flat"]:
        L_flat = np.array([2 * (wb.a + wb.c * np.sin(wb.gamma) + 2 * wb.e_x), 2 * q["y_U"], q["z"] + wb.h])
        rows.append(("box of the TM mesh minus Eq. (3)", f"{np.abs(q['L_M'] - L_flat).max():.1e} mm"))
    return md_table(("quantity read off the kernel", "value"), rows)


# ── floor ─────────────────────────────────────────────────────────────────────

def ray_heights(X, faces, x, y):
    """Highest hit of the vertical rays through (x, y) on convex faces."""
    z_hit = np.full(len(x), np.nan)
    for f in faces:
        for k in range(1, len(f) - 1):
            P0, P1, P2 = X[f[0]], X[f[k]], X[f[k + 1]]
            M = np.array([[P1[0] - P0[0], P2[0] - P0[0]], [P1[1] - P0[1], P2[1] - P0[1]]])
            if abs(np.linalg.det(M)) < 1e-12:
                continue
            u, v = np.linalg.solve(M, np.vstack([x - P0[0], y - P0[1]]))
            hit = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
            z = P0[2] + u * (P1[2] - P0[2]) + v * (P2[2] - P0[2])
            z_hit = np.where(hit, np.fmax(z_hit, z), z_hit)
    return z_hit


def floor_check(wb, n=2000, seed=0):
    """Floor of Sec. 3 against vertical rays on the upper faces (facets I to VII
    lifted by h) of the kernel's thick module quarter, and the depth to the cap."""
    rng = np.random.default_rng(seed)
    y = rng.uniform(0.0, wb.y_folded + wb.e_y, n)
    x = rng.uniform(0.0, 1.0, n) * wb.web_section_xz(y)[1]
    z_kernel = ray_heights(np.asarray(wb.X_ur_TM, float), wb.I_ur_SURFACES_TM[7:14], x, y)
    f = wb.web_floor(x, y)
    planes = max(abs(fl[0] + fl[1] * P.mean(0)[0] + fl[2] * P.mean(0)[1] - float(wb.web_floor(*P.mean(0))))
                 for P, fl, _ in wb.pocket_facets().values())
    return md_table(("plan points of the pocket", "largest $|f - $ kernel$|$", "facet planes minus $f$",
                     "smallest depth cap $- f$"),
                    [(n, f"{np.abs(f - z_kernel).max():.1e} mm", f"{planes:.1e} mm",
                      f"{(wb.web_cap(y) - f).min():.3f} mm")])


# ── volumes ───────────────────────────────────────────────────────────────────

def default_pairs(wb):
    """(t_xz, t_yz) pairs of the tables: each web alone, crossings in the
    central zone and across the fold facets, at the bolt limits, both webs
    filling the pocket."""
    q = quantities(wb)
    return [(wb.h, 0.0), (0.0, wb.h), (wb.h, wb.h), (2 * wb.e_y, 2 * wb.e_x),
            (2 * (wb.e_y + 0.15 * q["w"]), 2 * (wb.e_x + 0.6 * wb.c * np.sin(wb.gamma))),
            (wb.web_t_bolts("xz"), wb.web_t_bolts("yz")), (wb.web_t_max("xz"), wb.web_t_max("yz"))]


def _mesh_volume(wb, t_xz, t_yz):
    wb.build_web(t_xz, t_yz)
    return solid_volume(*wb.catalogue_web(0))


def volume_table_xz(wb, ts=None):
    if ts is None:
        ts = [wb.h, 2 * wb.e_y, 2 * wb.e_y + 0.25 * wb.y_folded, 2 * wb.e_y + wb.y_folded, wb.web_t_max("xz")]
    rows = []
    for t in ts:
        y = np.linspace(-t / 2, t / 2, 20001)
        rows.append((f"{t:.2f}", f"{wb.web_volume_xz(t) / 1e3:.4f}", f"{np.trapezoid(wb.web_area_xz(y), y) / 1e3:.4f}",
                     f"{_mesh_volume(wb, t, 0) / 1e3:.4f}"))
    return md_table(("$t_{xz}$ [mm]", "Eqs. (6) [cm³]", "integral of $A_{xz}$ [cm³]", "web solid [cm³]"), rows)


def volume_table_yz(wb, ts=None):
    if ts is None:
        q = quantities(wb)
        ts = [wb.h, 2 * wb.e_x, wb.e_x + q["x_V"], 2 * q["x_V"], q["x_V"] + q["x_U"], wb.web_t_max("yz")]
    rows = []
    for t in ts:
        x = np.linspace(-t / 2, t / 2, 20001)
        rows.append((f"{t:.2f}", f"{wb.web_volume_yz(t) / 1e3:.4f}", f"{np.trapezoid(wb.web_area_yz(x), x) / 1e3:.4f}",
                     f"{_mesh_volume(wb, 0, t) / 1e3:.4f}"))
    return md_table(("$t_{yz}$ [mm]", "Eqs. (10) [cm³]", "integral of $A_{yz}$ [cm³]", "web solid [cm³]"), rows)


def volume_table_cross(wb, pairs=None):
    pairs = default_pairs(wb) if pairs is None else pairs
    rows = []
    for t_xz, t_yz in pairs:
        v_x, v_y = wb.web_volume_xz(t_xz), wb.web_volume_yz(t_yz)
        v_o = wb.web_volume_overlap(t_xz, t_yz)
        rows.append((f"{t_xz:.2f}, {t_yz:.2f}", f"{v_x / 1e3:.4f}", f"{v_y / 1e3:.4f}", f"{v_o / 1e3:.4f}",
                     f"{(v_x + v_y - v_o) / 1e3:.4f}", f"{_mesh_volume(wb, t_xz, t_yz) / 1e3:.4f}"))
    return md_table(("$t_{xz},\\ t_{yz}$ [mm]", "$V_{xz}$ [cm³]", "$V_{yz}$ [cm³]", "$V_{\\cap}$, Eq. (12) [cm³]",
                     "Eq. (11) [cm³]", "web solid [cm³]"), rows)


# ── web solid ─────────────────────────────────────────────────────────────────

def solid_check(wb, cases=None):
    cases = default_pairs(wb) if cases is None else cases
    q = quantities(wb)
    rows = []
    for t_xz, t_yz in cases:
        wb.build_web(t_xz, t_yz)
        X, F = wb.catalogue_web(0)
        edges = Counter(frozenset((f[k], f[(k + 1) % len(f)])) for f in orient_faces(X, F) for k in range(len(f)))
        used = X[sorted({i for f in F for i in f})]
        inbox = bool(np.all(used >= q["lo"] - 1e-9) and np.all(used <= q["hi"] + 1e-9))
        on = np.minimum(np.abs(used[:, 2] - wb.web_floor(used[:, 0], used[:, 1])),
                        np.abs(used[:, 2] - wb.web_cap(used[:, 1])))
        rows.append((f"{t_xz:.1f}, {t_yz:.1f}", len(used), len(F), set(edges.values()) == {2}, inbox,
                     f"{on.max():.1e}", f"{solid_volume(X, F) / 1e3:.4f}", f"{wb.web_volume(t_xz, t_yz) / 1e3:.4f}"))
    return md_table(("$t_{xz},\\ t_{yz}$ [mm]", "nodes", "faces", "closed", "in the box",
                     "nodes off floor and cap [mm]", "solid [cm³]", "Eq. (11) [cm³]"), rows)


# ── assembly ──────────────────────────────────────────────────────────────────

def winding(P, X, T):
    """Generalised winding number of the points P for the closed triangle mesh (X, T)."""
    A, B, C = (X[T[:, k]][None] - P[:, None] for k in range(3))
    a, b, c = (np.linalg.norm(V, axis=2) for V in (A, B, C))
    dot = lambda U, V: np.einsum("ijk,ijk->ij", U, V)
    det = dot(A, np.cross(B, C))
    return (2 * np.arctan2(det, a * b * c + dot(A, B) * c + dot(B, C) * a + dot(C, A) * b)).sum(1) / (4 * np.pi)


def pocket_points(wb, n=6000, seed=1):
    """Random points strictly inside the whole pocket of module O."""
    rng = np.random.default_rng(seed)
    y = rng.uniform(-0.999, 0.999, n) * (wb.y_folded + wb.e_y)
    x = rng.uniform(-0.999, 0.999, n) * wb.web_section_xz(y)[1]
    f = wb.web_floor(x, y)
    return np.c_[x, y, f + rng.uniform(0.001, 0.999, n) * (wb.web_cap(y) - f)]


def neighbour_check(wb, n=6000):
    """Winding numbers of module O and its eight closest neighbours (TMSE,
    placed by assemble_instructions) for points inside the whole pocket."""
    P = pocket_points(wb, n)
    rows = []
    for m in wb.assemble_instructions("TMSE", NEIGHBOURS):
        X = np.asarray(m["X"], float)
        F = orient_faces(X, m["I"])
        T = np.array([[f[0], f[k], f[k + 1]] for f in F for k in range(1, len(f) - 1)])
        w = np.concatenate([winding(P[i:i + 1500], X, T) for i in range(0, n, 1500)])
        b = m["transform"][1]
        rows.append((m["index"], f"[{b[0]:.1f}, {b[1]:.1f}, {b[2]:.1f}]", f"{np.abs(w).max():.1e}"))
    return md_table(("module", "centre [mm]", f"largest winding number over {n} points of the pocket"), rows)


# ── limits ────────────────────────────────────────────────────────────────────

def bolt_table(wb):
    q = quantities(wb)
    rows = []
    for hd in wb.web_bolt_heads():
        p, n = hd["exit"], hd["n"]
        y_iv = abs(p[1]) - (wb.d_head / 2 * q["w"] + wb.h_head * q["z"]) / wb.b
        x_iv = abs(p[0]) - wb.d_head / 2
        rows.append((hd["bolt"], hd["side"], f"[{p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f}]",
                     f"[{n[0]:.3f}, {n[1]:.3f}, {n[2]:.3f}]", f"{hd['x_min']:.3f}", f"{x_iv:.3f}",
                     f"{hd['y_min']:.3f}", f"{y_iv:.3f}"))
    return md_table(("bolt", "side", "exit point [mm]", "axis $\\boldsymbol{n}$", "$x_{\\min}$ [mm]",
                     "Eq. (13) on IV", "$y_{\\min}$ [mm]", "Eq. (13) on IV"), rows)


def limits_table(wb, t_xz, t_yz):
    q = quantities(wb)
    rows = [
        ("$t_{xz}$", f"$2e_y$ = {2 * wb.e_y:.2f}", "prism on facets I and II, Eq. (6a)"),
        ("$t_{xz}$", f"$t_{{\\mathrm{{bolt}},xz}}$ = {wb.web_t_bolts('xz'):.2f}", "web reaches a bolt head, Eq. (14)"),
        ("$t_{xz}$", f"$2y^{{\\urcorner}}$ = {wb.web_t_max('xz'):.2f}", "web fills the pocket, Eqs. (5) and (6c)"),
        ("$t_{yz}$", f"$2e_x$ = {2 * wb.e_x:.2f}", "prism on facets I and IV, Eq. (10a)"),
        ("$t_{yz}$", f"$2x_V$ = {2 * q['x_V']:.2f}", "section splits into two triangles, Eqs. (7) and (10b)"),
        ("$t_{yz}$", f"$t_{{\\mathrm{{bolt}},yz}}$ = {wb.web_t_bolts('yz'):.2f}", "web reaches a bolt head, Eq. (14)"),
        ("$t_{yz}$", f"$2x^{{\\urcorner}}$ = {wb.web_t_max('yz'):.2f}", "web fills the pocket, Eqs. (8) and (10c)"),
    ]
    state = (f"$t_{{xz}}$ = {t_xz:.2f} mm and $t_{{yz}}$ = {t_yz:.2f} mm leave the bolt heads free: "
             f"{t_xz <= wb.web_t_bolts('xz') and t_yz <= wb.web_t_bolts('yz')}")
    return md_table(("thickness", "limit [mm]", "meaning"), rows) + "\n\n" + state


# ── designs side by side ──────────────────────────────────────────────────────

def compare_designs(modules, t_xz=None, t_yz=None):
    """Webs of several designs, {name: wb}: angle, cap, limits, volumes."""
    rows = []
    for name, wb in modules.items():
        q = quantities(wb)
        tx = wb.h if t_xz is None else t_xz
        ty = wb.h if t_yz is None else t_yz
        V_module = solid_volume(*wb.catalogue_surfaces("TMSE", 0))
        rows.append((name, f"{theta_deg(wb):.2f}", f"{q['d_c']:.1f}, {q['z']:.1f}",
                     f"{theta_deg(wb) / 2:.2f}",
                     f"{wb.web_t_max('xz'):.1f}, {wb.web_t_max('yz'):.1f}",
                     f"{wb.web_t_bolts('xz'):.1f}, {wb.web_t_bolts('yz'):.1f}",
                     f"{wb.web_volume(tx, ty) / 1e6:.3f}", f"{wb.web_volume_xz(wb.web_t_max('xz')) / 1e6:.3f}",
                     f"{V_module / 1e6:.3f}"))
    return md_table(("design", "$\\theta$ [°]", "$c\\cos\\gamma,\\ z^{\\urcorner}$ [mm]", "cap slope $\\theta/2$ [°]",
                     "$2y^{\\urcorner},\\ 2x^{\\urcorner}$ [mm]", "$t_{\\mathrm{bolt},xz},\\ t_{\\mathrm{bolt},yz}$ [mm]",
                     "$V_{\\mathrm{web}}$ at $t_{xz},\\ t_{yz}$ [L]", "whole pocket [L]", "module TMSE [L]"), rows)
