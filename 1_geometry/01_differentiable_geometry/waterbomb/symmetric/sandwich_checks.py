"""
Checks and quantities of the sandwich (sandwich.py) as markdown tables for
notebooks/wb_web_sandwich.ipynb.  The geometric checks run on module O and its
eight closest neighbours (sandwich.PATCH), the quantities on the whole design
assembly, the rectangle of n_x x n_y units.
"""
import numpy as np

from . import sandwich as sw
from .assembly_instructions import rectangle_instructions
from .mapping import orient_faces, solid_volume
from .web_checks import md_table, quantities, theta_deg, winding


def design_assembly(wb, n_x, n_y):
    """Modules (TMSE) of the rectangle of n_x x n_y units (quarters at the
    corners, halves on the edges), the assembly of the finder and of the
    Grasshopper model."""
    return wb.assemble_instructions("TMSE", rectangle_instructions(n_x, n_y)[0])


def _tris(X, F):
    F = orient_faces(np.asarray(X, float), F)
    return np.array([[f[0], f[k], f[k + 1]] for f in F for k in range(1, len(f) - 1)])


def _patch_meshes(wb):
    M = wb.__dict__.get("_sw_patch_meshes")
    if M is None:
        M = [(m["index"], np.asarray(m["X"], float), _tris(m["X"], m["I"]))
             for m in wb.assemble_instructions("TMSE", sw.PATCH)]
        wb.__dict__["_sw_patch_meshes"] = M
    return M


def _inside_points(X, F, n, seed=0):
    """Random points inside a closed mesh, by rejection in its bounding box."""
    rng = np.random.default_rng(seed)
    X = np.asarray(X, float)
    T = _tris(X, F)
    lo, hi = X.min(axis=0), X.max(axis=0)
    P, got = [], 0
    for _ in range(200):
        Q = lo + rng.uniform(0.0, 1.0, (4 * n, 3)) * (hi - lo)
        Q = Q[np.abs(winding(Q, X, T)) > 0.5]
        P.append(Q)
        got += len(Q)
        if got >= n:
            break
    return np.vstack(P)[:n]


def _hits(wb, P):
    return {i: int((np.abs(winding(P, X, T)) > 0.5).sum()) for i, X, T in _patch_meshes(wb)}


# ── levels and tabs ───────────────────────────────────────────────────────────

def levels_table(wb, t_lo, t_up):
    lv = wb.sandwich_levels()
    X_TM = wb.catalogue_surfaces("TM", 0)[0]
    X_SE = wb.catalogue_surfaces("TMSE", 0)[0]
    th = wb.theta
    rows = [
        ("$\\theta$", f"{theta_deg(wb):.2f}°", ""),
        ("thick module TM in $z$", f"[{X_TM[:, 2].min():.2f}, {X_TM[:, 2].max():.2f}]", "mm"),
        ("extended module TMSE in $z$", f"[{X_SE[:, 2].min():.2f}, {X_SE[:, 2].max():.2f}]", "mm"),
        ("$z_{\\mathrm{lo}} = -h$, top of the lower layer", f"{lv['z_lo']:.2f}", "mm"),
        ("$L_V = c\\cos\\gamma + h$, top of the strips", f"{lv['L_V']:.2f}", "mm"),
        ("$z_{\\mathrm{up}} = c\\cos\\gamma + 2h$, bottom of the upper layer", f"{lv['z_up']:.2f}", "mm"),
        ("$t_{\\mathrm{lo}},\\ t_{\\mathrm{up}}$", f"{t_lo:.2f}, {t_up:.2f}", "mm"),
        ("lean of the tab ends $h\\,|\\tan\\theta|$", f"{wb.h * abs(np.tan(th)):.3f}", "mm"),
        ("pad", f"{2 * wb.e_x:.1f} × {2 * wb.e_y:.1f} × {wb.h:.1f}", "mm"),
        ("rib, per half strip", f"{wb.strip_end() - (wb.e_x + wb.c * wb.sg):.1f} × {2 * wb.e_y:.1f} × {wb.h:.1f}", "mm"),
    ]
    return md_table(("quantity", "value", "unit"), rows)


def tab_check(wb, n=9):
    """Material of module O and its neighbours in the boxes under the central
    zone (z in (-h, 0)) and over the strip (z in (L_V, L_V + h)), and in the
    regions of the pad and the rib of Eq. (17), which follow the leaning tab ends."""
    lv = wb.sandwich_levels()
    q = quantities(wb)
    tn = np.tan(wb.theta)
    g = np.linspace(-0.98, 0.98, n)
    zs = np.linspace(0.02, 0.98, 5)
    xs = np.linspace(q["x_V"] + 1, wb.strip_end() - 1, 3 * n)
    under = np.array([[x * wb.e_x, y * wb.e_y, -z * wb.h] for x in g for y in g for z in zs])
    over = np.array([[x, y * wb.e_y, lv["L_V"] + z * wb.h] for x in xs for y in g for z in zs])
    pad = under.copy()
    pad[:, 1] *= 1 - np.maximum(0.0, pad[:, 2] * tn) / wb.e_y
    rib = over.copy()
    rib[:, 1] *= 1 - np.maximum(0.0, (rib[:, 2] - lv["L_V"]) * tn) / wb.e_y
    rows = []
    for label, P in (("box under the central zone, $-h < z < 0$", under),
                     ("region of the pad, Eq. (17)", pad),
                     ("box over the strip, $L_V < z < L_V + h$", over),
                     ("region of the rib, Eq. (17)", rib)):
        h = {k: v for k, v in _hits(wb, P).items() if v}
        rows.append((label, len(P), ", ".join(f"module {k}: {v}" for k, v in h.items()) or "none"))
    return md_table(("region", "points", "points inside a module"), rows)


def layer_clearance(wb):
    """Smallest distance in z between the layer faces and the material of the
    patch, over the rows -1, 0, +1 (whose neighbour rows are all in the patch)."""
    rows = []
    for which in ("lower", "upper"):
        segs = wb.layer_segments(which)
        y_lim = segs[1][1] if len(segs) > 2 else np.inf
        worst = (np.inf, None, None)
        for i, X, _ in _patch_meshes(wb):
            Xs = X[np.abs(X[:, 1]) <= y_lim]
            if not len(Xs):
                continue
            g = wb.layer_height(which, Xs[:, 1])
            c = (Xs[:, 2] - g) if which == "lower" else (g - Xs[:, 2])
            k = int(np.argmin(c))
            if c[k] < worst[0]:
                worst = (c[k], i, Xs[k])
        rows.append((which, f"{worst[0]:.3f}", worst[1], f"[{worst[2][0]:.1f}, {worst[2][1]:.1f}, {worst[2][2]:.1f}]",
                     f"{wb.h * (1 - np.cos(wb.theta)):.3f}"))
    return md_table(("layer", "smallest clearance [mm]", "module", "at [mm]", "$h(1 - \\cos\\theta)$ [mm]"), rows)


def kinks_table(wb):
    """Segments of the layer faces in the frame of module O, with the first kink
    against the closed form y_k = S_y - s_z cot(theta) - z_0 tan(theta/2)."""
    b = wb._quadrant_transforms()[1][1]
    lv = wb.sandwich_levels()
    rows = []
    for which in ("lower", "upper"):
        z0 = lv["z_lo" if which == "lower" else "z_up"]
        for k, (y0, y1, (c0, _, cy)) in enumerate(wb.layer_segments(which)):
            closed = ""
            if k == 0 and np.isfinite(y1):
                closed = f"{b[1] - b[2] / np.tan(wb.theta) - z0 * np.tan(wb.theta / 2):.3f}"
            rows.append((which, f"{y0:.3f}", f"{y1:.3f}" if np.isfinite(y1) else "∞", closed, f"{c0:.3f}",
                         f"{np.degrees(np.arctan(-cy)):.3f}"))
    return md_table(("layer", "from $y$ [mm]", "to $y$ [mm]", "kink, closed form [mm]", "height at $y = 0$ [mm]",
                     "slope [°]"), rows)


# ── pads, ribs, lower webs ────────────────────────────────────────────────────

def parts_check(wb, x_w, t_lw, n=1500):
    """Pads, ribs and lower webs of module O: volume of the mesh, exact volume,
    points inside the modules of the patch."""
    from .web import _area_centroid
    rows = []
    for name, (Xq, Fq) in (("pad", wb.pad_quarter()), ("rib", wb.rib_quarter()),
                           ("lower webs", wb.build_lower_web(x_w, t_lw))):
        X, F = wb.mirror_quarter(Xq, Fq, 0)
        v_mesh = solid_volume(X, F)
        if name == "lower webs":
            v_ex = wb.lower_web_volume(x_w, t_lw)
        elif name == "pad":
            s = max(0.0, -wb.h * np.tan(wb.theta))
            v_ex = 2 * wb.e_x * wb.h * (2 * wb.e_y - s)
        else:
            s = max(0.0, wb.h * np.tan(wb.theta))
            v_ex = 2 * (wb.strip_end() - (wb.e_x + wb.c * wb.sg)) * wb.h * (2 * wb.e_y - s)
        P = _inside_points(X, F, n)
        hits = {k: v for k, v in _hits(wb, P).items() if v}
        rows.append((name, f"{v_mesh / 1e3:.3f}", f"{v_ex / 1e3:.3f}", len(P),
                     ", ".join(f"module {k}: {v}" for k, v in hits.items()) or "none"))
    return md_table(("part of module $O$", "mesh [cm³]", "exact [cm³]", "points", "inside a module"), rows)


def _patch_bolts(wb):
    """Meshes of the TMSEB bolts of the patch (world = frame of module O)."""
    M = wb.__dict__.get("_sw_patch_bolts")
    if M is None:
        patch = wb.assemble_instructions("TMSE", sw.PATCH)
        M = [(np.asarray(bo["X"], float), _tris(bo["X"], bo["I"])) for bo in wb.assembly_bolts(assembled=patch, n_seg=12)]
        wb.__dict__["_sw_patch_bolts"] = M
    return M


def upper_web_check(wb, t_xz, t_yz, n=1500):
    """Upper webs of module O, from the plates up to the upper layer and to the
    end of the module: volume of the mesh against Eq. (20b), the part over the
    pocket and the part beyond it, the top faces on the layer face of Eq. (19),
    the ends of the webs, the TMSEB bolts along their length, and points of the
    webs against the patch and its bolts."""
    from .mapping import newell_normal, signed_volume
    X, F = wb.mirror_quarter(*wb.build_upper_web(t_xz, t_yz), 0)
    F = orient_faces(X, F)
    if signed_volume(X, F) < 0:
        F = [f[::-1] for f in F]
    v_mesh, v_ex = solid_volume(X, F), wb.upper_web_volume(t_xz, t_yz)
    v_pocket, v_web = wb.upper_web_volume_pocket(t_xz, t_yz), wb.web_volume(t_xz, t_yz)
    A, A_pocket = wb.upper_web_plan_area(t_xz, t_yz), wb.upper_web_plan_area(t_xz, t_yz, pocket=True)
    dev, a_top = 0.0, 0.0
    for f in F:
        nv = newell_normal(X[f])
        if nv[2] > 0.5 * np.linalg.norm(nv):
            dev = max(dev, float(np.abs(X[f][:, 2] - wb.layer_height("upper", X[f][:, 1])).max()))
            a_top += nv[2]
    P = _inside_points(X, F, n)
    hits = {k: v for k, v in _hits(wb, P).items() if v}
    hits_b = sum(int((np.abs(winding(P, Xb, Tb)) > 0.5).sum()) for Xb, Tb in _patch_bolts(wb))
    xz = X[np.abs(X[:, 1]) <= t_xz / 2 + 1e-9] if t_xz > 0 else np.zeros((0, 3))
    yz = X[np.abs(X[:, 0]) <= t_yz / 2 + 1e-9] if t_yz > 0 else np.zeros((0, 3))
    tb = wb.upper_web_t_bolts()
    flat = abs(wb.theta) < 1e-9
    rows = [
        ("$V_{\\mathrm{up}}$, mesh", f"{v_mesh / 1e3:.3f} cm³"),
        ("$V_{\\mathrm{up}}$, Eq. (20b)", f"{v_ex / 1e3:.3f} cm³"),
        ("over the pocket, $f_{\\mathrm{up}} = f$", f"{v_pocket / 1e3:.3f} cm³"
         + (f", $V_{{\\mathrm{{web}}}} + hA_{{\\mathrm{{pocket}}}}$ = {(v_web + wb.h * A_pocket) / 1e3:.3f} cm³" if flat else "")),
        ("beyond the pocket, to the end of the module", f"{(v_ex - v_pocket) / 1e3:.3f} cm³"),
        ("plan area of the webs $A$, area of the top faces in plan", f"{A / 1e2:.2f} cm², {a_top / 1e2:.2f} cm²"),
        ("top faces off the layer face, Eq. (19)", f"{dev:.1e} mm"),
        ("end of the $xz$ web, $x_V$ (the rib follows)",
         (f"{np.abs(xz[:, 0]).max():.1f} mm" if len(xz) else "none") + f", {wb.e_x + wb.c * wb.sg:.1f} mm"),
        ("end of the $yz$ web, $y^{\\urcorner}$, $S_y$",
         (f"{np.abs(yz[:, 1]).max():.1f} mm" if len(yz) else "none")
         + f", {wb.y_folded + wb.e_y:.1f} mm, {wb.module_ends()[1]:.1f} mm"),
        ("TMSEB bolts reached at $t_{xz}$, $t_{yz}$ along the webs, Eq. (14)",
         f"{tb[0]:.1f}, {tb[1]:.1f} mm; {wb.web_t_bolts('xz'):.1f}, {wb.web_t_bolts('yz'):.1f} mm"),
        (f"points of the webs ({len(P)}) inside a module", ", ".join(f"module {k}: {v}" for k, v in hits.items()) or "none"),
        ("the same points inside a TMSEB bolt of the patch", str(hits_b) if hits_b else "none"),
    ]
    return md_table(("upper webs, " + f"$t_{{xz}}$ = {t_xz:.0f} mm, $t_{{yz}}$ = {t_yz:.0f} mm", "value"), rows)


def obstacles_table(wb, t_lw, bolts=None):
    rows = [(name, f"{a:.1f}", f"{b:.1f}", f"[{a - t_lw / 2:.1f}, {b + t_lw / 2:.1f}]")
            for name, a, b in wb.lower_pocket_heads(bolts)]
    free = ", ".join(f"[{a:.1f}, {b:.1f}]" for a, b in wb.lower_web_free(t_lw, bolts))
    return md_table(("obstacle of the lower webs", "$x_{\\min}$ [mm]", "$x_{\\max}$ [mm]",
                     "blocked $x_w$ [mm]"), rows) + f"\n\nfree $x_w$ for $t_{{\\mathrm{{lw}}}}$ = {t_lw:.1f} mm: {free}"


def bolts_table(wb, t_lo, t_up, t_xz=0.0, t_yz=0.0, x_w=None, t_lw=0.0, bolts=None):
    rows = []
    for b in wb.sandwich_bolts(t_lo, t_up, bolts, t_xz, t_yz, x_w, t_lw):
        rows.append((b["layer"], f"[{b['x']:.1f}, {b['y']:.1f}]", f"{b['z_head']:.1f}", f"{b['z_nut']:.1f}",
                     f"{b['grip']:.1f}", b["seat"]))
    return md_table(("layer", "position on the quarter [mm]", "head at $z$ [mm]", "nut at $z$ [mm]", "grip [mm]",
                     "seat of the nut"), rows)


# ── quantities of the assembly ────────────────────────────────────────────────

def _bolt_count(wb, modules, positions):
    n = 0
    for m in modules:
        _, quarters = wb._catalogue_signs(m["type"])
        pts = {(round(sx * x, 6), round(sy * y, 6)) for x, y in positions for sx, sy in quarters}
        n += len(pts)
    return n


def quantities_table(wb, modules, t_lo, t_up, x_w, t_lw, bolts=None, t_xz=0.0, t_yz=0.0):
    bolts = wb.default_sandwich_bolts() if bolts is None else bolts
    rows = []
    if t_xz > 0 or t_yz > 0:
        Xq, Fq = wb.build_upper_web(t_xz, t_yz)
        vol = sum(solid_volume(*wb.mirror_quarter(Xq, Fq, m["type"])) for m in modules)
        rows.append(("upper webs up to the upper layer", f"$t_{{xz}}$ = {t_xz:.0f}, $t_{{yz}}$ = {t_yz:.0f}",
                     f"{vol / 1e6:.2f}", len(modules)))
    for which, t in (("lower layer", t_lo), ("upper layer", t_up)):
        X, F = sw.layer_solid(wb, modules, which.split()[0], t)
        S = sw.layer_section(wb, modules, which.split()[0], t)
        rows.append((which, f"{np.ptp(X[:, 0]):.0f} × {np.sum(np.linalg.norm(np.diff(S[: len(S) // 2], axis=0), axis=1)):.0f}"
                     f" × {t:.0f}", f"{solid_volume(X, F) / 1e6:.2f}", 1))
    for name, (Xq, Fq) in (("pads", wb.pad_quarter()), ("ribs", wb.rib_quarter()),
                           ("lower webs", wb.build_lower_web(x_w, t_lw))):
        vol = sum(solid_volume(*wb.mirror_quarter(Xq, Fq, m["type"])) for m in modules)
        rows.append((name, "per module", f"{vol / 1e6:.2f}", len(modules)))
    rows.append(("bolts, lower layer", f"$d_b$ = {wb.d_b:.0f} mm", "", _bolt_count(wb, modules, bolts["lower"])))
    rows.append(("bolts, upper layer", f"$d_b$ = {wb.d_b:.0f} mm", "", _bolt_count(wb, modules, bolts["upper"])))
    return md_table(("part", "size [mm]", "concrete [L]", "count"), rows)
