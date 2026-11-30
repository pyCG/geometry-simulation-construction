"""
Figures of the sandwich (sandwich.py) for notebooks/wb_web_sandwich.ipynb
(Figs. 7 to 10, the web figures are in web_figures.py).

    fig_levels     Fig. 7  layers, pads, ribs, upper and lower webs, bolts in the sections y = 0 and x = 0
    fig_plan       Fig. 8  plan of the quarter: bolts, obstacles and free positions of the lower webs
    fig_lower_web  Fig. 9  the lower web in its plane x = x_w and in plan
    fig_assembly   Fig. 10 the sandwich of the whole design assembly, 3D and cross-section

Run as a script to write every figure:

    python -m waterbomb.symmetric.sandwich_figures [--design NAME] [--out DIR]   (default outputs/web_sandwich/NAME)
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle

from . import sandwich as sw
from .mapping import orient_faces
from .sandwich_checks import design_assembly
from .web_checks import DESIGNS, design, design_units, quantities, theta_deg
from .web_envelope import envelope_at
from .web_figures import (BLACK, FILL_GREEN, FILL_MAIN, FILL_WARM, GHOST, GREEN, GREEN_PALE, HEAD, _finish, dim,
                          draw_plan_context, draw_solids, node, set_3d, slice_loops)

OUT = Path(__file__).resolve().parents[2] / "outputs" / "web_sandwich"
FILL_LAYER = (0.80, 0.84, 0.90)          # the layers, pads and ribs
EDGE_LAYER = (0.35, 0.42, 0.55)


def _patch(wb):
    """TMSE meshes of module O and its eight neighbours (world = frame of O)."""
    M = wb.__dict__.get("_sw_fig_patch")
    if M is None:
        M = [(m["index"], np.asarray(m["X"], float), orient_faces(np.asarray(m["X"], float), m["I"]))
             for m in wb.assemble_instructions("TMSE", sw.PATCH)]
        wb.__dict__["_sw_fig_patch"] = M
    return M


def _section_modules(ax, wb, axis, value, own_fill=FILL_WARM):
    for i, X, F in _patch(wb):
        for loop in slice_loops(X, F, axis, value):
            ax.add_patch(Polygon(loop, fc=own_fill if i == 0 else (0.93, 0.93, 0.93), ec=BLACK if i == 0 else GHOST,
                                 lw=0.8 if i == 0 else 0.6))


def _section_part(ax, X, F, axis, value, fc, ec, lw=0.8, z=3):
    for loop in slice_loops(X, F, axis, value):
        ax.add_patch(Polygon(loop, fc=fc, ec=ec, lw=lw, zorder=z))


def _layer_band(ax, wb, which, t, y_range):
    """Layer between its face towards the modules and the offset face, in the section x = const."""
    y = np.linspace(*y_range, 400)
    z_in = wb.layer_height(which, y)
    lv = wb.sandwich_levels()
    # the outer face is the inner one moved by t along each row normal; in z that is t / cos(slope)
    slope = np.gradient(z_in, y)
    z_out = z_in - t * np.sqrt(1 + slope**2) if which == "lower" else z_in + t * np.sqrt(1 + slope**2)
    ax.fill_between(y, z_in, z_out, fc=FILL_LAYER, ec=EDGE_LAYER, lw=0.8, zorder=2)


def _bolt(ax, x, z0, z1, r):
    ax.add_patch(Rectangle((x - r / 2, min(z0, z1)), r, abs(z1 - z0), fc=HEAD, ec=BLACK, lw=0.4, zorder=5))


# ── Fig. 7 ────────────────────────────────────────────────────────────────────

def fig_levels(wb, t_lo, t_up, x_w, t_lw, t_xz=0.0, t_yz=0.0, out=None, show=True, num=7):
    """(a) section y = 0 with layers, pad, ribs, upper and lower webs and bolts,
    (b) section x = 0 with the layer faces, the kinks and the upper webs, (c) zoom
    on the pad between the tab ends, (d) zoom on the rib between the tab ends
    (section through an upper bolt)."""
    wb.check_sandwich(t_lo, t_up, t_xz, t_yz, x_w, t_lw)        # only valid sandwiches are drawn
    q = quantities(wb)
    lv = wb.sandwich_levels()
    x_V, S_x, d_c = q["x_V"], wb.strip_end(), q["d_c"]
    bolts = wb.default_sandwich_bolts()
    seats = wb.sandwich_bolts(t_lo, t_up, bolts, t_xz, t_yz, x_w, t_lw)
    wb.build_lower_web(x_w, t_lw)
    X_lw, F_lw = wb.mirror_quarter(wb.X_ur_LWEB, wb.I_ur_SURFACES_LWEB, 0)
    upper = t_xz > 0 or t_yz > 0
    if upper:
        X_uw, F_uw = wb.mirror_quarter(*wb.build_upper_web(t_xz, t_yz), 0)
    X_pad, F_pad = wb.mirror_quarter(*wb.pad_quarter(), 0)
    X_rib, F_rib = wb.mirror_quarter(*wb.rib_quarter(), 0)
    r = wb.d_b

    fig = plt.figure(figsize=(14, 13.0))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.15, 0.75, 0.9], hspace=0.32, wspace=0.18)
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, :])
    ax_c, ax_d = fig.add_subplot(gs[2, 0]), fig.add_subplot(gs[2, 1])

    # (a) section y = 0
    _section_modules(ax_a, wb, 1, 1e-6)
    ax_a.fill_between([-S_x - 60, S_x + 60], lv["z_lo"] - t_lo, lv["z_lo"], fc=FILL_LAYER, ec=EDGE_LAYER, lw=0.8)
    ax_a.fill_between([-S_x - 60, S_x + 60], lv["z_up"], lv["z_up"] + t_up, fc=FILL_LAYER, ec=EDGE_LAYER, lw=0.8)
    _section_part(ax_a, X_pad, F_pad, 1, 1e-6, FILL_LAYER, EDGE_LAYER)
    _section_part(ax_a, X_rib, F_rib, 1, 1e-6, FILL_LAYER, EDGE_LAYER)
    _section_part(ax_a, X_lw, F_lw, 1, 1e-6, FILL_GREEN, GREEN_PALE)
    if upper:
        _section_part(ax_a, X_uw, F_uw, 1, 1e-6, FILL_GREEN, GREEN_PALE)
    for bo in seats:
        for s in ((1,) if bo["x"] == 0 else (1, -1)):
            _bolt(ax_a, s * bo["x"], bo["z_head"], bo["z_nut"], r)
    xr = S_x + 25
    dim(ax_a, (xr, lv["z_lo"] - t_lo), (xr, lv["z_lo"]), "$t_{\\mathrm{lo}}$", off=(18, 0))
    dim(ax_a, (xr, lv["z_lo"]), (xr, 0), "$h$", off=(12, 0))
    dim(ax_a, (xr + 45, 0), (xr + 45, lv["L_V"]), "$L_V = c\\cos\\gamma + h$", off=(48, 0))
    dim(ax_a, (xr, lv["L_V"]), (xr, lv["z_up"]), "$h$", off=(12, 0))
    dim(ax_a, (xr, lv["z_up"]), (xr, lv["z_up"] + t_up), "$t_{\\mathrm{up}}$", off=(18, 0))
    dim(ax_a, (-wb.e_x, lv["z_lo"] - t_lo - 12), (wb.e_x, lv["z_lo"] - t_lo - 12), "$2e_x$", off=(0, -10))
    dim(ax_a, (x_V, lv["z_up"] + t_up + 12), (S_x, lv["z_up"] + t_up + 12), "rib, $x_V \\leq x \\leq S_x$", off=(0, 11))
    dim(ax_a, (0, lv["z_lo"] - t_lo - 34), (x_w, lv["z_lo"] - t_lo - 34), "$x_w$", off=(0, -10), color=GREEN)
    ax_a.annotate("pad", (wb.e_x * 0.6, lv["z_lo"] / 2), xytext=(-wb.e_x - 70, lv["z_lo"] / 2 - 4), fontsize=8,
                  color=EDGE_LAYER, arrowprops=dict(arrowstyle="-", lw=0.5, color=EDGE_LAYER), zorder=6)
    for x in (x_w, -x_w):
        ax_a.text(x, 0.45 * d_c, "lower web", color=GREEN, ha="center", fontsize=8, zorder=6, rotation=90)
    if upper:
        ax_a.annotate("upper web", (-0.5 * (wb.e_x + x_V), lv["z_up"] - 0.3 * wb.h),
                      xytext=(-0.5 * (wb.e_x + x_V), lv["z_up"] + t_up + 22), fontsize=8, color=GREEN, ha="center",
                      arrowprops=dict(arrowstyle="-", lw=0.5, color=GREEN), zorder=6)
    ax_a.text(-0.5 * (x_V + S_x), lv["z_up"] + t_up / 2, "upper layer", ha="center", va="center", fontsize=8, color=EDGE_LAYER)
    ax_a.text(-0.5 * (x_V + S_x), lv["z_lo"] - t_lo / 2, "lower layer", ha="center", va="center", fontsize=8, color=EDGE_LAYER)
    ax_a.set_aspect("equal")
    ax_a.set_xlim(-S_x - 60, S_x + 140)
    ax_a.set_ylim(lv["z_lo"] - t_lo - 60, lv["z_up"] + t_up + 40)
    ax_a.set_xlabel("$x$")
    ax_a.set_ylabel("$z$")
    ax_a.set_title("(a) section $y = 0$: layers, pad, ribs, " + ("upper webs, " if upper else "")
                   + "lower webs at $x = \\pm x_w$ and bolts")

    # (b) section x = 0 across the rows
    yr = (-q["S_y"] * 1.6, q["S_y"] * 1.6)
    _section_modules(ax_b, wb, 0, 1e-6)
    _layer_band(ax_b, wb, "lower", t_lo, yr)
    _layer_band(ax_b, wb, "upper", t_up, yr)
    _section_part(ax_b, X_pad, F_pad, 0, 1e-6, FILL_LAYER, EDGE_LAYER)
    if upper:
        _section_part(ax_b, X_uw, F_uw, 0, 1e-6, FILL_GREEN, GREEN_PALE)
    for y0, y1, _ in wb.layer_segments("lower")[:-1]:
        for s in (1, -1):
            ax_b.axvline(s * y1, color=GHOST, lw=0.6, ls=(0, (3, 2)))
    ax_b.set_aspect("equal")
    ax_b.set_xlim(*yr)
    ax_b.set_xlabel("$y$")
    ax_b.set_ylabel("$z$")
    ax_b.set_title(f"(b) section $x = 0$, $\\theta$ = {theta_deg(wb):.1f}°, kinks dashed"
                   + (", upper web up to the upper layer" if upper else ""))

    # (c) the pad between the tab ends, (d) the rib between the tab ends (plane of an upper bolt)
    for ax, axis_val, z_c, part, title in (
            (ax_c, 1e-6, lv["z_lo"] / 2, (X_pad, F_pad), "(c) pad under the central zone, $x = 0$"),
            (ax_d, bolts["upper"][0][0], (lv["L_V"] + lv["z_up"]) / 2, (X_rib, F_rib),
             f"(d) rib over the strip, $x$ = {bolts['upper'][0][0]:.0f} mm")):
        _section_modules(ax, wb, 0, axis_val)
        _section_part(ax, *part, 0, axis_val, FILL_LAYER, EDGE_LAYER)
        lo, hi = (lv["z_lo"] - t_lo, lv["z_lo"]) if ax is ax_c else (lv["z_up"], lv["z_up"] + t_up)
        ax.fill_between([-3 * wb.e_y, 3 * wb.e_y], lo, hi, fc=FILL_LAYER, ec=EDGE_LAYER, lw=0.8)
        _bolt(ax, 0.0, lv["z_lo"] - t_lo if ax is ax_c else lv["z_up"] + t_up, wb.h if ax is ax_c else d_c, r)
        dim(ax, (-wb.e_y, z_c + (wb.h if ax is ax_c else -wb.h) * 0.9), (wb.e_y, z_c + (wb.h if ax is ax_c else -wb.h) * 0.9),
            "$2e_y$", off=(0, 5 if ax is ax_c else -5))
        ax.set_aspect("equal")
        ax.set_xlim(-2.5 * wb.e_y, 2.5 * wb.e_y)
        ax.set_ylim(z_c - 2.2 * wb.h, z_c + 2.2 * wb.h)
        ax.set_xlabel("$y$")
        ax.set_title(title)
    lean = wb.h * abs(np.tan(wb.theta))
    ax_c.text(0, lv["z_lo"] - t_lo - 6, f"lean of the tab ends $h|\\tan\\theta|$ = {lean:.2f} mm", ha="center",
              va="top", fontsize=8)
    fig.suptitle(f"Fig. {num}  Sandwich in the frame of module $O$, $\\theta$ = {theta_deg(wb):.1f}° "
                 "(module $O$ warm, neighbours grey, layers blue, webs green)", y=0.97)
    return _finish(fig, out, f"fig{num}_levels.png", show)


# ── Fig. 8 ────────────────────────────────────────────────────────────────────

def fig_plan(wb, t_lw, x_w=None, out=None, show=True, num=8):
    """Plan of the half module x >= 0: central zone and pad, strip and rib, the
    lower webs up to the end of the module, the obstacles in their space (nuts
    of the upper bolts, the parts of the TMSEB bolts under the plates) and the
    free positions of the lower web."""
    q = quantities(wb)
    x_V, S_x = q["x_V"], wb.strip_end()
    bolts = wb.default_sandwich_bolts()
    free = wb.lower_web_free(t_lw)
    x_w = 0.5 * sum(max(free, key=lambda ab: ab[1] - ab[0])) if x_w is None else x_w
    r = wb.layer_bolt_size()[1] / 2
    S_y = wb.module_ends()[1]

    fig, ax = plt.subplots(figsize=(9, 11))
    draw_plan_context(ax, wb)
    ax.add_patch(Rectangle((-wb.e_x, -wb.e_y), 2 * wb.e_x, 2 * wb.e_y, fc=FILL_LAYER, ec=EDGE_LAYER, lw=1.0, zorder=3))
    ax.add_patch(Rectangle((x_V, -wb.e_y), S_x - x_V, 2 * wb.e_y, fc=FILL_LAYER, ec=EDGE_LAYER, lw=1.0, alpha=0.7, zorder=3))
    wb.build_lower_web(x_w, t_lw)
    X_lw, F_lw = wb.mirror_quarter(wb.X_ur_LWEB, wb.I_ur_SURFACES_LWEB, 0)
    for f in F_lw:
        P = X_lw[list(f)]
        if np.ptp(P[:, 2]) < 1e-9 or True:
            ax.add_patch(Polygon(P[:, :2], fc=FILL_GREEN, ec="none", lw=0, alpha=0.6, zorder=3.5))
    for x, y in bolts["lower"]:
        ax.add_patch(plt.Circle((x, y), r, fc=HEAD, ec=BLACK, lw=0.5, zorder=5))
    for x, y in bolts["upper"]:
        ax.add_patch(plt.Circle((x, y), r, fc=HEAD, ec=BLACK, lw=0.5, zorder=5))
    for _, _, x0, x1, y0, y1 in wb.web_space_bolts("lower"):           # TMSEB bolt parts under the plates
        for sy in (1, -1):
            ax.add_patch(Rectangle((x0, min(sy * y0, sy * y1)), x1 - x0, y1 - y0, fc="white", ec=HEAD, lw=1.0,
                                   hatch="////", zorder=5))
    # free positions of the lower web along x, under the plan
    y_bar = -S_y - 60
    ax.plot([x_V + t_lw / 2, S_x - t_lw / 2], [y_bar, y_bar], color=GHOST, lw=6, solid_capstyle="butt")
    for a, b in free:
        ax.plot([a, b], [y_bar, y_bar], color=GREEN, lw=6, solid_capstyle="butt")
    ax.plot([x_w], [y_bar], "v", color=BLACK, ms=7)
    ax.text(x_V, y_bar - 28, f"free $x_w$ (green), blocked (grey), chosen ▼", fontsize=9)
    dim(ax, (0, -S_y - 120), (x_w, -S_y - 120), "$x_w$", off=(0, -12), color=GREEN)
    node(ax, (x_V, wb.e_y), "$V^{\\urcorner}$", off=(-8, 8))
    node(ax, (S_x, 0), "$S_x$", off=(4, 6))
    ax.set_aspect("equal")
    ax.set_xlim(-60, S_x + 40)
    ax.set_ylim(-S_y - 160, S_y + 20)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.set_title(f"Fig. {num}  Half module in plan, bolts and obstacles of the lower webs")
    return _finish(fig, out, f"fig{num}_plan.png", show)


# ── Fig. 9 ────────────────────────────────────────────────────────────────────

def fig_lower_web(wb, x_w, t_lw, t_lo, out=None, show=True, num=9):
    """The lower web in its plane x = x_w, from the lower layer up to the lowest
    plate (the envelope f_lo, dashed) and to the end of module O."""
    q = quantities(wb)
    lv = wb.sandwich_levels()
    wb.build_lower_web(x_w, t_lw)
    X_lw, F_lw = wb.mirror_quarter(wb.X_ur_LWEB, wb.I_ur_SURFACES_LWEB, 0)
    fig, ax = plt.subplots(figsize=(13, 4.6))
    _section_modules(ax, wb, 0, x_w)
    yr = (-q["S_y"] * 1.2, q["S_y"] * 1.2)
    _layer_band(ax, wb, "lower", t_lo, yr)
    _section_part(ax, X_lw, F_lw, 0, x_w, FILL_GREEN, GREEN_PALE)
    y = np.linspace(0, yr[1], 1200)
    zc, _ = envelope_at(wb, "lower", np.c_[np.full_like(y, x_w), y])
    for s in (1, -1):
        ax.plot(s * y, zc, color=BLACK, lw=0.6, ls=(0, (2, 2)))
    for y0, y1, _ in wb.layer_segments("lower")[:-1]:
        for s in (1, -1):
            ax.axvline(s * y1, color=GHOST, lw=0.6, ls=(0, (3, 2)))
    dim(ax, (-wb.e_y, lv["z_lo"] - t_lo - 12), (wb.e_y, lv["z_lo"] - t_lo - 12), "$2e_y$", off=(0, -10))
    ax.text(0, 0.5 * (lv["z_lo"] + q["d_c"]), "lower web", color=GREEN, ha="center")
    ax.set_aspect("equal")
    ax.set_xlim(*yr)
    ax.set_ylim(min(lv["z_lo"] - t_lo, wb.layer_height("lower", yr[1]) - t_lo) - 30, lv["L_V"] + 30)
    ax.set_xlabel("$y$")
    ax.set_ylabel("$z$")
    ax.set_title(f"Fig. {num}  Lower web in the plane $x = x_w$ = {x_w:.1f} mm, $t_{{\\mathrm{{lw}}}}$ = {t_lw:.0f} mm: "
                 "from the lower layer to the lowest plate (dashed) and to the end of module $O$, kinks of the layer grey")
    return _finish(fig, out, f"fig{num}_lower_web.png", show)


# ── Fig. 10 ──────────────────────────────────────────────────────────────────

def _module_items(wb, x_w, t_lw, t_xz=0.0, t_yz=0.0, A=np.eye(3), b=np.zeros(3), part=0, main=True):
    X_SE, F_SE = wb.catalogue_surfaces("TMSE", part)
    tf = lambda X: np.asarray(X, float) @ A.T + b
    items = [(tf(X_SE), orient_faces(X_SE, F_SE), FILL_MAIN if main else (0.95, 0.95, 0.95), (0, 0, 0))]
    for Xq, Fq in (wb.pad_quarter(), wb.rib_quarter()):
        X, F = wb.mirror_quarter(Xq, Fq, part)
        items.append((tf(X), F, FILL_LAYER, (0, 0, 0)))
    if t_lw > 0:
        wb.build_lower_web(x_w, t_lw)
        X, F = wb.mirror_quarter(wb.X_ur_LWEB, wb.I_ur_SURFACES_LWEB, part)
        items.append((tf(X), F, FILL_GREEN, (0, 0, 0)))
    if t_xz > 0 or t_yz > 0:
        X, F = wb.mirror_quarter(*wb.build_upper_web(t_xz, t_yz), part)
        items.append((tf(X), F, FILL_GREEN, (0, 0, 0)))
    return items


def fig_assembly(wb, modules, t_lo, t_up, x_w, t_lw, out=None, show=True, size=90.0, num=10, with_3d=True):
    """(a) the sandwich of the design assembly, the upper layer cut away over
    one half, (b) its cross-section at the middle of the length, layers and
    modules, the curved rows turned so that the crown is on top."""
    rows = sw.assembly_rows(wb, modules, wb.sandwich_levels()["z_lo"])
    phi = -np.mean([r[0] for r in rows])                  # turn the assembly so that the mean row is level
    c, s = np.cos(phi), np.sin(phi)
    R = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    rot = lambda X: np.asarray(X, float) @ R.T

    X_lo, F_lo = sw.layer_solid(wb, modules, "lower", t_lo)
    X_up, F_up = sw.layer_solid(wb, modules, "upper", t_up)
    x_mid = 0.5 * (X_lo[:, 0].min() + X_lo[:, 0].max())
    X_up_half = X_up.copy()
    X_up_half[X_up_half[:, 0] > x_mid, 0] = x_mid           # upper layer over one half only

    fig = plt.figure(figsize=(14, 11.0) if with_3d else (14, 4.0))
    gs = fig.add_gridspec(2 if with_3d else 1, 1, height_ratios=[2.2, 1.0] if with_3d else [1.0], hspace=0.08)
    items = [(rot(X_lo), F_lo, FILL_LAYER, (0, 0, 0)), (rot(X_up_half), F_up, FILL_LAYER, (0, 0, 0))]
    pts = [rot(X_lo), rot(X_up)]
    for m in (modules if with_3d else []):
        A, b = m["transform"]
        for X, F, col, _ in _module_items(wb, x_w, t_lw, A=A, b=b, part=m["type"], main=False):
            items.append((rot(X), F, FILL_MAIN if col == (0.95, 0.95, 0.95) else col, (0, 0, 0)))
    if with_3d:
        ax = fig.add_subplot(gs[0], projection="3d")
        draw_solids(ax, items, size=size)
        P = np.vstack(pts)
        set_3d(ax, P.min(axis=0), P.max(axis=0), elev=26, azim=-62)
        ax.set_title("(a) the sandwich, upper layer cut back over one half")

    ax2 = fig.add_subplot(gs[1 if with_3d else 0])
    for m in modules:
        A, b = m["transform"]
        X, F = wb.catalogue_surfaces("TMSE", m["type"])
        Xw = rot(np.asarray(X, float) @ A.T + b)
        for loop in slice_loops(Xw, orient_faces(Xw, F), 0, x_mid + 1e-6):
            ax2.add_patch(Polygon(loop, fc=FILL_WARM, ec=BLACK, lw=0.5))
    for which, t in (("lower", t_lo), ("upper", t_up)):
        S = sw.layer_section(wb, modules, which, t) @ R[1:, 1:].T
        ax2.add_patch(Polygon(S, fc=FILL_LAYER, ec=EDGE_LAYER, lw=0.8))
    ax2.set_aspect("equal")
    ax2.autoscale_view()
    ax2.set_xlabel("$y$")
    ax2.set_ylabel("$z$")
    ax2.set_title(("(b) " if with_3d else "") + f"cross-section at $x$ = {x_mid:.0f} mm")
    fig.suptitle(f"Fig. {num}  Sandwich of the {'flat' if abs(wb.theta) < 1e-9 else 'curved'} assembly, "
                 f"{len(modules)} pieces, $\\theta$ = {theta_deg(wb):.1f}°", y=0.97)
    return _finish(fig, out, f"fig{num}_sandwich_assembly.png", show)


# ── script ────────────────────────────────────────────────────────────────────

def default_x_w(wb, t_lw):
    """Middle of the widest free interval of the lower web."""
    free = wb.lower_web_free(t_lw)
    return 0.5 * sum(max(free, key=lambda ab: ab[1] - ab[0]))


def all_figures(wb, modules, t_lo, t_up, x_w, t_lw, out=OUT, show=False, t_xz=0.0, t_yz=0.0):
    figs = [
        fig_levels(wb, t_lo, t_up, x_w, t_lw, t_xz, t_yz, out=out, show=show),
        fig_plan(wb, t_lw, x_w, out=out, show=show),
        fig_lower_web(wb, x_w, t_lw, t_lo, out=out, show=show),
        fig_assembly(wb, modules, t_lo, t_up, x_w, t_lw, out=out, show=show, with_3d=False),
    ]
    return figs if not show else None


def main(argv=None):
    p = argparse.ArgumentParser(description="Figures of the sandwich of the module assembly")
    p.add_argument("--design", choices=sorted(DESIGNS), default="vault")
    p.add_argument("--out", type=Path, default=None, help="default outputs/web_sandwich/<design>")
    p.add_argument("--n-x", type=int, default=None, help="units in x, default that of the design")
    p.add_argument("--n-y", type=int, default=None, help="units in y, default that of the design")
    a = p.parse_args(argv)
    out = a.out or OUT / a.design
    import matplotlib
    matplotlib.use("Agg")
    wb, _ = design(a.design)
    n_x, n_y = design_units(a.design)
    modules = design_assembly(wb, a.n_x or n_x, a.n_y or n_y)
    t, t_web = wb.h, wb.layer_bolt_size()[1]
    for fig in all_figures(wb, modules, t, t, default_x_w(wb, t), t, out=out, t_xz=t_web, t_yz=t_web):
        plt.close(fig)
    print(f"{DESIGNS[a.design][0]}: figures in {out}")


if __name__ == "__main__":
    main()
