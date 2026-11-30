"""
Figures of the notebook WB_façade.ipynb (flat WB 2.0 modules, cut along x
through the slit start).  Every function draws from the package geometry
and the closed forms of facade_cut, and saves into outputs/facade.
"""
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.patches import FancyArrowPatch

from . import facade_cut as fc

logging.getLogger("fontTools").setLevel(logging.ERROR)   # font timestamps logged on PDF save

OUT = Path(__file__).resolve().parents[2] / "outputs" / "facade"

GREY, GREY_E = "#d9d6d0", "#6f6a62"
GREEN, GREEN_E = "#cfe3c4", "#2b9118"
RED, BLUE, BLACK = "#d62728", "#1f4fbf", "#000000"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "Liberation Serif"],
    "mathtext.fontset": "cm",
    "font.size": 10,
    "pdf.fonttype": 42,
})


def _save(fig, out, name):
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / f"{name}.pdf")
        fig.savefig(out / f"{name}.png", dpi=160)


def _title(fig, ax, text):
    """Panel title above the axes, left aligned (FIGURE_STYLE.md, sec. 2)."""
    bb = ax.get_position()
    fig.text(bb.x0, bb.y1 + 0.012, text, ha="left", va="baseline", fontsize=10)


def module_mesh(wb, kind="TMSE"):
    """Nodes and faces of the full module (catalogue type E)."""
    X, F = wb.catalogue_surfaces(kind, 0)
    return np.asarray(X, float), [list(f) for f in F]


def placed(X, A, b, u=(0.0, 0.0, 0.0)):
    """Nodes of a placed copy, A X + b + u."""
    return X @ np.asarray(A).T + np.asarray(b) + np.asarray(u)


def neighbours(wb):
    """(name, A, b) of module i and of its four diagonal neighbours."""
    T = wb._quadrant_transforms()
    names = {1: "j^{\\urcorner}", 2: "j^{\\ulcorner}", 3: "j^{\\llcorner}", 4: "j^{\\lrcorner}"}
    return [("i", np.eye(3), np.zeros(3))] + [(names[q], A, b) for q, (A, b) in T.items()]


def _plan_faces(ax, X, F, fc_, ec, alpha=1.0, lw=0.3, z=1):
    polys = [X[f][:, :2] for f in F if len(f) >= 3]
    ax.add_collection(PolyCollection(polys, facecolors=fc_, edgecolors=ec, linewidths=lw,
                                     alpha=alpha, zorder=z))


def fig_plan(wb, out=OUT, num=1):
    """Plan of module i with its four neighbours: fold lines, slits, the
    centres P of the half-turns and the cut lines y = +-y_P."""
    f = fc.closed_forms(wb)
    X, F = module_mesh(wb)
    fig = plt.figure(figsize=(7.4, 5.6))
    ax = fig.add_axes([0.08, 0.08, 0.60, 0.84])
    for name, A, b in neighbours(wb):
        Xp = placed(X, A, b)
        if name == "i":
            _plan_faces(ax, Xp, F, GREY, GREY_E, alpha=0.85, z=3)
        else:
            _plan_faces(ax, Xp, F, GREEN, GREEN_E, alpha=0.35, z=2)
        cx, cy = b[0], b[1]
        ax.plot(cx, cy, "o", color=BLACK, ms=3, zorder=6)
        ax.annotate(f"$O_{{{name}}}$" if name != "i" else "$O_i$", (cx, cy), xytext=(4, -10),
                    textcoords="offset points", fontsize=10, zorder=6)
    S_x, S_y, y_P = f["S_x"], f["S_y"], f["y_P"]
    ys = np.array([wb.e_y, wb.e_y + f["w"]])
    for sx in (1, -1):
        for sy in (1, -1):
            # fold line V-U of module i, slit from P to the end of the fold
            ax.plot(sx * fc.ridge_x(wb, ys), sy * ys, color=RED, lw=1.0, zorder=5)
            yk = np.array([y_P, wb.e_y + f["w"]])
            ax.plot(sx * fc.midline_x(wb, yk), sy * yk, color=RED, lw=2.6, zorder=5,
                    solid_capstyle="butt")
            ax.plot(sx * S_x / 2, sy * y_P, "o", ms=5, mfc="white", mec=RED, mew=1.2, zorder=7)
    ax.annotate("$P$", (S_x / 2, y_P), xytext=(7, -4), textcoords="offset points",
                color=RED, fontsize=11, zorder=7)
    for sy in (1, -1):
        ax.axhline(sy * y_P, color=BLUE, lw=0.9, ls=(0, (6, 3)), zorder=4)
    ax.annotate("$y = y_P$", (-S_x * 1.45, y_P), xytext=(0, 4), textcoords="offset points",
                color=BLUE, fontsize=10)
    ax.set_xlim(-1.55 * S_x, 1.55 * S_x)
    ax.set_ylim(-1.5 * S_y, 1.5 * S_y)
    ax.set_aspect("equal")
    ax.set_xlabel("$x$ [mm]")
    ax.set_ylabel("$y$ [mm]")
    _title(fig, ax, "a) module $i$ and its four neighbours")

    # b) zoom on P: the two ridges, the slit midline and the offset e_r
    bx = fig.add_axes([0.74, 0.42, 0.24, 0.50])
    yy = np.array([y_P - 70, y_P + 70])
    bx.plot(fc.ridge_x(wb, yy), yy, color=GREY_E, lw=1.2)
    bx.plot(S_x - fc.ridge_x(wb, S_y - yy), yy, color=GREEN_E, lw=1.2)
    yk = np.array([y_P, y_P + 70])
    bx.plot(fc.midline_x(wb, yk), yk, color=RED, lw=2.6, solid_capstyle="butt")
    bx.axhline(y_P, color=BLUE, lw=0.9, ls=(0, (6, 3)))
    bx.plot(S_x / 2, y_P, "o", ms=5, mfc="white", mec=RED, mew=1.2, zorder=7)
    bx.annotate("$P$", (S_x / 2, y_P), xytext=(4, -13), textcoords="offset points", color=RED)
    x_r = f["x_r"]
    y_d = y_P - 40
    xa, xb = fc.ridge_x(wb, y_d), S_x - fc.ridge_x(wb, S_y - y_d)
    bx.annotate("", (xa, y_d), (xb, y_d), arrowprops=dict(arrowstyle="<->", lw=0.7, shrinkA=0, shrinkB=0))
    bx.annotate("$e_r$", ((xa + xb) / 2, y_d), xytext=(-3, 4), textcoords="offset points")
    bx.annotate("ridge of $i$", (fc.ridge_x(wb, y_P - 62) - 22, y_P - 62), xytext=(-6, -10),
                textcoords="offset points", fontsize=8, color=GREY_E)
    bx.annotate("ridge of $j^{\\urcorner}$", (S_x - fc.ridge_x(wb, S_y - y_P - 62), y_P - 62),
                xytext=(4, 6), textcoords="offset points", fontsize=8, color=GREEN_E)
    arr = FancyArrowPatch((S_x / 2, y_P), (S_x / 2 + 40 * f["d"][0], y_P + 40 * f["d"][1]),
                          arrowstyle="-|>", mutation_scale=9, color=BLACK, lw=1.0, zorder=8)
    bx.add_patch(arr)
    bx.annotate("$\\boldsymbol{d}$", (S_x / 2 + 40 * f["d"][0], y_P + 40 * f["d"][1]),
                xytext=(-13, 0), textcoords="offset points")
    bx.set_xlim(S_x / 2 - 30, S_x / 2 + 30)
    bx.set_ylim(y_P - 70, y_P + 70)
    bx.set_aspect("equal")
    bx.tick_params(labelsize=8)
    _title(fig, bx, "b) slit start")
    _save(fig, out, f"fig{num}_plan")
    return fig


def _section(ax, cols, A, b, y, x, color, edge, cut=False, z=2):
    """Section of a placed module by the plane y = const, from its columns."""
    pts = np.column_stack([x, np.full_like(x, y)])
    zc = fc.place_columns(cols, pts, A, b, cut=cut)
    for k in range(0, zc.shape[1], 2):
        lo, hi = zc[:, k], zc[:, k + 1]
        ok = ~np.isnan(lo)
        ax.fill_between(x, lo, hi, where=ok, color=color, ec=edge, lw=0.6, zorder=z, interpolate=False)
    return zc


def fig_sections(wb, out=OUT, num=2):
    """Sections of module i and of j^ur by y = y_P and by a plane through
    the slit of i, and the gap g of Eq. (12) at y = y_P."""
    f = fc.closed_forms(wb)
    cols, tm = fc.Columns(wb, "TMSE"), fc.Columns(wb, "TM")
    A, b = wb._quadrant_transforms()[1]
    I3, o = np.eye(3), np.zeros(3)
    S_x, y_P, h, x_r, e_r, zr = f["S_x"], f["y_P"], wb.h, f["x_r"], f["e_r"], f["z"]
    x = np.linspace(0.0137, S_x - 0.0137, 4000)
    fig = plt.figure(figsize=(7.4, 6.4))
    ax = fig.add_axes([0.08, 0.60, 0.88, 0.33])
    y_a = y_P - 60
    zi = _section(ax, cols, I3, o, y_a, x, GREY, GREY_E)
    zj = _section(ax, cols, A, b, y_a, x, GREEN, GREEN_E, z=3)
    ax.set_aspect("equal")
    ax.set_xlim(0, S_x)
    ax.set_xlabel("$x$ [mm]")
    ax.set_ylabel("$z$ [mm]")
    for xl, zc, lab, col in ((40, zi, "$i$", GREY_E), (S_x - 40, zj, "$j^{\\urcorner}$", GREEN_E)):
        k = np.argmin(np.abs(x - xl))
        ax.annotate(lab, (xl, np.nanmax(zc[k]) + 2), color=col, ha="center")
    _title(fig, ax, "a) section $y = y_P - 60$ mm")

    # b), c) zooms on the crossing below and above P, with the region R of Eq. (13)
    for k, (yy, label) in enumerate([(y_P - 60, "b) slit of $j^{\\urcorner}$, $y = y_P - 60$ mm"),
                                     (y_P + 60, "c) slit of $i$, $y = y_P + 60$ mm")]):
        bx = fig.add_axes([0.08 + 0.33 * k, 0.10, 0.27, 0.36])
        xr = fc.ridge_x(wb, yy)
        xz = np.linspace(xr - 14, xr + e_r + 14, 2000)
        _section(bx, cols, I3, o, yy, xz, GREY, GREY_E)
        _section(bx, cols, A, b, yy, xz, GREEN, GREEN_E, z=3)
        R = np.array([[xr, zr], [xr + e_r / 2, zr - h / 2], [xr + e_r, zr], [xr + e_r / 2, zr + h / 2], [xr, zr]])
        bx.plot(R[:, 0], R[:, 1], color=RED, lw=0.9, ls=(0, (3, 2)), zorder=6)
        bx.plot([xr, xr], [zr, zr + h], color=BLACK, lw=0.6, zorder=6)
        bx.annotate("", (xr, zr - 9), (xr + e_r, zr - 9),
                    arrowprops=dict(arrowstyle="<->", lw=0.7, shrinkA=0, shrinkB=0))
        bx.annotate("$e_r$", (xr + e_r / 2, zr - 9), xytext=(-5, -11), textcoords="offset points")
        bx.annotate("$\\mathcal{R}$", (xr + e_r / 2, zr), xytext=(-4, -3), textcoords="offset points",
                    color=RED, fontsize=9, zorder=7)
        bx.set_aspect("equal")
        bx.set_xlim(xz[0], xz[-1])
        bx.set_ylim(zr - 22, zr + 22)
        bx.tick_params(labelsize=8)
        bx.set_xlabel("$x$ [mm]")
        _title(fig, bx, label)

    # d) gap g of Eq. (12) at y = y_P, package lower surfaces against Eq. (12)
    cx = fig.add_axes([0.75, 0.10, 0.22, 0.36])
    pts = np.column_stack([x, np.full_like(x, y_P)])
    g = fc.place_columns(tm, pts)[:, 0] - fc.place_columns(tm, pts, A, b)[:, 0]
    cx.plot(x, g / h, color=BLACK, lw=1.0)
    g_cf = np.where(x <= x_r, h, np.where(x >= x_r + e_r, -h, f["cot"] * (2 * x_r + e_r - 2 * x)))
    cx.plot(x, g_cf / h, color=RED, lw=0.8, ls=(0, (4, 2)))
    for v in (1, -1):
        cx.axhline(v, color=BLUE, lw=0.6, ls=":")
    cx.set_xlim(x_r - 25, x_r + e_r + 25)
    cx.set_ylim(-1.6, 1.6)
    cx.set_xlabel("$x$ [mm]")
    cx.set_ylabel("$g / h$ [--]")
    cx.tick_params(labelsize=8)
    _title(fig, cx, "d) gap at $y = y_P$")
    _save(fig, out, f"fig{num}_sections")
    return fig


def corner_piece(wb, sx=1, sy=1):
    """Plan polygon of the corner piece removed by the cut, Eq. (15)."""
    f = fc.closed_forms(wb)
    y_t = f["S_y"] - wb.e_y
    P = np.array([[f["S_x"] / 2, f["y_P"]], [f["S_x"], f["y_P"]], [f["S_x"], y_t],
                  [float(fc.midline_x(wb, y_t)), y_t]])
    return P * [sx, sy]


def fig_cut(wb, out=OUT, num=3):
    """Plan of module i with the four corner pieces of the cut, and the
    sections of the cut modules i and j^ur below and above P."""
    f = fc.closed_forms(wb)
    X, F = module_mesh(wb)
    cols = fc.Columns(wb, "TMSE")
    A, b = wb._quadrant_transforms()[1]
    S_x, y_P, h, zr, e_r = f["S_x"], f["y_P"], wb.h, f["z"], f["e_r"]
    fig = plt.figure(figsize=(7.4, 5.0))
    ax = fig.add_axes([0.07, 0.10, 0.36, 0.80])
    _plan_faces(ax, X, F, GREY, GREY_E, alpha=0.9, z=2)
    for sx in (1, -1):
        for sy in (1, -1):
            Q = corner_piece(wb, sx, sy)
            ax.fill(Q[:, 0], Q[:, 1], facecolor="white", edgecolor=RED, hatch="////", lw=1.0, zorder=4)
            ax.plot([0.0, sx * S_x], [sy * y_P, sy * y_P], color=BLUE, lw=0.8, ls=(0, (6, 3)), zorder=5)
            ax.plot(sx * S_x / 2, sy * y_P, "o", ms=4, mfc="white", mec=RED, mew=1.1, zorder=6)
    ax.annotate("$\\mathcal{Q}^{\\urcorner}_i$", corner_piece(wb).mean(axis=0), ha="center", color=RED,
                fontsize=11, zorder=7, bbox=dict(fc="white", ec="none", pad=1))
    ax.annotate("$P$", (S_x / 2, y_P), xytext=(-12, -12), textcoords="offset points", color=RED, zorder=7)
    ax.annotate("$y_P$", (-S_x, y_P), xytext=(2, 3), textcoords="offset points", color=BLUE, zorder=7)
    ax.set_aspect("equal")
    ax.set_xlim(-S_x - 10, S_x + 10)
    ax.set_ylim(-f["S_y"], f["S_y"])
    ax.set_xlabel("$x$ [mm]")
    ax.set_ylabel("$y$ [mm]")
    _title(fig, ax, "a) cut module $i$")
    I3, o = np.eye(3), np.zeros(3)
    for k, (yy, label) in enumerate([(y_P - 60, "b) cut modules, $y = y_P - 60$ mm"),
                                     (y_P + 60, "c) cut modules, $y = y_P + 60$ mm")]):
        bx = fig.add_axes([0.52, 0.56 - 0.46 * k, 0.45, 0.32])
        xr = fc.ridge_x(wb, yy)
        xz = np.linspace(xr - 45, xr + e_r + 45, 3000)
        _section(bx, cols, I3, o, yy, xz, GREY, GREY_E, cut=True)
        _section(bx, cols, A, b, yy, xz, GREEN, GREEN_E, cut=True, z=3)
        R = np.array([[xr, zr], [xr + e_r / 2, zr - h / 2], [xr + e_r, zr], [xr + e_r / 2, zr + h / 2], [xr, zr]])
        bx.plot(R[:, 0], R[:, 1], color=RED, lw=0.8, ls=(0, (3, 2)), zorder=6)
        xm = float(fc.midline_x(wb, yy))
        bx.axvline(xm, color=RED, lw=0.6, ls=":", zorder=6)
        bx.annotate("$m(y)$", (xm, zr + 13), xytext=(3, 0), textcoords="offset points", color=RED, fontsize=9)
        bx.set_aspect("equal")
        bx.set_xlim(xz[0], xz[-1])
        bx.set_ylim(zr - 30, zr + 20)
        bx.tick_params(labelsize=8)
        bx.set_xlabel("$x$ [mm]")
        bx.set_ylabel("$z$ [mm]")
        _title(fig, bx, label)
    _save(fig, out, f"fig{num}_cut")
    return fig


def fig_cones(wb, out=OUT, num=4, sweep=None):
    """a) horizontal separation directions of Eqs. (14), (18) and (19);
    b) overlap of i and j^ur after a move of t = 5 mm along phi, measured."""
    from matplotlib.patches import Wedge
    psi = fc.separation_fan(wb)
    if sweep is None:
        phi = np.unique(np.concatenate([np.radians(np.arange(-180.0, 180.0, 2.0)), [psi, -psi + 0.0]]))
        sweep = {cut: fc.direction_sweep(wb, cut=cut, phi=phi) for cut in (False, True)}
    fig = plt.figure(figsize=(7.4, 3.6))
    ax = fig.add_axes([0.03, 0.08, 0.36, 0.78])
    ax.add_patch(Wedge((0, 0), 1.0, 0, np.degrees(psi), fc="#f6d0d0", ec="none", zorder=1))
    ax.add_patch(Wedge((0, 0), 1.0, -np.degrees(psi), 0, fc="#d3dcf3", ec="none", zorder=1))
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(th), np.sin(th), color=GREY_E, lw=0.5)
    def arrow(ang, col, lw=1.2, lab=None, off=(4, 2)):
        tip = (np.cos(ang), np.sin(ang))
        ax.add_patch(FancyArrowPatch((0, 0), tip, arrowstyle="-|>", mutation_scale=10, color=col, lw=lw, zorder=4))
        if lab:
            ax.annotate(lab, tip, xytext=off, textcoords="offset points", color=col)
    arrow(psi, BLACK, 2.0, "$\\boldsymbol{d}^{\\urcorner}$")
    arrow(-psi, BLACK, 2.0, "$\\boldsymbol{d}^{\\lrcorner}$", (4, -10))
    arrow(0.0, RED, 2.0, "$\\boldsymbol{e}_x$")
    ax.annotate("$\\mathcal{C}^{\\urcorner}$", (0.45 * np.cos(psi / 2), 0.45 * np.sin(psi / 2)), color=RED, fontsize=11)
    ax.annotate("$\\mathcal{C}^{\\lrcorner}$", (0.45 * np.cos(-psi / 2), 0.45 * np.sin(-psi / 2) - 0.1), color=BLUE, fontsize=11)
    ax.annotate("", (0.32 * np.cos(psi), 0.32 * np.sin(psi)), (0.32, 0.0),
                arrowprops=dict(arrowstyle="<->", lw=0.6, connectionstyle="arc3,rad=0.35", shrinkA=0, shrinkB=0))
    ax.annotate("$\\psi$", (0.3 * np.cos(psi / 2), 0.3 * np.sin(psi / 2)), xytext=(4, -2), textcoords="offset points")
    ax.set_xlim(-1.15, 1.35)
    ax.set_ylim(-1.15, 1.15)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.annotate("$u_x$", (1.3, 0.0), ha="right", va="top", fontsize=9)
    _title(fig, ax, "a) separation directions in plan")
    bx = fig.add_axes([0.50, 0.17, 0.47, 0.69])
    for cut, col, lab in ((False, BLACK, "TMSE, with slits"), (True, RED, "TMSE cut along $x$")):
        phi, V = sweep[cut]
        bx.plot(np.degrees(phi), V / 1000.0, color=col, lw=1.1, label=lab)
    for a in (0.0, np.degrees(psi), -np.degrees(psi)):
        bx.axvline(a, color=GREY_E, lw=0.5, ls=":")
    bx.set_xlim(-180, 180)
    bx.set_xticks([-180, -np.degrees(psi), 0, np.degrees(psi), 180])
    bx.set_xticklabels(["$-180$", "$-\\psi$", "0", "$\\psi$", "180"])
    bx.set_xlabel("direction $\\varphi$ of the move [deg]")
    bx.set_ylabel("overlap $V$ [cm$^3$]")
    bx.legend(frameon=False, fontsize=9, loc="upper left")
    _title(fig, bx, "b) overlap after a move of 5 mm")
    _save(fig, out, f"fig{num}_cones")
    return fig


def facade_lattice(wb, n_col=5, n_row=3):
    """Centres and placements of the modules of a façade patch: columns
    k = 0 .. n_col-1 at x = k S_x, rows at y = l S_y with k + l even."""
    f = fc.closed_forms(wb)
    mods = []
    for k in range(n_col):
        for l in range(-n_row, n_row + 1):
            if (k + l) % 2:
                continue
            A = np.eye(3) if l % 2 == 0 else fc.S_Z
            mods.append((k, l, A, np.array([k * f["S_x"], l * f["S_y"], 0.0])))
    return mods


def module_plan(wb, cut=True):
    """Plan outline of the full module (shapely), with the four corner pieces
    removed when cut is True."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    X, F = module_mesh(wb)
    polys = [Polygon(X[f][:, :2]) for f in F if len(f) >= 3]
    plan = unary_union([q.buffer(0) for q in polys if q.buffer(0).area > 1e-6]).buffer(0.05).buffer(-0.05)
    if cut:
        plan = plan.difference(unary_union([Polygon(corner_piece(wb, sx, sy)) for sx in (1, -1) for sy in (1, -1)]))
    return plan


def _fill_plan(ax, geom, A, b, fc_, ec, lw=0.8, ls="-", z=2, alpha=1.0):
    from shapely.geometry import MultiPolygon
    geoms = geom.geoms if isinstance(geom, MultiPolygon) else [geom]
    for g in geoms:
        for ring, face in [(g.exterior, fc_)] + [(r, "white") for r in g.interiors]:
            P = np.asarray(ring.coords)[:, :2] @ A[:2, :2].T + b[:2]
            ax.fill(P[:, 0], P[:, 1], facecolor=face, edgecolor=ec, lw=lw, ls=ls, zorder=z, alpha=alpha)


def fig_sequence(wb, out=OUT, num=5, n_col=5):
    """Plan of a façade patch of cut modules, three rows, numbered in the
    order of the horizontal assembly, the last module on its insertion path."""
    f = fc.closed_forms(wb)
    S_x, S_y = f["S_x"], f["S_y"]
    plan = module_plan(wb, cut=True)
    mods = sorted([m for m in facade_lattice(wb, n_col, 1)], key=lambda m: (m[0], m[1]))
    fig = plt.figure(figsize=(7.4, 3.9))
    ax = fig.add_axes([0.08, 0.13, 0.90, 0.78])
    for n, (k, l, A, b) in enumerate(mods, start=1):
        last = n == len(mods)
        col = (GREY, GREY_E) if k % 2 == 0 else (GREEN, GREEN_E)
        if last:
            _fill_plan(ax, plan, A, b, "none", BLACK, lw=0.6, ls=(0, (4, 3)), z=3)
            b = b + np.array([1.0 * S_x, 0.0, 0.0])
        _fill_plan(ax, plan, A, b, col[0], col[1], lw=0.7, z=2 + (k % 2), alpha=0.9)
        ax.annotate(str(n), (b[0], b[1]), ha="center", va="center", fontsize=9, zorder=8,
                    bbox=dict(boxstyle="circle,pad=0.2", fc="white", ec=BLACK, lw=0.6))
        if last:
            ax.add_patch(FancyArrowPatch((b[0] + 0.2 * S_x, b[1] + 0.25 * S_y), (b[0] - 0.8 * S_x, b[1] + 0.25 * S_y),
                                         arrowstyle="-|>", mutation_scale=12, color=RED, lw=1.6, zorder=9))
            ax.annotate("$-\\boldsymbol{e}_x$", (b[0] - 0.3 * S_x, b[1] + 0.25 * S_y), xytext=(0, 5),
                        textcoords="offset points", color=RED, ha="center", zorder=9)
    ax.set_aspect("equal")
    ax.set_xlim(-1.1 * S_x, (n_col + 1.1) * S_x)
    ax.set_ylim(-1.05 * (2 * S_y - wb.e_y) / 1.0, 1.05 * (2 * S_y - wb.e_y))
    ax.set_xlabel("$x$ [mm]")
    ax.set_ylabel("$y$ [mm]")
    _title(fig, ax, "a) façade of cut modules in the order of assembly")
    _save(fig, out, f"fig{num}_sequence")
    return fig


def _in_corner(wb, c):
    """True when the plan point c lies in one of the four corner pieces."""
    f = fc.closed_forms(wb)
    return abs(c[1]) > f["y_P"] and abs(c[0]) > float(fc.midline_x(wb, abs(c[1])))


def fig_paths(wb, out=OUT, num=6, path=None, study=None):
    """a) overlap of module m with its three placed left neighbours along the
    insertion path t e_x; b) the cut-height study of Sec. 6."""
    if path is None:
        path = {cut: fc.insertion_path(wb, cut=cut) for cut in (False, True)}
    if study is None:
        study = fc.cut_study(wb, offsets=np.arange(-40.0, 41.0, 5.0))
    f = fc.closed_forms(wb)
    fig = plt.figure(figsize=(7.4, 3.3))
    ax = fig.add_axes([0.08, 0.17, 0.38, 0.70])
    for cut, col, lab in ((False, BLACK, "TMSE, with slits"), (True, RED, "TMSE cut along $x$")):
        t, V = path[cut]
        ax.plot(t, V / 1000.0, color=col, lw=1.2, marker="o", ms=2.5, label=lab)
    ax.set_xlim(0, f["S_x"])
    ax.set_xlabel("distance $t$ from the place of $m$ [mm]")
    ax.set_ylabel("overlap $V$ [cm$^3$]")
    ax.legend(frameon=False, fontsize=9)
    _title(fig, ax, "a) insertion of $m$ along $-\\boldsymbol{e}_x$")
    bx = fig.add_axes([0.58, 0.17, 0.32, 0.70])
    off = np.array([r["offset"] for r in study])
    bx.plot(off, [r["V_moved"] / 1000.0 for r in study], color=BLACK, lw=1.2, marker="o", ms=2.5,
            label="overlap after $t\\,\\boldsymbol{e}_x$")
    cx = bx.twinx()
    cx.plot(off, [r["notch"] for r in study], color=BLUE, lw=1.2, marker="s", ms=2.5, label="thinner than $h$")
    bx.axvline(0.0, color=RED, lw=0.7, ls=":")
    bx.set_xlabel("$y_c - y_P$ [mm]")
    bx.set_ylabel("overlap $V$ [cm$^3$]")
    cx.set_ylabel("area thinner than $h$ [mm$^2$]", color=BLUE)
    cx.tick_params(axis="y", colors=BLUE)
    h1, l1 = bx.get_legend_handles_labels()
    h2, l2 = cx.get_legend_handles_labels()
    bx.legend(h1 + h2, l1 + l2, frameon=False, fontsize=8, loc="upper center")
    _title(fig, bx, "b) cut height $y_c$")
    _save(fig, out, f"fig{num}_paths")
    return fig


_LABEL = {"E": "$E$", "V_r": "$V^{\\dashv}$", "V_l": "$V^{\\vdash}$", "H_u": "$H^{\\top}$", "H_l": "$H^{\\bot}$",
          "Q_ur": "$Q^{\\urcorner}$", "Q_ul": "$Q^{\\ulcorner}$", "Q_ll": "$Q^{\\llcorner}$", "Q_lr": "$Q^{\\lrcorner}$"}


def fig_facade(wb, out=OUT, num=6, n_x=2, n_y=2):
    """a) plan of the façade of n_x x n_y units: pieces with their type and
    order of assembly, bolt centres, width W and height H; b) side view of a
    module with the depth D."""
    from shapely.geometry import box as sbox
    from . import facade_view as fv
    f = fc.closed_forms(wb)
    W, H, D = fc.facade_size(wb, n_x, n_y)
    plan = module_plan(wb, cut=True)
    pieces = fv.facade_pieces(wb, n_x, n_y)
    bolts = fv.facade_bolts(wb, pieces)
    fig = plt.figure(figsize=(7.4, 6.2))
    ax = fig.add_axes([0.08, 0.08, 0.55, 0.85])
    big = 1e4
    for q in pieces:
        sg = wb.CATALOGUE_QUARTERS[q["type"]]
        xs = [s[0] for s in sg]
        ys = [s[1] for s in sg]
        keep = sbox(-big if min(xs) < 0 else 0.0, -big if min(ys) < 0 else 0.0,
                    big if max(xs) > 0 else 0.0, big if max(ys) > 0 else 0.0)
        g = plan.intersection(keep)
        col = (GREY, GREY_E) if q["i"] % 2 == 0 else (GREEN, GREEN_E)
        _fill_plan(ax, g, np.eye(3), q["b"], col[0], col[1], lw=0.6, z=2 + q["i"] % 2, alpha=0.9)
        c = np.asarray(g.representative_point().coords[0]) + q["b"][:2]
        ax.annotate(f"{q['n']}", c, ha="center", va="center", fontsize=8, zorder=9,
                    bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec=BLACK, lw=0.5))
        ax.annotate(_LABEL[q["type"]], c, xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8, zorder=9)
    C = np.array([o["c"][:2] for o in bolts])
    ax.plot(C[:, 0], C[:, 1], "o", ms=3.2, mfc=BLACK, mec="white", mew=0.4, zorder=10)
    for (x0, y0), (x1, y1), lab, off in (((0, -0.08 * H), (W, -0.08 * H), "$L^{\\mathrm{A}}_x$", (0, -11)),
                                         ((-0.10 * W, 0), (-0.10 * W, H), "$L^{\\mathrm{A}}_y$", (-16, 0))):
        ax.annotate("", (x0, y0), (x1, y1), arrowprops=dict(arrowstyle="<->", lw=0.7, shrinkA=0, shrinkB=0))
        ax.annotate(lab, ((x0 + x1) / 2, (y0 + y1) / 2), xytext=off, textcoords="offset points", ha="center", va="center")
    ax.set_aspect("equal")
    ax.set_xlim(-0.2 * W, 1.05 * W)
    ax.set_ylim(-0.14 * H, 1.03 * H)
    ax.set_xlabel("$x$ [mm]")
    ax.set_ylabel("$y$ [mm]")
    _title(fig, ax, "a) façade of pieces and bolts")
    # b) side view of the cut module along x with the depth D
    bx = fig.add_axes([0.72, 0.30, 0.25, 0.60])
    X, F = fv.cut_module_mesh(wb)
    polys = [X[fa][:, [2, 1]] for fa in F if len(fa) >= 3]
    bx.add_collection(PolyCollection(polys, facecolors=GREY, edgecolors=GREY_E, linewidths=0.2, alpha=0.6))
    bx.annotate("", (0, -0.75 * f["S_y"]), (D, -0.75 * f["S_y"]), arrowprops=dict(arrowstyle="<->", lw=0.7, shrinkA=0, shrinkB=0))
    bx.annotate("$L^{\\mathrm{A}}_z$", (D / 2, -0.75 * f["S_y"]), xytext=(0, -11), textcoords="offset points", ha="center")
    y_t = f["S_y"] - wb.e_y
    bx.plot([f["z"] + wb.h, f["z"] + wb.h], [y_t - 30, y_t + 6], color=BLACK, lw=0.5)
    bx.annotate("", (f["z"] + wb.h, y_t + 3), (D, y_t + 3), arrowprops=dict(arrowstyle="<->", lw=0.6, shrinkA=0, shrinkB=0))
    bx.annotate("$h$", ((f["z"] + wb.h + D) / 2, y_t + 3), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9)
    bx.set_xlim(-15, D + 15)
    bx.set_ylim(-f["S_y"], 1.12 * f["S_y"])
    bx.set_aspect("equal")
    bx.set_xlabel("$z$ [mm]")
    bx.set_ylabel("$y$ [mm]")
    bx.tick_params(labelsize=8)
    _title(fig, bx, "b) side view")
    _save(fig, out, f"fig{num}_facade")
    return fig


STEEL, STEEL_E, RAIL_C = "#b9c3d1", "#4f6d96", "#7a7f87"


def _yz_section(ax, wb, x, ys, A, b, color, edge, z=2):
    """Section of a piece placed at b by the plane x = const, plotted over y."""
    cols = fc.Columns(wb, "TMSE")
    pts = np.column_stack([np.full_like(ys, x), ys])
    zc = fc.place_columns(cols, pts, A, b, cut=True)
    for k in range(0, zc.shape[1], 2):
        lo, hi = zc[:, k], zc[:, k + 1]
        ok = ~np.isnan(lo)
        ax.fill_between(ys, lo, hi, where=ok, color=color, ec=edge, lw=0.6, zorder=z)


def _screw_yz(ax, wb, c, z=7, sy=1):
    """Countersunk screw and nut of the bolt centre c in the plane yz; sy = -1
    for the screw of the lower quarter, whose facet VII and axis are the mirror
    images in y of those of the upper quarter."""
    F = fc.fixing(wb)
    n = fc.closed_forms(wb)["n_VII"] * np.array([1.0, sy, 1.0])
    e = np.array([0.0, n[2], -n[1]])                 # in the plane of facet VII, across the screw
    t = fc.bolt_ur(wb)["t"]
    r, R, hh, t_m, l = wb.d_b / 2, wb.d_head / 2, wb.h_head, F["t_m"], F["l_iso"] or F["l_min"]
    sink = R - r
    poly = lambda pts: ax.fill(*np.array([[p[1], p[2]] for p in pts]).T, color="#3a3a3a", lw=0, zorder=z)
    P = lambda s, q: c + s * n + q * e
    poly([P(t - l, -r), P(t - l, r), P(t - sink, r), P(t, R), P(t, -R), P(t - sink, -r)])
    poly([P(-t_m - hh, -R), P(-t_m - hh, R), P(-t_m, R), P(-t_m, -R)])


def _dim(ax, p0, p1, label, off=(0, 0), fs=9, ha="center", va="center"):
    ax.annotate("", p0, p1, arrowprops=dict(arrowstyle="<->", lw=0.6, shrinkA=0, shrinkB=0), zorder=9)
    ax.annotate(label, ((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2), xytext=off, textcoords="offset points",
                fontsize=fs, ha=ha, va=va, zorder=9)


def _bracket_bolts_yz(ax, wb, sides=(1, -1), z=7):
    """Heads and nuts of the bolts between the first and the second bracket."""
    for s_ in sides:
        for Q in fc.bracket_bolt_boxes(wb, s_):
            ax.fill(Q[:, 0], Q[:, 1], color="#3a3a3a", lw=0, zorder=z)


def fig_fixing(wb, out=OUT, num=8):
    """a) section at the line of the screws x = x_s: module i, its diagonal
    neighbors, countersunk screws, first bracket, second bracket with the bolts
    between the brackets, and the bar of the row; b) the bolted connection at the
    flange; c) the bars seen from behind with the second brackets; d) the
    countersunk screw."""
    from . import facade_view as fv
    f = fc.closed_forms(wb)
    F = fc.fixing(wb)
    B = fc.bolt_ur(wb)
    S_x, S_y, y_P = f["S_x"], f["S_y"], f["y_P"]
    x_s = F["x_s"]
    I3 = np.eye(3)
    fig = plt.figure(figsize=(7.4, 6.2))
    bp = fc.bracket_profile(wb, (1, -1))
    up2 = fc.second_bracket_profile(wb, (1, -1))
    bar = fc.bar_profile(wb, 0.0)

    # a) section at x = x_s
    ax = fig.add_axes([0.08, 0.69, 0.89, 0.26])
    ys = np.linspace(-y_P - 60, y_P + 60, 3000) + 0.0137
    _yz_section(ax, wb, x_s, ys, I3, np.zeros(3), GREY, GREY_E)
    for sy in (1, -1):
        _yz_section(ax, wb, x_s, ys, I3, np.array([S_x, sy * S_y, 0.0]), GREEN, GREEN_E, z=3)
        _screw_yz(ax, wb, B["c"] * [1, sy, 1], sy=sy)
        ax.axvline(sy * y_P, color=BLUE, lw=0.7, ls=(0, (6, 3)), zorder=1)
    ax.fill(bp[:, 0], bp[:, 1], color=STEEL, ec=STEEL_E, lw=0.6, zorder=5)
    ax.fill(up2[:, 0], up2[:, 1], color=STEEL_E, ec=STEEL_E, lw=0.4, zorder=5)
    ax.fill(bar[:, 0], bar[:, 1], color=RAIL_C, ec="#333333", lw=0.5, zorder=4)
    _bracket_bolts_yz(ax, wb)
    ax.axhline(0.0, color=BLACK, lw=0.4, ls=":")
    top = f["z"] + 2 * wb.h
    ax.annotate("$y_P$", (y_P, top + 4), ha="center", color=BLUE, fontsize=9)
    ax.annotate("$-y_P$", (-y_P, top + 4), ha="center", color=BLUE, fontsize=9)
    ax.annotate("$i$", (-90, f["z"] + 6), color=GREY_E, ha="center")
    ax.annotate("$j^{\\urcorner}$", (y_P + 40, 62), color=GREEN_E, ha="center")
    ax.annotate("$j^{\\lrcorner}$", (-y_P - 40, 62), color=GREEN_E, ha="center")
    th = np.linspace(0, -F["beta"], 20)
    ax.plot([wb.e_y, 110], [f["z"], f["z"]], color=BLACK, lw=0.4)
    ax.plot(wb.e_y + 80 * np.cos(th), f["z"] + 80 * np.sin(th), color=BLACK, lw=0.5)
    ax.annotate("$\\beta$", (wb.e_y + 84, f["z"] - 9), fontsize=9)
    ax.annotate("first bracket", (70, fc.z_vii(wb, 70.0) - 13), fontsize=8, color=STEEL_E, ha="center")
    ax.annotate("second bracket", (-60, F["z_0"] - 9), fontsize=8, color=STEEL_E, ha="center")
    ax.annotate("bar", (0.0, F["z_bar"] + 4), fontsize=8, color="white", ha="center", zorder=8)
    if wb.e_y > 0:
        _dim(ax, (-wb.e_y, f["z"] + 12), (wb.e_y, f["z"] + 12), "$2e_y$", off=(0, 6))
    ax.set_aspect("equal")
    ax.set_xlim(ys[0], ys[-1])
    ax.set_ylim(F["z_bar"] - 4, top + 14)
    ax.set_xlabel("$y$ [mm]")
    ax.set_ylabel("$z$ [mm]")
    ax.tick_params(labelsize=8)
    _title(fig, ax, "a) section at the line of the screws")

    # b) the bolted connection at the flange
    bx = fig.add_axes([0.08, 0.08, 0.26, 0.48])
    y_m, t_m, g, z_0, z_f, z_l, z_c = F["y_m"], F["t_m"], F["g"], F["z_0"], F["z_f"], F["z_l"], F["z_c"]
    yz = np.linspace(y_m - 24, y_P + 10, 800) + 0.0137
    _yz_section(bx, wb, x_s, yz, I3, np.zeros(3), GREY, GREY_E)
    _yz_section(bx, wb, x_s, yz, I3, np.array([S_x, S_y, 0.0]), GREEN, GREEN_E, z=3)
    bx.fill(bp[:, 0], bp[:, 1], color=STEEL, ec=STEEL_E, lw=0.6, zorder=5)
    bx.fill(up2[:, 0], up2[:, 1], color=STEEL_E, ec=STEEL_E, lw=0.4, zorder=5)
    _bracket_bolts_yz(bx, wb, sides=(1,))
    bx.plot([y_m - t_m - F["k_c"] - 2, y_m + t_m + F["h_n"] + 2], [z_c, z_c], color="white", lw=0.5, ls=":", zorder=8)
    bx.axvline(y_P, color=BLUE, lw=0.6, ls=(0, (6, 3)), zorder=1)
    _dim(bx, (y_m - t_m, z_f - 3), (y_m, z_f - 3), "$t_m$", off=(-9, -4), fs=8)
    _dim(bx, (y_m + t_m + F["h_n"], z_l + 6), (y_P, z_l + 6), "$g$", off=(0, 6), fs=8)
    for zz, lab in ((z_0, "$z_0$"), (z_f, "$z_f$"), (z_c, "$z_c$"), (z_l, "$z_l$")):
        bx.plot([y_P + 1, y_P + 4], [zz, zz], color=BLACK, lw=0.4, zorder=8)
        bx.annotate(lab, (y_P + 4, zz), xytext=(2, 0), textcoords="offset points", fontsize=8, va="center")
    bx.plot([y_m, y_m], [z_0 - 6, z_f], color=BLACK, lw=0.4, ls=":", zorder=8)
    bx.annotate("$y_m$", (y_m, z_0 - 6), xytext=(0, -9), textcoords="offset points", fontsize=8, ha="center")
    bx.set_aspect("equal")
    bx.set_xlim(yz[0], yz[-1])
    bx.set_ylim(z_0 - 14, z_l + 16)
    bx.set_xlabel("$y$ [mm]")
    bx.set_ylabel("$z$ [mm]")
    bx.tick_params(labelsize=8)
    _title(fig, bx, "b) bolted connection")

    # c) the bars seen from behind with the second brackets of three modules
    cx = fig.add_axes([0.40, 0.08, 0.30, 0.48])
    pieces = [dict(n=1, i=0, j=0, type="E", b=np.array([0.0, 0.0, 0.0])),
              dict(n=2, i=2, j=0, type="E", b=np.array([2 * S_x, 0.0, 0.0])),
              dict(n=3, i=1, j=1, type="E", b=np.array([S_x, S_y, 0.0]))]
    plan = module_plan(wb, cut=True)
    for q in pieces:
        col = (GREY, GREY_E) if q["i"] % 2 == 0 else (GREEN, GREEN_E)
        _fill_plan(cx, plan, np.eye(3), q["b"], col[0], col[1], lw=0.4, z=1, alpha=0.35)
    for yb in (0.0, S_y):
        cx.fill([-S_x, 3 * S_x, 3 * S_x, -S_x], [yb - F["b_r"] / 2] * 2 + [yb + F["b_r"] / 2] * 2,
                color=RAIL_C, alpha=0.6, lw=0, zorder=2)
    for o in fv.facade_fixings(wb, pieces):
        if o["kind"] != "second":
            continue
        x0, x1 = o["b"][0] + x_s - F["w_m"] / 2, o["b"][0] + x_s + F["w_m"] / 2
        ext = y_m + t_m
        y0 = o["b"][1] + (-ext if -1 in o["sides"] else 0.0)
        y1 = o["b"][1] + (ext if 1 in o["sides"] else 0.0)
        cx.fill([x0, x1, x1, x0], [y0, y0, y1, y1], color=STEEL_E, ec=STEEL_E, lw=0.5, zorder=4)
    _dim(cx, (x_s - F["w_m"] / 2, -0.55 * S_y), (x_s + F["w_m"] / 2, -0.55 * S_y), "$w_m$", off=(0, -8), fs=8)
    _dim(cx, (-S_x + 10, F["b_r"] / 2 + 8), (-S_x + 10, -F["b_r"] / 2 - 8), "", fs=8)
    cx.annotate("$b_r$", (-S_x + 10, 0.0), xytext=(4, 8), textcoords="offset points", fontsize=8)
    cx.set_xlim(-S_x, 3 * S_x)
    cx.set_ylim(-0.75 * S_y, 1.75 * S_y)
    cx.set_aspect("equal")
    cx.set_xlabel("$x$ [mm]")
    cx.set_ylabel("$y$ [mm]")
    cx.tick_params(labelsize=8)
    _title(fig, cx, "c) bars seen from behind")

    # d) the countersunk screw: head flush in facet VII, first bracket and nut
    dx = fig.add_axes([0.77, 0.08, 0.21, 0.48])
    yd = np.linspace(B["c"][1] - 26, B["c"][1] + 18, 800) + 0.0137
    _yz_section(dx, wb, x_s, yd, I3, np.zeros(3), GREY, GREY_E)
    _yz_section(dx, wb, x_s, yd, I3, np.array([S_x, S_y, 0.0]), GREEN, GREEN_E, z=3)
    dx.fill(bp[:, 0], bp[:, 1], color=STEEL, ec=STEEL_E, lw=0.6, zorder=5)
    _screw_yz(dx, wb, B["c"])
    n = f["n_VII"]
    e = np.array([0.0, n[2], -n[1]])
    t, l = B["t"], F["l_iso"] or F["l_min"]
    q = lambda a_, b_: (B["c"] + a_ * n + b_ * e)[1:]
    off = wb.d_head / 2 + 5
    _dim(dx, q(0.0, off), q(t, off), "$t_{\\mathrm{VII}}$", off=(10, 0), fs=8)
    _dim(dx, q(t - l, -off), q(t, -off), "$l$", off=(-7, 0), fs=8)
    dx.set_aspect("equal")
    dx.set_xlim(yd[0], yd[-1])
    zc = B["c"][2]
    dx.set_ylim(zc - 30, zc + 24)
    dx.set_xlabel("$y$ [mm]")
    dx.tick_params(labelsize=8)
    _title(fig, dx, "d) countersunk screw")
    _save(fig, out, f"fig{num}_fixing")
    return fig
