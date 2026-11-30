"""
Figures of the webs of the module (web.py) for notebooks/wb_web_sandwich.ipynb
(Figs. 1 to 6 and 11, Figs. 7 to 10 are in sandwich_figures.py).

    fig_xz        Fig. 1  pocket and web in the plane y = 0, plan and sections
    fig_yz        Fig. 2  pocket and web in the plane x = 0, plan and sections
    fig_cross     Fig. 3  both webs, facet pieces of the crossing, 3D view
    fig_assembly  Fig. 4  webs in the flat assembly
    fig_bolts     Fig. 5  bolt heads and the webs that reach them
    fig_volumes   Fig. 6  web volumes over the thickness
    fig_designs   Fig. 11 flat and curved designs side by side

Each figure function draws on the module it is given, saves a PNG into `out`
when given and shows the figure (show=True) or returns it (show=False).
Run as a script to write every figure:

    python -m waterbomb.symmetric.web_figures [--design NAME] [--out DIR] [--t-xz T] [--t-yz T]
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from .mapping import newell_normal, orient_faces, solid_volume
from .web import _clip_rect
from .web_checks import DESIGNS, NEIGHBOURS, design, quantities, theta_deg

OUT = Path(__file__).resolve().parents[2] / "outputs" / "web_sandwich"

# palette of the geometry paper (02_JP_Geometry figs/FIGURE_STYLE.md)
BLACK = (0.0, 0.0, 0.0)
GHOST = (0.596, 0.596, 0.596)
GREEN = (0.169, 0.569, 0.114)
GREEN_PALE = (0.376, 0.675, 0.365)
FILL_MAIN = (0.902, 0.886, 0.859)
FILL_WARM = (0.867, 0.843, 0.804)
FILL_GREEN = (0.843, 0.922, 0.839)
HEAD = (0.3, 0.3, 0.3)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10})


# ── 2D helpers ────────────────────────────────────────────────────────────────

def slice_loops(X, F, axis, value):
    """Closed loops of the section of a closed mesh of convex faces with the
    plane X[:, axis] = value, in the two remaining coordinates."""
    X = np.asarray(X, dtype=float)
    keep = [k for k in range(3) if k != axis]
    key = lambda p: (round(p[0], 6), round(p[1], 6))
    nbr = {}
    for f in F:
        for k in range(1, len(f) - 1):
            P = X[[f[0], f[k], f[k + 1]]]
            d = P[:, axis] - value
            cut = [P[i] + d[i] / (d[i] - d[j]) * (P[j] - P[i]) for i, j in ((0, 1), (1, 2), (2, 0)) if d[i] * d[j] < 0]
            if len(cut) == 2:
                p, q = key(cut[0][keep]), key(cut[1][keep])
                nbr.setdefault(p, []).append(q)
                nbr.setdefault(q, []).append(p)
    loops, seen = [], set()
    for start in nbr:
        if start in seen:
            continue
        loop, prev, cur = [start], None, start
        seen.add(start)
        while True:
            nxt = [n for n in nbr[cur] if n != prev and n not in seen]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            loop.append(cur)
            seen.add(cur)
        loops.append(np.array(loop))
    return loops


def dim(ax, p, q, label, off=(0.0, 0.0), color=BLACK, fs=9):
    """Dimension line between p and q with its label at the midpoint shifted by off."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="<->", lw=0.6, color=color, shrinkA=0, shrinkB=0))
    m = (p + q) / 2 + np.asarray(off)
    ax.text(*m, label, ha="center", va="center", fontsize=fs, color=color,
            bbox=dict(fc="white", ec="none", pad=0.3, alpha=0.85))


def node(ax, p, label, off=(6, 6), color=BLACK, ms=3.5):
    ax.plot(*p, "o", ms=ms, color=color, zorder=6)
    ax.annotate(label, p, xytext=off, textcoords="offset points", fontsize=10, color=color, zorder=6)


def rim_polygon(wb):
    """Rim of the pocket in plan, full module, counter-clockwise."""
    q = quantities(wb)
    r = [(q["x_V"], 0.0), (q["x_V"], wb.e_y), (q["x_U"], q["y_U"])]
    r = r + [(-x, y) for x, y in reversed(r)]
    return np.array(r + [(x, -y) for x, y in reversed(r)])


def web_top(wb):
    """Top faces (on the cap) and outline segments of the current webs of the full module, 3D."""
    X, F = wb.catalogue_web(0)
    on_cap = np.abs(X[:, 2] - wb.web_cap(X[:, 1])) < 1e-7
    tops = [f for f in F if np.all(on_cap[list(f)])]
    count = Counter(frozenset((f[k], f[(k + 1) % len(f)])) for f in tops for k in range(len(f)))
    return [X[list(f)] for f in tops], [X[list(e)] for e, n in count.items() if n == 1]


def draw_web_plan(ax, wb, t_xz, t_yz, lw=0.9, outline=GREEN_PALE):
    wb.build_web(t_xz, t_yz)
    tops, segs = web_top(wb)
    for P in tops:
        ax.add_patch(Polygon(P[:, :2], fc=FILL_GREEN, ec=FILL_GREEN, lw=0.3, zorder=2))
    for s in segs:
        ax.plot(s[:, 0], s[:, 1], color=outline, lw=lw, zorder=2.5)


def draw_plan_context(ax, wb, shift=(0.0, 0.0), lw=0.4):
    X, F = wb.catalogue_surfaces("ZTM", 0)
    for f in F:
        P = X[f][:, :2] + shift
        ax.fill(P[:, 0], P[:, 1], fc="none", ec=GHOST, lw=lw)


def web_section_polys(wb, plane, value, t_xz, t_yz):
    """Polygons of the webs in a section plane: plane 'y' (y = value, coordinates
    (x, z)) or plane 'x' (x = value, coordinates (y, z))."""
    big = 1e6
    if plane == "y":
        x_1, x_2, z_1, z_2 = (float(v) for v in wb.web_section_xz(value))
        polys = [np.array([[-x_1, z_1], [x_1, z_1], [x_2, z_2], [-x_2, z_2]])]
        inside, other = t_xz > 0 and abs(value) <= t_xz / 2, t_yz / 2
    else:
        half = wb.web_section_yz(value)
        if len(half) == 3:
            polys = [half, half[::-1] * [-1, 1]]
        else:
            R = half[1:-1]
            polys = [np.vstack([R[::-1] * [-1, 1], R])]
        inside, other = t_yz > 0 and abs(value) <= t_yz / 2, t_xz / 2
    if inside:
        return polys
    if other <= 0:
        return []
    out = [_clip_rect(P, -other, other, -big, big) for P in polys]
    return [P for P in out if len(P) >= 3]


def section(ax, wb, axis, value, polys, title, X=None, F=None):
    """Section of the thick module (TM) with the web polygons and the dashed box."""
    q = quantities(wb)
    if X is None:
        X, F = wb.catalogue_surfaces("TM", 0)
    for loop in slice_loops(X, F, axis, value):
        ax.add_patch(Polygon(loop, fc=FILL_WARM, ec=BLACK, lw=0.8))
    for P in polys:
        ax.add_patch(Polygon(P, fc=FILL_GREEN, ec=GREEN_PALE, lw=0.9))
    half = q["L_M"][1 if axis == 0 else 0] / 2
    ax.add_patch(plt.Rectangle((-half, q["lo"][2]), 2 * half, q["L_M"][2], fc="none", ec=BLACK, lw=0.6,
                               ls=(0, (4, 3))))
    ax.set_aspect("equal")
    ax.set_title(title)


def _finish(fig, out, name, show):
    if out is not None:
        Path(out).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(out) / name, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
        return None
    return fig


# ── 3D helpers ────────────────────────────────────────────────────────────────

def ear_clip(P):
    """Triangles of a planar simple polygon P (k x 3), ear clipping in the plane
    of its Newell normal; returns (triangles, unit normal)."""
    n = newell_normal(P)
    n = n / np.linalg.norm(n)
    u = P[1] - P[0]
    u = u - n * (u @ n)
    u = u / np.linalg.norm(u)
    Q = np.c_[(P - P[0]) @ u, (P - P[0]) @ np.cross(n, u)]
    turn = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    idx, tris = list(range(len(P))), []
    while len(idx) > 3:
        for k in range(len(idx)):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            a, b, c = Q[i0], Q[i1], Q[i2]
            if turn(a, b, c) > 1e-12 and not any(
                    turn(a, b, Q[j]) >= -1e-12 and turn(b, c, Q[j]) >= -1e-12 and turn(c, a, Q[j]) >= -1e-12
                    for j in idx if j not in (i0, i1, i2)):
                tris.append((i0, i1, i2))
                idx.pop(k)
                break
        else:
            break
    return (tris + [tuple(idx)] if len(idx) == 3 else tris), n


def tessellate(X, F, size):
    """The faces cut into triangles of edge length <= size, with their face normal."""
    tris, normals = [], []
    for f in F:
        P = X[list(f)]
        ears, n = ear_clip(P)
        for t in ears:
            a, b, c = P[list(t)]
            m = max(1, int(np.ceil(max(np.linalg.norm(b - a), np.linalg.norm(c - b), np.linalg.norm(a - c)) / size)))
            p = lambda i, j: a + (b - a) * i / m + (c - a) * j / m
            for i in range(m):
                for j in range(m - i):
                    tris.append([p(i, j), p(i + 1, j), p(i, j + 1)])
                    if i + j < m - 1:
                        tris.append([p(i + 1, j), p(i + 1, j + 1), p(i, j + 1)])
            normals += [n] * (m * m)
    return np.array(tris), np.array(normals)


LIGHT = np.array([-0.35, -0.55, 0.76]) / np.linalg.norm([-0.35, -0.55, 0.76])


def draw_solids(ax, items, size=30.0):
    """All solids (X, F, colour, shift) as ONE collection of small shaded
    triangles, so that matplotlib's depth sort orders them against each other
    (separate collections are sorted as wholes and hide each other)."""
    tris, cols = [], []
    for X, F, colour, shift in items:
        T, N = tessellate(np.asarray(X, float) + np.asarray(shift, float), F, size)
        k = 0.62 + 0.38 * np.abs(N @ LIGHT)
        tris.append(T)
        cols.append(np.clip(np.asarray(colour)[None] * k[:, None], 0.0, 1.0))
    C = np.concatenate(cols)
    ax.add_collection3d(Poly3DCollection(np.concatenate(tris), facecolors=C, edgecolors=C, linewidths=0.2))


def set_3d(ax, lo, hi, elev=32, azim=-58):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo)
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()


def bolt_head_mesh(p, n, r, height, n_seg=20):
    """Closed cylinder on the base point p along the unit axis n."""
    u = np.cross(n, [1.0, 0.0, 0.0] if abs(n[0]) < 0.9 else [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    ang = np.linspace(0, 2 * np.pi, n_seg, endpoint=False)
    ring = p + r * (np.outer(np.cos(ang), u) + np.outer(np.sin(ang), v))
    X = np.vstack([ring, ring + height * n])
    F = [list(range(n_seg)), list(range(2 * n_seg - 1, n_seg - 1, -1))]
    F += [[k, (k + 1) % n_seg, n_seg + (k + 1) % n_seg, n_seg + k] for k in range(n_seg)]
    return X, F


def heads_full_module(wb):
    """Bolt heads of the quarter that dip into the pocket, mirrored into the four quarters."""
    out = []
    for hd in wb.web_bolt_heads():
        for sx in (1, -1):
            for sy in (1, -1):
                s = np.array([sx, sy, 1.0])
                out.append(bolt_head_mesh(hd["exit"] * s, hd["n"] * s, wb.d_head / 2, wb.h_head))
    return out


def draw_module_with_web(ax, wb, t_xz, t_yz, title, heads=True):
    X_SE, F_SE = wb.catalogue_surfaces("TMSE", 0)
    F_SE = orient_faces(X_SE, F_SE)
    wb.build_web(t_xz, t_yz)
    X_w, F_w = wb.catalogue_web(0)
    items = [(X_SE, F_SE, FILL_MAIN, (0.0, 0.0, 0.0)), (X_w, F_w, FILL_GREEN, (0.0, 0.0, 0.0))]
    if heads:
        items += [(X_h, F_h, HEAD, (0.0, 0.0, 0.0)) for X_h, F_h in heads_full_module(wb)]
    draw_solids(ax, items)
    half = np.max(np.abs(X_SE), axis=0)
    set_3d(ax, (-half[0], -half[1], X_SE[:, 2].min()), (half[0], half[1], X_SE[:, 2].max()))
    ax.set_title(title)


# ── Fig. 1 ────────────────────────────────────────────────────────────────────

def _theta_arc(ax, wb, q, y0):
    """Arc of the cap slope theta/2 at the start of the inclined cap (curved modules)."""
    if q["flat"]:
        return
    r = 0.22 * q["w"]
    a1 = np.degrees(np.arctan((q["z"] - q["d_c"]) / q["w"]))
    ax.plot([y0, y0 + 1.15 * r], [q["L_V"], q["L_V"]], color=BLACK, lw=0.5, ls=(0, (3, 2)))
    ang = np.radians(np.linspace(min(0.0, a1), max(0.0, a1), 30))
    ax.plot(y0 + r * np.cos(ang), q["L_V"] + r * np.sin(ang), color=BLACK, lw=0.6)
    am = np.radians(a1 / 2)
    ax.text(y0 + 1.25 * r * np.cos(am), q["L_V"] + 1.25 * r * np.sin(am) + (4 if a1 >= 0 else -4), "$\\theta/2$",
            fontsize=9, ha="left", va="center")


def fig_xz(wb, t=None, out=None, show=True, num=1):
    """Pocket and the web in the plane y = 0: (a) plan, (b) section y = 0,
    (c) section e_y < y < t/2, (d) section x = 0 with the cap."""
    q = quantities(wb)
    sg, L_M = np.sin(wb.gamma), q["L_M"]
    x_c, y_c, z_c, x_V, d_c, L_V = q["x_U"], q["y_U"], q["z"], q["x_V"], q["d_c"], q["L_V"]
    z_lo, z_hi = q["lo"][2], q["hi"][2]
    t = 2 * (wb.e_y + 0.4 * q["w"]) if t is None else t
    Y_C = wb.e_y + 0.55 * (t / 2 - wb.e_y)

    fig = plt.figure(figsize=(14, 8.6))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.0, 1.5], hspace=0.38, wspace=0.2)
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b, ax_c, ax_d = (fig.add_subplot(gs[k, 1]) for k in range(3))

    draw_plan_context(ax_a, wb)
    draw_web_plan(ax_a, wb, t, 0)
    ax_a.add_patch(Polygon(rim_polygon(wb), fc="none", ec=BLACK, lw=1.3, zorder=3))
    ax_a.add_patch(plt.Rectangle(q["lo"][:2], *L_M[:2], fc="none", ec=BLACK, lw=0.6, ls=(0, (4, 3))))
    for y0, lab in ((0.0, "(b)"), (Y_C, "(c)")):
        ax_a.plot([-L_M[0] / 2, L_M[0] / 2], [y0, y0], color=GREEN, lw=0.7, ls="-.")
        ax_a.text(-L_M[0] / 2 + 6, y0 + 8, lab, va="bottom", color=GREEN)
    ax_a.plot([0, 0], [-L_M[1] / 2, L_M[1] / 2], color=GREEN, lw=0.7, ls="-.")
    ax_a.text(6, -L_M[1] / 2 + 8, "(d)", va="bottom", color=GREEN)
    node(ax_a, (0, 0), "$O$", off=(-13, -13))
    node(ax_a, (-wb.e_x, wb.e_y), "$C^{\\ulcorner}$", off=(-24, 5))
    node(ax_a, (wb.e_x, wb.e_y), "$C^{\\urcorner}$", off=(1, 6))
    node(ax_a, (x_V, wb.e_y), "$V^{\\urcorner}$", off=(6, -13))
    node(ax_a, (x_c, y_c), "$U^{\\urcorner}$", off=(5, 4))
    node(ax_a, (0, y_c), "$H^{\\urcorner}$", off=(4, 5))
    lo = -L_M[1] / 2
    dim(ax_a, (wb.e_x, lo - 30), (x_c, lo - 30), "$a$", off=(0, -16))
    dim(ax_a, (0, lo - 75), (x_c, lo - 75), "$x^{\\urcorner}$", off=(0, -16))
    dim(ax_a, (-L_M[0] / 2, lo - 120), (L_M[0] / 2, lo - 120), "$L^{\\mathrm{M}}_x$", off=(0, -16))
    ri = L_M[0] / 2 + 40
    dim(ax_a, (ri, 0), (ri, wb.e_y), "$e_y$", off=(24, -16))
    dim(ax_a, (ri, wb.e_y), (ri, y_c), "$w^{\\urcorner}$", off=(24, 0))
    dim(ax_a, (ri + 70, 0), (ri + 70, y_c), "$y^{\\urcorner}$", off=(24, 0))
    dim(ax_a, (ri + 140, -L_M[1] / 2), (ri + 140, L_M[1] / 2), "$L^{\\mathrm{M}}_y$", off=(28, 0))
    le = -L_M[0] / 2 - 40
    dim(ax_a, (le, -t / 2), (le, t / 2), "$t_{xz}$", off=(-26, 0), color=GREEN)
    mid = (np.array([x_V, wb.e_y]) + np.array([x_c, y_c])) / 2
    ax_a.annotate("rim", mid, xytext=(mid[0] + 95, mid[1] + 60), fontsize=9,
                  arrowprops=dict(arrowstyle="-", lw=0.6, color=BLACK))
    ax_a.text(-0.55 * x_c, -0.6 * t / 2, "web", color=GREEN, fontsize=10)
    ax_a.set_aspect("equal")
    ax_a.set_xlim(-L_M[0] / 2 - 115, L_M[0] / 2 + 240)
    ax_a.set_ylim(-L_M[1] / 2 - 175, L_M[1] / 2 + 70)
    ax_a.set_xlabel("$x$")
    ax_a.set_ylabel("$y$")
    ax_a.set_title("(a) plan, rim of the pocket and web")

    # (b) section y = 0
    section(ax_b, wb, 1, 1e-6, web_section_polys(wb, "y", 0.0, t, 0), "(b) section $y = 0$")
    x_1, x_2, z_1, z_2 = (float(v) for v in wb.web_section_xz(0.0))
    dim(ax_b, (0, -8), (x_1, -8), "$x_1 = e_x$", off=(16, -11))
    dim(ax_b, (0, z_2 + 10), (x_2, z_2 + 10), "$x_2 = e_x + c\\sin\\gamma$", off=(0, 10))
    x_h = 0.78 * L_M[0] / 2
    dim(ax_b, (x_h, d_c), (x_h, L_V), "$h$", off=(-12, 0))
    x_z = -0.78 * L_M[0] / 2
    dim(ax_b, (x_z, 0), (x_z, d_c), "$c\\cos\\gamma$", off=(26, 0))
    dim(ax_b, (L_M[0] / 2 + 15, z_lo), (L_M[0] / 2 + 15, z_hi), "$L^{\\mathrm{M}}_z$", off=(20, 0))
    r = 26
    ang = np.radians(np.linspace(90 - np.degrees(wb.gamma), 90, 20))
    ax_b.plot(wb.e_x + r * np.cos(ang), r * np.sin(ang), color=BLACK, lw=0.6)
    ax_b.plot([wb.e_x, wb.e_x], [0, 1.3 * r], color=BLACK, lw=0.5)
    ax_b.text(wb.e_x + 0.55 * r * np.sin(wb.gamma / 2) + 1, 1.25 * r, "$\\gamma$", fontsize=9)
    ax_b.text(wb.e_x + 0.62 * wb.c * sg + 8, 0.62 * d_c - 6, "$c$", fontsize=10)
    for lab, xx, zz in (("I", -0.5 * wb.e_x, 0.5 * wb.h), ("II", wb.e_x + 0.35 * wb.c * sg + 6, 0.35 * d_c - 8),
                        ("III", 0.5 * (x_2 + 0.78 * L_M[0] / 2), d_c + 0.5 * wb.h)):
        ax_b.text(xx, zz, lab, ha="center", va="center", fontsize=8)
    ax_b.text(-0.45 * x_2, 0.5 * (z_1 + z_2), "web", color=GREEN, ha="center")
    ax_b.set_xlim(-L_M[0] / 2 - 10, L_M[0] / 2 + 60)
    ax_b.set_ylim(min(z_lo, -20) - 14, z_hi + 34)

    # (c) section y = Y_C
    section(ax_c, wb, 1, Y_C, web_section_polys(wb, "y", Y_C, t, 0),
            f"(c) section $y$ = {Y_C:.0f} mm, $e_y < y < t_{{xz}}/2$")
    x_1, x_2, z_1, z_2 = (float(v) for v in wb.web_section_xz(Y_C))
    dim(ax_c, (0, z_1 + 9), (x_1, z_1 + 9), "$x_1$", off=(0, 9))
    dim(ax_c, (0, z_2 + 10), (x_2, z_2 + 10), "$x_2$", off=(0, 10))
    dim(ax_c, (-x_2 - 20, 0), (-x_2 - 20, z_1), "$z_1$", off=(-12, 0))
    dim(ax_c, (x_2 + 20, 0), (x_2 + 20, z_2), "$z_2$", off=(12, 0))
    for lab, xx in (("IV", -0.5 * x_1), ("V", 0.5 * (x_1 + x_2) + 8)):
        zz = float(wb.web_floor(abs(xx), Y_C)) - 0.5 * wb.h - (6 if lab == "V" else 0)
        ax_c.text(xx, zz, lab, ha="center", va="center", fontsize=8)
    ax_c.text(-0.5 * x_2, 0.5 * (z_1 + z_2) + 6, "web", color=GREEN, ha="center")
    ax_c.set_xlim(-L_M[0] / 2 - 10, L_M[0] / 2 + 60)
    ax_c.set_ylim(z_lo - 14, z_hi + 34)

    # (d) section x = 0, the cap
    section(ax_d, wb, 0, 1e-6, web_section_polys(wb, "x", 0.0, t, 0), "(d) section $x = 0$ with the cap")
    dim(ax_d, (0, -10), (wb.e_y, -10), "$e_y$", off=(-16, -10))
    dim(ax_d, (wb.e_y, -10), (y_c, -10), "$w^{\\urcorner}$", off=(0, -10))
    top = max(L_V, q["L_U"])
    dim(ax_d, (-y_c, top + 12), (0, top + 12), "$y^{\\urcorner}$", off=(0, 10))
    dim(ax_d, (-t / 2, -38), (t / 2, -38), "$t_{xz}$", off=(0, -10), color=GREEN)
    dim(ax_d, (-0.5 * wb.e_y, wb.h), (-0.5 * wb.e_y, L_V), "$c\\cos\\gamma$", off=(-26, 0))
    z_side = float(wb.web_floor(0.0, t / 2))
    dim(ax_d, (t / 2 + 12, 0), (t / 2 + 12, z_side), "$z_1(t_{xz}/2)$", off=(40, 0), color=GREEN)
    node(ax_d, (y_c, z_c), "$H^{\\urcorner}$", off=(5, -14))
    _theta_arc(ax_d, wb, q, wb.e_y)
    ax_d.text(-0.55 * t / 2, 0.5 * (wb.h + L_V), "web", color=GREEN, ha="center")
    ax_d.text(0.72 * y_c, 0.62 * z_c - 4, "IV", fontsize=8, ha="center", va="center")
    ax_d.text(0, 0.5 * wb.h, "I", fontsize=8, ha="center", va="center")
    ax_d.text(-0.5 * (wb.e_y + y_c), 0.5 * z_c + 16, "$b$", fontsize=10, ha="center")
    ax_d.set_xlim(-L_M[1] / 2 - 10, L_M[1] / 2 + 75)
    ax_d.set_ylim(min(z_lo, 0) - 58, top + 30)
    for ax in (ax_b, ax_c):
        ax.set_xlabel("$x$")
        ax.set_ylabel("$z$")
    ax_d.set_xlabel("$y$")
    ax_d.set_ylabel("$z$")
    fig.suptitle(f"Fig. {num}  Web in the plane $y = 0$, $t_{{xz}}$ = {t:.0f} mm, $\\theta$ = {theta_deg(wb):.1f}° "
                 "(thick module TM, bounding box dashed)", y=0.95)
    return _finish(fig, out, f"fig{num}_web_xz.png", show)


# ── Fig. 2 ────────────────────────────────────────────────────────────────────

def fig_yz(wb, t=None, out=None, show=True, num=2):
    """Pocket and the web in the plane x = 0: (a) plan, (b) section x = 0,
    (c) section e_x < x < x_V, (d) section x_V < x < x_U."""
    q = quantities(wb)
    L_M = q["L_M"]
    x_c, y_c, z_c, x_V, w, L_V, L_U = q["x_U"], q["y_U"], q["z"], q["x_V"], q["w"], q["L_V"], q["L_U"]
    z_lo, z_hi, top = q["lo"][2], q["hi"][2], max(q["L_V"], q["L_U"])
    t = 2 * (x_V + 0.6 * (x_c - x_V)) if t is None else t
    X_B = wb.e_x + 0.55 * (x_V - wb.e_x)
    X_C = x_V + 0.35 * (x_c - x_V)

    fig = plt.figure(figsize=(14, 8.6))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.0, 1.5], hspace=0.38, wspace=0.2)
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b, ax_c, ax_d = (fig.add_subplot(gs[k, 1]) for k in range(3))

    draw_plan_context(ax_a, wb)
    draw_web_plan(ax_a, wb, 0, t)
    ax_a.add_patch(Polygon(rim_polygon(wb), fc="none", ec=BLACK, lw=1.3, zorder=3))
    ax_a.add_patch(plt.Rectangle(q["lo"][:2], *L_M[:2], fc="none", ec=BLACK, lw=0.6, ls=(0, (4, 3))))
    for x0, lab in ((0.0, "(b)"), (X_B, "(c)"), (X_C, "(d)")):
        ax_a.plot([x0, x0], [-L_M[1] / 2, L_M[1] / 2], color=GREEN, lw=0.7, ls="-.")
        ax_a.text(x0 + 4, -L_M[1] / 2 + 8, lab, va="bottom", color=GREEN)
    u_B, u_C = X_B - wb.e_x, X_C - wb.e_x
    node(ax_a, (X_B, wb.e_y + w * u_B / wb.a), "", color=GREEN, ms=3)
    node(ax_a, (X_C, wb.e_y + w * u_C / wb.a), "", color=GREEN, ms=3)
    node(ax_a, (X_C, wb.e_y + w * (X_C - x_V) / (x_c - x_V)), "", color=GREEN, ms=3)
    node(ax_a, (0, 0), "$O$", off=(-13, -13))
    node(ax_a, (wb.e_x, wb.e_y), "$C^{\\urcorner}$", off=(-20, 6))
    node(ax_a, (x_V, wb.e_y), "$V^{\\urcorner}$", off=(6, -13))
    node(ax_a, (x_c, y_c), "$U^{\\urcorner}$", off=(5, 4))
    node(ax_a, (0, y_c), "$H^{\\urcorner}$", off=(4, 5))
    lo = -L_M[1] / 2
    dim(ax_a, (0, lo - 30), (wb.e_x, lo - 30), "$e_x$", off=(-14, -16))
    dim(ax_a, (wb.e_x, lo - 30), (x_V, lo - 30), "$c\\sin\\gamma$", off=(0, -16))
    dim(ax_a, (x_V, lo - 30), (x_c, lo - 30), "$a - c\\sin\\gamma$", off=(0.5 * (x_c - x_V) + 45, 0))
    dim(ax_a, (0, lo - 75), (x_c, lo - 75), "$x^{\\urcorner}$", off=(0, -16))
    dim(ax_a, (-t / 2, lo - 120), (t / 2, lo - 120), "$t_{yz}$", off=(0, -16), color=GREEN)
    ri = L_M[0] / 2 + 40
    dim(ax_a, (ri, wb.e_y), (ri, y_c), "$w^{\\urcorner}$", off=(24, 0))
    dim(ax_a, (ri + 70, 0), (ri + 70, y_c), "$y^{\\urcorner}$", off=(24, 0))
    ax_a.text(-0.3 * x_c, 0.55 * y_c, "web", color=GREEN, fontsize=10)
    ax_a.set_aspect("equal")
    ax_a.set_xlim(-L_M[0] / 2 - 30, L_M[0] / 2 + 170)
    ax_a.set_ylim(-L_M[1] / 2 - 175, L_M[1] / 2 + 70)
    ax_a.set_xlabel("$x$")
    ax_a.set_ylabel("$y$")
    ax_a.set_title("(a) plan, rim of the pocket and web")

    # (b) section x = 0
    section(ax_b, wb, 0, 1e-6, web_section_polys(wb, "x", 0.0, 0, t), "(b) section $x = 0$, $0 \\leq x \\leq e_x$")
    dim(ax_b, (0, -8), (wb.e_y, -8), "$e_y$", off=(18, -9))
    dim(ax_b, (0, top + 10), (y_c, top + 10), "$y^{\\urcorner}$", off=(0, 10))
    dim(ax_b, (-4, wb.h), (-4, L_V), "$c\\cos\\gamma$", off=(-26, 0))
    dim(ax_b, (y_c + 6, 0), (y_c + 6, z_c), "$z^{\\urcorner}$", off=(14, 0))
    dim(ax_b, (L_M[1] / 2 + 40, z_lo), (L_M[1] / 2 + 40, z_hi), "$L^{\\mathrm{M}}_z$", off=(22, 0))
    _theta_arc(ax_b, wb, q, wb.e_y)
    ax_b.text(-0.5 * y_c, 0.5 * (wb.h + L_V), "web", color=GREEN, ha="center")

    # (c) section x = X_B, the valley crease
    section(ax_c, wb, 0, X_B, web_section_polys(wb, "x", X_B, 0, t),
            f"(c) section $x$ = {X_B:.0f} mm, $e_x < x < x_V$")
    P = wb.web_section_yz(X_B)            # (0, z_II), (e_y, z_II), (y_CU, z_CU), (y_U, L_U), (e_y, L_V), (0, L_V)
    z_II, y_CU, z_CU = P[0, 1], P[2, 0], P[2, 1]
    dim(ax_c, (-8, 0), (-8, z_II), "$z_{\\mathrm{II}}$", off=(-16, 0))
    dim(ax_c, (0, top + 10), (y_CU, top + 10), "$y_{\\mathrm{CU}}$", off=(0, 10))
    dim(ax_c, (y_CU + 10, 0), (y_CU + 10, z_CU), "$z_{\\mathrm{CU}}$", off=(18, 0))
    node(ax_c, (y_CU, z_CU), "", color=GREEN, ms=3)
    for lab, yy in (("II", 0.0), ("V", 0.5 * (wb.e_y + y_CU)), ("IV", 0.5 * (y_CU + y_c))):
        ax_c.text(yy, float(wb.web_floor(X_B, yy)) - 0.5 * wb.h - 3, lab, ha="center", va="center", fontsize=8)
    ax_c.text(-0.5 * y_CU, 0.5 * (z_II + L_V) + 4, "web", color=GREEN, ha="center")

    # (d) section x = X_C, two triangles
    section(ax_d, wb, 0, X_C, web_section_polys(wb, "x", X_C, 0, t),
            f"(d) section $x$ = {X_C:.0f} mm, $x_V < x < x^{{\\urcorner}}$")
    P = wb.web_section_yz(X_C)            # (y_FL, cap), (y_CU, z_CU), (y_U, L_U)
    y_FL, y_CU, z_CU = P[0, 0], P[1, 0], P[1, 1]
    dim(ax_d, (0, top + 10), (y_FL, top + 10), "$y_{\\mathrm{FL}}$", off=(0, 10))
    dim(ax_d, (0, z_lo - 4), (y_CU, z_lo - 4), "$y_{\\mathrm{CU}}$", off=(0, -10))
    dim(ax_d, (y_CU + 10, 0), (y_CU + 10, z_CU), "$z_{\\mathrm{CU}}$", off=(18, 0))
    node(ax_d, (y_CU, z_CU), "", color=GREEN, ms=3)
    node(ax_d, (y_FL, P[0, 1]), "", color=GREEN, ms=3)
    ax_d.text(-0.5 * (y_FL + y_c), 0.5 * (z_CU + P[0, 1]) + 4, "web", color=GREEN, ha="center", va="center")
    for ax, ylo in ((ax_b, min(z_lo, 0) - 20), (ax_c, min(z_lo, 0) - 20), (ax_d, z_lo - 30)):
        ax.set_xlim(-L_M[1] / 2 - 10, L_M[1] / 2 + 85)
        ax.set_ylim(ylo, top + 34)
        ax.set_xlabel("$y$")
        ax.set_ylabel("$z$")
    fig.suptitle(f"Fig. {num}  Web in the plane $x = 0$, $t_{{yz}}$ = {t:.0f} mm, $\\theta$ = {theta_deg(wb):.1f}° "
                 "(thick module TM, bounding box dashed)", y=0.95)
    return _finish(fig, out, f"fig{num}_web_yz.png", show)


# ── Fig. 3 ────────────────────────────────────────────────────────────────────

def fig_cross(wb, t_xz=None, t_yz=None, out=None, show=True, num=3, with_3d=True):
    """Both webs: (a) facet pieces of the crossing on the quarter with their
    centroids, (b) plan of the module, (c) 3D view.  The default thicknesses
    make the crossing cut facets I, II, IV and V."""
    q = quantities(wb)
    L_M = q["L_M"]
    t_xz = 2 * (wb.e_y + 0.15 * q["w"]) if t_xz is None else t_xz
    t_yz = 2 * (wb.e_x + 0.6 * wb.c * np.sin(wb.gamma)) if t_yz is None else t_yz
    fig = plt.figure(figsize=(15, 5.6) if with_3d else (11, 6.4))
    gs = fig.add_gridspec(1, 3 if with_3d else 2, width_ratios=[1.0, 0.8, 1.4] if with_3d else [1.0, 0.9], wspace=0.12)
    ax_a, ax_b = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

    span = 1.3 * max(t_yz / 2, t_xz / 2)
    lo = -0.3 * span
    for name, (poly, _, _) in wb.pocket_facets().items():
        ax_a.add_patch(Polygon(poly, fc="none", ec=GHOST, lw=0.6))
        V = _clip_rect(poly, lo, span, lo, span)
        if len(V) >= 3:
            ax_a.text(*V.mean(axis=0), name, color=GHOST, fontsize=11, ha="center", va="center", clip_on=True)
    for name, P, _, _ in wb.web_pieces([(0.0, t_yz / 2, 0.0, t_xz / 2)]):
        ax_a.add_patch(Polygon(P, fc=FILL_GREEN, ec=GREEN, lw=1.0, alpha=0.9))
        cr = P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]
        g = np.array([np.sum((P[:, k] + np.roll(P[:, k], -1)) * cr) for k in (0, 1)]) / (3 * cr.sum())
        node(ax_a, g, "", color=GREEN, ms=3.5)
    node(ax_a, g, "$\\bar{\\boldsymbol{x}}_P$", off=(5, 4), color=GREEN, ms=3.5)
    dim(ax_a, (0, lo / 2), (t_yz / 2, lo / 2), "$t_{yz}/2$", off=(0, -0.08 * span), color=GREEN)
    dim(ax_a, (lo / 2, 0), (lo / 2, t_xz / 2), "$t_{xz}/2$", off=(-0.1 * span, 0), color=GREEN)
    node(ax_a, (0, 0), "$O$", off=(-12, -12))
    ax_a.set_xlim(lo, span)
    ax_a.set_ylim(lo, span)
    ax_a.set_aspect("equal")
    ax_a.set_xlabel("$x$")
    ax_a.set_ylabel("$y$")
    ax_a.set_title("(a) pieces $P$ of the crossing on the quarter")

    draw_plan_context(ax_b, wb)
    draw_web_plan(ax_b, wb, t_xz, t_yz)
    ax_b.add_patch(Polygon(rim_polygon(wb), fc="none", ec=BLACK, lw=1.2, zorder=3))
    ax_b.add_patch(plt.Rectangle((-t_yz / 2, -t_xz / 2), t_yz, t_xz, fc="none", ec=GREEN, lw=1.0, hatch="////",
                                 zorder=4))
    ax_b.set_aspect("equal")
    ax_b.set_xlim(-L_M[0] / 2 - 10, L_M[0] / 2 + 10)
    ax_b.set_ylim(-L_M[1] / 2 - 10, L_M[1] / 2 + 10)
    ax_b.set_xlabel("$x$")
    ax_b.set_title("(b) plan, crossing hatched")

    if with_3d:
        draw_module_with_web(fig.add_subplot(gs[2], projection="3d"), wb, t_xz, t_yz, "(c) module with both webs")
    fig.suptitle(f"Fig. {num}  Both webs, $t_{{xz}}$ = {t_xz:.0f} mm, $t_{{yz}}$ = {t_yz:.0f} mm", y=1.0)
    return _finish(fig, out, f"fig{num}_both_webs.png", show)


# ── Fig. 4 ────────────────────────────────────────────────────────────────────

def fig_assembly(wb, t_xz, t_yz, out=None, show=True, num=4, with_3d=True):
    """(a) module O and its four diagonal neighbours with webs, (b) plan of
    module O and its eight closest neighbours, all placed by assemble_instructions."""
    q = quantities(wb)
    mods = wb.assemble_instructions("TMSE", NEIGHBOURS)
    wb.build_web(t_xz, t_yz)
    X_w, F_w = wb.catalogue_web(0)
    tops, segs = web_top(wb)

    fig = plt.figure(figsize=(13, 6.2) if with_3d else (8, 8))
    items, pts = [], []
    for m in (mods[:5] if with_3d else []):
        A, b = m["transform"]
        X = np.asarray(m["X"], float)
        items.append((X, m["I"], FILL_MAIN if m["index"] == 0 else (0.95, 0.95, 0.95), (0.0, 0.0, 0.0)))
        items.append((X_w @ A.T + b, F_w, FILL_GREEN, (0.0, 0.0, 0.0)))
        pts.append(X)
    if with_3d:
        ax3 = fig.add_subplot(1, 2, 1, projection="3d")
        draw_solids(ax3, items, size=45.0)
        P = np.vstack(pts)
        set_3d(ax3, P.min(axis=0), P.max(axis=0))
        ax3.set_title(f"(a) module $O$ and its diagonal neighbours (TMSE), $t_{{xz}}$ = {t_xz:.0f}, "
                      f"$t_{{yz}}$ = {t_yz:.0f} mm")

    ax = fig.add_subplot(1, 2, 2) if with_3d else fig.add_subplot(1, 1, 1)
    X_Z, F_Z = wb.catalogue_surfaces("ZTM", 0)
    rim = rim_polygon(wb)
    rim = np.c_[rim, wb.web_cap(rim[:, 1])]          # the rim lies on the cap
    for m in mods:
        A, b = m["transform"]
        tf = lambda Y: np.asarray(Y, float) @ A.T + b
        Z = tf(X_Z)
        for f in F_Z:
            ax.fill(Z[f, 0], Z[f, 1], fc="none", ec=GHOST, lw=0.3)
        for T in tops:
            ax.add_patch(Polygon(tf(T)[:, :2], fc=FILL_GREEN, ec=FILL_GREEN, lw=0.3, zorder=2))
        for s in segs:
            S = tf(s)
            ax.plot(S[:, 0], S[:, 1], color=GREEN, lw=1.2, zorder=2.5)
        ax.add_patch(Polygon(tf(rim)[:, :2], fc="none", ec=BLACK, lw=0.9, zorder=3))
        ax.plot(*b[:2], "o", ms=2.5, color=BLACK)
    ax.set_aspect("equal")
    ax.autoscale_view()
    if q["flat"]:
        y0, x0 = ax.get_ylim()[0], ax.get_xlim()[1]
        dim(ax, (0, y0 + 40), (q["S_x"], y0 + 40), "$S_x$", off=(0, -40))
        dim(ax, (x0 - 40, 0), (x0 - 40, q["S_y"]), "$S_y$", off=(50, 0))
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.set_title(("(b) " if with_3d else "") + ("plan" if q["flat"] else "plan projection") + ", rims (black) and webs (green)")
    fig.suptitle(f"Fig. {num}  Webs in the {'flat' if q['flat'] else 'curved'} assembly, "
                 f"$\\theta$ = {theta_deg(wb):.1f}°", y=0.98)
    return _finish(fig, out, f"fig{num}_assembly.png", show)


# ── Fig. 5 ────────────────────────────────────────────────────────────────────

def _hull(P):
    """Convex hull (monotone chain) of 2D points, counter-clockwise."""
    P = sorted(map(tuple, np.round(P, 9)))
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for p in P:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(P):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def fig_bolts(wb, out=None, show=True, num=5):
    """The head that sets both bolt limits: (a) section x = x_b with the xz web
    at t_bolt,xz, (b) zoom of the head, (c) plan of the head with both webs at
    their bolt limits."""
    q = quantities(wb)
    L_M = q["L_M"]
    hd = min(wb.web_bolt_heads(), key=lambda h: h["y_min"])
    x_b, y_b, z_b = hd["exit"]
    n = hd["n"]
    r, h_hd = wb.d_head / 2, wb.h_head
    t_bx, t_by = wb.web_t_bolts("xz"), wb.web_t_bolts("yz")

    def head_section(sy):
        E, nn = np.array([sy * y_b, z_b]), np.array([sy * n[1], n[2]])
        u = np.array([nn[1], -nn[0]])
        return np.array([E - r * u, E + r * u, E + r * u + h_hd * nn, E - r * u + h_hd * nn]), E, nn, u

    fig, (ax, az, ap) = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={"width_ratios": [2.3, 1.0, 1.0]})
    for a_ in (ax, az):
        section(a_, wb, 0, x_b, web_section_polys(wb, "x", x_b, t_bx, 0), "")
        for sy in (1, -1):
            H_sec, E, nn, u = head_section(sy)
            a_.add_patch(Polygon(H_sec, fc=HEAD, ec=BLACK, lw=0.6))
            a_.plot(*np.c_[E - 18 * nn, E + (h_hd + 14) * nn], color=BLACK, lw=0.5, ls="-.")
    dim(ax, (0, -12), (y_b, -12), "$y_{\\mathrm{b}}$", off=(0, -11))
    dim(ax, (0, -36), (hd["y_min"], -36), "$y_{\\min} = t_{\\mathrm{bolt},xz}/2$", off=(0, -11), color=GREEN)
    ax.add_patch(plt.Rectangle((hd["y_min"] - 30, z_b - 30), 60 + y_b - hd["y_min"], 60, fc="none", ec=GHOST, lw=0.8))
    ax.text(y_b + 36, z_b + 32, "(b)", color=GHOST)
    ax.text(0, 0.5 * (wb.h + q["L_V"]), "web", color=GREEN, ha="center")
    ax.set_xlim(-L_M[1] / 2 - 10, L_M[1] / 2 + 10)
    ax.set_ylim(min(q["lo"][2], 0) - 62, q["hi"][2] + 20)
    ax.set_xlabel("$y$")
    ax.set_ylabel("$z$")
    ax.set_title(f"(a) section $x = x_{{\\mathrm{{b}}}}$ = {x_b:.1f} mm, $t_{{xz}} = t_{{\\mathrm{{bolt}},xz}}$")

    H_sec, E, nn, u = head_section(1)
    dim(az, H_sec[3] + 5 * nn, H_sec[2] + 5 * nn, "$d_{\\mathrm{head}}$", off=tuple(7 * nn))
    dim(az, H_sec[1] + 4 * u, H_sec[2] + 4 * u, "$h_{\\mathrm{head}}$", off=tuple(12 * u))
    az.annotate("", xy=E + (h_hd + 13) * nn - 7 * u, xytext=E + h_hd * nn - 7 * u,
                arrowprops=dict(arrowstyle="-|>", lw=0.9, color=BLACK))
    az.text(*(E + (h_hd + 13) * nn - 12 * u), "$\\boldsymbol{n}$", fontsize=11, ha="center")
    for yv, lab, col in ((y_b, "$y_{\\mathrm{b}}$", BLACK), (hd["y_min"], "$y_{\\min}$", GREEN)):
        az.axvline(yv, color=col, lw=0.6, ls=(0, (3, 2)))
        az.text(yv, z_b - 27, lab, color=col, ha="center", va="bottom", bbox=dict(fc="white", ec="none", pad=0.4))
    node(az, E, "exit point", off=(-8, -16))
    az.set_xlim(hd["y_min"] - 30, y_b + 30)
    az.set_ylim(z_b - 30, z_b + 30)
    az.set_xlabel("$y$")
    az.set_title("(b) head on the floor, section $x = x_{\\mathrm{b}}$")

    # (c) plan of the head: projection of the cylinder, both webs at their limits
    draw_plan_context(ap, wb)
    draw_web_plan(ap, wb, t_bx, t_by)
    ap.add_patch(Polygon(rim_polygon(wb), fc="none", ec=BLACK, lw=1.0, zorder=3))
    X_h, _ = bolt_head_mesh(hd["exit"], n, r, h_hd, n_seg=48)
    ap.add_patch(Polygon(_hull(X_h[:, :2]), fc=HEAD, ec=BLACK, lw=0.6, zorder=4))
    node(ap, (x_b, y_b), "", ms=2.5)
    for v, lab, col, vertical in ((x_b, "$x_{\\mathrm{b}}$", BLACK, True), (hd["x_min"], "$x_{\\min}$", GREEN, True),
                                  (y_b, "$y_{\\mathrm{b}}$", BLACK, False), (hd["y_min"], "$y_{\\min}$", GREEN, False)):
        if vertical:
            ap.axvline(v, color=col, lw=0.6, ls=(0, (3, 2)))
            ap.text(v, y_b + 27, lab, color=col, ha="center", bbox=dict(fc="white", ec="none", pad=0.4))
        else:
            ap.axhline(v, color=col, lw=0.6, ls=(0, (3, 2)))
            ap.text(x_b + 27, v, lab, color=col, va="center", bbox=dict(fc="white", ec="none", pad=0.4))
    dim(ap, (x_b - r, y_b - 18), (x_b + r, y_b - 18), "$d_{\\mathrm{head}}$", off=(0, -6))
    ap.set_xlim(x_b - 35, x_b + 35)
    ap.set_ylim(y_b - 35, y_b + 35)
    ap.set_aspect("equal")
    ap.set_xlabel("$x$")
    ap.set_ylabel("$y$")
    ap.set_title("(c) plan, $t_{yz} = t_{\\mathrm{bolt},yz}$, $t_{xz} = t_{\\mathrm{bolt},xz}$")
    fig.suptitle(f"Fig. {num}  Bolt head of the diagonal connection and the webs that reach it", y=1.03)
    return _finish(fig, out, f"fig{num}_bolt_heads.png", show)


# ── Figs. 6 and 11 ────────────────────────────────────────────────────────────

def fig_volumes(wb, out=None, show=True, num=6):
    """V_xz(t) and V_yz(t) of the closed forms against the volume of the web solid."""
    X_SE, F_SE = wb.catalogue_surfaces("TMSE", 0)
    V_module = solid_volume(X_SE, F_SE)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for plane, ls, vol in (("xz", "-", wb.web_volume_xz), ("yz", "--", wb.web_volume_yz)):
        t_max = wb.web_t_max(plane)
        t = np.linspace(0.0, t_max, 600)
        ax.plot(t, [vol(ti) / 1e6 for ti in t], ls=ls, color=GREEN, lw=1.4, label=f"$V_{{{plane}}}$, closed form")
        td = np.linspace(t_max / 10, t_max, 10)
        Vd = []
        for ti in td:
            wb.build_web(*((ti, 0) if plane == "xz" else (0, ti)))
            Vd.append(solid_volume(*wb.catalogue_web(0)) / 1e6)
        ax.plot(td, Vd, "o" if plane == "xz" else "s", ms=4, mfc="white", mec=BLACK,
                label=f"web solid, plane {plane}")
    q = quantities(wb)
    marks = [(2 * wb.e_y, "$2e_y$"), (wb.web_t_bolts("xz"), "$t_{\\mathrm{bolt},xz}$"),
             (wb.web_t_max("xz"), "$2y^{\\urcorner}$"), (2 * wb.e_x, "$2e_x$"), (2 * q["x_V"], "$2x_V$"),
             (wb.web_t_bolts("yz"), "$t_{\\mathrm{bolt},yz}$"), (wb.web_t_max("yz"), "$2x^{\\urcorner}$")]
    top = 1.05 * wb.web_volume_xz(wb.web_t_max("xz")) / 1e6
    for k, (v, lab) in enumerate(sorted(m for m in marks if np.isfinite(m[0]))):
        ax.axvline(v, color=GHOST, lw=0.7)
        ax.text(v, top * (1.0 + 0.07 * (k % 2)), lab, ha="center", va="bottom", fontsize=8)
    ax.set_xlabel("thickness $t_{xz}$ or $t_{yz}$ [mm]")
    ax.set_ylabel("$V$ [L]")
    ax.set_xlim(0, 1.03 * wb.web_t_max("xz"))
    ax.set_ylim(0, 1.22 * top)
    sec = ax.secondary_yaxis("right", functions=(lambda v: 100 * v * 1e6 / V_module, lambda p: p * V_module / 100 / 1e6))
    sec.set_ylabel(f"$V / V_{{\\mathrm{{module}}}}$ [%],  $V_{{\\mathrm{{module}}}}$ = {V_module / 1e6:.2f} L (TMSE)")
    ax.legend(loc="lower right", frameon=False)
    ax.set_title(f"Fig. {num}  Web volumes over the thickness", pad=22)
    return _finish(fig, out, f"fig{num}_web_volumes.png", show)


def fig_designs(modules, t_xz, t_yz, out=None, show=True, num=11, with_3d=True):
    """Designs side by side, {name: wb}: module with both webs (top) and the
    section x = 0 with the cap (bottom)."""
    n = len(modules)
    fig = plt.figure(figsize=(5.4 * n, 6.6) if with_3d else (5.4 * n, 2.6))
    gs = fig.add_gridspec(2 if with_3d else 1, n, height_ratios=[2.3, 0.8] if with_3d else [1.0], hspace=0.02)
    for k, (name, wb) in enumerate(modules.items()):
        q = quantities(wb)
        label = (f"({'abcdef'[k]}) {name}, $\\theta$ = {theta_deg(wb):.1f}°, "
                 f"$V_{{\\mathrm{{web}}}}$ = {wb.web_volume(t_xz, t_yz) / 1e6:.3f} L")
        if with_3d:
            draw_module_with_web(fig.add_subplot(gs[0, k], projection="3d"), wb, t_xz, t_yz, label.replace(", $V", "\n$V"))
        ax = fig.add_subplot(gs[1 if with_3d else 0, k])
        section(ax, wb, 0, 1e-6, web_section_polys(wb, "x", 0.0, t_xz, t_yz),
                "section $x = 0$" if with_3d else label + "\nsection $x = 0$")
        _theta_arc(ax, wb, q, wb.e_y)
        ax.set_xlim(-q["L_M"][1] / 2 - 10, q["L_M"][1] / 2 + 10)
        ax.set_ylim(q["lo"][2] - 10, q["hi"][2] + 15)
        ax.set_xlabel("$y$")
        ax.set_ylabel("$z$")
    fig.suptitle(f"Fig. {num}  Flat and curved designs, $t_{{xz}}$ = {t_xz:.0f} mm, $t_{{yz}}$ = {t_yz:.0f} mm", y=0.99)
    return _finish(fig, out, f"fig{num}_designs.png", show)


# ── script ────────────────────────────────────────────────────────────────────

def all_figures(wb, t_xz, t_yz, out=OUT, show=False, modules=None):
    """The web figures of the notebook, written into out; Fig. 11 when modules
    ({name: wb}) are given.  The 3D views are in the viewer (view3d.py)."""
    figs = [
        fig_xz(wb, out=out, show=show),
        fig_yz(wb, out=out, show=show),
        fig_cross(wb, out=out, show=show, with_3d=False),
        fig_assembly(wb, t_xz, t_yz, out=out, show=show, with_3d=False),
        fig_bolts(wb, out=out, show=show),
        fig_volumes(wb, out=out, show=show),
    ]
    if modules:
        figs.append(fig_designs(modules, t_xz, t_yz, out=out, show=show, with_3d=False))
    wb.build_web(t_xz, t_yz)
    return figs if not show else None


def main(argv=None):
    p = argparse.ArgumentParser(description="Figures of the webs of the module")
    p.add_argument("--design", choices=sorted(DESIGNS), default="vault", help="running example of Figs. 1 to 6")
    p.add_argument("--out", type=Path, default=None, help="default outputs/web_sandwich/<design>")
    p.add_argument("--t-xz", type=float, default=None, help="thickness of the web in the plane y = 0 [mm], default h")
    p.add_argument("--t-yz", type=float, default=None, help="thickness of the web in the plane x = 0 [mm], default h")
    a = p.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    modules = {name: design(name)[0] for name in DESIGNS}
    wb = modules[a.design]
    t_xz = wb.h if a.t_xz is None else a.t_xz
    t_yz = wb.h if a.t_yz is None else a.t_yz
    out = a.out or OUT / a.design
    for fig in all_figures(wb, t_xz, t_yz, out=out, modules=modules):
        plt.close(fig)
    print(f"{DESIGNS[a.design][0]}: figures in {out}")


if __name__ == "__main__":
    main()
