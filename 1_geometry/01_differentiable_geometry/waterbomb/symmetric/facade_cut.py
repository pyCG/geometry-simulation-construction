"""
Façade from flat WB 2.0 modules: the cut along x through the slit start.

The flat assembly (theta = 0, c = a / (1 + sin gamma)) places every
neighbour of a module by a half-turn about a vertical axis,

    T(X) = S_z X + s,   S_z = diag(-1, -1, 1),   s = [+-S_x, +-S_y, 0],

whose axis meets the plane z = const in P = s / 2.  The slit of a module
starts at P and runs along the fold direction d = [c, w, 0] / |.|.

This module holds the closed forms of the notebook WB_façade.ipynb, their
counterparts read from the package geometry, and the column model that
measures the overlap of two placed modules: a module is a vertical
extrusion of a graph (every facet has n_z > 0), so a vertical line meets
its solid in intervals [z_0, z_1], [z_2, z_3], ... and two modules overlap
in the plan integral of the common length of their intervals.
"""
import numpy as np

from .inputs import module_inputs
from .module import WaterbombModule

S_Z = np.diag([-1.0, -1.0, 1.0])


# ── design ────────────────────────────────────────────────────────────────────

def c_flat(a, gamma):
    """Crease line of the flat assembly, c = a / (1 + sin gamma)."""
    return a / (1.0 + np.sin(gamma))


def design(name="WB_FASSADE", **overrides):
    """WaterbombModule of a design point with c set to the flat value and
    every stage up to the TMSE computed."""
    kw = module_inputs(name, **overrides)
    if "c" not in overrides:
        kw["c"] = c_flat(kw["a"], kw["gamma"])
    wb = WaterbombModule(**kw)
    wb.zero_thickness_module()
    wb.thick_module()
    wb.compute_translation_vector()
    wb.thick_module_slits()
    wb.thick_module_slits_extended()
    if abs(wb.theta) > 1e-9:
        raise ValueError(f"theta = {wb.theta:.3e}: the façade cut is derived for the flat assembly")
    return wb


# ── closed forms ──────────────────────────────────────────────────────────────

def closed_forms(wb):
    """Every quantity of the derivation in closed form (flat assembly)."""
    a, b, c, h, g = wb.a, wb.b, wb.c, wb.h, wb.gamma
    e_x, e_y = wb.e_x, wb.e_y
    z = a * (1 - np.sin(g)) / np.cos(g)
    w = np.sqrt(b**2 - z**2)
    S_x = a * (1 + h / z) + c * np.sin(g) + 2 * e_x
    S_y = w * (1 + h / z) + 2 * e_y
    x_V = e_x + c * np.sin(g)
    ell = np.hypot(c, w)
    return dict(
        z=z, w=w, S_x=S_x, S_y=S_y, x_V=x_V,
        P=np.array([S_x / 2, S_y / 2, c * np.cos(g)]),
        y_P=S_y / 2,
        d=np.array([c, w, 0.0]) / ell, ell=ell,
        e_r=h * np.tan(g),
        x_r=x_V + c * (S_y / 2 - e_y) / w,        # ridge of module i at y = y_P
        n_IV=np.array([0.0, -z, w]) / b,
        n_V=np.array([-w * np.cos(g), z, w * np.sin(g)]) / b,
        n_VI=np.array([w * np.cos(g), -z, w * np.sin(g)]) / b,
        n_VII=np.array([0.0, z, w]) / b,
        cot=np.cos(g) / np.sin(g),
    )


def ridge_x(wb, y):
    """x of the ridge (lower fold line V-U) of module i at the height y."""
    f = closed_forms(wb)
    return f["x_V"] + wb.c * (np.asarray(y, float) - wb.e_y) / f["w"]


def midline_x(wb, y):
    """x of the slit midline, the line through P along d, at the height y."""
    f = closed_forms(wb)
    return f["S_x"] / 2 + wb.c * (np.asarray(y, float) - f["y_P"]) / f["w"]


# ── the same quantities read from the package geometry ───────────────────────

def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def code_values(wb):
    """Spacing, slit start, slit direction and facet normals as the package
    constructs them (quadrant transform, TMS slit nodes, ZTM nodes)."""
    A, s = wb._quadrant_transforms()[1]
    K = np.asarray(wb.X_slit, float)                 # the eight slit nodes, shifted by e
    inner = K[K[:, 1] < K[:, 1].min() + 1e-6]        # the four nodes at the slit start
    outer = K[K[:, 1] > K[:, 1].max() - 1e-6]
    C, U, V, D = wb.C_ur_i, wb.U_ur_i, wb.V_ur_i, wb.W_ur_i
    H = wb.H_mu_i
    up = lambda n: n if n[2] > 0 else -n
    return dict(
        A=A, s=s, S_x=s[0], S_y=s[1],
        P=inner.mean(axis=0), y_P=inner[:, 1].mean(),
        d=_unit(outer.mean(axis=0) - inner.mean(axis=0)),
        n_IV=up(_unit(np.cross(U - C, H - U))),
        n_V=up(_unit(np.cross(V - C, U - C))),
        n_VI=up(_unit(np.cross(U - V, D - V))),
        e_r=inner[:, 0].max() - inner[:, 0].min(),
        x_r=inner[:, 0].min(),
    )


# ── tables for the notebook ───────────────────────────────────────────────────

_CHECK_ROWS = [
    ("S_x", "$S_x$, Eq. (4)", "[mm]"),
    ("S_y", "$S_y$, Eq. (4)", "[mm]"),
    ("y_P", "$y_P = S_y/2$, Eq. (6)", "[mm]"),
    ("x_r", "$x_r$, Eq. (9)", "[mm]"),
]
_VEC_ROWS = [
    ("d", "$\\boldsymbol{d}$, Eq. (7)"),
    ("n_IV", "$\\boldsymbol{n}_{\\mathrm{IV}}$, Eq. (8)"),
    ("n_V", "$\\boldsymbol{n}_{\\mathrm{V}}$, Eq. (8)"),
    ("n_VI", "$\\boldsymbol{n}_{\\mathrm{VI}}$, Eq. (8)"),
]


def check_table(wb):
    """Markdown table: closed form against the package geometry."""
    f, k = closed_forms(wb), code_values(wb)
    rows = ["| quantity | closed form | package | difference |", "|---|---|---|---|"]
    for key, label, unit in _CHECK_ROWS:
        rows.append(f"| {label} {unit} | {f[key]:.6f} | {k[key]:.6f} | {abs(f[key] - k[key]):.1e} |")
    fmt = lambda v: "[" + ", ".join(f"{x:.5f}" for x in v) + "]"
    for key, label in _VEC_ROWS:
        rows.append(f"| {label} [--] | {fmt(f[key])} | {fmt(k[key])} | "
                    f"{np.abs(f[key] - k[key]).max():.1e} |")
    A_err = np.abs(k["A"] - S_Z).max()
    rows.append(f"| $\\boldsymbol{{S}}_z$ of Eq. (5) [--] | diag(-1, -1, 1) | linear part of the placement | {A_err:.1e} |")
    return "\n".join(rows)


def design_table(wb, name):
    """Markdown table of the design parameters."""
    f = closed_forms(wb)
    vals = [("a", wb.a), ("b", wb.b), ("c = a/(1+\\sin\\gamma)", wb.c), ("e_x", wb.e_x),
            ("e_y", wb.e_y), ("h", wb.h), ("w^{\\urcorner}", f["w"]), ("z^{\\urcorner}", f["z"])]
    head = "| " + " | ".join(f"${s}$ [mm]" for s, _ in vals) + " | $\\gamma$ [rad] |"
    line = "|" + "---|" * (len(vals) + 1)
    body = "| " + " | ".join(f"{v:.3f}" for _, v in vals) + f" | {wb.gamma:.4f} |"
    return f"Design point {name}, flat assembly.\n\n{head}\n{line}\n{body}"


# ── column model: a vertical line through a module meets it in intervals ─────

class Columns:
    """Vertical columns of one module of the flat assembly.

    The faces of the closed module (catalogue type E) are split into
    triangles over the plan; vertical faces are skipped since a vertical line
    meets them in a set of length zero.  ``crossings(p)`` returns, for plan
    points p in the module's own frame, the heights where the line enters and
    leaves the solid, sorted, as an (N, K) array padded with NaN, so that the
    solid over p is [z_0, z_1] u [z_2, z_3] u ...  ``cut=True`` removes the
    four corner pieces of the cut along x: |y| > y_P and |x| beyond the slit
    midline (Sec. 5 of the notebook)."""

    def __init__(self, wb, kind="TMSE", mesh=None):
        self.wb = wb
        self.kind = kind
        X, faces = wb.catalogue_surfaces(kind, 0) if mesh is None else mesh
        X = np.asarray(X, float)
        tris = []
        for f in faces:
            Q = X[list(f)]
            Q = Q[np.linalg.norm(Q - np.roll(Q, 1, axis=0), axis=1) > 1e-9]   # an edge collapses when e_x or e_y is 0
            if len(Q) < 3:
                continue
            n = np.zeros(3)
            for k in range(len(Q)):
                n += np.cross(Q[k], Q[(k + 1) % len(Q)])
            if np.linalg.norm(n) < 1e-12 or abs(n[2]) < 1e-9 * np.linalg.norm(n):
                continue
            for t in wb._triangulate_face(Q[:, :2]):
                tris.append(Q[list(t)])
        self.tris = np.array(tris)                       # (T, 3, 3)
        lo, hi = self.tris[:, :, :2].min(axis=1), self.tris[:, :, :2].max(axis=1)
        self.bbox = np.hstack([lo, hi])

    def crossings(self, p, cut=False, tol=1e-7):
        p = np.atleast_2d(np.asarray(p, float))
        idx, zs = [], []
        for T, (x0, y0, x1, y1) in zip(self.tris, self.bbox):
            m = np.nonzero((p[:, 0] >= x0 - 1e-9) & (p[:, 0] <= x1 + 1e-9)
                           & (p[:, 1] >= y0 - 1e-9) & (p[:, 1] <= y1 + 1e-9))[0]
            if not len(m):
                continue
            A, B, C = T
            M = np.array([[B[0] - A[0], C[0] - A[0]], [B[1] - A[1], C[1] - A[1]]])
            det = np.linalg.det(M)
            if abs(det) < 1e-12:
                continue
            lam = np.linalg.solve(M, (p[m] - A[:2]).T).T          # barycentric (l1, l2)
            inside = (lam[:, 0] >= -1e-10) & (lam[:, 1] >= -1e-10) & (lam.sum(axis=1) <= 1 + 1e-10)
            m, lam = m[inside], lam[inside]
            idx.append(m)
            zs.append(A[2] + lam[:, 0] * (B[2] - A[2]) + lam[:, 1] * (C[2] - A[2]))
        N = len(p)
        if not idx:
            return np.full((N, 0), np.nan)
        idx, zs = np.concatenate(idx), np.concatenate(zs)
        o = np.lexsort((zs, idx))
        idx, zs = idx[o], zs[o]
        keep = np.ones(len(idx), bool)
        keep[1:] = ~((idx[1:] == idx[:-1]) & (np.abs(zs[1:] - zs[:-1]) < tol))
        idx, zs = idx[keep], zs[keep]
        count = np.bincount(idx, minlength=N)
        start = np.concatenate([[0], np.cumsum(count)[:-1]])
        K = int(count.max()) if len(count) else 0
        out = np.full((N, K + (K % 2)), np.nan)
        out[idx, np.arange(len(idx)) - start[idx]] = zs
        out[count % 2 == 1] = np.nan                     # a line through an edge or a vertex
        if cut is not False and cut is not None:
            out[self.cut_mask(p, None if cut is True else float(cut))] = np.nan
        return out

    def cut_mask(self, p, y_c=None):
        """Plan points of the four corner pieces removed by the cut along x at
        the height y_c (default y_P): |y| > y_c and |x| beyond the slit midline."""
        y_c = closed_forms(self.wb)["y_P"] if y_c is None else y_c
        ax, ay = np.abs(p[:, 0]), np.abs(p[:, 1])
        return (ay > y_c) & (ax > midline_x(self.wb, ay))


def place_columns(cols, pts, A=np.eye(3), b=np.zeros(3), u=(0.0, 0.0, 0.0), cut=False):
    """Crossings of the module placed by X -> A X + b + u at the global plan
    points pts (flat assembly: A = diag(+-1, +-1, 1))."""
    A, t = np.asarray(A, float), np.asarray(b, float) + np.asarray(u, float)
    if np.abs(A[:2, 2]).max() > 1e-9 or np.abs(A[2, :2]).max() > 1e-9 or abs(A[2, 2] - 1) > 1e-9:
        raise ValueError("the column model needs placements that keep z")
    local = (np.asarray(pts, float) - t[:2]) @ A[:2, :2]          # A^T (p - t), A orthogonal
    return cols.crossings(local, cut=cut) + t[2]


def common_length(za, zb):
    """Length of the common part of two interval lists per column."""
    L = np.zeros(len(za))
    for k in range(0, za.shape[1], 2):
        for l in range(0, zb.shape[1], 2):
            seg = np.minimum(za[:, k + 1], zb[:, l + 1]) - np.maximum(za[:, k], zb[:, l])
            L += np.nan_to_num(np.clip(seg, 0.0, None))
    return L


def plan_grid(x0, x1, y0, y1, step=1.0):
    """Cell centres of a plan grid, shifted off the mesh edges, and the cell area."""
    xs = np.arange(x0 + 0.5 * step, x1, step) + 0.0137 * step
    ys = np.arange(y0 + 0.5 * step, y1, step) + 0.0291 * step
    X, Y = np.meshgrid(xs, ys)
    return np.column_stack([X.ravel(), Y.ravel()]), step * step


def pair_overlap(wb, kind="TMSE", step=1.0, cut=False, u=(0.0, 0.0, 0.0), q=1, tol=1e-6):
    """Overlap volume [mm^3] and lap contact area [mm^2] of module i and its
    neighbour on quadrant q, moved by u, over the plan of their common quarter."""
    f = closed_forms(wb)
    cols = Columns(wb, kind)
    A, b = wb._quadrant_transforms()[q]
    sx, sy = np.sign(b[0]), np.sign(b[1])
    x0, x1 = sorted((0.0, sx * f["S_x"]))
    y0, y1 = sorted((0.0, sy * f["S_y"]))
    pad = np.abs(np.asarray(u[:2], float)).max()
    pts, dA = plan_grid(x0 - pad, x1 + pad, y0 - pad, y1 + pad, step)
    zi = place_columns(cols, pts, cut=cut)
    zj = place_columns(cols, pts, A, b, u, cut=cut)
    V = common_length(zi, zj).sum() * dA
    touch = np.zeros(len(pts), bool)
    for k in range(0, zi.shape[1], 2):
        for l in range(0, zj.shape[1], 2):
            touch |= (np.abs(zi[:, k + 1] - zj[:, l]) < tol) | (np.abs(zj[:, l + 1] - zi[:, k]) < tol)
    return V, touch.sum() * dA


def overlap_table(wb, step=1.0):
    """Markdown table: overlap of module i and j^ur for TM, TMS, TMSE against Eq. (13)."""
    f = closed_forms(wb)
    V_R = f["e_r"] * wb.h / 2 * (2 * (f["w"] + wb.e_y) - f["S_y"])
    rows = ["| solid | overlap $V$ [mm$^3$] | Eq. (13) $V_{\\mathcal{R}}$ [mm$^3$] | lap area [mm$^2$] |",
            "|---|---|---|---|"]
    for kind, note in (("TM", "thick module, no slits"), ("TMS", "with slits"), ("TMSE", "with slits, extended")):
        V, A = pair_overlap(wb, kind, step)
        ref = f"{V_R:.0f}" if kind == "TM" else "0"
        rows.append(f"| {kind}, {note} | {V:.0f} | {ref} | {A:.0f} |")
    return "\n".join(rows)


def interval_length(z):
    """Total length of the intervals of each column."""
    return np.nansum(z[:, 1::2] - z[:, 0::2], axis=1) if z.shape[1] else np.zeros(len(z))


def cut_study(wb, offsets=(-40.0, -20.0, -10.0, 0.0, 10.0, 20.0, 40.0), t=5.0, step=1.0):
    """Cut heights y_c = y_P + offset: overlap of module i and j^ur at rest and
    after j^ur moved by t e_x, and the plan area where the two modules together
    are thinner than h (a notch through the joint)."""
    f = closed_forms(wb)
    cols = Columns(wb, "TMSE")
    A, b = wb._quadrant_transforms()[1]
    pts, dA = plan_grid(0.0, f["S_x"], 0.0, f["S_y"], step)
    out = []
    for off in offsets:
        y_c = f["y_P"] + off
        zi = place_columns(cols, pts, cut=y_c)
        zj = place_columns(cols, pts, A, b, cut=y_c)
        zm = place_columns(cols, pts, A, b, (t, 0.0, 0.0), cut=y_c)
        common = common_length(zi, zj)
        union = interval_length(zi) + interval_length(zj) - common
        covered = union > 0
        out.append(dict(offset=off, y_c=y_c,
                        V_rest=common.sum() * dA,
                        V_moved=common_length(zi, zm).sum() * dA,
                        notch=(covered & (union < wb.h - 1e-6)).sum() * dA))
    return out


def cut_study_table(rows):
    lines = ["| $y_c - y_P$ [mm] | overlap at rest [mm$^3$] | overlap after $t\\,\\boldsymbol{e}_x$ [mm$^3$] "
             "| thinner than $h$ [mm$^2$] |", "|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['offset']:+.0f} | {r['V_rest']:.0f} | {r['V_moved']:.0f} | {r['notch']:.0f} |")
    return "\n".join(lines)


def separation_fan(wb):
    """Angles [rad] of the horizontal separation directions of j^ur from i,
    Eq. (18): before the cut only psi (the direction d), after the cut 0..psi."""
    f = closed_forms(wb)
    return np.arctan2(f["w"], wb.c)


def direction_sweep(wb, kind="TMSE", cut=False, t=5.0, n=72, step=2.0, phi=None):
    """Overlap [mm^3] of module i and j^ur after j^ur moved by t along the
    horizontal direction [cos phi, sin phi, 0], for n angles phi (or the given
    angles, sorted)."""
    f = closed_forms(wb)
    cols = Columns(wb, kind)
    A, b = wb._quadrant_transforms()[1]
    pts, dA = plan_grid(-t, f["S_x"] + t, -t, f["S_y"] + t, step)
    zi = place_columns(cols, pts, cut=cut)
    if phi is None:
        phi = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    phi = np.sort(np.asarray(phi, float))
    V = np.array([common_length(zi, place_columns(cols, pts, A, b, (t * np.cos(p), t * np.sin(p), 0.0), cut=cut)).sum()
                  for p in phi]) * dA
    return phi, V


def corner_placements(wb):
    """Module m = j^ur of i and the three modules placed on its left: i (lower
    left of m), the module above i (upper left of m) and the row neighbour of m."""
    f = closed_forms(wb)
    S_x, S_y = f["S_x"], f["S_y"]
    m = (S_Z, np.array([S_x, S_y, 0.0]))
    left = [("i", np.eye(3), np.zeros(3)),
            ("above i", np.eye(3), np.array([0.0, 2 * S_y, 0.0])),
            ("row", S_Z, np.array([-S_x, S_y, 0.0]))]
    return m, left


def insertion_path(wb, cut=False, ts=None, step=2.0, kind="TMSE"):
    """Overlap [mm^3] of module m, moved by t e_x from its place, with the three
    modules placed on its left, for the distances t of ts."""
    f = closed_forms(wb)
    cols = Columns(wb, kind)
    ts = np.linspace(0.0, f["S_x"], 41) if ts is None else np.asarray(ts, float)
    (A_m, b_m), left = corner_placements(wb)
    pts, dA = plan_grid(-2.0, f["S_x"] + 2.0, 0.0, 2 * f["S_y"], step)
    z_left = [place_columns(cols, pts, A, b, cut=cut) for _, A, b in left]
    V = []
    for t in ts:
        zm = place_columns(cols, pts, A_m, b_m, (t, 0.0, 0.0), cut=cut)
        V.append(sum(common_length(zl, zm).sum() for zl in z_left) * dA)
    return ts, np.array(V)


def direction_table(wb, cut=False, t=5.0):
    """Markdown table: overlap of i and j^ur after a move of t along chosen
    horizontal directions."""
    psi = separation_fan(wb)
    dirs = [("$\\boldsymbol{d}$, $\\varphi = \\psi$", psi),
            ("$\\boldsymbol{e}_x$, $\\varphi = 0$", 0.0),
            ("bisector of $\\boldsymbol{e}_x$ and $\\boldsymbol{d}$, $\\varphi = \\psi/2$", psi / 2),
            ("$\\boldsymbol{e}_y$, $\\varphi = 90^{\\circ}$", np.pi / 2),
            ("$-\\boldsymbol{e}_x$, $\\varphi = 180^{\\circ}$", np.pi),
            ("$-\\boldsymbol{d}$, $\\varphi = \\psi + 180^{\\circ}$", psi + np.pi)]
    rows = [f"| direction of the move | overlap after {t:.0f} mm [mm$^3$] |", "|---|---|"]
    for label, phi in dirs:
        _, V = direction_sweep(wb, cut=cut, t=t, phi=[phi])
        rows.append(f"| {label} | {V[0]:.0f} |")
    return "\n".join(rows)


_REMOVED = {}


def removed_volume(wb, step=1.0):
    """Volume [mm^3] of the four corner pieces of the cut and of the whole
    module, column model; kept per module and step, since the façade page asks
    for the same module more than once."""
    key = tuple(round(float(getattr(wb, k)), 9) for k in ("a", "b", "c", "gamma", "e_x", "e_y", "h")) + (float(step),)
    if key not in _REMOVED:
        f = closed_forms(wb)
        cols = Columns(wb, "TMSE")
        pts, dA = plan_grid(-f["S_x"], f["S_x"], -f["S_y"], f["S_y"], step)
        z, zc = cols.crossings(pts), cols.crossings(pts, cut=True)
        if len(_REMOVED) > 64:
            _REMOVED.clear()
        _REMOVED[key] = ((interval_length(z).sum() - interval_length(zc).sum()) * dA, interval_length(z).sum() * dA)
    return _REMOVED[key]


def summary_table(names=("WB_FASSADE",), rho=2400.0):
    """Markdown table: the cut for the flat design points."""
    head = ("| design | $\\psi$ [deg] | $e_r$ [mm] | $y_P$ [mm] | module [dm$^3$] | corner pieces [dm$^3$] "
            "| corner pieces [kg] | lap area with $j^{\\urcorner}$, slits [cm$^2$] | lap area, cut [cm$^2$] "
            "| overlap after 5 mm along $\\boldsymbol{e}_x$, slits [cm$^3$] | same, cut [cm$^3$] |")
    rows = [head, "|" + "---|" * 11]
    for name in names:
        wb = design(name)
        f = closed_forms(wb)
        V_rm, V = removed_volume(wb)
        _, A0 = pair_overlap(wb, "TMSE")
        _, A1 = pair_overlap(wb, "TMSE", cut=True)
        V0, _ = pair_overlap(wb, "TMSE", u=(5.0, 0.0, 0.0))
        V1, _ = pair_overlap(wb, "TMSE", cut=True, u=(5.0, 0.0, 0.0))
        rows.append(f"| {name} | {np.degrees(separation_fan(wb)):.2f} | {f['e_r']:.2f} | {f['y_P']:.2f} "
                    f"| {V / 1e6:.2f} | {V_rm / 1e6:.2f} | {V_rm * rho * 1e-9:.2f} | {A0 / 100:.0f} | {A1 / 100:.0f} "
                    f"| {V0 / 1000:.1f} | {V1 / 1000:.1f} |")
    return "\n".join(rows)


# ── bolts on the half of facet VII and the size of the façade ───────────────

#: screw on the half of facet VII from the reference node V: edge distance 40 mm, so that the screw does not sit on V,
#: and no offsets (user, 2026-10-28); vertical: the screws of the façade on the vertical lines x = (m + 1/2) S_x,
#: d2 then follows from the other parameters (user, 2026-11-10)
FACADE_BOLT = dict(e_b=40.0, d1=0.0, d2=0.0, vertical=True)


def set_facade_bolt(wb, e_b=None, d1=0.0, d2=0.0, vertical=None):
    """Position of the bolt on the half of facet VII, with the parameters of the
    TMSEB (02_JP_Geometry Sec. 3.7): edge distance e_b from the reference node V
    (default FACADE_BOLT, 40 mm) and the offsets d1, d2 along the two edges at V;
    the diameters are those of the module, d_b, d_head (2 d_b) and h_head
    (0.6 d_b).  vertical (default FACADE_BOLT, on): d2 is not free but puts the
    screw at x = S_x/2, so that every screw of the façade lies on a vertical line
    x = (m + 1/2) S_x (bolt_ur).  Stored on wb and used by every bolt function."""
    v = FACADE_BOLT["vertical"] if vertical is None else vertical
    wb.facade_bolt = dict(e_b=float(FACADE_BOLT["e_b"] if e_b is None else e_b), d1=float(d1), d2=float(d2),
                          vertical=bool(float(v) > 0.5))
    return wb.facade_bolt


#: clearance holes of ISO 273, medium series: screw diameter d_b -> hole diameter d_h [mm]
ISO273_MEDIUM = {3: 3.4, 4: 4.5, 5: 5.5, 6: 6.6, 8: 9.0, 10: 11.0, 12: 13.5, 14: 15.5, 16: 17.5, 18: 20.0, 20: 22.0,
                 22: 24.0, 24: 26.0}


def hole_diameter(d_b):
    """Diameter d_h of the clearance hole of a screw d_b through facet VII: ISO 273 medium, 1.1 d_b for a
    diameter that is not in the table."""
    d = float(d_b)
    return ISO273_MEDIUM.get(int(round(d)), 1.1 * d) if abs(d - round(d)) < 1e-9 else 1.1 * d


def set_facade_thick(wb, on=True):
    """The option of the façade that thickens the facets V and VI to t_VII
    where they have no contact (facade_view.thick_plan); stored on wb and read
    by every mesh of the cut module."""
    wb.facade_thick = bool(on)
    return wb.facade_thick


def facade_thick(wb):
    """Whether the facets V and VI of the façade are thickened (set_facade_thick)."""
    return bool(getattr(wb, "facade_thick", False))


def bolt_params(wb, e_b=None, d1=None, d2=None, vertical=None):
    """Bolt parameters: the arguments, else those of set_facade_bolt, else
    FACADE_BOLT.  With vertical, d2 is the value bolt_ur derives, not the stored one."""
    p = dict(FACADE_BOLT, **(getattr(wb, "facade_bolt", None) or {}))
    for k, v in (("e_b", e_b), ("d1", d1), ("d2", d2)):
        if v is not None:
            p[k] = float(v)
    if vertical is not None:
        p["vertical"] = bool(float(vertical) > 0.5)
    if p["vertical"]:
        p["d2"] = _vertical_d2(wb, p["e_b"], p["d1"])
    return p


def _corner(wb, e_b, d1):
    """Node V, the edge vectors v1, v2, the angle phi between them, the bisector
    and the screw centre with d2 = 0 (bolt_ur)."""
    f = closed_forms(wb)
    X = np.array([f["x_V"], wb.e_y, f["z"]])
    E = np.array([0.5 * (f["x_V"] + f["S_x"] - wb.e_x), f["y_P"], f["z"] * (1.0 - (f["y_P"] - wb.e_y) / f["w"])])
    v1 = (E - X) / np.linalg.norm(E - X)             # the edge to facet VI, up to the cut (vii_half)
    v2 = np.array([1.0, 0.0, 0.0])
    phi = float(np.arccos(np.clip(v1 @ v2, -1.0, 1.0)))
    bis = (v1 + v2) / np.linalg.norm(v1 + v2)
    d = e_b / np.sin(phi / 2)
    return X, v1, v2, phi, bis, d, X + d * bis + d1 * v1


def _vertical_d2(wb, e_b, d1):
    """Offset d2 along the ridge (v2 = e_x) that puts the screw centre at
    x = S_x/2.  The pieces sit at x = i S_x with i + j even, so a screw at
    +-x_c of its piece lies on the lines x = (m + 1/2) S_x of every row only
    for x_c = S_x/2; the distance e_b to the ridge stays."""
    c0 = _corner(wb, e_b, d1)[-1]
    return float(0.5 * closed_forms(wb)["S_x"] - c0[0])


def bolt_ur(wb, e_b=None, d1=None, d2=None):
    """Bolt of the upper-right quarter on the half of facet VII that the cut
    leaves (lower face of VII, module frame), placed as the TMSEB bolts
    (02_JP_Geometry Sec. 3.7) from the reference node V = [x_V, e_y, z^ur], the
    ridge node of facet VII: edge vectors v1 along the edge to facet VI (towards
    W, the node before V in facet VII, as the TMSEB takes it) and v2 along the
    ridge V-M (+e_x), bisector, corner distance e_b / sin(phi/2), offsets d1,
    d2; axis n_VII through facet VII of the module only: the countersunk head
    flush with the upper face of VII, on which facet IV of the neighbour lies,
    the nut on the lower face.  X is the reference node."""
    f = closed_forms(wb)
    P = bolt_params(wb, e_b, d1, d2)
    e_b, d1, d2 = P["e_b"], P["d1"], P["d2"]
    X, v1, v2, phi, bis, d, c0 = _corner(wb, e_b, d1)
    c = c0 + d2 * v2
    t = wb.h * f["w"] / wb.b
    return dict(X=X, v1=v1, v2=v2, phi=phi, bis=bis, d=d, c=c, n=f["n_VII"], t=t, L=t,
                exit=c + t * f["n_VII"], e_b=e_b, d1=d1, d2=d2, vertical=P["vertical"])


def vii_half(wb):
    """Plan polygon of the half of facet VII that the cut leaves (upper-right
    quarter): V, the end of the strip at x = S_x, the cut corner and the point
    of the edge to facet VI at y_P, which lies half way along that edge."""
    f = closed_forms(wb)
    x_b = 0.5 * (f["x_V"] + f["S_x"] - wb.e_x)
    return np.array([[f["x_V"], wb.e_y], [f["S_x"], wb.e_y], [f["S_x"], f["y_P"]], [x_b, f["y_P"]]])


def _plane_clearance(poly, p, z_of):
    """In-plane distance of p (3D) to the edges of the plan polygon lifted by
    z_of(x, y), negative when the plan point lies outside the polygon."""
    from shapely.geometry import Point, Polygon
    P3 = np.column_stack([poly, z_of(poly[:, 0], poly[:, 1])])
    dist = np.inf
    for k in range(len(P3)):
        A, B = P3[k], P3[(k + 1) % len(P3)]
        s = np.clip((p - A) @ (B - A) / ((B - A) @ (B - A)), 0.0, 1.0)
        dist = min(dist, float(np.linalg.norm(p - A - s * (B - A))))
    return dist if Polygon(poly).contains(Point(p[:2])) else -dist


def bolt_clearance(wb, e_b=None, d1=None, d2=None):
    """Clearances [mm] of the circle of the nut and of the flush head (radius
    d_head / 2) to the boundary of the half of facet VII, on its lower face and
    on its upper face, negative where the circle leaves the half."""
    B = bolt_ur(wb, e_b, d1, d2)
    f = closed_forms(wb)
    poly = vii_half(wb)
    lower = lambda x, y: f["z"] * (1.0 - (np.asarray(y) - wb.e_y) / f["w"])
    upper = lambda x, y: lower(x, y) + wb.h
    r = wb.d_head / 2
    return _plane_clearance(poly, B["c"], lower) - r, _plane_clearance(poly, B["exit"], upper) - r


def bolt_check(wb, e_b=None, d1=None, d2=None):
    """The clearances of bolt_clearance; a ValueError when one is negative or
    when the 90 degree countersink of the head, (d_head - d_b) / 2 deep, does
    not fit in the plate."""
    B = bolt_ur(wb, e_b, d1, d2)
    c_in, c_out = bolt_clearance(wb, e_b, d1, d2)
    if min(c_in, c_out) < -1e-9:
        raise ValueError(f"bolt on facet VII not valid: clearance of the head and the nut {min(c_in, c_out):.1f} mm < 0 "
                         f"(e_b = {B['e_b']:.1f}, d_1 = {B['d1']:.1f}, d_2 = {B['d2']:.1f}, d_head = {wb.d_head:.1f} mm)")
    sink = (wb.d_head - wb.d_b) / 2
    if sink >= B["t"]:
        raise ValueError(f"bolt on facet VII not valid: the countersink of the head, {sink:.1f} mm deep, does not fit "
                         f"in the plate of facet VII, t_VII = {B['t']:.1f} mm")
    return c_in, c_out


def facade_size(wb, n_x, n_y):
    """Width, height and depth [mm] of the façade of n_x x n_y units: the
    rectangle 2 n_x S_x by 2 n_y S_y and the depth of the cut module, from the
    central zone at z = 0 to the upper face of the extended facet IV at
    y = S_y - e_y, f_IV + h = z^ur (S_y - 2 e_y) / w + h = z^ur + 2h."""
    f = closed_forms(wb)
    return 2 * n_x * f["S_x"], 2 * n_y * f["S_y"], f["z"] + 2 * wb.h


# ── fixing: countersunk screws, first bracket, second bracket and bar ───────
#
# Per module end: the two countersunk screws clamp the FIRST bracket (C profile under the
# halves of facet VII, lateral flanges at y = +-y_m); the SECOND bracket is a U channel along
# x whose legs lie on the outer faces of the flanges and are bolted to them (one bolt per side,
# axis y), and whose web is bolted onto a horizontal BAR of the substructure by a countersunk
# screw flush with the web (axis z), so that the web lies g under the lowest point of the module
# (the central zone, z = 0) and the module slides over it.
# The bars run along x at the rows y = l S_y.  The second bracket is fixed on the bar before the
# module slides in along -e_x; the flanges of the first bracket slide into the channel, and the
# bolts between the brackets are set once the module is in place.  (User, 2026-10-17: "the
# bracket 1 should be bolted on the bracket 2 that is bolted on the rail, that is not
# necessarily a rail, just a horizontal bar that holds it.")

#: sheet t_m and width w_m of both brackets, clearance g, diameter d_c of the bracket bolts,
#: width b_r (along y) and height h_r (along z) of the bar [mm]
FIXING_DEFAULTS = dict(t_m=3.0, w_m=40.0, g=2.0, d_c=6.0, b_r=40.0, h_r=40.0)
#: lengths of ISO 10642 countersunk screws and of ISO 4017 hexagon screws [mm]
ISO10642_LENGTHS = (8, 10, 12, 16, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 80, 90, 100)
ISO4017_LENGTHS = (8, 10, 12, 16, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 80, 90, 100)


def set_fixing(wb, **kw):
    """Fixing of the façade (stored on wb): both brackets of the sheet thickness
    t_m and the width w_m, clearance g, bracket bolts of the diameter d_c, bar of
    the width b_r and the height h_r.  Unknown keys (the rail parameters t_r, l_r
    of the former hook design) are ignored."""
    p = dict(FIXING_DEFAULTS)
    p.update({k: float(v) for k, v in kw.items() if v is not None and k in FIXING_DEFAULTS})
    wb.facade_fixing = p
    return p


def fixing_params(wb):
    return dict(getattr(wb, "facade_fixing", None) or FIXING_DEFAULTS)


def z_vii(wb, y):
    """Lower face of facet VII of the upper-right quarter at the height y."""
    f = closed_forms(wb)
    return f["z"] * (1.0 - (np.asarray(y, float) - wb.e_y) / f["w"])


def fixing(wb):
    """Closed forms of the fixing at the end x > 0 of a module (module frame):
    line of the screws x_s (the x of their centres), outer face y_m of the
    flanges of the first bracket (the nut of the bracket bolt g inside the cut
    line and inside the half of facet VII at the inner side of the bracket),
    bar top and web of the second bracket z_0, lower end of the flanges z_f, upper
    end of the legs z_l, height of the bracket bolts z_c, fold beta, length of the
    countersunk screw l_iso and of the bracket bolts l_c.  Bolt heads and nuts of
    the diameter d_c: head k_c = 0.7 d_c, nut h_n = 0.8 d_c, radius r_c = 0.9 d_c."""
    f = closed_forms(wb)
    P = fixing_params(wb)
    t_m, g, d_c, h_r = P["t_m"], P["g"], P["d_c"], P["h_r"]
    B = bolt_ur(wb)
    z, w, b = f["z"], f["w"], wb.b
    k_c, h_n, r_c = 0.7 * d_c, 0.8 * d_c, 0.9 * d_c
    x_s = float(B["c"][0])
    y_vi = wb.e_y + (x_s - P["w_m"] / 2 - f["x_V"]) * f["w"] / wb.a       # edge of facets VI and VII at the bracket
    y_m = min(f["y_P"], y_vi) - g - t_m - h_n           # nut of the bracket bolt ends g inside the cut line and facet VII
    z_0 = -g - t_m                                      # bar top: the web ends g under the central zone, z = 0
    z_f = z_0 + t_m + g                                 # lower end of the flanges, g above the web
    z_l = float(z_vii(wb, y_m + t_m)) - g               # upper end of the legs, g under facet VII
    z_c = (z_f + z_l) / 2                               # bracket bolts in the middle of flange and leg
    s_v = t_m * b / w                                   # vertical thickness of the bracket on facet VII
    y_k = wb.e_y - t_m * (b - w) / z                    # inner fold of the bracket
    h_nut = wb.h_head
    l_min = B["t"] + t_m + h_nut + 0.3 * wb.d_b
    l_iso = next((L for L in ISO10642_LENGTHS if L >= l_min - 1e-9), None)
    l_c_min = 2 * t_m + h_n + 0.3 * d_c
    l_c = next((L for L in ISO4017_LENGTHS if L >= l_c_min - 1e-9), None)
    return dict(P, x_s=x_s, y_m=y_m, z_0=z_0, z_f=z_f, z_l=z_l, z_c=z_c, z_bar=z_0 - h_r, s_v=s_v, y_k=y_k,
                beta=float(np.arctan2(z, w)), l_min=l_min, l_iso=l_iso, h_nut=h_nut, k_c=k_c, h_n=h_n, r_c=r_c,
                l_c_min=l_c_min, l_c=l_c, y_P=f["y_P"])


def bracket_profile(wb, sides=(1, -1)):
    """Profile of the first bracket in the plane yz: the plate under strip III and
    the halves of facet VII, with a lateral flange down to z_f at y = s y_m for
    every side s in sides; a single side closes the profile at y = 0."""
    F = fixing(wb)
    t_m, y_m, z_f, s_v, y_k = F["t_m"], F["y_m"], F["z_f"], F["s_v"], F["y_k"]
    zt = closed_forms(wb)["z"]
    zv = lambda y: float(z_vii(wb, y))

    # without a flat part under facet III (y_k <= 0, e.g. e_y = 0) the two inclined legs meet at the ridge
    flat = y_k > 0
    z_in = zt - t_m if flat else zt - s_v

    def half(s):
        """Outline of the half y s >= 0, from y = 0 on the upper face round to
        y = 0 on the lower face."""
        P = [(s * wb.e_y, zt), (s * y_m, zv(y_m)), (s * y_m, z_f), (s * (y_m - t_m), z_f),
             (s * (y_m - t_m), zv(y_m - t_m) - s_v)]
        return P + [(s * y_k, zt - t_m)] if flat else P

    def clean(P):
        """Drop consecutive repeated points (the flat part vanishes for e_y = 0)."""
        out = [P[0]]
        for q in P[1:]:
            if abs(q[0] - out[-1][0]) > 1e-9 or abs(q[1] - out[-1][1]) > 1e-9:
                out.append(q)
        if abs(out[0][0] - out[-1][0]) < 1e-9 and abs(out[0][1] - out[-1][1]) < 1e-9:
            out.pop()
        return np.array(out)

    sides = tuple(sides)
    if len(sides) == 2:
        up, lo = half(1), half(-1)
        return clean([(0.0, zt)] + up + [(0.0, z_in)] + lo[::-1])
    s = sides[0]
    P = [(0.0, zt)] + half(s) + [(0.0, z_in)]
    return clean(P if s > 0 else P[::-1])


def second_bracket_profile(wb, sides=(1, -1)):
    """Profile of the second bracket in the plane yz: a U channel with its web on
    the bar, z_0 to z_0 + t_m, and a leg on the outer face of every flange of the
    first bracket, y_m to y_m + t_m, up to z_l; a single side starts the web at the
    far edge of the bar, -s b_r / 2."""
    F = fixing(wb)
    t_m, y_m, z_0, z_l, b_r = F["t_m"], F["y_m"], F["z_0"], F["z_l"], F["b_r"]
    yo = y_m + t_m
    sides = tuple(sides)
    if len(sides) == 2:
        return np.array([(-yo, z_0), (yo, z_0), (yo, z_l), (y_m, z_l), (y_m, z_0 + t_m), (-y_m, z_0 + t_m),
                         (-y_m, z_l), (-yo, z_l)])
    P = [(-b_r / 2, z_0), (yo, z_0), (yo, z_l), (y_m, z_l), (y_m, z_0 + t_m), (-b_r / 2, z_0 + t_m)]
    return np.array(P if sides[0] > 0 else [(-y, z) for y, z in P][::-1])


def bar_profile(wb, y0=0.0):
    """Profile of the bar in the plane yz at the row y0: b_r wide, h_r high, its
    top at z_0 under the web of the second bracket."""
    F = fixing(wb)
    a, z_0, z_b = F["b_r"] / 2, F["z_0"], F["z_bar"]
    return np.array([(y0 - a, z_b), (y0 + a, z_b), (y0 + a, z_0), (y0 - a, z_0)])


def bracket_bolt_boxes(wb, s):
    """Head (inside) and nut (outside) of the bolt between the flange of the first
    and the leg of the second bracket on the side s, as yz rectangles (to be
    extruded over x_s +- r_c): the shank lies in the plates."""
    F = fixing(wb)
    y_m, t_m, k_c, h_n, r_c, z_c = F["y_m"], F["t_m"], F["k_c"], F["h_n"], F["r_c"], F["z_c"]
    head = [(y_m - t_m - k_c, z_c - r_c), (y_m - t_m, z_c - r_c), (y_m - t_m, z_c + r_c), (y_m - t_m - k_c, z_c + r_c)]
    nut = [(y_m + t_m, z_c - r_c), (y_m + t_m + h_n, z_c - r_c), (y_m + t_m + h_n, z_c + r_c), (y_m + t_m, z_c + r_c)]
    out = [np.array(head), np.array(nut)]
    return out if s > 0 else [np.array([(-y, z) for y, z in Q][::-1]) for Q in out]


def _screw_low(wb, F):
    """Lowest point of the screw (shank end and nut) in the module frame."""
    f = closed_forms(wb)
    B = bolt_ur(wb)
    n = f["n_VII"]
    l = F["l_iso"] or F["l_min"]
    nut = B["c"][2] - (F["t_m"] + wb.h_head) * n[2] - wb.d_head / 2 * n[1]
    end = B["c"][2] + (B["t"] - l) * n[2] - wb.d_b / 2 * n[1]
    return float(min(nut, end))


def fixing_check(wb):
    """Margins [mm] of the fixing, a ValueError when one is negative: the first
    bracket inside the end of the module and inside the half of facet VII, its
    flange with the bolt head outside the strip |y| <= e_y, the nut of the screw
    clear of the head of the bracket bolt, the edge distance of the bracket bolt
    in flange and leg (1.2 d_0, d_0 = d_c + 1), the screw clear of the web, the
    countersink of the bar screw (head 2 d_c) inside the web, the bar inside the
    web and the web g under the central zone; and the countersink of the screw
    (bolt_check)."""
    f = closed_forms(wb)
    F = fixing(wb)
    B = bolt_ur(wb)
    t_m, w_m, g, d_c = F["t_m"], F["w_m"], F["g"], F["d_c"]
    x_vi = f["x_V"] + wb.a * (F["y_m"] - wb.e_y) / f["w"]      # edge between facets VI and VII at y_m
    R, w, b = wb.d_head / 2, f["w"], wb.b
    m = {"end of the module": f["S_x"] - g - (F["x_s"] + w_m / 2),
         "edge of facets VI and VII": F["x_s"] - w_m / 2 - (x_vi + g),
         "flange and bolt head outside the central strip": F["y_m"] - t_m - F["k_c"] - wb.e_y,
         "nut of the screw and bracket bolt": F["y_m"] - t_m - F["k_c"] - g - (B["c"][1] + R * w / b),
         "edge distance of the bracket bolt": (F["z_l"] - F["z_f"]) / 2 - 1.2 * (d_c + 1.0),
         "screw and second bracket": _screw_low(wb, F) - (F["z_0"] + t_m + g),
         "countersink of the bar screw in the web": t_m - d_c / 2,
         "bar inside the web": F["y_m"] + t_m - F["b_r"] / 2,
         "web under the central zone": -(F["z_0"] + t_m) - g}
    bad = {k: v for k, v in m.items() if v < -1e-9}
    if bad:
        raise ValueError("fixing not valid: " + ", ".join(f"{k} {v:.1f} mm" for k, v in bad.items())
                         + f" (t_m = {t_m:.1f}, w_m = {w_m:.1f}, g = {g:.1f}, d_c = {d_c:.1f}, b_r = {F['b_r']:.1f}, "
                         f"h_r = {F['h_r']:.1f} mm)")
    bolt_check(wb)
    return m
