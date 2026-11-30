"""The FE case of a design of the MDO (12_MDO, slab_app): the module or the assembly exactly as the MDO builds it, so that the FE model
of higher fidelity checks that design and no other.

Taken from 12_MDO itself (its functions, not copies):
  - per module i along the span (slab_report._mods_of): the spacing s_F of the full layer in the bottom flange, the extra layers n_E
    of the strip and the thickening e_h = slab_capacity.e_h_of(r, n_E) of that module's flange;
  - the full layer (n_L = 1, at h / 2) on s_W in the webs and the top flanges and on s_F in the strip 2 e_x, the weft on s_W, from the
    package's TMSEB catalogues as slab_app._scene lays them, the rovings of facets II and V moved into the middle of their extrusion
    (slab_app._ht_shift);
  - the extrusion h_t = slab_capacity.facet_thickening(r) of facets II and V along x, on the faces slab_app._ht_faces picks;
  - the warp roving area A_f x A_warp (slab_capacity.wb_material), the layers' rule t_grid, cover, c_b and gap of input/slab_inputs.yaml.
In 3D (the MDO is a section at mid-span):
  - the bottom flange of a module is its flat plate in the strip 2 e_x (2 e_x x 2 e_y in plan, thickness h); e_h thickens that plate
    upwards, an own solid bonded to its top face;
  - the extra layers lie in the thickened plate only, at the heights of moment_curvature.folded (below the full layer down to c_b + t/2
    above the underside on the pitch t_grid + gap, then above it), copies of the plate's warp rovings;
  - h_t: one prism per face of facets II and V, along x towards the centre of the module, bonded to the face.
The modules keep their contact (TMSEB), every added solid is bonded (node to surface) to what it touches.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

from .paths import MDO_SCRIPTS, MODELING, PHD, add_thesis_packages

SLAB = MDO_SCRIPTS                                          # 12_MDO of the thesis: stage 08 here (optional)


def slab():
    """12_MDO's page module (its run open, as the app's MDO tab)."""
    if str(SLAB) not in sys.path:
        sys.path.insert(0, str(SLAB))
    import slab_app as m
    return m


def _moved(S, A, t):
    return (np.asarray(S, float).reshape(-1, 3) @ A.T + t).reshape(-1, 2, 3)


def _plates(s, e_x, h, tol=0.05):
    """The flat bottom plates of a module solid in its strip: (bottom polygon xy, z_bottom, top face index) for every face pair
    n_z = -1 at z_b and n_z = +1 at z_b + h with the same footprint, within |x - x_c| <= e_x."""
    X = np.asarray(s["X"], float); N = np.asarray(s["normals"], float); x_c = float(np.asarray(s["transform"][1], float)[0])
    out = []
    for fb, nb in zip(s["faces"], N):
        if nb[2] > -0.999:
            continue
        Pb = X[fb]; zb = float(Pb[:, 2].mean())
        if abs(Pb[:, 0].mean() - x_c) > e_x + tol or np.ptp(Pb[:, 2]) > tol:
            continue
        for k, (ft, nt) in enumerate(zip(s["faces"], N)):
            Pt = X[ft]
            if nt[2] > 0.999 and abs(Pt[:, 2].mean() - zb - h) < tol and np.allclose(np.sort(Pt[:, :2], axis=0), np.sort(Pb[:, :2], axis=0), atol=tol) and len(ft) == len(fb):
                out.append((Pb[:, :2], zb, k))
                break
    return out


def _prism(P, d):
    """A prism over the planar polygon P (corners in order) extruded by the vector d: corners and faces, oriented outward (the faces are
    turned when the corners run the other way round d: fesolver refuses an inside-out solid, MDO_0 27 Nov 2026)."""
    P = np.asarray(P, float); n = len(P)
    X = np.vstack([P, P + np.asarray(d, float)])
    faces = [list(range(n)), list(range(2 * n - 1, n - 1, -1))] + [[k, (k + 1) % n, n + (k + 1) % n, n + k] for k in range(n)]
    if _volume(X, faces) < 0.0:
        faces = [f[::-1] for f in faces]
    return X, faces


def _volume(X, faces) -> float:
    """The signed volume of a closed polyhedron (divergence theorem, fan triangles); positive when the faces are oriented outward."""
    X = np.asarray(X, float); v = 0.0
    for f in faces:
        for k in range(1, len(f) - 1):
            v += float(np.dot(X[f[0]], np.cross(X[f[k]], X[f[k + 1]])))
    return v / 6.0


#: the extrusion h_t of a face whose outline is not convex as one prism per triangle of the face (a prism over a non-convex outline,
#: extruded along x, is not z-monotone: the swept mesher refuses it). Off by default, so the cases of the DoE campaign stay as they ran;
#: 12_MDO/scripts/mdo_fe_check.py turns it on (MDO_0, user, 27 Nov 2026).
HT_CONVEX = False


def _clip_y(S, y_lo, y_hi):
    """Warp segments (n, 2, 3) clipped to y_lo <= y <= y_hi (they run along y)."""
    out = []
    for p, q in S:
        if q[1] < p[1]:
            p, q = q, p
        lo, hi = max(p[1], y_lo), min(q[1], y_hi)
        if hi - lo < 1e-6 or q[1] - p[1] < 1e-12:
            continue
        a, b = (lo - p[1]) / (q[1] - p[1]), (hi - p[1]) / (q[1] - p[1])
        out.append([p + a * (q - p), p + b * (q - p)])
    return np.asarray(out, float).reshape(-1, 2, 3)


def _clip(V, n, c):
    """The convex polytope of the corners V cut to n . x <= c: its corners (the corners inside and where the segments from the inside
    to the outside cross the plane; for a convex polytope these span the cut), or None when nothing is left."""
    V = np.asarray(V, float); d = V @ n - c; inn, out = V[d <= 1e-9], V[d > 1e-9]
    if not len(inn):
        return None
    if not len(out):
        return V
    di, do = d[d <= 1e-9], d[d > 1e-9]
    cut = [a + (b - a) * (-x / (y - x)) for a, x in zip(inn, di) for b, y in zip(out, do)]
    corners = np.vstack([inn, cut])
    if len(corners) > CLIP_MAX_CORNERS:              # only a run-away cut: every other design keeps its pieces exactly as before
        return _hull_corners(corners)
    return corners


#: corners above which _clip keeps only the hull corners (design 9663bb2dc6 grew past millions, the others build in about 1 s)
CLIP_MAX_CORNERS = 2000


def _hull_corners(V):
    """Only the corners of the convex hull of the points V, or None when they hold no volume.

    _clip adds a point for every pair of an inside and an outside corner; most of these points lie inside the polytope. Without this
    step the corner count multiplies with every cut, and a prism cut by several boxes (six cuts per box) ran out of memory
    (22 Nov 2026: DoE design 9663bb2dc6 grew to 10 GB). The hull is the same polytope, so the pieces do not change."""
    from scipy.spatial import ConvexHull, QhullError
    points = np.unique(np.round(V, 9), axis=0)       # the same point twice counts once
    if len(points) < 4:                              # fewer than 4 corners: no volume (_hull drops such a piece too)
        return None
    try:
        hull = ConvexHull(points)
    except QhullError:                               # all points in one plane: no volume
        return None
    return points[hull.vertices]


def _hull(V, tol=1e-6):
    """Corners and planar faces of a convex polytope: the corners of its hull only, the hull triangles grouped by plane, the corners of
    each plane ordered around it (outward normal); None when it has no volume."""
    from scipy.spatial import ConvexHull, QhullError
    V = np.unique(np.round(np.asarray(V, float), 6), axis=0)
    if len(V) < 4:
        return None
    try:
        H = ConvexHull(V)
    except QhullError:
        return None
    if H.volume < 1.0:                                     # less than 1 mm^3: a sliver, left out
        return None
    keep = np.asarray(H.vertices); V = V[keep]; H = ConvexHull(V)
    planes = []                                            # [normal, offset, corner set]
    for simplex, eq in zip(H.simplices, H.equations):
        for P in planes:
            if P[0] @ eq[:3] > 1.0 - 1e-9 and abs(P[1] - eq[3]) < 1e-6:
                P[2].update(map(int, simplex)); break
        else:
            planes.append([eq[:3], eq[3], set(map(int, simplex))])
    faces = []
    for n, _, on in planes:
        on = np.array(sorted(on)); Q = V[on]; c = Q.mean(axis=0); u = Q[0] - c; u /= np.linalg.norm(u) or 1.0; w = np.cross(n, u)
        faces.append([int(on[k]) for k in np.argsort(np.arctan2((Q - c) @ w, (Q - c) @ u))])
    return V, faces


def _minus_boxes(X, boxes):
    """The convex prism X (corners) less the axis-aligned boxes (lo, hi): convex pieces, each [corners, faces]."""
    pieces, rest = [], [np.asarray(X, float)]
    for lo, hi in boxes:
        nxt = []
        for V in rest:
            if (V.max(axis=0) <= lo + 1e-9).any() or (V.min(axis=0) >= hi - 1e-9).any():
                nxt.append(V); continue                    # no overlap with this box
            cur = V
            for k in range(3):                             # the six sides of the box: the part outside each, the rest goes on
                for sgn, lim in ((1.0, hi[k]), (-1.0, lo[k])):
                    if cur is None:
                        break
                    n = np.zeros(3); n[k] = -sgn
                    outside = _clip(cur, n, -sgn * lim)    # sgn x_k >= sgn lim
                    if outside is not None:
                        nxt.append(outside)
                    cur = _clip(cur, -n, sgn * lim)
            # what is left of cur lies in the box: dropped
        rest = nxt
    for V in rest:
        q = _hull(V)
        if q:
            pieces.append(q)
    return pieces


def _ht_prisms(m, mesh, h_t, gamma, b, l_z, h):
    """The prisms of the extrusion h_t of facets II and V of one type of module in its own frame: one per face (the coplanar picked
    triangles of slab_app._ht_faces joined), along x towards the centre; per triangle where the face has holes."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    T, n, pick = m._ht_faces(mesh, gamma, b, l_z, h)
    if not pick.any():
        return []
    T, n = T[pick], n[pick]
    out, key = [], {}
    for k, (tri, nn) in enumerate(zip(T, n)):
        key.setdefault((tuple(np.round(nn, 4)), round(float(nn @ tri[0]), 3)), []).append(k)
    for (nk, _), ks in key.items():
        nn = np.asarray(nk, float); u = np.cross(nn, [0.0, 0.0, 1.0]); u = u / (np.linalg.norm(u) or 1.0); v = np.cross(nn, u)
        o = T[ks[0]][0]
        poly = unary_union([Polygon([((p - o) @ u, (p - o) @ v) for p in T[k]]).buffer(1e-6) for k in ks]).buffer(-1e-6)
        d = np.array([np.sign(nn[0]) * h_t, 0.0, 0.0])
        for g in getattr(poly, "geoms", [poly]):
            if g.is_empty:
                continue
            if len(g.interiors) or (HT_CONVEX and g.convex_hull.area - g.area > 1e-6 * max(g.area, 1e-9)):
                out += [_prism(T[k], d) for k in ks]           # a face with holes (or not convex, HT_CONVEX): the triangles of the MDO, each its prism
                break
            C = np.asarray(g.exterior.coords)[:-1]
            out.append(_prism([o + c[0] * u + c[1] * v for c in C], d))
    if HT_CONVEX:                                              # the prisms of sliver triangles: dropped as the slivers of the cut (W_MIN)
        out = [(X, F_) for X, F_ in out if min_width(X, F_) >= W_MIN]
    return out


def mdo_case(i: int, what: str, name: str) -> dict:
    """The case of design i of the open MDO run: what = "asm" (its n_x x n_y bolted assembly), "module" (its module at mid-span, alone)."""
    m = slab(); sc, rep = m.sc, m.rep
    r = m._row(i); rd = dict(r)
    s_m, _, n_m = rep._mods_of(rd)
    P = dict(a=float(r.a), b=float(r.b), c=float(r.c), gamma=float(r.gamma), e_x=float(r.e_x), e_y=float(r.e_y), h=float(r.h))
    per_pos = lambda k: (float(s_m[k]), int(n_m[k]), float(sc.e_h_of(rd, int(n_m[k]))))      # noqa: E731
    case = build_case(P, int(r.n_x), int(r.n_y), float(r.s_W), float(sc.facet_thickening(rd)), float(sc.area_factor(rd)), 1, float(r.L_z), what, name,
                      per_pos, kind="TMSEB")
    case["mdo"].update(run=str(getattr(sc, "ACTIVE", [None])[0] or ""), i=int(i), s_mods=[float(v) for v in s_m], n_mods=[int(v) for v in n_m])
    return case


#: a piece of the extrusion h_t left by the cut at a thickened plate thinner than this is dropped: a wedge between a triangle edge and
#: the box edge, which the mesh fills with degenerate elements (band ~0.05 mm: the M7 fit of the DoE failed on them, 19 Nov 2026)
W_MIN = 2.0


def min_width(V, F) -> float:
    """The smallest width of a convex solid over the normals of its faces (the distance between its two supporting planes)."""
    V = np.asarray(V, float); w = np.inf
    for f in F:
        P = V[list(f)]
        n = np.cross(P[1] - P[0], P[2] - P[0]); L = np.linalg.norm(n)
        if L < 1e-12:
            continue
        x = V @ (n / L); w = min(w, float(x.max() - x.min()))
    return w


def clean_solid(V, F, tol: float = 0.5):
    """A convex solid with its vertices closer than tol merged and the faces that collapse dropped: the cut of an extrusion at a box
    (_minus_boxes) leaves duplicate vertices, edges of length 0 that the mesher fills with degenerate elements."""
    V = np.asarray(V, float); keep, new = [], np.empty(len(V), int)
    for i, v in enumerate(V):
        j = next((k for k, q in enumerate(keep) if np.linalg.norm(V[q] - v) < tol), None)
        if j is None:
            keep.append(i); j = len(keep) - 1
        new[i] = j
    faces = []
    for f in F:
        g = []
        for q in (int(new[i]) for i in f):
            if not g or g[-1] != q:
                g.append(q)
        if len(g) > 1 and g[0] == g[-1]:
            g.pop()
        if len(set(g)) >= 3:
            faces.append(g)
    return V[keep], faces


def layer_heights(h: float, n_L: int, A_f: float) -> list[float]:
    """The heights of the n_L full layers above the underside of a plate h thick, as 12_MDO lays them (slab_capacity: the clear gaps
    between the layers and to both faces equal, gap = (h - n_L t_grid) / (n_L + 1)); n_L = 1 gives h / 2."""
    sc = slab().sc
    t = float(sc.t_grid(A_f)); gap = (h - n_L * t) / (n_L + 1)
    return [gap * (j + 1) + t * (j + 0.5) for j in range(n_L)]


def build_case(P: dict, n_x: int, n_y: int, s_W: float, h_t: float, A_f: float, n_L: int, L_z: float, what: str, name: str, per_pos,
               kind: str = "TMSEB", folder=None) -> dict:
    """The FE case of a module (what "module": the full module E at mid-span) or of an n_x x n_y assembly (what "asm") with the
    reinforcement and the thickenings of 12_MDO: n_L full layers (layer_heights) on s_W in the webs and the top flanges and on s_F in the
    strip 2 e_x, the weft on s_W, the extra layers n_E and the thickening e_h of each module's bottom flange, the extrusion h_t of
    facets II and V; ``per_pos(k)`` -> (s_F, n_E, e_h) of the module at position k along the span (slab_app._scene's count).
    ``kind`` TMSEB (bolted assembly, the MDO) or TMSE (one module without holes, the DoE of the surrogate)."""
    add_thesis_packages()
    from fesolver.geometry import assembly_solids, build_module, resolve_instructions, touching_facets, extra_solids
    from fesolver.presets import wb20_material
    m = slab(); sc, mp = m.sc, m.mp
    h, e_x, gamma, b_ = float(P["h"]), float(P["e_x"]), float(P["gamma"]), float(P["b"])
    # the FE solids: the package's modules, as the solver builds them from this case
    asm = what == "asm"
    assembly = {"n_x": n_x, "n_y": n_y} if asm else []
    solids = assembly_solids(build_module(dict(P, n_layers=int(n_L))), kind, resolve_instructions(assembly if asm else "unit"))
    if not asm:                                            # one module: the full module E of the unit, the one at mid-span
        solids = [s for s in solids if s["type"] == "E"][:1]
        for k, s in enumerate(solids):
            s["index"] = k
    # the MDO's scene: its catalogues and meshes of the types (slab_app._scene's arguments), one catalogue per layer height
    zs = layer_heights(h, int(n_L), A_f)
    sb = dict(a=P["a"], b=b_, c=P["c"], e_x=e_x, e_y=P["e_y"], gamma=gamma, h=h, n_x=n_x, n_y=n_y, scope="assembly", stage="TMSEB", l_x=s_W, l_y=s_W, z_m=zs[0],
              c_reinf=1.0, mapping=False, flat=False, centroids=False, rovings=False, gamma_map=gamma)
    res = mp.solve(sb)
    mesh_of = {q["name"]: q for q in res["meshes"]}
    models, cats, wefts = {}, {}, {}

    def model(s, z):
        if (s, z) not in models:
            models[(s, z)] = mp.model(mp.inputs(dict(sb, l_x=s, l_y=s, z_m=z)))
        return models[(s, z)]

    def cat(s, k):                                          # the warp of every full layer on the spacing s
        if (s, k) not in cats:
            out = []
            for z in zs:
                S = np.asarray(mp._segments(model(s, z)["wb"].catalogue_reinforcement("TMSEB", k, "folded"))["warp"], float).reshape(-1, 2, 3)
                out.append(m._ht_shift(S, mesh_of[k], h_t, gamma, b_, L_z, h) if k in mesh_of else S)
            cats[(s, k)] = np.concatenate(out)
        return cats[(s, k)]

    def weft_of(k):
        if k not in wefts:
            out = []
            for z in zs:
                S = np.asarray(mp._segments(model(s_W, z)["wb"].catalogue_reinforcement("TMSEB", k, "folded"))["weft"], float).reshape(-1, 2, 3)
                out.append(m._ht_shift(S, mesh_of[k], h_t, gamma, b_, L_z, h) if k in mesh_of else S)
            wefts[k] = np.concatenate(out)
        return wefts[k]

    # the position i of every module along the span (unit centres odd, unit boundaries even) as slab_app._scene counts it
    if asm:
        y0, y1 = float(res["box"][1]), float(res["box"][4]); sy = (y1 - y0) / n_y
        pos = lambda t: int(min(2 * n_y, max(0, round((t[1] - y0) / (sy / 2.0)))))   # noqa: E731
    else:
        k_mid = 2 * (n_y // 2) + 1 if n_y % 2 else n_y + 1                           # the full module at mid-span
        pos = lambda t: min(k_mid, 2 * n_y)                                             # noqa: E731
    t_l, gap, c_b, c_t = float(sc.t_grid(A_f)), float(sc.GAP), float(sc.COVER_B), float(sc.COVER)
    spread = bool(getattr(sc, "spread", lambda: False)())
    a_w = float(sc.wb_material()["A_warp"]) * A_f
    mat, _ = wb20_material()
    a_weft = float(mat.get("A_weft", 0.67))
    p0, p1, area, weft, extra, info = [], [], [], [], [], []
    for s in solids:
        A, t = (np.asarray(v, float) for v in s["transform"])
        k = pos(t); s_F, n_E, e_h = per_pos(k); s_F, n_E, e_h = float(s_F), int(n_E), float(e_h)
        web, fl = _moved(cat(s_W, s["type"]), A, t), _moved(cat(s_F, s["type"]), A, t)
        band = lambda W: np.abs(W[:, :, 0].mean(axis=1) - t[0]) <= e_x   # noqa: E731
        i_fl = len(p0)                                      # where the full layer of the strip starts in the bars (spread: moved to its slot)
        for S in (fl[band(fl)], web[~band(web)]):
            p0 += list(S[:, 0]); p1 += list(S[:, 1]); area += [a_w] * len(S); weft += [False] * len(S)
        n_fl = int(band(fl).sum())
        Wf = _moved(weft_of(s["type"]), A, t)
        p0 += list(Wf[:, 0]); p1 += list(Wf[:, 1]); area += [a_weft] * len(Wf); weft += [True] * len(Wf)
        plates = _plates(s, e_x, h)
        for xy, z_b, top in plates:
            if e_h > 0:                                     # the plate thickened by e_h: an own solid on its top face
                Xp, Fp = _prism(np.c_[xy, np.full(len(xy), z_b + h)], [0.0, 0.0, e_h])
                extra.append(dict(X=Xp.tolist(), faces=Fp, type="EH", role="thickening e_h"))
            if n_E > 0:                                     # the extra layers in the thickened plate, at the heights of moment_curvature.folded
                S = fl[band(fl)]
                S = S[(S[:, :, 0].min(axis=1) >= xy[:, 0].min() - 1e-6) & (S[:, :, 0].max(axis=1) <= xy[:, 0].max() + 1e-6)]
                S = _clip_y(S, xy[:, 1].min(), xy[:, 1].max())
                S = S[(np.abs(S[:, :, 2].mean(axis=1) - (z_b + h / 2.0)) < h / 2.0)]
                if not len(S):
                    continue
                zc = S[:, :, 2].mean(axis=1); z_lo_l, z_hi_l = float(zc.min()), float(zc.max())   # the lowest and the highest full layer
                S = S[np.abs(zc - z_lo_l) < 0.5]                                                     # the extra layers copy the lowest one
                p_ = t_l + gap; lo = z_b + c_b + t_l / 2.0
                if spread:                                  # 12_MDO strip_layers = spread (27 Nov 2026): all n_E + 1 layers on one even pitch over h + e_h,
                    hi = z_b + h + e_h - c_t - t_l / 2.0    # the full layer moved to the slot nearest its height (moment_curvature.folded, spread)
                    slots = [lo + j * max(hi - lo, 0.0) / n_E for j in range(n_E + 1)]
                    own = int(np.argmin([abs(v - z_lo_l) for v in slots]))
                    dz = slots[own] - z_lo_l
                    for j in range(i_fl, i_fl + n_fl):      # the full layer's bars in this plate
                        mx, my, mz = (p0[j] + p1[j]) / 2.0
                        if xy[:, 0].min() - 1e-6 <= mx <= xy[:, 0].max() + 1e-6 and xy[:, 1].min() - 1e-6 <= my <= xy[:, 1].max() + 1e-6 and abs(mz - z_lo_l) < 0.5:
                            p0[j] = p0[j] + np.array([0.0, 0.0, dz]); p1[j] = p1[j] + np.array([0.0, 0.0, dz])
                    levels = [v for k_, v in enumerate(slots) if k_ != own]
                else:
                    below = [z_lo_l - j * p_ for j in range(1, int((z_lo_l - lo) / p_ + 1e-9) + 1)]
                    above = [z_hi_l + j * p_ for j in range(1, n_E + 1 - len(below))]
                    levels = sorted(below + above)[:n_E]
                for z in levels:
                    Sz = S.copy(); Sz[:, :, 2] += z - z_lo_l
                    p0 += list(Sz[:, 0]); p1 += list(Sz[:, 1]); area += [a_w] * len(Sz); weft += [False] * len(Sz)
        if h_t > 0 and s["type"] in mesh_of:
            boxes = [(np.r_[xy.min(axis=0), z_b + h], np.r_[xy.max(axis=0), z_b + h + e_h]) for xy, z_b, _ in plates] if e_h > 0 else []
            for Xp, Fp in _ht_prisms(m, mesh_of[s["type"]], h_t, gamma, b_, L_z, h):
                Xg = np.asarray(Xp) @ A.T + t
                hit = [bx for bx in boxes if not ((Xg.max(axis=0) <= bx[0] + 1e-9).any() or (Xg.min(axis=0) >= bx[1] - 1e-9).any())]
                if not hit:
                    extra.append(dict(X=Xg.tolist(), faces=Fp, type="HT", role="extrusion h_t")); continue
                n0 = len(Fp[0]); bot = Xg[:n0]; d = Xg[n0] - Xg[0]           # where it meets a thickened plate: the union, as the MDO's section
                for q in range(1, n0 - 1):                                   # convex pieces: per triangle of the face, less the boxes
                    tri = np.array([bot[0], bot[q], bot[q + 1]])
                    for V, F in _minus_boxes(np.vstack([tri, tri + d]), hit):
                        V, F = clean_solid(V, F)
                        if len(F) < 4 or min_width(V, F) < W_MIN:            # a sliver of the cut: dropped (W_MIN)
                            continue
                        extra.append(dict(X=V.tolist(), faces=F, type="HT", role="extrusion h_t, cut by the thickened plate"))
        info.append(dict(module=int(s["index"]), type=s["type"], i=k, s_F=s_F, n_E=n_E, e_h=e_h, plates=len(plates)))
    # the bonds: the modules in contact (bolted kinds), every added solid bonded to what it touches
    allsol = solids + extra_solids(extra, len(solids))
    pairs = touching_facets(allsol)
    if HT_CONVEX:                                           # MDO cases: an added piece connected to no module (through any chain of touching
        con = set(range(len(solids)))                        # pieces) would be a mechanism; dropped (27 Nov 2026, MDO_0)
        grow = True
        while grow:
            grow = False
            for a_, _, b2, _ in pairs:
                if (a_ in con) != (b2 in con):
                    con |= {a_, b2}; grow = True
        lost = [k for k in range(len(solids), len(allsol)) if k not in con]
        if lost:
            extra = [e for k, e in enumerate(extra) if len(solids) + k in con]
            allsol = solids + extra_solids(extra, len(solids))
            pairs = touching_facets(allsol)
    tie = {"default": "contact" if kind.endswith("B") else "nts"}
    for a_, _, b2, _ in pairs:
        if max(a_, b2) >= len(solids):
            tie["%d-%d" % tuple(sorted((int(a_), int(b2))))] = "nts"
    floating = [k for k in range(len(solids), len(allsol)) if not any(k in (p[0], p[2]) for p in pairs)]
    folder = Path(folder) if folder else MODELING / "simulations" / "mdo_cases"; folder.mkdir(parents=True, exist_ok=True)
    bars_file = folder / f"{name}_bars.npz"
    np.savez_compressed(bars_file, p0=np.asarray(p0, float), p1=np.asarray(p1, float), area=np.asarray(area, float), weft=np.asarray(weft, bool))
    material = dict(mat, A_warp=a_w, n_layers=int(n_L), l_x=s_W, l_y=s_W)
    case = dict(name=name, kind=kind, parameters=P, assembly=assembly, web=None, real=None, symmetry=None, mesh_size=2.0 * h, tie=tie,
                bearing="unilateral", material=material, supports=[], loads=[], extra_solids=extra, bars_file=str(bars_file),
                mdo=dict(L_z=L_z, h_t=h_t, A_f=A_f, s_W=s_W, n_L=int(n_L), layers=[round(z, 3) for z in zs], modules=info, bars=len(p0),
                         extra_solids=len(extra), floating=floating))
    return case
