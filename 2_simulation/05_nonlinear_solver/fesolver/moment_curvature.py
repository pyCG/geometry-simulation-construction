"""
moment_curvature - M-k of a general cross-section and the load-deflection that follows from it

The general cross-section model of Spartali et al. 2021 and Spartali 2024 (dissertation Sec. 3.4), on rectangles and on the
real folded section of a waterbomb module. Plane sections, N = 0, one equilibrium solve per curvature k. The derivation, the
strain diagrams and the material laws are in notebooks/moment_curvature.ipynb.

    eps(z) = eps_0 + k (z_0 - z),    int sigma_c(eps) b(z) dz + sum A_i c_i sigma_r(c_i^2 eps(z_i)) = 0
    M(k) = int sigma_c b (z_0 - z) dz + sum A_i c_i sigma_r (z_0 - z_i)

b(z) comes from cutting the solids at y = y_0, the rovings from the bars the package lays (X_LR) that cross the plane;
c_i is the cosine of a roving with the span direction y.
"""
import math

import os

import numpy as np
from scipy.optimize import brentq

# LC3, common set of the tension-only calibration (calibration/WB2.0-LC3/tension_only/result.json), E_c and f_c measured, s the mean
# crack spacing of the tension tests, eps_cu identified from the largest moment of the bending coupons
LC3 = dict(E_c=33500.0, f_c=89.5, f_t=4.45, G_F=0.95, s=40.714, eps_cu=5.5e-3, E_r=110000.0, f_ru=1578.6, A_warp=1.85)
# the FLAT_MODULE deck (Pagel): the material of the ATENA campaign, for comparison with that campaign only
DECK = dict(E_c=23800.0, f_c=90.0, f_t=2.03, G_F=0.134, s=12.7, eps_cu=3.5e-3, E_r=123880.0, f_ru=1150.0, A_warp=1.85)


def sigma_c(eps, m, tension=True):
    """Concrete, tension positive: parabola-rectangle up to eps_cu, then 0; linear to f_t, Hordijk over the band s."""
    eps = np.asarray(eps, float)
    if "comp_curve" in m:                                    # a tabulated compression (|eps|, |sigma|), e.g. the FE law's uniaxial curve
        ce, cs = m["comp_curve"]                             # at its band (facet_beam.fe_compression); past the table its last value
        comp = -np.interp(np.maximum(-eps, 0.0), ce, cs)
    else:
        eps_c2 = m.get("eps_c2", 2.0 * m["f_c"] / m["E_c"])     # EN 1992-1-1 3.1.7: give 2.0e-3 for the design law
        e = np.minimum(np.maximum(-eps, 0.0) / eps_c2, 1.0)
        comp = np.where(-eps <= m["eps_cu"], -m["f_c"] * (2.0 * e - e * e), 0.0)
    if not tension:
        return np.where(eps < 0.0, comp, 0.0)
    e_cr = m["f_t"] / m["E_c"]
    x = np.maximum(eps - e_cr, 0.0) * m["s"] / (5.14 * m["G_F"] / m["f_t"])
    c1, c2 = 3.0, 6.93
    soft = m["f_t"] * np.where(x < 1.0, (1.0 + (c1 * x)**3) * np.exp(-c2 * x) - x * (1.0 + c1**3) * np.exp(-c2), 0.0)
    return np.where(eps < 0.0, comp, np.where(eps <= e_cr, m["E_c"] * eps, soft))


def sigma_r(eps, m):
    """Rovings: linear to f_ru in tension, then broken; no stress in compression. With eps_ud in m, reinforcing steel: linear to
    the yield stress f_ru in both directions, a horizontal branch to eps_ud (EN 1992-1-1 3.2.7), then nothing."""
    eps = np.asarray(eps, float)
    if "eps_ud" in m:
        return np.where(np.abs(eps) <= m["eps_ud"], np.clip(m["E_r"] * eps, -m["f_ru"], m["f_ru"]), 0.0)
    s = m["E_r"] * np.maximum(eps, 0.0)
    return np.where(s <= m["f_ru"], s, 0.0)


SOLVER = os.environ.get("MK_SOLVER", "fast")           # "fast": compiled scan + Newton (mk_kernels), "reference": 25 calls + brentq


class Section:
    """Layers of concrete (z, b, dz) and rovings (z, A, c) over a width W."""

    def __init__(self, z, b, dz, z_r, a_r, c_r, width):
        self.z, self.b, self.dz = np.asarray(z, float), np.asarray(b, float), float(dz)
        self.z_r, self.a_r, self.c_r = np.asarray(z_r, float), np.asarray(a_r, float), np.asarray(c_r, float)
        self.width = float(width)
        self.x_r = (np.linspace(-width / 2.0, width / 2.0, np.size(z_r) + 2)[1:-1])
        self.z_0 = float((self.b * self.z).sum() / self.b.sum())

    def area(self):
        return float(self.b.sum() * self.dz)

    def forces(self, eps_0, kappa, m, tension=True):
        e_c = eps_0 + kappa * (self.z_0 - self.z)
        e_r = (eps_0 + kappa * (self.z_0 - self.z_r)) * self.c_r**2
        s_c = sigma_c(e_c, m, tension)
        f_r = self.a_r * self.c_r * sigma_r(e_r, m)
        n = float((s_c * self.b).sum() * self.dz + f_r.sum())
        mom = float((s_c * self.b * (self.z_0 - self.z)).sum() * self.dz + (f_r * (self.z_0 - self.z_r)).sum())
        return n, mom, e_c, e_r

    def _equilibrium(self, k, m, tension, e_prev, trace=None):
        """The root of N(eps_0) on the branch of the previous curvature: N rises with eps_0 there. The stresses fall to 0
        past eps_cu and past f_ru, so N has other, unphysical roots; the search widens from eps_prev until a rise brackets.
        trace, a list, receives the (eps_0, N) of every iteration of the root search."""
        if trace is None and SOLVER == "fast":
            return self._equilibrium_fast(k, m, tension, e_prev)
        f = lambda e: self.forces(e, k, m, tension)[0]
        for w in (2e-4, 1e-3, 4e-3, 1.5e-2):
            grid = np.linspace(e_prev - w, e_prev + w, 25)
            n = np.array([f(e) for e in grid])
            rise = np.flatnonzero((n[:-1] < 0.0) & (n[1:] >= 0.0))
            if len(rise):
                i = rise[np.argmin(np.abs(grid[rise] - e_prev))]

                def g(e):
                    v = f(e)
                    if trace is not None:
                        trace.append((float(e), float(v)))
                    return v
                return brentq(g, grid[i], grid[i + 1], xtol=1e-10)
        return None

    def _arrays(self):
        """z, b, z_r, a_r, c_r as contiguous float arrays of full length for the compiled kernels, which index them per fibre and per roving:
        numpy broadcasts a scalar or one-element b, a_r or c_r (the rectangle section has a_r of length 1), the kernels must not."""
        z, z_r = np.ascontiguousarray(self.z, dtype=float), np.ascontiguousarray(self.z_r, dtype=float)
        full = lambda v, like: np.ascontiguousarray(np.broadcast_to(np.asarray(v, float), like.shape), dtype=float)  # noqa: E731
        return z, full(self.b, z), z_r, full(self.a_r, z_r), full(self.c_r, z_r)

    def _equilibrium_fast(self, k, m, tension, e_prev):
        """The same root as the reference path above: the 25-point bracketing scan in one compiled call, then Newton on the analytic slope of
        the material laws, safeguarded by bisection inside the rising cell (mk_kernels). About 6 calls per curvature instead of 35."""
        from . import mk_kernels as kk
        p = kk.params_of(m, tension)
        z, b, z_r, a_r, c_r = self._arrays()
        for w in (2e-4, 1e-3, 4e-3, 1.5e-2):
            grid = np.linspace(e_prev - w, e_prev + w, 25)
            n = kk.n_scan(grid, k, z, b, self.dz, self.z_0, z_r, a_r, c_r, p)
            rise = np.flatnonzero((n[:-1] < 0.0) & (n[1:] >= 0.0))
            if len(rise):
                i = rise[np.argmin(np.abs(grid[rise] - e_prev))]
                return kk.root(grid[i], grid[i + 1], n[i], n[i + 1], k, z, b, self.dz, self.z_0, z_r, a_r, c_r, p, 1e-10)
        return None

    def moment_curvature(self, m, kappa_max=None, n_k=240, tension=True):
        """M(kappa) up to the first state with no equilibrium or past all rovings; arrays and the state at the peak."""
        depth = float(self.z.max() - self.z.min())
        kappa_max = kappa_max or 4.0 * m["f_ru"] / m["E_r"] / depth
        kappas = np.geomspace(kappa_max * 1e-4, kappa_max, n_k)
        if SOLVER == "fast":                              # the whole loop below, compiled (mk_kernels.curve)
            from . import mk_kernels as kk
            arrs = self._arrays()
            ks, ms, es, n, kind, k_f, m_f = kk.curve(kappas, *arrs[:2], self.dz, self.z_0, *arrs[2:], kk.params_of(m, tension))
            ks, ms, es = ks[:n].copy(), ms[:n].copy(), es[:n].copy()
            i = int(np.argmax(ms))
            first = None if kind == 0 else (("rovings", "concrete")[kind - 1], float(k_f), float(m_f))
            return dict(kappa=ks, M=ms, eps_0=es, M_R=float(ms[i]), kappa_R=float(ks[i]), first=first)
        ks, ms, es, first, e_prev = [0.0], [0.0], [0.0], None, 0.0      # the reference loop, MK_SOLVER=reference
        for k in kappas:
            e0 = self._equilibrium(k, m, tension, e_prev)
            if e0 is None:
                break
            e_prev = e0
            _, mom, e_c, e_r = self.forces(e0, k, m, tension)
            if mom < 0.0:
                break
            if first is None and len(e_r) and e_r.max() * m["E_r"] > m["f_ru"]:      # the state before, the bar has just lost its force
                first = ("rovings", ks[-1], ms[-1])
            elif first is None and -e_c.min() > m["eps_cu"]:
                first = ("concrete", ks[-1], ms[-1])
            ks.append(float(k)); ms.append(mom); es.append(float(e0))
            if len(ms) > 20 and mom < 0.5 * max(ms):
                break
        ks, ms = np.array(ks), np.array(ms)
        i = int(np.argmax(ms))
        return dict(kappa=ks, M=ms, eps_0=np.array(es), M_R=float(ms[i]), kappa_R=float(ks[i]), first=first)


def design_strengths(m, gamma_c=1.5, alpha_cc=0.85, gamma_r=1.3):
    """Design values: f_cd = alpha_cc f_c/gamma_c and f_rd = f_ru/gamma_r, gamma_r assumed."""
    return dict(m, f_c=alpha_cc * m["f_c"] / gamma_c, f_ru=m["f_ru"] / gamma_r)


def rectangle(width, height, z_r, a_r, n_z=400):
    dz = height / n_z
    z = (np.arange(n_z) + 0.5) * dz
    return Section(z, np.full(n_z, width), dz, np.atleast_1d(z_r), np.atleast_1d(a_r), np.ones(np.size(z_r)), width)


def solids_of(design, n_l=1, kind="TMSE"):
    from .geometry import assembly_solids, build_module, flat_c, resolve_instructions
    p = {k: float(design[k]) for k in ("a", "b", "e_x", "e_y", "gamma", "h")}
    p["c"] = float(design["c"]) if design.get("c") else flat_c(p["a"], p["gamma"])
    mod = build_module({**p, "l_x": 12.7, "l_y": 12.7, "n_layers": int(n_l)})
    return assembly_solids(mod, kind, resolve_instructions("unit"))


def periods(solids):
    q = next(s for s in solids if s["type"] == "Q_ur")
    b = np.asarray(q["transform"][1], float)
    return abs(float(b[0])), abs(float(b[1]))


def cut_polygons(solids, y_0, x_lim):
    """Concrete of the cut y = y_0 in the (x, z) plane: edges of every facet with the plane, joined into polygons."""
    import shapely
    from shapely.geometry import LineString, box
    from shapely.ops import polygonize, unary_union
    out = []
    for s in solids:
        segments = []
        X = np.asarray(s["X"], float)
        for face in s["faces"]:
            pts = X[np.asarray(face, int)]
            d = pts[:, 1] - y_0
            crossing = []
            for i in range(len(pts)):
                j = (i + 1) % len(pts)
                if d[i] * d[j] < 0.0:
                    t = d[i] / (d[i] - d[j])
                    crossing.append(np.round((pts[i] + t * (pts[j] - pts[i]))[[0, 2]], 5))   # the two facets of an edge must meet
            crossing = sorted(crossing, key=lambda v: (v[0], v[1]))
            for a, b in zip(crossing[::2], crossing[1::2]):
                segments.append(LineString([a, b]))
        if segments:
            out += list(polygonize(unary_union(segments)))
    return unary_union(out).intersection(box(x_lim[0], -1e6, x_lim[1], 1e6)) if out else shapely.Polygon()


def _web_faces(solids, y_0, window, margin=0.0):
    """The upper faces of the inclined facets along y (outward normal up, no y component) of every solid, cut at y_0: ((x0, z0), (x1, z1), (n_x, n_z))."""
    out = []
    for s in solids:
        X = np.asarray(s["X"], float)
        for face, n in zip(s["faces"], np.asarray(s["normals"], float)):
            if not (n[2] > 0.02 and abs(n[1]) < 1e-6 and abs(n[0]) > 0.02):
                continue
            P = X[np.asarray(face, int)]
            d = P[:, 1] - y_0
            pts = []
            for i in range(len(P)):
                j = (i + 1) % len(P)
                if d[i] * d[j] < 0.0:
                    q = P[i] + d[i] / (d[i] - d[j]) * (P[j] - P[i])
                    pts.append((q[0], q[2]))
            if len(pts) != 2:
                continue
            (x0, z0), (x1, z1) = pts
            if max(x0, x1) < window[0] - margin or min(x0, x1) > window[1] + margin:
                continue
            out.append(((x0, z0), (x1, z1), np.array([n[0], n[2]]) / np.hypot(n[0], n[2])))
    return out


def _centre_web_rovings(x_r, z_r, faces, t_x, h):
    """The rovings of a web thickened by t_x along x lie in the middle of the thickened web (user, 2026-11-10): those within the plate h under an
    upper face, away from its ends, move t_x / 2 along x towards the centre of their module."""
    x = np.asarray(x_r, float)
    z = np.asarray(z_r, float)
    for (x0, z0), (x1, z1), n in faces:
        e = np.array([x1 - x0, z1 - z0])
        L2 = float(e @ e)
        if L2 <= 0.0:
            continue
        u = ((x - x0) * e[0] + (z - z0) * e[1]) / L2
        s = (x - x0) * n[0] + (z - z0) * n[1]               # along the outward normal of the upper face, negative inside the plate
        inside = (u > 0.05) & (u < 0.95) & (s < 0.0) & (s > -h)
        x[inside] += np.sign(n[0]) * t_x / 2.0
    return x.tolist()


def _web_bands(solids, y_0, window, t, along_x=False):
    """Bands of width t on the upper faces of the inclined facets along y (outward normal up, no y component) of every solid, cut at y_0:
    along the normal of the face, or with along_x horizontally, the face extruded by t along x towards the centre of its module."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    bands = []
    for s in solids:
        X = np.asarray(s["X"], float)
        for face, n in zip(s["faces"], np.asarray(s["normals"], float)):
            if not (n[2] > 0.02 and abs(n[1]) < 1e-6 and abs(n[0]) > 0.02):
                continue
            P = X[np.asarray(face, int)]
            d = P[:, 1] - y_0
            pts = []
            for i in range(len(P)):
                j = (i + 1) % len(P)
                if d[i] * d[j] < 0.0:
                    q = P[i] + d[i] / (d[i] - d[j]) * (P[j] - P[i])
                    pts.append((q[0], q[2]))
            if len(pts) != 2:
                continue
            (x0, z0), (x1, z1) = pts
            off = np.array([np.sign(n[0]) * t, 0.0]) if along_x else np.array([n[0], n[2]]) / np.hypot(n[0], n[2]) * t
            if max(x0, x1) < window[0] - t or min(x0, x1) > window[1] + t:
                continue
            bands.append(Polygon([(x0, z0), (x1, z1), (x1 + off[0], z1 + off[1]), (x0 + off[0], z0 + off[1])]).buffer(0.01))
    return unary_union(bands) if bands else Polygon()


def folded(design, n_l=1, y_0=0.5, m=LC3, n_z=500, only=None, n_e=0, e_h=0.0, a_e=None, a_u=None, solids=None, cover=None, t_layer=0.0, cover_top=None, gap=None, t_ii=0.0, t_x=0.0,
           spread=False):
    """The section of one period 2 S_x at y = y_0 (default just off the symmetry plane, whose vertices are on it), with every module the cut
    crosses: the full module E near the middle of the unit, the quarter modules Q at its ends, both where they overlap.

    Every module has its strip of width 2 e_x about its own centre x_c (E at 0, the Q at +-S_x); its bottom flange is the part of the strip
    within h of the underside of that module in the cut. e_h thickens each bottom flange upwards, so that it is h + e_h deep from the underside.
    n_e extra layers lie only there, with the rovings of the full layer: the flange holds n_e + 1 layers at the even pitch (h + e_h) / (n_e + 2)
    from its underside, the full layer keeps its own height and the extra layers take the other slots.
    a_e is the warp roving area of the extra layers, a grid with another spacing smeared on the same heights, by default m["A_warp"].
    a_u is that of the full layers above half the depth, by default m["A_warp"]; sec.share_u is the share of the full-layer rovings there.
    sec.is_flange marks the full layer in the bottom flanges, sec.is_strip the extra layers. solids, from solids_of, saves building them again.
    cover, if given, is the clear distance of the layers of the flange to its underside [mm], cover_top that to its top (cover by default), gap
    the clear distance between two layers (cover_top by default), t_layer the height of one layer: the extra layers then lie on the pitch
    t_layer + gap from the full layer, the lowest positions first down to the cover above the underside, then above the full layer, so that
    they lie as low as they can (instead of the even pitch above). spread (with cover): all n_e + 1 layers of the flange on one even pitch
    from cover + t_layer/2 above the underside to cover_top + t_layer/2 below the top of h + e_h, the full layer moved to the slot nearest its
    height (12_MDO strip_layers = spread; user, 27 Nov 2026: "the new reinforcements should cover the whole hight and be spaced there, along
    the hight h + h_e").
    t_ii thickens the inclined facets that run along y (facet II, the webs of the cut) on their upper face along their normal, which no
    neighbouring module touches; since their normal has no y component the band in the cut is t_ii wide (slab_facets, user 2026-11-09).
    t_x extrudes the same faces along x instead, towards the centre of their module, a band t_x wide horizontally (user 2026-11-10).
    """
    from shapely.geometry import LineString, box
    solids = solids_of(design, n_l) if solids is None else solids
    s_x, _ = periods(solids)
    if only:                                               # a single module, not the row of the assembly
        solids = [s for s in solids if s["type"] in only]
    window = (-s_x, s_x)
    shape = cut_polygons(solids, y_0, window)
    _, z_lo, _, z_hi = shape.bounds
    h, e_x = float(design["h"]), float(design["e_x"])
    flanges = []                                           # (x_c, underside) of the bottom flange of each module the cut crosses
    for s in solids:
        own = cut_polygons([s], y_0, window)
        if own.is_empty or own.area <= 0.0:
            continue
        x_c = float(np.asarray(s["transform"][1], float)[0])
        z_m = own.bounds[1]
        if own.intersection(box(x_c - e_x, z_m, x_c + e_x, z_m + h)).area > 0.3 * 2.0 * e_x * h:
            flanges.append((x_c, z_m))
    if e_h:
        for x_c, z_m in flanges:
            shape = shape.union(box(max(x_c - e_x, -s_x), z_m, min(x_c + e_x, s_x), z_m + h + e_h))
    ht_shape = None
    if t_ii or t_x:
        bands = _web_bands(solids, y_0, window, t_x or t_ii, along_x=bool(t_x)).intersection(box(-s_x, -1e6, s_x, 1e6))
        ht_shape = bands.difference(shape)                 # the concrete the thickening adds, kept apart for drawing
        shape = shape.union(bands).intersection(box(-s_x, -1e6, s_x, 1e6))
    z_0, z_hi = shape.bounds[1], shape.bounds[3]
    dz = (z_hi - z_0) / n_z
    z = z_0 + (np.arange(n_z) + 0.5) * dz
    b = np.array([shape.intersection(LineString([(-s_x - 1.0, v), (s_x + 1.0, v)])).length for v in z])
    x_r, z_r, c_r, layer, src = [], [], [], [], []
    for i_s, s in enumerate(solids):
        for per_dir in (s.get("X_LR") or {}).values():
            Xr, I = per_dir["warp"]
            Xr, I = np.asarray(Xr, float), np.asarray(I, int).reshape(-1, 2)
            if not len(I):
                continue
            p0, p1 = Xr[I[:, 0]], Xr[I[:, 1]]
            d0, d1 = p0[:, 1] - y_0, p1[:, 1] - y_0
            hit = d0 * d1 < 0.0
            t = d0[hit] / (d0[hit] - d1[hit])
            q = p0[hit] + t[:, None] * (p1[hit] - p0[hit])
            v = p1[hit] - p0[hit]
            keep = np.abs(q[:, 0]) <= s_x
            x_r += q[keep, 0].tolist()
            z_r += q[keep, 2].tolist()
            c_r += (np.abs(v[keep, 1]) / np.linalg.norm(v[keep], axis=1)).tolist()
            src += [i_s] * int(keep.sum())
    if t_x:                                                # the rovings of the thickened webs in the middle of their thickness
        x_r = _centre_web_rovings(x_r, z_r, _web_faces(solids, y_0, window, t_x), t_x, h)
    n_full = len(z_r)
    upper = np.asarray(z_r) >= z_lo + (z_hi - z_lo) / 2.0
    groups = [[i for i in range(n_full) if abs(x_r[i] - x_c) <= e_x and z_m - 1e-6 <= z_r[i] < z_m + h] for x_c, z_m in flanges]
    flange = np.zeros(n_full, bool)
    for g in groups:
        flange[g] = True
    if n_e:
        pitch = (h + e_h) / (n_e + 2)
        for (x_c, z_m), g in zip(flanges, groups):
            if not g:
                continue
            z_f = float(np.mean([z_r[i] for i in g]))
            if cover is None:
                slots = [z_m + k * pitch for k in range(1, int(n_e) + 2)]
            elif spread:
                c_t = cover if cover_top is None else cover_top
                lo, hi = z_m + cover + t_layer / 2.0, z_m + h + e_h - c_t - t_layer / 2.0
                slots = [lo + j * max(hi - lo, 0.0) / int(n_e) for j in range(int(n_e) + 1)]
            else:
                c_t = cover if cover_top is None else cover_top
                p, lo = t_layer + (c_t if gap is None else gap), z_m + cover + t_layer / 2.0
                below = [z_f - j * p for j in range(1, int((z_f - lo) / p + 1e-9) + 1)]      # every position below the full layer
                above = [z_f + j * p for j in range(1, int(n_e) + 1 - len(below))]
                slots = sorted(below + above)[:int(n_e)] + [z_f]           # lowest first; the full layer keeps its own height
            own = int(np.argmin([abs(v - z_f) for v in slots]))         # the slot of the full layer
            for k_l, o in enumerate([v - z_f for k, v in enumerate(slots) if k != own]):
                x_r += [x_r[i] for i in g]
                z_r += [z_r[i] + o for i in g]
                c_r += [c_r[i] for i in g]
                src += [src[i] for i in g]
                layer += [k_l + 1] * len(g)
            if spread and cover is not None:                             # the full layer on its slot of the even pitch
                for i in g:
                    z_r[i] += slots[own] - z_f
    a_full = np.where(upper, m["A_warp"] if a_u is None else a_u, m["A_warp"])
    a_r = np.r_[a_full, np.full(len(z_r) - n_full, m["A_warp"] if a_e is None else a_e)]
    sec = Section(z, b, dz, z_r, a_r, c_r, 2.0 * s_x)
    sec.shape, sec.x_r, sec.y_0 = shape, np.array(x_r), float(y_0)
    sec.share_u = float(upper.mean()) if n_full else 0.0
    sec.is_upper = np.r_[upper, np.zeros(len(z_r) - n_full, bool)]           # full layers above half the depth
    sec.is_strip = np.r_[np.zeros(n_full, bool), np.ones(len(z_r) - n_full, bool)]   # extra layers
    sec.is_flange = np.r_[flange, np.zeros(len(z_r) - n_full, bool)]          # full layer in the bottom flanges 2 e_x
    sec.strip_layer = np.r_[np.zeros(n_full, int), np.asarray(layer, int)]    # extra layer 1 ... n_e from the underside, 0 for the full layers
    sec.solid = np.asarray(src, int)                                         # the module solid each roving belongs to, for drawing
    sec.ht_shape = ht_shape                                                  # the bands of t_ii on the facets, None without
    return sec


def facet_resistance(h, n_l, m, a_weft=0.44, spacing=12.7):
    """Moment capacity per mm of a flat facet spanning across the module, its weft rovings evenly over the thickness."""
    z_r = [h * (i + 1) / (n_l + 1) for i in range(int(n_l))]
    sec = rectangle(1.0, h, z_r, a_weft / spacing, n_z=120)
    return sec.moment_curvature(m, kappa_max=8.0 * m["f_ru"] / m["E_r"] / h, n_k=80)["M_R"]


def beam_deflection(mk, m_ref, L, load="uniform", n=801):
    """Mid-span deflection of the simply supported prismatic beam with the largest moment m_ref at mid-span (Spartali 2024,
    Eq. 3.41): w = int k(m(y)) m_unit(y) dy, m_unit the moment of a unit force at mid-span. load: uniform or point at mid-span."""
    y = np.linspace(0.0, L, n)
    unit = np.minimum(y, L - y) / 2.0
    m_y = 4.0 * m_ref * y * (L - y) / L**2 if load == "uniform" else m_ref * 4.0 * unit / L
    i = int(np.argmax(mk["M"]))
    k_asc, m_asc = mk["kappa"][:i + 1], np.maximum.accumulate(mk["M"][:i + 1])
    if m_ref > m_asc[-1]:
        return math.inf
    return float(np.trapezoid(np.interp(m_y, m_asc, k_asc) * unit, y))


# the bending coupons of the LC3 campaign: section 100 x 15 mm, textile at mid-depth, 7 rovings, three-point bending
COUPON_B, COUPON_H, COUPON_L, COUPON_ROVINGS = 100.0, 15.0, 500.0, 7


def bending_coupon(m=LC3, tension=True, n_f=200):
    """Force against mid-span deflection of the bending coupon from M-k, up to the peak; F = 4 M/L."""
    sec = rectangle(COUPON_B, COUPON_H, COUPON_H / 2.0, COUPON_ROVINGS * m["A_warp"])
    mk = sec.moment_curvature(m, tension=tension, n_k=400)
    f = np.linspace(0.0, 4.0 * mk["M_R"] / COUPON_L, n_f + 1)[1:]
    w = np.array([beam_deflection(mk, x * COUPON_L / 4.0, COUPON_L, "point") for x in f])
    return dict(F=f, w=w, F_R=f[-1], w_R=w[-1], mk=mk, section=sec)
