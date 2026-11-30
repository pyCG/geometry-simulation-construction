"""slab_app - the slab comparison as a tabbed page, stand-alone (python slab_app.py, browser at port 8773) or in a notebook (anywidget, as fesolver/mk_page).

First the RC slab and the imposed load are given, then the tool lists the waterbomb designs, a selected one is shown in 3D and against the slab: M_R and w from the M-k tool, then kg CO2-eq and EUR per m2.
One three.js renderer is moved between the tabs. Stored results are read; a selected design builds its assembly and its curve, about a second. A new span needs a search, run as a process.
"""
import functools
import importlib.util
import gzip
import json
import os
import sys
import time
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "..", "..")                         # the repository root: stages 01, 05 and 09
for p in (HERE, os.path.join(REPO, "2_simulation", "05_nonlinear_solver"), os.path.join(REPO, "1_geometry", "01_differentiable_geometry"), os.path.join(HERE, "..", "..", "09_life_cycle_assessment", "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)
import anywidget  # noqa: E402
import numpy as np  # noqa: E402
import traitlets  # noqa: E402
from fesolver import mk_page  # noqa: E402
from waterbomb.symmetric import module_page as mp  # noqa: E402
import slab_capacity as sc  # noqa: E402
import slab_inputs  # noqa: E402
import slab_lca  # noqa: E402
import slab_rc_mk  # noqa: E402
import slab_runs as runs  # noqa: E402
import slab_report as rep  # noqa: E402
import slab_section as ss  # noqa: E402

W_CAP = 1e4                    # a deflection above the curve, for the points of the plots


def _sig(a, n=5):
    return [float("%.*g" % (n, v)) for v in np.asarray(a, float).ravel()]


def _thin(k, m=160):
    return np.unique(np.linspace(0, k - 1, min(k, m)).astype(int))


def _fin(v):
    """A number for the JSON of the page, None when it is not finite."""
    return float(v) if np.isfinite(v) else None


# ---------------------------------------------------------------- scenes
def rc_scene(c):
    """The slab as a transparent box with its bars: main along the span, 20 % across, top bars at the supports."""
    L_x, L_y, h, phi, s = c["L_x"], c["L_y"], c["h"], c["phi"], c["s"]
    x = np.array([[-L_x / 2, -L_y / 2, 0], [L_x / 2, -L_y / 2, 0], [L_x / 2, L_y / 2, 0], [-L_x / 2, L_y / 2, 0]], float)
    X = np.vstack([x, x + [0, 0, h]])
    T = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
    z = h - c["d"]
    r, segs = phi / 2.0, []
    for u in np.arange(-L_x / 2 + s / 2, L_x / 2, s):
        segs.append(([u, -L_y / 2 - 100, z], [u, L_y / 2 + 100, z], r))
    s_t = 5.0 * s
    for u in np.arange(-L_y / 2 + s_t / 2, L_y / 2, s_t):
        segs.append(([-L_x / 2, u, z + phi], [L_x / 2, u, z + phi], r))
    top = h - c["cover"] - r
    for y0, y1 in ((-L_y / 2 - 100, -L_y / 2 + 0.2 * L_y), (L_y / 2 - 0.2 * L_y, L_y / 2 + 100)):
        for u in np.arange(-L_x / 2 + 2 * s, L_x / 2, 4 * s):
            segs.append(([u, y0, top], [u, y1, top], r))
    Xb, Tb = mp._cylinders(segs, n=6)
    return dict(meshes=[mp._mesh("concrete", X, T, "#8fb2d6", opacity=0.25, edges=True), mp._mesh("bars", Xb, Tb, "#00549f", edges=False)], lines=[],
                box=[-L_x / 2, -L_y / 2, 0.0, L_x / 2, L_y / 2, float(h)])


SCENE_KEYS = ("a", "b", "c", "e_x", "e_y", "gamma", "h", "n_x", "n_y", "s_F", "s_W", "n_E")


S_COLOURS = ((10.0, "#d7191c"), (12.5, "#f2b100"), (15.0, "#1f5fbf"), (17.5, "#1a9850"), (20.0, "#7f7f7f"))   # spacing of the rovings [mm] to colour, one contrasting colour per step


def spacing_colour(s):
    """The colour of a roving spacing: that of the nearest step of S_COLOURS, so neighbouring grids stand apart (red, yellow, blue, green, grey)."""
    v = np.array([k for k, _ in S_COLOURS])
    return S_COLOURS[int(np.argmin(np.abs(v - s)))][1]


def wb_scene(r):
    """The assembly at stage TMSEB from module_page, the warp rovings of each row of units along the span on the spacing of that row and coloured by it,
    the weft rovings, the extra layers of the strip, the lattice of the units on the floor and the extrusion h_t of facets II and V."""
    s_m, M_m, n_m = rep._mods_of(dict(r))
    return _scene(tuple(float(r[k]) for k in SCENE_KEYS), tuple(s_m), tuple(M_m), tuple(n_m), (float(sc.facet_thickening(dict(r))), float(r["L_z"])))


HT_COLOUR = "#d2b48c"          # the concrete of h_t, as in the sections


def _ht_mesh(m, h_t, gamma, b, l_z, h):
    """The extrusion h_t of facets II and V of one type of module along x, towards the centre of the module, as prisms on the triangles of their
    upper faces (user, 2026-11-10). A face is the upper face of II or V when its normal, turned up, is that of II, (cos g, 0, sin g), or of V,
    (cos g s, z/b, sin g s) with s = sqrt(b^2 - z^2)/b, up to the signs, points towards the centre in x (n_x x < 0, which leaves out VI, parallel
    to V in the opposite quarter but facing out), and is the top of its plate: a parallel face h n_z lower and none higher. None without h_t."""
    if h_t <= 0.0:
        return None
    T, n, pick = _ht_faces(m, gamma, b, l_z, h)
    if not pick.any():
        return None
    tri = T[pick]
    off = np.zeros((len(tri), 1, 3))
    off[:, 0, 0] = np.sign(n[pick, 0]) * h_t                     # towards the centre of the module along x
    V = np.concatenate([tri, tri + off], axis=1).reshape(-1, 3)   # 6 vertices per prism
    base = (np.arange(len(tri)) * 6)[:, None]
    faces = np.array([[0, 1, 2], [3, 5, 4], [0, 3, 4], [0, 4, 1], [1, 4, 5], [1, 5, 2], [2, 5, 3], [2, 3, 0]])
    I = (base[:, None, :] + faces[None]).reshape(-1)
    return dict(name=m["name"] + "_ht", pos=mp._b64(V, np.float32), idx=mp._b64(I.astype(np.uint32), np.uint32), color=HT_COLOUR, opacity=1.0, edges=False,
                instances=m.get("instances"))


@functools.lru_cache(maxsize=64)
def _ht_faces_cached(pos, idx, gamma, b, l_z, h):
    return _ht_faces(dict(pos=pos, idx=idx), gamma, b, l_z, h)


def _ht_shift(S, m, h_t, gamma, b, l_z, h):
    """Rovings (segments (N, 2, 3) in the frame of the type of module m) that lie in a plate of facet II or V moved h_t / 2 along x towards the centre,
    the middle of the thickened facet (user, 2026-11-10): both ends within the plate under one of its upper faces, inside the extent of that face."""
    if h_t <= 0.0 or not len(S):
        return S
    T, n, pick = _ht_faces_cached(m["pos"], m["idx"], gamma, b, l_z, h)
    S = np.array(S, float)
    for key in {tuple(np.round(v, 3)) for v in n[pick]}:
        on = pick & (np.abs(n - np.array(key)).max(axis=1) < 1e-3)
        nn = n[on][0]
        d_up = float(np.einsum("ij,ij->i", n[on], T[on][:, 0]).max())
        lo, hi = T[on].reshape(-1, 3).min(axis=0) - 2.0, T[on].reshape(-1, 3).max(axis=0) + 2.0
        P = S.reshape(-1, 3)
        dist = P @ nn - d_up                                     # below the upper face inside the plate: -h n_z < dist < 0
        ok = ((dist < 0.5) & (dist > -h * nn[2] - 0.5) & np.all((P >= lo) & (P <= hi), axis=1)).reshape(-1, 2).all(axis=1)
        S[ok, :, 0] += np.sign(nn[0]) * h_t / 2.0
    return S


def _ht_faces(m, gamma, b, l_z, h):
    """The triangles of a type of module, their normals turned up, and which of them are upper faces of facet II or V (see _ht_mesh)."""
    import base64
    P = np.frombuffer(base64.b64decode(m["pos"]), np.float32).reshape(-1, 3).astype(float)
    T = P[np.frombuffer(base64.b64decode(m["idx"]), np.uint32).reshape(-1, 3)]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    a = np.linalg.norm(n, axis=1)
    ok = a > 1e-6
    n[ok] /= a[ok, None]
    n *= np.where(n[:, 2] < 0.0, -1.0, 1.0)[:, None]
    d = np.einsum("ij,ij->i", n, T[:, 0])
    c = T.mean(axis=1)
    z = l_z - h
    s = np.sqrt(max(b**2 - z**2, 0.0)) / b
    pick = np.zeros(len(T), bool)
    for ref in (np.array([np.cos(gamma), 0.0, np.sin(gamma)]), np.array([np.cos(gamma) * s, z / b, np.sin(gamma) * s])):
        sel = ok & (np.abs(np.abs(n) - ref).max(axis=1) < 0.01) & (n[:, 0] * c[:, 0] < 0.0)
        for i in np.flatnonzero(sel):
            same = ok & (np.abs(n - n[i]).max(axis=1) < 1e-3)
            below = np.any(np.abs(d[same] - (d[i] - h * n[i, 2])) < 0.5)
            above = np.any(np.abs(d[same] - (d[i] + h * n[i, 2])) < 0.5)
            pick[i] = below and not above
    return T, n, pick


@functools.lru_cache(maxsize=64)
def _scene(key, s_mods, m_mods, n_mods=None, ht=(0.0, 0.0)):
    """The scene of one geometry, kept: a design clicked again is drawn at once; ht = (h_t, L_z) adds the extrusion of facets II and V."""
    r = dict(zip(SCENE_KEYS, key))
    b = dict(a=r["a"], b=r["b"], c=r["c"], e_x=r["e_x"], e_y=r["e_y"], gamma=r["gamma"], h=r["h"], n_x=int(r["n_x"]), n_y=int(r["n_y"]),
             scope="assembly", stage="TMSEB", l_x=r["s_W"], l_y=r["s_W"], z_m=r["h"] / 2.0, c_reinf=1.0, mapping=False, flat=False, centroids=False, rovings=False, gamma_map=r["gamma"])
    res = mp.solve(b)
    if not res["box"]:
        raise ValueError(res["checks"])
    x0, y0, _, x1, y1, _ = res["box"]
    n = b["n_y"]
    sx, sy = (x1 - x0) / b["n_x"], (y1 - y0) / n
    m = mp.model(mp.inputs(b))
    _, placed = mp.assembly(m, b["n_x"], n)
    cats = {}
    mesh_of = {q["name"]: q for q in res["meshes"]}
    def cat(s, k):                                   # the catalogue of a type of module on the grid s
        if (s, k) not in cats:
            mm = m if s == r["s_W"] else mp.model(mp.inputs(dict(b, l_x=s, l_y=s)))
            S = np.asarray(mp._segments(mm["wb"].catalogue_reinforcement("TMSEB", k, "folded"))["warp"], float).reshape(-1, 2, 3)
            cats[(s, k)] = _ht_shift(S, mesh_of[k], ht[0], r["gamma"], r["b"], ht[1], r["h"]) if k in mesh_of else S
        return cats[(s, k)]
    wefts = {}
    def weft_of(k):                                  # the weft rovings of a type, moved into the middle of the thickened facets too
        if k not in wefts:
            S = np.asarray(mp._segments(m["wb"].catalogue_reinforcement("TMSEB", k, "folded"))["weft"], float).reshape(-1, 2, 3)
            wefts[k] = (_ht_shift(S, mesh_of[k], ht[0], r["gamma"], r["b"], ht[1], r["h"]) if k in mesh_of else S).reshape(-1, 3)
        return wefts[k]
    def band(W, x_c):                                # warp segments of the bottom flange 2 e_x about the centre x_c of their module
        return np.abs(W[:, :, 0].mean(axis=1) - x_c) <= float(r["e_x"])
    warp, weft, strips = {}, [], []
    for pl in placed:
        A, t = (np.asarray(v, float) for v in pl["transform"])
        moved = lambda S: (S.reshape(-1, 3) @ A.T + t).reshape(-1, 2, 3)  # noqa: E731
        web = moved(cat(r["s_W"], pl["type"]))
        k = int(min(2 * n, max(0, round((t[1] - y0) / (sy / 2.0)))))   # the module i along the span: unit centres odd, unit corners even
        fl = moved(cat(s_mods[k], pl["type"]))
        warp.setdefault(("F", s_mods[k]), []).append(fl[band(fl, t[0])])
        if n_mods is None or n_mods[k] > 0:
            strips.append(fl[band(fl, t[0])])
        warp.setdefault(("W", r["s_W"]), []).append(web[~band(web, t[0])])
        weft.append(weft_of(pl["type"]) @ A.T + t)
    res["lines"] = [dict(name="warp", pos=mp._b64(np.vstack(v).reshape(-1, 3), np.float32), color=spacing_colour(k[1])) for k, v in sorted(warp.items()) if sum(len(a) for a in v)]
    res["lines"].append(dict(name="weft", pos=mp._b64(np.vstack(weft), np.float32), color="#9a9a9a"))
    G = [[[x0 + i * sx, y0, 0], [x0 + i * sx, y1, 0]] for i in range(b["n_x"] + 1)] + [[[x0, y0 + j * sy, 0], [x1, y0 + j * sy, 0]] for j in range(n + 1)]
    if r["n_E"]:
        if strips:                                     # the modules with extra layers in their strip
            res["lines"].append(dict(name="strip", pos=mp._b64(np.vstack(strips).reshape(-1, 3), np.float32), color="#c2188f"))
    res["lines"].append(dict(name="units", pos=mp._b64(np.asarray(G, float).reshape(-1, 3), np.float32), color="#222222"))
    res["rows"] = [dict(j=j, y0=y0 + j * sy, y1=y0 + (j + 1) * sy, s=s_mods[2 * j + 1], M_R=m_mods[2 * j + 1], color=spacing_colour(s_mods[2 * j + 1])) for j in range(n)]
    res["mods"] = [dict(k=k, s=v, color=spacing_colour(v)) for k, v in enumerate(s_mods)]
    res["module"] = dict(x=sx, y=sy, n_x=b["n_x"], n_y=n, e_x=float(r["e_x"]), n_E=int(r["n_E"]), s_W=float(r["s_W"]), c_W=spacing_colour(r["s_W"]), h_t=ht[0])
    if ht[0] > 0.0:
        res["meshes"] += [q for q in (_ht_mesh(m, ht[0], r["gamma"], r["b"], ht[1], r["h"]) for m in list(res["meshes"])) if q]
    return res


def module3d(body):
    """Tab 5: the module of cut k in 3D, the pieces of the assembly in the middle unit across the floor whose centre lies on that cut (the full module
    at the middle of a unit, the two half modules on a unit boundary), with their rovings and the extrusion h_t (user, 2026-11-10)."""
    import base64
    r = _row(body["i"])
    k = int(body.get("k", int(r.n_y)))
    res = wb_scene(r)
    x0, y0, z0, x1, y1, z1 = res["box"]
    nx, ny = int(r.n_x), int(r.n_y)
    sx, sy = (x1 - x0) / nx, (y1 - y0) / ny
    xm, yk = (x0 + x1) / 2.0, y0 + k * sy / 2.0
    cand = []                                            # (mesh, instance, centre) of every piece whose centre lies on the cut
    for m in res["meshes"]:
        if m["name"].endswith("_ht"):
            continue
        P = np.frombuffer(base64.b64decode(m["pos"]), np.float32).reshape(-1, 3).astype(float)
        mid = (P.min(axis=0) + P.max(axis=0)) / 2.0
        for M in (m.get("instances") or [list(np.eye(4).ravel())]):
            A = np.asarray(M, float).reshape(4, 4).T                      # column-major, as three.js reads it
            w = A[:3, :3] @ mid + A[:3, 3]
            if abs(w[1] - yk) < sy / 4.0:
                cand.append((m, M, w, P, A))
    if not cand:
        return dict(meshes=[], lines=[], box=None, title="no module on this cut")
    xs = min((c[2][0] for c in cand), key=lambda v: abs(v - xm))             # the module of the cut nearest the middle of the floor
    meshes, lo, hi = {}, np.full(3, np.inf), np.full(3, -np.inf)
    for m, M, w, P, A in cand:
        if abs(w[0] - xs) < sx / 4.0:
            Q = P @ A[:3, :3].T + A[:3, 3]
            lo, hi = np.minimum(lo, Q.min(axis=0)), np.maximum(hi, Q.max(axis=0))
            for name in (m["name"], m["name"] + "_ht"):
                src = next((q for q in res["meshes"] if q["name"] == name), None)
                if src is not None:
                    meshes.setdefault(name, dict(src, instances=[]))["instances"].append(M)
    meshes = list(meshes.values())
    if not np.isfinite(lo).all():
        return dict(meshes=[], lines=[], box=None, title="no module on this cut")
    lines = []
    for ln in res["lines"]:
        if ln["name"] == "units":
            continue
        S = np.frombuffer(base64.b64decode(ln["pos"]), np.float32).reshape(-1, 2, 3)
        c = S.mean(axis=1)
        inside = np.all((c >= lo - 1.0) & (c <= hi + 1.0), axis=1)
        if inside.any():
            lines.append(dict(ln, pos=mp._b64(S[inside].reshape(-1, 3), np.float32)))
    full = k % 2 == 1
    title = f"module i = {k}, " + ("the full module in the middle of a unit" if full else "the two half modules on a unit boundary") + f", h {float(r.h):g}, h_t {float(sc.facet_thickening(r.to_dict())):g} mm along x"
    return dict(meshes=meshes, lines=lines, box=[float(v) for v in (*lo, *hi)], title=title, k=k)



# ---------------------------------------------------------------- answers
def _points():
    _, _, d = rep.stored()
    d = d.reset_index(drop=True)
    flag = lambda s: [int(v) for v in s]  # noqa: E731
    return dict(gwp=_sig(d.gwp, 4), cost=_sig(d.cost, 4), M_R=_sig(d.M_R, 4), w=_sig(np.minimum(d.w, W_CAP), 4), M_ratio=_sig(d.M_ratio, 4), w_ratio=_sig(np.nan_to_num(np.minimum(d.w_ratio, W_CAP), nan=W_CAP), 4), M_ok=flag(d.M_ok), w_ok=flag(d.w_ok), serv_ok=flag(d.serv_ok), sls_ok=flag(d.sls_ok), w_qp=_sig(np.minimum(d.w_qp, W_CAP), 4), equiv=flag(d.equiv), kg=_sig(d.module_kg, 4), t_eq=_sig(d.t_eq, 4), n_x=flag(d.n_x), n_y=flag(d.n_y), t_cast=_sig(d.t_cast, 4), t_cast_e=_sig(d.t_cast_e, 4), n_E=flag(d.n_E), gap=_sig(d.gap, 4), t_V=_sig(d.t_V, 4), LM_x=_sig(d.LM_x, 5), LM_y=_sig(d.LM_y, 5), LM_z=_sig(d.LM_z, 5), L_z=[float(v) for v in d.L_z], h=[float(v) for v in d.h], gamma=[float(v) for v in d.gamma], n_L=flag(d.n_L), A_f=[float(v) for v in d.A_f], e_x=_sig(d.e_x, 4), e_h=[float(v) for v in d.e_h], t_f=[round(float(v), 1) if np.isfinite(v) else None for v in d.t_f], s_F=[float(v) for v in d.s_F], s_W=[float(v) for v in d.s_W], L_x=[float(v) for v in d.L_x], L_y=[float(v) for v in d.L_y])


def _row(i):
    d = rep.stored()[2]
    if not 0 <= int(i) < len(d):
        raise IndexError(f"design {int(i)} is not stored: the designs changed since the page was loaded, {len(d)} are stored now; run the cell of the page again")
    return d.iloc[int(i)]


def _row_index(r):
    return int(np.flatnonzero(rep.stored()[2].index == r.name)[0])


def _curve(mk, width):
    i = _thin(len(mk["M"]))
    return dict(k=_sig(mk["kappa"][i] * 1e3), m=_sig(mk["M"][i] / width * 1e-3))


def _at(mk, m_load, width):
    """The curvature under the moment m_load [kN m/m] on the rising branch, None above the curve."""
    i = int(np.argmax(mk["M"]))
    asc = np.maximum.accumulate(mk["M"][:i + 1])
    m = m_load * 1e3 * width
    return None if m > asc[-1] else [float(np.interp(m, asc, mk["kappa"][:i + 1])) * 1e3, float(m_load)]


def _load_deflection(mk, width, g, L):
    """The imposed load [kN/m2] against the mid-span deflection [mm] up to the peak, on top of the own weight g [kN/m2]."""
    span2 = (L * 1e-3)**2
    top = 8.0 * mk["M_R"] / width * 1e-3 / span2 - g
    if top <= 0.0:
        return dict(w=[], q=[])
    q = np.linspace(0.0, 0.999 * top, 40)
    return dict(w=_sig([ss.beam_deflection(mk, (x + g) * span2 / 8.0 * 1e3 * width, L) for x in q]), q=_sig(q))


def _roving_colours(sec, s_f, s_w, s_e, n_e, n_l=1):
    """Colour of each roving of a section by its spacing, and the legend [colour, grid, spacing, own, layers]: bottom flange s_F and webs and
    top flanges s_W with the n_l full layers; the n_e extra layers of the strip lie on the grid of the bottom flange, s_F, and count with it."""
    col = [spacing_colour(s_e) if e else spacing_colour(s_f) if f else spacing_colour(s_w) for f, e in zip(sec.is_flange, sec.is_strip)]
    legend = [[spacing_colour(s_f), "F", s_f, False, n_l + n_e], [spacing_colour(s_w), "W", s_w, False, n_l]]
    return col, legend


def _recentre(sec):
    """The cut of the half modules drawn about their own centre: the module sits on the corner of the unit, x = +-S_x, so the two halves
    of the period window swap; per width the section is the same."""
    import copy
    from shapely import affinity
    from shapely.geometry import box
    from shapely.ops import unary_union
    s_x = sec.width / 2.0
    left, right = sec.shape.intersection(box(-s_x - 1.0, -1e6, 0.0, 1e6)), sec.shape.intersection(box(0.0, -1e6, s_x + 1.0, 1e6))
    c = copy.copy(sec)
    c.shape = unary_union([affinity.translate(left, s_x), affinity.translate(right, -s_x)]).buffer(0.01).buffer(-0.01)
    c.x_r = np.where(np.asarray(sec.x_r) < 0.0, np.asarray(sec.x_r) + s_x, np.asarray(sec.x_r) - s_x)
    ht = getattr(sec, "ht_shape", None)
    if ht is not None and not ht.is_empty:                 # the bands of h_t move with their halves
        c.ht_shape = unary_union([affinity.translate(ht.intersection(box(-s_x - 1.0, -1e6, 0.0, 1e6)), s_x), affinity.translate(ht.intersection(box(0.0, -1e6, s_x + 1.0, 1e6)), -s_x)])
    if hasattr(sec, "solid"):
        c.solid = np.zeros_like(np.asarray(sec.solid))     # the quarters of the unit solids are one module: its layers run through
    return c


def row_section(body):
    """The mid-span cut of the module clicked: y its middle along the span in the coordinates of the scene; the full module (middle of the unit)
    or the half modules on the unit boundary, each with its own s_F."""
    r = _row(body["i"])
    n = int(r.n_y)
    y = float(body["y"])
    ly = float(r.L_y)
    u = ly / n
    y_g = y + ly / 2.0 if body.get("centred", True) else y          # the scene has the floor centred at y = 0
    j = int(min(n - 1, max(0, y_g // u)))
    full = abs(y_g - (j + 0.5) * u) < u / 4.0
    s_m, M_m, n_m = rep._mods_of(r.to_dict())
    k = 2 * j + 1 if full else 2 * int(round(y_g / u))      # the module, slab_capacity.module_positions
    sec, _ = sc.module_section(r.to_dict(), full, n_m[k])      # its own layers on its own thickening
    sec = sc.with_spacing(sec, r, s_m[k], s_e=s_m[k])
    if not full:
        sec = _recentre(sec)
    t_f, t_s = sc.flange_thickness(sec)
    y_cut = k * u / 2.0
    need, own = sc.module_needs(n, ly, float(r.g_self))[k][1], sc.m_own(float(r.g_self), ly)     # the largest m_Ed over the stretch of the module
    lines = _section_payload(sec, s_m[k], float(r.s_W), s_m[k], int(n_m[k]))["lines"]     # before the rovings are filtered below
    keep = sec.a_r > 0.0                                   # the extra layers this module leaves out are not drawn
    sec.x_r, sec.z_r, sec.is_flange, sec.is_strip = np.asarray(sec.x_r)[keep], np.asarray(sec.z_r)[keep], sec.is_flange[keep], sec.is_strip[keep]
    col, legend = _roving_colours(sec, s_m[k], float(r.s_W), s_m[k], int(n_m[k]), int(round(r.n_L)))
    loops = [list(map(list, np.round(np.asarray(q.exterior.coords), 1))) for q in getattr(sec.shape, "geoms", [sec.shape])]
    M = M_m[k] - own                                     # own weight included
    name = f"module i = {k}" + ("" if full or 0 < k < 2 * n else ", half at the support")
    return dict(j=j, full=full, y_cut=y_cut, width=float(sec.width), h=float(r.h), t_V=float(sc.t_v_cast(dict(r))), h_t=float(sc.facet_thickening(dict(r))), t_f=float(t_f), t_s=float(t_s), loops=loops, ht=_ht_loops(sec), lines=lines, x_r=_sig(sec.x_r), z_r=_sig(sec.z_r), col=col, legend=legend,
                title=f"{name}, {1 + int(n_m[k])} layer{'s' if n_m[k] else ''}: M_R {M:.1f} {'≥' if M >= need - 1e-9 else '<'} m_Ed {need:.1f}")


def _layer_lines(x, z, src, layer):
    """The textile layers of a cut as lines: per module solid and per layer the minimum spanning tree of its rovings, without the edges longer
    than four times the median distance to the nearest roving, so that a layer is one line through its rovings. Returns the pairs of indices."""
    from scipy.sparse.csgraph import minimum_spanning_tree
    pairs = []
    for key in sorted(set(zip(src.tolist(), layer.tolist()))):
        idx = np.flatnonzero((src == key[0]) & (layer == key[1]))
        if len(idx) < 2:
            continue
        P = np.c_[x[idx], z[idx]]
        D = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
        near = np.sort(D + np.diag(np.full(len(idx), np.inf)), axis=1)[:, 0]
        T = minimum_spanning_tree(D).tocoo()
        top = 4.0 * float(np.median(near))
        pairs += [(int(idx[a]), int(idx[b])) for a, b, w in zip(T.row, T.col, T.data) if w <= top]
    return pairs


def _ht_loops(sec):
    """The concrete that h_t adds to the facets of the cut, as loops for the drawing; its own colour on the page (user, 2026-11-10)."""
    ht = getattr(sec, "ht_shape", None)
    if ht is None or ht.is_empty:
        return []
    return [list(map(list, np.round(np.asarray(q.exterior.coords), 1))) for q in getattr(ht, "geoms", [ht]) if getattr(q, "area", 0.0) > 1.0]


def _section_payload(sec, s_f, s_w, s_e, n_e, n_l=1):
    """A cut for the page: the concrete loops, the rovings coloured by their spacing and the lines of the textile layers through them."""
    from types import SimpleNamespace
    keep = np.asarray(sec.a_r) > 0.0                       # the extra layers this module leaves out are not drawn
    x, z = np.asarray(sec.x_r, float)[keep], np.asarray(sec.z_r, float)[keep]
    fl, st = np.asarray(sec.is_flange)[keep], np.asarray(sec.is_strip)[keep]
    src = np.asarray(getattr(sec, "solid", np.zeros(len(sec.x_r), int)))[keep]
    col, legend = _roving_colours(SimpleNamespace(is_flange=fl, is_strip=st), s_f, s_w, s_e, n_e, n_l)
    lines = {}
    for a, b in _layer_lines(x, z, src, np.asarray(sec.strip_layer)[keep]):
        c = col[a] if col[a] == col[b] else spacing_colour(s_w)
        lines.setdefault(c, []).extend([round(float(x[a]), 1), round(float(z[a]), 1), round(float(x[b]), 1), round(float(z[b]), 1)])
    loops = [list(map(list, np.round(np.asarray(q.exterior.coords), 1))) for q in getattr(sec.shape, "geoms", [sec.shape])]
    holes = [list(map(list, np.round(np.asarray(h.coords), 1))) for q in getattr(sec.shape, "geoms", [sec.shape]) for h in q.interiors]
    return dict(width=float(sec.width), loops=loops, holes=holes, ht=_ht_loops(sec), x_r=_sig(x), z_r=_sig(z), col=col, legend=legend, lines=[dict(color=c, xz=v) for c, v in lines.items()])


def _plan_type(pos, idx):
    """Top view of one type of module from its mesh: the outline, the union of its faces projected on the plane, and the fold lines, the
    outlines of its planar facets, each facet the union of the faces on one plane."""
    import base64
    from shapely import union_all
    from shapely.geometry import Polygon
    P = np.frombuffer(base64.b64decode(pos), np.float32).reshape(-1, 3).astype(float)
    I = np.frombuffer(base64.b64decode(idx), np.uint32).reshape(-1, 3)
    T = P[I]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    a = np.linalg.norm(n, axis=1)
    ok = a > 1.0                                           # faces of more than 0.5 mm2
    n[ok] /= a[ok, None]
    n *= np.where(n[:, 2] < 0.0, -1.0, 1.0)[:, None]      # either orientation, the mesh does not keep one
    seen = ok & (n[:, 2] > 0.05)                           # faces seen from above
    key = np.c_[np.round(n * 50.0), np.round(np.einsum("ij,ij->i", n, T[:, 0]))]
    tri = lambda m: [Polygon(t) for t in T[m][:, :, :2]]  # noqa: E731
    outline = union_all(tri(seen)).buffer(0.3).buffer(-0.3).simplify(0.3)
    edges = []
    for k in np.unique(key[seen], axis=0):
        f = union_all(tri(seen & np.all(key == k, axis=1))).buffer(0.2).buffer(-0.2).simplify(0.3)
        for g in getattr(f, "geoms", [f]):
            if g.area < 1.0:
                continue
            for ring in [g.exterior, *g.interiors]:
                c = np.round(np.asarray(ring.coords), 1)
                edges += np.c_[c[:-1], c[1:]].ravel().tolist()
    loops = [np.round(np.asarray(g.exterior.coords), 1).ravel().tolist() for g in getattr(outline, "geoms", [outline]) if g.area > 1.0]
    loops += [np.round(np.asarray(h.coords), 1).ravel().tolist() for g in getattr(outline, "geoms", [outline]) for h in g.interiors]
    return loops, edges


_PLANS = {}


def _plan(key, scene):
    """The top view of every type of module and its placements, kept per geometry."""
    if key in _PLANS:
        return _PLANS[key]
    types = []
    for m in scene["meshes"]:
        if m["name"].endswith("_ht"):                   # the extrusion h_t lies inside the outline of its module
            continue
        loops, edges = _plan_type(m["pos"], m["idx"])
        inst = []
        for M in (m.get("instances") or [list(np.eye(4).ravel())]):
            T = np.asarray(M, float).reshape(4, 4).T          # column-major, as THREE.Matrix4.fromArray
            inst.append([round(float(v), 6) for v in (T[0, 0], T[0, 1], T[1, 0], T[1, 1], T[0, 3], T[1, 3])])
        types.append(dict(name=m["name"], color=m["color"], loops=loops, edges=edges, inst=inst))
    _PLANS[key] = types
    return types


def cuts(body):
    """The selected waterbomb for the cuts tab: top view of the assembly, the mid-span cut of every module i = 0 ... 2n along the span with its
    reinforcement (s_F and extra layers of that module), M_R and the largest m_Ed over the stretch of each module."""
    r = _row(body["i"])
    x = r.to_dict()
    n, ly = int(r.n_y), float(r.L_y)
    s_m, M_m, n_m = rep._mods_of(x)
    solids = ss.solids_of(x, int(r.n_L))
    base = {}
    own, me = sc.m_own(float(r.g_self), ly), sc.m_required(ly)
    out = []
    needs = sc.module_needs(n, ly, float(r.g_self))     # the largest m_Ed over the stretch of each module, the ULS of the search
    for k, (y, full, _) in enumerate(sc.module_positions(n, ly)):
        if (full, n_m[k]) not in base:                  # the cut of a module with its own layers on its own thickening
            base[(full, n_m[k])] = sc.module_section(x, full, n_m[k], solids)[0]
        sec = sc.with_spacing(base[(full, n_m[k])], x, s_m[k], s_e=s_m[k])
        if not full:
            sec = _recentre(sec)
        t_f, t_s = sc.flange_thickness(sec)
        out.append(dict(k=k, y=y, full=bool(full), t_V=float(sc.t_v_cast(dict(r))), h_t=float(sc.facet_thickening(dict(r))), s_F=s_m[k], n_E=int(n_m[k]), e_h=sc.e_h_of(x, n_m[k]), t_f=float(t_f), t_s=float(t_s), M_R=M_m[k] - own, need=needs[k][1],
                        y0=max(0.0, y - ly / (4.0 * n)), y1=min(ly, y + ly / (4.0 * n)), **_section_payload(sec, s_m[k], float(r.s_W), s_m[k], int(n_m[k]), int(round(r.n_L)))))
    scene = wb_scene(r)
    key = tuple(float(r[k]) for k in SCENE_KEYS)
    plan = _plan(key, scene)
    b = scene["box"]
    rc0 = rep.stored()[0]
    return dict(i=int(body["i"]), m_over=sc.M_OVER, m_own=own, M_RC=float(rc0["M_R"] - sc.m_own(rc0["g_self"], sc.L)), L_RC=float(sc.L), cuts=out, plan=plan, box=b, n_x=int(r.n_x), n_y=n, L_x=float(r.L_x), L_y=ly, m_Ed=me, h=float(r.h), depth=float(r.L_z + 2.0 * r.h),
                s_W=float(r.s_W), title=f"{int(r.n_x)} x {n} units, L_z {r.L_z:.0f}, h {r.h:.0f}, e_x {r.e_x:.0f}, h_e {r.e_h:.0f} mm, {2 * n + 1} cuts i = 0 ... {2 * n} along the span")


def _info(r):
    """The information window of one design: rules, module, against RC, curves."""
    sec, mk = rep.curves(r)
    if int(r.n_y) % 2 == 0:                              # the module at mid-span sits on a unit corner: drawn about its own centre
        sec = _recentre(sec)
    t_f, t_s = sc.flange_thickness(sec)
    mark = lambda ok: rep.GOOD if ok else rep.BAD  # noqa: E731
    rc0 = rep.stored()[0]
    rr = rc0["lca"]["central"]
    rules = rep.table(["Rule", "Value", "Limit", ""], [
        ["<b>m_Ed ≤ M_R ≤ (1 + m_over) m_Ed</b>", f"{r.M_R:.1f}", f"{r.M_req:.1f} to {(1.0 + sc.M_OVER) * r.M_req:.1f} kN m/m", mark(r.M_ok)],
        ["<b>Carries g + q, every module below its M-k peak</b>", rep.w_text(r.w), "w finite", mark(bool(r.serv_ok))],
        ["SLS deflection under g + g<sub>2</sub> + ψ<sub>2</sub> q<sub>k</sub>, marked, not required", rep.w_text(r.w_qp), f"L/{rep.W_LIMIT:.0f} = {r.L_y / rep.W_LIMIT:.0f} mm", mark(bool(r.sls_ok))],
        *([[f"Strip 2 e_x, h + e_h holds {sc.strip_layers(r.n_E):.0f} layers", f"{r.h:.0f} + {r.e_h:.0f}", f"t_cast = {r.t_cast_e:.1f} mm", mark(r.h + r.e_h >= r.t_cast_e)]] if r.n_E else []),
        ["Depth L_z", f"{r.L_z:.0f}", f"{sc.LZ_MIN:.0f} to {sc.LZ_MAX:.0f} mm", mark(sc.LZ_MIN - 1e-9 <= r.L_z <= sc.LZ_MAX + 1e-9)],
        ["Plate thickness h", f"{r.h:.0f}", f"least of {sc.H_MIN:.0f} to {sc.H_MAX:.0f} mm", mark(sc.H_MIN - 1e-9 <= r.h <= sc.H_MAX + 1e-9)],
        ["Strip thickening e_h", f"{r.e_h:.0f}", f"{sc.E_H_MIN:.0f} to {sc.E_H_MAX:.0f} mm", mark(sc.E_H_MIN - 1e-9 <= r.e_h <= sc.E_H_MAX + 1e-9)],
        ["Bottom flange half width e_x", f"{r.e_x:.0f}", f"{sc.EX_MIN:.0f} to {sc.EX_MAX:.0f} mm", mark(sc.EX_MIN - sc.EX_TOL <= r.e_x <= sc.EX_MAX + sc.EX_TOL)],
        ["Module weight", f"{r.module_kg:.0f}", f"{sc.MODULE_KG_MAX:.0f} kg", mark(r.module_kg <= sc.MODULE_KG_MAX)],
        ["Assembly, units", f"{r.n_x:.0f} x {r.n_y:.0f}", f"n_x ≤ {sc.MAX_UNITS[0]}, n_y ≤ {sc.MAX_UNITS[1]}, at least {sc.MIN_UNITS}", mark(sc.MIN_UNITS <= r.n_x <= sc.MAX_UNITS[0] and sc.MIN_UNITS <= r.n_y <= sc.MAX_UNITS[1])],
        [f"Thinnest facet t_V, holds {r.n_L:.0f} layer{'s' if r.n_L > 1 else ''}", f"{r.t_V:.1f}", f"t_cast = {r.t_cast:.1f} mm", mark(r.t_V >= r.t_cast)],
        ["Module, TMSEB", f"{r.LM_x:.0f} x {r.LM_y:.0f} x {r.LM_z:.0f}", " x ".join(f"{v:.0f}" for v in sc.LM_MAX) + " mm", mark(r.LM_x <= sc.LM_MAX[0] and r.LM_y <= sc.LM_MAX[1] and r.LM_z <= sc.LM_MAX[2])]])
    first = mk["first"]
    module = rep.table(["Parameter", "Value"], [
        ["Assembly L_x x L_y", f"{r.L_x:.0f} x {r.L_y:.0f} mm"], ["L_z, h, h_e", f"{r.L_z:.0f}, {r.h:.0f}, {r.e_h:.0f} mm"], ["Plate and top flange h, strip h + e_h", f"{r.h:.0f}, {t_s:.0f} mm"], ["Full layers, extra in the strip", f"{r.n_L:.0f}, {r.n_E:.0f}" + (f" over 2e_x = {2.0 * r.e_x:.0f} mm" if r.n_E else "")], ["a, b, c", f"{r.a:.0f}, {r.b:.0f}, {r.c:.0f} mm"], ["γ", f"{r.gamma:.2f} rad"], ["e_x, e_y", f"{r.e_x:.0f}, {r.e_y:.0f} mm"],
        ["Units, pieces", f"{r.n_x:.0f} x {r.n_y:.0f}, {r.pieces:.0f}"], ["Spacing 2S_x, 2S_y", f"{r.width:.0f}, {r.L_y / r.n_y:.0f} mm"], ["Square grids", f"s_F {r.s_F:g} mm in the bottom flange at mid-span (rows: {', '.join(f'{v:g}' for v in rep._rows_of(r)[0])}), s_W {r.s_W:g} mm in the webs and top flanges" + (", the extra layers on the s_F of their module" if r.n_E else "") + f", warp {3200 * r.A_f:.0f} tex ({1.85 * r.A_f:.2f} mm²), weft 800 tex"],
        ["t_eq, own weight", f"{r.t_eq:.1f} mm, {r.g_self:.2f} kN/m²"], ["Bolts", f"{r.bolts_m2:.2f} per m²"], ["First failure", f"{first[0]} failed at {first[2] / sec.width * 1e-3:.1f} kN m/m" if first else "none"]])
    vs = rep.table(["Against RC", "RC", "WB", ""], [
        ["M_R, own weight included [kN m/m]", f"{rc0['M_net']:.1f}", f"{r.M_R:.1f}", ""], ["m_Ed [kN m/m]", f"{rc0['m_Ed']:.1f}", f"{r.M_req:.1f}", f"{r.M_ratio:.2f}"], ["w [mm]", rep.w_text(rc0["w"]), rep.w_text(r.w), f"{r.w_ratio:.2f}"],
        ["L / w", f"{sc.L / rc0['w']:.0f}", f"{r.L_y / r.w:.0f}" if np.isfinite(r.w) and r.w > 0 else "-", ""],
        ["kg CO2-eq per m² of slab", f"{rr['gwp']:.0f}", f"{r.gwp:.0f}", rep.pct(r.gwp, rr["gwp"])], ["EUR per m² of slab", f"{rr['cost']:.0f}", f"{r.cost:.0f}", rep.pct(r.cost, rr["cost"])],
        ["Depth [mm]", f"{rc0['h']:.0f}", f"{r.L_z + 2.0 * r.h:.0f}", ""], ["Plate and top flange h [mm]", f"{rc0['h']:.0f}", f"{r.h:.0f}", ""], ["Mass [kg/m²]", f"{rc0['mass_kg_m2']:.0f}", f"{r.t_eq * 2.4:.0f}", rep.pct(r.t_eq * 2.4, rc0["mass_kg_m2"])]])
    loops = [list(map(list, np.round(np.asarray(q.exterior.coords), 1))) for q in getattr(sec.shape, "geoms", [sec.shape])]
    s_mid, _, n_mid = rep._mods_of(r.to_dict())
    s_mid, n_mid = float(s_mid[int(r.n_y)]), int(n_mid[int(r.n_y)])        # the module at mid-span, whose curve this is
    payload = _section_payload(sec, s_mid, float(r.s_W), s_mid, n_mid, int(round(r.n_L)))
    col, legend = payload["col"], payload["legend"]
    return dict(lines=payload["lines"], ht=payload["ht"], x_r=payload["x_r"], z_r=payload["z_r"], t_V=float(sc.t_v_cast(dict(r))), h_t=float(sc.facet_thickening(dict(r))), t_f=float(t_f), t_s=float(t_s), col=col, legend=legend, m_Ed=float(sc.m_ed(r.g_self, r.L_y)), M_req=float(r.M_req), width=float(sec.width), h=float(r.h), L_z=float(r.L_z), depth=float(r.L_z + 2.0 * r.h), unit=[float(r.L_x / r.n_x), float(r.L_y / r.n_y)], rules=rules, module=module, vs=vs, M_R=float(r.M_mid) if np.isfinite(r.get('M_mid', np.nan)) else float(mk['M_R'] / sec.width * 1e-3), w=_fin(r.w), mk=_curve(mk, sec.width), at=_at(mk, r.m_load, sec.width), ld=_load_deflection(mk, sec.width, r.g_self, r.L_y), loops=loops,
                first=[first[1] * 1e3, first[2] / sec.width * 1e-3, f"{first[0]} failed"] if first else None, title=f"L_z {r.L_z:.0f}, h {r.h:.0f}, n_L {r.n_L:.0f}" + (f" + {r.n_E:.0f} in e_x, h_e {r.e_h:.0f}" if r.n_E else "") + f", s_F {r.s_F:g}, s_W {r.s_W:g}" + f", {r.L_x:.0f} x {r.L_y:.0f}" + f", γ {r.gamma:.2f}, {r.n_x:.0f} x {r.n_y:.0f} units, a {r.a:.0f}, b {r.b:.0f}, e_x {r.e_x:.0f} mm")


def design(body):
    """A design by its row i, or by its inputs; a combination that is not stored names the reason."""
    if "i" in body:
        r = _row(body["i"])
    else:
        fill = dict(A_f=1.0, s_F=sc.S_GRID, e_h=0.0, L_x=sc.LX, L_y=sc.L, e_y=max(20.0, 2.0 * float(body["v"].get("h", sc.H_MIN))))
        fill["s_W"] = body["v"].get("s_F", sc.S_GRID)
        v = {k: float(body["v"].get(k, fill.get(k))) for k in rep.KEYS}
        r = rep._lookup(v)
        if r is None:
            return dict(missing=f"Not evaluated, {rep.why_not(v)}.")
    return dict(i=_row_index(r), v={k: float(r[k]) for k in rep.KEYS}, scene=wb_scene(r), info=_info(r))


def _rc_answer(c):
    h, phi, s = c["h"], c["phi"], c["s"]
    mk = c["mk"]
    return dict(m_Ed=float(sc.m_ed(c["g_self"])), html=rep.rc_html(c), scene=rc_scene(c), title=f"{c['L_x']:.0f} x {c['L_y']:.0f} x {h:.0f} mm, Ø{phi:.0f}/{s:.0f}, {c['steel_kg_m2']:.1f} kg/m² steel", M_R=c["M_R"], w=_fin(c["w"]), q=c["q"], sec=dict(h=h, d=c["d"], phi=phi, s=s),
                mk=_curve(mk, slab_rc_mk.WIDTH), at=_at(mk, c["m_load"], slab_rc_mk.WIDTH), ld=_load_deflection(mk, slab_rc_mk.WIDTH, c["g_self"], c["L_y"]))


def rc_case(body):
    return _rc_answer(rep.stored()[0])


def _merged(values):
    return dict(sc.INPUTS, **{k: v for k, v in values.items()})


def _preview(i):
    """The RC slab and the design moment of a floor that has no search yet, at its span and load, without changing the state:
    the floor of sc and the stored case are swapped for the time of the call (no waterbomb, it has no designs there)."""
    keep, stored, selected = (sc.L, sc.LX, sc.Q, sc.INPUTS), rep.stored, rep._selected
    slab_rc_mk.configure(i)
    try:
        c = slab_rc_mk.case(i)
        sc.INPUTS = dict(i)
        sc.set_floor(i)
        rep.stored, rep._selected = (lambda: (c, None, None)), (lambda i=None: None)
        return dict(_rc_answer(c), act=dict(html=rep.actions_html(), span=rep.span()))
    finally:
        sc.L, sc.LX, sc.Q, sc.INPUTS = keep
        rep.stored, rep._selected = stored, selected
        slab_rc_mk.configure(sc.INPUTS)


def compare(body):
    return dict(html=rep.comparison_html(body.get("i")) + rep.material_html(body.get("i")), bars=rep.bars(body.get("i")), span=rep.span(body.get("i")))


def span_of(body):
    return rep.span(body.get("i"))


def spans(body):
    """The M_R of every module of each design asked for, own weight included, for the moment diagram of the Pareto designs."""
    out = []
    for i in body.get("ids", [])[:80]:
        w = rep.span(int(i))["wb"]
        if w:
            out.append(dict(i=int(i), mods=[dict(y0=m["y0"], y1=m["y1"], M_R=m["M_R"]) for m in w["mods"]]))
    return out


def actions(body):
    return dict(html=rep.actions_html(body.get("i")), span=rep.span(body.get("i")))


FORM_RULES = (("t_min", "Least t_cast, without layers [mm]"), ("cover", "Cover of the layers to the top face [mm]"), ("cover_b", "Clear distance of the lowest layer to the underside c_b [mm]"), ("layer_gap", "Clear distance between two textile layers s_l [mm]"), ("t_grid", "Height of one textile grid [mm]"), ("module_kg", "Heaviest module [kg]"), ("min_units", "Least units n_x and n_y"),
              ("m_over", "Waterbomb M_R at most this share above m_Ed"))
FORM_WB = (("wb_E_c", "E_c, LC3 [MPa]"), ("wb_f_c", "f_c, LC3 [MPa]"), ("wb_f_t", "f_t, LC3 [MPa]"), ("wb_G_F", "G_F, LC3 [N/mm]"), ("wb_s", "crack band s [mm]"),
           ("wb_eps_cu", "ε_cu, LC3 [‰]"), ("wb_E_r", "E_r, rovings [MPa]"), ("wb_f_ru", "f_ru, rovings [MPa]"), ("wb_A_warp", "warp roving area for A_f = 1 [mm²]"))
FORM_MOULD = (("lm_x", "L^M_x,max"), ("lm_y", "L^M_y,max"), ("lm_z", "L^M_z,max"), ("L_z_min", "L_z from"), ("L_z_max", "to"), ("h_min", "h from"), ("h_max", "to"), ("e_h_min", "h_e from"), ("e_h_max", "to"), ("e_x_min", "e_x from"), ("e_x_max", "to"), ("nx_max", "n_x ≤"), ("ny_max", "n_y ≤"))
FORM_LOAD = (("L_y", "Span L_y [mm]"), ("L_x", "Width L_x [mm]"), ("use", "Use"), ("q", "q = g_2 + q_k [kN/m²]"))
FORM_RC = (("L_y", "Span L_y [mm]"), ("L_x", "Width L_x [mm]"), ("rc_mode", "RC slab"), ("rc_h", "Thickness h [mm]"), ("rc_phi", "Bar Ø [mm]"), ("rc_s", "Bar spacing s [mm]"), ("rc_cover", "Cover [mm]"), ("f_ck", "f_ck [MPa]"), ("f_yk", "f_yk [MPa]"))
CHOICES = dict(rc_phi=(6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 20.0, 25.0), f_ck=(20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0), f_yk=(400.0, 500.0, 550.0, 600.0))
FORM_GWP = (("rc_concrete_C30_37", "C30/37, per m³"), ("lc3_concrete", "LC3 concrete, per m³"), ("rebar_B500", "Rebar B500, per kg"), ("carbon_fibre", "Carbon fibre, per kg"), ("epoxy_resin", "Epoxy resin, per kg"), ("fasteners_steel", "Bolts, steel, per kg"), ("rubber_inlay", "Rubber inlay, per kg"))
FORM_PRICE = (("rc_concrete_C30_37", "C30/37, per m³"), ("rebar_B500", "Rebar B500, per kg"), ("lc3_concrete", "LC3 concrete, per m³"), ("carbon_textile_impregnated", "Textile, per m² of layer"), ("fasteners_steel", "Bolts, steel, per kg"), ("rubber_inlay", "Rubber inlay, per kg"))


def _form():
    m = rep.lca.MODEL
    tri = lambda g, names: [dict(label=t, keys=[f"{g}.{k}.{v}" for v in rep.lca.LEVELS], values=[float(m[g][k][v]) for v in rep.lca.LEVELS]) for k, t in names]  # noqa: E731
    one = lambda names: [dict(key=k, label=t, value=float(sc.INPUTS[k])) for k, t in names]  # noqa: E731
    texts = dict(use={k: f"{k}, {g:g} + {q:g}" for k, (g, q) in slab_inputs.USES.items()}, rc_mode=slab_inputs.RC_MODES)
    one = lambda names: [dict(key=k, label=t, value=sc.INPUTS[k], options=[dict(v=v, t=x) for v, x in texts[k].items()], text=True) if k in texts  # noqa: E731
                         else dict(key=k, label=t, value=float(sc.INPUTS[k])) for k, t in names]
    rc = [dict(q, options=sorted({*CHOICES[q["key"]], q["value"]})) if q["key"] in CHOICES else q for q in one(FORM_RC)]
    return dict(rules=one(FORM_RULES), wb=one(FORM_WB), load=one(FORM_LOAD), rc=rc, uses={k: g + q for k, (g, q) in slab_inputs.USES.items()}, mould=one(FORM_MOULD), L=[float(sc.LX), float(sc.L)], gwp=[dict(q, keys=q["keys"][1:2], values=q["values"][1:2]) for q in tri("gwp", FORM_GWP)], price=[dict(q, keys=q["keys"][1:2], values=q["values"][1:2]) for q in tri("price", FORM_PRICE)])


def _open(path):
    """The archive the page reads, kept for the next kernel."""
    sc.ACTIVE[0] = path
    runs.save_active(_active())


def _active():
    """The id of the run whose designs the page shows."""
    a = sc.ACTIVE[0]
    return os.path.basename(os.path.dirname(a)) if a else runs.STORED + sc.floor_suffix()


def _best_text(b):
    return None if b is None else dict(gwp=float(b["gwp"]), text=f"{b['n_x']:.0f} x {b['n_y']:.0f}, L_z {b['L_z']:g}, h {b['h']:g}, e_x {b['e_x']:g}, h_t {float(b.get('h_t') or 0.0):g}")


def init():
    r, F, _ = rep.stored()
    idx = lambda w: None if w is None else _row_index(rep._lookup({k: float(w[k]) for k in rep.KEYS}))  # noqa: E731
    act = _active()
    if not act.startswith(runs.STORED):
        runs.remember_best(act, _best_text(F["best"]))
    return dict(stale=rep.stale(), grids=sc.grids_text(sc.unit_counts()), key=sc.floor_suffix() + "|" + act, active=act, runs=runs.listing(), keys=list(rep.KEYS), points=_points(), best=dict(decision=idx(F["best"]), start=idx(F["start"])), counts={k: F[k] for k in ("n_make", "n_make_w", "n_make_M", "n_equivalent")},
                t_cast=rep.t_cast_table(), search=rep.search_inputs(), funnel=rep.funnel(), inputs=rep.coefficients(), form=_form(),
                limits=dict(t_min=sc.T_MIN, cover=sc.COVER, x=sc.LM_MAX[0], y=sc.LM_MAX[1], z=sc.LM_MAX[2], h=sc.H_MAX, e_h=sc.E_H_MAX, h_min=sc.H_MIN, e_h_min=sc.E_H_MIN, lz_min=sc.LZ_MIN, lz_max=sc.LZ_MAX, ex_min=sc.EX_MIN - sc.EX_TOL, ex_max=sc.EX_MAX + sc.EX_TOL, Lx=sc.LX, Ly=sc.L, tol=0.0, toly=0.0, m_over=sc.M_OVER, kg=sc.MODULE_KG_MAX, units=sc.MIN_UNITS, nx_max=sc.MAX_UNITS[0], ny_max=sc.MAX_UNITS[1]),
                compare_default=[r for r in __import__('slab_compare').DEFAULT if os.path.exists(runs.family(r))], rc_point=dict(gwp=r["lca"]["central"]["gwp"], cost=r["lca"]["central"]["cost"], M_R=r["M_net"], w=min(r["w"], W_CAP), M_ratio=1.0, w_ratio=1.0, t_eq=r["h"]))


def apply_inputs(body):
    """At once when the floor has a search: the newest run of that floor, or the stored one. Otherwise the slab is shown and the search is offered."""
    i = _merged(body)
    if any(float(i[k]) != float(sc.INPUTS[k]) for k in slab_inputs.FLOOR):
        rid = runs.latest_for(i)
        if rid is None and not os.path.exists(sc.family_path(i)):
            info = rep.search_info()
            est = rep._hms(info["seconds"] if info else 90)
            names = ", ".join(f"{k} = {float(i[k]):g}" for k in slab_inputs.FLOOR if float(i[k]) != float(sc.INPUTS[k]))
            return dict(need_search=True, values=body, est=est, text=f"{names}: no stored search.", preview=_preview(i))
        _open(None if rid is None or rid.startswith(runs.STORED) else runs.family(rid))
    rep.apply_inputs(body)
    return init()


def reset_inputs(body):
    _open(None)
    rep.reset_inputs()
    return init()


def _values(body):
    """The inputs of a new run: those of the page with what the page sent, coefficients merged."""
    v = dict(body.get("values") or {})
    i = _merged(v)
    i["lca"] = {**(sc.INPUTS.get("lca") or {}), **(v.get("lca") or {})}
    return i


def start_search(body):
    """▶ Run optimisation: a new run with every input of the page, into the queue (slab_runs); the page opens it when it is done."""
    run = runs.create(_values(body), body.get("method", "guided"), "queued")
    return dict(run=run["id"], runs=runs.listing(), active=_active())


def save_run(body):
    """The inputs of the page into the list, to run later."""
    run = runs.create(_values(body), body.get("method", "guided"), "saved")
    return dict(run=run["id"], runs=runs.listing(), active=_active())


def status(body):
    return dict(runs=runs.listing(), active=_active())


def run_again(body):
    """Run it again, with the method chosen in its row when one is given."""
    if body.get("method"):
        runs.set_method(body["id"], body["method"])
    runs.queue(body["id"])
    return status(body)


def set_method_run(body):
    """The method chosen in the row of a run, kept at once: the row then shows that the run is still to be run with it."""
    runs.set_method(body["id"], body["method"])
    return status(body)


def run_all(body):
    """▶ run all: every run sent, in the order of the list, into the queue, with one method for all when one is given."""
    for rid in body.get("ids") or []:
        if rid.startswith(runs.STORED):
            continue
        if body.get("method"):
            runs.set_method(rid, body["method"])
        runs.queue(rid)
    return status(body)


def stop_all(body):
    """Stops the queue first, so that no queued run starts while the running one stops, then the running run."""
    rs = runs.listing()
    for state in ("queued", "running"):
        for r in rs:
            if r["state"] == state:
                runs.stop(r["id"])
    return status(body)


def reveal_run(body):
    """Shows the folder of a run in the Finder (the page and the kernel run on this machine)."""
    import subprocess
    path = runs.where(body["id"])
    if not os.path.exists(path):
        raise ValueError(f"{path} does not exist")
    if sys.platform == "darwin":
        subprocess.run(["open", "-R", path], check=False)
    elif sys.platform.startswith("win"):
        subprocess.run(["explorer", "/select,", path], check=False)
    else:
        subprocess.run(["xdg-open", os.path.dirname(path)], check=False)
    return dict(path=path)


def rename_run(body):
    runs.rename(body["id"], body.get("name", ""))
    return status(body)


def stop_run(body):
    runs.stop(body["id"])
    return status(body)


def delete_run(body):
    """Removes a run; when it was open, the stored search of the floor is shown, or the defaults when there is none."""
    rid = body["id"]
    was = _active() == rid
    runs.delete(rid)
    if not was:
        return status(body)
    _open(None)
    if not os.path.exists(sc.family_path()):
        rep.reset_inputs()
    return dict(status(body), init=init())


def open_run(body):
    """The inputs and the designs of a run in every tab."""
    rid = body["id"]
    run = runs.get(rid)
    if run is None or not os.path.exists(runs.family(rid)):
        raise ValueError(f"run {rid} has no designs yet")
    if rid.startswith(runs.STORED):
        _open(None)
        rep.apply_inputs({k: run["values"][k] for k in slab_inputs.FLOOR})
    else:
        _open(runs.family(rid))
        rep.set_inputs(run["values"])
    return init()


def _run_values(run):
    """Every input of a run, grouped as the forms of the tabs, the ones that differ from the defaults marked with their default."""
    v, lca, model = run["values"], run["values"].get("lca") or {}, slab_lca.load_model()
    fmt = lambda x: x if isinstance(x, str) else f"{float(x):g}"

    chg = []

    def row(label, w, d):
        if w is not None and d is not None and fmt(w) != fmt(d):
            chg.append(f"<span title='default {fmt(d)}'>{label} <b>{fmt(w)}</b></span>")
        if w is None:
            return f"<tr><td>{label}</td><td class='note'>not recorded</td></tr>"
        if d is not None and fmt(w) != fmt(d):
            return f"<tr class='chg' title='default {fmt(d)}'><td>{label}</td><td><b>{fmt(w)}</b></td></tr>"
        return f"<tr><td>{label}</td><td>{fmt(w)}</td></tr>"

    def group(title, form):
        named = [(k, form[j - 1][1].replace(" from", " to") if lab == "to" else lab) for j, (k, lab) in enumerate(form)]   # "to" of a range named after its "from"
        return f"<table class='rv'><thead><tr><th colspan='2'>{title}</th></tr></thead><tbody>" + "".join(row(lab, v.get(k), slab_inputs.DEFAULTS.get(k)) for k, lab in named) + "</tbody></table>"

    def costs(title, kind, form):
        rows = "".join(row(lab, lca.get(f"{kind}.{k}.central"), model[kind][k]["central"]) for k, lab in form if k in model.get(kind, {}))
        return f"<table class='rv'><thead><tr><th colspan='2'>{title}</th></tr></thead><tbody>{rows}</tbody></table>"
    body = group("Loads", FORM_LOAD) + group("Waterbomb limits", FORM_MOULD) + group("RC slab", [q for q in FORM_RC if q[0] not in slab_inputs.FLOOR]) + group("Rules", FORM_RULES) \
        + group("LC3 and rovings", FORM_WB) + costs("kg CO2-eq per unit", "gwp", FORM_GWP) + costs("EUR per unit", "price", FORM_PRICE)
    head = "<p class='note'>stored before the list, only its floor was recorded</p>" if run.get("stored") else \
        f"<p><b>Changed</b>: {', '.join(chg)}</p>" if chg else "<p><b>Changed</b>: none, the defaults</p>"
    return head + "<div class='rvs'>" + body + "</div>"


def run_info(body):
    """The side block of a run: its inputs against the defaults, what the search did, the end of its log."""
    rid = body["id"]
    run = runs.get(rid)
    if run is None:
        return dict(html="")
    path = runs.family(rid)
    html = _run_values(run)
    if os.path.exists(path[:-4] + "_search.json"):
        with open(path[:-4] + "_search.json") as fh:
            info = json.load(fh)
        done = [["Method", runs.METHODS.get(info.get("method", "nsga"), "NSGA-II")], ["Time", rep._hms(info.get("seconds", 0))], ["New M-k", f"{info.get('n_mk', 0):,}"]]
        if info.get("best"):
            done += [[f"best of {b['n_x']} x {b['n_y']}", f"{b['gwp']:.2f} kg CO2-eq/m², L_z {b['L_z']:g}, h {b['h']:g}, e_x {b['e_x']:g}, n_E {b['n_E']}"] for b in info["best"][:6]]
        elif info.get("generations"):
            done += [["Generations x population", f"{info['generations']} x {info['pop']}, seed {info.get('seed')}"]]
        html += "<h3>Search</h3>" + rep.table(["", ""], done)
    if os.path.exists(path + ".log"):
        with open(path + ".log") as fh:
            tail = fh.read()[-900:]
        if tail.strip():
            html += "<h3>Log</h3><pre style='font:10.5px Menlo,monospace;white-space:pre-wrap;background:#f6f6f3;padding:4px'>" + tail.replace("&", "&amp;").replace("<", "&lt;") + "</pre>"
    return dict(html=html, values=run["values"])


# ---------------------------------------------------------------- tab 6: the comparison of the runs ticked in the list (slab_compare)
_CMP, _CMP_LOCK, _BUILD_LOCK = {}, __import__("threading").Lock(), __import__("threading").Lock()


def compare_runs(body):
    """Starts the comparison of the ticked runs in a thread and answers its state; the page asks again until it is done. The summary of a run
    is computed once in its own process and kept next to its archive."""
    import threading
    import slab_compare
    ids = [str(r) for r in (body.get("ids") or [])]
    rc = bool(body.get("rc", True))                           # the RC slab in the figures (user, 2026-11-16: it can be switched off)
    if len(ids) < 2:
        raise ValueError("tick two or more runs in the list")
    stamp = tuple(os.path.getmtime(runs.family(r)) if os.path.exists(runs.family(r)) else 0.0 for r in ids)
    key = (tuple(ids), rc, stamp, tuple(runs.name(runs.get(r) or dict(id=r, values={}, method="")) for r in ids))
    with _CMP_LOCK:
        job = _CMP.get(key)
        if job is None:
            job = _CMP[key] = dict(state="running", t0=time.time())

            def work():
                try:
                    with _BUILD_LOCK:                             # one build at a time; the summaries are cached on disk
                        job.update(state="done", **slab_compare.build(ids, rc=rc))
                except Exception as e:                            # the page shows the message
                    job.update(state="error", error=f"{type(e).__name__}: {e}")
            threading.Thread(target=work, daemon=True).start()
    if job["state"] == "running":
        return dict(state="running", seconds=time.time() - job["t0"])
    if job["state"] == "error":
        _CMP.pop(key, None)
        raise RuntimeError(job["error"])
    return {k: v for k, v in job.items() if k != "t0"}

def plotly_js(body=None):
    """plotly.js for the 3-D view of the comparison, asked once by the page in the notebook (the stand-alone page loads /plotly.min.js)."""
    from plotly.offline import get_plotlyjs
    return dict(js=get_plotlyjs())


def _finite(o):
    """NaN and inf as null, numpy values as plain numbers, since the browser's JSON has neither."""
    if isinstance(o, dict):
        return {k: _finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_finite(v) for v in o]
    if isinstance(o, np.ndarray):
        return _finite(o.tolist())
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def answer(path, body):
    return _finite(_answer(path, body))


def _answer(path, body):
    return dict(init=lambda b: init(), design=design, row=row_section, rc=rc_case, cuts=cuts, compare=compare, span=span_of, spans=spans, actions=actions, apply=apply_inputs, reset=reset_inputs, search=start_search, status=status, save=save_run, again=run_again, run_all=run_all, set_method=set_method_run, stop_all=stop_all, rename=rename_run, stop=stop_run, delete=delete_run, open=open_run, info=run_info, module3d=module3d, compare_runs=compare_runs, plotlyjs=plotly_js, reveal=reveal_run)[path.strip("/")](body)


# ---------------------------------------------------------------- the page
def _plot_js():
    s = mk_page.PAGE
    line = lambda t: s[s.index(t):s.index("\n", s.index(t))]  # noqa: E731
    return line("function nice(") + "\n" + line("const fmt=") + "\n" + s[s.index("function plot("):s.index("const MARK=")]


PAGE = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
*{box-sizing:border-box}html,body{height:100%;margin:0}body{font:12px Georgia,'Times New Roman',serif;color:#111;background:#fff;overflow:hidden;display:flex;flex-direction:column}
#tabs{display:flex;flex-wrap:wrap;border-bottom:2px solid #222;padding:4px 6px 0;gap:2px;flex:none}#tabs button{font:12px Georgia,serif;border:1px solid #ccc;border-bottom:none;background:#f2f2ef;padding:4px 10px;cursor:pointer;border-radius:3px 3px 0 0}#tabs button.run{margin-left:14px;background:#2a7a2a;color:#fff;border-color:#2a7a2a;border-radius:3px;margin-bottom:3px}#tabs button.on{background:#00549f;color:#fff;border-color:#00549f}
#msg{color:#cc071e;padding:2px 8px;flex:none}#msg:empty{display:none}
.tab{display:none;flex:1;min-height:0;overflow:auto;padding:8px 10px}.tab.on{display:block}.tab.fill.on{display:grid;overflow:hidden;gap:6px}
table{border-collapse:collapse;font-size:11.5px;margin:0 0 8px}th{text-align:left!important;border-bottom:1.2px solid #222;padding:2px 7px;vertical-align:bottom}td{border-bottom:1px solid #e6e6e2;padding:2px 7px;vertical-align:top;text-align:left!important}
h3{font-size:13px;margin:10px 0 4px}ul,ol{margin:4px 0 8px;padding-left:20px}li{margin:2px 0}.warn{border-left:4px solid #cc071e;background:#fdf5f5;padding:6px 10px;margin:8px 0}code{font:11px Menlo,monospace;background:#f2f2ef;padding:0 2px}
.cfig{max-width:1180px;margin:0 0 26px}.cfig h3{font-size:15px;margin:14px 0 4px;border-bottom:1px solid #e3e3de;padding-bottom:3px}.cnote{font-size:12.5px;line-height:1.5;color:#3a3a37;margin:4px 0 8px;max-width:1080px}.cfig img{width:100%;display:block;image-rendering:auto}#rc_3d{width:100%;height:660px;border:1px solid #e3e3de;border-radius:4px}table.cmpt{font-size:11.5px}table.cmpt th{white-space:nowrap;vertical-align:bottom}#rc_names div{font-size:12.5px;margin:1px 0}#ru_list td:nth-child(2){min-width:230px}#ru_list td:nth-child(2) b{font-size:12px}.panel{min-height:0;min-width:0;overflow:auto}td.ract{white-space:nowrap}td.ract button,td.ract select{font-size:12px!important;padding:1px 6px;margin-left:3px}.rname{cursor:text;border-bottom:1px dashed transparent}.rname:hover{border-bottom-color:#9aa3ae}.view{position:relative;min-height:0;min-width:0;border:1px solid #ddd;background:#fcfcfb;overflow:hidden}.view canvas{display:block}.vlabel{position:absolute;left:6px;bottom:4px;max-width:calc(100% - 12px);font-size:11.5px;background:#fffc;padding:1px 4px;pointer-events:none;z-index:2}
#leg3{position:absolute;left:6px;bottom:44px;z-index:3;font-size:11px;background:#fffd;padding:2px 6px;max-width:48%;pointer-events:none}#leg3:empty{display:none}.sw{display:inline-block;width:16px;height:4px;margin-right:5px;vertical-align:middle}#mods{position:absolute;left:0;top:0;width:100%;height:100%;z-index:2;background:#fff;display:none}
#vbar{position:absolute;right:6px;top:4px;z-index:3;font-size:11px;background:#fffc;padding:1px 4px}#vbar label{margin-left:6px}#vbar button{font:11px Georgia,serif;padding:0 5px;margin-left:3px}
.w{position:relative;overflow:hidden;min-width:0;min-height:0;border:1px solid #eee}.w canvas{position:absolute;inset:0;width:100%;height:100%}.w h4{position:absolute;left:6px;top:2px;margin:0;font-weight:normal;font-size:11px;color:#333;z-index:1;background:#fffc}
.flex{display:flex;gap:18px;flex-wrap:wrap;align-items:flex-start}select{font:12px Georgia,serif}.bar{display:flex;gap:10px;align-items:center;flex-wrap:wrap}.bar label{white-space:nowrap}.bar button{font:12px Georgia,serif;padding:1px 6px}
#tip{position:absolute;display:none;z-index:4;background:#111;color:#fff;font-size:11px;padding:2px 6px;border-radius:2px;pointer-events:none;white-space:nowrap}#c_space{cursor:crosshair}#load_form{grid-template-columns:auto 170px auto 170px}#t_load.on{grid-template-columns:minmax(460px,1fr) 1fr;grid-template-rows:minmax(0,1fr)}#t_rc.on{grid-template-columns:minmax(460px,.8fr) 1.25fr;grid-template-rows:1.25fr 1fr}#t_space.on{grid-template-columns:340px minmax(0,2fr) minmax(0,1fr) minmax(0,1fr);grid-template-rows:minmax(0,1fr) minmax(0,1fr)}#sp_inputs{grid-row:1/3;overflow:auto}#sp_inputs .form td:first-child{padding-right:8px}#sp_inputs .form td:nth-child(2){white-space:nowrap}#sp_inputs .form input[type=number]{width:62px}#sp_inputs>button{margin:4px 0}#t_cmp.on{grid-template-columns:repeat(4,minmax(0,1fr));grid-template-rows:auto 1fr 1fr}#t_cuts.on{grid-template-columns:minmax(0,.72fr) minmax(0,1.28fr);grid-template-rows:auto minmax(0,1fr)}#c_plan,#c_mcut,#c_cuts{cursor:pointer}#t_cuts>.bar{height:22px;overflow:hidden}#c_cut1{cursor:default}#sp_list tr{cursor:pointer}#sp_list th[data-s]{cursor:pointer}#sp_list table{width:100%}#sp_list td{padding:1px 3px;white-space:nowrap;font-size:11.5px}#sp_list td:last-child{white-space:normal;min-width:110px}#sp_list th{padding:1px 3px;vertical-align:bottom;white-space:normal;font-size:11.5px}
#banner progress{width:280px;height:13px;vertical-align:middle;margin:0 8px}#banner{flex:none;background:#fbf3e4;border-bottom:1px solid #d9b777;padding:3px 8px}#banner:empty{display:none}#runbar{color:#00549f}#runbar:empty{display:none}body>#vbar,body>#leg3{display:none}#runbar progress{width:220px;height:13px;vertical-align:middle;margin:0 8px}#runbar button{font:12px Georgia,serif;margin-left:6px}
#runs{flex:none;border-bottom:1px solid #8fb98f;background:#f6faf6;padding:2px 8px 4px}#ru_head{gap:8px}#ru_body{display:grid;grid-template-columns:minmax(0,1.35fr) minmax(380px,1fr);gap:8px;height:170px;margin-top:2px}.rvs{columns:185px;column-gap:10px}.rv{break-inside:avoid;margin:0 0 4px;width:100%}.rv td,.rv th{padding:0 4px;font-size:11px}.rv tr.chg td{background:#fbe9d9}#ru_side h3{margin:4px 0 2px}input.pv,select.pv{background:#fbe9d9;outline:1px solid #d55e00}#ru_side .bar{float:left;margin-right:8px}#ru_side p{margin:2px 0}#ru_side p.note{margin:0 0 3px}#runs.fold #ru_body,#runs.fold #ru_grip{display:none}#ru_grip{height:6px;margin:2px -8px -4px;cursor:row-resize;background:linear-gradient(#f6faf6 2px,#8fb98f 2px,#8fb98f 3px,#f6faf6 3px)}#ru_grip:hover{background:#8fb98f}#ru_list,#ru_side{background:#fff;border:1px solid #dde5dd;padding:0 4px}#ru_list table{margin:0}#ru_side p{margin:3px 0}#ru_side .bar{position:sticky;top:0;background:#fff;padding:2px 0}#ru_head button{font:12px Georgia,serif;padding:1px 6px}#ru_list tbody tr{cursor:pointer}#ru_list tbody tr:hover{background:#f2f4f6}#ru_list tr.sel{background:#fbe9d9}#ru_list tr.act td:first-child{border-left:4px solid #00549f}#ru_list th{position:sticky;top:0;background:#fff}#ru_list progress{width:70px;height:10px;vertical-align:middle}.st_done{color:#1a7a1a}.st_failed,.st_stopped{color:#cc071e}.st_running{color:#00549f;font-weight:bold}.st_queued,.st_saved{color:#555}#ru_side .bar button{font:12px Georgia,serif;padding:1px 8px}#banner button{font:12px Georgia,serif;margin-left:6px}.fgrid{display:grid;grid-template-columns:auto 72px auto 72px auto 72px auto 72px;gap:2px 6px;align-items:center;margin-bottom:4px}.fgrid input,.fgrid select{width:100%;min-width:0;font:12px Georgia,serif}
body{position:relative}.note{color:#444;font-size:11.5px}#sp_list tbody tr:hover{background:#f2f4f6}#sp_list tr.sel{background:#fbe9d9}#sp_list th{position:sticky;top:0;background:#fff}.form input{width:62px;font:12px Georgia,serif}.form td{padding:1px 5px}
.plots3{display:grid;grid-template-columns:1.2fr 1fr 1fr;min-height:0;gap:4px}.plots2{display:grid;grid-template-columns:1fr 1fr;min-height:0}.plots1{display:grid;grid-template-columns:1fr;min-height:0}

/* ---- the look of cframe (the CSCP AppFrame, cframe/css.py): its colour tokens, Source Sans, the navy header
   bar, the light-blue section band, grey rounded fields, hairline tables, the logo footer (user, 2026-11-15) ---- */
@font-face{font-family:"Source Sans";src:url(data:font/woff2;base64,__FONT__) format("woff2");font-weight:200 900;font-style:normal}
:root{--cf-primary:#1a4a8a;--cf-primary-dark:#0d2d5e;--cf-secondary:#2d5986;--cf-tertiary:#3a7bbf;--cf-surface:#e8f0fb;--cf-text:#333;--cf-muted:#666;--cf-hover:#e9ecef;--cf-field:#f0f2f6;--cf-line:#e3e6eb}
body,body *:not(code):not(.mjx):not(.katex):not(.katex *){font-family:"Source Sans",-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif!important}
body{font-size:13px;color:var(--cf-text)}
#tabs{background:linear-gradient(135deg,var(--cf-primary) 0%,var(--cf-primary-dark) 100%);border-bottom:none;padding:0 10px;gap:0;align-items:stretch;min-height:44px}
#tabs::before{content:"Slab comparison";color:#fff;font-weight:700;font-size:16px;letter-spacing:.01em;display:flex;align-items:center;padding:0 22px 0 4px;margin-right:6px;border-right:1px solid rgba(255,255,255,.25)}
#tabs button{background:transparent!important;color:rgba(255,255,255,.86)!important;border:none!important;border-radius:0!important;font-size:14px!important;padding:0 14px!important;border-bottom:3px solid transparent!important;margin:0!important}
#tabs button:hover{background:rgba(255,255,255,.12)!important;color:#fff!important}
#tabs button.on{background:rgba(255,255,255,.16)!important;color:#fff!important;font-weight:600;border-bottom-color:#fff!important}
#tabs button.run{margin:8px 0 8px 18px!important;background:#fff!important;color:var(--cf-primary)!important;border-radius:6px!important;border:none!important;font-weight:600;padding:0 14px!important}
#tabs button.run:hover{background:var(--cf-surface)!important}
#tabs select{margin:8px 0 8px 6px!important;background:rgba(255,255,255,.14)!important;color:#fff!important;border:1px solid rgba(255,255,255,.45)!important;border-radius:6px;padding:0 6px;font-size:13px!important}
#tabs select option{color:var(--cf-text)}
#runs{background:var(--cf-surface);border-bottom:1px solid #c9d7ee;padding:4px 10px 6px}
.st_pend{color:#b35900;font-weight:600}td.ract button.due{background:var(--cf-primary);border-color:var(--cf-primary);color:#fff}#ru_all{background:var(--cf-primary);border-color:var(--cf-primary);color:#fff}
#ru_list td,#ru_list th{white-space:nowrap;vertical-align:middle}
#ru_head>b:first-child{color:var(--cf-primary);font-size:14px}
#ru_list,#ru_side{border:1px solid #d3deef;border-radius:4px;background:#fff}
#ru_grip{background:linear-gradient(var(--cf-surface) 2px,#b9cbe6 2px,#b9cbe6 3px,var(--cf-surface) 3px)}#ru_grip:hover{background:#b9cbe6}
#ru_list tbody tr:hover,#sp_list tbody tr:hover{background:var(--cf-hover)}
#ru_list tr.sel,#sp_list tr.sel{background:#dce8f8}
#ru_list tr.act td:first-child{border-left:4px solid var(--cf-primary)}
.st_running,#runbar{color:var(--cf-primary)}
button{font-size:13px!important;border:1px solid #c8d0dc;border-radius:6px;background:#fff;color:var(--cf-text);padding:2px 10px;cursor:pointer;transition:background .12s,border-color .12s}
button:hover:not(:disabled){background:var(--cf-hover);border-color:#aeb8c6}
button:disabled{color:#a3a8b0;border-color:#e1e4e8;background:#fafbfc;cursor:default}
#load_go,#rc_go,#ru_cmp:not(:disabled),#rc_def{background:var(--cf-primary);border-color:var(--cf-primary);color:#fff}
#load_go:hover,#rc_go:hover,#ru_cmp:not(:disabled):hover,#rc_def:hover{background:var(--cf-secondary);border-color:var(--cf-secondary)}
#load_go b,#rc_go b,#ru_cmp b{font-weight:600}
input,select,textarea{background:var(--cf-field);border:1px solid transparent;border-radius:6px;padding:2px 6px;color:var(--cf-text);font-size:13px!important}
input:focus,select:focus,textarea:focus{outline:none;border-color:var(--cf-tertiary);background:#fff}
input[type=checkbox]{accent-color:var(--cf-primary)}
input.pv,select.pv{background:#fbe9d9;outline:1px solid #d55e00}
table{font-size:12.5px}th{border-bottom:1px solid #9aa3ae;color:var(--cf-text);font-weight:600}td{border-bottom:1px solid var(--cf-line)}
h3{color:var(--cf-primary-dark);font-weight:600;font-size:14px}.cfig h3{font-size:16px;color:var(--cf-primary-dark);border-bottom-color:#c9d7ee}
.note,.cnote{color:var(--cf-muted)}
.w,.view{border-color:var(--cf-line);border-radius:4px}
#banner{background:var(--cf-surface);border-bottom:1px solid #c9d7ee;color:var(--cf-primary-dark)}
#msg{background:#fdf2f2;border-bottom:1px solid #f0c9c9}
#foot{flex:none;height:34px;display:flex;align-items:center;justify-content:space-between;padding:0 12px;border-top:1px solid var(--cf-line);background:#fff;color:var(--cf-muted);font-size:11.5px}
#foot img{height:26px}
</style></head><body><div id="tabs"></div><div id="runs"><div class="bar" id="ru_head"><b>Runs</b><button id="ru_fold">hide the list</button><button id="ru_save">save the inputs to the list</button><button id="ru_cmp" disabled><b>compare the ticked runs</b></button><select id="ru_allm" title="the method of every run of run all"><option value="">each with its own method</option><option value="guided">all guided</option><option value="nsga">all NSGA-II</option><option value="ga">all GA</option><option value="sa">all SA</option><option value="due">only those to run with a new method</option></select><button id="ru_all" title="every run of the list into the queue, one after the other, in the order of the list">▶ run all</button><span class="note" id="ru_cmpn"></span><span id="runbar"></span><span class="note" id="ru_hint">click a run to select it, Enter opens its inputs, limits and designs in every tab, Esc clears the selection</span></div><div id="ru_body"><div class="panel" id="ru_list"></div><div class="panel" id="ru_side"></div></div><div id="ru_grip" title="drag to resize the list"></div></div><div id="banner"></div><div id="msg"></div>
<div class="tab fill" id="t_load"><div class="panel"><h3 style="margin-top:0">Loads and design moment</h3><div class="fgrid" id="load_form"></div><div class="bar"><button id="load_go"><b>RC slab</b></button><span id="load_head"></span></div><div id="act_html" style="margin-top:6px"></div></div><div class="w"><canvas id="c_act"></canvas></div></div>
<div class="tab fill" id="t_rc"><div class="panel" style="grid-row:1/3"><h3 style="margin-top:0">RC slab</h3><div class="fgrid" id="rc_form"></div><div class="bar"><button id="rc_go"><b>Waterbomb designs</b></button><button id="rc_reset">back to defaults</button><span id="rc_head"></span></div><div id="rc_html" style="margin-top:6px"></div></div><div class="view" id="v_rc"><div class="vlabel" id="l_rc"></div></div><div class="plots3"><div class="w"><h4>section, mm</h4><canvas id="c_rcsec"></canvas></div><div class="w"><h4>M-k per metre of width</h4><canvas id="c_rcmk"></canvas></div><div class="w"><h4>imposed load against deflection</h4><canvas id="c_rcld"></canvas></div></div></div>
<div class="tab fill" id="t_space"><div class="panel" id="sp_inputs"><h3 style="margin-top:0">Rules</h3><table class="form"><tbody><tr><td><label for="r_front">Pareto front only</label></td><td><input type="checkbox" id="r_front"></td></tr><tr><td><label for="r_M">M_R ≥ m_Ed</label></td><td><input type="checkbox" id="r_M" checked></td></tr><tr><td><label for="r_s">carries g + q</label></td><td><input type="checkbox" id="r_s" checked></td></tr><tr><td><label for="r_t">t_cast</label></td><td><input type="checkbox" id="r_t" checked></td></tr><tr><td><label for="r_units">units</label></td><td><input type="checkbox" id="r_units" checked></td></tr><tr><td><label for="r_dim">module size</label></td><td><input type="checkbox" id="r_dim" checked></td></tr><tr><td><label for="r_kg">weight</label></td><td><input type="checkbox" id="r_kg" checked></td></tr><tr><td>Reinforcement</td><td><select id="r_scheme"><option value="all">all</option><option value="strip">extra layers in e_x</option><option value="full">one layer only</option></select></td></tr></tbody></table><h3>Waterbomb limits</h3><div id="sp_mould"></div><p id="sp_counts" class="note"></p><h3>Waterbomb design</h3><div id="wb_inputs"></div><h3>Plot</h3><table class="form"><tbody><tr><td>x</td><td><select id="ax_x"></select></td></tr><tr><td>y</td><td><select id="ax_y"></select></td></tr></tbody></table><button id="sp_zoom">reset zoom</button><p id="sp_count" class="note" hidden></p><p id="sp_title" style="color:#cc071e"></p></div><div class="split" style="display:grid;grid-template-rows:minmax(0,1fr) minmax(170px,.75fr);gap:4px;min-height:0;min-width:0"><div id="sp_list" class="panel"></div><div class="w"><h4>section at mid-span, to scale, mm</h4><canvas id="c_sec"></canvas></div></div><div class="w"><h4>black line: Pareto front of the red dots</h4><canvas id="c_space"></canvas><div id="tip"></div></div><div class="view" id="v_space"><div class="vlabel" id="l_space"></div></div><div class="panel" style="display:grid;grid-template-columns:auto auto;gap:14px;justify-content:start;align-content:start"><div id="sp_rules"></div><div><div id="sp_vs"></div><div id="sp_module"></div></div></div><div class="plots3" style="grid-column:3/5;grid-template-columns:1.7fr 1fr 1fr"><div class="w"><canvas id="c_span"></canvas><label style="position:absolute;right:8px;bottom:2px;z-index:1;font-size:11px;background:#fffc"><input type="checkbox" id="sp_paretoM"> Pareto designs</label></div><div class="w"><h4>M-k per metre of width</h4><canvas id="c_mk"></canvas></div><div class="w"><h4>imposed load against deflection</h4><canvas id="c_ld"></canvas></div></div></div>
<div class="tab fill" id="t_cuts"><div class="bar" style="grid-column:1/3"><b id="cu_title"></b><span class="note">click a module in the top view, a cut in the M diagram or a section</span></div><div class="split" style="display:grid;grid-template-rows:minmax(0,1.75fr) minmax(0,1fr);gap:4px;min-height:0;min-width:0"><div class="w"><canvas id="c_plan"></canvas></div><div class="w"><canvas id="c_mcut"></canvas></div></div><div class="split" style="display:grid;grid-template-rows:minmax(0,1fr) minmax(0,1.25fr);gap:4px;min-height:0;min-width:0"><div class="plots2 split" style="gap:4px;grid-template-columns:minmax(0,1.35fr) minmax(0,1fr)"><div class="w"><canvas id="c_cut1"></canvas></div><div class="view" id="v_cuts"><div class="vlabel" id="l_cuts"></div></div></div><div class="w"><canvas id="c_cuts"></canvas></div></div></div>
<div class="tab" id="t_rcmp"><div class="bar"><b>Comparison of the ticked runs</b><button id="rc_def" title="tick the size study 3 x 3 to 6 x 6 m, guided, tailored and uniform reinforcement">default: 3 to 6 m, tailored and uniform</button><button id="rc_none">untick all</button><label style="margin-left:10px;font-size:13px;white-space:nowrap"><input type="checkbox" id="rc_slab" checked> RC slab</label><span class="note" id="rc_state">tick two or more runs in the list above, in the order you want them (A is the reference), then press <b>compare the ticked runs</b></span></div><div id="rc_names" style="margin:6px 0"></div><div id="rc_figs"></div></div>
<div class="tab" id="t_inputs"><div class="bar"><button id="f_reset">back to defaults</button></div><div class="flex" style="margin-top:6px"><div><h3>Rules</h3><div id="form_rules"></div><h3>Waterbomb material, LC3 and carbon rovings</h3><div id="form_wb"></div><h3>t_cast that holds all layers</h3><div id="t_cast"></div></div><div><h3>kg CO2-eq per unit of material, A1-A3, assumed</h3><div id="form_gwp"></div><h3>EUR per unit of material, assumed</h3><div id="form_price"></div><div id="inputs"></div></div><div><h3>Search</h3><div id="search"></div><h3>What was evaluated</h3><div id="funnel"></div></div></div></div>
<div id="leg3"></div><canvas id="mods"></canvas><div id="vbar"><label><input type="checkbox" id="v_mods"> modules along the span</label><label><input type="checkbox" id="v_dims" checked> dimensions</label><label><input type="checkbox" id="v_bars" checked> bars</label><label><input type="checkbox" id="v_grid" checked> grid</label><label><input type="checkbox" id="v_units" checked> units</label><button data-v="iso">3D</button><button data-v="top">top</button><button data-v="front">front</button><button data-v="side">side</button></div>
<script>__THREE__</script><script>
const $=i=>document.getElementById(i),RED="#cc071e",BLUE="#00549f",GREY="#8899aa",ORANGE="#d55e00",COMM="__COMM__";
function api(path,body){return window.parent[COMM]({path,body}).then(m=>{if(m.status!==200)throw new Error(m.statusText);return m.json})}
const fail=e=>{$("msg").textContent=e.message};
if(document.fonts)document.fonts.ready.then(()=>{try{paint()}catch(e){}});
window.addEventListener("error",e=>{$("msg").textContent="JavaScript error: "+e.message+(e.lineno?" (line "+e.lineno+")":"")});window.addEventListener("unhandledrejection",e=>{$("msg").textContent="JavaScript error: "+((e.reason&&e.reason.message)||e.reason)});
__PLOT__
const TABS=[["inputs","1 Rules and coefficients"],["load","2 Design moment m_Ed"],["rc","3 RC slab"],["space","4 Waterbomb designs, selected"],["cuts","5 Cuts of the selected waterbomb"],["rcmp","6 Compare runs"]];
let INIT=null,RC=null,D=null,ACT=null,SPAN=null,cur="load",SEL=null,seq=0;
const MNAME={guided:"guided",nsga:"NSGA-II",ga:"GA",sa:"SA"},MKEY=t=>Object.keys(MNAME).find(k=>MNAME[k]===t)||"guided";
$("tabs").innerHTML=TABS.map(([k,t])=>`<button data-k="${k}">${t}</button>`).join("")+`<button id="sp_search" class="run" title="a new run in the runs list with the inputs of every tab; when it is done its inputs, limits and designs open in every tab"><b>▶ Run optimisation</b></button><select id="sp_method" style="font:12px Georgia,serif;margin-left:4px;margin-bottom:3px" title="guided: unit counts from the module limits, the least reinforcement for m_Ed, every grid screened, every grid refined by a pattern search on L_z and e_x, about 1 to 2 min on 3 to 6 m floors; full search: NSGA-II over all variables, 150 designs x 120 generations, about 4 to 8 min; GA: one objective, the least carbon, 100 designs x 120 generations; SA: simulated annealing, one chain per core, 1000 steps"><option value="guided">guided</option><option value="nsga">full search (NSGA-II)</option><option value="ga">simple GA</option><option value="sa">annealing (SA)</option></select>`;
$("tabs").onclick=e=>{if(e.target.dataset.k)show(e.target.dataset.k)};
// ---- one renderer, moved between the tabs
const renderer=new THREE.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});renderer.setPixelRatio(window.devicePixelRatio||1);renderer.setClearColor(0xfcfcfb);
const scene=new THREE.Scene(),camera=new THREE.PerspectiveCamera(32,1,1,1e7);camera.up.set(0,0,1);scene.add(new THREE.HemisphereLight(0xffffff,0x9a968c,.95));const sun=new THREE.DirectionalLight(0xffffff,1.1);sun.position.set(.6,-.8,1.4);scene.add(sun);
const gRC=new THREE.Group(),gWB=new THREE.Group(),gMOD=new THREE.Group();scene.add(gRC,gWB,gMOD);const orbit={target:new THREE.Vector3(),r:9000,az:-.9,el:.6};
function place(){const t=orbit.target,c=Math.cos(orbit.el);camera.position.set(t.x+orbit.r*c*Math.cos(orbit.az),t.y+orbit.r*c*Math.sin(orbit.az),t.z+orbit.r*Math.sin(orbit.el));camera.lookAt(t);camera.near=orbit.r/200;camera.far=orbit.r*50;camera.updateProjectionMatrix()}
function draw3(){renderer.render(scene,camera)}
function size3(){const h=renderer.domElement.parentElement;if(!h||!h.clientWidth)return;renderer.setSize(h.clientWidth,h.clientHeight);camera.aspect=h.clientWidth/Math.max(h.clientHeight,1);place();draw3()}
let drag=null;const el=renderer.domElement;el.onpointerdown=e=>{drag={x:e.clientX,y:e.clientY,pan:e.shiftKey||e.button===2};el.setPointerCapture(e.pointerId)};el.onpointerup=()=>{drag=null};el.oncontextmenu=e=>e.preventDefault();
el.onpointermove=e=>{if(!drag)return;const dx=e.clientX-drag.x,dy=e.clientY-drag.y;drag.x=e.clientX;drag.y=e.clientY;if(drag.pan){const s=orbit.r*.0012,right=new THREE.Vector3().subVectors(camera.position,orbit.target).cross(camera.up).normalize(),up=new THREE.Vector3().crossVectors(right,new THREE.Vector3().subVectors(orbit.target,camera.position)).normalize();orbit.target.addScaledVector(right,dx*s).addScaledVector(up,dy*s)}else{orbit.az-=dx*.008;orbit.el=Math.max(-1.5,Math.min(1.5,orbit.el+dy*.008))}place();draw3()};
el.onwheel=e=>{e.preventDefault();orbit.r*=Math.pow(1.0015,e.deltaY);place();draw3()};
$("vbar").onclick=e=>{const v=e.target.dataset.v;if(!v)return;if(v==="top"){orbit.az=-Math.PI/2;orbit.el=1.5}else if(v==="front"){orbit.az=-Math.PI/2;orbit.el=0}else if(v==="side"){orbit.az=0;orbit.el=0}else{orbit.az=-.9;orbit.el=.6}place();draw3()};
const decode=(b,T)=>{const s=atob(b),u=new Uint8Array(s.length);for(let i=0;i<s.length;i++)u[i]=s.charCodeAt(i);return new T(u.buffer)};
function clear(g){g.children.slice().forEach(o=>{g.remove(o);if(o.geometry)o.geometry.dispose()})}
function fill(g,res){clear(g);(res.meshes||[]).forEach(m=>{const b=new THREE.BufferGeometry();b.setAttribute("position",new THREE.BufferAttribute(decode(m.pos,Float32Array),3));b.setIndex(new THREE.BufferAttribute(decode(m.idx,Uint32Array),1));b.computeVertexNormals();
  const mat=new THREE.MeshStandardMaterial({color:m.color,flatShading:true,side:THREE.DoubleSide,roughness:.85,transparent:m.opacity<1,opacity:m.opacity,depthWrite:m.opacity>=1,polygonOffset:true,polygonOffsetFactor:1,polygonOffsetUnits:1}),eg=m.edges?new THREE.EdgesGeometry(b,25):null,em=new THREE.LineBasicMaterial({color:0x3c3a36,transparent:true,opacity:m.opacity<1?.5:.6});
  (m.instances||[null]).forEach(M=>{const o=new THREE.Mesh(b,mat);o.userData.name=m.name;if(M){o.matrixAutoUpdate=false;o.matrix.fromArray(M)}g.add(o);if(eg){const l=new THREE.LineSegments(eg,em);if(M){l.matrixAutoUpdate=false;l.matrix.fromArray(M)}g.add(l)}})});
 (res.lines||[]).forEach(l=>{const b=new THREE.BufferGeometry();b.setAttribute("position",new THREE.BufferAttribute(decode(l.pos,Float32Array),3));const o=new THREE.LineSegments(b,new THREE.LineBasicMaterial({color:l.color,transparent:true,opacity:l.name==="units"||l.name==="strip"?.9:.28,depthTest:l.name!=="strip"}));o.userData.name=l.name;g.add(o)});lines()}
function lines(){const over=false;[gRC,gWB,gMOD].forEach(g=>g.children.forEach(o=>{const n=o.userData.name;if(n==="warp"||n==="weft"||n==="strip")o.visible=$("v_grid").checked;if(n==="units")o.visible=$("v_units").checked;if(n==="bars")o.visible=$("v_bars").checked;if(n==="dim")o.visible=$("v_dims").checked;if(n==="dimplan")o.visible=$("v_dims").checked&&!over;if(n==="bear")o.visible=!(over&&g===gWB)}))}
["v_grid","v_units","v_bars","v_dims"].forEach(i=>$(i).onchange=()=>{lines();draw3()});$("v_mods").onchange=()=>{legend3();drawMods()};
function sprite(t,color){const c=document.createElement("canvas"),g=c.getContext("2d"),f=46,font="bold "+f+"px Georgia,serif";g.font=font;const w=Math.ceil(g.measureText(t).width)+20;c.width=w;c.height=f+16;g.font=font;g.fillStyle="rgba(255,255,255,.92)";g.fillRect(0,0,w,c.height);g.fillStyle=color;g.textBaseline="middle";g.fillText(t,10,c.height/2);const s=new THREE.Sprite(new THREE.SpriteMaterial({map:new THREE.CanvasTexture(c),depthTest:false,transparent:true,toneMapped:false}));s.renderOrder=5;s.userData.aspect=w/c.height;return s}
function dims(g,R,items,color){const size=R*.045,col=new THREE.Color(color);items.forEach(([a,b,t,name,off])=>{const A=new THREE.Vector3(...a),B=new THREE.Vector3(...b),d=new THREE.BufferGeometry().setFromPoints([A,B]),l=new THREE.Line(d,new THREE.LineBasicMaterial({color:col,depthTest:false}));l.renderOrder=4;l.userData.name=name||"dim";g.add(l);const s=sprite(t,color);s.scale.set(size*s.userData.aspect,size,1);s.position.copy(A).add(B).multiplyScalar(.5).add(new THREE.Vector3(...(off||[0,0,R*.03])));s.userData.name=name||"dim";g.add(s)});lines()}
function bearings(g,b){const R=Math.max(b[3]-b[0],b[4]-b[1]),x0=b[0],x1=b[3],z0=b[2],hp=R*.03,wp=R*.02,size=R*.045,mat=new THREE.MeshStandardMaterial({color:0x4a4a4a,roughness:.8,flatShading:true}),add=(o,t,p,col)=>{o.userData.name="bear";g.add(o);if(t){const s=sprite(t,col);s.scale.set(size*s.userData.aspect,size,1);s.position.set(...p);s.userData.name="bear";g.add(s)}};
 [[b[1],false,-1],[b[4],true,1]].forEach(([y,roll,o])=>{const zb=z0-hp,P=[x0,y,z0,x0,y-wp,zb,x0,y+wp,zb,x1,y,z0,x1,y-wp,zb,x1,y+wp,zb],G=new THREE.BufferGeometry();G.setAttribute("position",new THREE.Float32BufferAttribute(P,3));G.setIndex([0,1,2,3,5,4,0,3,4,0,4,1,0,2,5,0,5,3,1,4,5,1,5,2]);G.computeVertexNormals();add(new THREE.Mesh(G,mat));
  if(roll){const m=new THREE.Mesh(new THREE.BoxGeometry(x1-x0,2.6*wp,hp*.18),mat);m.position.set((x0+x1)/2,y,zb-hp*.45);add(m)}
  add(new THREE.Group(),roll?"support, roller":"support, pin",[x0+.92*(x1-x0),y+o*R*.1,zb],"#333333")});
 const yl=b[4]-b[1];[[x0,-1,.75],[x1,1,.25]].forEach(([x,o,f])=>{const G=new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(x,b[1],b[5]),new THREE.Vector3(x,b[4],b[5])]),l=new THREE.Line(G,new THREE.LineDashedMaterial({color:0x2a7a2a,dashSize:R*.02,gapSize:R*.012,depthTest:false}));l.computeLineDistances();l.renderOrder=4;add(l,"free edge",[x+o*R*.15,b[1]+f*yl,z0],"#2a7a2a")});lines()}
function dimsRC(r){const b=r.scene.box,R=Math.max(b[3]-b[0],b[4]-b[1]),o=R*.07,e=r.sec;dims(gRC,R,[[[b[0],b[1]-o,0],[b[3],b[1]-o,0],`L_x = ${(b[3]-b[0]).toFixed(0)} mm`],[[b[3]+o,b[1],0],[b[3]+o,b[4],0],`L_y = ${(b[4]-b[1]).toFixed(0)} mm, span`],[[b[3]+o*.4,b[1]-o*.4,0],[b[3]+o*.4,b[1]-o*.4,e.h],`h = ${e.h.toFixed(0)} mm`,"dim",[R*.05,-R*.02,R*.02]]],BLUE);bearings(gRC,b)}
function dimsWB(d){const b=d.scene.box,R=Math.max(b[3]-b[0],b[4]-b[1]),o=R*.07,q=d.info,z0=b[2],z1=b[5];dims(gWB,R,[[[b[0],b[1]-o,z0],[b[3],b[1]-o,z0],`L_x = ${(b[3]-b[0]).toFixed(0)} mm`,"dimplan"],[[b[3]+o,b[1],z0],[b[3]+o,b[4],z0],`L_y = ${(b[4]-b[1]).toFixed(0)} mm, span`,"dimplan"],[[b[0]-o*.4,b[1]-o*.4,z0],[b[0]-o*.4,b[1]-o*.4,z1],`depth = ${(z1-z0).toFixed(0)} mm`,"dim",[-R*.06,-R*.02,R*.02]],[[b[0],b[4]+o*.5,z0],[b[0]+q.unit[0],b[4]+o*.5,z0],`unit ${q.unit[0].toFixed(0)} mm`,"dimplan"],[[b[0]-o*.5,b[1],z0],[b[0]-o*.5,b[1]+q.unit[1],z0],`unit ${q.unit[1].toFixed(0)} mm`,"dimplan"]],"#333333");bearings(gWB,b)}
function fit(box,dx){const R=Math.max(box[3]-box[0],box[4]-box[1],1);orbit.target.set((box[0]+box[3])/2+(dx||0),(box[1]+box[4])/2,(box[2]+box[5])/2);orbit.r=R*2.3;place()}
function scene3(){const host=$("v_"+cur);if(!host)return;host.appendChild(el);host.appendChild($("mods"));host.appendChild($("leg3"));host.appendChild($("vbar"));legend3();drawMods();const both=false,over=false,rb=RC&&RC.scene.box,db=D&&D.scene&&D.scene.box;gRC.visible=cur==="rc"||both;gWB.visible=cur!=="rc"&&cur!=="cuts"&&!!db;gMOD.visible=cur==="cuts"&&!!(M3&&M3.box);if(cur==="cuts"){if(M3&&M3.box){const m=M3.box;gMOD.position.set(-(m[0]+m[3])/2,-(m[1]+m[4])/2,-m[2]);fit([-(m[3]-m[0])/2,-(m[4]-m[1])/2,0,(m[3]-m[0])/2,(m[4]-m[1])/2,m[5]-m[2]])}lines();size3();return}gRC.position.set(0,0,0);if(db)gWB.position.set(-(db[0]+db[3])/2,-(db[1]+db[4])/2,-db[2]);
 const wide=rb?Math.max(rb[3]-rb[0],rb[4]-rb[1]):6000;if(both&&!over){const off=wide*.72;gRC.position.x=-off;gWB.position.x+=off;orbit.target.set(0,0,150);orbit.r=wide*4.2;place()}else if(both){orbit.target.set(0,0,150);orbit.r=wide*2.7;place()}else if(cur==="rc"&&rb)fit(rb);else if(db)fit([-(db[3]-db[0])/2,-(db[4]-db[1])/2,0,(db[3]-db[0])/2,(db[4]-db[1])/2,db[5]-db[2]]);lines();size3()}
// ---- tabs
function show(k){cur=k;TABS.forEach(([t])=>$("t_"+t).classList.toggle("on",t===k));[...$("tabs").children].forEach(b=>b.classList.toggle("on",b.dataset.k===k));scene3();paint();if(k==="cmp")cmp();if(k==="load")loadAct();if(k==="cuts")loadCuts();if(k==="rcmp"&&CMPS.length>1&&!CMPD)buildCmp()}
function paint(){drawMods();if(cur==="load")paintAct();if(cur==="rc")paintRC();if(cur==="space"){space();listDesigns();paintWB()}if(cur==="cmp")paintCmp();if(cur==="cuts")paintCuts()}
let RZ=0;const reflow=()=>{if(RZ)return;RZ=requestAnimationFrame(()=>{RZ=0;size3();paint()})};   // every box that holds a plot, not only the window (user, 2026-11-15)
const RO=new ResizeObserver(reflow);RO.observe(document.body);document.querySelectorAll(".w,.view,.tab,#runs").forEach(e=>RO.observe(e));
// ---- dividers: the gaps between the windows of a tab and between its plots drag with the mouse, a double click gives back the first layout
const splitGrid=g=>g&&g.classList&&(g.classList.contains("fill")||g.classList.contains("plots3")||g.classList.contains("plots2")||g.classList.contains("split")||g.id==="ru_body");
const SPL=(()=>{try{return JSON.parse(localStorage.getItem("slab_split")||"{}")}catch(e){return{}}})(),saveSpl=()=>{try{localStorage.setItem("slab_split",JSON.stringify(SPL))}catch(e){}};
function toks(t){const o=[];let d=0,c="";for(const ch of (t||"").trim()+" "){if(ch==="(")d++;if(ch===")")d--;if(ch===" "&&!d){if(c)o.push(c);c=""}else c+=ch}return o.flatMap(x=>{const m=x.match(/^repeat\((\d+),(.*)\)$/);return m?Array(+m[1]).fill(m[2].trim()):[x]})}
const INL=new Map();document.querySelectorAll(".fill,.plots3,.plots2,.split,#ru_body").forEach(g=>INL.set(g,{gridTemplateColumns:g.style.gridTemplateColumns,gridTemplateRows:g.style.gridTemplateRows}));   // the first layout, before any drag
function authored(g,prop){const i=(INL.get(g)||{})[prop];if(i)return i;let v="";for(const sh of document.styleSheets){let rs;try{rs=sh.cssRules}catch(e){continue}for(const r of rs)if(r.selectorText&&r.style&&r.style[prop])try{if(g.matches(r.selectorText.replace(/\.on\b/g,"")))v=r.style[prop]}catch(e){}}return v}
const autoTracks=(g,prop)=>toks(authored(g,prop)).map((x,k)=>x==="auto"?k:-1).filter(k=>k>=0);
function gkey(g){if(g.id)return g.id;const t=g.closest("[id]");return t.id+":"+[...t.querySelectorAll(".split,.plots3,.plots2")].indexOf(g)}
function restoreSpl(){if(SPL.ru_h)$("ru_body").style.height=SPL.ru_h;document.querySelectorAll(".fill,.plots3,.plots2,.split,#ru_body").forEach(g=>["gridTemplateColumns","gridTemplateRows"].forEach(p=>{const v=SPL[gkey(g)+"|"+p];if(v)g.style[p]=v}))}
function edge(g,e){const cs=getComputedStyle(g),b=g.getBoundingClientRect(),c=cs.gridTemplateColumns.split(" ").map(parseFloat),r=cs.gridTemplateRows.split(" ").map(parseFloat),gc=parseFloat(cs.columnGap)||0,gr=parseFloat(cs.rowGap)||0,auto=autoTracks(g,"gridTemplateRows"),autoC=autoTracks(g,"gridTemplateColumns");
 let x=b.left+(parseFloat(cs.paddingLeft)||0);for(let i=0;i<c.length-1;i++){x+=c[i];if(e.clientX>=x-1&&e.clientX<=x+gc+1)return autoC.includes(i)||autoC.includes(i+1)?null:{g,d:"c",i,t:c,a:autoC};x+=gc}
 let y=b.top+(parseFloat(cs.paddingTop)||0);for(let i=0;i<r.length-1;i++){y+=r[i];if(e.clientY>=y-1&&e.clientY<=y+gr+1)return auto.includes(i)||auto.includes(i+1)?null:{g,d:"r",i,t:r,a:auto};y+=gr}return null}
let SPLIT=null;
document.addEventListener("pointerdown",e=>{if(!splitGrid(e.target))return;const s=edge(e.target,e);if(!s)return;e.preventDefault();e.stopPropagation();SPLIT=Object.assign(s,{x:e.clientX,y:e.clientY});e.target.setPointerCapture(e.pointerId)},true);
document.addEventListener("pointermove",e=>{if(SPLIT&&SPLIT.h){$("ru_body").style.height=Math.max(60,SPLIT.h0+e.clientY-SPLIT.y)+"px";SPL.ru_h=$("ru_body").style.height;if(!SPLIT.raf)SPLIT.raf=requestAnimationFrame(()=>{if(SPLIT)SPLIT.raf=0;size3();paint()});return}if(!SPLIT){const s=splitGrid(e.target)?edge(e.target,e):null;document.body.style.cursor=s?(s.d==="c"?"col-resize":"row-resize"):"";return}
 const s=SPLIT,t=s.t.slice(),d=Math.max(40-t[s.i],Math.min(t[s.i+1]-40,s.d==="c"?e.clientX-s.x:e.clientY-s.y));t[s.i]+=d;t[s.i+1]-=d;
 s.g.style[s.d==="c"?"gridTemplateColumns":"gridTemplateRows"]=t.map((v,k)=>s.a.includes(k)?"auto":v.toFixed(1)+"fr").join(" ");
 if(!s.raf)s.raf=requestAnimationFrame(()=>{s.raf=0;size3();paint()})});
document.addEventListener("pointerup",()=>{if(SPLIT){if(!SPLIT.h){const p=SPLIT.d==="c"?"gridTemplateColumns":"gridTemplateRows";SPL[gkey(SPLIT.g)+"|"+p]=SPLIT.g.style[p]}SPLIT=null;saveSpl();document.body.style.cursor="";size3();paint()}});
document.addEventListener("dblclick",e=>{if(!splitGrid(e.target)||!edge(e.target,e))return;const g=e.target;["gridTemplateColumns","gridTemplateRows"].forEach(p=>{g.style[p]=(INL.get(g)||{})[p]||"";delete SPL[gkey(g)+"|"+p]});saveSpl();size3();paint()});
// ---- RC
function showRC(r){RC=r;fill(gRC,r.scene);dimsRC(r);$("rc_html").innerHTML=r.html;$("rc_head").textContent="";$("l_rc").textContent="RC slab, "+r.title;labelCmp();if(cur==="rc"||cur==="cmp")scene3();paint()}
function loadRC(){return api("/rc",{}).then(showRC).catch(fail)}
function plotMK(id){if(!RC)return;const q=cur==="rc"?null:D&&D.info,s=[{x:RC.mk.k,y:RC.mk.m,c:BLUE,w:1.4}],p=[],hl=[{v:RC.M_R,c:BLUE,d:[4,2],t:"M_R,section RC"},{v:RC.m_Ed,c:BLUE,d:[1,2],t:"m_Ed + own weight, RC"}];if(RC.at)p.push({x:RC.at[0],y:RC.at[1],c:BLUE,z:3});if(q){s.push({x:q.mk.k,y:q.mk.m,c:RED,w:1.4});hl.push({v:q.M_R,c:RED,d:[4,2],t:"M_R,section WB"},{v:q.m_Ed,c:RED,d:[1,2],t:"m_Ed + own weight, WB"});if(q.at)p.push({x:q.at[0],y:q.at[1],c:RED,z:3});if(q.first)p.push({x:q.first[0],y:q.first[1],c:RED,m:"x",z:4,lw:1.6,t:q.first[2],a:"left"})}plot(id,{s,p,hl,notes:q?["blue RC, red waterbomb, dot under own weight + q"]:["dot under own weight + q"],xt:"k [1/m]",yt:"M [kN m/m]"})}
function plotLD(id){if(!RC)return;const q=cur==="rc"?null:D&&D.info,s=[{x:RC.ld.w,y:RC.ld.q,c:BLUE,w:1.4}],p=[],ws=[];if(RC.w!==null){p.push({x:RC.w,y:RC.q,c:BLUE,z:3,t:`${RC.w.toFixed(1)} mm`});ws.push(RC.w)}if(q){s.push({x:q.ld.w,y:q.ld.q,c:RED,w:1.4});if(q.w!==null){p.push({x:q.w,y:RC.q,c:RED,z:3,t:`${q.w.toFixed(1)} mm`});ws.push(q.w)}}const o={s,p,hl:[{v:RC.q,c:"#000",d:[4,2],t:"q"}],notes:q?["blue RC, red waterbomb"]:[],xt:"w [mm]",yt:"q [kN/m²]"};if(ws.length)o.xl=[0,2.5*Math.max(...ws)];plot(id,o)}
function plotGM(id){if(!INIT||!RC)return;const P=INIT.points,p=[];for(let i=0;i<P.gwp.length;i++)if(okPoint(i))p.push({x:P.M_R[i],y:P.gwp[i],c:"#d98b95",z:1.6});p.push({x:RCP.M_R,y:RCP.gwp,c:BLUE,m:"t",z:6,t:"RC slab"});if(SEL!==null)p.push({x:P.M_R[SEL],y:P.gwp[SEL],c:ORANGE,m:"x",z:6,lw:2,t:"selected"});plot(id,{p,xt:"M_R [kN m/m]",yt:"kg CO2-eq/m²"})}
function paintRC(){if(!RC)return;plotMK("c_rcmk");plotLD("c_rcld");drawSec("c_rcsec",RC.sec,null)}
// ---- design moment along the span
function loadAct(){return api("/actions",{i:SEL}).then(r=>{ACT=r;$("act_html").innerHTML=r.html;$("load_head").textContent="";paint()}).catch(fail)}
const para=(L,m)=>{const x=[],y=[];for(let k=0;k<=40;k++){const t=k/40;x.push(t*L);y.push(4*m*t*(1-t))}return{x,y}};
function paintAct(){if(ACT&&ACT.span)drawSystem("c_act",ACT.span,false)}
function plotSpan(id){if(SPAN)drawSystem(id,Object.assign({},SPAN,{front:$("sp_paretoM").checked?FSP:null}),true)}
function drawSystem(id,S,cap){const c=$(id);if(!c||!S)return;const r=c.getBoundingClientRect();if(!r.width)return;const q=window.devicePixelRatio||1;c.width=r.width*q;c.height=r.height*q;const g=c.getContext("2d");g.scale(q,q);
 const W=r.width,H=r.height,L=52,Rr=16,wb=cap?S.wb:null,rows=wb?wb.rows:[],Lm=Math.max(S.rc.L,wb?wb.L:0),X=y=>L+y/Lm*(W-L-Rr),yb=Math.max(58,Math.min(84,H*.2)),top=yb+50,bot=H-30;
 const rcNet=y=>S.rc.M_sec-S.rc.m_own*4*(y/S.rc.L)*(1-y/S.rc.L),Mmax=1.12*(cap?Math.max(S.rc.M_R,S.rc.m_Ed,wb?Math.max(wb.m_Ed,...(wb.mods||[]).map(x=>x.M_R),...(S.front||[]).flatMap(f=>f.mods.map(x=>x.M_R))):0):Math.max(S.rc.m_Ed,S.wb?S.wb.m_Ed:0)),Y=m=>top+m/Mmax*(bot-top);
 g.font="11px Georgia,serif";g.lineWidth=1;g.textAlign="left";g.fillStyle="#222";g.fillText("static system: one-way span on a pin and a roller, applied loads q_d = 1.5 (g_2 + q_k) per metre of width",L,13);
 const qy=yb-26;g.strokeStyle="#555";g.beginPath();g.moveTo(X(0),qy);g.lineTo(X(Lm),qy);g.stroke();for(let k=0;k<=24;k++){const x=X(k/24*Lm);g.beginPath();g.moveTo(x,qy);g.lineTo(x,yb-3);g.moveTo(x-3,yb-8);g.lineTo(x,yb-3);g.lineTo(x+3,yb-8);g.stroke()}
 g.fillStyle="#222";g.fillText(`q_d = ${S.rc.q_a.toFixed(2)} kN/m²`,X(0),qy-4);
 g.lineWidth=2.6;g.strokeStyle="#111";g.beginPath();g.moveTo(X(0),yb);g.lineTo(X(Lm),yb);g.stroke();g.lineWidth=1;
 const sup=(x,col,roll)=>{g.strokeStyle=col;g.fillStyle="#fff";g.beginPath();g.moveTo(x,yb+1);g.lineTo(x-8,yb+14);g.lineTo(x+8,yb+14);g.closePath();g.fill();g.stroke();g.beginPath();if(roll){g.moveTo(x-1.5,yb+17);g.arc(x-4,yb+17,2.5,0,7);g.moveTo(x+6.5,yb+17);g.arc(x+4,yb+17,2.5,0,7);g.moveTo(x-11,yb+21);g.lineTo(x+11,yb+21)}else{g.moveTo(x-11,yb+15);g.lineTo(x+11,yb+15)}g.stroke()};
 const W2=S.wb;sup(X(0),"#111",false);sup(X(S.rc.L),"#111",true);const other=W2&&Math.abs(W2.L-S.rc.L)>1e-6;if(other)sup(X(W2.L),RED,true);
 const dy=yb+36;g.strokeStyle="#222";g.beginPath();g.moveTo(X(0),dy);g.lineTo(X(S.rc.L),dy);[X(0),X(S.rc.L)].forEach(x=>{g.moveTo(x,dy-4);g.lineTo(x,dy+4)});g.stroke();g.fillStyle="#222";g.textAlign="center";
 g.fillText(`L = ${(S.rc.L*1000).toFixed(0)} mm`+(other?`, waterbomb L_y = ${(W2.L*1000).toFixed(0)} mm`:""),X(S.rc.L/2),dy-4);
 g.strokeStyle="#888";g.beginPath();g.moveTo(X(0),top);g.lineTo(X(Lm),top);g.stroke();g.textAlign="right";g.fillStyle="#333";nice(0,Mmax,4).forEach(v=>{g.fillText(fmt(v),L-5,Y(v)+3);g.beginPath();g.moveTo(L-3,Y(v));g.lineTo(L,Y(v));g.stroke()});
 g.save();g.translate(11,(top+bot)/2);g.rotate(-Math.PI/2);g.textAlign="center";g.fillText("M [kN m/m], sagging on the tension side",0,0);g.restore();
 (cap&&S.front||[]).forEach(f=>{g.strokeStyle="rgba(204,7,30,.28)";g.lineWidth=1;g.beginPath();f.mods.forEach((md,k)=>{k?g.lineTo(X(md.y0),Y(md.M_R)):g.moveTo(X(md.y0),Y(md.M_R));g.lineTo(X(md.y1),Y(md.M_R))});g.stroke()});
 const mods=wb&&wb.mods?wb.mods:[];mods.forEach(md=>{const ok=md.M_R>=md.need-1e-9;g.fillStyle=ok?"rgba(42,122,42,.13)":"rgba(204,7,30,.22)";g.fillRect(X(md.y0),top,X(md.y1)-X(md.y0),Y(md.M_R)-top);g.strokeStyle=RED;g.lineWidth=2;g.beginPath();g.moveTo(X(md.y0),Y(md.M_R));g.lineTo(X(md.y1),Y(md.M_R));g.stroke();g.lineWidth=1;g.fillStyle=ok?"#2a7a2a":RED;g.beginPath();g.arc(X(md.y),Y(md.need),2.6,0,7);g.fill()});
 rows.forEach(rw=>{g.strokeStyle="rgba(0,0,0,.25)";g.beginPath();g.moveTo(X(rw.y1),top);g.lineTo(X(rw.y1),Y(rw.M_R));g.stroke()});
 g.font="9px Georgia,serif";g.textAlign="center";mods.forEach(md=>{const xm=(X(md.y0)+X(md.y1))/2;g.fillStyle="#222";g.fillText(`s ${md.s}`,xm,Y(md.M_R)+11);g.fillText(`n_E ${md.n_E}`,xm,Y(md.M_R)+21)});g.font="11px Georgia,serif";
 const curve=(Ls,m,col,dash,w)=>{g.strokeStyle=col;g.lineWidth=w;g.setLineDash(dash);g.beginPath();for(let k=0;k<=80;k++){const t=k/80,x=X(t*Ls),y=Y(4*m*t*(1-t));k?g.lineTo(x,y):g.moveTo(x,y)}g.stroke();g.setLineDash([]);g.lineWidth=1};
 curve(S.rc.L,S.rc.m_Ed,"#111",[],1.6);if(other)curve(W2.L,W2.m_Ed,"#111",[4,3],1);
 if(cap){g.strokeStyle=BLUE;g.lineWidth=1.4;g.setLineDash([7,3]);g.beginPath();g.moveTo(X(0),Y(S.rc.M_R));g.lineTo(X(S.rc.L),Y(S.rc.M_R));g.stroke();g.setLineDash([]);g.lineWidth=1}
 const lg=[["#111",[],1.6,`m_Ed, ${S.rc.m_Ed.toFixed(1)}`+(other?` (L), ${W2.m_Ed.toFixed(1)} (L_y, dashed)`:"")]];if(cap)lg.push([BLUE,[7,3],1.4,`M_R,RC, ${S.rc.M_R.toFixed(1)}`]);if(wb)lg.push([RED,[],2.5,`M_R,WB of each module, ${wb.M_R.toFixed(1)} at mid-span`]);if(cap&&S.front&&S.front.length)lg.push(["rgba(204,7,30,.35)",[],1,`M_R,WB, ${S.front.length} Pareto designs`]);
 const lw=250,lx=W-Rr-lw,ly=Math.max(top+16,Math.min(Y(.5*Mmax),Y(S.rc.M_R)-lg.length*14-10));g.fillStyle="rgba(255,255,255,.9)";g.fillRect(lx-4,ly-10,lw+4,lg.length*14+8);g.textAlign="left";lg.forEach(([col,d,w,t],k)=>{const y=ly+k*14;g.strokeStyle=col;g.setLineDash(d);g.lineWidth=w;g.beginPath();g.moveTo(lx,y);g.lineTo(lx+20,y);g.stroke();g.setLineDash([]);g.lineWidth=1;g.fillStyle="#222";g.fillText(t,lx+25,y+4)});
 g.textAlign="center";g.fillStyle="#333";nice(0,Lm,6).forEach(v=>{if(v<=Lm+1e-9)g.fillText(fmt(v),X(v),H-14)});g.fillText("y along the span [m]",X(Lm/2),H-2)}
// ---- legend of the roving spacings, the modules along the span and the cross-section of a clicked module
function rowNeed(){const R=D.scene.rows,n=R.length;return R.map((r,j)=>{const t=Math.min(Math.max(.5,j/n),(j+1)/n);return D.info.M_req*4*t*(1-t)})}
function legend3(){const Lg=$("leg3");if(true||!(D&&D.scene&&D.scene.rows)||cur==="rc"||cur==="load"||$("v_mods").checked){Lg.innerHTML="";return}const R=D.scene.mods||D.scene.rows,u=[...new Map(R.map(r=>[r.s,r])).values()].sort((a,b)=>a.s-b.s);
 Lg.innerHTML=u.map(r=>`<span class="sw" style="background:${r.color}"></span><i>s</i><sub>F</sub> = ${r.s} mm`).join("<br>")+`<br><span class="sw" style="background:${D.scene.module.c_W}"></span><i>s</i><sub>W</sub> = ${D.scene.module.s_W} mm`}
function drawMods(){const c=$("mods"),on=$("v_mods").checked&&D&&D.scene&&D.scene.rows&&cur!=="rc"&&cur!=="load"&&cur!=="cuts";c.style.display=on?"block":"none";if(!on)return;const b=c.getBoundingClientRect();if(!b.width)return;const q=window.devicePixelRatio||1;c.width=b.width*q;c.height=b.height*q;const g=c.getContext("2d");g.scale(q,q);
 const W=b.width,H=b.height,S=D.scene,M=S.module,R=S.rows,n=R.length,Ly=R[n-1].y1-R[0].y0,gap=12,L=16,T=Math.max(100,Math.min(130,H*.3)),B=46,sc=Math.min((W-2*L-gap*(n-1))/Ly,(H-T-B)/M.x),need=rowNeed();
 g.font="11px Georgia,serif";g.fillStyle="#222";g.textAlign="left";g.fillText(`one module per row along the span y, plan of its share of the floor: warp rovings of the bottom flange 2e_x on s_F of the row, of the webs and top flanges on s_W = ${M.s_W} mm`,L,T-44);
 let x=L;R.forEach((rw,j)=>{const w=(rw.y1-rw.y0)*sc,h=M.x*sc,tp=T;g.fillStyle="#efefec";g.fillRect(x,tp,w,h);if(M.n_E){g.fillStyle="rgba(194,24,143,.18)";g.fillRect(x,tp+h/2-M.e_x*sc,w,2*M.e_x*sc)}
  const c0=h/2,bw=M.e_x*sc,ln=(sp,col,inBand)=>{g.strokeStyle=col;g.lineWidth=.8;const st=sp*sc;for(let v=st/2;v<h;v+=Math.max(st,1.2)){if((Math.abs(v-c0)<=bw)!==inBand)continue;g.beginPath();g.moveTo(x,tp+v);g.lineTo(x+w,tp+v);g.stroke()}};ln(M.s_W,M.c_W,false);ln(rw.s,rw.color,true);
  g.strokeStyle="#444";g.lineWidth=1;g.strokeRect(x,tp,w,h);g.textAlign="center";g.fillStyle="#222";g.fillText(`row ${j+1}`,x+w/2,tp-24);g.fillStyle=rw.color;const tw=g.measureText(`s_F = ${rw.s} mm`).width;sv(g,x+w/2-tw/2,tp-10,"F",rw.s);g.fillStyle=rw.color;
  const ok=rw.M_R>=need[j]-1e-9;g.fillStyle=ok?"#2a7a2a":RED;g.fillText(`M_R ${rw.M_R.toFixed(1)}`,x+w/2,tp+h+14);g.fillStyle="#555";g.fillText(`req ${need[j].toFixed(1)}`,x+w/2,tp+h+28);x+=w+gap});g.textAlign="left"}
let ROWSEC=null,HL=null;
let HLL=[];const EDG=new Map();
function highlight(os){(HL||[]).forEach(o=>{o.material=o.userData.mat0});HL=null;HLL.forEach(l=>gWB.remove(l));HLL=[];if(os&&!Array.isArray(os))os=[os];if(os&&os.length){const mat=os[0].material.clone();mat.color.set(0xff8c1a);mat.emissive=new THREE.Color(0x6a3000);mat.opacity=1;mat.transparent=false;mat.depthWrite=true;const lm=new THREE.LineBasicMaterial({color:0xd55e00,depthTest:false,transparent:true,opacity:.95});os.forEach(o=>{o.userData.mat0=o.material;o.material=mat;if(!EDG.has(o.geometry))EDG.set(o.geometry,new THREE.EdgesGeometry(o.geometry,25));const l=new THREE.LineSegments(EDG.get(o.geometry),lm);l.matrixAutoUpdate=false;l.matrix.copy(o.matrix);l.renderOrder=6;l.userData.name="hl";gWB.add(l);HLL.push(l)});HL=os}draw3()}
function modRow(o){const u=D.scene.module.y,y=o.matrixAutoUpdate?new THREE.Box3().setFromObject(o).getCenter(new THREE.Vector3()).y-gWB.position.y:o.matrix.elements[13];return Math.max(0,Math.min(2*D.scene.module.n_y,Math.round((y-D.scene.box[1])/(u/2))))}
const ray=new THREE.Raycaster(),mv=new THREE.Vector2();let downAt=null;
el.addEventListener("pointerdown",e=>{downAt=[e.clientX,e.clientY]});
el.addEventListener("pointerup",e=>{if(!downAt||Math.hypot(e.clientX-downAt[0],e.clientY-downAt[1])>4||!D||!D.scene||!D.scene.rows||cur==="rc"||cur==="load"||cur==="cuts")return;const b=el.getBoundingClientRect();mv.set((e.clientX-b.left)/b.width*2-1,-(e.clientY-b.top)/b.height*2+1);ray.setFromCamera(mv,camera);
 const mods=gWB.children.filter(o=>o.isMesh&&o.userData.name!=="cut"&&o.userData.name!=="bear"),hit=ray.intersectObjects(mods,false)[0];if(!hit)return;const kr=modRow(hit.object);highlight(mods.filter(o=>modRow(o)===kr));const bb=new THREE.Box3().setFromObject(hit.object),yc=kr*D.scene.module.y/2;
 api("/row",{i:SEL,y:yc,centred:false}).then(r=>{ROWSEC=r;cutPlane(bb,gWB.position.y+D.scene.box[1]+r.y_cut);$("l_"+cur).textContent=r.title;paint()}).catch(fail)});
let CUT=null;function cutPlane(bb,yw){if(CUT){scene.remove(CUT);CUT.traverse(o=>{if(o.geometry)o.geometry.dispose()});CUT=null}if(bb===null){draw3();return}const B=D.scene.box,px=gWB.position.x,pz=gWB.position.z,Lx=B[3]-B[0],ov=.12*Lx,mz=Math.max(80,.6*(B[5]-B[2])),w=Lx+2*ov,hgt=B[5]-B[2]+2*mz,g=new THREE.PlaneGeometry(w,hgt);
 CUT=new THREE.Mesh(g,new THREE.MeshBasicMaterial({color:0xcc071e,transparent:true,opacity:.32,side:THREE.DoubleSide,depthWrite:false}));CUT.rotation.x=Math.PI/2;CUT.position.set(px+(B[0]+B[3])/2,yw,pz+(B[2]+B[5])/2);
 CUT.add(new THREE.LineSegments(new THREE.EdgesGeometry(g),new THREE.LineBasicMaterial({color:0xcc071e})));scene.add(CUT);draw3()}
function paintCmp(){if(BARS)paintBars();plotSpan("c_span");if(RC)drawSec("c_over",RC.sec,D&&D.info);plotMK("c_cmk");plotLD("c_cld");plotGM("c_cg")}
function sym(g,x,y,base,sub,rest){g.textAlign="left";g.font="italic 12px Georgia,serif";g.fillText(base,x,y);const w=g.measureText(base).width;g.font="9px Georgia,serif";g.fillText(sub,x+w,y+3);const w2=g.measureText(sub).width;g.font="12px Georgia,serif";g.fillText(rest,x+w+w2+1,y);g.font="11px Georgia,serif"}
function sv(g,x,y,sub,v,n){sym(g,x,y,"s",sub,` = ${v} mm`+(n!==undefined&&n!==null?`, ${n} layer${n===1?"":"s"}`:""))}
const HTC="#d2b48c";   // the concrete of h_t on the facets
function htFill(g,ht,X,Y){if(!ht||!ht.length)return;g.fillStyle=HTC;g.strokeStyle="#6e4b26";g.lineWidth=.8;ht.forEach(l=>{g.beginPath();l.forEach((p,i)=>i?g.lineTo(X(p[0]),Y(p[1])):g.moveTo(X(p[0]),Y(p[1])));g.closePath();g.fill();g.stroke()})}
function htDim(g,ht,v,X,Y){if(!ht||!ht.length||!v)return;   // a horizontal dimension across the band: h_t is the extrusion of II and V along x, towards the centre of the module
 const A=l=>{let a=0;for(let i=0;i<l.length-1;i++)a+=l[i][0]*l[i+1][1]-l[i+1][0]*l[i][1];return Math.abs(a/2)},l=ht.slice().sort((a,b)=>A(b)-A(a))[0];
 const zs=l.map(p=>p[1]),zm=(Math.min(...zs)+Math.max(...zs))/2;let xs=[];for(let i=0;i<l.length-1;i++){const [a0,b0]=l[i],[a1,b1]=l[i+1];if((b0-zm)*(b1-zm)<0)xs.push(a0+(zm-b0)/(b1-b0)*(a1-a0))}
 if(xs.length<2)return;const x0=Math.min(...xs),x1=Math.max(...xs),y=Y(zm),p0=X(x0),p1=X(x1),E=18,K=5,right=(x0+x1)/2>0;
 g.strokeStyle="#6e4b26";g.fillStyle="#6e4b26";g.lineWidth=1;g.beginPath();g.moveTo(p0-E,y);g.lineTo(p1+E,y);[p0,p1].forEach(p=>{g.moveTo(p,y-K);g.lineTo(p,y+K)});g.stroke();
 const head=(p,s)=>{g.beginPath();g.moveTo(p,y);g.lineTo(p-s*6,y-2.5);g.lineTo(p-s*6,y+2.5);g.closePath();g.fill()};head(p0,-1);head(p1,1);
 const txt=` = ${v.toFixed(1)}`;g.font="11px Georgia,serif";const w=g.measureText(txt).width+10;sym(g,right?p0-E-4-w:p1+E+4,y+4,"h","t",txt);g.textAlign="left"}
function drawSec(id,rc,wb){const c=$(id),r=c.getBoundingClientRect();if(!r.width)return;const q=window.devicePixelRatio||1;c.width=r.width*q;c.height=r.height*q;const g=c.getContext("2d");g.scale(q,q);const W=r.width,H=r.height,w=wb?wb.width:1000,zs=wb?wb.loops.flat().map(p=>p[1]):[0],zt=Math.max(...zs),zm=Math.max(rc?rc.h:0,zt),LG=wb&&wb.legend?190:0,L=64+LG,Rr=wb&&wb.t_f?104:64,T=38,B=34,sc=Math.min((W-L-Rr)/w,(H-T-B)/zm),cx=L+(W-L-Rr)/2,base=T+(H-T-B+zm*sc)/2,X=x=>cx+x*sc,Y=z=>base-z*sc;g.font="11px Georgia,serif";
 if(wb){g.fillStyle="#dcdcdc";g.strokeStyle="#444";g.lineWidth=.9;wb.loops.forEach(l=>{g.beginPath();l.forEach((p,i)=>i?g.lineTo(X(p[0]),Y(p[1])):g.moveTo(X(p[0]),Y(p[1])));g.closePath();g.fill();g.stroke()});htFill(g,wb.ht,X,Y);layerLines(g,wb.lines,X,Y,1.1);wb.x_r.forEach((x,i)=>{g.fillStyle=wb.col?wb.col[i]:"rgba(204,7,30,.55)";g.beginPath();g.arc(X(x),Y(wb.z_r[i]),wb.col?1.3:.9,0,7);g.fill()});htDim(g,wb.ht,wb.h_t,X,Y)}
 if(rc){g.fillStyle="rgba(0,84,159,.16)";g.strokeStyle=BLUE;g.lineWidth=1.3;g.fillRect(X(-w/2),Y(rc.h),w*sc,rc.h*sc);g.strokeRect(X(-w/2),Y(rc.h),w*sc,rc.h*sc);g.fillStyle=BLUE;for(let u=-w/2+rc.s/2;u<w/2;u+=rc.s){g.beginPath();g.arc(X(u),Y(rc.h-rc.d),Math.max(rc.phi/2*sc,1.3),0,7);g.fill()}}
 const dim=(x0,y0,x1,y1,t,col,tx,ty,al)=>{g.strokeStyle=col;g.fillStyle=col;g.lineWidth=1;g.beginPath();g.moveTo(x0,y0);g.lineTo(x1,y1);const h=x0===x1;[[x0,y0],[x1,y1]].forEach(([a,b])=>{h?(g.moveTo(a-3,b),g.lineTo(a+3,b)):(g.moveTo(a,b-3),g.lineTo(a,b+3))});g.stroke();g.textAlign=al;g.fillText(t,tx,ty)};
 dim(X(-w/2),base+10,X(w/2),base+10,wb?`period 2S_x = ${w.toFixed(0)} mm`:`${w.toFixed(0)} mm of width`,"#222",cx,base+24,"center");
 if(rc)dim(X(w/2)+10,Y(0),X(w/2)+10,Y(rc.h),`h = ${rc.h.toFixed(0)}`,BLUE,X(w/2)+15,Y(rc.h/2)+4,"left");
 if(wb)dim(X(-w/2)-10,Y(0),X(-w/2)-10,Y(zt),`L_z = ${zt.toFixed(0)}`,"#222",X(-w/2)-14,Y(zt/2)+4,"right");
 if(wb&&wb.t_f){const zl=Math.min(...zs),xb=Math.max(...wb.loops.flat().filter(p=>p[1]<=zl+1e-6).map(p=>p[0])),xh=X(w/2)+(rc?44:10);dim(xh,Y(zt-wb.t_f),xh,Y(zt),`h = ${wb.h.toFixed(0)}`,"#222",xh+5,Y(zt-wb.t_f/2)+4,"left");dim(X(xb)+8,Y(zl),X(xb)+8,Y(zl+wb.t_s),`h + h_e = ${wb.t_s.toFixed(0)}`,"#222",X(xb)+13,Y(zl+wb.t_s/2)+4,"left")}
 if(wb&&wb.legend){const dy=Math.min(20,(H-40)/(wb.legend.length+(wb.t_V?1:0)+(wb.h_t?1:0)));wb.legend.forEach(([col,sub,v,own,n],k)=>{const y=34+k*dy;g.fillStyle=col;g.beginPath();g.arc(13,y-4,own?5.5:4,0,7);g.fill();if(own){g.strokeStyle="#111";g.lineWidth=1.2;g.stroke()}g.fillStyle=own?"#000":"#555";sv(g,22,y,sub,v,n)});if(wb.t_V){const y=34+wb.legend.length*dy;g.fillStyle="#555";sym(g,22,y,"t","V",` = ${wb.t_V.toFixed(1)} mm, thinnest facet`);if(wb.h_t){g.fillStyle=HTC;g.fillRect(8,y+dy-9,10,8);g.fillStyle="#555";sym(g,22,y+dy,"h","t",` = ${wb.h_t.toFixed(1)} mm along x, facets II, V`)}}}
 g.fillStyle="#222";g.textAlign="left";g.fillText(wb&&!rc?(wb.title||`section at mid-span, rovings coloured by their spacing`):wb?`RC slab blue, Ø${rc.phi.toFixed(0)}/${rc.s.toFixed(0)}. Waterbomb grey, facets h = ${wb.h.toFixed(0)}, rovings red`:`Ø${rc.phi.toFixed(0)}/${rc.s.toFixed(0)}, d = ${rc.d.toFixed(0)} mm`,L,30)}
// ---- one design
function labelCmp(){if(!$("l_cmp"))return;$("l_cmp").textContent=(RC?"RC, "+RC.title:"")+(D&&D.info?"  |  waterbomb, "+D.info.title:"")}
// ---- cuts of the selected waterbomb: top view, M diagram, the section of every cut
function webMid(loops){const zs=loops.flat().map(p=>p[1]),zm=(Math.min(...zs)+Math.max(...zs))/2,xs=[];loops.forEach(l=>l.forEach((p,i)=>{const q=l[(i+1)%l.length];if((p[1]-zm)*(q[1]-zm)<0)xs.push(p[0]+(zm-p[1])*(q[0]-p[0])/(q[1]-p[1]))}));const R=xs.filter(x=>x>0).sort((a,b)=>a-b);return R.length>=2?[(R[0]+R[1])/2,zm]:null}
function tvMark(g,wb,X,Y,dx,dy,txt){const m=webMid(wb.loops);if(!m)return;const px=X(m[0]),py=Y(m[1]);g.strokeStyle="#111";g.fillStyle="#111";g.lineWidth=.9;g.beginPath();g.moveTo(px+dx,py+dy);g.lineTo(px,py);g.stroke();g.beginPath();g.arc(px,py,2.2,0,7);g.fill();g.textAlign="left";g.font="bold 11px Georgia,serif";g.fillText(txt,px+dx+3,py+dy+4);g.font="11px Georgia,serif"}
function layerLines(g,L,X,Y,lw){(L||[]).forEach(l=>{g.strokeStyle=l.color;g.lineWidth=lw;g.beginPath();const v=l.xz;for(let i=0;i<v.length;i+=4){g.moveTo(X(v[i]),Y(v[i+1]));g.lineTo(X(v[i+2]),Y(v[i+3]))}g.stroke()})}
let CUTS=null,CSEL=null,CMOD=null,PG=null,CELLS=[],PLANHIT=[],M3=null,M3K=null;
function loadMod3(){if(!CUTS||CSEL===null)return;const key=CUTS.i+"|"+CSEL;if(M3K===key)return;M3K=key;$("l_cuts").textContent="the module in 3D ...";api("/module3d",{i:CUTS.i,k:CSEL}).then(r=>{if(M3K!==key)return;M3=r;fill(gMOD,r);$("l_cuts").textContent=r.title+". Drag to turn, wheel to zoom";if(cur==="cuts")scene3()}).catch(fail)}
let CMPS=[],CMPD=null,CMPT=null,CMPU=false;
function cmpBar(){$("ru_cmpn").textContent=CMPS.length>6?`${CMPS.length} runs ticked, A to ${String.fromCharCode(64+CMPS.length)}`:CMPS.length?`${CMPS.length} ticked: `+CMPS.map((id,j)=>String.fromCharCode(65+j)+" "+rname(id)).join(", "):"tick runs to compare them";$("ru_cmp").disabled=CMPS.length<2}
let PJS=null;
function plotlyTag(){if(!PJS)PJS=window.parent.__slab_http?Promise.resolve(`<script src="${window.parent.location.origin}/plotly.min.js"><\/script>`):api("/plotlyjs",{}).then(r=>`<script>${r.js}<\/script>`).catch(e=>{PJS=null;throw e});return PJS}
function buildCmp(){const ids=CMPS.slice(),rc=$("rc_slab").checked,key=ids.join("|")+"|"+rc;CMPD=key;clearTimeout(CMPT);$("rc_figs").innerHTML="";$("rc_names").innerHTML="";
 const ask=()=>api("/compare_runs",{ids,rc}).then(r=>{if(CMPD!==key)return;if(r.state==="running"){$("rc_state").textContent=`building the comparison of ${ids.length} runs ... ${Math.round(r.seconds)} s (a run read for the first time takes a few seconds)`;CMPT=setTimeout(ask,1500);return}
  $("rc_state").textContent=r.head||`${ids.length} runs, A is the reference of the changes`;
  $("rc_names").innerHTML=r.names.map((n,j)=>`<div><span style="display:inline-block;width:12px;height:12px;background:${r.cols[j]};margin-right:6px;vertical-align:middle"></span>${n}</div>`).join("");
  $("rc_figs").innerHTML=r.figs.map(f=>`<section class="cfig"><h3>${f.title}</h3><img src="data:image/svg+xml;base64,${f.png}"></section>`).join("")+`<section class="cfig"><h3>${r.figs.length+1}  Design resistance at mid-span, embodied carbon and material cost in 3-D, every design of the Pareto front</h3><iframe id="rc_3d"></iframe></section><section class="cfig"><h3>${r.figs.length+2}  Numbers</h3><div style="overflow:auto">${r.table}</div></section>`;
  plotlyTag().then(t=>{if(CMPD===key)$("rc_3d").srcdoc=r.plot3d.replace("<head>","<head>"+t)}).catch(fail)}).catch(e=>{CMPD=null;$("rc_state").textContent="";fail(e)});
 ask()}
function loadCuts(){if(SEL===null||SEL===undefined)return;if(CUTS&&CUTS.i===SEL){paintCuts();return}cuTitle("computing the cuts ...");const my=SEL;api("/cuts",{i:SEL}).then(r=>{if(my!==SEL)return;CUTS=r;CSEL=r.n_y;CMOD=null;paintCuts()}).catch(fail)}
function cuTitle(t){const e=$("cu_title");if(e.dataset.t!==t){e.dataset.t=t;e.textContent=t}}
function paintCuts(){if(!CUTS||cur!=="cuts")return;cuTitle(CUTS.title);loadMod3();plotPlan();plotMcut();plotSecs();const c=CUTS.cuts.find(q=>q.k===CSEL);if(c)drawSec("c_cut1",null,Object.assign({},c,{h:CUTS.h,title:`module i = ${c.k}, ${1+c.n_E} layer${c.n_E?"s":""}: `+(c.need>0?`M_R ${c.M_R.toFixed(1)} ${c.M_R>=c.need-1e-9?"≥":"<"} m_Ed ${c.need.toFixed(1)}`:`M_R ${c.M_R.toFixed(1)}, m_Ed 0`)}))}
function cv(id){const c=$(id),r=c.getBoundingClientRect();if(!r.width)return null;const q=window.devicePixelRatio||1;c.width=r.width*q;c.height=r.height*q;const g=c.getContext("2d");g.scale(q,q);g.font="11px Georgia,serif";return [g,r.width,r.height]}
function plotPlan(){const o=cv("c_plan");if(!o)return;const [g,W,H]=o,C=CUTS,b=C.box,Ly=b[4]-b[1],Lx=b[3]-b[0],L=100,R=70,T=80,B=70,k=Math.min((W-L-R)/Ly,(H-T-B)/Lx),X=y=>L+(y-b[1])*k,Yp=x=>T+(b[3]-x)*k,half=Ly/(2*C.n_y),GREEN="#2a7a2a";PG={L,k};PLANHIT=[];
 const xl=X(b[1]),xr=X(b[4]),yt=Yp(b[3]),yb=Yp(b[0]);g.fillStyle="#222";g.textAlign="left";g.fillText("top view, span y from left to right: click a module",L,13);
 const all=[];C.plan.forEach(t=>t.inst.forEach(m=>{const kk=Math.max(0,Math.min(2*C.n_y,Math.round((m[5]-b[1])/half))),P=(u,v)=>[X(m[2]*u+m[3]*v+m[5]),Yp(m[0]*u+m[1]*v+m[4])];all.push({t,kk,P,c:[X(m[5]),Yp(m[4])]})}));
 const drawMod=(q,on)=>{const t=q.t;g.beginPath();t.loops.forEach(l=>{for(let i=0;i<l.length;i+=2){const [px,py]=q.P(l[i],l[i+1]);i?g.lineTo(px,py):g.moveTo(px,py)}g.closePath()});g.fillStyle=on?"rgba(255,160,70,.42)":"rgba(225,225,222,.45)";g.fill("evenodd");g.strokeStyle=on?"#d55e00":"#222";g.lineWidth=on?1.8:.7;g.stroke();
  g.strokeStyle=on?"#b04a00":"#888";g.lineWidth=on?.7:.4;g.beginPath();const e=t.edges;for(let i=0;i<e.length;i+=4){const p=q.P(e[i],e[i+1]),r=q.P(e[i+2],e[i+3]);g.moveTo(p[0],p[1]);g.lineTo(r[0],r[1])}g.stroke()};
 all.filter(q=>q.kk!==CSEL).forEach(q=>drawMod(q,false));all.filter(q=>q.kk===CSEL).forEach(q=>drawMod(q,true));
 all.forEach(q=>{const l0=q.t.loops[0],poly=[];for(let i=0;i<l0.length;i+=2)poly.push(q.P(l0[i],l0[i+1]));PLANHIT.push({k:q.kk,poly,c:q.c})});
 g.strokeStyle="#00549f";g.lineWidth=.8;g.setLineDash([6,4]);g.beginPath();for(let j=1;j<C.n_y;j++){const x=X(b[1]+j*Ly/C.n_y);g.moveTo(x,yt);g.lineTo(x,yb)}for(let j=1;j<C.n_x;j++){const y=Yp(b[0]+j*Lx/C.n_x);g.moveTo(xl,y);g.lineTo(xr,y)}g.stroke();g.setLineDash([]);
 // cuts, past the outline
 g.textAlign="center";C.cuts.forEach(c=>{const x=X(b[1]+c.y),on=c.k===CSEL;g.strokeStyle=on?RED:"rgba(204,7,30,.6)";g.lineWidth=on?2.4:1;g.beginPath();g.moveTo(x,yt-16);g.lineTo(x,yb+16);g.stroke();g.fillStyle=RED;g.font=on?"bold 12px Georgia,serif":"11px Georgia,serif";g.fillText(`${c.k}`,x,yt-20)});g.font="11px Georgia,serif";
 g.fillStyle="#222";g.textAlign="right";g.fillText("i",xl-8,yt-20);
 // free edges x = 0 and x = L_x
 g.strokeStyle=GREEN;g.lineWidth=3;g.beginPath();g.moveTo(xl,yt);g.lineTo(xr,yt);g.moveTo(xl,yb);g.lineTo(xr,yb);g.stroke();g.lineWidth=1;
 const tag=(t,x,y,col)=>{g.font="bold 11px Georgia,serif";const w=g.measureText(t).width+8;g.fillStyle="#fff";g.fillRect(x-w/2,y-10,w,14);g.fillStyle=col;g.textAlign="center";g.fillText(t,x,y);g.font="11px Georgia,serif"};
 tag("free edge",X(b[1]+Ly*.5),yt-38,GREEN);tag("free edge",X(b[1]+Ly*.5),yb+32,GREEN);
 // supports y = 0 (pin) and y = L_y (roller): the line support with its hatch on the outside
 const sup=(x,o,roll)=>{g.strokeStyle="#111";g.lineWidth=2.4;g.beginPath();g.moveTo(x+o*5,yt);g.lineTo(x+o*5,yb);g.stroke();g.lineWidth=.8;g.beginPath();for(let y=yt;y<=yb;y+=7){g.moveTo(x+o*5,y);g.lineTo(x+o*12,y+6)}if(roll){g.moveTo(x+o*15,yt);g.lineTo(x+o*15,yb)}g.stroke();
  g.save();g.translate(x+o*(roll?24:20),(yt+yb)/2);g.rotate(o<0?-Math.PI/2:Math.PI/2);g.font="bold 11px Georgia,serif";g.fillStyle="#111";g.textAlign="center";g.fillText(roll?"support, roller":"support, pin",0,4);g.restore()};
 sup(xl,-1,false);sup(xr,1,true);
 // dimensions
 const dimH=(x0,x1,y,t)=>{g.strokeStyle="#222";g.lineWidth=.8;g.beginPath();g.moveTo(x0,y);g.lineTo(x1,y);[x0,x1].forEach(x=>{g.moveTo(x,y-5);g.lineTo(x,y+5);g.moveTo(x-3,y+3);g.lineTo(x+3,y-3)});g.stroke();g.fillStyle="#222";g.textAlign="center";g.fillText(t,(x0+x1)/2,y+14)};
 const dimV=(y0,y1,x,t)=>{g.strokeStyle="#222";g.lineWidth=.8;g.beginPath();g.moveTo(x,y0);g.lineTo(x,y1);[y0,y1].forEach(y=>{g.moveTo(x-5,y);g.lineTo(x+5,y);g.moveTo(x-3,y+3);g.lineTo(x+3,y-3)});g.stroke();g.save();g.translate(x-8,(y0+y1)/2);g.rotate(-Math.PI/2);g.fillStyle="#222";g.textAlign="center";g.fillText(t,0,0);g.restore()};
 const u=Ly/C.n_y;dimH(xl,xr,yb+48,`L_y = ${Ly.toFixed(0)} mm, span`);dimH(xl,X(b[1]+u),yt-58,`2S_y = ${u.toFixed(0)}`);dimV(yt,yb,xl-46,`L_x = ${Lx.toFixed(0)} mm`);dimV(yb-Lx/C.n_x*k,yb,xl-30,`2S_x = ${(Lx/C.n_x).toFixed(0)}`)}
function plotMcut(){const o=cv("c_mcut");if(!o||!PG)return;const [g,W,H]=o,C=CUTS,X=y=>PG.L+y*PG.k,T=30,B=36,Mmax=1.15*Math.max(C.m_Ed,C.M_RC,...C.cuts.map(c=>c.M_R)),Mmin=Math.min(0,...C.cuts.map(c=>c.M_R)),Y=m=>T+(m-Mmin)/(Mmax-Mmin)*(H-T-B);
 g.fillStyle="#222";g.textAlign="left";g.fillText("M [kN m/m] downwards: black m_Ed, red M_R,WB of each module, blue dashed M_R,RC, both with their own weight, dot m_Ed at the cut",PG.L,13);
 C.cuts.forEach(c=>{const ok=c.need<=0||c.M_R>=c.need-1e-9;g.fillStyle=ok?"rgba(42,122,42,.13)":"rgba(204,7,30,.22)";g.fillRect(X(c.y0),Y(0),X(c.y1)-X(c.y0),Y(c.M_R)-Y(0));g.strokeStyle=RED;g.lineWidth=c.k===CSEL?3:2;g.beginPath();g.moveTo(X(c.y0),Y(c.M_R));g.lineTo(X(c.y1),Y(c.M_R));g.stroke()});
 g.strokeStyle=BLUE;g.lineWidth=1.6;g.setLineDash([7,4]);g.beginPath();g.moveTo(X(0),Y(C.M_RC));g.lineTo(X(C.L_RC),Y(C.M_RC));g.stroke();g.setLineDash([]);g.fillStyle=BLUE;g.textAlign="left";g.fillText(`M_R,RC = ${C.M_RC.toFixed(1)}`,X(0)+4,Y(C.M_RC)+13);
 g.strokeStyle="#111";g.lineWidth=1.6;g.beginPath();for(let s=0;s<=100;s++){const y=s/100*C.L_y,m=C.m_Ed*4*(y/C.L_y)*(1-y/C.L_y);s?g.lineTo(X(y),Y(m)):g.moveTo(X(y),Y(m))}g.stroke();
 g.strokeStyle="#111";g.lineWidth=1;g.beginPath();g.moveTo(X(0),Y(0));g.lineTo(X(C.L_y),Y(0));g.stroke();[[0,false],[C.L_y,true]].forEach(([y,roll])=>{const x=X(y),z=Y(0);g.fillStyle="#fff";g.beginPath();g.moveTo(x,z);g.lineTo(x-6,z-11);g.lineTo(x+6,z-11);g.closePath();g.fill();g.stroke()});
 C.cuts.forEach(c=>{const x=X(c.y),on=c.k===CSEL,ok=c.need<=0||c.M_R>=c.need-1e-9;g.strokeStyle=on?RED:"rgba(204,7,30,.35)";g.lineWidth=on?1.6:.8;g.setLineDash([3,3]);g.beginPath();g.moveTo(x,T-4);g.lineTo(x,H-B);g.stroke();g.setLineDash([]);g.fillStyle=ok?"#2a7a2a":RED;g.beginPath();g.arc(x,Y(c.need),on?4:2.8,0,7);g.fill();
  if(on){g.fillStyle="#222";g.textAlign=x>W*.6?"right":"left";g.fillText(c.need>0?`i = ${c.k}: M_R ${c.M_R.toFixed(1)} ${ok?"≥":"<"} m_Ed ${c.need.toFixed(1)}`:`i = ${c.k}: on the support, m_Ed = 0`,x+(x>W*.6?-6:6),T+8)}});
 g.fillStyle="#333";g.strokeStyle="#888";g.textAlign="right";nice(Mmin,Mmax,4).forEach(v=>{g.fillText(fmt(v),PG.L-6,Y(v)+3);g.beginPath();g.moveTo(PG.L-3,Y(v));g.lineTo(PG.L,Y(v));g.stroke()});
 g.textAlign="center";nice(0,C.L_y,6).forEach(v=>{g.fillText(fmt(v),X(v),H-B+16)});g.fillText("y [mm]",X(C.L_y/2),H-6)}
function cutTwin(C,c){const k=2*C.n_y-c.k,q=C.cuts.find(x=>x.k===k),eq=(a,b)=>Math.abs(a-b)<=1e-6*Math.max(1,Math.abs(a));return q&&k!==c.k&&q.s_F===c.s_F&&q.n_E===c.n_E&&q.full===c.full&&eq(q.M_R,c.M_R)&&eq(q.need,c.need)?q:null}
function plotSecs(){const o=cv("c_cuts");if(!o)return;const [g,W,H]=o,C=CUTS,CS=C.cuts.filter(c=>c.k<=C.n_y||!cutTwin(C,c)),N=CS.length,w=C.cuts[0].width,zs=C.cuts.flatMap(c=>c.loops.flat().map(p=>p[1])),z0=Math.min(...zs),zt=Math.max(...zs)-z0,TOP=22,LH=43,pad=10;
 let best=null;for(let cols=1;cols<=N;cols++){const rows=Math.ceil(N/cols),cw=(W-pad)/cols,ch=(H-TOP)/rows,s=Math.min((cw-2*pad)/w,(ch-LH-pad)/zt);if(!best||s>best.s)best={cols,rows,cw,ch,s}}
 const {cols,cw,ch,s}=best;CELLS=[];const legs=new Map();C.cuts.forEach(c=>(c.legend||[]).forEach(([col,sub,v])=>legs.set(col,v)));
 g.fillStyle="#222";g.textAlign="left";g.fillText("mid-span cut of every module i, each once: module 2n - i is the mirror of module i; click one for its values",pad,14);
 CS.forEach((c,n)=>{const ox=pad/2+(n%cols)*cw,oy=TOP+Math.floor(n/cols)*ch,cx=ox+cw/2,base=oy+LH+(ch-LH-pad+zt*s)/2,X=x=>cx+x*s,Y=z=>base-(z-z0)*s,tw=cutTwin(C,c),on=c.k===CSEL||(!!tw&&tw.k===CSEL&&c.k<tw.k),ok=c.need<=0||c.M_R>=c.need-1e-9;CELLS.push([ox,oy,cw,ch,c.k]);
  g.strokeStyle=on?RED:"#e2e2e0";g.lineWidth=on?1.6:1;g.strokeRect(ox+2,oy+2,cw-4,ch-4);
  g.beginPath();[...c.loops,...(c.holes||[])].forEach(l=>{l.forEach((p,i)=>i?g.lineTo(X(p[0]),Y(p[1])):g.moveTo(X(p[0]),Y(p[1])));g.closePath()});g.fillStyle="#dcdcdc";g.fill("evenodd");g.strokeStyle="#444";g.lineWidth=.8;g.stroke();htFill(g,c.ht,X,Y);
  layerLines(g,c.lines,X,Y,Math.max(.8,Math.min(1.6,s*2)));const rr=Math.max(.7,Math.min(1.6,s*1.4));c.x_r.forEach((x,i)=>{g.fillStyle=c.col[i];g.beginPath();g.arc(X(x),Y(c.z_r[i]),rr,0,7);g.fill()});
  g.textAlign="left";g.fillStyle=on?RED:"#222";g.font=on?"bold 11px Georgia,serif":"11px Georgia,serif";g.fillText(`i = ${c.k}${tw&&tw.k>c.k?", "+tw.k:""}: ${1+c.n_E} layer${c.n_E?"s":""}`,ox+8,oy+15);g.font="11px Georgia,serif";
  const rt=c.need>0?c.M_R/c.need:Infinity,inb=c.need<=0||(ok&&rt<=1+C.m_over+1e-9);g.fillStyle=inb?"#2a7a2a":ok?"#b26a00":RED;g.fillText(c.need>0?`M_R ${c.M_R.toFixed(1)} ${ok?"≥":"<"} m_Ed ${c.need.toFixed(1)}`:`M_R ${c.M_R.toFixed(1)}, m_Ed 0`,ox+8,oy+28);if(c.t_V){g.fillStyle="#222";sym(g,ox+8,oy+41,"t","V",` = ${c.t_V.toFixed(1)} mm`+(c.h_t?`, h_t ${c.h_t.toFixed(1)}`:""))}})}
function cutAt(e){const r=e.target.getBoundingClientRect(),y=(e.clientX-r.left-PG.L)/PG.k;let k=null,d=1e18;CUTS.cuts.forEach(c=>{const v=Math.abs(c.y-y);if(v<d){d=v;k=c.k}});return k}
function inPoly(x,y,P){let c=false;for(let i=0,j=P.length-1;i<P.length;j=i++){const [xi,yi]=P[i],[xj,yj]=P[j];if((yi>y)!==(yj>y)&&x<(xj-xi)*(y-yi)/(yj-yi)+xi)c=!c}return c}
$("c_plan").onclick=e=>{if(!CUTS||!PG)return;const r=e.target.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top,hs=PLANHIT.filter(q=>inPoly(x,y,q.poly)),h=hs.sort((p,q)=>Math.hypot(x-p.c[0],y-p.c[1])-Math.hypot(x-q.c[0],y-q.c[1]))[0];if(h){CMOD=null;CSEL=h.k}else{CMOD=null;CSEL=cutAt(e)}paintCuts()};
$("c_mcut").onclick=e=>{if(!CUTS||!PG)return;CMOD=null;CSEL=cutAt(e);paintCuts()};
$("c_cuts").onclick=e=>{if(!CUTS)return;const r=e.target.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top,c=CELLS.find(([ox,oy,cw,ch])=>x>=ox&&x<ox+cw&&y>=oy&&y<oy+ch);if(c){CMOD=null;CSEL=c[4];paintCuts()}};
function setDesign(r){busy(false);SPAN=null;ROWSEC=null;HL=null;HLL=[];EDG.clear();if(typeof cutPlane==="function")cutPlane(null);if(r.missing){$("sp_rules").innerHTML="<div class='warn'>"+r.missing+"</div>";["sp_module","sp_vs"].forEach(i=>$(i).innerHTML="");return}D=r;SEL=r.i;markSel();fill(gWB,r.scene);dimsWB(r);const q=r.info;$("sp_rules").innerHTML=q.rules;$("sp_module").innerHTML=q.module;$("sp_vs").innerHTML=q.vs;$("l_space").textContent=q.title;labelCmp();Object.entries(r.v).forEach(([k,v])=>{const f=$("i_"+k);if(f)f.value=String(v)});if(cur==="cmp")cmp();if(cur==="load")loadAct();if(cur==="cuts")loadCuts();loadSpan();scene3();paint()}
function pick(body){const my=++seq;$("msg").textContent="";return api("/design",body).then(r=>{if(my===seq)setDesign(r)}).catch(e=>{busy(false);fail(e)})}
function busy(on){["c_sec","c_mk","c_ld","v_space"].forEach(id=>{const e=$(id);if(e)e.style.opacity=on?.35:""})}
function choose(b){SEL=b;space();listDesigns();markSel();busy(true);$("l_space").textContent="building the assembly ...";api("/span",{i:b}).then(r=>{if(SEL===b){SPAN=r;if(cur==="space")plotSpan("c_span")}}).catch(()=>{});pick({i:b})}
function paintWB(){if(!D)return;const q=D.info;drawSec("c_sec",null,ROWSEC||q);plotSpan("c_span");plotMK("c_mk");plotLD("c_ld")}
let FSP=null;function loadSpan(){if(SEL===null)return;api("/span",{i:SEL}).then(r=>{SPAN=r;if($("sp_paretoM").checked)return loadFront();paint()}).catch(fail)}
function loadFront(){const ids=(FRONT||[]).filter(i=>i!==SEL);return api("/spans",{ids}).then(r=>{FSP=r;paint()}).catch(fail)}
$("sp_paretoM").onchange=()=>{FSP=null;if($("sp_paretoM").checked)loadFront();else paint()};
// ---- design space
const AX={M_R:"M_R [kN m/m]",gwp:"kg CO2-eq per m² of slab",cost:"EUR per m² of slab",w:"w [mm]",M_ratio:"M_R / m_Ed",w_ratio:"w / w_RC",t_eq:"t_eq [mm]",kg:"module [kg]",t_cast:"t_cast that holds the layers [mm]",t_V:"thinnest facet t_V [mm]",LM_x:"module length L^M_x [mm]",LM_y:"module width L^M_y [mm]",LM_z:"module depth L^M_z [mm]"};
const LIM=()=>INIT.limits,tOk=i=>INIT.points.t_V[i]>=INIT.points.t_cast[i]&&INIT.points.h[i]+INIT.points.e_h[i]>=INIT.points.t_cast_e[i],dimOk=i=>{const p=INIT.points,l=LIM();return p.LM_x[i]<=l.x&&p.LM_y[i]<=l.y&&p.LM_z[i]<=l.z&&p.h[i]<=l.h+1e-9&&p.h[i]>=l.h_min-1e-9&&p.e_h[i]<=l.e_h+1e-9&&p.e_h[i]>=l.e_h_min-1e-9&&p.L_z[i]>=l.lz_min-1e-9&&p.L_z[i]<=l.lz_max+1e-9&&p.e_x[i]>=l.ex_min&&p.e_x[i]<=l.ex_max&&Math.abs(p.L_x[i]/l.Lx-1)<=l.tol+1e-9&&Math.abs(p.L_y[i]/l.Ly-1)<=l.toly+1e-9},kgOk=i=>INIT.points.kg[i]<=LIM().kg,unitOk=i=>{const p=INIT.points,l=LIM();return p.n_x[i]>=l.units&&p.n_y[i]>=l.units&&p.n_x[i]<=l.nx_max&&p.n_y[i]<=l.ny_max};
function okPoint(i){const p=INIT.points,m=$("r_scheme").value;return(m==="all"||(m==="strip"?p.n_E[i]>0:p.n_E[i]===0))&&(!$("r_M").checked||p.M_ok[i])&&(!$("r_s").checked||p.serv_ok[i])&&(!$("r_t").checked||tOk(i))&&(!$("r_dim").checked||dimOk(i))&&(!$("r_kg").checked||kgOk(i))&&(!$("r_units").checked||unitOk(i))}
let MAP=null,FRONT=[];const MAXIMISE=new Set(["M_R","M_ratio"]);
function paretoOf(S,kx,ky){const P=INIT.points,sx=MAXIMISE.has(kx)?-1:1,sy=MAXIMISE.has(ky)?-1:1,o=S.slice().sort((a,b)=>sx*(P[kx][a]-P[kx][b])||sy*(P[ky][a]-P[ky][b]));let best=Infinity;const f=[];o.forEach(i=>{const v=sy*P[ky][i];if(v<best){best=v;f.push(i)}});return f}
function space(){if(!INIT)return;const c=$("c_space"),r=c.getBoundingClientRect(),q=window.devicePixelRatio||1;c.width=Math.max(10,r.width*q);c.height=Math.max(10,r.height*q);const g=c.getContext("2d");g.scale(q,q);const W=r.width,H=r.height,L=46,Rr=10,T=18,B=34,P=INIT.points,kx=$("ax_x").value,ky=$("ax_y").value;
 const wAx=["w","w_ratio"].includes(kx)||["w","w_ratio"].includes(ky),shown=[];for(let i=0;i<P.gwp.length;i++)if(okPoint(i)&&!(wAx&&P.w[i]>=9999))shown.push(i);FRONT=paretoOf(shown,kx,ky);const lim=a=>{const u=(shown.length?shown:a.map((_,i)=>i)).map(i=>a[i]).sort((p,q)=>p-q),hi=u[Math.floor((u.length-1)*.995)];return[Math.min(0,u[0]),hi*1.06]};let[x0,x1]=lim(P[kx]),[y0,y1]=lim(P[ky]);if(RCP[kx]!==undefined)x1=Math.max(x1,RCP[kx]*1.15);if(RCP[ky]!==undefined)y1=Math.max(y1,RCP[ky]*1.15);if(VIEW)[x0,x1,y0,y1]=VIEW;const X=v=>L+(v-x0)/(x1-x0)*(W-L-Rr),Y=v=>H-B-(v-y0)/(y1-y0)*(H-B-T);MAP={X,Y,L,T,W,H,B,Rr,x0,x1,y0,y1};
 g.font="10px Georgia,serif";g.strokeStyle="#ccc";g.fillStyle="#333";g.lineWidth=.6;nice(x0,x1,5).forEach(v=>{g.beginPath();g.moveTo(X(v),T);g.lineTo(X(v),H-B);g.stroke();g.textAlign="center";g.fillText(fmt(v),X(v),H-B+12)});nice(y0,y1,5).forEach(v=>{g.beginPath();g.moveTo(L,Y(v));g.lineTo(W-Rr,Y(v));g.stroke();g.textAlign="right";g.fillText(fmt(v),L-5,Y(v)+3)});g.textAlign="center";g.fillText(AX[kx],L+(W-L-Rr)/2,H-6);g.save();g.translate(11,T+(H-B-T)/2);g.rotate(-Math.PI/2);g.fillText(AX[ky],0,0);g.restore();
 g.save();g.beginPath();g.rect(L,T,W-L-Rr,H-B-T);g.clip();g.fillStyle="#e2e5e8";for(let i=0;i<P.gwp.length;i++)if(!okPoint(i))g.fillRect(X(P[kx][i])-.75,Y(P[ky][i])-.75,1.5,1.5);
 g.fillStyle=RED;shown.forEach(i=>{g.beginPath();g.arc(X(P[kx][i]),Y(P[ky][i]),2.6,0,7);g.fill()});
 g.strokeStyle="#000";g.lineWidth=1.4;g.beginPath();FRONT.forEach((i,k)=>{const a=X(P[kx][i]),b=Y(P[ky][i]);k?g.lineTo(a,b):g.moveTo(a,b)});g.stroke();g.fillStyle=RED;FRONT.forEach(i=>{g.beginPath();g.arc(X(P[kx][i]),Y(P[ky][i]),4.2,0,7);g.fill();g.stroke()});
 if(RCP[kx]!==undefined&&RCP[ky]!==undefined){g.fillStyle=BLUE;g.fillRect(X(RCP[kx])-5,Y(RCP[ky])-5,10,10);g.fillStyle="#000";g.textAlign="left";g.fillText("RC slab",X(RCP[kx])+8,Y(RCP[ky])+3)}
 if(SEL!==null){g.strokeStyle=ORANGE;g.lineWidth=2.4;g.beginPath();g.arc(X(P[kx][SEL]),Y(P[ky][SEL]),8,0,7);g.stroke()}g.restore();
 SHOWN=shown;const C=INIT.counts;$("sp_count").innerHTML=`<b>${FRONT.length}</b> on the front of ${shown.length}. RC: M_R ${RCP.M_R.toFixed(1)} kN m/m, w ${RCP.w.toFixed(1)} mm, ${RCP.gwp.toFixed(0)} kg CO2-eq/m². Manufacturing rules ${C.n_make}, with w ≤ RC ${C.n_make_w}, with m_Ed ≤ M_R ≤ (1 + m_over) m_Ed ${C.n_make_M}. `+(C.n_equivalent?`<b style="color:#2a7a2a">${C.n_equivalent} equivalent</b>`:`<b style="color:${RED}">No equivalent</b>`)}
let RCP={},SHOWN=[];let VIEW=null,PANNED=false;
function nearest(e){if(!MAP)return-1;const r=$("c_space").getBoundingClientRect(),mx=e.clientX-r.left,my=e.clientY-r.top,P=INIT.points,kx=$("ax_x").value,ky=$("ax_y").value;let b=-1,d=196;SHOWN.forEach(i=>{const u=MAP.X(P[kx][i])-mx,v=MAP.Y(P[ky][i])-my,q=u*u+v*v;if(q<d){d=q;b=i}});return b}
$("c_space").onclick=e=>{if(PANNED){PANNED=false;return}const b=nearest(e);if(b<0){$("sp_title").textContent="Click on a red dot";return}$("sp_title").textContent="";choose(b)};
$("c_space").onmousemove=e=>{const b=nearest(e),t=$("tip"),c=$("c_space");if(b<0){t.style.display="none";c.style.cursor="crosshair";return}const P=INIT.points,r=c.getBoundingClientRect();c.style.cursor="pointer";t.textContent=`L_z ${P.L_z[b]}, h ${P.h[b]}, n_L ${P.n_L[b]}, n_E ${P.n_E[b]}, h_e ${P.e_h[b]}, A_f ${P.A_f[b]}, s_F ${P.s_F[b]}, s_W ${P.s_W[b]}, e_x ${P.e_x[b]}, ${P.L_x[b]} x ${P.L_y[b]}, γ ${P.gamma[b]}, ${P.n_x[b]} x ${P.n_y[b]}, M_R ${P.M_R[b].toFixed(1)}, ${P.gwp[b].toFixed(0)} kg CO2-eq/m², ${P.cost[b].toFixed(0)} EUR/m²`;t.style.display="block";const x=e.clientX-r.left;t.style.left=(x>r.width*.55?x-t.offsetWidth-10:x+12)+"px";t.style.top=Math.max(18,e.clientY-r.top-24)+"px"};
$("c_space").onmouseleave=()=>{$("tip").style.display="none"};
$("c_space").addEventListener("wheel",e=>{e.preventDefault();if(!MAP)return;const r=$("c_space").getBoundingClientRect(),m=MAP,fx=(e.clientX-r.left-m.L)/(m.W-m.L-m.Rr),fy=(m.H-m.B-(e.clientY-r.top))/(m.H-m.B-m.T),k=Math.pow(1.0018,e.deltaY),cx=m.x0+fx*(m.x1-m.x0),cy=m.y0+fy*(m.y1-m.y0);VIEW=[cx-(cx-m.x0)*k,cx+(m.x1-cx)*k,cy-(cy-m.y0)*k,cy+(m.y1-cy)*k];space()},{passive:false});
let PAN=null;$("c_space").onpointerdown=e=>{if(MAP)PAN={x:e.clientX,y:e.clientY,v:[MAP.x0,MAP.x1,MAP.y0,MAP.y1],moved:false}};
window.addEventListener("pointermove",e=>{if(!PAN||!MAP)return;const dx=e.clientX-PAN.x,dy=e.clientY-PAN.y;if(!PAN.moved&&dx*dx+dy*dy<25)return;PAN.moved=true;const m=MAP,v=PAN.v,sx=(v[1]-v[0])/(m.W-m.L-m.Rr),sy=(v[3]-v[2])/(m.H-m.B-m.T);VIEW=[v[0]-dx*sx,v[1]-dx*sx,v[2]+dy*sy,v[3]+dy*sy];space()});
window.addEventListener("pointerup",()=>{if(PAN&&PAN.moved)PANNED=true;PAN=null});
$("sp_zoom").onclick=()=>{VIEW=null;space()};$("c_space").ondblclick=()=>{VIEW=null;space()};
const FAIL=[[i=>INIT.points.M_ratio[i]<1?"M_R < m_Ed":"M_R > "+(1+LIM().m_over).toFixed(2)+" m_Ed",i=>INIT.points.M_ok[i]],["cracks under g + q",i=>INIT.points.serv_ok[i]],["t_cast",tOk],["units",unitOk],["size",dimOk],["weight",kgOk]],COLS=[["gwp","kg CO2-eq /m²",0],["cost","EUR /m²",0],["M_R","M_R",1],["M_ratio","M_R/m_Ed",2],["w","w",1],["w_qp","w_qp",1],["w_ratio","w/RC",2],["L_z","L_z"],["h","h"],["n_E","n_E"],["A_f","A_f"],["s_F","s_F"],["s_W","s_W"],["e_h","h_e"],["e_x","e_x"],["L_y","L_y"],["gamma","γ"],["n_x","units"],["LM","module L^M_x x L^M_y x L^M_z [mm]"],["kg","kg",0]];let SORT={k:"gwp",d:1};
function cell(i,c){const P=INIT.points,k=c[0];if(k==="LM")return`${P.LM_x[i].toFixed(0)} x ${P.LM_y[i].toFixed(0)} x ${P.LM_z[i].toFixed(0)}`;if(P[k][i]===null||P[k][i]===undefined)return"";if(k==="n_x")return`${P.n_x[i]} x ${P.n_y[i]}`;if((k==="w"||k==="w_ratio")&&P[k][i]>=9999)return"∞";return c[2]===undefined?P[k][i]:P[k][i].toFixed(c[2])}
function listDesigns(){if(!INIT)return;const P=INIT.points,o=($("r_front").checked?FRONT:SHOWN).slice().sort((a,b)=>{const k=SORT.k==="LM"?"LM_x":SORT.k;return SORT.d*(P[k][a]-P[k][b])}),n=o.slice(0,300),sl=$("sp_list");if(SEL!==null&&SEL!==undefined&&!n.includes(SEL))n.unshift(SEL);const _x=0,top=sl.scrollTop;sl.innerHTML=`<table><thead><tr>`+COLS.map(c=>`<th data-s="${c[0]}">${c[1]}${SORT.k===c[0]?(SORT.d>0?" ▲":" ▼"):""}</th>`).join("")+`<th>not met</th></tr></thead><tbody>`+n.map(i=>{const f=FAIL.filter(x=>!x[1](i)).map(x=>typeof x[0]==="function"?x[0](i):x[0]).join(", ");return`<tr data-i="${i}" class="${i===SEL?"sel":""}">`+COLS.map(c=>`<td>${cell(i,c)}</td>`).join("")+`<td>${f||"<b style='color:#2a7a2a'>equivalent</b>"}${INIT.points.sls_ok[i]?"":" <span style='color:#c75a00'>SLS L/250 not met</span>"}</td></tr>`}).join("")+`</tbody></table>`+(o.length>300?`<p>first 300 of ${o.length}</p>`:o.length?"":`<p><b>No stored design.</b> With one off:</p>`+relax());sl.scrollTop=top}
const RULES=[["r_M","M_R ≥ m_Ed"],["r_s","carries g + q"],["r_t","t_cast"],["r_units","units"],["r_dim","module size"],["r_kg","weight"]];
function relax(){const n=INIT.points.gwp.length;return RULES.filter(r=>$(r[0]).checked).map(r=>{const f=$(r[0]);f.checked=false;let k=0;for(let i=0;i<n;i++)if(okPoint(i))k++;f.checked=true;return`<button data-off="${r[0]}" style="font:12px Georgia,serif;margin:2px"${k?"":" disabled"}>${r[1]}: ${k}</button>`}).join("")}
function markSel(){document.querySelectorAll("#sp_list tr.sel").forEach(t=>t.classList.remove("sel"));const t=document.querySelector(`#sp_list tr[data-i="${SEL}"]`);if(t){t.classList.add("sel");t.scrollIntoView({block:"nearest"})}}
$("sp_list").onclick=e=>{if(e.target.dataset.off){$(e.target.dataset.off).click();return}const h=e.target.closest("th");if(h&&h.dataset.s){SORT={k:h.dataset.s,d:SORT.k===h.dataset.s?-SORT.d:1};listDesigns();return}const t=e.target.closest("tr");if(t&&t.dataset.i)choose(+t.dataset.i)};
["r_M","r_s","r_kg","r_units","r_t","r_dim","r_scheme","r_front"].forEach(i=>$(i).onchange=()=>{space();listDesigns()});["ax_x","ax_y"].forEach(i=>$(i).onchange=()=>{VIEW=null;space();listDesigns()});
// ---- comparison
let BARS=null;
function cmp(){api("/compare",{i:SEL}).then(r=>{$("cmp_html").innerHTML=r.html;BARS=r.bars;SPAN=r.span;paintBars();plotSpan("c_span")}).catch(fail)}
function bars(id,kind){const c=$(id),r=c.getBoundingClientRect(),q=window.devicePixelRatio||1;c.width=Math.max(10,r.width*q);c.height=Math.max(10,r.height*q);const g=c.getContext("2d");g.scale(q,q);const W=r.width,H=r.height,L=40,T=20,B=38,S=BARS,top=Math.max(...S.map(s=>s[kind].high))*1.06,Y=v=>H-B-v/top*(H-B-T),dx=(W-L-10)/S.length,COL={concrete:"#8899aa",rebar:BLUE,textile:RED,bolts:ORANGE};
 g.font="10px Georgia,serif";g.strokeStyle="#ddd";g.fillStyle="#333";g.lineWidth=.6;nice(0,top,5).forEach(v=>{g.beginPath();g.moveTo(L,Y(v));g.lineTo(W-10,Y(v));g.stroke();g.textAlign="right";g.fillText(fmt(v),L-4,Y(v)+3)});
 S.forEach((s,i)=>{let b=0;const x=L+dx*i+dx*.22,w=dx*.56;Object.entries(s[kind].parts).forEach(([n,v])=>{g.fillStyle=COL[n];g.fillRect(x,Y(b+v),w,Y(b)-Y(b+v));b+=v});g.strokeStyle="#000";g.lineWidth=1;const m=x+w/2;if(s[kind].high-s[kind].low>1e-9){g.beginPath();g.moveTo(m,Y(s[kind].low));g.lineTo(m,Y(s[kind].high));g.moveTo(m-5,Y(s[kind].low));g.lineTo(m+5,Y(s[kind].low));g.moveTo(m-5,Y(s[kind].high));g.lineTo(m+5,Y(s[kind].high));g.stroke()}g.fillStyle="#111";g.textAlign="center";g.fillText(s.name,m,H-B+13);g.fillText(s[kind].central.toFixed(0),m,H-B+26)});
 g.textAlign="right";let y=T+4;Object.entries(COL).forEach(([n,cl])=>{g.fillStyle=cl;g.fillRect(W-74,y-7,9,9);g.fillStyle="#111";g.textAlign="left";g.fillText(n,W-62,y+1);y+=12})}
function paintBars(){bars("c_bg","gwp");bars("c_bc","cost")}

// ---- start
window.__show=show;window.__pick=pick;
api("/init",{}).then(r=>{$("wb_inputs").innerHTML=`<table class="form"><tbody>`+r.keys.map(k=>`<tr><td>${k}</td><td><input type="number" step="any" id="i_${k}"></td></tr>`).join("")+`</tbody></table><button id="b_dec">best equivalent</button>`;
 r.keys.forEach(k=>$("i_"+k).onchange=()=>SPANK.includes(k)?sendFloor():pick({v:Object.fromEntries(r.keys.map(q=>[q,+$("i_"+q).value]))}));$("b_dec").onclick=()=>{if(INIT.best.decision!==null)pick({i:INIT.best.decision})};
 const ax=Object.entries(AX).map(([k,t])=>`<option value="${k}">${t}</option>`).join("");$("ax_x").innerHTML=ax;$("ax_y").innerHTML=ax;$("ax_x").value="w";$("ax_y").value="gwp";
 fillAll(r);const g=r.runs.find(x=>x.state==="running")||r.runs.find(x=>x.state==="queued");if(g)FOLLOW=g.id;show(TABS[0][0]);return Promise.all([loadRC(),r.best.start===null?null:pick({i:r.best.start})])}).catch(fail);
// the span and width are one input wherever they show (tab 2, the RC slab, the waterbomb inputs): a change copies to the others before it is sent
const SPANK=["L_x","L_y"],syncSpan=(k,v)=>{document.querySelectorAll(`[data-k="${k}"]`).forEach(f=>f.value=v);if($("i_"+k))$("i_"+k).value=v};
document.addEventListener("change",e=>{const t=e.target,k=t.dataset&&t.dataset.k||(t.id||"").replace(/^i_/,"");if(SPANK.includes(k)&&(t.dataset.k||t.id==="i_"+k))syncSpan(k,t.value)},true);
function sendFloor(){$("banner").textContent="computing ...";api("/apply",{L_x:+$("i_L_x").value,L_y:+$("i_L_y").value}).then(r=>{applied(r);if(!r.need_search&&cur==="load")loadAct()}).catch(fail)}
const field=q=>`<label>${q.label}</label>`+(q.options?`<select data-k="${q.key}"${q.text?' data-s="1"':""}>`+q.options.map(o=>{const v=o.v??o,t=o.t??o;return`<option value="${v}"${v===q.value?" selected":""}>${t}</option>`}).join("")+`</select>`:`<input type="number" step="any" data-k="${q.key}" value="${q.value}">`);
function fillAll(r){INIT=r;PV=null;PVO=[];PVQ=null;if(r.stale)$("banner").textContent=r.stale;gotRuns(r);RCP=r.rc_point;["t_cast","search","funnel","inputs"].forEach(k=>$(k).innerHTML=r[k]);$("b_dec").disabled=r.best.decision===null;
 const F=r.form,tri=T=>`<table class="form"><thead><tr><th></th>`+(T[0].keys.length===1?`<th>per unit</th>`:`<th>low</th><th>central</th><th>high</th>`)+`</tr></thead><tbody>`+T.map(q=>`<tr><td>${q.label}</td>`+q.keys.map((k,i)=>`<td><input type="number" step="any" data-lca="${k}" value="${q.values[i]}"></td>`).join("")+`</tr>`).join("")+`</tbody></table>`;
 $("form_rules").innerHTML=`<table class="form"><tbody>`+F.rules.map(q=>`<tr><td>${q.label}</td><td><input type="number" step="any" data-k="${q.key}" value="${q.value}"></td></tr>`).join("")+`</tbody></table>`;$("form_wb").innerHTML=`<table class="form"><tbody>`+F.wb.map(q=>`<tr><td>${q.label}</td><td><input type="number" step="any" data-k="${q.key}" value="${q.value}"></td></tr>`).join("")+`</tbody></table>`;$("form_gwp").innerHTML=tri(F.gwp);$("form_price").innerHTML=tri(F.price);
 $("load_form").innerHTML=F.load.map(field).join("");$("rc_form").innerHTML=F.rc.map(field).join("");{const M=F.mould,fi=q=>`<input type="number" step="any" data-k="${q.key}" value="${q.value}">`;let h="";for(let i=0;i<M.length;i++){const q=M[i],t=M[i+1];h+=t&&t.label==="to"?`<tr><td>${q.label.replace(/ from$/,"")}</td><td>from ${fi(q)} to ${fi(t)}</td></tr>`:`<tr><td>${q.label}</td><td>${fi(q)}</td></tr>`;if(t&&t.label==="to")i++}$("sp_mould").innerHTML=`<table class="form"><tbody>${h}</tbody></table>`}$("sp_counts").textContent=INIT.grids?`searched: ${INIT.grids}`:"";if(cur==="space"){space();listDesigns()}}
function refresh(r){const changed=!INIT||INIT.key!==r.key;CUTS=null;if(changed){SEL=null;D=null;VIEW=null;clear(gWB)}fillAll(r);loadRC();if(cur==="load")loadAct();const i=changed?r.best.start:SEL;if(i!==null&&i!==undefined)pick({i});if(cur==="cmp")cmp();paint()}
function values(id){const v={};document.querySelectorAll(`#${id} [data-k]`).forEach(f=>v[f.dataset.k]=f.dataset.s?f.value:+f.value);return v}
let PEND=null;function applied(r){if(!r.need_search){$("banner").innerHTML="";PEND=null;refresh(r);return}PEND=r.values;$("banner").innerHTML=`${r.text}<button id="s_go">Search, about ${r.est}</button>`;$("s_go").onclick=startRun;showRC(r.preview);if(r.preview.act){ACT=r.preview.act;$("act_html").innerHTML=ACT.html;$("load_head").textContent="";paint()}}
// ---- runs: every search with its inputs (slab_runs); the run started here opens itself in every tab when it is done
let RUNS=[],ACTIVE=null,RSEL=null,FOLLOW=null,POLL=null;
const hms=t=>{t=Math.round(t||0);return`${Math.floor(t/3600)}h${String(Math.floor(t%3600/60)).padStart(2,"0")}m${String(t%60).padStart(2,"0")}s`};
function allValues(){const v=Object.assign({},values("t_load"),values("t_rc"),values("sp_mould"),values("t_inputs"));v.lca={};document.querySelectorAll("#t_inputs [data-lca]").forEach(f=>v.lca[f.dataset.lca]=+f.value);return Object.assign(v,PEND||{})}
const esc=t=>String(t==null?"":t).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/"/g,"&quot;");
const rname=id=>{const r=RUNS.find(x=>x.id===id);return r?r.name:id};
const STATE={saved:"saved",queued:"in the queue",running:"running",done:"done",failed:"failed",stopped:"stopped"};
function listRuns(){const rows=RUNS.map(r=>{const pr=r.state==="running"?` <progress max="1" value="${r.N?r.n/r.N:0}"></progress> ${r.N?Math.round(100*r.n/r.N):0} %`:"";
  return`<tr data-r="${r.id}" class="${r.id===RSEL?"sel":""} ${r.id===ACTIVE?"act":""}"><td><input type="checkbox" class="cmpk" data-c="${r.id}" title="tick to compare" ${CMPS.includes(r.id)?"checked":""} ${r.openable&&r.state==="done"?"":"disabled"}>${CMPS.includes(r.id)?" <b>"+String.fromCharCode(65+CMPS.indexOf(r.id))+"</b>":""}</td><td><b class="rname" data-n="${r.id}" title="click to rename">${esc(r.name)}</b></td><td class="ract">${r.stored?"":`<select class="rmeth" data-r="${r.id}" title="the method of the next run">${Object.entries(MNAME).map(([m,t])=>`<option value="${m}"${MKEY(r.method)===m?" selected":""}>${t}</option>`).join("")}</select><button class="rrun${r.pending?" due":""}" data-r="${r.id}" title="${r.pending?"not run with "+r.method+" yet: run it":"run again with the method on the left"}" ${r.state==="running"||r.state==="queued"?"disabled":""}>▶ run</button>`}<button class="rfind" data-r="${r.id}" title="show where it is saved">show in Finder</button><button class="rdel" data-r="${r.id}" title="${r.stored?"take it off the list, its files stay":"delete the run and its designs"}">delete</button></td><td>${r.created}</td>${r.pending?`<td class="st_pend" title="its designs were searched with ${r.ran}">to run with ${r.method}</td>`:`<td class="st_${r.state}">${STATE[r.state]||r.state}${pr}</td>`}<td>${r.time}</td><td>${r.best?`<b>${r.best.gwp.toFixed(2)}</b>`:""}</td></tr>`}).join("");
 $("ru_list").innerHTML=`<table><thead><tr><th>compare</th><th>name</th><th></th><th>started</th><th>state</th><th>time</th><th>kg CO2-eq/m²</th></tr></thead><tbody>${rows}</tbody></table>`+(RUNS.length?"":`<p class="note">no run yet</p>`)}
function sideRun(){const r=RUNS.find(x=>x.id===RSEL);if(!r){$("ru_side").innerHTML=`<p class="note">select a run</p>`;return}
 const b=(id,t,on)=>`<button id="${id}"${on?"":" disabled"}>${t}</button>`;
 $("ru_side").innerHTML=`<div class="bar">${b("ru_open","<b>open</b> (Enter)",r.openable&&r.state!=="running")}${b("ru_again",r.pending?"<b>run with "+r.method+"</b>":r.state==="saved"?"run":"run again",!r.stored&&r.state!=="running"&&r.state!=="queued")}${b("ru_stop","stop",r.state==="running"||r.state==="queued")}${b("ru_del","delete",!r.stored)}</div><p><input id="ru_name" value="${esc(r.name)}" title="the name of the run; Enter keeps it, an empty name gives back the one made from its inputs" style="font:bold 12px Georgia,serif;width:min(100%,420px)"> <span class="note">${r.id}</span></p><p>${r.pending?`designs of ${r.ran}, to run with ${r.method}`:`${r.method}, ${STATE[r.state]||r.state}`}, started ${r.created}${r.time?", "+r.time:""}${r.id===ACTIVE?", open in the tabs":""}${r.best?`<br>Best design <b>${r.best.gwp.toFixed(2)} kg CO2-eq/m²</b>: ${r.best.text}`:""}</p>${r.error?`<div class="warn">${r.error.replace(/</g,"&lt;")}</div>`:""}<div id="ru_info"></div>`;
 $("ru_name").onkeydown=e=>{e.stopPropagation();if(e.key==="Enter")api("/rename",{id:r.id,name:e.target.value}).then(q=>{gotRuns(q);cmpBar()}).catch(fail);if(e.key==="Escape"){e.target.value=r.name;e.target.blur()}};$("ru_open").onclick=()=>openRun(r.id,false);$("ru_again").onclick=()=>api("/again",{id:r.id}).then(q=>{FOLLOW=r.id;gotRuns(q)}).catch(fail);$("ru_stop").onclick=()=>api("/stop",{id:r.id}).then(gotRuns).catch(fail);
 $("ru_del").onclick=()=>api("/delete",{id:r.id}).then(q=>{if(RSEL===r.id){RSEL=null;unpreview(true)}if(q.init)refresh(q.init);gotRuns(q)}).catch(fail);
 api("/info",{id:r.id}).then(q=>{if(RSEL===r.id&&$("ru_info"))$("ru_info").innerHTML=q.html;if(PVQ===r.id){PVQ=null;preview(r.id,q.values)}}).catch(fail)}
function runBar(){const r=RUNS.find(x=>x.state==="running"),k=RUNS.filter(x=>x.state==="queued").length;if(!r&&!k){$("runbar").innerHTML="";return}
 if(!r){$("runbar").innerHTML=`<b>${k} run${k>1?"s":""} in the queue</b>`;return}
 const fr=r.N?r.n/r.N:0,eta=r.n?r.t/r.n*(r.N-r.n):null;
 $("runbar").innerHTML=`<b>Optimisation running</b>, ${esc(r.name)} <progress max="1" value="${fr}"></progress>${(100*fr).toFixed(0)} %, step ${r.n} of ${r.N||"?"}, ${r.time} so far`+(eta!==null?`, about ${hms(eta)} left`:"")+(k?`, ${k} more in the queue`:"")+`<button id="rb_stop">stop</button>`+(k?`<button id="rb_stopall" title="empty the queue and stop the running run">stop all</button>`:"");
 $("rb_stop").onclick=()=>api("/stop",{id:r.id}).then(gotRuns).catch(fail);if(k)$("rb_stopall").onclick=()=>api("/stop_all",{}).then(gotRuns).catch(fail)}
let BANF=null;
function gotRuns(q){RUNS=q.runs;ACTIVE=q.active;if(!CMPU&&!CMPS.length&&INIT&&INIT.compare_default){CMPS=INIT.compare_default.filter(id=>RUNS.some(r=>r.id===id));cmpBar()}listRuns();sideRun();runBar();
 const f=FOLLOW&&RUNS.find(x=>x.id===FOLLOW);
 if(f&&f.state==="done"){FOLLOW=null;openRun(f.id,true)}else if(f&&(f.state==="failed"||f.state==="stopped")){FOLLOW=null;BANF=f.state==="failed"?f.id:null;$("banner").textContent=BANF?`The search of ${f.name} failed: `+(f.error||""):""}
 const bf=BANF&&RUNS.find(x=>x.id===BANF);if(BANF&&(!bf||bf.state!=="failed")){BANF=null;if($("banner").textContent.startsWith("The search of"))$("banner").textContent=""}
 if(RUNS.some(x=>x.state==="running"||x.state==="queued"))watch()}
function watch(){if(!POLL)POLL=setTimeout(()=>{POLL=null;api("/status",{}).then(gotRuns).catch(e=>{fail(e);watch()})},2000)}
function openRun(id,auto){$("banner").textContent="opening "+id+" ...";return api("/open",{id}).then(r=>{PEND=null;$("banner").innerHTML="";refresh(r);if(!r.stale)$("banner").innerHTML=auto?`<b>Run ${id} done</b>: its inputs, limits and designs are in every tab.`:"";setTimeout(()=>{if($("banner").innerHTML.startsWith("<b>Run "))$("banner").innerHTML=""},12000)}).catch(fail)}
function startRun(){$("banner").innerHTML="";return api("/search",{method:$("sp_method").value,values:allValues()}).then(q=>{FOLLOW=q.run;RSEL=q.run;gotRuns(q)}).catch(fail)}
let PV=null,PVQ=null,PVO=[];const FORMS=["t_load","t_rc","sp_mould","t_inputs"];
function preview(id,v){unpreview(true);if(id===ACTIVE||!v)return;PV=id;
 FORMS.forEach(t=>document.querySelectorAll(`#${t} [data-k]`).forEach(f=>{const k=f.dataset.k;if(!(k in v))return;const w=String(v[k]);if(f.dataset.s?f.value===w:+f.value===+w)return;PVO.push([f,f.value]);f.value=w;f.classList.add("pv")}));
 const L=v.lca||{};document.querySelectorAll("#t_inputs [data-lca]").forEach(f=>{const k=f.dataset.lca;if(k in L&&+f.value!==+L[k]){PVO.push([f,f.value]);f.value=L[k];f.classList.add("pv")}});
 if(!PVO.length){PV=null;return}
 $("banner").innerHTML=`The fields show the inputs of run <b>${id}</b>, shaded where they differ from the open one (${PVO.length}). Enter opens its designs, Esc goes back, a change in a field takes them as the inputs.`}
function unpreview(back){if(back)PVO.forEach(([f,w])=>f.value=w);PVO.forEach(([f])=>f.classList.remove("pv"));PVO=[];if(PV&&$("banner").innerHTML.startsWith("The fields show"))$("banner").innerHTML="";PV=null}
document.addEventListener("change",e=>{if(!PV||!FORMS.some(t=>$(t).contains(e.target)))return;e.stopImmediatePropagation();if(e.target.dataset.k==="use")document.querySelector('#load_form [data-k="q"]').value=INIT.form.uses[e.target.value];unpreview(false);$("banner").textContent="computing ...";api("/apply",allValues()).then(applied).catch(fail)},true);
$("ru_list").onclick=e=>{const T=e.target;
 if(T.classList.contains("rname")&&!T.querySelector("input")){const id=T.dataset.n,old=T.textContent;T.innerHTML=`<input value="${esc(old)}" style="width:100%;font-weight:600">`;const I=T.firstChild;I.focus();I.select();
  const done=ok=>{if(I.dataset.done)return;I.dataset.done=1;if(ok&&I.value.trim()!==old)api("/rename",{id,name:I.value}).then(q=>{gotRuns(q);cmpBar()}).catch(fail);else listRuns()};
  I.onkeydown=k=>{k.stopPropagation();if(k.key==="Enter")done(true);if(k.key==="Escape")done(false)};I.onblur=()=>done(true);I.onclick=k=>k.stopPropagation();return}
 if(T.closest(".rname input")||T.classList.contains("rmeth"))return;
 if(T.classList.contains("rrun")){const id=T.dataset.r,m=T.parentElement.querySelector(".rmeth");api("/again",{id,method:m?m.value:null}).then(q=>{FOLLOW=id;gotRuns(q)}).catch(fail);return}
 if(T.classList.contains("rfind")){api("/reveal",{id:T.dataset.r}).then(q=>{$("banner").textContent="saved in "+q.path;setTimeout(()=>{if($("banner").textContent.startsWith("saved in "))$("banner").textContent=""},8000)}).catch(fail);return}
 if(T.classList.contains("rdel")){const r=RUNS.find(x=>x.id===T.dataset.r);if(!r||!confirm(r.stored?`Take "${r.name}" off the list? Its files stay.`:`Delete the run "${r.name}" and its designs?`))return;
  CMPS=CMPS.filter(x=>x!==r.id);api("/delete",{id:r.id}).then(q=>{if(RSEL===r.id){RSEL=null;unpreview(true)}if(q.init)refresh(q.init);gotRuns(q);cmpBar();sideRun()}).catch(fail);return}
if(e.target.classList.contains("cmpk")){const id=e.target.dataset.c;CMPU=true;CMPS=e.target.checked?[...CMPS.filter(x=>x!==id),id]:CMPS.filter(x=>x!==id);CMPD=null;listRuns();cmpBar();return}const t=e.target.closest("tr");if(t&&t.dataset.r){if(t.dataset.r!==RSEL)PVQ=t.dataset.r;RSEL=t.dataset.r;listRuns();sideRun()}};
function fold(on){$("runs").classList.toggle("fold",on);$("ru_fold").textContent=on?"show the list":"hide the list";$("ru_hint").style.display=on?"none":"";try{localStorage.setItem("slab_runs_fold",on?"1":"")}catch(e){}try{size3();paint()}catch(e){}}
$("ru_fold").onclick=()=>fold(!$("runs").classList.contains("fold"));try{if(localStorage.getItem("slab_runs_fold"))fold(true)}catch(e){}
// the line under the runs list drags its height, a double click gives back the first height
$("ru_grip").addEventListener("pointerdown",e=>{e.preventDefault();SPLIT={h:1,y:e.clientY,h0:$("ru_body").getBoundingClientRect().height};$("ru_grip").setPointerCapture(e.pointerId)});
$("ru_grip").ondblclick=()=>{$("ru_body").style.height="";delete SPL.ru_h;saveSpl();size3();paint()};
restoreSpl();
// ---- zoom of every plot and section (user, 2026-11-10): wheel zooms at the cursor, drag pans a zoomed plot, double click gives back the whole plot.
// The canvas is scaled with CSS; every plot sizes itself from its rectangle on screen, so it is drawn again at the zoomed size: lines stay sharp,
// the text keeps its size, and the clicks on a plot keep hitting what they show.
const ZM=new Map();let ZR=0;
function zset(c,z){ZM.set(c,z);c.style.transformOrigin="0 0";c.style.transform=z.s===1?"":`translate(${z.x}px,${z.y}px) scale(${z.s})`;if(!ZR)ZR=requestAnimationFrame(()=>{ZR=0;paint()})}
document.querySelectorAll(".w canvas").forEach(c=>{if(c.id==="c_space")return;const host=c.parentElement;let pd=null;
 host.addEventListener("wheel",e=>{e.preventDefault();const z=ZM.get(c)||{s:1,x:0,y:0},b=host.getBoundingClientRect(),mx=e.clientX-b.left,my=e.clientY-b.top,s=Math.min(10,Math.max(1,z.s*Math.pow(1.0018,-e.deltaY))),k=s/z.s;
  zset(c,s<=1.0001?{s:1,x:0,y:0}:{s,x:mx-(mx-z.x)*k,y:my-(my-z.y)*k})},{passive:false});
 host.addEventListener("pointerdown",e=>{const z=ZM.get(c);if(e.button!==0||!z||z.s===1)return;pd={x:e.clientX,y:e.clientY,z0:Object.assign({},z),moved:false}});
 host.addEventListener("pointermove",e=>{if(!pd)return;const dx=e.clientX-pd.x,dy=e.clientY-pd.y;if(!pd.moved&&Math.hypot(dx,dy)<4)return;if(!pd.moved){pd.moved=true;host.setPointerCapture(e.pointerId);host.style.cursor="grabbing"}zset(c,{s:pd.z0.s,x:pd.z0.x+dx,y:pd.z0.y+dy})});
 host.addEventListener("pointerup",()=>{if(pd&&pd.moved)c.dataset.panned=String(Date.now());pd=null;host.style.cursor=""});
 c.addEventListener("click",e=>{if(Date.now()-(+c.dataset.panned||0)<400){e.stopImmediatePropagation();e.preventDefault()}},true);
 host.addEventListener("dblclick",()=>{const z=ZM.get(c);if(z&&z.s!==1)zset(c,{s:1,x:0,y:0})})});
$("ru_cmp").onclick=()=>{CMPD=null;show("rcmp")};
// ▶ run all: the time of a run is its last run time when the method stays, otherwise the median of the runs done with that method
$("ru_list").addEventListener("change",e=>{const t=e.target;if(t.classList.contains("rmeth"))api("/set_method",{id:t.dataset.r,method:t.value}).then(q=>{gotRuns(q);sideRun()}).catch(fail)});
$("ru_all").onclick=()=>{const due=$("ru_allm").value==="due",m=due?"":$("ru_allm").value,L=RUNS.filter(r=>!r.stored&&r.state!=="running"&&r.state!=="queued"&&(!due||r.pending)),key=r=>MKEY(r.method);
 if(!L.length){$("banner").textContent=due?"no run waits for a new method: change the method in a row first":"every run of the list is already running or in the queue";return}
 const med=k=>{const t=RUNS.filter(r=>key(r)===k&&r.state==="done"&&!r.pending&&r.t).map(r=>r.t).sort((a,b)=>a-b);return t.length?t[t.length>>1]:({nsga:360,ga:300,sa:300}[k]||90)};
 const est=L.reduce((s,r)=>s+((!due&&(!m||m===key(r))&&r.t&&r.state==="done")?r.t:med(m||key(r))),0);
 if(!confirm(`Run ${due?"the":"all"} ${L.length} run${L.length>1?"s":""} ${m?"with "+(m==="guided"?"the guided search":MNAME[m]):due?(L.length>1?"with their new method":"with its new method"):"each with its own method"}, one after the other?\n\nAbout ${hms(est)} in all. Every run is searched anew, its earlier designs are kept beside it with their date.`))return;
 api("/run_all",{ids:L.map(r=>r.id),method:m||null}).then(gotRuns).catch(fail)};cmpBar();
$("rc_def").onclick=()=>{CMPU=true;CMPS=(INIT.compare_default||[]).filter(id=>RUNS.some(r=>r.id===id));CMPD=null;listRuns();cmpBar();if(CMPS.length>1)buildCmp()};
$("rc_slab").onchange=()=>{if(CMPS.length>1){CMPD=null;buildCmp()}};
$("rc_none").onclick=()=>{CMPU=true;CMPS=[];CMPD=null;listRuns();cmpBar();$("rc_figs").innerHTML="";$("rc_names").innerHTML=""};
$("ru_save").onclick=()=>api("/save",{method:$("sp_method").value,values:allValues()}).then(q=>{RSEL=q.run;gotRuns(q);sideRun()}).catch(fail);
document.addEventListener("keydown",e=>{if(!RSEL||/INPUT|SELECT|TEXTAREA/.test(document.activeElement.tagName))return;if(e.key==="Enter"&&RSEL){const r=RUNS.find(x=>x.id===RSEL);if(r&&r.openable&&r.state!=="running")openRun(RSEL,false)}if(e.key==="Escape"){unpreview(true);RSEL=null;listRuns();sideRun()}});
$("sp_mould").addEventListener("change",()=>api("/apply",values("sp_mould")).then(applied).catch(fail));
const sendRC=()=>{const v=values("t_rc");$("rc_head").textContent="computing ...";api("/apply",v).then(applied).catch(fail)};
$("t_rc").addEventListener("change",e=>{if(e.target.dataset.k)sendRC()});
const sendLoad=()=>{const v=values("t_load");$("load_head").textContent="computing ...";api("/apply",v).then(r=>{applied(r);if(!r.need_search)loadAct()}).catch(fail)};
$("t_load").addEventListener("change",e=>{if(e.target.dataset.k==="use")document.querySelector('#load_form [data-k="q"]').value=INIT.form.uses[e.target.value];if(e.target.dataset.k)sendLoad()});$("load_go").onclick=()=>show("rc");
$("sp_search").onclick=startRun;$("rc_go").onclick=()=>show("space");$("rc_reset").onclick=()=>api("/reset",{}).then(r=>{$("banner").innerHTML="";refresh(r)}).catch(fail);
function sendForm(){const v=values("t_inputs");v.lca={};document.querySelectorAll("#t_inputs [data-lca]").forEach(f=>v.lca[f.dataset.lca]=+f.value);api("/apply",v).then(applied).catch(fail)}
$("t_inputs").addEventListener("change",e=>{if(e.target.tagName==="INPUT")sendForm()});$("f_reset").onclick=()=>api("/reset",{}).then(r=>{$("banner").innerHTML="";refresh(r)}).catch(fail);
</script><div id="foot"><span>08 Design optimization, slab comparison</span><img alt="RWTH Aachen, CSCP" src="data:image/png;base64,__LOGO__"></div></body></html>"""


CF_FONT = os.path.join(os.path.dirname(os.path.dirname(np.__file__)), "streamlit", "static", "static", "media", "SourceSansVF-Upright.ttf.BsWL4Kly.woff2")
CF_LOGO = (os.path.join(os.path.dirname(importlib.util.find_spec("cframe").origin), "assets", "rwth_cscp_bild_rgb.png")
           if importlib.util.find_spec("cframe") else "")      # the logo of the cframe package when it is installed, else none


@functools.lru_cache(maxsize=None)
def _b64(path):
    """A file of the cframe look as base64 for the page, empty when it is missing (the page then falls back to the system font)."""
    import base64
    try:
        with open(path, "rb") as fh:
            return base64.b64encode(fh.read()).decode()
    except OSError:
        return ""


def page(channel="__slab_comm"):
    if sc.ACTIVE[0] is None:                                  # the run open when the page was last used
        sc.ACTIVE[0] = runs.load_active()
        if sc.ACTIVE[0] is None and not os.path.exists(sc.family_path()):     # no stored search of this floor: its newest run
            rid = runs.latest_for(sc.INPUTS)
            if rid is not None:
                _open(runs.family(rid))
        rep.apply_inputs({})
    return (PAGE.replace("__PLOT__", _plot_js()).replace("Georgia", "Source Sans")         # the text drawn in the canvases too (cframe look)
            .replace("__FONT__", _b64(CF_FONT)).replace("__LOGO__", _b64(CF_LOGO))).replace("__COMM__", channel).replace("__THREE__", mp.THREE_JS.read_text(encoding="utf-8"))


_ESM = r"""
export function render({ model, el }) {
  // the answers come gzipped as one binary buffer; a request without an answer is sent again, so the page never waits for a lost message
  const pending = new Map(), WAIT = 20000, TRIES = 4;
  const unzip = (buf) => new Response(new Blob([buf]).stream().pipeThrough(new DecompressionStream("gzip"))).json();
  const onmsg = (msg, buffers) => { const p = pending.get(msg.id); if (!p) return; pending.delete(msg.id); clearTimeout(p.timer); (msg.gz ? unzip(buffers[0]) : Promise.resolve(msg)).then(p.resolve, p.reject); };
  model.on("msg:custom", onmsg);
  window[model.get("channel")] = (req) => new Promise((resolve, reject) => {
    const id = Math.random().toString(36).slice(2), p = { resolve, reject, n: 0 };
    const go = () => { p.n += 1; model.send({ id, ...req }); p.timer = setTimeout(() => { if (p.n < TRIES) go(); else { pending.delete(id); reject(new Error("no answer from the kernel, is it running?")); } }, WAIT); };
    pending.set(id, p); go();
  });
  const frame = document.createElement("iframe");
  frame.setAttribute("width", "100%"); frame.setAttribute("height", String(model.get("height"))); frame.setAttribute("title", "slab comparison");
  frame.style.cssText = "border:1px solid #e6e5e1;border-radius:4px;background:#fff;box-sizing:border-box;display:block";
  frame.srcdoc = model.get("page"); el.appendChild(frame);
  return () => { model.off("msg:custom", onmsg); pending.forEach((p) => clearTimeout(p.timer)); };
}
"""


class SlabApp(anywidget.AnyWidget):
    """The slab comparison in tabs, answered in this kernel."""
    _esm = _ESM
    page = traitlets.Unicode("").tag(sync=True)
    height = traitlets.Int(1150).tag(sync=True)
    channel = traitlets.Unicode("").tag(sync=True)

    def __init__(self, height=1150, **kw):
        super().__init__(height=height, **kw)
        self.channel = "__slab_comm_" + uuid.uuid4().hex
        self.page = page(self.channel)
        self.on_msg(self._handle)

    def _handle(self, widget, content, buffers):
        rid = content.get("id")
        self.send(dict(id=rid, gz=True), buffers=[gzip.compress(_respond(content.get("path", "/init"), content.get("body")), compresslevel=1)])


# ---------------------------------------------------------------- stand-alone: python slab_app.py [--port 8773] [--no-browser]
_BRIDGE = """<script>window.__slab_http=true;window["__slab_comm"]=r=>fetch("/api/"+String(r.path).replace(/^\\//,""),{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(r.body||{})}).then(x=>x.json())</script>"""


def _respond(path, body):
    try:
        out = dict(status=200, json=answer(path, body or {}))
    except Exception as e:                                    # the page shows the message
        out = dict(status=500, statusText="%s: %s" % (type(e).__name__, e))
    return json.dumps(out, allow_nan=False).encode()


def main(argv=None):
    """The same page in the browser, answered by a local server; no notebook and no kernel needed."""
    import argparse
    import threading
    import webbrowser
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8773)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args(argv)
    html = page("__slab_comm").replace("<head>", "<head>" + _BRIDGE, 1).encode()
    lock = threading.Lock()                                   # the answers share the inputs, so one at a time

    class Handler(BaseHTTPRequestHandler):
        def _send(self, data, kind, code=200):
            gz = "gzip" in self.headers.get("Accept-Encoding", "")
            data = gzip.compress(data, compresslevel=1) if gz else data
            self.send_response(code)
            self.send_header("Content-Type", kind)
            if gz:
                self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(html, "text/html; charset=utf-8")
            elif self.path == "/plotly.min.js":                   # once per browser, not inside every comparison
                from plotly.offline import get_plotlyjs
                self._send(get_plotlyjs().encode(), "text/javascript; charset=utf-8")
            else:
                self._send(b"not found", "text/plain", 404)

        def do_POST(self):
            if not self.path.startswith("/api/"):
                return self._send(b"not found", "text/plain", 404)
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                body = {}
            with lock:
                data = _respond(self.path[4:], body)
            self._send(data, "application/json")

        def log_message(self, *args):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    url = f"http://127.0.0.1:{a.port}/"
    print(f"slab comparison at {url}, Ctrl+C to stop", flush=True)
    if not a.no_browser:
        threading.Timer(0.5, webbrowser.open, (url,)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
