"""Virtual assembly of two scanned modules (paper Sec. 3.7, results Sec. 5).

Module B is placed where the design puts a diagonal neighbor of module A, at one of the four
translations t_q = (+-t_x, +-t_y, 0). Vertical rays on a plan grid cut S_0 of both modules and find
the joints of the design: a facet of one module lying on a facet of the other with a design gap g_0
between 0 (full contact) and h_z (a tolerance facet). The same rays on the two aligned scans give the
gap g of the joint as built. The pair cannot be assembled where g < 0, and every such point is
attributed to the position or to the thickness of the two facets by

    g - g_0 = (m_up - m_lo) - (dh_lo + dh_up) / 2,

with m the shift along z of the mid-surface of a facet and dh its thickness deviation along z, both
from the ray (Sec. 3.5), "lo" the facet below and "up" the facet that lies on it.

Every result is cached in CACHE_DIR/assembly/ and read again unless recalculate=True.
"""
import os
import pickle

import numpy as np
import pandas as pd

import scan_pipeline as sp

ASM_DIR = os.path.join(sp.CACHE_DIR, "assembly")
GRID = 5.0                                       # spacing of the plan grid of the joint rays [mm]
QUARTERS = ((1, 1), (-1, 1), (1, -1), (-1, -1))

#: placement of B at a diagonal neighbor of A: "rigid" = X' = R_x(q_y theta) X + s_h of the paper
#: (Sec. 2.2, eqs. neighbor, dihedral, neighbor-flat; neighbor_transform), "translation" = the flat
#: translation (+-t_x, +-t_y, 0) only (former, neighbor_translation)
NEIGHBOR_PLACEMENT = "rigid"
#: the scan mesh of the assembly (Sec. 3.8): "full" = the cleaned full-resolution mesh of Sec. 3.2
#: (sp.get_aligned_full_mesh), "decimated" = the aligned mesh decimated to 100k triangles (former)
ASSEMBLY_MESH = "full"
#: below this |theta| the assembly is flat and s_h takes the flat form (r_h is unstable) [rad]
THETA_FLAT = 1e-6


def _tag():
    """Cache-name part of the assembly: the pipeline's tag, and _rf for the placement and the mesh of the
    paper ("" for the former ones, so their caches are read again)."""
    if (NEIGHBOR_PLACEMENT, ASSEMBLY_MESH) == ("translation", "decimated"):
        return sp.CACHE_TAG
    return sp.CACHE_TAG + f"_{NEIGHBOR_PLACEMENT[0]}{ASSEMBLY_MESH[0]}"


def scan_mesh(name):
    """The aligned scan mesh of a module in the assembly (ASSEMBLY_MESH)."""
    if ASSEMBLY_MESH == "full":
        return sp.get_aligned_full_mesh(name)
    return sp.get_aligned_mesh(name)


def neighbor_transform(q):
    """4x4 rigid transform that places B at the diagonal neighbor q = (q_x, q_y) of A, paper Sec. 2.2:
        X' = R_x(q_y theta) X + s_h,
        theta = 2 arctan((z_U - c cos gamma) / w_U),
        r_h = (eta (b^2 - c^2 cos^2 gamma) + 2 w_U e_y) / (2 (c cos gamma - z_U)),
        s_h = [q_x (eta a + c sin gamma + 2 e_x), -r_h sin(q_y theta), -r_h (1 - cos theta)],
    and for |theta| < THETA_FLAT the flat form s_h = [q_x (eta a + c sin gamma + 2 e_x), q_y (eta w_U + 2 e_y), 0]
    with R_x the identity. With NEIGHBOR_PLACEMENT "translation" (former): the flat translation only."""
    qx, qy = q
    if NEIGHBOR_PLACEMENT == "translation":
        T = np.eye(4)
        T[:3, 3] = neighbor_translation() * np.array([qx, qy, 1.0])
        return T
    k = sp.BASE_KWARGS
    a, b, c, ex, ey, g, h = (k[n] for n in ("a", "b", "c", "e_x", "e_y", "gamma", "h"))
    sg, cg = np.sin(g), np.cos(g)
    zu = a * (1 - sg) / cg                       # z of the fold node U
    wu = np.sqrt(b ** 2 - zu ** 2)               # w of the fold node U
    eta = 1 + h / (c * cg)                       # extension factor
    theta = 2 * np.arctan((zu - c * cg) / wu)    # dihedral angle
    s_x = qx * (eta * a + c * sg + 2 * ex)
    T = np.eye(4)
    if abs(theta) < THETA_FLAT:
        T[:3, 3] = [s_x, qy * (eta * wu + 2 * ey), 0.0]
        return T
    r_h = (eta * (b ** 2 - c ** 2 * cg ** 2) + 2 * wu * ey) / (2 * (c * cg - zu))
    angle = qy * theta
    T[:3, :3] = [[1.0, 0.0, 0.0],
                 [0.0, np.cos(angle), -np.sin(angle)],
                 [0.0, np.sin(angle), np.cos(angle)]]
    T[:3, 3] = [s_x, -r_h * np.sin(angle), -r_h * (1 - np.cos(theta))]
    return T


def _placed(mesh, q):
    """A copy of `mesh` placed at the diagonal neighbor q (neighbor_transform)."""
    m = mesh.copy()
    m.apply_transform(neighbor_transform(q))
    return m


def neighbor_translation():
    """t of the diagonal neighbor in the flat assembly (Sec. 2.2), from the design parameters."""
    k = sp.BASE_KWARGS
    a, b, c, ex, ey, g, h = (k[n] for n in ("a", "b", "c", "e_x", "e_y", "gamma", "h"))
    sg, cg = np.sin(g), np.cos(g)
    zu = a * (1 - sg) / cg
    wu = np.sqrt(b ** 2 - zu ** 2)
    eta = 1 + h / (c * cg)
    return np.array([eta * a + c * sg + 2 * ex, eta * wu + 2 * ey, 0.0])


def _walls_s0(s0, xy, z_top):
    c = sp._line_crossings(s0, xy, z_top)
    return [sp._walls(z) for z, _ in c]


def _walls_scan(mesh, xy, z_top):
    c = sp._line_crossings(mesh, xy, z_top)
    return [sp._walls(z, up) for z, up in c]


def design_joints(q):
    """The joints of the design for B at t_q: plan points p (global), with the S_0 wall of the module
    below and of the module on top at p (each as (top, bottom) along z), which module is below
    ("A" or "B"), and the design gap g_0."""
    path = os.path.join(ASM_DIR, f"design_q{q[0]:+d}{q[1]:+d}{_tag()}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    s0 = sp.cast_mesh()
    s0B = _placed(s0, q)                                                     # S_0 of B at its place
    lo, hi = s0.bounds[:, :2]
    loB, hiB = s0B.bounds[:, :2]
    blo, bhi = np.maximum(lo, loB), np.minimum(hi, hiB)                       # plan overlap of A and B
    gx = np.arange(blo[0] + 0.5 * GRID, bhi[0], GRID)
    gy = np.arange(blo[1] + 0.5 * GRID, bhi[1], GRID)
    xy = np.column_stack([a.ravel() for a in np.meshgrid(gx, gy)])
    z_top = max(s0.bounds[1, 2], s0B.bounds[1, 2]) + 50.0
    WA, WB = _walls_s0(s0, xy, z_top), _walls_s0(s0B, xy, z_top)
    hz = max(sp.dz_facets().values())
    rows = []
    for k in range(len(xy)):
        for a in WA[k]:
            for b in WB[k]:
                for below, w_lo, w_up in (("A", a, b), ("B", b, a)):
                    g0 = w_up[1] - w_lo[0]                       # bottom of the upper wall - top of the lower
                    if -1e-3 <= g0 <= hz + 0.5:
                        rows.append(dict(x=xy[k, 0], y=xy[k, 1], below=below, lo_top=w_lo[0], lo_bot=w_lo[1],
                                         up_top=w_up[0], up_bot=w_up[1], g0=g0))
    out = pd.DataFrame(rows)
    os.makedirs(ASM_DIR, exist_ok=True)
    with sp._atomic(path) as f:
        pickle.dump(out, f)
    return out


def _scan_wall(walls, ref):
    """The wall of the scan that overlaps the S_0 wall ref = (top, bottom) along z the most, or None when
    no scan wall covers at least half of it (a hole of the scan, where a fold of the mesh would pass as a
    wall)."""
    best, cover = None, 0.0
    for w in walls:
        ov = min(w[0], ref[0]) - max(w[1], ref[1])
        if ov > cover:
            best, cover = w, ov
    return best if cover >= 0.5 * (ref[0] - ref[1]) else None


def module_walls(name, recalculate=False):
    """The scan walls of one module at the joint points of all four placements, as A (at p) and as B
    (at p - t_q): {(q, role): list of (top, bottom) or None, aligned with design_joints(q)}."""
    path = os.path.join(ASM_DIR, f"{name}_walls{_tag()}.pkl")
    if os.path.exists(path) and not recalculate:
        with open(path, "rb") as f:
            return pickle.load(f)
    mesh = scan_mesh(name)
    out = {}
    for q in QUARTERS:
        D = design_joints(q)
        if D.empty:
            continue
        for role in ("A", "B"):
            # as A the scan stays where it is aligned, as B it is placed at q
            placed = mesh if role == "A" else _placed(mesh, q)
            z_top = max(placed.bounds[1, 2], sp.cast_mesh().bounds[1, 2]) + 50.0
            xy = D[["x", "y"]].to_numpy()
            W = _walls_scan(placed, xy, z_top)
            res = []
            for k, r in enumerate(D.itertuples()):
                is_lo = r.below == role
                ref = (r.lo_top, r.lo_bot) if is_lo else (r.up_top, r.up_bot)
                res.append(_scan_wall(W[k], ref))
            out[(q, role)] = res
    os.makedirs(ASM_DIR, exist_ok=True)
    with sp._atomic(path) as f:
        pickle.dump(out, f)
    return out


def _joint_rows(D, WA, WB):
    rows = []
    for k, r in enumerate(D.itertuples()):
        sa, sb = WA[k], WB[k]
        if sa is None or sb is None:
            continue
        lo, up = (sa, sb) if r.below == "A" else (sb, sa)
        m_lo = 0.5 * ((lo[0] + lo[1]) - (r.lo_top + r.lo_bot))
        m_up = 0.5 * ((up[0] + up[1]) - (r.up_top + r.up_bot))
        dh_lo = (lo[0] - lo[1]) - (r.lo_top - r.lo_bot)
        dh_up = (up[0] - up[1]) - (r.up_top - r.up_bot)
        rows.append(dict(k=k, x=r.x, y=r.y, z=lo[0], below=r.below, g0=r.g0, g=up[1] - lo[0],
                         position=m_up - m_lo, thickness=-0.5 * (dh_lo + dh_up)))
    return pd.DataFrame(rows)


def joint(name_a, name_b, q):
    """The joint of A and B with B at t_q, point by point: plan point, design gap g_0, gap g as built,
    and its two parts, position (m_up - m_lo) and thickness -(dh_lo + dh_up)/2."""
    D = design_joints(q)
    if D.empty:
        return D
    return _joint_rows(D, module_walls(name_a)[(q, "A")], module_walls(name_b)[(q, "B")])


# ===================================================================
# numerical assembly: the scanned B placed on the scanned A without overlap
# ===================================================================
#
# Rays along x, y and z through the box where A and B meet cut each scan into material intervals; an interval
# counts only where it covers at least half of an interval of S_0 on the same ray (a hole of the scan or a
# fold gives none). Every interval of A and every interval of B on one ray are a pair with the separation
#     g = max(b_in - a_out, a_in - b_out)                 (along the ray, < 0 = overlap)
# and the normal separation g_n = g |n.e| with n the normal of the face of B that bounds it. A rigid motion
# delta = d + omega x r of B moves that face along its normal by n.delta, so  g_n -> g_n - n.delta  to first
# order, for both orders of A and B along the ray. B is moved by the smallest motion (|d|^2 + l^2 |omega|^2)
# with g_n >= 0 for every pair, a quadratic programme solved by SLSQP within a trust region, and the scans are
# cut again after every step: first on a coarse ray grid, then on a fine one. Pairs whose faces graze the ray
# (|n.e| < NE_MIN) are measured by the rays of another direction; an overlap longer than G_NEG along a ray is a
# crossing that the rays of another direction measure; pairs farther apart than G_MAX cannot close. An overlap on a
# single ray whose four neighbouring rays carry none is a fold, burr or crease tip of a scan: reported, not resolved.

ROT_ARM = 300.0          # lever arm that weighs a rotation of B against a translation [mm]
SPIKE = 1.5              # a joint point lying this far below the median gap of its plan neighbors is a spike [mm]
CONTACT = 0.2            # a pair of faces is in contact when its normal separation is below this [mm]
ZONE = 15.0              # contact points closer than this form one contact zone [mm]
RAYS = ((4.0, 2.5), (2.0, 1.25))   # (vertical, horizontal) ray spacing of the coarse and the fine pass [mm]
ITERS = (30, 15)         # corrections of the coarse and the fine pass
TOL = 0.1                # an overlap shallower than this on the fine grid is accepted (scan noise) [mm]
NE_MIN = 0.5             # |n.e| below this the ray grazes the face
G_NEG = 5.0              # an overlap longer than this along a ray is measured by another direction [mm]
G_MAX = 4.0              # pairs farther apart than this (normal) cannot close by a small motion [mm]
STEP = (1.0, np.radians(0.3))      # trust region of one correction: translation [mm], rotation [rad]
LAM = 1e-4               # weight of the motion against the overlap in a correction
MARGIN = 0.02            # a correction aims at this separation [mm]


def _spikes(J):
    """Isolated points of a joint whose gap lies SPIKE below the median of their plan neighbors on the
    same joint: a fold or a blob of the scan mesh, not a facet."""
    xy = J[["x", "y"]].to_numpy()
    out = np.zeros(len(J), bool)
    from scipy.spatial import cKDTree
    for role in ("A", "B"):
        idx = np.flatnonzero(J["below"].to_numpy() == role)
        if len(idx) < 3:
            continue
        tree = cKDTree(xy[idx])
        g = J["g"].to_numpy()[idx]
        for i, nb in enumerate(tree.query_ball_point(xy[idx], 1.6 * GRID)):
            nb = [j for j in nb if j != i]
            if len(nb) >= 2 and g[i] < np.median(g[nb]) - SPIKE:
                out[idx[i]] = True
    return out


def _moved(mesh, T):
    m = mesh.copy()
    m.apply_transform(T)
    return m


def _rigid(v, c):
    """4x4 transform of the small rigid motion v = (d, omega) about the point c."""
    from scipy.spatial.transform import Rotation
    R = Rotation.from_rotvec(v[3:]).as_matrix()
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = c - R @ c + v[:3]
    return T


def _rays(lo, hi, hv, hh):
    """Ray grids along z (plan spacing hv), x and y (spacing hh) through the box lo..hi, as a list of
    (axis, o0, o1, u0, v0, h, n0, n1, offset): rays at (u0 + i h, v0 + j h) in the plane of o0, o1, numbered
    offset + i n1 + j. Returns (grids, E) with E the direction of every ray."""
    G, E, off = [], [], 0
    for ax, h in ((2, hv), (0, hh), (1, hh)):
        o0, o1 = [i for i in range(3) if i != ax]
        u0, v0 = lo[o0] + h / 2, lo[o1] + h / 2
        n0 = int(np.floor((hi[o0] - u0) / h)) + 1
        n1 = int(np.floor((hi[o1] - v0) / h)) + 1
        G.append((ax, o0, o1, u0, v0, h, n0, n1, off))
        e = np.zeros(3)
        e[ax] = 1.0
        E.append(np.tile(e, (n0 * n1, 1)))
        off += n0 * n1
    return G, np.vstack(E)


def _hits(V, F, FN, G):
    """Every crossing of the triangles (V, F, normals FN) with the axis-aligned rays of G, by rasterizing each
    triangle onto the grid of every axis: the grid nodes inside its projection (barycentric coordinates) and the
    coordinate along the axis interpolated there. Returns ray id, point (3), normal (3)."""
    R, P, N = [], [], []
    T = V[F]
    for ax, o0, o1, u0, v0, h, n0, n1, off in G:
        U, W_, S = T[:, :, o0], T[:, :, o1], T[:, :, ax]
        i0 = np.maximum(np.ceil((U.min(1) - u0) / h).astype(int), 0)
        i1 = np.minimum(np.floor((U.max(1) - u0) / h).astype(int), n0 - 1)
        j0 = np.maximum(np.ceil((W_.min(1) - v0) / h).astype(int), 0)
        j1 = np.minimum(np.floor((W_.max(1) - v0) / h).astype(int), n1 - 1)
        ni, nj = i1 - i0 + 1, j1 - j0 + 1
        cnt = np.where((ni > 0) & (nj > 0), ni * nj, 0)
        tri = np.repeat(np.arange(len(F)), cnt)
        if not len(tri):
            continue
        k = np.arange(len(tri)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        ii, jj = i0[tri] + k // nj[tri], j0[tri] + k % nj[tri]
        pu, pv = u0 + ii * h, v0 + jj * h
        ua, ub, uc = U[tri, 0], U[tri, 1], U[tri, 2]
        va, vb, vc = W_[tri, 0], W_[tri, 1], W_[tri, 2]
        den = (vb - vc) * (ua - uc) + (uc - ub) * (va - vc)
        good = np.abs(den) > 1e-12
        den = np.where(good, den, 1.0)
        l1 = ((vb - vc) * (pu - uc) + (uc - ub) * (pv - vc)) / den
        l2 = ((vc - va) * (pu - uc) + (ua - uc) * (pv - vc)) / den
        l3 = 1.0 - l1 - l2
        ins = good & (l1 >= 0) & (l2 >= 0) & (l3 >= 0)
        tri, ii, jj, l1, l2, l3, pu, pv = tri[ins], ii[ins], jj[ins], l1[ins], l2[ins], l3[ins], pu[ins], pv[ins]
        p = np.empty((len(tri), 3))
        p[:, o0], p[:, o1] = pu, pv
        p[:, ax] = l1 * S[tri, 0] + l2 * S[tri, 1] + l3 * S[tri, 2]
        R.append(off + ii * n1 + jj)
        P.append(p)
        N.append(FN[tri])
    if not R:
        return np.empty(0, int), np.empty((0, 3)), np.empty((0, 3))
    return np.concatenate(R), np.vstack(P), np.vstack(N)


def _intervals(mesh, G, E):
    """Material intervals of a mesh on the rays: an entry crossing (n.e < 0) followed directly by an exit
    (n.e > 0), with the ray parameters, normals and points of both."""
    ir, loc, n = _hits(np.asarray(mesh.vertices), np.asarray(mesh.faces), np.asarray(mesh.face_normals), G)
    e = E[ir]
    s = (loc * e).sum(1)
    ne = (n * e).sum(1)
    o = np.lexsort((s, ir))
    ir, s, n, ne, loc = ir[o], s[o], n[o], ne[o], loc[o]
    keep = np.ones(len(s), bool)
    keep[1:] = ~((ir[1:] == ir[:-1]) & (np.abs(s[1:] - s[:-1]) < 1e-6))
    ir, s, n, ne, loc = ir[keep], s[keep], n[keep], ne[keep], loc[keep]
    k = np.flatnonzero((ir[:-1] == ir[1:]) & (ne[:-1] < 0) & (ne[1:] > 0))
    cols = dict(ray=ir[k], s0=s[k], s1=s[k + 1])
    for j, c in enumerate("xyz"):
        cols[f"n0{c}"], cols[f"n1{c}"] = n[k, j], n[k + 1, j]
        cols[f"p0{c}"], cols[f"p1{c}"] = loc[k, j], loc[k + 1, j]
    return pd.DataFrame(cols)


def _matched(mesh, s0, G, E):
    """Intervals of a scan that cover at least half of an interval of S_0 (in the same pose) on the same ray."""
    I = _intervals(mesh, G, E)
    R = _intervals(s0, G, E)[["ray", "s0", "s1"]].rename(columns={"s0": "r0", "s1": "r1"})
    M = I.reset_index().merge(R, on="ray")
    ov = np.minimum(M["s1"], M["r1"]) - np.maximum(M["s0"], M["r0"])
    M = M.assign(ov=ov)[ov >= 0.5 * (M["r1"] - M["r0"])]
    M = M.sort_values("ov", ascending=False).drop_duplicates("index")
    return I.loc[M["index"].to_numpy()].reset_index(drop=True)


def _pairs(IA, IB, E):
    """Every interval of A against every interval of B on the same ray: separation g along the ray, normal
    separation gn = g |n.e| at the face of B that bounds it, that face's normal n and point p."""
    P = IA.merge(IB, on="ray", suffixes=("a", ""))
    after = ((P["s0"] - P["s1a"]) >= (P["s0a"] - P["s1"])).to_numpy()          # B after A along the ray
    e = E[P["ray"].to_numpy()]
    nA = np.where(after[:, None], P[["n1xa", "n1ya", "n1za"]].to_numpy(), P[["n0xa", "n0ya", "n0za"]].to_numpy())
    nB = np.where(after[:, None], P[["n0x", "n0y", "n0z"]].to_numpy(), P[["n1x", "n1y", "n1z"]].to_numpy())
    pB = np.where(after[:, None], P[["p0x", "p0y", "p0z"]].to_numpy(), P[["p1x", "p1y", "p1z"]].to_numpy())
    neA, neB = np.abs((nA * e).sum(1)), np.abs((nB * e).sum(1))
    g = np.where(after, P["s0"] - P["s1a"], P["s0a"] - P["s1"])
    out = pd.DataFrame(dict(ray=P["ray"].to_numpy(), axis=np.argmax(np.abs(e), 1), g=g, gn=g * neB,
                            nx=nB[:, 0], ny=nB[:, 1], nz=nB[:, 2], px=pB[:, 0], py=pB[:, 1], pz=pB[:, 2]))
    keep = (neA >= NE_MIN) & (neB >= NE_MIN) & (out["gn"] < G_MAX) & (out["g"] > -G_NEG)
    return out[keep].reset_index(drop=True)


def _rows(P, c, v):
    """d(gn)/du = -(n, r x n) for a correction u = (dd, domega) about the current centre c + d of B,
    r = p - c - d with p the current point of B."""
    n = P[["nx", "ny", "nz"]].to_numpy()
    r = P[["px", "py", "pz"]].to_numpy() - c - v[:3]
    return -np.hstack([n, np.cross(r, n)])


def _compose(v, u):
    """The motion v = (d, omega) followed by the correction u = (dd, domega) about the current centre c + d:
    d + dd, and the rotation R(domega) R(omega) as one rotation vector."""
    from scipy.spatial.transform import Rotation
    w = (Rotation.from_rotvec(u[3:]) * Rotation.from_rotvec(v[3:])).as_rotvec()
    return np.concatenate([v[:3] + u[:3], w])


def _isolated(P, G):
    """Overlapping pairs (gn < -TOL) on a ray none of whose four neighbouring rays of the same grid carries an
    overlapping pair: a fold, a burr or a crease tip of one scan, not a collision of the two solids."""
    bad = P["gn"].to_numpy() < -TOL
    out = np.zeros(len(P), bool)
    if not bad.any():
        return out
    rays = set(P["ray"].to_numpy()[bad])
    offs = np.array([g_[8] for g_ in G])
    for k in np.flatnonzero(bad):
        r = int(P["ray"].iloc[k])
        b = int(np.searchsorted(offs, r, side="right") - 1)
        _, _, _, _, _, _, n0, n1, off = G[b]
        i, j = divmod(r - off, n1)
        nb = [off + i2 * n1 + j2 for i2, j2 in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1))
              if 0 <= i2 < n0 and 0 <= j2 < n1]
        out[k] = not any(n_ in rays for n_ in nb)
    return out


def _crop(mesh, lo, hi):
    """The triangles of a mesh with a vertex inside the box lo..hi, as a light mesh."""
    import trimesh
    V, F = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    inside = np.all((V >= lo) & (V <= hi), axis=1)
    return trimesh.Trimesh(V, F[inside[F].any(axis=1)], process=False)


def _pass(IA, B0, S0B, G, E, c, v, iters, hist=None):
    """Corrections of v on one ray grid until no pair overlaps by more than TOL. Every correction u minimises
    sum min(0, gn + a.u - MARGIN)^2 + LAM |v + u|_W^2 within the trust region STEP: a bounded linear least-squares
    problem in six unknowns that always has a solution, overlap removed first, motion kept small second.
    Returns (v, P, iterations)."""
    from scipy.optimize import least_squares
    w = np.sqrt(LAM) * np.array([1.0, 1.0, 1.0, ROT_ARM, ROT_ARM, ROT_ARM])
    lb = [-STEP[0]] * 3 + [-STEP[1]] * 3
    ub = [STEP[0]] * 3 + [STEP[1]] * 3
    xs = [1.0, 1.0, 1.0, 1.0 / ROT_ARM, 1.0 / ROT_ARM, 1.0 / ROT_ARM]
    for it in range(iters + 1):
        T = _rigid(v, c)
        IB = _matched(_moved(B0, T), _moved(S0B, T), G, E)
        if isinstance(IA, list):                                # several neighbours: the pairs of each, never their union
            P = pd.concat([_pairs(I_, IB, E) for I_ in IA], ignore_index=True)
        else:
            P = _pairs(IA, IB, E)
        P["isolated"] = _isolated(P, G)
        gn = P["gn"].to_numpy()
        real = ~P["isolated"].to_numpy()
        if hist is not None:
            hist.append(dict(min_gn=float(gn[real].min()) if real.any() else 0.0,
                             overlapping=int((gn[real] < -TOL).sum()), d=float(np.linalg.norm(v[:3])),
                             rot_deg=float(np.degrees(np.linalg.norm(v[3:])))))
        if not real.any() or gn[real].min() >= -TOL or it == iters:
            break
        act = (gn < 1.0) & real                                 # pairs a step of the trust region can reach
        Ar, g = _rows(P[act], c, v), gn[act]

        def res(u):
            return np.concatenate([np.minimum(0.0, g + Ar @ u - MARGIN), w * (v + u)])

        def jac(u):
            viol = (g + Ar @ u - MARGIN) < 0.0
            return np.vstack([Ar * viol[:, None], np.diag(w)])

        v = _compose(v, least_squares(res, np.zeros(6), jac=jac, bounds=(lb, ub), x_scale=xs, method="trf").x)
    return v, P, it


def fit(name_a, name_b, q, recalculate=False):
    """The numerical assembly of the scans of A and B, B starting at t_q: the smallest rigid motion v = (d, omega)
    of B about the centroid of the joint after which no pair of faces overlaps (coarse, then fine rays), the
    joint points of the design recast on the moved B, and the final pairs. Returns a dict with v, J (joint
    points with a column 'spike'), P (pairs of the fine grid), converged, min_gn, iters, seconds."""
    import time
    path = os.path.join(ASM_DIR, f"fit_{name_a}_{name_b}_q{q[0]:+d}{q[1]:+d}{_tag()}.pkl")
    if os.path.exists(path) and not recalculate:
        with open(path, "rb") as f:
            return pickle.load(f)
    t0 = time.time()
    D = design_joints(q)
    J0 = joint(name_a, name_b, q)
    spike_k = set(J0["k"][_spikes(J0)])
    c = J0[["x", "y", "z"]].to_numpy().mean(0)
    T_q = neighbor_transform(q)
    A, s0 = scan_mesh(name_a), sp.cast_mesh()
    B0 = scan_mesh(name_b)
    B0.apply_transform(T_q)
    S0B = s0.copy()
    S0B.apply_transform(T_q)
    lo = np.maximum(A.bounds[0], B0.bounds[0]) - 5.0
    hi = np.minimum(A.bounds[1], B0.bounds[1]) + 5.0
    A_c, B_c, S0_c, S0B_c = (_crop(m_, lo - 25.0, hi + 25.0) for m_ in (A, B0, s0, S0B))   # B moves a few mm at most
    v, its, hist = np.zeros(6), [], []
    for k_, ((hv, hh), n_it) in enumerate(zip(RAYS, ITERS)):
        G, E = _rays(lo, hi, hv, hh)
        h_ = []
        v, P, it = _pass(_matched(A_c, S0_c, G, E), B_c, S0B_c, G, E, c, v, n_it, h_)
        hist += [dict(pass_=k_, **h) for h in h_]
        its.append(it)
    # the joint points of the design on the moved B
    WA = module_walls(name_a)[(q, "A")]
    T = _rigid(v, c)
    mv = _moved(B0, T)
    z_top = max(mv.bounds[1, 2], s0.bounds[1, 2]) + 50.0
    # the design wall of B on each ray, shifted by the motion of B along z at that point, picks the scan wall
    ref = np.array([(r.up_top, r.up_bot) if r.below == "A" else (r.lo_top, r.lo_bot) for r in D.itertuples()])
    mid = np.column_stack([D["x"].to_numpy(), D["y"].to_numpy(), ref.mean(1)])
    dz_b = (mid @ T[:3, :3].T + T[:3, 3] - mid)[:, 2]
    Wb = [_scan_wall(w, (rf[0] + dz_, rf[1] + dz_))
          for w, rf, dz_ in zip(_walls_scan(mv, D[["x", "y"]].to_numpy(), z_top), ref, dz_b)]
    J = _joint_rows(D, WA, Wb)
    J = J.assign(spike=J["k"].isin(spike_k).to_numpy())
    real = ~P["isolated"].to_numpy() if len(P) else np.zeros(0, bool)
    gn = P["gn"].to_numpy()
    out = dict(v=v, J=J, P=P, converged=bool(not real.any() or gn[real].min() >= -TOL),
               min_gn=float(gn[real].min()) if real.any() else 0.0, n_isolated=int((~real).sum()),
               min_isolated=float(gn[~real].min()) if (~real).any() else 0.0, iters=its, history=hist,
               seconds=time.time() - t0)
    os.makedirs(ASM_DIR, exist_ok=True)
    with sp._atomic(path) as f:
        pickle.dump(out, f)
    return out


def seat(name_a, name_b, q, recalculate=False):
    """(v, J) of fit(): the motion of B and the joint points after the assembly."""
    r = fit(name_a, name_b, q, recalculate)
    return r["v"], r["J"]


def _fit_job(job):
    a, b, q, rec = job
    sp.CAST = True
    fit(a, b, q, recalculate=rec)
    return job


def fit_all(series="E", recalculate=False, workers=6):
    """fit() for every pair and position of the series, in parallel processes."""
    from concurrent.futures import ProcessPoolExecutor
    names = modules(series)
    jobs = [(a, b, q, recalculate) for i, a in enumerate(names) for b in names[i + 1:] for q in QUARTERS
            if not design_joints(q).empty]
    with ProcessPoolExecutor(workers) as ex:
        for _ in ex.map(_fit_job, jobs):
            pass


def contact_zones(J, contact=CONTACT, link=ZONE):
    """Zone label of every point: 0 without contact, 1..n for the contact points (g < contact) grouped by single
    linkage at the distance link in plan."""
    from scipy.cluster.hierarchy import fcluster, linkage
    lab = np.zeros(len(J), int)
    c = np.flatnonzero(J["g"].to_numpy() < contact)
    if len(c) == 1:
        lab[c] = 1
    elif len(c) > 1:
        lab[c] = fcluster(linkage(J[["x", "y"]].to_numpy()[c], "single"), link, "distance")
    return lab


def assembled(name_a, name_b, q):
    """(v, J, P) after the assembly, scan spikes removed from the joint points; J gets the column 'on' (True where
    B lies on A)."""
    r = fit(name_a, name_b, q)
    J = r["J"][~r["J"]["spike"]].copy()
    J["on"] = (J["below"] == "A").to_numpy()
    return r["v"], J, r["P"]


def assembled_table(series="E", recalculate=False):
    """One row per joint (A, B, q) after the assembly: translation |d| and its parts, rotation, convergence and
    the deepest remaining overlap of any pair, contact anywhere (pairs with normal separation < CONTACT) split
    into flat faces (|n_z| >= 0.7, contact_faces) and steep faces, the walls of the slits and the inclined facets
    at the creases (contact_walls), and at the joint points
    of the design the contact share, the gaps on both faces and the play (smallest gap where B lies under A)."""
    path = os.path.join(ASM_DIR, f"assembled_{series}{_tag()}.pkl")
    if os.path.exists(path) and not recalculate:
        with open(path, "rb") as f:
            return pickle.load(f)
    names = modules(series)
    rows = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            for q in QUARTERS:
                if design_joints(q).empty:
                    continue
                r = fit(a, b, q)
                v, J, P = assembled(a, b, q)
                on = J["on"].to_numpy()
                cP = P[(P["gn"] < CONTACT) & ~P["isolated"]]
                face = np.abs(cP["nz"].to_numpy()) >= 0.7
                z = contact_zones(J)
                rows.append(dict(A=a, B=b, q=q, dx=v[0], dy=v[1], dz=v[2], d=np.linalg.norm(v[:3]),
                                 rot_deg=np.degrees(np.linalg.norm(v[3:])), converged=r["converged"],
                                 min_gn=r["min_gn"], n_isolated=r["n_isolated"], min_isolated=r["min_isolated"],
                                 seconds=r["seconds"], contact_pairs=len(cP),
                                 contact_faces=int(face.sum()), contact_walls=int((~face).sum()),
                                 n=len(J), contact=(z > 0).mean(), contact_area=(z > 0).sum() * GRID ** 2,
                                 zones=int(z.max()), g_min=J["g"].min(), g_med=J["g"].median(),
                                 g_on=J.loc[on, "g"].median(), g_under=J.loc[~on, "g"].median(),
                                 play=J.loc[~on, "g"].min(), g_p95=J["g"].quantile(0.95),
                                 spikes=int(r["J"]["spike"].sum()), n_all=len(r["J"])))
    out = pd.DataFrame(rows)
    os.makedirs(ASM_DIR, exist_ok=True)
    with sp._atomic(path) as f:
        pickle.dump(out, f)
    return out


def modules(series="E"):
    """The first scan of every module of the series."""
    first = {}
    for s in sorted(sp.resolve(series), key=lambda s: sp.SCAN_REGISTRY[s]["date"]):
        first.setdefault(sp.SCAN_REGISTRY[s]["specimen"], s)
    return [first[m] for m in sorted(first)]


def pair_table(series="E", recalculate=False):
    """One row per joint (A, B, q): number of joint points, smallest gap, share and area of the blocked
    points (g < 0) and the share of those caused by the position."""
    path = os.path.join(ASM_DIR, f"pairs_{series}{_tag()}.pkl")
    if os.path.exists(path) and not recalculate:
        with open(path, "rb") as f:
            return pickle.load(f)
    names = modules(series)
    rows = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            for q in QUARTERS:
                J = joint(a, b, q)
                if J.empty:
                    continue
                bl = J["g"] < 0
                by_pos = bl & (J["position"] < J["thickness"])
                rows.append(dict(A=a, B=b, q=q, n=len(J), g_min=J["g"].min(), blocked=bl.mean(),
                                 blocked_area=bl.sum() * GRID ** 2, pos_share=(by_pos.sum() / bl.sum()) if bl.any()
                                 else np.nan, g_mean=J["g"].mean(), g0_mean=J["g0"].mean()))
    out = pd.DataFrame(rows)
    with sp._atomic(path) as f:
        pickle.dump(out, f)
    return out


# ===================================================================
# plots for the notebook (scan_assembly.ipynb)
# ===================================================================

def plot_joint(name_a, name_b, q, ax=None):
    """The gap g of one joint in plan (module below), blocked points (g < 0) circled in black, and the
    split of g - g_0 into its position and thickness parts."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    J = joint(name_a, name_b, q)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw=dict(width_ratios=[1.6, 1]))
    sc = axs[0].scatter(J["y"], J["x"], c=J["g"], cmap="coolwarm_r", norm=TwoSlopeNorm(0.0, min(J["g"].min(), -0.1),
                                                                                     max(J["g"].max(), 0.1)), s=4)
    bl = J["g"] < 0
    axs[0].scatter(J["y"][bl], J["x"][bl], s=10, facecolors="none", edgecolors="k", lw=0.4)
    axs[0].set_aspect("equal"); axs[0].set_xlabel("y [mm]"); axs[0].set_ylabel("x [mm]")
    axs[0].set_title(f"gap g of {name_a} and {name_b} at q = {q}, blocked {100 * bl.mean():.1f} %")
    fig.colorbar(sc, ax=axs[0], label="g [mm]")
    axs[1].scatter(J["position"], J["thickness"], s=2, c=np.where(bl, "tab:red", "0.7"))
    g0 = J["g0"].median()
    xs = np.array([J["position"].min(), J["position"].max()])
    axs[1].plot(xs, -g0 - xs, "k", lw=0.8, label="g = 0")
    axs[1].set_xlabel("position part [mm]"); axs[1].set_ylabel("thickness part [mm]"); axs[1].legend()
    fig.tight_layout()
    return fig


def plot_summary(series="E"):
    """Over all joints of the series: the blocked share of every joint and the share of its blocked
    points caused by the position, joint by joint."""
    import matplotlib.pyplot as plt
    P = pair_table(series).sort_values("blocked", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(11, 3.2))
    ax.bar(P.index, 100 * P["blocked"], color="tab:red", width=0.8, label="blocked share of the joint [%]")
    ax2 = ax.twinx()
    ax2.plot(P.index, 100 * P["pos_share"], "k.", ms=3, label="caused by position [%]")
    ax.set_xlabel("joint (pair and position), sorted"); ax.set_ylabel("blocked [%]"); ax2.set_ylabel("by position [%]")
    ax2.set_ylim(0, 105)
    fig.legend(loc="upper right", bbox_to_anchor=(0.9, 0.95), fontsize=8)
    fig.tight_layout()
    return fig


def k3d_assembly(name_a, neighbors=None, height=640):
    """3-D view of a scanned module A with scanned modules on its four diagonal neighbor positions t_q,
    every module in the pose of its own alignment, and the joint points at the top of the lower facet
    coloured by the gap g as built (coolwarm on the true min..max of all joints, white at g = 0, blue g < 0
    = blocked).

    neighbors: {q: name}; None places the next modules of the series after A on the four positions."""
    import k3d
    import scan_plots as spl
    if neighbors is None:
        names = modules(sp.SCAN_REGISTRY[name_a]["group"])
        others = [n for n in names if n != name_a] or [name_a]
        i = names.index(name_a) if name_a in names else 0
        neighbors = {q: others[(i + k) % len(others)] for k, q in enumerate(QUARTERS)}
    joints = {q: joint(name_a, b, q) for q, b in neighbors.items()}
    joints = {q: J for q, J in joints.items() if not J.empty}
    G = np.concatenate([J["g"].to_numpy() for J in joints.values()])
    vmin, vmax = min(float(G.min()), -0.1), max(float(G.max()), 0.1)
    # coolwarm centred at g = 0 (white = contact), as TwoSlopeNorm(0, min, max) in plot_joint
    import matplotlib.pyplot as plt
    cw, p0 = plt.get_cmap("coolwarm"), -vmin / (vmax - vmin)
    cmap = []
    for s in np.linspace(0.0, 1.0, 65):
        r, g_, b_, _ = cw(0.5 * s / p0 if s <= p0 else 0.5 + 0.5 * (s - p0) / (1.0 - p0))
        cmap.extend([float(s), float(r), float(g_), float(b_)])

    plot = k3d.plot(grid_visible=False, height=height, camera_auto_fit=True)
    m = sp.get_aligned_mesh(name_a)
    plot += k3d.mesh(m.vertices.astype(np.float32), m.faces.astype(np.uint32), color=0xd9c39a,
                     flat_shading=False, side="double", name=f"A: {sp.label(name_a)}")
    for q, b in neighbors.items():
        mb = _placed(sp.get_aligned_mesh(b), q)            # the light mesh for the view
        plot += k3d.mesh(mb.vertices.astype(np.float32), mb.faces.astype(np.uint32), color=0x9fb59a,
                         opacity=0.85, flat_shading=False, side="double", name=f"B {q}: {sp.label(b)}")
    pts = None
    for q, J in joints.items():
        pts = k3d.points(J[["x", "y", "z"]].to_numpy(np.float32), attribute=J["g"].to_numpy(np.float32),
                         color_map=cmap, color_range=[vmin, vmax],
                         point_size=3.0, shader="flat", name=f"gap g at q = {q}")
        plot += pts
    if pts is not None:
        plot.colorbar_object_id = pts.id
    n_bl = int((G < 0).sum())
    plot += k3d.text2d(f"A = {sp.label(name_a)}, neighbors " + ", ".join(sp.label(b) for b in neighbors.values())
                       + f"  |  gap g {vmin:.1f} .. {vmax:.1f} mm, blocked (g < 0) {100 * n_bl / len(G):.1f} %"
                       + " of the joint points", position=(0.02, 0.02), reference_point="lt", color=0x000000,
                       size=1.0, label_box=True, name="title")
    return spl.add_k3d_axes(plot)


# ===================================================================
# slab of scanned modules: an n_x x n_y rectangle with half (V, H) and quarter (Q) pieces
# ===================================================================
#
# The rectangle of the assembly finder (01_Symmetric_Waterbomb/scripts/assembly_finder.py, lattice_pieces): a piece
# on every lattice site (i, j), 0 <= i <= 2 n_x, 0 <= j <= 2 n_y, i + j even; full modules E inside, halves on the
# edges (V on the left and right edges i = 0, 2 n_x, H on the bottom and top edges j = 0, 2 n_y), quarters Q at the
# corners. A piece is a scanned module cut in the middle in its own aligned frame, by the plane x = 0 (V), y = 0 (H)
# or both (Q), the side kept that lies inside the rectangle; the two halves of one cut module go to the two opposite
# edges and its four quarters to the four corners, as a module cut on site would. S_0 is cut the same way.
#
# Design pose of a site: T0_s = T0_r T(q) along the build order (breadth-first from module 0 at site (1, 1), q the
# direction from the reference r to the new site), T(q) the neighbor placement of the pair (neighbor_transform).
# Build: the pieces are set in that order; piece k receives the smallest rigid motion v_k = (d_k, omega_k) about the
# centre of its overlap with the pieces already set after which none of its faces overlaps any of them (the
# corrections of _pass against the union of the placed pieces), F_k = R(v_k) T0_k. Module 0 is the reference
# (v_0 = 0). The motion of a piece accumulates the misfit of every joint on its path from module 0; to first order
#     d_k = sum over the steps (r -> s) of its path of delta_rs,
# with delta_rs the correction of the pair (r, s) alone, so its mean grows with the path length m and its scatter
# with sqrt(m) if the steps are independent. A piece set against two placed neighbours is held by both, which this
# sum does not contain: slab_table compares both.

SLAB_DIR = os.path.join(ASM_DIR, "slab")
SWEEPS = 4               # relaxation sweeps after the build (slab_fit relax=True)
SLAB_VERSION = "_n"      # cache tag: "_n" = the pairs of every neighbour on its own; "" = their union (former, too stiff)
JOINT_MAX = 10.0         # a joint wall farther than this from its design place belongs to another facet [mm]


def slab_sites(n_x, n_y):
    """The pieces of the n_x x n_y rectangle: site (i, j), kind (E, V, H, Q), the sides kept in the piece's own frame
    (sign of x, sign of y, 0 = both), in breadth-first build order from (1, 1) with the reference and the step q."""
    sites = {}
    for i in range(2 * n_x + 1):
        for j in range(2 * n_y + 1):
            if (i + j) % 2:
                continue
            ex, ey = i in (0, 2 * n_x), j in (0, 2 * n_y)
            kx = 0 if not ex else (1 if i == 0 else -1)
            ky = 0 if not ey else (1 if j == 0 else -1)
            kind = "Q" if ex and ey else "V" if ex else "H" if ey else "E"
            sites[(i, j)] = dict(i=i, j=j, kind=kind, keep_x=kx, keep_y=ky)
    from collections import deque
    order, ref, seen, queue = [(1, 1)], {(1, 1): (None, None)}, {(1, 1)}, deque([(1, 1)])
    while queue:
        s = queue.popleft()
        for q in QUARTERS:
            t = (s[0] + q[0], s[1] + q[1])
            if t in sites and t not in seen:
                seen.add(t); order.append(t); ref[t] = (s, q); queue.append(t)
    return [dict(sites[s], ref=ref[s][0], q=ref[s][1], step=k) for k, s in enumerate(order)]


def slab_assignment(n_x, n_y, series="E", names=None):
    """Scan of every piece: a full module per E, one cut module for the two halves of a V row (left and right edge
    at the same j) and of an H column (bottom and top at the same i), one for the four quarters. Modules are taken in
    the order of `names` (default: the first scan of every module of the series) and reused cyclically when the
    series has fewer modules than the slab needs; `reused` marks those pieces."""
    names = list(names or modules(series))
    pieces = slab_sites(n_x, n_y)
    groups = []
    for p in pieces:
        key = {"E": ("E", p["i"], p["j"]), "V": ("V", p["j"]), "H": ("H", p["i"]), "Q": ("Q",)}[p["kind"]]
        if key not in groups:
            groups.append(key)
    use = {g: names[k % len(names)] for k, g in enumerate(groups)}
    for p in pieces:
        key = {"E": ("E", p["i"], p["j"]), "V": ("V", p["j"]), "H": ("H", p["i"]), "Q": ("Q",)}[p["kind"]]
        p["scan"] = use[key]
        p["reused"] = len(groups) > len(names) and groups.index(key) >= len(names)
    return pieces, len(groups)


def _cut(mesh, keep_x, keep_y):
    """The part of a mesh in its own frame on the kept side of x = 0 and y = 0 (0 = no cut), triangles with their
    centroid on the kept side, no cap (the cut faces lie on the edge of the slab, where no neighbour is)."""
    import trimesh
    V, F = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    c = V[F].mean(1)
    ok = np.ones(len(F), bool)
    if keep_x:
        ok &= keep_x * c[:, 0] >= 0.0
    if keep_y:
        ok &= keep_y * c[:, 1] >= 0.0
    m = trimesh.Trimesh(V, F[ok], process=False)
    m.remove_unreferenced_vertices()
    return m


_MESH = {}


MESH_CACHE = 3           # full-resolution scans kept in memory at once (a 2 x 3 slab ran out of memory with all)


def _scan_once(name):
    """scan_mesh(name), the last MESH_CACHE scans kept in memory (a copy is returned, the pieces are cut and moved)."""
    if name not in _MESH:
        while len(_MESH) >= MESH_CACHE:
            _MESH.pop(next(iter(_MESH)))
        _MESH[name] = scan_mesh(name)
    return _MESH[name].copy()


def _union(meshes):
    import trimesh
    return trimesh.util.concatenate(meshes)


def _fit_piece(B0, S0B, nbrs, v, c=None):
    """The smallest correction v (about c) of the piece B0 (design pose, with its S_0 piece) after which it
    overlaps none of the meshes nbrs = [(scan, S_0), ...] in their current poses. Returns v, c, converged, min_gn,
    isolated pairs, iterations."""
    lo_b, hi_b = B0.bounds
    if not nbrs:
        return v, 0.5 * (lo_b + hi_b) if c is None else c, True, 0.0, 0, []
    lo = np.min([np.maximum(m.bounds[0], lo_b) for m, _ in nbrs], axis=0) - 5.0
    hi = np.max([np.minimum(m.bounds[1], hi_b) for m, _ in nbrs], axis=0) + 5.0
    if c is None:
        c = 0.5 * (lo + hi)
    B_c, SB_c = _crop(B0, lo - 25.0, hi + 25.0), _crop(S0B, lo - 25.0, hi + 25.0)
    N_c = [(_crop(m, lo - 25.0, hi + 25.0), _crop(s, lo - 25.0, hi + 25.0)) for m, s in nbrs]
    its, P = [], None
    for (hv, hh), n_it in zip(RAYS, ITERS):
        G, E = _rays(lo, hi, hv, hh)
        IA = [_matched(m, s, G, E) for m, s in N_c]     # the intervals of every neighbour on its own (a union of two
        v, P, it = _pass(IA, B_c, SB_c, G, E, c, v, n_it)   # neighbours that overlap breaks the entry-exit pairing)
        its.append(it)
    real = ~P["isolated"].to_numpy() if len(P) else np.zeros(0, bool)
    gn = P["gn"].to_numpy() if len(P) else np.zeros(0)
    return (v, c, bool(not real.any() or gn[real].min() >= -TOL), float(gn[real].min()) if real.any() else 0.0,
            int((~real).sum()), its)


def _touching(a, b, pad=10.0):
    return bool(np.all(a.bounds[0] <= b.bounds[1] + pad) and np.all(a.bounds[1] >= b.bounds[0] - pad))


def slab_fit(n_x, n_y, series="E", names=None, relax=True, recalculate=False, verbose=True):
    """The build of the n_x x n_y slab from the scans (see the comment above): every piece with its site, kind, scan,
    design pose T0, motion v and final pose F, convergence and the deepest remaining overlap. With relax, the build
    is followed by up to SWEEPS sweeps in build order, in which every piece but module 0 is set again against all its
    neighbours in their current poses (block Gauss-Seidel), until no piece overlaps; the motions of the build alone
    are kept as v_build. Cached."""
    import time
    tag = "" if names is None else "_" + "-".join(n[:3] for n in names)
    path = os.path.join(SLAB_DIR, f"slab_{n_x}x{n_y}_{series}{tag}{'_r' if relax else ''}{SLAB_VERSION}{_tag()}.pkl")
    if os.path.exists(path) and not recalculate:
        with open(path, "rb") as f:
            return pickle.load(f)
    t0 = time.time()
    pieces, n_mod = slab_assignment(n_x, n_y, series, names)
    s0_full = sp.cast_mesh()
    placed = {}                                               # site -> (scan piece, S_0 piece) in world pose
    for p in pieces:
        s = (p["i"], p["j"])
        T0 = np.eye(4) if p["ref"] is None else placed[p["ref"]]["T0"] @ neighbor_transform(p["q"])
        B0 = _cut(_scan_once(p["scan"]), p["keep_x"], p["keep_y"])
        S0B = _cut(s0_full, p["keep_x"], p["keep_y"])
        B0.apply_transform(T0); S0B.apply_transform(T0)
        nbr = [t for t, d in placed.items() if _touching(d["mesh"], B0)]
        v, c, conv, min_gn, n_iso, its = _fit_piece(B0, S0B, [(placed[t]["mesh"], placed[t]["s0"]) for t in nbr],
                                                   np.zeros(6))
        T = _rigid(v, c)
        placed[s] = dict(T0=T0, F=T @ T0, mesh=_moved(B0, T), s0=_moved(S0B, T), v=v, c=c, B0=B0, S0B=S0B)
        p.update(T0=T0, F=T @ T0, v=v, c=c, v_build=v.copy(), neighbors=[tuple(t) for t in nbr], converged=conv,
                 converged_build=conv, min_gn=min_gn, min_gn_build=min_gn, n_isolated=n_iso, iters=its)
        if verbose:
            print(f"  {p['step']:2d} site {s} {p['kind']} {p['scan']}: |d| {np.linalg.norm(v[:3]):5.2f} mm, "
                  f"{np.degrees(np.linalg.norm(v[3:])):4.2f} deg, against {len(nbr)}, "
                  f"{'ok' if conv else 'OVERLAP %.2f' % min_gn}", flush=True)
    sweeps = 0
    while relax and sweeps < SWEEPS and not all(p["converged"] for p in pieces):
        sweeps += 1
        for p in pieces[1:]:
            s, d = (p["i"], p["j"]), placed[(p["i"], p["j"])]
            nbr = [t for t in placed if t != s and _touching(placed[t]["mesh"], d["mesh"])]
            v, c, conv, min_gn, n_iso, its = _fit_piece(d["B0"], d["S0B"],
                                                       [(placed[t]["mesh"], placed[t]["s0"]) for t in nbr],
                                                       d["v"], d["c"])
            T = _rigid(v, c)
            d.update(F=T @ d["T0"], mesh=_moved(d["B0"], T), s0=_moved(d["S0B"], T), v=v)
            p.update(F=T @ d["T0"], v=v, neighbors_all=[tuple(t) for t in nbr], converged=conv, min_gn=min_gn,
                     n_isolated=n_iso)
        if verbose:
            bad = [(p["i"], p["j"]) for p in pieces if not p["converged"]]
            print(f"  sweep {sweeps}: {len(bad)} pieces overlap {bad}", flush=True)
    out = dict(n_x=n_x, n_y=n_y, series=series, pieces=pieces, n_modules=n_mod, seconds=time.time() - t0,
               S=neighbor_translation(), sweeps=sweeps, relaxed=relax)
    os.makedirs(SLAB_DIR, exist_ok=True)
    with sp._atomic(path) as f:
        pickle.dump(out, f)
    return out


def _depth(pieces):
    """Path length m of every piece from module 0 along the build order."""
    by = {(p["i"], p["j"]): p for p in pieces}
    m = {}
    for p in pieces:
        m[(p["i"], p["j"])] = 0 if p["ref"] is None else m[p["ref"]] + 1
    return m


def slab_joints(slab, recalculate=False):
    """Joint points of every pair of neighbouring pieces in the built slab: the design joints of the pair (design_joints
    of the direction q from k to l), the scan walls of k in its own frame and of l in the pose of l relative to k,
    the gap g against the design gap g_0. One row per point, with the pair. Cached next to the slab."""
    path = os.path.join(SLAB_DIR, f"joints_{slab['n_x']}x{slab['n_y']}_{slab['series']}"
                                  f"{'_r' if slab.get('relaxed') else ''}{SLAB_VERSION}{_tag()}.pkl")
    if os.path.exists(path) and not recalculate:
        with open(path, "rb") as f:
            return pickle.load(f)
    out = _slab_joints(slab)
    os.makedirs(SLAB_DIR, exist_ok=True)
    with sp._atomic(path) as f:
        pickle.dump(out, f)
    return out


def _slab_joints(slab):
    pieces = slab["pieces"]
    by = {(p["i"], p["j"]): p for p in pieces}
    rows = []
    for p in pieces:
        k = (p["i"], p["j"])
        for q in QUARTERS:
            l = (k[0] + q[0], k[1] + q[1])
            if l not in by or l < k:
                continue
            D = design_joints(q)
            if D.empty:
                continue
            pk, pl = by[k], by[l]
            Mk = _cut(_scan_once(pk["scan"]), pk["keep_x"], pk["keep_y"])
            Ml = _cut(_scan_once(pl["scan"]), pl["keep_x"], pl["keep_y"])
            rel = np.linalg.inv(pk["F"]) @ pl["F"]                   # pose of l in the frame of k
            Ml.apply_transform(rel)
            xy = D[["x", "y"]].to_numpy()
            z_top = max(Mk.bounds[1, 2], Ml.bounds[1, 2]) + 50.0
            Wk, Wl = _walls_scan(Mk, xy, z_top), _walls_scan(Ml, xy, z_top)
            ref_k = np.array([(r.lo_top, r.lo_bot) if r.below == "A" else (r.up_top, r.up_bot) for r in D.itertuples()])
            ref_l = np.array([(r.up_top, r.up_bot) if r.below == "A" else (r.lo_top, r.lo_bot) for r in D.itertuples()])
            dT = rel @ np.linalg.inv(neighbor_transform(q))          # deviation of l from its design pose rel. to k
            mid = np.column_stack([xy, ref_l.mean(1)])
            dz = (mid @ dT[:3, :3].T + dT[:3, 3] - mid)[:, 2]
            WA = [_scan_wall(w, tuple(r)) for w, r in zip(Wk, ref_k)]
            WB = [_scan_wall(w, (r[0] + d, r[1] + d)) for w, r, d in zip(Wl, ref_l, dz)]
            J = _joint_rows(D, WA, WB)
            if J.empty:
                continue
            J = J[~_spikes(J)]
            J = J[(J["position"].abs() < JOINT_MAX) & (J["thickness"].abs() < JOINT_MAX)]   # a wall of another facet
            rows.append(J.assign(k=str(k), l=str(l), kind_k=pk["kind"], kind_l=pl["kind"]))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def slab_table(slab, series="E"):
    """One row per piece: site, kind, scan, path length m, motion d (and parts), rotation, number of placed
    neighbours it was set against, convergence; and the motion predicted by the sum of the pair corrections along
    its path (mean pair correction of each direction q from assembled_table)."""
    pieces = slab["pieces"]
    m = _depth(pieces)
    T = assembled_table(series)
    mean_q = {tuple(q): T[T["q"].apply(tuple) == tuple(q)][["dx", "dy", "dz"]].mean().to_numpy() for q in QUARTERS}
    by = {(p["i"], p["j"]): p for p in pieces}
    pred = {}
    rows = []
    for p in pieces:
        s = (p["i"], p["j"])
        pred[s] = np.zeros(3) if p["ref"] is None else pred[p["ref"]] + mean_q[tuple(p["q"])]
        d = p["v"][:3]
        rows.append(dict(step=p["step"], site=s, kind=p["kind"], scan=p["scan"], reused=p["reused"], m=m[s],
                         against=len(p["neighbors"]), dx=d[0], dy=d[1], dz=d[2], d=np.linalg.norm(d),
                         rot_deg=np.degrees(np.linalg.norm(p["v"][3:])), converged=p["converged"],
                         min_gn=p["min_gn"], px=pred[s][0], py=pred[s][1], pz=pred[s][2],
                         pd=np.linalg.norm(pred[s]), d_build=np.linalg.norm(p.get("v_build", p["v"])[:3]),
                         converged_build=p.get("converged_build", p["converged"])))
    return pd.DataFrame(rows)


def slab_size(slab):
    """The outer size of the built slab against the design L^A = (2 n_x S_x, 2 n_y S_y): the mean position of the
    cut planes of the left and right edge pieces along x and of the bottom and top edge pieces along y (the centre
    of a cut piece, its point (0, 0, z) at mid-height, moved by its final pose)."""
    pieces, S = slab["pieces"], slab["S"]
    n_x, n_y = slab["n_x"], slab["n_y"]
    zc = 0.5 * float(np.sum(sp.cast_mesh().bounds[:, 2]))

    def centre(p):
        return (p["F"] @ np.array([0.0, 0.0, zc, 1.0]))[:3]
    L = {}
    for ax, lo_i, hi_i, key in ((0, 0, 2 * n_x, "i"), (1, 0, 2 * n_y, "j")):
        lo = np.mean([centre(p)[ax] for p in pieces if p[key] == lo_i])
        hi = np.mean([centre(p)[ax] for p in pieces if p[key] == hi_i])
        L["xy"[ax]] = hi - lo
    design = np.array([2 * n_x * S[0], 2 * n_y * S[1]])
    return dict(L_x=L["x"], L_y=L["y"], L_x_design=design[0], L_y_design=design[1],
                dL_x=L["x"] - design[0], dL_y=L["y"] - design[1])


def _pair_delta(r_scan, s_scan, q):
    """Translation delta_rs of piece s set on piece r in the direction q by the assembly of the pair alone
    (fit, cut pieces taken as their full modules); the cache holds one order of every pair, the other order is
    its negative. None for two pieces of the same module."""
    if r_scan == s_scan:
        return None
    if modules().index(r_scan) < modules().index(s_scan):
        return fit(r_scan, s_scan, q)["v"][:3].copy()
    return -fit(s_scan, r_scan, (-q[0], -q[1]))["v"][:3]


def slab_network(n_x, n_y, series="E", names=None, sigma=None):
    """Eqs. slab-path to slab-network of the paper for the n_x x n_y slab: the pair corrections delta_rs of every
    joint, the closure error e_C of every cycle of four joints, the least-squares motions M of the network
    adjustment (module 0 fixed), the path sum of Eq. slab-path, and the effective resistance R_0k (grounded
    Laplacian). sigma: scatter of one joint, default the standard deviation of the pair corrections about the
    mean of their direction (assembled_table). Returns (pieces table, cycles table, sigma)."""
    pieces, _ = slab_assignment(n_x, n_y, series, names)
    idx = {(p["i"], p["j"]): k for k, p in enumerate(pieces)}
    joints = []
    for p in pieces:
        r = (p["i"], p["j"])
        for q in QUARTERS:
            s = (r[0] + q[0], r[1] + q[1])
            if s in idx and r < s:
                d = _pair_delta(p["scan"], pieces[idx[s]]["scan"], q)
                joints.append((idx[r], idx[s], q, d))
    n = len(pieces)
    B = np.zeros((len(joints), n))
    Dl = np.zeros((len(joints), 3))
    w = np.ones(len(joints))
    for e, (a, b, q, d) in enumerate(joints):
        B[e, a], B[e, b] = -1.0, 1.0
        if d is None:
            w[e] = 0.0
        else:
            Dl[e] = d
    L = B.T @ (w[:, None] * B)
    L0 = L[1:, 1:]
    M = np.zeros((n, 3))
    M[1:] = np.linalg.solve(L0, (B.T @ (w[:, None] * Dl))[1:])
    Lu = (B.T @ B)[1:, 1:]                                      # unit resistors, every joint
    R = np.zeros(n)
    R[1:] = np.diag(np.linalg.inv(Lu))
    # path sum along the build order
    path = np.zeros((n, 3))
    jd = {(a, b): d for a, b, q, d in joints}
    for p in pieces[1:]:
        k, rf = idx[(p["i"], p["j"])], idx[p["ref"]]
        d = jd.get((rf, k))
        d = -jd[(k, rf)] if d is None and jd.get((k, rf)) is not None else d
        path[k] = path[rf] + (d if d is not None else 0.0)
    m = _depth(pieces)
    if sigma is None:
        T = assembled_table(series)
        res = np.vstack([T[T["q"].apply(tuple) == tuple(q)][["dx", "dy", "dz"]].to_numpy()
                         - T[T["q"].apply(tuple) == tuple(q)][["dx", "dy", "dz"]].mean().to_numpy() for q in QUARTERS])
        sigma = float(np.sqrt(np.mean(res[:, :2] ** 2)))         # per in-plane component
    sx = lambda key, val: np.mean([M[k_, 0 if key == "i" else 1] for k_, p_ in enumerate(pieces) if p_[key] == val])
    size = dict(dL_x=sx("i", 2 * n_x) - sx("i", 0), dL_y=sx("j", 2 * n_y) - sx("j", 0))
    P = pd.DataFrame([dict(site=(p["i"], p["j"]), kind=p["kind"], scan=p["scan"], ell=m[(p["i"], p["j"])],
                           R=R[k], mx=M[k, 0], my=M[k, 1], mz=M[k, 2], m_net=np.linalg.norm(M[k]),
                           m_path=np.linalg.norm(path[k]), sd_net=sigma * np.sqrt(R[k]))
                      for k, p in enumerate(pieces)])
    # cycles of four joints around every lattice point (i, j) with i + j odd, all four sites present
    cyc = []
    for i in range(2 * n_x + 1):
        for j in range(2 * n_y + 1):
            if (i + j) % 2 == 0:
                continue
            ring = [(i, j - 1), (i + 1, j), (i, j + 1), (i - 1, j)]
            if not all(s in idx for s in ring):
                continue
            e, ok = np.zeros(3), True
            for u, v in zip(ring, ring[1:] + ring[:1]):
                a, b = idx[u], idx[v]
                d = jd.get((a, b))
                if d is None and jd.get((b, a)) is not None:
                    d = -jd[(b, a)]
                if d is None:
                    ok = False
                    break
                e = e + d
            cyc.append(dict(centre=(i, j), ok=ok, ex=e[0], ey=e[1], ez=e[2], e=np.linalg.norm(e) if ok else np.nan))
    P.attrs["size"] = size
    return P, pd.DataFrame(cyc), sigma


# ===================================================================
# placement by the facet centroids, and the overlaps it leaves (user 2026-11-23)
# ===================================================================
#
# The correction of _pass removes every overlap above TOL by a rigid motion, which can tilt a piece by several degrees to
# chase overlaps far below the scatter of a scan. Here a module is instead placed by its facets: every facet f of S_0
# with enough scan points gives the centroid c_f of its points, the centroid c0_f and the unit normal n_f of the design
# facet, and the small rigid motion u = (m, omega) about the mean centroid c minimises
#     sum_f [ n_f . (c_f + m + omega x (c_f - c) - c0_f) ]^2,
# one equation per facet (every facet counts once, however large or steep), the distance along the normal only (the
# centroid moves in plane where the scan has holes). Placed at their sites by these poses, the pieces of a slab are not
# corrected further, and the overlaps of every pair of neighbours are measured on the fine ray grid.

FACET_MIN = 300          # scan points a facet needs to give a centroid
FACET_SAMPLE = 200_000   # scan points sampled for the facet centroids


def facet_centroid_pose(name):
    """4x4 rigid motion of the aligned scan that places its facet centroids on the design planes (comment above),
    with the per-facet table (facet, points, normal offset before and after, inclination). Cached."""
    path = os.path.join(SLAB_DIR, f"facetpose_{name}{_tag()}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    from waterbomb.symmetric.scan import assign_points_to_facets
    r = sp._r(name)
    pts = np.asarray(r["pos_points"])
    rng = np.random.default_rng(0)
    pts = pts[rng.choice(len(pts), min(FACET_SAMPLE, len(pts)), replace=False)]
    ids, dist = assign_points_to_facets(pts, sp.nominal_mesh, sp.tri_face_id_nom)
    ok = dist < 5.0
    rows = []
    for f, poly in enumerate(sp.faces_nom):
        sel = ok & (ids == f)
        if sel.sum() < FACET_MIN:
            continue
        P = sp.X_nom[list(poly)]
        n = np.zeros(3)
        for i in range(len(P)):                                  # Newell normal of the design polygon
            a_, b_ = P[i], P[(i + 1) % len(P)]
            n += np.array([(a_[1] - b_[1]) * (a_[2] + b_[2]), (a_[2] - b_[2]) * (a_[0] + b_[0]),
                           (a_[0] - b_[0]) * (a_[1] + b_[1])])
        n /= np.linalg.norm(n)
        rows.append(dict(facet=f, n_pts=int(sel.sum()), c=pts[sel].mean(0), c0=P.mean(0), n=n,
                         incl_deg=float(np.degrees(np.arccos(min(1.0, abs(n[2])))))))
    c = np.mean([r_["c"] for r_ in rows], axis=0)
    A = np.array([np.concatenate([r_["n"], np.cross(r_["c"] - c, r_["n"])]) for r_ in rows])
    b = np.array([-(r_["n"] @ (r_["c"] - r_["c0"])) for r_ in rows])
    u = np.linalg.lstsq(A, b, rcond=None)[0]
    T = _rigid(u, c)
    tab = pd.DataFrame([dict(facet=r_["facet"], n_pts=r_["n_pts"], incl_deg=r_["incl_deg"],
                             off_before=float(r_["n"] @ (r_["c"] - r_["c0"])),
                             off_after=float(r_["n"] @ ((T[:3, :3] @ r_["c"] + T[:3, 3]) - r_["c0"])))
                        for r_ in rows])
    out = dict(T=T, u=u, c=c, facets=tab)
    os.makedirs(SLAB_DIR, exist_ok=True)
    with sp._atomic(path) as f:
        pickle.dump(out, f)
    return out


def slab_overlaps(n_x, n_y, series="E", names=None, pose="facet", hv=None, hh=None, recalculate=False):
    """Every pair of neighbouring pieces of the n_x x n_y slab placed at their sites without correction, each in the
    pose `pose` ("facet": facet_centroid_pose; "icp": the alignment alone): the overlapping rays (gn < -TOL, scan
    defects on single rays excluded), their median and largest depth, the area they cover, the share on steep faces
    (|n_z| < 0.7), and the smallest gap of the pair. Returns (pairs table, pieces)."""
    hv, hh = hv or RAYS[1][0], hh or RAYS[1][1]
    tag = "" if names is None else "_" + "-".join(n[:3] for n in names)
    path = os.path.join(SLAB_DIR, f"overlaps_{n_x}x{n_y}_{series}{tag}_{pose}{_tag()}.pkl")
    if os.path.exists(path) and not recalculate:
        with open(path, "rb") as f:
            return pickle.load(f)
    pieces, _ = slab_assignment(n_x, n_y, series, names)
    by = {(p["i"], p["j"]): p for p in pieces}
    s0 = sp.cast_mesh()
    T0 = {}
    for p in pieces:
        s = (p["i"], p["j"])
        T0[s] = np.eye(4) if p["ref"] is None else T0[p["ref"]] @ neighbor_transform(p["q"])
    cache = {}

    def placed(s):
        if s not in cache:
            p = by[s]
            Tf = facet_centroid_pose(p["scan"])["T"] if pose == "facet" else np.eye(4)
            m = _cut(_scan_once(p["scan"]), p["keep_x"], p["keep_y"]); m.apply_transform(T0[s] @ Tf)
            z = _cut(s0, p["keep_x"], p["keep_y"]); z.apply_transform(T0[s] @ Tf)
            cache[s] = (m, z)
        return cache[s]
    rows, pts = [], []
    for p in pieces:
        k = (p["i"], p["j"])
        for q in QUARTERS:
            l = (k[0] + q[0], k[1] + q[1])
            if l not in by or l < k:
                continue
            (A, SA), (B, SB) = placed(k), placed(l)
            lo = np.maximum(A.bounds[0], B.bounds[0]) - 5.0
            hi = np.minimum(A.bounds[1], B.bounds[1]) + 5.0
            if np.any(hi <= lo):
                continue
            G, E = _rays(lo, hi, hv, hh)
            cr = lambda m_: _crop(m_, lo - 25.0, hi + 25.0)
            P = _pairs(_matched(cr(A), cr(SA), G, E), _matched(cr(B), cr(SB), G, E), E)
            P["isolated"] = _isolated(P, G)
            real = P[~P["isolated"]]
            ov = real[real["gn"] < -TOL]
            area = np.where(ov["axis"].to_numpy() == 2, hv ** 2, hh ** 2).sum() if len(ov) else 0.0
            rows.append(dict(k=k, l=l, kind=f"{p['kind']}-{by[l]['kind']}", pairs=len(real), overlap_rays=len(ov),
                             depth_med=float(-ov["gn"].median()) if len(ov) else 0.0,
                             depth_max=float(-ov["gn"].min()) if len(ov) else 0.0, area_mm2=float(area),
                             steep=float((np.abs(ov["nz"]) < 0.7).mean()) if len(ov) else np.nan,
                             gap_min=float(real["gn"].min()) if len(real) else np.nan))
            pts.append(ov[["px", "py", "pz", "gn", "nz", "axis"]].assign(k=str(k), l=str(l)))
    for p in pieces:
        s = (p["i"], p["j"])
        p["F"] = T0[s] @ (facet_centroid_pose(p["scan"])["T"] if pose == "facet" else np.eye(4))
    out = (pd.DataFrame(rows), pieces, pd.concat(pts, ignore_index=True) if pts else pd.DataFrame())
    os.makedirs(SLAB_DIR, exist_ok=True)
    with sp._atomic(path) as f:
        pickle.dump(out, f)
    return out


# ===================================================================
# elastic accommodation of the overlaps (user 2026-11-23: does the elasticity of a fabricated module allow the assembly)
# ===================================================================
#
# An overlap of depth delta at a point between pieces k and l is taken up elastically when both facets bend away by
# delta together without cracking. A facet face (upper or lower face of a facet of S_0) bends as a strip clamped at the
# nearest crease of that face, at the distance L of the point from it; with t = h |n_z| its thickness normal to the facet,
# the deflection at which the clamped edge reaches the tensile strength f_ct is
#     w_cr = (2/3) eps_ct L^2 / t,        eps_ct = f_ct / E_c        (cantilever, w = P L^3 / (3 E I), sigma = P L t / (2 I)).
# A side face (a vertical wall of a slit or of the outline) can only deform in the plane of its facet and takes up
# nothing. The point is accommodated when delta <= w_cr,k + w_cr,l.

F_CT = 2.3               # tensile strength of the concrete [MPa]   (TODO: source in the paper)
E_C = 23800.0            # Young's modulus of the concrete [MPa]


def _faces_geometry():
    """Per polygon face of the nominal thick module: unit normal, side face or not, and its crease edges (edges shared
    with another non-side face of a different normal) as segments."""
    if "faces" in _MESH:
        return _MESH["faces"]
    X = np.asarray(sp.X_nom)
    normals, side = [], []
    for poly in sp.faces_nom:
        P = X[list(poly)]
        n = np.zeros(3)
        for i in range(len(P)):
            a_, b_ = P[i], P[(i + 1) % len(P)]
            n += np.array([(a_[1] - b_[1]) * (a_[2] + b_[2]), (a_[2] - b_[2]) * (a_[0] + b_[0]),
                           (a_[0] - b_[0]) * (a_[1] + b_[1])])
        n /= np.linalg.norm(n)
        normals.append(n)
        side.append(abs(n[2]) < 1e-3)
    from collections import defaultdict
    by_edge = defaultdict(list)
    for f, poly in enumerate(sp.faces_nom):
        for i in range(len(poly)):
            a_, b_ = poly[i], poly[(i + 1) % len(poly)]
            by_edge[(min(a_, b_), max(a_, b_))].append(f)
    creases = defaultdict(list)
    for (a_, b_), fs in by_edge.items():
        fs = [f for f in fs if not side[f]]
        for f in fs:
            if any(abs(normals[f] @ normals[g]) < np.cos(np.radians(1.0)) for g in fs if g != f):
                creases[f].append((X[a_], X[b_]))
    out = dict(normals=np.array(normals), side=np.array(side), creases=creases)
    _MESH["faces"] = out
    return out


def _seg_dist(p, a, b):
    ab = b - a
    s = np.clip(((p - a) @ ab) / (ab @ ab), 0.0, 1.0)
    return np.linalg.norm(p - (a + np.outer(s, ab)), axis=1)


def _w_cr(points_own):
    """w_cr of the face nearest to every point (own frame of a piece): 0 on side faces, (2/3) eps_ct L^2 / t else,
    with L the distance to the nearest crease of that face and t = h |n_z|. Returns (w_cr, face, L, side)."""
    from waterbomb.symmetric.scan import closest_on_surface
    G = _faces_geometry()
    _, _, tri = closest_on_surface(sp.nominal_mesh, points_own)
    face = np.asarray(sp.tri_face_id_nom)[tri]
    eps = F_CT / E_C
    h = sp.BASE_KWARGS["h"]
    w, L = np.zeros(len(points_own)), np.full(len(points_own), np.nan)
    side = G["side"][face]
    for f in np.unique(face):
        sel = np.flatnonzero(face == f)
        if G["side"][f] or not G["creases"].get(f):
            continue
        d = np.min([_seg_dist(points_own[sel], a_, b_) for a_, b_ in G["creases"][f]], axis=0)
        t = h * abs(G["normals"][f][2])
        L[sel] = d
        w[sel] = (2.0 / 3.0) * eps * d ** 2 / t
    return w, face, L, side


def slab_elastic(n_x, n_y, series="E", names=None, pose="facet"):
    """The overlapping points of slab_overlaps with the elastic capacity of both faces: delta = -g_n, w_cr of the face
    of each piece at the point, capacity = their sum, accommodated when delta <= capacity. Returns the points table."""
    T, pieces, Pts = slab_overlaps(n_x, n_y, series, names, pose)
    by = {str((p["i"], p["j"])): p for p in pieces}
    Pts = Pts.copy()
    P3 = Pts[["px", "py", "pz"]].to_numpy()
    cap = np.zeros(len(Pts))
    for col in ("k", "l"):
        wv, Lv, sv = np.zeros(len(Pts)), np.full(len(Pts), np.nan), np.zeros(len(Pts), bool)
        for key in Pts[col].unique():
            sel = np.flatnonzero(Pts[col].to_numpy() == key)
            Finv = np.linalg.inv(by[key]["F"])
            own = P3[sel] @ Finv[:3, :3].T + Finv[:3, 3]
            w_, _, L_, s_ = _w_cr(own)
            wv[sel], Lv[sel], sv[sel] = w_, L_, s_
        Pts[f"w_{col}"], Pts[f"L_{col}"], Pts[f"side_{col}"] = wv, Lv, sv
        cap += wv
    Pts["delta"] = -Pts["gn"]
    Pts["capacity"] = cap
    Pts["elastic"] = Pts["delta"] <= Pts["capacity"]
    return Pts
