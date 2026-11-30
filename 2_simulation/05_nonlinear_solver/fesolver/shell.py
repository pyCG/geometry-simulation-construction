"""Layered solid-shell wedges after ATENA's CCIsoShellWedge (Theory Sec. 3.15 and 3.16, Input File Format, "Isoparametric full 3D
shell element"): a six-node triangle on two faces, three displacements per node, the full 3D strain and stress, straight fibres
through the depth whose length may change, Gauss points in the plane and a rule of their own through the depth (user, 3 Nov 2026:
"implement a 3d shell wedge like in the atena solver", "to capture the nonlinear behavior, you need 9 integration points along the
thickness with the simpson rule. try with 9 and with less").

Node order of an element: the tri6 of level 0 (corners 0, 1, 2 and mid-edge nodes 3:(0,1), 4:(1,2), 5:(2,0), elements.TRI_MID), then
the same of the next levels up. levels=2 is the twelve-node wedge of ATENA, linear through the depth; levels=3 (18 nodes, quadratic
through the depth, not in ATENA) carries the linear thickness strain that bending asks for through Poisson.

A rule is written <in plane>x<through the depth><kind>: "3x9s" three points in the plane (ATENA Table 3.5-8) and nine of Simpson,
kind s = Simpson (n odd, points on the faces), l = equal layers at their centres (ATENA's rectangular quadrature), g = Gauss.
A final e, "3x9se", adds the enhanced thickness strain: the twelve-node wedge has one thickness strain along a fibre, which puts a sigma_z of -29 MPa on the free
face in bending (a confinement that lifts M7 to twice f_c) and +3 MPa into the cracked layers. Every point takes a strain alpha of its own, zero in the mean along the
fibre, solved so that sigma_z is constant along the fibre (nonlinear.internal_and_tangent); the nodes keep the mean thickness strain, so that no pinching mode opens.

gp_B(nodes, elems, rule): the B matrices and weights in the form of nonlinear._gp_B. bands(nodes, elems): the crack band. plate(...): the
structured mesh of a flat plate. host(...): the element and shape functions of a point, for the embedded rovings."""
from __future__ import annotations

import re
from types import SimpleNamespace

import numpy as np

from . import elements as el

_A, _B = 0.445948490915965, 0.091576213509771
#: points (r, s) and weights in the plane, summing to the parent area 1/2
TRI_RULES = {1: (np.array([[1 / 3, 1 / 3]]), np.array([0.5])),
             3: (np.array([[1 / 6, 1 / 6], [2 / 3, 1 / 6], [1 / 6, 2 / 3]]), np.full(3, 1 / 6)),       # ATENA Table 3.5-8
             6: (np.array([[_A, _A], [1 - 2 * _A, _A], [_A, 1 - 2 * _A], [_B, _B], [1 - 2 * _B, _B], [_B, 1 - 2 * _B]]),
                 0.5 * np.array([0.223381589678011] * 3 + [0.109951743655322] * 3))}                   # degree 4 (Dunavant 1985)


def through(kind, n):
    """Points t in (-1, 1) and weights summing to 2 of a rule through the depth."""
    if kind == "s":
        if n < 3 or n % 2 == 0:
            raise ValueError("Simpson's rule needs an odd number of points, at least 3, not %d" % n)
        w = np.ones(n); w[1::2] = 4.0; w[2:-1:2] = 2.0
        return np.linspace(-1.0, 1.0, n), w * (2.0 / (n - 1)) / 3.0
    if kind == "l":
        return -1.0 + (2.0 * np.arange(n) + 1.0) / n, np.full(n, 2.0 / n)
    if kind == "g":
        return np.polynomial.legendre.leggauss(n)
    raise ValueError("unknown rule through the depth %r" % kind)


def parse(rule):
    """Points in the plane, points through the depth and the kind of a rule, without the enhancement."""
    m = re.fullmatch(r"(\d+)x(\d+)([slg])e?", str(rule))
    if not m:
        raise ValueError("a rule is written 3x9s or 3x9se, not %r" % (rule,))
    return int(m[1]), int(m[2]), m[3]


def enhanced(rule):
    return str(rule).endswith("e")


class PointB(list):
    """The B matrices of the points, one list as nonlinear expects, with the fibres of an enhanced rule: (points in the plane, points through the depth)."""
    fibres = None


def points(rule):
    """Parent points (g, 3) and weights (g,) of a rule, summing to the parent volume 1; the points of one level of the depth together."""
    m, n, kind = parse(rule)
    rs, wp = TRI_RULES[m]; t, wt = through(kind, n)
    pts = np.array([[r, s, q] for q in t for r, s in rs])
    return pts, np.array([a * b for b in wt for a in wp])


def _levels(t, levels):
    """The functions through the depth and their derivatives at t, level 0 at t = -1."""
    if levels == 2:
        return np.array([0.5 * (1 - t), 0.5 * (1 + t)]), np.array([-0.5, 0.5])
    return np.array([0.5 * t * (t - 1), 1 - t * t, 0.5 * t * (t + 1)]), np.array([t - 0.5, -2 * t, t + 0.5])


def tri6_dN(r, s):
    """(6, 2) derivatives of the six-node triangle with respect to r, s."""
    z = np.array([1 - r - s, r, s]); dz = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
    out = np.empty((6, 2))
    out[:3] = (4 * z - 1)[:, None] * dz
    for k, (a, b) in enumerate(el.TRI_MID):
        out[3 + k] = 4 * (z[a] * dz[b] + z[b] * dz[a])
    return out


def N(r, s, t, levels=2):
    return np.outer(_levels(t, levels)[0], el.tri6_N([1 - r - s, r, s])).ravel()


def dN(r, s, t, levels=2):
    """(6 levels, 3) derivatives with respect to the parent coordinates r, s, t."""
    L, dL = _levels(t, levels); P = el.tri6_N([1 - r - s, r, s]); dP = tri6_dN(r, s)
    out = np.empty((6 * levels, 3))
    out[:, 0] = np.outer(L, dP[:, 0]).ravel(); out[:, 1] = np.outer(L, dP[:, 1]).ravel(); out[:, 2] = np.outer(dL, P).ravel()
    return out


def levels_of(elems):
    return np.asarray(elems).shape[1] // 6


def gp_B(nodes, elems, rule):
    """The rule's B matrices (T, 6, 3 n) per point, the volumes as ones and the weights per point as arrays (T,), det J w_g: the form of
    nonlinear._gp_B, whose V W[g] is the weight of the point, so that a distorted element integrates right as well."""
    nodes = np.asarray(nodes, float); elems = np.asarray(elems); lv = levels_of(elems); Xe = nodes[elems]
    pts, wts = points(rule); B, W = PointB(), []
    if enhanced(rule):
        B.fibres = parse(rule)[:2]
    for (r, s, t), w in zip(pts, wts):
        d = dN(r, s, t, lv)
        J = np.einsum("cj,tci->tij", d, Xe); det = np.linalg.det(J)
        if det.min() <= 0:
            raise ValueError("a wedge is inverted: det J %.3g" % det.min())
        B.append(el.B_matrices(d, np.linalg.inv(J))); W.append(det * w)
    return B, np.ones(len(elems)), W


def gp_xyz(nodes, elems, rule):
    """Places of the points (T, g, 3)."""
    lv = levels_of(elems); Nq = np.array([N(*p, lv) for p in points(rule)[0]])
    return np.einsum("gc,tci->tgi", Nq, np.asarray(nodes, float)[np.asarray(elems)])


def gp_N(elems, rule):
    return np.array([N(*p, levels_of(elems)) for p in points(rule)[0]])


def corners(elems):
    """(level, corner) -> the corner columns of an element, all levels: (T, 3 levels)."""
    lv = levels_of(elems)
    return np.asarray(elems)[:, [6 * k + c for k in range(lv) for c in range(3)]]


def bands(nodes, elems):
    """The crack band: a crack through the depth is normal to the plane's directions, and it runs through a row of pairs of triangles,
    which is why the band is the plan size of such a pair, (2 A)^(1/2) with A the area of the triangle (the quad edge of a structured
    mesh), and not a size that mixes in the depth as the (6 V)^(1/3) of a tetrahedron."""
    X = np.asarray(nodes, float)[np.asarray(elems)[:, :3]]
    A = 0.5 * np.linalg.norm(np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]), axis=1)
    return np.sqrt(2.0 * A)


def stations(breaks, l_e):
    """Stations through the given break points, no interval longer than l_e."""
    out = [float(breaks[0])]
    for a, b in zip(breaks[:-1], breaks[1:]):
        n = max(1, int(np.ceil((b - a) / l_e - 1e-9)))
        out += list(a + (b - a) * (np.arange(n) + 1) / n)
    return np.array(out)


def plate(xs, ys, h, levels=2):
    """The structured mesh of the plate over the stations xs, ys, z from 0 to h, one element through the depth: every cell is two
    triangles with the diagonal mirrored about x = 0 and y = 0, so that the mesh has the mirror symmetries of the plate. Returns a namespace
    nodes, tets (T, 6 levels), facet_tris, the name the tetrahedra's runs use for it."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    hx = np.empty(2 * len(xs) - 1); hx[0::2] = xs; hx[1::2] = 0.5 * (xs[:-1] + xs[1:])
    hy = np.empty(2 * len(ys) - 1); hy[0::2] = ys; hy[1::2] = 0.5 * (ys[:-1] + ys[1:])
    zs = np.linspace(0.0, h, levels); ids, X = {}, []

    def node(i, j, k):
        key = (i, j, k)
        if key not in ids:
            ids[key] = len(X); X.append((hx[i], hy[j], zs[k]))
        return ids[key]
    tri = []
    for a in range(len(xs) - 1):
        for b in range(len(ys) - 1):
            i, j = 2 * a, 2 * b; p, q, r, s = (i, j), (i + 2, j), (i + 2, j + 2), (i, j + 2)
            if 0.5 * (xs[a] + xs[a + 1]) * 0.5 * (ys[b] + ys[b + 1]) > 0:     # the diagonal from the middle of the plate outwards
                tri += [(p, q, r), (p, r, s)]
            else:
                tri += [(p, q, s), (q, r, s)]
    E = []
    for c in tri:
        mids = [((c[u][0] + c[v][0]) // 2, (c[u][1] + c[v][1]) // 2) for u, v in el.TRI_MID]
        E.append([node(*q, k) for k in range(levels) for q in list(c) + mids])
    E = np.array(E, int); X = np.array(X, float)
    faces = np.vstack([E[:, :3], E[:, 6 * (levels - 1):6 * (levels - 1) + 3]])
    return SimpleNamespace(nodes=X, tets=E, facet_tris={0: faces})


def host(nodes, elems, p, tree=None):
    """The wedge of a straight prism containing p: (start dofs of its nodes, their shape functions). A point marginally outside takes the
    nearest wedge with clipped coordinates. The depth coordinate comes from the height between the levels, the mesh of plate() has straight
    vertical fibres."""
    nodes = np.asarray(nodes, float); elems = np.asarray(elems); p = np.asarray(p, float); lv = levels_of(elems)
    near = np.sort(tree.query(p, k=min(64, len(elems)))[1]) if tree is not None else np.arange(len(elems))
    X = nodes[elems[near][:, :3]][:, :, :2]; d1, d2 = X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]; q = p[:2] - X[:, 0]
    det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    r, s = (q[:, 0] * d2[:, 1] - q[:, 1] * d2[:, 0]) / det, (d1[:, 0] * q[:, 1] - d1[:, 1] * q[:, 0]) / det
    out = np.minimum.reduce([r, s, 1 - r - s]); e = int(np.argmax(out >= -1e-9)) if (out >= -1e-9).any() else int(np.argmax(out))
    r_, s_ = np.clip(r[e], 0.0, 1.0), np.clip(s[e], 0.0, 1.0); f = r_ + s_
    if f > 1.0:
        r_, s_ = r_ / f, s_ / f
    z0, z1 = nodes[elems[near[e], 0], 2], nodes[elems[near[e], 6 * (lv - 1)], 2]
    t = float(np.clip(2.0 * (p[2] - z0) / (z1 - z0) - 1.0, -1.0, 1.0))
    return 3 * elems[near[e]], N(r_, s_, t, lv)


def feature_edges(tris, facet):
    """The edges of the skin between two sides of the solid."""
    owners = {}
    for tr, fid in zip(tris, facet):
        for a, b in ((tr[0], tr[1]), (tr[1], tr[2]), (tr[2], tr[0])):
            owners.setdefault((min(a, b), max(a, b)), set()).add(int(fid))
    return np.array([e for e, s in owners.items() if len(s) > 1], int)


def skin(X, E, n=9):
    """The outer faces for the page: the two faces as the four triangles of every tri6, and the sides of the plate cut into n stations through the depth, so
    that the page shows the profile through the depth, which a stress of the two faces alone would lose. Returns the nodes of the skin as the sparse matrix from
    the nodes of the mesh (the functions through the depth at the stations), the triangles, their sides, the element edges and the feature edges."""
    import scipy.sparse as sp
    lv = levels_of(E); ts = np.linspace(-1.0, 1.0, n); ids, rows, cols, vals = {}, [], [], []

    def point(col, j):
        """The skin node of the fibre col, the nodes of the fibre at its levels, at station j."""
        key = (col[0], j)
        if key not in ids:
            ids[key] = len(ids); L = _levels(ts[j], lv)[0]
            for c, w in zip(col, L):
                if abs(w) > 1e-14:
                    rows.append(ids[key]); cols.append(int(c)); vals.append(float(w))
        return ids[key]
    fibre = lambda e, a: [E[e, 6 * k + a] for k in range(lv)]                 # noqa: E731
    tris, facet, medges = [], [], []
    owners = {}
    for e in range(len(E)):
        for a, b in ((0, 1), (1, 2), (2, 0)):
            owners.setdefault(tuple(sorted((E[e, a], E[e, b]))), []).append((e, a, b))
    for e in range(len(E)):
        c = [fibre(e, a) for a in range(6)]; a, b, cc, ab, bc, ca = c
        for j, fid, flip in ((0, 4, True), (n - 1, 5, False)):
            p = {k: point(c[k], j) for k in range(6)}
            for q in ((0, 3, 5), (3, 1, 4), (5, 4, 2), (3, 4, 5)):
                t = [p[q[0]], p[q[1]], p[q[2]]]
                tris.append(t[::-1] if flip else t); facet.append(fid)
            medges += [(p[0], p[3]), (p[3], p[1]), (p[1], p[4]), (p[4], p[2]), (p[2], p[5]), (p[5], p[0])]
    Xb = np.asarray(X, float)
    for key, own in owners.items():
        if len(own) != 1:
            continue
        e, u, v = own[0]; mid = 3 + el.TRI_MID.index((u, v)) if (u, v) in el.TRI_MID else 3 + el.TRI_MID.index((v, u))
        cu, cm, cv = fibre(e, u), fibre(e, mid), fibre(e, v)
        out = np.cross(Xb[cv[0]] - Xb[cu[0]], [0.0, 0.0, 1.0]); k = int(np.argmax(np.abs(out))); fid = 2 * k + int(out[k] > 0)
        for j in range(n - 1):
            for l_, r_ in ((cu, cm), (cm, cv)):
                p, q, s, t = point(l_, j), point(r_, j), point(r_, j + 1), point(l_, j + 1)
                tris += [[p, q, s], [p, s, t]]; facet += [fid, fid]
            medges += [(point(cu, j), point(cu, j + 1)), (point(cv, j), point(cv, j + 1))]
    D = len(ids); I = sp.csr_matrix((vals, (rows, cols)), shape=(D, len(X)))
    tris, facet = np.array(tris, int), np.array(facet, int)
    medges = np.unique(np.sort(np.array(medges, int), axis=1), axis=0)
    return I, tris, facet, medges, feature_edges(tris, facet)
