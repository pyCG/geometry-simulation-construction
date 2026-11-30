"""
Refold — a catalogue piece of any stage moved to another fold angle by the facet-wise maps of the geometry paper.

The facets of the zero-thickness module are rigid, so facet k moves from the fold angle gamma to another angle
gamma' by the affine map phi_k of its three or more vertices (paper, Sec. 4).  A point of a thick piece lies at
the height s above the plane of its facet, measured along e_z as the vertical extrusion builds the thickness,
so it maps as the reinforcement layers do (paper, Eqs. layerflat and foldback):

    p' = phi_k(p - s e_z) + s e_z = L_k p + t_k.

The map is affine in p.  A face of a piece lies within one facet, so it stays planar, and a point on a crease
maps to the same position from both facets, so a closed piece stays closed.  At gamma' = gamma the map is the
identity, and as gamma' approaches pi/2 it unfolds the piece into the flat slab of the unfolded configuration.
Slits, extensions and openings move with their facets, so the refolded piece fits its neighbours only at gamma.

    facet_maps(wb, gamma_to)        (L, t) of every facet of the upper-right quarter, p' = L p + t
    assign(wb, X)                   the facet and the quarter of every point of a piece
    refold(wb, X, gamma_to)         the points of a piece at gamma_to
    piece_map(wb, p, gamma_to)      (L, t) of the facet that holds p, in the frame of the piece
    lower_faces(wb, X, faces)       the faces of a piece on its lower surface, with their facet and quarter
    facet_centroids(wb, X, faces)   the area centroid of every facet domain of a piece on its lower surface

All points are in the frame of the catalogue pieces (catalogue.py), whose quarters are mirror images of the
upper-right quarter in x = 0 and y = 0.
"""
import numpy as np

E_Z = np.array([0.0, 0.0, 1.0])
GAMMA_FLAT = np.pi / 2 - 1e-6          # the flat limit, as in Reinforcement.compute_mapper


# ------------------------------------------------------------- facet maps --
def _ztm(wb, gamma):
    """X_ur_ZTM of the module wb at the fold angle gamma (the facets do not depend on the thickness features)."""
    if abs(gamma - wb.gamma) < 1e-12:
        if not hasattr(wb, "X_ur_ZTM"):
            wb.zero_thickness_module()
        return np.asarray(wb.X_ur_ZTM, float)
    twin = type(wb)(a=wb.a, b=wb.b, c=wb.c, e_x=wb.e_x, e_y=wb.e_y, gamma=gamma, h=wb.h,
                    s_width=wb.s_width, s_depth=wb.s_depth, layers=list(wb.layers))
    twin.zero_thickness_module()
    X = np.asarray(twin.X_ur_ZTM, float)
    if not np.isfinite(X).all():
        raise ValueError("the module does not fold to gamma = %.4f rad" % gamma)
    return X


def _newell(S):
    """Area normal of a planar polygon over all of its vertices (zero once it has collapsed)."""
    return 0.5 * sum(np.cross(S[j], S[(j + 1) % len(S)]) for j in range(len(S)))


def _facets(wb):
    if not hasattr(wb, "I_ur_SURFACES_ZTM"):
        wb.zero_thickness_module()
    return [list(map(int, f)) for f in wb.I_ur_SURFACES_ZTM]


def _affine(S, D):
    """(A, t) with D = A S + t over the vertices of one facet, fitted on all of them in the plane of the facet
    (the fit of mapping.facet_affine, written out as a matrix)."""
    c = S.mean(axis=0)
    Q = S - c
    sv, Vt = np.linalg.svd(Q, full_matrices=False)[1:]
    rank = int((sv > sv[0] * 1e-12).sum())
    E = Vt[:rank]
    H = np.hstack([Q @ E.T, np.ones((len(S), 1))])
    W = np.linalg.lstsq(H, D, rcond=None)[0]
    A = (E.T @ W[:rank]).T
    return A, W[rank] - A @ c


def facet_maps(wb, gamma_to, gamma_from=None):
    """[(L, t) or None] per facet of the upper-right quarter: p' = L p + t carries a point at the height s above
    the facet (along e_z) from gamma_from (default wb.gamma) to gamma_to.  A facet that has collapsed (e_x or
    e_y zero) gives None."""
    gamma_from = wb.gamma if gamma_from is None else gamma_from
    X0, X1 = _ztm(wb, gamma_from), _ztm(wb, min(gamma_to, GAMMA_FLAT))
    maps = []
    for f in _facets(wb):
        S, D = X0[f], X1[f]
        n = _newell(S)
        if np.linalg.norm(n) < 1e-9 * max(1.0, np.abs(S).max() ** 2) or abs(n @ E_Z) < 1e-12:
            maps.append(None)
            continue
        A, t = _affine(S, D)
        c = S.mean(axis=0)
        g = n / (n @ E_Z)                                # s(p) = g . (p - c)
        L = A - np.outer(A @ E_Z, g) + np.outer(E_Z, g)
        maps.append((L, t + (g @ c) * (A @ E_Z - E_Z)))
    return maps


# ------------------------------------------------------------- assignment --
def _plan_distance(Q, P):
    """Distance in plan from every point of Q (n, 3) to the polygon P (0 inside)."""
    x, y = Q[:, 0], Q[:, 1]
    inside = np.zeros(len(Q), bool)
    best = np.full(len(Q), np.inf)
    for k in range(len(P)):
        a, b = P[k], P[(k + 1) % len(P)]
        if a[1] != b[1]:
            cross = ((a[1] > y) != (b[1] > y)) & (x < a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1]))
            inside ^= cross
        u = b[:2] - a[:2]
        w = Q[:, :2] - a[:2]
        uu = u @ u
        s = np.zeros(len(Q)) if uu < 1e-18 else np.clip((w @ u) / uu, 0.0, 1.0)
        best = np.minimum(best, np.linalg.norm(w - s[:, None] * u, axis=1))
    return np.where(inside, 0.0, best)


def assign(wb, X, tol=1e-6):
    """(facet, signs) of every point of a piece: the facet of the upper-right quarter that holds the point after
    mirroring it into that quarter by signs = (+-1, +-1, 1).  A point holds to the facet whose plan contains it
    and whose slab [0, h] above the facet plane contains its height; outside every plan (facet extensions), the
    nearest one."""
    X = np.atleast_2d(np.asarray(X, float))
    Z = _ztm(wb, wb.gamma)
    signs = np.ones((len(X), 3))
    signs[X[:, 0] < -tol, 0] = -1.0
    signs[X[:, 1] < -tol, 1] = -1.0
    Q = X * signs
    best = np.full(len(X), np.inf)
    facet = np.zeros(len(X), int)
    for k, f in enumerate(_facets(wb)):
        S = Z[f]
        n = _newell(S)
        if np.linalg.norm(n) <= 1e-9 * max(1.0, np.abs(S).max() ** 2) or abs(n @ E_Z) <= 1e-12:
            continue
        height = (Q - S.mean(axis=0)) @ (n / (n @ E_Z))
        score = _plan_distance(Q, S) + np.maximum(0.0, np.maximum(-height - tol, height - wb.h - tol))
        better = score < best - 1e-12
        best[better], facet[better] = score[better], k
    return facet, signs


def refold(wb, X, gamma_to, facet=None, signs=None, maps=None):
    """The points X of a piece (or of its reinforcement) moved from wb.gamma to gamma_to."""
    X = np.atleast_2d(np.asarray(X, float))
    if facet is None:
        facet, signs = assign(wb, X)
    maps = facet_maps(wb, gamma_to) if maps is None else maps
    Q = X * signs
    out = np.empty_like(X)
    for k in set(int(i) for i in facet):
        m = facet == k
        L, t = maps[k]
        out[m] = Q[m] @ L.T + t
    return out * signs


def piece_map(wb, p, gamma_to, maps=None):
    """(L, t) in the frame of the piece of the facet that holds the point p, so that every point of the same
    facet domain maps as q' = L q + t (an opening, for instance, with its exact rings)."""
    k, s = assign(wb, [p])
    maps = facet_maps(wb, gamma_to) if maps is None else maps
    L, t = maps[int(k[0])]
    S = np.diag(s[0])
    return S @ L @ S, S @ t


# -------------------------------------------------------------- centroids --
def lower_faces(wb, X, faces, tol=1e-6):
    """[(face, quarter signs, facet)] of the faces of a piece (loop lists) that lie on its lower surface, in the
    plane of their facet once mirrored into the upper-right quarter by the signs."""
    from .holes import newell
    X = np.asarray(X, float)
    Z = _ztm(wb, wb.gamma)
    facets = _facets(wb)
    res = []
    for f, loops in enumerate(faces):
        P = X[loops[0]]
        c = P.mean(axis=0)
        s = np.array([1.0 if c[0] >= -tol else -1.0, 1.0 if c[1] >= -tol else -1.0, 1.0])
        k_all, _ = assign(wb, [c])
        k = int(k_all[0])
        S = Z[facets[k]]
        n = newell(S)
        n = n / np.linalg.norm(n)
        if np.abs(((P * s) - S[0]) @ n).max() > 1e-6 * max(1.0, wb.h):
            continue                                     # not on the lower surface of its facet
        res.append((f, s, k))
    return res


def facet_centroids(wb, X, faces, tol=1e-6):
    """[(quarter signs, facet, area, centroid)] of every facet domain of a piece on its lower surface: the faces
    (loop lists, inner loops are openings) that lie in the plane of their facet, grouped per facet and quarter,
    with their area centroid.  The domain includes the slits, extensions and openings of the stage."""
    from .holes import newell, _basis, triangulate_face
    X = np.asarray(X, float)
    groups = {}
    for f, s, k in lower_faces(wb, X, faces, tol):
        loops = faces[f]
        P = X[loops[0]]
        nf = newell(P)
        nf = nf / np.linalg.norm(nf)
        _, u, v = _basis(nf)
        Q2 = {j: ((X[j] - P[0]) @ u, (X[j] - P[0]) @ v) for lp in loops for j in lp}
        area, moment = 0.0, np.zeros(3)
        for a, b, cc in triangulate_face(Q2, loops):
            ar = 0.5 * np.linalg.norm(np.cross(X[b] - X[a], X[cc] - X[a]))
            area += ar
            moment += ar * (X[a] + X[b] + X[cc]) / 3.0
        key = (s[0], s[1], k)
        A0, M0 = groups.get(key, (0.0, np.zeros(3)))
        groups[key] = (A0 + area, M0 + moment)
    return [((sx, sy, 1.0), k, A, M / A) for (sx, sy, k), (A, M) in sorted(groups.items()) if A > 1e-9]
