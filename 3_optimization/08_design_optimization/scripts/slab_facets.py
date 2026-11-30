"""slab_facets - the room for the thickening h_t of the steep facets II, V and VI of the module (user, 2026-11-09).

The module is the folded base cell extruded vertically by h, so a steep facet is only h |n_z| thick. h_t thickens the steep facets along
their normal so that they can be cast with their textile while h stays small:

    facets II and V    on their upper face, which no neighbouring module touches (checked with rays, nothing along the normal)
    facet VI           on its lower face, outside the strip along its upper edge where the neighbouring module rests on it (the lap)

room_below_vi(r) is the free distance below the lower face of facet VI to the neighbouring modules of the unit, with the contact strip left
out, and the share of that face the strip takes. Both come from rays cast along the outward normal of the lower faces of VI of module E, in
the unit assembly of the section model (moment_curvature.solids_of, kind TMSE): a ray that starts inside a neighbour lies in the contact
strip, the others give their distance to the first neighbouring face. Kept per geometry.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import slab_section as ss  # noqa: E402

N_SAMPLE = 10                  # points per edge of the barycentric grid on every triangle of a face
INSET = 0.995                  # the points stay 0.5 % inside the edges of a face


def _triangles(X, faces):
    """All faces of a solid as triangles (T, 3, 3), one call."""
    from waterbomb.symmetric import holes
    Xt, T = holes.triangles(np.asarray(X, float), [[list(map(int, f))] for f in faces])
    return np.asarray(Xt)[np.asarray(T)]


def _rays(O, n, T):
    """For every origin of O (P, 3) along the one direction n: the number of triangles of T crossed and the distance to the first
    (Moeller-Trumbore on all pairs at once)."""
    e1, e2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    pv = np.cross(n, e2)
    det = np.einsum("ij,ij->i", e1, pv)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    tv = O[:, None, :] - T[None, :, 0]
    u = np.einsum("ptj,tj->pt", tv, pv) * inv
    qv = np.cross(tv, e1[None, :, :])
    v = (qv @ n) * inv
    t = np.einsum("tj,ptj->pt", e2, qv) * inv
    hit = ok[None, :] & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1.0 + 1e-9) & (t > 1e-6)
    tr = np.where(hit, np.round(t, 6), np.inf)
    tr.sort(axis=1)
    with np.errstate(invalid="ignore"):                  # inf - inf between missed triangles
        distinct = np.isfinite(tr) & np.concatenate([np.ones((len(O), 1), bool), np.diff(tr, axis=1) > 0], axis=1)
    return distinct.sum(axis=1), tr[:, 0]


def _points(T):
    """Points on the triangles T, a barycentric grid pulled slightly toward each centroid."""
    k = N_SAMPLE
    out = []
    for a, b, c in T:
        g = (a + b + c) / 3.0
        for i in range(k + 1):
            for j in range(k + 1 - i):
                q = (i * a + j * b + (k - i - j) * c) / k
                out.append(g + INSET * (q - g))
    return np.asarray(out)


_CACHE = {}
VI_LAP_MAX = 0.5               # the share of the lower face of VI that may stay unthickened, the lap and the zone next to it (assumed)


def _distances(r):
    """Free distance below every sample point of the lower faces of VI [mm], 0 where a neighbour rests on the face, and the face area
    each point stands for; kept per geometry. The lower faces of VI are the faces of module E with an outward normal down, inclined in x
    and in y and turned against x, so that V and the flat facets are left out. A geometry the model refuses (no valid slit) has none."""
    key = tuple(round(float(r[k] or 0.0), 6) for k in ("a", "b", "c", "e_x", "e_y", "gamma", "h"))
    if key in _CACHE:
        return _CACHE[key]
    try:
        solids = ss.solids_of(r, int(r.get("n_L", 1) or 1))
    except ValueError:
        _CACHE[key] = (np.zeros(1), np.ones(1))
        return _CACHE[key]
    E = next(s for s in solids if s["type"] == "E")
    X = np.asarray(E["X"], float)
    others = np.vstack([_triangles(s["X"], s["faces"]) for s in solids if s is not E])
    dist, weight = [], []
    for f, n in zip(E["faces"], np.asarray(E["normals"], float)):
        P = X[np.asarray(f, int)]
        c = P.mean(axis=0)
        if not (n[2] < -0.02 and abs(n[0]) > 1e-3 and abs(n[1]) > 1e-3 and n[0] * c[0] < 0.0):
            continue
        T = _triangles(X, [f])
        O = _points(T) + 1e-3 * n
        count, first = _rays(O, n, others)
        area = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1).sum()
        dist.append(np.where(count % 2 == 1, 0.0, first))
        weight.append(np.full(len(O), area / len(O)))
    if not dist:
        _CACHE[key] = (np.full(1, np.inf), np.ones(1))
        return _CACHE[key]
    if len(_CACHE) > 512:
        _CACHE.clear()
    _CACHE[key] = (np.concatenate(dist), np.concatenate(weight))
    return _CACHE[key]


def lap_share(r, h_t):
    """The share of the lower face of facet VI that cannot take the thickening h_t, where a neighbour rests on it or lies closer than h_t."""
    d, w = _distances(r)
    return float(w[d < h_t].sum() / w.sum())


def room_below_vi(r):
    """(free distance below the lower face of VI that the share 1 - VI_LAP_MAX of it reaches at least [mm], share in contact)."""
    d, w = _distances(r)
    order = np.argsort(d)[::-1]
    cum = np.cumsum(w[order]) / w.sum()
    k = int(np.searchsorted(cum, 1.0 - VI_LAP_MAX))
    return float(d[order][min(k, len(d) - 1)]), float(w[d <= 0.0].sum() / w.sum())
