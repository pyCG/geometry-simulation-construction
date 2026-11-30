"""The map between the folded module and its unfolded textile sheet.

The parametric model (waterbomb.WaterbombModule) gives the textile layer of the upper-right quarter of the module twice, folded
(X_ur_TMSE_L[t]) and flat (X_ur_TMSE_L_flat[t]), with the same faces (I_ur_TMSE_L), one face per facet. Each face moves rigidly,
so one affine map per face carries flat to folded and back (waterbomb.symmetric.mapping.facet_affine, fitted on all vertices).
The module is thickened along e_z, so a point of the solid is written as

    P = phi_k(xi) + zeta e_z,

xi = (xi, eta) its flat coordinate on the sheet, zeta its vertical distance from the textile layer, k the face whose plan
(xy projection) contains P. The folded layer is a height field (no two faces overlap in plan), so k is unique away from the
crease lines, where both faces give the same point. The full module is the quarter mirrored about x = 0 and y = 0, in the
folded and in the flat state alike, so a point of another quarter is mapped through |x|, |y| and the signs put back.
"""
from __future__ import annotations

import numpy as np
from matplotlib.path import Path as MPath


def _plane(V):
    c = V.mean(0)
    n = np.linalg.svd(V - c)[2][-1]
    return c, n if n[2] >= 0 else -n


def _affine(src, dst):
    """Affine least-squares map of all vertices: dst ~ [src, 1] @ W (src and dst rows of one rigid face)."""
    S = np.asarray(src, float); D = np.asarray(dst, float)
    c = S.mean(0)
    E = np.linalg.svd(S - c, full_matrices=False)[2][:2]                  # in-plane basis of the source face
    H = np.hstack([(S - c) @ E.T, np.ones((len(S), 1))])
    W = np.linalg.lstsq(H, D, rcond=None)[0]
    resid = float(np.abs(H @ W - D).max())
    return c, E, W, resid


def _apply(m, P):
    c, E, W, _ = m
    return np.hstack([(P - c) @ E.T, np.ones((len(P), 1))]) @ W


def _dist_to_polygon(p, V):
    """2-D distance from the points p (n, 2) to the boundary of the polygon V (m, 2)."""
    d = np.full(len(p), np.inf)
    for a, b in zip(V, np.roll(V, -1, axis=0)):
        ab = b - a; t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-30), 0, 1)
        d = np.minimum(d, np.linalg.norm(p - (a + t[:, None] * ab), axis=1))
    return d


class TextileMap:
    """Flat <-> folded map of the textile layer of one module (full module from its quarter)."""

    def __init__(self, folded, flat, faces, h, t):
        self.h, self.t = float(h), float(t)
        self.faces = [list(f) for f in faces]
        self.B = [np.asarray(folded, float)[f] for f in self.faces]        # folded vertices of every face (quarter)
        self.A = [np.asarray(flat, float)[f][:, :2] for f in self.faces]   # flat vertices
        A3 = [np.c_[a, np.zeros(len(a))] for a in self.A]
        self.fold_m = [_affine(a, b) for a, b in zip(A3, self.B)]
        self.unfold_m = [_affine(b, a) for a, b in zip(A3, self.B)]
        self.fit_residual = max(m[3] for m in self.fold_m + self.unfold_m)  # mm; rigid faces: rounding only
        self.planes = [_plane(b) for b in self.B]
        if min(abs(n[2]) for _, n in self.planes) < 1e-6:
            raise ValueError("a face of the textile layer stands vertical: the vertical thickening has no unique map")
        self.plan_paths = [MPath(b[:, :2]) for b in self.B]
        self.flat_paths = [MPath(a) for a in self.A]
        allA = np.vstack(self.A)
        self.flat_half = allA.max(0)                                       # half extent of the flat sheet (x, y)

    @classmethod
    def from_module(cls, mod):
        layers = sorted(mod.X_ur_TMSE_L)
        t = min(layers, key=lambda q: abs(q - 0.5 * mod.h))                # the layer nearest mid-height is the reference sheet
        return cls(mod.X_ur_TMSE_L[t], mod.X_ur_TMSE_L_flat[t], mod.I_ur_TMSE_L, mod.h, t)

    # -------------------------------------------------------------------------------------------- face lookup
    def _face(self, paths, V2, q, tol=1e-6):
        k = -np.ones(len(q), int)
        for i, pth in enumerate(paths):
            free = k < 0
            if not free.any():
                break
            inside = pth.contains_points(q[free], radius=tol) | pth.contains_points(q[free], radius=-tol)
            k[np.flatnonzero(free)[inside]] = i
        out = np.flatnonzero(k < 0)
        if len(out):                                                       # just outside every face (rounding at the outer edges)
            d = np.stack([_dist_to_polygon(q[out], v) for v in V2], axis=1)
            k[out] = d.argmin(1)
        return k

    def layer_z(self, xy, k):
        """z of the textile layer of face k above the plan point xy (quarter coordinates)."""
        z = np.empty(len(xy))
        for i in np.unique(k):
            s = k == i; c, n = self.planes[i]
            z[s] = c[2] - (n[0] * (xy[s, 0] - c[0]) + n[1] * (xy[s, 1] - c[1])) / n[2]
        return z

    # -------------------------------------------------------------------------------------------- maps
    def to_flat(self, P):
        """Folded points P (n, 3) -> flat xi (n, 2), zeta (n,) (vertical distance from the textile layer), face (n,)."""
        P = np.asarray(P, float)
        sg = np.where(P[:, :2] < 0, -1.0, 1.0)
        q = np.abs(P[:, :2])
        k = self._face(self.plan_paths, [b[:, :2] for b in self.B], q)
        zl = self.layer_z(q, k)
        xi = np.empty((len(P), 2))
        for i in np.unique(k):
            s = k == i
            xi[s] = _apply(self.unfold_m[i], np.c_[q[s], zl[s]])[:, :2]
        return xi * sg, P[:, 2] - zl, k

    def to_folded(self, xi, zeta=0.0):
        """Flat points xi (n, 2) and the vertical offset zeta -> folded points (n, 3), face (n,)."""
        xi = np.asarray(xi, float)
        sg = np.where(xi < 0, -1.0, 1.0)
        q = np.abs(xi)
        k = self._face(self.flat_paths, self.A, q)
        P = np.empty((len(xi), 3))
        for i in np.unique(k):
            s = k == i
            P[s] = _apply(self.fold_m[i], np.c_[q[s], np.zeros(s.sum())])
        P[:, :2] *= sg
        P[:, 2] += np.broadcast_to(np.asarray(zeta, float), (len(xi),))
        return P, k

    def normals(self, k, xi):
        """Unit normal of the textile layer of face k at the flat points xi (mirrored like the points)."""
        n = np.stack([self.planes[i][1] for i in k])
        sg = np.where(np.asarray(xi) < 0, -1.0, 1.0)
        n[:, :2] *= sg
        return n

    def inside_flat(self, xi, tol=0.0):
        """True where the flat point lies on the sheet (any face of the mirrored quarter)."""
        q = np.abs(np.asarray(xi, float))
        ins = np.zeros(len(q), bool)
        for pth in self.flat_paths:
            ins |= pth.contains_points(q, radius=tol) | pth.contains_points(q, radius=-tol) if tol else pth.contains_points(q)
        return ins
