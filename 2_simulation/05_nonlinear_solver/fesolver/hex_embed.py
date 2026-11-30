"""The rovings in the swept Hex20 mesh, compiled (user, 21 Nov 2026: "find a way that the Hex20R is faster than TET10").

The profile of the WB1.0 module (outputs/swept_mesh/hex20_speed.md) put the Hex20R run behind TET10 for two reasons:

1. the factorisation, 2.8 s against 1.2 s, all of it from the rovings: a 10 mm piece whose ends lie in two hexahedra ties the 32 to 40
   nodes of both, a dense block no element has, and the factor grows from 50 to 130 million entries (without rovings: 0.68 s).
   ``host_pieces`` cuts every roving where it crosses a face of the mesh and splits each chord inside one element into pieces of at
   most ``step``: both ends of every piece lie in the same hexahedron, the pattern of the matrix is that of the elements. The
   kinematics are the same (the displacement along the roving is the field of the mesh, continuous across the faces); a piece strain
   is the mean over a chord inside one element instead of over a 10 mm piece across two.
2. the host search, 43 s: 32 candidates per point, 25 Newton steps of the 20-node map each, in NumPy. ``hosts`` does the same search
   (the same candidates, the same Newton from xi = 0, the same rule: the lowest element index among those that hold the point, else
   the candidate whose xi is closest to the cube, clipped) compiled, a candidate outside its bounding box skipped.

FE_HOSTS=reference: nonlinear.hex_hosts of before (NumPy)."""
import os

import numpy as np
from numba import njit, prange

from .hex20 import NAT
from .hex27 import _NAT_IDX as _NAT27_IDX

FAST = os.environ.get("FE_HOSTS", "fast") != "reference"
_NAT = np.ascontiguousarray(NAT, dtype=np.float64)
_NAT27_I = np.ascontiguousarray(_NAT27_IDX, dtype=np.int64)


@njit(cache=True, inline="always")
def _shape27(x, y, z, N, dN):
    """Hex27 Lagrange N (27,) and dN/dxi (27, 3) at one point (hex27.shape)."""
    lx0, lx1, lx2 = 0.5 * x * (x - 1.0), 1.0 - x * x, 0.5 * x * (x + 1.0)
    dlx0, dlx1, dlx2 = x - 0.5, -2.0 * x, x + 0.5
    ly0, ly1, ly2 = 0.5 * y * (y - 1.0), 1.0 - y * y, 0.5 * y * (y + 1.0)
    dly0, dly1, dly2 = y - 0.5, -2.0 * y, y + 0.5
    lz0, lz1, lz2 = 0.5 * z * (z - 1.0), 1.0 - z * z, 0.5 * z * (z + 1.0)
    dlz0, dlz1, dlz2 = z - 0.5, -2.0 * z, z + 0.5
    Lx = (lx0, lx1, lx2); dLx = (dlx0, dlx1, dlx2)
    Ly = (ly0, ly1, ly2); dLy = (dly0, dly1, dly2)
    Lz = (lz0, lz1, lz2); dLz = (dlz0, dlz1, dlz2)
    for a in range(27):
        ix, iy, iz = _NAT27_I[a, 0], _NAT27_I[a, 1], _NAT27_I[a, 2]
        N[a] = Lx[ix] * Ly[iy] * Lz[iz]
        dN[a, 0] = dLx[ix] * Ly[iy] * Lz[iz]
        dN[a, 1] = Lx[ix] * dLy[iy] * Lz[iz]
        dN[a, 2] = Lx[ix] * Ly[iy] * dLz[iz]


@njit(cache=True, inline="always")
def _shape(x, y, z, N, dN):
    """Hex20 serendipity N (20,) and dN/dxi (20, 3) at one point (hex20.shape)."""
    for a in range(20):
        xa, ya, za = _NAT[a, 0], _NAT[a, 1], _NAT[a, 2]
        if a < 8:
            fx, fy, fz = 1 + x * xa, 1 + y * ya, 1 + z * za
            s = x * xa + y * ya + z * za - 2
            N[a] = fx * fy * fz * s / 8
            dN[a, 0] = xa * fy * fz * (s + fx) / 8
            dN[a, 1] = ya * fx * fz * (s + fy) / 8
            dN[a, 2] = za * fx * fy * (s + fz) / 8
        elif xa == 0:
            q, fy, fz = 1 - x * x, 1 + y * ya, 1 + z * za
            N[a] = q * fy * fz / 4
            dN[a, 0] = -2 * x * fy * fz / 4
            dN[a, 1] = q * ya * fz / 4
            dN[a, 2] = q * fy * za / 4
        elif ya == 0:
            q, fx, fz = 1 - y * y, 1 + x * xa, 1 + z * za
            N[a] = q * fx * fz / 4
            dN[a, 0] = q * xa * fz / 4
            dN[a, 1] = -2 * y * fx * fz / 4
            dN[a, 2] = q * fx * za / 4
        else:
            q, fx, fy = 1 - z * z, 1 + x * xa, 1 + y * ya
            N[a] = q * fx * fy / 4
            dN[a, 0] = q * xa * fy / 4
            dN[a, 1] = q * fx * ya / 4
            dN[a, 2] = -2 * z * fx * fy / 4


@njit(cache=True)
def _inv(X, px, py, pz, iters, xi):
    """Newton on x(xi) = sum N_a X_a = p from xi = 0 for Hex20 (m=20) or Hex27 (m=27); returns |x(xi) - p|, xi in place."""
    m = X.shape[0]
    N = np.empty(m)
    dN = np.empty((m, 3))
    J = np.empty((3, 3))
    xi[0] = 0.0; xi[1] = 0.0; xi[2] = 0.0
    for _ in range(iters):
        if m == 27:
            _shape27(xi[0], xi[1], xi[2], N, dN)
        else:
            _shape(xi[0], xi[1], xi[2], N, dN)
        r0, r1, r2 = px, py, pz
        for i in range(3):
            for j in range(3):
                J[i, j] = 0.0
        for a in range(m):
            r0 -= N[a] * X[a, 0]; r1 -= N[a] * X[a, 1]; r2 -= N[a] * X[a, 2]
            for i in range(3):
                for j in range(3):
                    J[i, j] += X[a, i] * dN[a, j]
        det = (J[0, 0] * (J[1, 1] * J[2, 2] - J[1, 2] * J[2, 1]) - J[0, 1] * (J[1, 0] * J[2, 2] - J[1, 2] * J[2, 0])
               + J[0, 2] * (J[1, 0] * J[2, 1] - J[1, 1] * J[2, 0]))
        jm = 0.0
        for i in range(3):
            for j in range(3):
                jm = max(jm, abs(J[i, j]))
        if abs(det) > 1e-12 * max(jm, 1e-30) ** 3:
            s0 = ((J[1, 1] * J[2, 2] - J[1, 2] * J[2, 1]) * r0 - (J[0, 1] * J[2, 2] - J[0, 2] * J[2, 1]) * r1
                  + (J[0, 1] * J[1, 2] - J[0, 2] * J[1, 1]) * r2) / det
            s1 = (-(J[1, 0] * J[2, 2] - J[1, 2] * J[2, 0]) * r0 + (J[0, 0] * J[2, 2] - J[0, 2] * J[2, 0]) * r1
                  - (J[0, 0] * J[1, 2] - J[0, 2] * J[1, 0]) * r2) / det
            s2 = ((J[1, 0] * J[2, 1] - J[1, 1] * J[2, 0]) * r0 - (J[0, 0] * J[2, 1] - J[0, 1] * J[2, 0]) * r1
                  + (J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]) * r2) / det
        else:                                                         # singular (a collapsed edge): least squares, J^T J + eps I
            A = J.T @ J
            tr = A[0, 0] + A[1, 1] + A[2, 2]
            for i in range(3):
                A[i, i] += 1e-12 * max(tr, 1e-30)
            b0 = J[0, 0] * r0 + J[1, 0] * r1 + J[2, 0] * r2
            b1 = J[0, 1] * r0 + J[1, 1] * r1 + J[2, 1] * r2
            b2 = J[0, 2] * r0 + J[1, 2] * r1 + J[2, 2] * r2
            sol = np.linalg.solve(A, np.array([b0, b1, b2]))
            s0, s1, s2 = sol[0], sol[1], sol[2]
        xi[0] = min(1.5, max(-1.5, xi[0] + s0))
        xi[1] = min(1.5, max(-1.5, xi[1] + s1))
        xi[2] = min(1.5, max(-1.5, xi[2] + s2))
        if max(abs(s0), max(abs(s1), abs(s2))) < 1e-13:
            break
    if m == 27:
        _shape27(xi[0], xi[1], xi[2], N, dN)
    else:
        _shape(xi[0], xi[1], xi[2], N, dN)
    r0, r1, r2 = px, py, pz
    for a in range(m):
        r0 -= N[a] * X[a, 0]; r1 -= N[a] * X[a, 1]; r2 -= N[a] * X[a, 2]
    return np.sqrt(r0 * r0 + r1 * r1 + r2 * r2)


@njit(cache=True, parallel=True)
def _hosts(Xe, lo, hi, h, P, cand, tol, iters, out_t, out_xi, inside):
    """For every point: the candidates in index order (cand sorted), a candidate outside its padded box skipped; the first that holds
    the point is the host; none: every candidate again, the one closest to the cube (max |xi| + res / h)."""
    n, k = cand.shape
    for i in prange(n):
        xi = np.empty(3)
        px, py, pz = P[i, 0], P[i, 1], P[i, 2]
        found = False
        for j in range(k):
            e = cand[i, j]
            pad = 1e-6 * h[e] + 1e-9
            if (px < lo[e, 0] - pad or px > hi[e, 0] + pad or py < lo[e, 1] - pad or py > hi[e, 1] + pad
                    or pz < lo[e, 2] - pad or pz > hi[e, 2] + pad):
                continue
            res = _inv(Xe[e], px, py, pz, iters, xi)
            if res <= tol * h[e] and max(abs(xi[0]), max(abs(xi[1]), abs(xi[2]))) <= 1 + tol:
                out_t[i] = e
                out_xi[i, 0] = xi[0]; out_xi[i, 1] = xi[1]; out_xi[i, 2] = xi[2]
                inside[i] = True
                found = True
                break
        if not found:
            best = 1e300
            for j in range(k):
                e = cand[i, j]
                res = _inv(Xe[e], px, py, pz, iters, xi)
                o = max(abs(xi[0]), max(abs(xi[1]), abs(xi[2]))) + res / h[e]
                if o < best:
                    best = o
                    out_t[i] = e
                    out_xi[i, 0] = min(1.0, max(-1.0, xi[0])); out_xi[i, 1] = min(1.0, max(-1.0, xi[1])); out_xi[i, 2] = min(1.0, max(-1.0, xi[2]))
            inside[i] = False


class Hosts:
    """The host search of a Hex20 mesh, set up once (centroids, boxes, sizes)."""

    def __init__(self, nodes, hexes, k=32, tol=1e-6, iters=25):
        from scipy.spatial import cKDTree
        from .nonlinear import hex_volumes
        self.nodes = np.asarray(nodes, float); self.hexes = np.asarray(hexes)
        self.Xe = np.ascontiguousarray(self.nodes[self.hexes])                 # (T, 20, 3)
        self.lo, self.hi = self.Xe.min(axis=1), self.Xe.max(axis=1)
        self.h = np.cbrt(np.abs(hex_volumes(self.nodes, self.hexes)))
        self.tree = cKDTree(self.Xe[:, :8].mean(axis=1))
        self.k, self.tol, self.iters = min(k, len(self.hexes)), tol, iters

    def __call__(self, P):
        """(element, xi (clipped for a point outside), inside) of every point of P (n, 3)."""
        P = np.ascontiguousarray(np.asarray(P, float).reshape(-1, 3))
        n = len(P)
        cand = np.sort(np.atleast_2d(self.tree.query(P, k=self.k)[1]).reshape(n, self.k), axis=1).astype(np.int64)
        t = np.empty(n, np.int64); xi = np.empty((n, 3)); ins = np.zeros(n, np.bool_)
        _hosts(self.Xe, self.lo, self.hi, self.h, P, cand, self.tol, self.iters, t, xi, ins)
        return t, xi, ins

    def inverse(self, e, P):
        """xi of the points P (n, 3) in the given elements e (n,) (not clipped) and the residual |x(xi) - p|."""
        P = np.asarray(P, float).reshape(-1, 3)
        xi = np.empty((len(P), 3)); res = np.empty(len(P))
        _inverse_many(self.Xe, np.asarray(e, np.int64), np.ascontiguousarray(P), self.iters, xi, res)
        return xi, res


@njit(cache=True, parallel=True)
def _inverse_many(Xe, e, P, iters, out, res):
    for i in prange(len(e)):
        xi = np.empty(3)
        res[i] = _inv(Xe[e[i]], P[i, 0], P[i, 1], P[i, 2], iters, xi)
        out[i, 0] = xi[0]; out[i, 1] = xi[1]; out[i, 2] = xi[2]


def weights(xi, quadratic=True, n_nodes=20):
    """The tie weights at xi (n, 3): 20 Hex20, 27 Hex27, or 8 trilinear functions."""
    if quadratic and n_nodes == 27:
        from . import hex27 as hx27
        return hx27.shape(xi)[0]
    from . import hex20 as hx
    if quadratic:
        return hx.shape(xi)[0]
    return np.prod(1.0 + xi[:, None, :] * hx.NAT[None, :8, :], axis=2) / 8.0


def _exits(H, e, p0, d, s_in, s_out, n=60):
    """For every row: the parameter where p0 + s d leaves the element e between s_in (inside) and s_out, by bisection on 'inside e'
    (all rows at once)."""
    a, b = np.array(s_in, float), np.array(s_out, float)
    tol = H.tol
    for _ in range(n):
        m = 0.5 * (a + b)
        xi, res = H.inverse(e, p0 + m[:, None] * d)
        ins = (res <= tol * H.h[e]) & (np.abs(xi).max(axis=1) <= 1 + tol)
        a = np.where(ins, m, a); b = np.where(ins, b, m)
        if ((b - a) * np.linalg.norm(d, axis=1)).max() < 1e-9:
            break
    return 0.5 * (a + b)


def host_pieces(nodes, hexes, bars, step, quadratic=True, sample=None, H=None, rounds=8, min_chord=0.05):
    """The roving pieces with both ends in one hexahedron (see the module doc): every bar cut where it crosses a face of the mesh
    (samples every ``sample`` mm, default step / 4, their hosts; between two samples in different elements the exit from the first
    by bisection; when the point just past it lies in a third element, the exit from that one too, up to ``rounds`` times), each
    chord split into ceil(length / step) equal pieces. A sample outside the solid (clipped host) is cut half way to its neighbour.
    Returns (t (P, 3), L (P,), A (P,), S (P, nn) = N(xi_1) - N(xi_0), D (P, nn) start dofs of the element, info)."""
    H = H or Hosts(nodes, hexes)
    m_hex = np.asarray(hexes).shape[1]
    nn = m_hex if quadratic else 8
    sample = float(sample or step / 4.0)
    p0s, ds, Ls, As, ss, segi, wf = [], [], [], [], [], [], []
    for p0, p1, area, kind in bars:
        p0 = np.asarray(p0, float); p1 = np.asarray(p1, float)
        d = p1 - p0; L = float(np.linalg.norm(d))
        if L < 1e-9:
            continue
        ns = max(2, int(np.ceil(L / sample)) + 1)
        k = len(p0s)
        p0s.append(p0); ds.append(d); Ls.append(L); As.append(float(area)); wf.append(kind == "weft")
        ss.append(np.linspace(0.0, 1.0, ns)); segi.append(np.full(ns, k))
    p0s, ds, Ls, As, wf = np.array(p0s), np.array(ds), np.array(Ls), np.array(As), np.array(wf, bool)
    s_all, g_all = np.concatenate(ss), np.concatenate(segi)
    P_all = p0s[g_all] + s_all[:, None] * ds[g_all]
    ht, _, hin = H(P_all)
    # cuts: between consecutive samples of a segment in different elements
    j = np.flatnonzero((g_all[1:] == g_all[:-1]) & (ht[1:] != ht[:-1]))
    cut_g, cut_s = [], []
    seg, e, lo, hi, e_end, inside0 = g_all[j], ht[j], s_all[j], s_all[j + 1], ht[j + 1], hin[j]
    for _ in range(rounds):
        if not len(seg):
            break
        sx = np.where(inside0, _exits(H, e, p0s[seg], ds[seg], lo, hi), 0.5 * (lo + hi)) if inside0.any() else 0.5 * (lo + hi)
        cut_g.append(seg); cut_s.append(sx)
        q = p0s[seg] + np.minimum(sx + 1e-7, hi)[:, None] * ds[seg]
        t1, _, in1 = H(q)
        more = in1 & (t1 != e_end) & (t1 != e)                         # a third element on the way: its exit too
        seg, e, lo, hi, e_end, inside0 = seg[more], t1[more], sx[more], hi[more], e_end[more], np.ones(int(more.sum()), bool)
    cut_g = np.concatenate(cut_g) if cut_g else np.zeros(0, np.int64)
    cut_s = np.concatenate(cut_s) if cut_s else np.zeros(0)
    # the chords: per segment, its cuts in order; the element of a chord holds its middle
    allg = np.concatenate([np.arange(len(Ls)), np.arange(len(Ls)), cut_g])
    alls = np.concatenate([np.zeros(len(Ls)), np.ones(len(Ls)), cut_s])
    o = np.lexsort((alls, allg))
    allg, alls = allg[o], alls[o]
    k = np.flatnonzero((allg[1:] == allg[:-1]) & (alls[1:] - alls[:-1] > 1e-12))
    cg, c0, c1 = allg[k], alls[k], alls[k + 1]
    ce, _, _ = H(p0s[cg] + (0.5 * (c0 + c1))[:, None] * ds[cg])
    # a chord shorter than min_chord (a roving grazing a corner of an element, down to 1e-10 mm) is left out: its piece would have
    # the stiffness E A / L of a near-zero length and a strain of rounding; the roving it leaves out is reported
    Lc = (c1 - c0) * Ls[cg]
    keep = Lc >= min_chord * step
    lost = float(Lc[~keep].sum())
    cg, c0, c1, ce, Lc = cg[keep], c0[keep], c1[keep], ce[keep], Lc[keep]
    # the pieces of every chord, their ends in the chord's element
    npc = np.maximum(1, np.ceil(Lc / step - 1e-9).astype(int))
    pg = np.repeat(cg, npc); pe = np.repeat(ce, npc)
    kk = np.arange(int(npc.sum())) - np.repeat(np.cumsum(npc) - npc, npc)
    a = np.repeat(c0, npc) + np.repeat(c1 - c0, npc) * kk / np.repeat(npc, npc)
    b = np.repeat(c0, npc) + np.repeat(c1 - c0, npc) * (kk + 1) / np.repeat(npc, npc)
    P0 = p0s[pg] + a[:, None] * ds[pg]; P1 = p0s[pg] + b[:, None] * ds[pg]
    xi0, _ = H.inverse(pe, P0); xi1, _ = H.inverse(pe, P1)
    W0, W1 = weights(np.clip(xi0, -1.0, 1.0), quadratic, n_nodes=m_hex), weights(np.clip(xi1, -1.0, 1.0), quadratic, n_nodes=m_hex)
    hexes = np.asarray(hexes)
    dofs = 3 * hexes[pe, :nn]
    Xp = np.asarray(nodes, float)[hexes[pe, :nn]]
    S, D = W1 - W0, dofs                                              # both ends in one element: one row of its nn nodes
    err = np.maximum(np.linalg.norm(np.einsum("pa,pai->pi", W0, Xp) - P0, axis=1), np.linalg.norm(np.einsum("pa,pai->pi", W1, Xp) - P1, axis=1))
    L_ = (b - a) * Ls[pg]
    info = dict(points=int(len(P_all)), chords=int(len(cg)), pieces=int(len(L_)), outside_samples=int((~hin).sum()),
                tie_err_max=float(err.max()) if len(err) else 0.0, n_tie_err_over_1um=int((err > 1e-3).sum()),
                piece_min=float(L_.min()) if len(L_) else 0.0, piece_mean=float(L_.mean()) if len(L_) else 0.0,
                n_short=int((L_ < 0.05 * step).sum()), chords_left_out=int((~keep).sum()), length_left_out=lost,
                length_left_out_share=lost / max(float(Ls.sum()), 1e-30), mid=0.5 * (P0 + P1), weft=wf[pg],
                w0=W0)                                                        # N(xi_0): the first end of each piece (the recorder of the views)
    return (ds[pg] / Ls[pg][:, None], L_, As[pg], S, D, info)
