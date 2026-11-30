"""Nodal strains and stresses of a nonlinear run, for any element and any rule (user, 3 Nov 2026: "why do we have these spurious stresses? it
should be smooth", "the same for the strains").

The extrapolation of elements.nodal_stresses is exact for a stress linear in the element, which is the elastic TET10. A cracked section is not:
with one element through the depth a Gauss point at -39 MPa and one at +2 MPa extrapolate to +31 MPa at a corner of a material whose tensile
strength is 3.45 MPa, and the average over the elements at a node leaves rosettes at the nodes.

Two steps replace it, and neither extrapolates a stress.
strain: the strain of a TET10 or a wedge is a polynomial of the displacements, also in a cracked element. At every corner a linear polynomial is
    fitted to the strains of the Gauss points of the elements around it and read at the corner (the patch of Zienkiewicz and Zhu 1992), so that a
    strain field linear over the patch is met exactly and the jumps between elements are gone.
stress: the material law at the node, driven by the strain of the node through the steps of the run with a history of its own, at the band of
    the node. A skin stress is then what a material point at the skin would carry: within the strengths by construction, and equal to the elastic
    extrapolation before the first crack, the strain being linear.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from . import elements as el
from . import microplane as mpl
from . import nonlinear as nl
from . import shell
from .cementitious2 import Cementitious2, response_crack


def parse_rule(rule):
    """The rule stored with a run: an int for the tetrahedra, a string of shell.py for the wedges."""
    rule = str(rule)
    return int(rule) if rule.isdigit() else rule


def gp_xyz(X, E, rule, element=None):
    """Places of the integration points (T, g, 3); ``element`` "HEX20"/"HEX27": the Hex rule of ``rule`` points."""
    if element in ("HEX20", "HEX27"):
        return np.einsum("gc,tci->tgi", _hex_N(rule, element), X[E])
    if E.shape[1] > 10:
        return shell.gp_xyz(X, E, rule)
    Nq = np.array([el.tet10_N(p) for p in nl.RULES[rule][0]])
    return np.einsum("gc,tci->tgi", Nq, X[E])


def _hex_N(rule, element="HEX20"):
    """The Hex20 (g, 20) or Hex27 (g, 27) shape functions at the points of the rule of ``rule`` points."""
    if element == "HEX27":
        from . import hex27 as hx
    else:
        from . import hex20 as hx
    return hx.shape(hx.gauss_hex(nl.hex_rule(rule))[0])[0]


def gp_N(E, rule, element=None):
    """Shape functions at the integration points (g, n)."""
    if element in ("HEX20", "HEX27"):
        return _hex_N(rule, element)
    return shell.gp_N(E, rule) if E.shape[1] > 10 else np.array([el.tet10_N(p) for p in nl.RULES[rule][0]])


def gp_strains(B, E, u):
    """Strains of the integration points (T, g, 6) from the displacements (3N,)."""
    ue = u[el.element_dofs(E)]
    return np.stack([np.einsum("tij,tj->ti", Bg, ue) for Bg in B], axis=1)


def _mid_edges(E, element=None):
    """(mid-edge node, corner a, corner b) of the elements."""
    if element in ("HEX20", "HEX27"):
        from . import hex20 as hx
        return np.unique(np.vstack([np.c_[E[:, 8 + j], E[:, a], E[:, b]] for j, (a, b) in enumerate(hx.EDGES)]), axis=0)
    if E.shape[1] > 10:
        out = []
        for k in range(shell.levels_of(E)):
            for j, (a, b) in enumerate(el.TRI_MID):
                out.append(np.c_[E[:, 6 * k + 3 + j], E[:, 6 * k + a], E[:, 6 * k + b]])
        return np.unique(np.vstack(out), axis=0)
    return np.unique(np.vstack([np.c_[E[:, 4 + j], E[:, a], E[:, b]] for j, (a, b) in enumerate(el.MID)]), axis=0)


def patch_matrix(X, E, gp, element=None):
    """The sparse matrix from the values at the integration points, (T g,), to the nodes, (N,): the linear fit over the patch at a corner, the mean of
    the two corners at a mid-edge node. ``element`` "HEX20": the eight corners of every hexahedron, its twelve mid-edge nodes."""
    T, g = gp.shape[:2]; N = len(X)
    cols = E[:, :8] if element in ("HEX20", "HEX27") else (shell.corners(E) if E.shape[1] > 10 else E[:, :4])
    around = {}
    for t, c in enumerate(cols):
        for n in c:
            around.setdefault(int(n), []).append(t)
    rows, ids, vals = [], [], []
    for n, ts in around.items():
        ts = np.array(sorted(set(ts))); d = gp[ts].reshape(-1, 3) - X[n]
        size = max(float(np.abs(d).max()), 1e-9)
        P = np.c_[np.ones(len(d)), d / size]
        a = np.linalg.pinv(P, rcond=1e-8)[0]
        rows.append(np.full(len(a), n)); ids.append((ts[:, None] * g + np.arange(g)).ravel()); vals.append(a)
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(ids))), shape=(N, T * g))
    m = _mid_edges(E, element); m = m[np.unique(m[:, 0], return_index=True)[1]]
    keep = np.ones(N); keep[m[:, 0]] = 0.0
    sr = [m[:, 0], m[:, 0]]; sc = [m[:, 1], m[:, 2]]; sv = [np.full(len(m), 0.5), np.full(len(m), 0.5)]
    if element == "HEX27":
        from .hex27 import FACES as F27
        fc = np.vstack([np.c_[E[:, F[8]], E[:, F[0]], E[:, F[1]], E[:, F[2]], E[:, F[3]]] for F in F27])
        fc = fc[np.unique(fc[:, 0], return_index=True)[1]]
        keep[fc[:, 0]] = 0.0
        for j in range(1, 5):
            sr.append(fc[:, 0]); sc.append(fc[:, j]); sv.append(np.full(len(fc), 0.25))
        bc = E[:, 26]
        keep[bc] = 0.0
        for j in range(8):
            sr.append(bc); sc.append(E[:, j]); sv.append(np.full(len(bc), 0.125))
    S = sp.diags(keep) + sp.csr_matrix((np.concatenate(sv), (np.concatenate(sr), np.concatenate(sc))), shape=(N, N))
    return (S @ A).tocsr()


def element_to_nodes(E, vals, N):
    """The mean over the elements at a node of a value per element."""
    out = np.zeros(N); c = np.zeros(N); v = np.repeat(np.asarray(vals, float), E.shape[1])
    np.add.at(out, E.ravel(), v); np.add.at(c, E.ravel(), 1.0)
    return out / np.maximum(c, 1.0)


class LawPoints:
    """The material law at n points with a history of their own: step(eps) the strains (n, 6) of the next step of the run, returns the stresses (n, 6).
    args are the law's constants as run_bending.py stores them, per point where they vary (at_points). free_z marks the points with sigma_z = 0, those of a free
    face and of an enhanced wedge: their thickness strain is solved at the point, and self.eps holds the strains the stress belongs to."""
    def __init__(self, law, args, h, at_points=None, free_z=None, ft_factor=None):
        self.law, self.h, self.n = law, np.asarray(h, float), len(h); self.ft = None
        self.free = np.zeros(self.n, bool) if free_z is None else np.asarray(free_z, bool); self.ez = np.zeros(self.n); self.eps = None
        args = dict(args)
        if at_points:
            args = {k: (at_points(v) if isinstance(v, list) else v) for k, v in args.items()}
        if law == "M7":
            self.mat = mpl.M7(**args); self.state = mpl.new_state_m7(self.n)
        elif law == "Cementitious2":
            self.mat = Cementitious2(**args)
            self.ft = None if ft_factor is None else self.mat.ft * np.asarray(ft_factor, float)
            self.kt, self.kc = np.zeros((self.n, 3)), np.zeros((self.n, 3))
            self.frame = np.broadcast_to(np.eye(3), (self.n, 3, 3)).copy(); self.has = np.zeros(self.n, bool)
        else:
            raise ValueError("no recovery for the law %s" % law)

    def _point(self, eps, sr=None):
        if self.law == "M7":
            self.mat.sr_elem = sr
            sig, D, upd = mpl.response_m7(eps, self.state, self.mat, h=self.h, want_D=True)
            return sig, D, upd
        sig, D, kt, kc, frame, has = response_crack(eps, self.mat, self.h, self.h, self.frame, self.has, self.kt, self.kc, freeze=False, ft=self.ft, sr=sr)
        return sig, D, (kt, kc, frame, has)

    def step(self, eps, sr=None):
        e = np.array(eps, float)
        if self.free.any():
            e[self.free, 2] = self.ez[self.free]
        for _ in range(6):
            sig, D, upd = self._point(e, sr)
            if not self.free.any() or np.abs(sig[self.free, 2]).max() < 0.01:
                break
            e[self.free, 2] -= sig[self.free, 2] / np.maximum(D[self.free, 2, 2], 1e-3 * self.mat.E)
        self.ez = e[:, 2].copy(); self.eps = e
        if self.law == "M7":
            self.state = {**self.state, **upd}
        else:
            self.kt, self.kc, self.frame, self.has = upd
        return sig
