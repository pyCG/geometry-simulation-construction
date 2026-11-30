"""Exact derivatives of the module geometry with respect to its design parameters.

The forward chain (kinematics -> ZTM -> TM -> TMS -> TMSE -> TMSEB) is explicit: every node is a closed-form function
of p = (a, b, c, e_x, e_y, gamma, h), with no implicit equation.  Running the same construction on dual numbers
(waterbomb.dual, forward-mode automatic differentiation) therefore returns every node X_i together with dX_i/dp,
exact to rounding.  The construction makes discrete choices on the way (which intersection points bound the slit,
which face a bolt axis pierces); the dual run takes the choices of the float run, so the derivative is that of the
geometry wherever these choices do not change, i.e. everywhere except on the boundaries where a choice switches.

Entry points
    node_jacobian(kwargs, kind)        X_ur_<kind> (n, 3) and dX/dp (n, 3, n_p) of the quarter module
    catalogue_jacobian(kwargs, kind)   the same for a catalogue part (mirrored and merged, default the full module)
    facet_planes(X, dX, faces)         unit normal n_k, offset delta_k = n_k . x and their derivatives per facet
    central_difference(f, kwargs)      the reference the tests compare with

A float build runs first, so every validity check of the package (slit, bolts) is applied to the design itself;
the dual run skips them (waterbomb.symmetric.TMS / TMSEB).
"""
from __future__ import annotations

import numpy as np

from .. import dual as D
from .module import WaterbombModule
from .scan import PARAM_NAMES

STAGES = ("ZTM", "TM", "TMS", "TMSE", "TMSEB")


def _build(kwargs, kind, slit_factor=0.5):
    """The construction of scan.build_nominal_mesh up to `kind` (the one parameters -> module path)."""
    wb = WaterbombModule(**kwargs)
    wb.zero_thickness_module()
    wb.thick_module()
    wb.compute_translation_vector()
    if kind in ("TMS", "TMSE", "TMSEB"):
        wb.thick_module_slits(factor=slit_factor)
    if kind in ("TMSE", "TMSEB"):
        wb.thick_module_slits_extended()
    if kind == "TMSEB":
        wb.thick_module_slits_extended_bolts()
    return wb


def node_jacobian(kwargs, kind="TMSEB", params=PARAM_NAMES, slit_factor=0.5):
    """(X, dX, wb): the nodes X_ur_<kind> (n, 3) of the float build, their derivatives dX (n, 3, len(params)) from
    the dual build, and the float module wb.  Raises when the dual values leave the float ones by more than 1e-9 mm
    (the two builds then took different branches)."""
    params = tuple(params)
    wb = _build(kwargs, kind, slit_factor)                      # float build: checks the design
    X = np.asarray(getattr(wb, f"X_ur_{kind}"), dtype=float)
    wbd = _build(D.seed(kwargs, params), kind, slit_factor)
    Xd, dX = D.jacobian(getattr(wbd, f"X_ur_{kind}"), len(params))
    if Xd.shape != X.shape or np.max(np.abs(Xd - X)) > 1e-9:
        raise RuntimeError(f"dual build of {kind} left the float build: max |dX| = {np.max(np.abs(Xd - X)):.3g} mm")
    return X, dX, wb


def mirror_jacobian(wb, X_ur, dX_ur, kind="TMSEB", part=0, tol=1e-6):
    """(X, faces, dX) of a catalogue part: the package mirrors the quarter by the signs (s_x, s_y, 1) of each
    quarter and merges coincident nodes (catalogue._mirror_mesh); a node keeps the quarter copy that created it, so
    its derivative is the mirrored derivative of that quarter node."""
    X, faces = wb.catalogue_surfaces(kind=kind, part=part, tol=tol)
    _, quarters = wb._catalogue_signs(part)
    index, rows = {}, []
    for sx, sy in quarters:
        s = np.array([sx, sy, 1.0])
        for i, p in enumerate(np.asarray(X_ur, float) * s):
            key = wb._cat_key(p, tol)
            if key not in index:
                index[key] = len(rows)
                rows.append((i, s))
    if len(rows) != len(X):
        raise RuntimeError(f"mirror map has {len(rows)} nodes, the catalogue {len(X)}")
    dX = np.stack([dX_ur[i] * s[:, None] for i, s in rows])
    Xm = np.stack([X_ur[i] * s for i, s in rows])
    if np.max(np.abs(Xm - X)) > 1e-9:
        raise RuntimeError("mirror map does not reproduce the catalogue nodes")
    return X, faces, dX


def catalogue_jacobian(kwargs, kind="TMSEB", part=0, params=PARAM_NAMES, slit_factor=0.5, tol=1e-6):
    """(X, faces, dX) of the catalogue part `part` (0 = the full module) of the module built from kwargs."""
    X_ur, dX_ur, wb = node_jacobian(kwargs, kind, params, slit_factor)
    return mirror_jacobian(wb, X_ur, dX_ur, kind, part, tol)


def facet_planes(X, dX, faces):
    """Per facet k: unit normal n_k (Newell), offset delta_k = n_k . c_k (c_k the vertex mean) and their
    derivatives dn_k (3, n_p), ddelta_k (n_p).  With N = sum_i x_i x x_{i+1} / 2:
    dn = (I - n n^T) dN / |N|,  d(delta) = dn . c + n . dc."""
    n_p = dX.shape[-1]
    out = []
    for f in faces:
        f = list(f)
        P, dP = X[f], dX[f]
        N, dN = np.zeros(3), np.zeros((3, n_p))
        for i in range(len(f)):
            j = (i + 1) % len(f)
            N += 0.5 * np.cross(P[i], P[j])
            dN += 0.5 * (np.cross(dP[i].T, P[j]).T + np.cross(P[i], dP[j].T).T)
        L = np.linalg.norm(N)
        n = N / L
        dn = (np.eye(3) - np.outer(n, n)) @ dN / L
        c, dc = P.mean(axis=0), dP.mean(axis=0)
        out.append((n, float(n @ c), dn, dn.T @ c + dc.T @ n))
    return out


def central_difference(f, kwargs, params=PARAM_NAMES, rel=1e-6):
    """Central differences of the array f(kwargs) along each parameter, step rel*|p| (rel for p = 0)."""
    cols = []
    for k in params:
        h = rel * max(abs(float(kwargs[k])), 1.0)
        up, lo = dict(kwargs), dict(kwargs)
        up[k] = float(kwargs[k]) + h
        lo[k] = float(kwargs[k]) - h
        cols.append((np.asarray(f(up), float) - np.asarray(f(lo), float)) / (2.0 * h))
    return np.stack(cols, axis=-1)


def normalised_sensitivities(kwargs, quantities, params=PARAM_NAMES):
    """S_qp = (p / q) dq/dp of scalar quantities q(wb) -> float (dual-aware functions of the dual module):
    the relative change of q per relative change of p.  Returns ({name: value}, {name: (n_p,) dq/dp},
    {name: (n_p,) S})."""
    wb = _build(kwargs, "TMSEB")
    wbd = _build(D.seed(kwargs, params), "TMSEB")
    p = np.array([float(kwargs[k]) for k in params])
    val, grad, sens = {}, {}, {}
    for name, q in quantities.items():
        q0 = float(q(wb))
        qd = q(wbd)
        g = qd.g if isinstance(qd, D.Dual) else np.zeros(len(params))
        val[name], grad[name] = q0, g
        sens[name] = p * g / q0 if q0 != 0 else np.full(len(params), np.nan)
    return val, grad, sens
