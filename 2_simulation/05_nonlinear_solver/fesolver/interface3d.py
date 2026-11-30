"""Zero-thickness 3-D interface element on the paired Quad9 faces of the conforming mesh (10_JP_TailoredMesh, increment 3).

(user, 29 Nov 2026: "so we have node to node contact, that is not actually a contact, this is a 3d interface layer")

The element.  Two Quad9 faces, one on each body, with the same nine points (fesolver/conforming_mesh.py: identical by
construction); 18 nodes.  The displacement jump [[u]] = u_s - u_m (slave minus master) is interpolated with the Quad9 functions
N_a and read in the frame of the face (n the outward normal of the slave facet, t1, t2 in its plane): opening g = -[[u]] . n
(> 0 open), slips s_k = [[u]] . t_k.  The traction t = D([[u]]) does virtual work int N_a ... dA; with the nodal (Gauss-Lobatto
3 x 3) rule the integration points are the nine node pairs and N_b(xi_a) = delta_ab, so

    K_e = sum_a  w_a  B_a^T D_a B_a,     w_a = W(xi_a) W(eta_a) |J(xi_a, eta_a)|

and B_a picks the jump of the pair a: the element is nine node-pair springs with the Lobatto weights.  Assembled over the faces,
every node pair carries the sum of the weights of the faces that hold it (joint_matched.lobatto_weights, positive for the Quad9).
Nodal integration keeps the traction profile free of the oscillations of the Gauss rule on stiff interfaces (Schellekens & de Borst
1993, Int. J. Numer. Meth. Eng. 36, 43-66).  The faces are planar (the facets of the waterbomb), so the frame is one per pair.

The law (an own formulation for the joint, with the parameter set of a 3-D interface as ATENA uses it as the reference for the
values: K_nn, K_tt, f_t, c, tan phi; nothing taken over from its code):
  normal      sigma = K_nn g (tension positive) while the pair is intact and sigma <= f_t; once sigma exceeds f_t the pair is
              broken for good (the history, committed after each converged increment) and carries compression only,
              sigma = K_nn min(g, 0)
  shear       tau_trial = K_tt (s - s_p) (s_p the committed plastic slip); Mohr-Coulomb limit f = max(c - sigma tan phi, 0), and
              f = 0 on a broken or open pair; |tau_trial| > f: radial return tau = f tau_trial / |tau_trial|, the slip goes to s_p
  failure     "interface_failure" "atena" (default, user 29 Nov 2026: "the zero thickness should have a mohr coulomb law like atena"):
              a pair that fails in tension or reaches the Mohr-Coulomb limit loses f_t and c for good and keeps only friction; an
              open failed pair keeps K_nn,min and K_tt,min (analysis.K_min_ratio); "keep_cohesion" = the law before that date
  settings    "frictionless" (K_tt 0, f_t 0, c 0: frictionless, no tension, the setting of the WB1.0 runs) and "mohr_coulomb"
              (the case's K_tt, f_t, c, tan phi); "frictionless" is the default and the production law of "joint":
              "conforming" (user, 29 Nov 2026: "drop the AL"); "rigid" (the augmented Lagrangian of joint_matched.MatchedContact)
              stays as an old switch, not converged in the production solver (review B1) and not used

Members for nonlinear.solve (the API of nonlinear.Unilateral, rank-one rows):
  Interface3D       the normal rows: one per node pair (v = n_s on the slave, -n_s on the master) and one per node-to-surface row
                    of the vertical step walls (no plan, not paired: contact_of's rows, with their lumped areas)
  Interface3DShear  the two tangential rows per pair (v = t_k, -t_k), reading the normal stress of the Interface3D at the same u
Their tangents are the diagonal of D in the face frame: exact (consistent) for the elastic, open and stick states and for the
frictionless setting; on a sliding pair the tangential rows carry the secant K_tt f / |tau_trial| (not the consistent, which
couples t1 and t2 and is not symmetric with friction). History is committed by the ``augment`` hook (called after the Newton
loop of an increment has converged; it returns False, so it never asks for more iterations) in iteration 1; since 29 Nov 2026 by
``commit`` on every accepted increment (converged or best iterate, any criteria), called by nonlinear.solve.
"""
from __future__ import annotations

import numpy as np

LAWS = ("rigid", "frictionless", "mohr_coulomb")


def law_of(an):
    law = str(an.get("interface_law", "frictionless"))       # the interface layer by default (user, 29 Nov 2026: "drop the AL")
    if law not in LAWS:
        raise ValueError(f"interface_law {law!r}: one of {LAWS}")
    return law


def _frame(n):
    from .joint_matched import _frame as f
    return f(np.asarray(n, float))


class _Rows:
    """Rank-one rows: nodes (R, m), vectors v (R, m, 3), weights w (R,) [mm^2]; the base of both members."""

    commit_on_accept = True                                      # nonlinear.solve commits the history on every accepted increment

    def __init__(self, n, nodes, v, w, ref=None, kind=None):
        self.n = int(n)
        self.nodes = np.ascontiguousarray(nodes, dtype=np.int64)
        R, m = self.nodes.shape
        self.fi = (3 * np.maximum(self.nodes, 0)[:, :, None] + np.arange(3)[None, None, :]).reshape(R, 3 * m)
        self.fw = np.where(self.nodes[:, :, None] >= 0, np.asarray(v, float), 0.0).reshape(R, 3 * m)
        self.v = self.fw.reshape(R, m, 3)
        self.w = np.asarray(w, float)
        self.area = self.w
        self.n_rows = R
        self.ref = ref if ref is not None else [("interface",)] * R
        self.kind = np.asarray(kind if kind is not None else ["contact"] * R)
        self.g0 = np.zeros(R)

    def jump(self, u):
        """v . u of every row (normal rows: the penetration -g; tangential rows: the slip s_k)."""
        return (u[self.fi] * self.fw).sum(1)

    def add(self, u, f):
        np.add.at(f, self.fi.ravel(), (self.force(u)[:, None] * self.fw).ravel())

    def tangent(self, u, elastic=False):
        import scipy.sparse as sp
        R = self.n_rows
        G = sp.csr_matrix((self.fw.ravel(), (np.repeat(np.arange(R), self.fi.shape[1]), self.fi.ravel())), shape=(R, self.n))
        return (G.T @ sp.diags(self.stiff(u, elastic)) @ G).tocsr()

    def follow(self, R_of, n_nodes):
        raise NotImplementedError("the 3-D interface is geometrically linear (its rows keep the undeformed frames)")


class Interface3D(_Rows):
    """The normal rows of the interface: row force w sigma_c (sigma_c = -sigma, the compressive stress [MPa]) along v."""

    def __init__(self, n, nodes, v, w, K_nn, f_t=0.0, ref=None, kind=None):
        super().__init__(n, nodes, v, w, ref, kind)
        self.K_nn = float(K_nn)
        self.f_t = float(f_t)
        self.broken = np.full(self.n_rows, self.f_t <= 0.0)      # f_t = 0: no tension from the start
        self.kappa = self.K_nn * self.w
        self.n_commit = 0
        self.k_min = 0.0                                         # nonlinear.set_min_stiffness: the open pairs' share of K_nn (0: as before)
        # failed for good (ATENA): opened past f_t or reached the Mohr-Coulomb limit in an accepted increment; read by the shear rows
        # ("interface_failure" "atena") for the loss of the cohesion. Not the same as ``broken``, which with f_t = 0 holds from the start.
        self.failed = np.zeros(self.n_rows, bool)

    def overlap(self, u):
        """The penetration p = -g [mm] (> 0 closed), as Unilateral.overlap."""
        return self.jump(u) - self.g0

    def _state(self, u):
        p = self.overlap(u)
        sig = -self.K_nn * p                                     # normal stress, tension positive
        broken = self.broken | (sig > self.f_t)
        sig = np.where(broken, np.where(sig <= 0.0, sig, self.k_min * sig), sig)   # an open broken pair: K_nn,min g (ATENA)
        return sig, broken, p

    def sigma(self, u):
        return self._state(u)[0]

    def force(self, u):
        return -self.w * self.sigma(u)

    def pressure(self, u):
        return np.maximum(-self.sigma(u), 0.0)

    def closed(self, u):
        return self.overlap(u) > 0.0

    def stiff(self, u, elastic=False):
        if elastic:
            return self.kappa * ((self.g0 <= 0.0) | ~self.broken)
        sig, broken, p = self._state(u)
        on = (p > 0.0) | ~broken
        return self.kappa * (np.where(on, 1.0, self.k_min) if self.k_min > 0.0 else on)

    def commit(self, u):
        """The history of an accepted increment (nonlinear.solve calls it where the rovings commit: converged or best iterate,
        any criteria; review I2, 29 Nov 2026): the pairs whose tension exceeded f_t are broken from now on."""
        self.broken = self._state(u)[1]
        self.failed |= -self.K_nn * self.overlap(u) > self.f_t
        self.n_commit += 1


class Interface3DShear(_Rows):
    """The two tangential rows of every pair: row force w tau_k along v = (t_k, -t_k); Mohr-Coulomb with the normal stress of
    ``normal`` (an Interface3D) at the same u. ``pair_of`` [R]: the normal row of each tangential row."""

    def __init__(self, n, nodes, v, w, normal, pair_of, K_tt, c=0.0, tan_phi=0.0, ref=None, failure="atena"):
        super().__init__(n, nodes, v, w, ref, kind=["shear"] * len(w))
        self.normal = normal
        self.pair_of = np.asarray(pair_of, int)
        self.K_tt, self.c, self.tan_phi = float(K_tt), float(c), float(tan_phi)
        self.s_p = np.zeros(self.n_rows)                         # committed plastic slip per row [mm]
        self.kappa = self.K_tt * self.w
        # (user, 29 Nov 2026: "the zero thickness should have a mohr coulomb law like atena"): "atena" = a pair that has failed, in
        # tension (sigma > f_t) or in shear (on the Mohr-Coulomb limit), keeps only friction: f_t = c = 0 from then on, and an open
        # failed pair keeps K_tt,min = k_min K_tt; "keep_cohesion" = the law before (cohesion kept after a tension break, no shear
        # failure, no K_tt,min)
        if failure not in ("atena", "keep_cohesion"):
            raise ValueError(f"interface_failure {failure!r}: 'atena' or 'keep_cohesion'")
        self.failure = failure
        self.k_min = 0.0                                         # nonlinear.set_min_stiffness: K_tt,min / K_tt of an open failed pair

    def overlap(self, u):
        return np.zeros(self.n_rows)                             # no penetration measure on a tangential row (reports read it)

    def _state(self, u):
        s = self.jump(u)
        tau = self.K_tt * (s - self.s_p)                         # trial
        sig, broken, p = self.normal._state(u)
        sig_r, br_r, p_r = sig[self.pair_of], broken[self.pair_of], p[self.pair_of]
        if self.failure == "atena":                              # a failed pair (opened past f_t, or on the limit before): no cohesion
            nm = self.normal
            c = np.where(nm.failed[self.pair_of] | (-nm.K_nn * p_r > nm.f_t), 0.0, self.c)
        else:
            c = self.c
        lim = np.maximum(c - sig_r * self.tan_phi, 0.0)
        gone = br_r & (p_r <= 0.0)                               # a broken pair that is open carries no shear
        lim = np.where(gone, 0.0, lim)
        # the norm of the trial traction of the pair: the rows come in (t1, t2) pairs of one normal row
        norm = np.sqrt(np.bincount(self.pair_of, weights=tau ** 2, minlength=len(sig)))[self.pair_of]
        slide = norm > lim
        scale = np.where(slide, lim / np.maximum(norm, 1e-300), 1.0)
        if self.failure == "atena":
            scale = np.where(gone, self.k_min, scale)            # K_tt,min on an open failed pair: force and stiffness k_min K_tt
            slide = slide & ~gone
        return tau * scale, scale, slide, s

    def force(self, u):
        return self.w * self._state(u)[0]

    def stiff(self, u, elastic=False):
        if elastic:
            return self.kappa.copy()
        return self.kappa * self._state(u)[1]

    def commit(self, u):
        """The plastic slip of an accepted increment (as Interface3D.commit); the order of the two commits does not matter (the
        normal state at u is the same before and after the normal member's commit)."""
        tau, _, slide, s = self._state(u)
        if self.K_tt > 0:
            self.s_p = s - tau / self.K_tt
        if self.failure == "atena" and slide.any():              # a pair on the Mohr-Coulomb limit has failed: f_t and c are gone
            k = np.unique(self.pair_of[slide])
            self.normal.broken[k] = True
            self.normal.failed[k] = True


def members_of(mesh, sysm, n_total, an, K_default, log=None):
    """The members of a run with "joint": "conforming" and "interface_law" "frictionless" or "mohr_coulomb": the normal rows of
    the node pairs (Lobatto weights, joint_matched.matched_rows) and of the wall pairs (node to surface, lumped areas), and, with
    K_tt > 0, the tangential rows. Parameters from the analysis: interface_K_nn [MPa/mm] (default ``K_default``, the K_nn of the
    node-to-surface interface of nlrun: K_nn, else penalty E / h = 10 E / h), interface_K_tt, f_t_joint, c_joint, tan_phi_joint.
    Returns (normal, shear or None)."""
    from .joint_matched import matched_rows
    log = log or (lambda *a, **k: None)
    law = law_of(an)
    nodes, v, w, ref = matched_rows(mesh)
    matched = {tuple(r["pair"]) for r in mesh.joint["regions"]}
    extra = [(pair, d) for pair, info in (sysm.get("contact_info") or {}).items() if tuple(int(q) for q in pair) not in matched
             for d in info["nodes"]]
    m = max(2, 1 + max((len(d["masters"]) for _, d in extra), default=1))
    Nn = -np.ones((len(nodes) + len(extra), m), int)
    V = np.zeros((len(Nn), m, 3))
    Nn[:len(nodes), :2] = nodes
    V[:len(nodes), :2] = v
    W = np.concatenate([w, np.array([d["area"] for _, d in extra], float)])
    for k, (pair, d) in enumerate(extra):
        i = len(nodes) + k
        n_s = np.asarray(d["d"], float)
        Nn[i, 0] = d["node"]; V[i, 0] = n_s
        for a, (mm, N) in enumerate(zip(d["masters"], d["N"])):
            Nn[i, 1 + a] = mm; V[i, 1 + a] = -N * n_s
    K_nn = float(an.get("interface_K_nn", K_default))
    if law == "frictionless":
        K_tt, f_t, c, tan_phi = 0.0, 0.0, 0.0, 0.0
    else:
        K_tt = float(an.get("interface_K_tt", K_nn))
        f_t, c, tan_phi = float(an.get("f_t_joint", 0.0)), float(an.get("c_joint", 0.0)), float(an.get("tan_phi_joint", 0.0))
    normal = Interface3D(n_total, Nn, V, W, K_nn, f_t=f_t, ref=ref + [tuple(int(q) for q in pair) for pair, _ in extra],
                         kind=["contact"] * len(nodes) + ["wall"] * len(extra))
    normal.n_matched, normal.n_wall = len(nodes), len(extra)
    shear = None
    if K_tt > 0 and len(nodes):
        T = np.zeros((2 * len(nodes), 2, 3))
        for k in range(len(nodes)):
            t1, t2 = _frame(v[k, 0])
            T[2 * k] = [t1, -t1]
            T[2 * k + 1] = [t2, -t2]
        shear = Interface3DShear(n_total, np.repeat(nodes, 2, axis=0), T, np.repeat(w, 2), normal, np.repeat(np.arange(len(nodes)), 2),
                                 K_tt, c=c, tan_phi=tan_phi, ref=[r for r in ref for _ in range(2)],
                                 failure=str(an.get("interface_failure", "atena")))
    log(f"3-D interface ({law}): {len(nodes)} node pairs of the conforming mesh ({'TRI6 lumped' if getattr(mesh, 'element', '') == 'TET10' else 'Gauss-Lobatto'} weights, {w.sum():.0f} mm2), "
        f"{len(extra)} node-to-surface rows on the {len(mesh.joint['walls'])} wall pairs; K_nn {K_nn:.0f} MPa/mm, K_tt {K_tt:g}, "
        f"f_t {f_t:g} MPa, c {c:g} MPa, tan phi {tan_phi:g}"
        + (f", after failure {an.get('interface_failure', 'atena')}" if K_tt > 0 else "") + f"; mesh mismatch {mesh.joint['mismatch']:.2e} mm")
    return normal, shear


def joint_members(springs):
    """The members of the 3-D interface layer in a list of springs (the normal and the tangential rows); the others (bearing,
    head/nut rows, plates, the beam, the dropped AL of "interface_law": "rigid") are not taken by elastic_with_joint."""
    return [q for q in springs if isinstance(q, (Interface3D, Interface3DShear))]


def elastic_with_joint(K0, T, f, joint, tol=1e-10, max_newton=40, log=None):
    """The elastic state under the permanent load f with the interface layer by its own law (review I1, 29 Nov 2026): K0 the
    linear matrix of the rest (the mesh, the bolts, the other springs by their elastic tangents, as the calibration of before),
    ``joint`` the members of the interface layer, evaluated on copies (their history stays as it is for the run). Newton on
    T^T (f - K0 u - f_j(u)) = 0 with u = T q: the first iterate with the closed (elastic) rows, then the law's tangent at every
    iterate, so the rows open where the joint opens (no tension) and the closed ones keep the compliance 1 / K_nn. Returns
    (u, info)."""
    import copy

    import scipy.sparse as sp

    from .nonlinear import _factor
    mem = [copy.deepcopy(q) for q in joint]
    n = K0.shape[0]
    T = sp.csr_matrix(T)
    TT = T.T.tocsr()
    u = np.zeros(n)
    ref = float(np.linalg.norm(TT @ f)) + 1e-30
    rel = np.inf
    it = 0
    for it in range(max_newton):
        fc = np.zeros(n)
        for q in mem:
            q.add(u, fc)
        r = TT @ (f - K0 @ u - fc)
        rel = float(np.linalg.norm(r)) / ref
        if it > 0 and rel <= tol:
            break
        Kt = K0
        for q in mem:
            Kt = Kt + q.tangent(u, elastic=(it == 0))
        u = u + T @ _factor((TT @ Kt @ T).tocsc()).solve(r)
    nrm = [q for q in mem if isinstance(q, Interface3D)]
    info = dict(newton=it, residual=rel, closed=int(sum(int((q.overlap(u) > 0).sum()) for q in nrm)),
                rows=int(sum(q.n_rows for q in nrm)))
    if log is not None:
        log(f"elastic state with the interface layer by its own law: {it} Newton iterations, residual {rel:.1e}, "
            f"{info['closed']} of {info['rows']} normal rows closed")
    return u, info
