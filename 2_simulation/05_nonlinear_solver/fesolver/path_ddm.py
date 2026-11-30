"""Path-dependent direct differentiation (DDM) of the nonlinear F-w curve with respect to a design parameter p (iteration 2, step 3;
user, 29 Nov 2026: "why do we use secant and not consistent tangent?", "focus on the M7").

The discrete problem of step n: R_n(u_n, X(p), h_{n-1}(p)) = f_int(u_n; X, h_{n-1}) + f_rov(u_n; X) - lam_n f_ext - f_0(X) = 0 on the
reduced space u = T q + lam g, with the history h_{n-1} committed at the end of step n-1 and the implicit update inside the step
(ATENA's scheme, the way nonlinear.solve runs it). Its total derivative along the converged path:

    K_t,r dq_n/dp = - T^T [ dR_n/dX . dX/dp + dR_n/dh_{n-1} . dh_{n-1}/dp ]      (at fixed u_n)
    du_n/dp = T dq_n/dp                                                          (dT/dp ~ 0, dg/dp = 0: see iteration 1)
    dh_n/dp = dU/deps . deps_n/dp + dU/dh_{n-1} . dh_{n-1}/dp + dU/dX . dX/dp      (the point update U, M7 or Cementitious2)
    dF_n/dp = d/dp [ reaction(f_int(u_n; X, h_{n-1}), lam_n) ]

How (semi-analytic, forward mode along the path): the base run is solved once with the consistent tangent at a tight tolerance and its
converged states (u_n, h_n, the broken rovings) are kept. For one parameter, two neighbouring designs X(p0 (1 +- eps)) on the frozen
topology carry two neighbouring histories h^+-_n: every operator derivative at fixed u_n (internal force, rovings, self-weight, the
reaction) is the central difference of the two designs with their histories, and the histories follow the base one along the
linearised path, h^+-_n = U(eps(u_n +- eps p0 du_n/dp; X^+-), h^+-_{n-1}), so dh_n/dp = (h^+_n - h^-_n) / (2 eps p0) to O(eps^2).
The linear system is solved exactly by GMRES with the Jacobian-vector product of the residual itself (central difference of the
base residual along T v, the history fixed at h_{n-1}), preconditioned by the LU (SuperLU) of the consistent tangent T^T K_t T; so the
derivative is that of the discrete equations the solver satisfies, even where the assembled tangent is not exact (the 1e-3 E_r of a
shortened roving piece, the 1e-5 K_el regularisation).

Where it is not differentiable: at a branch switch of the point update (a microplane at its boundary, a roving at its rupture strain),
the central difference picks the mean of the two sides; the broken rovings of each step are taken as fixed (a rupture is a jump).
The derivative is the one of the converged path; it is checked against central differences of whole runs at p0 (1 +- delta) solved
to the same tolerance (outputs/sensitivity/m7_path_beam.py, the WB1.0 module quarter in outputs/sensitivity/m7_path_wb10q.py).
"""
from __future__ import annotations

import copy
import tempfile
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from . import nonlinear as nl


def _copy_state(st):
    return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in st.items()}


class Problem:
    """One design: nodes, elements, law, constraint u = T q + lam g, self-weight f0, ramped force fext, reaction, rovings."""

    def __init__(self, X, H, law, T, g, f0=None, fext=None, reaction=None, reinf=None, element="HEX27", ngp=27, solve_kw=None):
        self.X, self.H, self.law = np.asarray(X, float), np.asarray(H), law
        self.T = sp.csr_matrix(T); self.g = np.asarray(g, float)
        self.n = self.T.shape[0]; self.n3 = 3 * len(self.X)
        if self.n != self.n3:
            raise NotImplementedError("path_ddm: dofs beyond the nodes (bolts, slips, hinged plates) are not covered")
        self.f0 = np.zeros(self.n) if f0 is None else np.asarray(f0, float)
        self.fext = np.zeros(self.n) if fext is None else np.asarray(fext, float)
        self.reaction = reaction
        self.reinf = reinf
        self.element, self.ngp = element, int(ngp)
        self.B, self.V, self.W = nl._gp_B(self.X, self.H, self.ngp, element)
        self.Lt = nl.element_bands(self.X, self.H, element)
        self.solve_kw = dict(solve_kw or {})

    @classmethod
    def from_capture(cls, args, kw):
        """The design nlrun.run_nl hands to nonlinear.solve (fesolver.sensitivity._capture_solve)."""
        X, H, law = args[0], args[1], args[2]
        c = kw["constraint"]
        extra = kw.get("extra") or {}
        if extra.get("n") or extra.get("K") is not None or extra.get("springs"):
            raise NotImplementedError("path_ddm: bolts, springs or hinged plates (extra) are not covered")
        p = cls(X, H, law, c["T"], c["g"], kw.get("f0"), kw.get("fext"), kw["reaction_fn"], kw.get("reinf"),
                kw.get("element", "HEX27"), kw.get("ngp", 27), solve_kw=kw)
        if kw.get("band", "element") != "element":
            raise NotImplementedError("path_ddm: band='point'")
        return p

    def fint(self, u, state, want_K=False, tangent="secant"):
        """Internal force of the concrete and the rovings at u from the committed ``state`` (the update implicit); the trial
        history; with want_K the concrete's matrix of ``tangent`` plus the rovings' tangent."""
        r = nl.internal_and_tangent(self.X, self.H, u[:self.n3], self.law, self.Lt, self.B, self.V, W=self.W, want_K=want_K,
                                    state=state, tangent=tangent, element=self.element)
        f, K, _, new = r
        if self.reinf is not None and self.reinf.n_pieces:
            self.reinf.add(u, f)
            if want_K:
                K = K + self.reinf.tangent(u)
        return f, new, K

    def resid(self, u, state, lam):
        f, new, _ = self.fint(u, state)
        return f - lam * self.fext - (self.f0 if lam > 0 else 0.0), f, new


def base_path(P, log=print, **over):
    """Solve the design P with nonlinear.solve (its captured options, ``over`` on top: tangent, tol, consistent_opts, ...) and keep
    the committed state of every step: list of dict(u, state, broken, lam, F, resid, converged, iters)."""
    kw = dict(P.solve_kw)
    kw.update(over)
    tol = float(kw.get("tol", 1e-3))
    steps = []
    prev = [None]

    def on_step(s, u, state, reinf, sig_gp, hist):
        steps.append(dict(u=u.copy(), state=_copy_state(state), broken=None if reinf is None else reinf.broken.copy(),
                          lam=float(hist["lam"][-1]), F=float(hist["reaction"][-1]), resid=float(hist["resid"][-1]),
                          iters=int(hist["iters"][-1]), converged=bool(hist["resid"][-1] <= tol)))
        return None
    on_step.want_hist = True
    kw["on_step"] = on_step
    kw["log"] = log
    kw["constraint"] = dict(T=P.T, g=P.g)
    for k in ("reinf", "f0", "fext", "reaction_fn", "element", "ngp"):
        kw.pop(k, None)
    t0 = time.time()
    r = nl.solve(P.X, P.H, P.law, {}, reinf=P.reinf, f0=P.f0, fext=P.fext, reaction_fn=P.reaction, element=P.element, ngp=P.ngp, **kw)
    return dict(steps=steps, seconds=time.time() - t0, state0=nl.new_state(len(P.H), P.ngp, P.law), hist=r["hist"])


def _gmres(Jv, b, M, rtol=1e-8, maxiter=10):
    n = len(b)
    A = spla.LinearOperator((n, n), matvec=Jv)
    Mop = spla.LinearOperator((n, n), matvec=M)
    it = [0]

    def cb(_):
        it[0] += 1
    try:
        x, info = spla.gmres(A, b, M=Mop, rtol=rtol, atol=0.0, restart=60, maxiter=maxiter, callback=cb, callback_type="pr_norm")
    except TypeError:                                              # scipy < 1.12
        x, info = spla.gmres(A, b, M=Mop, tol=rtol, restart=60, maxiter=maxiter, callback=cb, callback_type="pr_norm")
    res = float(np.linalg.norm(Jv(x) - b) / max(np.linalg.norm(b), 1e-300))
    return x, dict(info=int(info), iters=it[0], rel=res)


def path_sensitivity(P0, Pp, Pm, dp, path, log=print, exact=True, up_to=None):
    """dF_n/dp along the converged path of P0 (base_path) with the neighbouring designs Pp = P(p0 + dp/2), Pm = P(p0 - dp/2) on the
    same topology (dp = their distance in p). Returns per step dict(dF, F, w-free info, gmres). ``exact``: GMRES on the Jacobian of
    the residual (True) or the LU of the assembled consistent tangent alone (False)."""
    T = P0.T; Tt = T.T.tocsr()
    hp, hm = _copy_state(path["state0"]), _copy_state(path["state0"])
    h_prev = _copy_state(path["state0"])
    out = []
    steps = path["steps"] if up_to is None else path["steps"][:up_to]
    for n, st in enumerate(steps, 1):
        t0 = time.time()
        u, lam = st["u"], st["lam"]
        for P in (P0, Pp, Pm):
            if P.reinf is not None and st["broken"] is not None:
                P.reinf.broken[:] = st["broken"]
        # the right-hand side: the residual of the two designs with their histories at the base u
        Rp = Pp.resid(u, hp, lam)[0]; Rm = Pm.resid(u, hm, lam)[0]
        b = -(Tt @ (Rp - Rm)) / dp
        # the consistent tangent at the converged state (history h_{n-1}) as preconditioner, the residual's Jacobian as operator
        _, _, K = P0.fint(u, h_prev, want_K=True, tangent="consistent")
        Kr = (Tt @ K @ T).tocsc()
        lu = spla.splu(Kr)
        if exact:
            su = max(float(np.abs(u).max()), 1e-6)

            def Jv(v):
                d = T @ v
                tau = 1e-7 * su / max(float(np.abs(d).max()), 1e-300)
                return Tt @ (P0.resid(u + tau * d, h_prev, lam)[0] - P0.resid(u - tau * d, h_prev, lam)[0]) / (2 * tau)
            dq, ginfo = _gmres(Jv, b, lu.solve)
        else:
            dq = lu.solve(b); ginfo = dict(info=0, iters=0, rel=float("nan"))
        du = T @ dq
        # the reaction of the two designs at u +- du dp/2 with their histories, and their new histories
        _, fp, hp_new = Pp.resid(u + 0.5 * dp * du, hp, lam)
        _, fm, hm_new = Pm.resid(u - 0.5 * dp * du, hm, lam)
        dF = (float(Pp.reaction(fp, lam)) - float(Pm.reaction(fm, lam))) / dp
        hp, hm = hp_new, hm_new
        h_prev = st["state"]
        out.append(dict(step=n, lam=lam, F=st["F"], dF=dF, converged=st["converged"], resid=st["resid"], gmres=ginfo,
                        du_max=float(np.abs(du).max()), seconds=time.time() - t0))
        log(f"  ddm step {n:3d}  lam={lam:.4f}  F={st['F']:.6g}  dF/dp={dF:.6g}  gmres {ginfo['iters']} it rel {ginfo['rel']:.1e}  "
            f"({time.time() - t0:.1f} s)")
    return out


def capture(case, workdir=None):
    """(args, kwargs) that nlrun.run_nl gives nonlinear.solve for the case (a case with "parametric" through param_run)."""
    from .nlrun import run_nl
    from .sensitivity import _Captured, _capture_solve
    case = copy.deepcopy(case)
    an = dict(case["analysis"]); an["light"] = True; case["analysis"] = an
    with tempfile.TemporaryDirectory(dir=workdir) as d, _capture_solve():
        try:
            run_nl(case, d, verbose=False)
        except _Captured as c:
            return c.args_, c.kwargs
    raise RuntimeError("path_ddm.capture: run_nl did not reach nonlinear.solve")
