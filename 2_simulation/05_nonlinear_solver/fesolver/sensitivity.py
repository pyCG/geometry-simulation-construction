"""Design sensitivities of the FE response from the geometric parametrization X(p) (user, 29 Nov 2026: "use it", "it should be
already integrated in the workflow"): the elastic range by direct differentiation (DDM), the whole F-w curve by central
differences of fixed-topology runs (fesolver/param_run.py).

What is differentiated
  The run of a design p is the case at p meshed with the base topology (param_mesh.mesh_at: the same element array, only the
  node positions X(p) move) and the base roving pieces moved with the mesh (param_rovings). The quantities of interest:
    F_1   the reaction at the first load step (lam_1 = 1 / n_steps of the imposed displacement w_imp), elastic;
    k     the elastic stiffness dF/dw at the first step;
    F_cr  the first-cracking force of the elastic model: the reaction when the largest principal stress at a Gauss point first
          reaches f_t (with the self-weight); w_cr the imposed displacement there.
  S = (p / Q) dQ/dp is the normalised sensitivity (the % change of Q per % change of p).

The elastic model of a design is the one fesolver.nlrun.run_nl builds for its first step, taken from run_nl itself: the run is
started and nonlinear.solve is replaced, for the time of the call, by a function that keeps its arguments (capture): the nodes and
elements, the law, the rovings, the null-space constraint u = T q + lam g, the self-weight f0, the reaction function of the run.
Its matrix is the solver's initial matrix (nonlinear.internal_and_tangent at u = 0, plus the elastic rovings). So the elastic
sensitivities are those of the same model the nonlinear runs solve.

DDM (semi-analytic direct differentiation), for one parameter p with the base factor of K_r = T^T K T:
  G(q, p) = T^T (K (T q + lam g) - f0) = 0                         (the reduced equilibrium of the first step)
  K_r dq/dp = - dG/dp|_q                                            (one solve per parameter and load)
  du/dp = T dq/dp + (dT/dp) q + lam dg/dp,  dF/dp = d/dp [R(K u)]
The operator derivatives dK/dp, dT/dp, dg/dp, df0/dp and dR/dp are directional central differences along the mesh motion: the
models at p0 (1 +- eps) on the frozen topology, X(p0 +- eps p0) = X0 +- eps p0 dX/dp + O(eps^2), i.e. sum_e dK_e/dX_e . dX_e/dp
of the element routine (checked against the element routine along dX/dp in tests/test_sensitivity.py). The derivative of the
geometry itself, dX/dp, is that of the frozen-topology mesh (param_mesh.node_sensitivities), whose vertex nodes move as the exact
dual-number derivatives of the closed form (waterbomb.symmetric.derivatives; checked in the study).
F_cr: at the critical Gauss point g*, phi(lam, p) = sigma_1,g*(lam, p) - f_t = 0, so dlam/dp = -(dphi/dp) / (dphi/dlam) and
dF_cr/dp = dF/dp + dF/dlam dlam/dp (implicit function; valid while g* does not switch).

Finite differences (fd_linear): the same quantities from full solves at p0 (1 +- delta): the reference of the DDM.
The whole nonlinear curve (fd_curves): central differences of the F(w) of runs at p0 +- delta at the same w (the steps are the
same imposed displacements), and again with delta / 2: where both agree the derivative is resolved.

Not here (iteration 2+): the path-dependent DDM through the crack history (the secant matrix of this solver is not the consistent
tangent)."""
from __future__ import annotations

import contextlib
import copy
import tempfile
import time

import numpy as np
import scipy.sparse as sp

QOIS = ("F_1", "k", "F_cr", "w_cr")


class _Captured(Exception):
    def __init__(self, args, kwargs):
        super().__init__("captured")
        self.args_, self.kwargs = args, kwargs


@contextlib.contextmanager
def _capture_solve():
    from . import nonlinear as nl
    orig = nl.solve

    def solve(*args, **kwargs):
        raise _Captured(args, kwargs)
    nl.solve = solve
    try:
        yield
    finally:
        nl.solve = orig


class Model:
    """The elastic model of the first step of a run (capture)."""

    def __init__(self, case, args, kw):
        from . import nonlinear as nl
        X, tets, law = args[0], args[1], args[2]
        self.case = case
        self.X, self.tets, self.law = np.asarray(X, float), np.asarray(tets), law
        self.element = kw.get("element")
        an = case["analysis"]
        self.E, self.nu, self.f_t = float(an["E"]), float(an["nu"]), float(an["f_t"])
        self.reinf = kw.get("reinf")
        self.T = sp.csr_matrix(kw["constraint"]["T"])
        self.g = np.asarray(kw["constraint"]["g"], float)
        n = self.T.shape[0]
        self.n, self.n3 = n, 3 * len(self.X)
        pad = lambda v: np.zeros(n) if v is None else np.concatenate([v, np.zeros(n - len(v))]) if len(v) < n else np.asarray(v, float)   # noqa: E731
        self.f0, self.fext = pad(kw.get("f0")), pad(kw.get("fext"))
        self.reaction = kw["reaction_fn"]
        sched = kw.get("schedule")
        self.lam1 = float(sched[0]) if sched is not None else 1.0 / int(kw.get("n_steps", 30))
        self.w_imp = float(np.abs(self.g).max())
        extra = kw.get("extra")
        if extra is not None and (extra.get("K") is not None or extra.get("springs")):
            raise NotImplementedError("sensitivity: bolts, springs or hinged plates (extra) are not in the elastic model yet")
        Lt = nl.element_bands(self.X, self.tets, self.element)
        _, Kc, _ = nl.internal_and_tangent(self.X, self.tets, np.zeros(self.n3), law, Lt, want_K=True, element=self.element)
        self.Kc = Kc.tocsr()
        self.n_pieces = int(self.reinf.n_pieces) if self.reinf is not None else 0
        if self.n_pieces:
            self.reinf.tangent(np.zeros(self.n3), elastic=True)       # builds the assembler of the pieces (reinf._asm, reinf.kg)
        self.mask = None
        self.set_mask(None)

    def set_mask(self, mask):
        """K with the rovings in tension (``mask`` True) at E_r A / L and those in compression at the stiffness of the run's law:
        0 with analysis.roving_compression "soft" (the default: Reinforcement.sigma is 0 for a shortened piece), E_r A / L with
        "elastic". mask None: every piece at E_r A / L (the solver's initial matrix). The elastic state of the run is the one with
        the mask of its own strains (settle)."""
        K = self.Kc
        if self.n_pieces:
            r = self.reinf
            soft = 1.0 if getattr(r, "compression", "soft") == "elastic" else 0.0
            f = np.ones(self.n_pieces) if mask is None else np.where(mask, 1.0, soft)
            K = K + r._asm(((r.A * r.E_r / r.L * f)[:, None] * r.kg).ravel())
        n = self.n
        if n > self.n3:
            K = sp.block_diag([K, sp.csr_matrix((n - self.n3, n - self.n3))]).tocsr()
        self.K, self.mask, self._lu = K.tocsr(), (None if mask is None else np.asarray(mask, bool).copy()), None

    def settle(self, lam, max_pass=20):
        """The mask of the rovings in tension at the load factor lam (active-set passes from all pieces active until the set
        repeats); returns the number of passes. Without rovings nothing to do."""
        if not self.n_pieces:
            return 0
        if getattr(self.reinf, "compression", "soft") == "elastic":
            self.set_mask(None)
            return 0
        self.set_mask(None)
        for k in range(1, max_pass + 1):
            _, u = self.solve(lam)
            m = self.reinf.strain(u[:self.reinf.n]) > 0.0
            if self.mask is not None and np.array_equal(m, self.mask):
                return k
            self.set_mask(m)
        raise RuntimeError(f"sensitivity.settle: the roving set did not settle in {max_pass} passes")

    @classmethod
    def from_parts(cls, X, tets, K, T, g, f0, reaction, lam1, E, nu, f_t, element="HEX27", fext=None, reinf=None):
        """A model given by its parts (the tests: a Hex27 block without run_nl); K is the concrete's, ``reinf`` a
        nonlinear.Reinforcement on the same nodes or None."""
        m = cls.__new__(cls)
        m.case, m.X, m.tets, m.law, m.element = None, np.asarray(X, float), np.asarray(tets), None, element
        m.E, m.nu, m.f_t, m.reinf = float(E), float(nu), float(f_t), reinf
        m.n_pieces = int(reinf.n_pieces) if reinf is not None else 0
        m.T, m.g = sp.csr_matrix(T), np.asarray(g, float)
        m.Kc = sp.csr_matrix(K)
        m.n, m.n3 = m.T.shape[0], 3 * len(m.X)
        m.f0 = np.asarray(f0, float)
        m.fext = np.zeros(m.n) if fext is None else np.asarray(fext, float)
        m.reaction, m.lam1, m.w_imp = reaction, float(lam1), float(np.abs(m.g).max())
        if m.n_pieces:
            reinf.tangent(np.zeros(m.n3), elastic=True)
        m.set_mask(None)
        return m

    # the reduced system and its solution
    def factor(self):
        if self._lu is None:
            from .nonlinear import _factor
            self._lu = _factor((self.T.T @ self.K @ self.T).tocsc())
        return self._lu

    def G(self, q, lam):
        """The reduced residual T^T (K (T q + lam g) - f0 - lam fext)."""
        return self.T.T @ (self.K @ (self.T @ q + lam * self.g) - self.f0 - lam * self.fext)

    def solve(self, lam):
        """(q, u) of the elastic state at the load factor lam."""
        q = self.factor().solve(-self.G(np.zeros(self.T.shape[1]), lam))
        return q, self.T @ q + lam * self.g

    def F(self, u, lam):
        return float(self.reaction(self.K @ u, lam))

    def sigma1(self, u):
        """The largest principal stress (T, ngp) of the elastic state u at the Gauss points (Hex20/Hex27)."""
        from .elements import principal_and_vm
        if self.element == "HEX27":
            from . import hex27 as hx
            ng = 3
        else:
            from . import hex20 as hx
            ng = 2
        s = hx.gauss_stress(self.X, self.tets, u[:self.n3], self.E, self.nu, n_gauss=ng)
        s1, _, _ = principal_and_vm(s.reshape(-1, 6))
        return s1.reshape(s.shape[0], s.shape[1])


def capture(case, workdir=None):
    """The elastic Model of the first step of the case (run_nl up to nonlinear.solve; a case with "parametric" on the frozen
    topology through param_run)."""
    from .nlrun import run_nl
    case = copy.deepcopy(case)
    an = dict(case["analysis"])
    an["light"] = True                                     # no skin law, no fields: the capture stops before the solve anyway
    case["analysis"] = an
    with tempfile.TemporaryDirectory(dir=workdir) as d, _capture_solve():
        try:
            run_nl(case, d, verbose=False)
        except _Captured as c:
            return Model(case, c.args_, c.kwargs)
    raise RuntimeError("sensitivity.capture: run_nl did not reach nonlinear.solve")


# ─── the quantities of interest of one model ───────────────────────────────────────────────────────────────────────────

ETA = 0.5               # k = dF/dw as the central secant over lam_1 (1 -+ ETA): exact for the affine model (a scalar reaction),
                        # second order in the small transverse part of a vector reaction (|.| of the vector sum); a small ETA
                        # would divide the rounding of F by a small difference


def first_crack(m, lam_max=50.0, iters=80):
    """(lam_cr, element, point) where the largest principal stress first reaches f_t: sigma_1 at a point is a convex function of
    lam (the largest eigenvalue of an affine matrix function), so the first crossing of each point is found by bisection."""
    u0 = m.solve(0.0)[1]
    uw = m.solve(1.0)[1] - u0                                # the response per unit lam (the model is affine in lam)
    s0 = m.sigma1(u0)
    if (s0 >= m.f_t).any():
        return 0.0, None, None
    hi = np.full(s0.shape, lam_max)
    s_hi = m.sigma1(u0 + lam_max * uw)
    ok = s_hi >= m.f_t
    if not ok.any():
        return np.inf, None, None
    lo = np.zeros(s0.shape)
    from .elements import principal_and_vm
    if m.element == "HEX27":
        from . import hex27 as hx
        ng = 3
    else:
        from . import hex20 as hx
        ng = 2
    e0 = hx.gauss_strain(m.X, m.tets, u0[:m.n3], ng)
    ew = hx.gauss_strain(m.X, m.tets, uw[:m.n3], ng)
    from .hex27 import D_iso
    D = m.E * D_iso(1.0, m.nu)
    S0, Sw = np.einsum("kl,tgl->tgk", D, e0), np.einsum("kl,tgl->tgk", D, ew)
    idx = np.argwhere(ok)
    a, b = lo[ok], hi[ok]
    S0k, Swk = S0[ok], Sw[ok]
    for _ in range(iters):
        mid = 0.5 * (a + b)
        s1, _, _ = principal_and_vm(S0k + mid[:, None] * Swk)
        up = s1 >= m.f_t
        b = np.where(up, mid, b)
        a = np.where(up, a, mid)
    j = int(np.argmin(b))
    return float(b[j]), int(idx[j][0]), int(idx[j][1])


def sigma1_at(m, u, e, g):
    """sigma_1 of the elastic state u at the Gauss point g of the element e."""
    from .elements import principal_and_vm
    if m.element == "HEX27":
        from . import hex27 as hx
        ng = 3
    else:
        from . import hex20 as hx
        ng = 2
    s = hx.gauss_stress(m.X, m.tets[[e]], u[:m.n3], m.E, m.nu, n_gauss=ng)[0, g]
    return float(principal_and_vm(s[None, :])[0][0])


def qois(m):
    """dict(F_1, k, F_cr, w_cr, lam_cr, crit=(e, g), masks=(at lam_1, at lam_cr)) of the model. With rovings the model is
    piecewise linear (a shortened piece carries nothing, Reinforcement.sigma): the set of pieces in tension is settled at lam_1
    for F_1 and k, and at lam_cr for F_cr (passes until lam_cr and the set repeat)."""
    lam = m.lam1
    m.settle(lam)
    mask1 = m.mask
    F = {}
    for s in (-1, 0, 1):
        _, u = m.solve(lam * (1 + s * ETA))
        F[s] = m.F(u, lam * (1 + s * ETA))
    k = (F[1] - F[-1]) / (2 * ETA * lam * m.w_imp)
    lam_cr, e, g = first_crack(m)
    for _ in range(10):
        m.settle(lam_cr)
        l2, e, g = first_crack(m)
        if abs(l2 - lam_cr) <= 1e-12 * max(lam_cr, 1e-30):
            break
        lam_cr = l2
    else:
        raise RuntimeError("sensitivity.qois: the first crack and the roving set did not settle")
    lam_cr = l2
    _, u_cr = m.solve(lam_cr)
    return dict(F_1=F[0], k=k, F_cr=m.F(u_cr, lam_cr), w_cr=lam_cr * m.w_imp, lam_cr=lam_cr, crit=(e, g), masks=(mask1, m.mask))


# ─── DDM ────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def ddm(m0, mp, mm, dp, crit=None, lam_cr=None, masks=(None, None)):
    """dQ/dp of the QoIs by the semi-analytic DDM: the base model m0, the models mp, mm at p0 +- dp (the operator derivatives,
    dp small, e.g. 1e-5 p0); one solve with the base factor per load. ``crit`` (e, g), ``lam_cr`` and ``masks`` of qois(m0):
    the three models take the base set of rovings in tension (the frozen pieces are the same in all three), so the derivative is
    that of the piecewise-linear model on its current piece."""
    def use(mask):
        for m_ in (m0, mp, mm):
            if m_.n_pieces or mask is not None:
                m_.set_mask(mask)
        return m0.factor()
    lu = use(masks[0])

    def dstate(lam):
        q0, u0 = m0.solve(lam)
        dG = (mp.G(q0, lam) - mm.G(q0, lam)) / (2 * dp)
        dq = lu.solve(-dG)
        du = m0.T @ dq + ((mp.T - mm.T) @ q0) / (2 * dp) + lam * (mp.g - mm.g) / (2 * dp)
        return u0, du

    def dF(lam):
        u0, du = dstate(lam)
        return (mp.F(u0 + dp * du, lam) - mm.F(u0 - dp * du, lam)) / (2 * dp), u0, du
    lam = m0.lam1
    out = {}
    out["F_1"] = dF(lam)[0]
    dFp, dFm = dF(lam * (1 + ETA))[0], dF(lam * (1 - ETA))[0]
    out["k"] = (dFp - dFm) / (2 * ETA * lam * m0.w_imp)
    if crit is not None and crit[0] is not None:
        e, g = crit
        lu = use(masks[1])
        dF_cr, u_cr, du_cr = dF(lam_cr)
        # phi = sigma_1 - f_t at the critical point: dphi/dp along the mesh motion with u + dp du, dphi/dlam on the base model
        dphi_dp = (sigma1_at(mp, u_cr + dp * du_cr, e, g) - sigma1_at(mm, u_cr - dp * du_cr, e, g)) / (2 * dp)
        h = 1e-3 * lam_cr                                  # sigma_1 is smooth but not affine in lam: a small central step
        up, um = m0.solve(lam_cr + h)[1], m0.solve(lam_cr - h)[1]
        dphi_dl = (sigma1_at(m0, up, e, g) - sigma1_at(m0, um, e, g)) / (2 * h)
        dl = -dphi_dp / dphi_dl
        dF_dl = (m0.F(up, lam_cr + h) - m0.F(um, lam_cr - h)) / (2 * h)
        out["F_cr"] = dF_cr + dF_dl * dl
        out["w_cr"] = dl * m0.w_imp
    return out


def fd_linear(q_p, q_m, dp):
    """Central differences of the QoIs of the models at p0 +- dp (full solves)."""
    return {k: (q_p[k] - q_m[k]) / (2 * dp) for k in QOIS}


def normalised(p0, Q, dQ):
    """S = (p / Q) dQ/dp per QoI (None where Q = 0 or p = 0)."""
    return {k: (float(p0 * dQ[k] / Q[k]) if k in dQ and Q.get(k) not in (0, None) and p0 != 0 else None) for k in dQ}


# ─── the nonlinear curve ───────────────────────────────────────────────────────────────────────────────────────────────

CONVERGED = 0.05        # tol of the runs (user: 5 %); a step at or below it is converged


def curve_of(meta, factor=1.0):
    """(w, F, converged) of a run's meta (the reaction times the symmetry factor when asked)."""
    c = meta["curve"]
    w = np.abs(np.asarray(c["w"], float))
    F = factor * np.asarray(c["F"], float)
    tol = float(meta.get("analysis", {}).get("tol", CONVERGED))
    conv = np.asarray(c["resid"], float) <= tol + 1e-12
    return w, F, conv


def peak(w, F, conv):
    """(F_max, w at it, step index) over the converged steps."""
    if not conv.any():
        return None, None, None
    i = int(np.flatnonzero(conv)[np.argmax(F[conv])])
    return float(F[i]), float(w[i]), i


def fd_curves(mp, mm, dp, mp2=None, mm2=None):
    """dF(w)/dp by central differences of two runs at p0 +- dp, at the same steps (the same imposed w), on the steps converged in
    both; with the runs at +- dp/2 also the derivative of the half step and the relative change between them. Each run is
    (w, F, conv). Returns dict(w, dF, dF_half, change, steps)."""
    (wp, Fp, cp), (wm, Fm, cm) = mp, mm
    n = min(len(wp), len(wm))
    ok = cp[:n] & cm[:n]
    out = dict(w=wp[:n].tolist(), dF=((Fp[:n] - Fm[:n]) / (2 * dp)).tolist(), ok=ok.tolist())
    if mp2 is not None and mm2 is not None:
        (wp2, Fp2, cp2), (wm2, Fm2, cm2) = mp2, mm2
        n2 = min(n, len(wp2), len(wm2))
        ok2 = ok[:n2] & cp2[:n2] & cm2[:n2]
        dh = (Fp2[:n2] - Fm2[:n2]) / dp
        d1 = np.asarray(out["dF"][:n2])
        out["dF_half"] = dh.tolist()
        out["ok_both"] = ok2.tolist()
        out["change"] = (np.abs(d1 - dh) / np.maximum(np.abs(d1), 1e-300)).tolist()
    return out


def timed(f, *a, **k):
    t0 = time.perf_counter()
    r = f(*a, **k)
    return r, time.perf_counter() - t0


__all__ = ["QOIS", "Model", "capture", "qois", "ddm", "fd_linear", "normalised", "curve_of", "peak", "fd_curves", "first_crack",
           "ddm_study", "fd_study", "record", "design_sensitivity"]


# ─── the study of one design: DDM (elastic) and FD (the curve), one record for the page ─────────────────────────────────

FLAT = ("a", "gamma")                  # a and gamma move with c on the flat rule (param_mesh.coupled "flat")
UNITS = dict(a="mm", b="mm", c="mm", e_x="mm", e_y="mm", gamma="rad", h="mm")
EPS = 1e-5                             # the relative step of the operator derivatives of the DDM (1e-6 .. 1e-4 scanned on the block)


def coupling_of(k):
    return "flat" if k in FLAT else "none"


def ddm_study(case, params, eps=EPS, log=lambda s: None):
    """The elastic DDM of the case for the parameters: dict(Q0, crit, params={k: dict(p0, ddm, S)}). The case is the base design
    (free path); its models are built on the frozen topology of itself (param_run.design_case)."""
    from .param_mesh import PARAMS, TopologyLost, params_of
    from .param_run import design_case
    p0 = params_of(case)
    m0 = capture(design_case(case, {}, "none"))
    q0 = qois(m0)
    out = dict(Q0={k: q0[k] for k in QOIS}, lam_cr=q0["lam_cr"], crit=list(q0["crit"]), eps=eps, params={})
    for k in params:
        i = PARAMS.index(k)
        if p0[i] == 0:
            out["params"][k] = dict(p0=0.0, lost="the parameter is 0 at the base design: no relative step")
            continue
        dp = eps * p0[i]
        try:
            mp = capture(design_case(case, {k: p0[i] + dp}, coupling_of(k)))
            mm = capture(design_case(case, {k: p0[i] - dp}, coupling_of(k)))
        except TopologyLost as e:
            out["params"][k] = dict(p0=float(p0[i]), lost=f"{e.reason}: {e}")
            continue
        d = ddm(m0, mp, mm, dp, crit=q0["crit"], lam_cr=q0["lam_cr"], masks=q0["masks"])
        out["params"][k] = dict(p0=float(p0[i]), unit=UNITS[k], coupling=coupling_of(k), ddm=d, S=normalised(p0[i], q0, d))
        log(f"DDM {k}: " + ", ".join(f"S_{q} {v:+.3f}" for q, v in out["params"][k]["S"].items() if v is not None))
    return out


def fd_study(p0, base, runs, factor=1.0):
    """The curve sensitivities from the runs on the frozen topology: base the meta of p0, runs {param: {rel: meta}} (rel = +-delta,
    +-delta/2). Per parameter: dF/dw along w (kN per unit of p, times the symmetry factor), the normalised S(w) = p dF/dp / F_max,
    F_max and its S, the change between delta and delta/2. Returns {param: dict}."""
    from .param_mesh import PARAMS
    w0, F0, c0 = curve_of(base, factor)
    Fm0, wm0, im0 = peak(w0, F0, c0)
    out = {}
    for k, R in runs.items():
        rels = sorted({abs(r) for r in R})
        d = max(rels)
        pk = float(p0[PARAMS.index(k)])
        if not all(s * d in R for s in (1, -1)):
            out[k] = dict(p0=pk, lost="the runs at +-delta are missing")
            continue
        cp, cm = curve_of(R[d], factor), curve_of(R[-d], factor)
        dp = d * pk
        half = None
        if len(rels) > 1 and all(s * rels[0] in R for s in (1, -1)):
            half = (curve_of(R[rels[0]], factor), curve_of(R[-rels[0]], factor))
        cv = fd_curves(cp, cm, dp, *(half or (None, None)))
        Fp, _, _ = peak(*cp)
        Fm, _, _ = peak(*cm)
        rec = dict(p0=pk, unit=UNITS[k], coupling=coupling_of(k), delta=d, delta_half=rels[0] if half else None,
                   F_max=dict(plus=Fp, minus=Fm, dFdp=(Fp - Fm) / (2 * dp) if Fp is not None and Fm is not None else None),
                   curve=dict(w=cv["w"], dFdp=[v / 1000.0 for v in cv["dF"]], ok=cv["ok"],
                              S=[pk * v / Fm0 for v in cv["dF"]] if Fm0 else None))
        if half:
            Fp2, Fm2 = peak(*half[0])[0], peak(*half[1])[0]
            rec["F_max"]["dFdp_half"] = (Fp2 - Fm2) / dp if Fp2 is not None and Fm2 is not None else None
            rec["curve"].update(dFdp_half=[v / 1000.0 for v in cv["dF_half"]], ok_both=cv["ok_both"], change=cv["change"],
                                S_half=[pk * v / Fm0 for v in cv["dF_half"]] if Fm0 else None)
        if rec["F_max"]["dFdp"] is not None and Fm0:
            rec["S_F_max"] = pk * rec["F_max"]["dFdp"] / Fm0
            if rec["F_max"].get("dFdp_half") is not None:
                rec["S_F_max_half"] = pk * rec["F_max"]["dFdp_half"] / Fm0
        rec["peak_step"] = dict(base=im0, plus=peak(*cp)[2], minus=peak(*cm)[2])
        out[k] = rec
    return out, dict(F_max=Fm0, w_F_max=wm0, step=im0)


def record(case, ddm_out=None, fd_out=None, fd_base=None, method="both", factor=1.0, seconds=None):
    """The sensitivity record of one design for the page (WB-Workflow): Q0 (k and forces times the symmetry factor, kN), per
    parameter the normalised sensitivities S of k, F_1, F_cr (DDM) and F_max (FD), the dF/dp curve."""
    from .param_mesh import params_of
    p0 = params_of(case)
    rec = dict(method=method, factor=factor, params={}, seconds=seconds,
               note="S = (p / Q) dQ/dp, the % change of Q per % change of p; a and gamma with c on the flat rule c_flat(a, gamma); "
                    "DDM: elastic (first step, first cracking at sigma_1 = f_t), FD: central differences of runs on the frozen topology")
    Q0 = {}
    if ddm_out:
        q = ddm_out["Q0"]
        Q0.update(k=factor * q["k"] / 1000.0, F_1=factor * q["F_1"] / 1000.0, F_cr=factor * q["F_cr"] / 1000.0, w_cr=q["w_cr"])
    if fd_base:
        Q0.update(F_max=fd_base["F_max"] / 1000.0 if fd_base["F_max"] is not None else None, w_F_max=fd_base["w_F_max"])
    rec["Q0"] = Q0
    from .param_mesh import PARAMS
    for k in sorted(set((ddm_out or {}).get("params", {})) | set(fd_out or {}), key=PARAMS.index):
        r = dict(p0=float(p0[PARAMS.index(k)]), unit=UNITS[k], coupling=coupling_of(k))
        a = (ddm_out or {}).get("params", {}).get(k)
        if a:
            if a.get("lost"):
                r["lost_ddm"] = a["lost"]
            else:
                r["S"] = dict(a["S"])
                r["ddm"] = {q: v for q, v in a["ddm"].items()}
        b = (fd_out or {}).get(k)
        if b:
            if b.get("lost"):
                r["lost_fd"] = b["lost"]
            else:
                r.setdefault("S", {})["F_max"] = b.get("S_F_max")
                if b.get("S_F_max_half") is not None:
                    r["S"]["F_max_half"] = b["S_F_max_half"]
                r["fd"] = dict(delta=b["delta"], delta_half=b["delta_half"], F_max=b["F_max"], peak_step=b["peak_step"])
                r["curve"] = b["curve"]
        rec["params"][k] = r
    return rec


def design_sensitivity(case, base_meta, params, method="both", delta=0.01, delta_flat=0.005, half=True, work=".", log=lambda s: None):
    """The sensitivity record of one design (the WB-Workflow's solver stage): the DDM of the elastic range and/or the FD runs of
    the curve on the frozen topology (light runs in ``work``, removed after). ``base_meta`` the meta of the design's own run."""
    import json
    import time as _t
    from pathlib import Path
    from .nlrun import run_nl
    from .param_mesh import PARAMS, TopologyLost, params_of
    from .param_run import design_case
    t0 = _t.perf_counter()
    factor = float((case.get("symmetry") or {}).get("factor", 1))
    p0 = params_of(case)
    ddm_out = ddm_study(case, params, log=log) if method in ("ddm", "both") else None
    fd_out = fd_base = None
    if method in ("fd", "both"):
        runs = {}
        for k in params:
            i = PARAMS.index(k)
            d = delta_flat if k in FLAT else delta
            rels = (d, -d) + ((d / 2, -d / 2) if half else ())
            runs[k] = {}
            for r in rels:
                name = f"{case.get('name', 'design')}_sens_{k}_{'p' if r > 0 else 'm'}{abs(1e4 * r):.0f}"
                c = design_case(case, {k: p0[i] * (1 + r)}, coupling_of(k), name=name)
                c["analysis"] = dict(c["analysis"], light=True)
                try:
                    run_nl(c, work, verbose=False)
                except TopologyLost as e:
                    log(f"FD {k} {r:+g}: topology lost ({e.reason})")
                    break
                f = Path(work) / f"{name}_nl_meta.json"
                runs[k][r] = json.loads(f.read_text())
                for g in Path(work).glob(f"{name}_*"):
                    g.unlink()
        fd_out, fd_base = fd_study(p0, base_meta, runs, factor)
    return record(case, ddm_out, fd_out, fd_base, method, factor, seconds=_t.perf_counter() - t0)
