"""ATENA ``CC3DNonLinCementitious2`` as the fracture-plastic model of the Theory manual
(Sec. 2.2, Cervenka, Cervenka & Eligehausen 1998; Cervenka & Papanikolaou 2008), for the
solver of :mod:`nonlinear`.

The strain splits into elastic, plastic and fracturing parts (Eq. 2.36), and the stress is
sigma = E (eps - eps^p - eps^f) (Eq. 2.37, from the state at the start of the step, ATENA's
UPDATE_IP_EACH_STEP).  The two parts are solved separately and combined by Algorithm 2:

* fracture (Sec. 2.2.3): Rankine criterion per direction of the crack frame (fixed at the
  onset of cracking, FIXED 1), the fracturing multiplier of Eq. 2.42 with the constrained
  modulus E_kkkk and the Hordijk strength f_t(w), w = L_t (eps^f max), the crack band L_t the
  element projected into the crack direction; a cracked direction off its envelope follows
  the secant to the origin (f_U = 0, Eqs. 2.44 to 2.46, a closed crack carries compression
  elastically); the crack shear stiffness s_F min(E^cr_ii, E^cr_jj) in series with G (Eqs.
  2.47, 2.49) and the shear stress on a crack capped at the tensile strength;
* plasticity (Sec. 2.2.4): the Menetrey-Willam surface (Eq. 2.54) with the tensile strength
  multiplied by FT_MULTIP in its friction parameter, the hardening parameter
  c = (f_c(eps^p_eq)/f_c)^2 (Eq. 2.56) of the elliptic hardening (Eq. 2.57) and the softening
  linear in the plastic displacement w = (eps^p_eq - eps_cp) L_c to zero at w_d (Fig. 2-21),
  eps^p_eq the sum of the smallest principal plastic strain increments (Eq. 2.55), the return
  along the gradient of G = beta I_1/sqrt(3) + sqrt(2 J_2) (Eqs. 2.58 to 2.70, solved for the
  multiplier by a bracketed secant iteration);
* combination (Sec. 2.2.5, Algorithm 2): fracture first (the reversed order of the manual when
  the first step violates Rankine), then plastic and fracture in turn with the relaxation b of
  Eqs. 2.74 to 2.76 (chi = 1/2); after the plastic criterion is violated the tensile strength
  of the point is zero, the maximal fracturing strain is at least (f_t/f_c) eps^p_eq (Eq. 2.77),
  and the compressive strength of a cracked point is r_c f_c, r_c = 1/(0.8 + 170 eps_1) >=
  FC_REDUCTION (Eq. 2.78);
* substeps (Input File Format, SUBSTEPS_PER_FT 3, MAX_SUBSTEPS 10): an increment of a
  nonlinear point is cut so that f_t/E is reached in three substeps.

The matrix for the structural Newton is a secant, as in ATENA (Sec. 2.2.5, "on the structural
level secant matrix is used"): D_s = (C_e + C_f + C_p)^-1 with the crack compliance C_f of the
frame (normal eps^f_k / sigma_k, shear 1/G_s - 1/G) and the plastic compliance
C_p = eps^p (x) eps^p / (sigma . eps^p), so that D_s eps = sigma at the point.  Signs: tension
positive, compressive strengths and strains negative as in ATENA's input.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .cementitious2 import Cementitious2, hordijk, strain_rotation, SECANT_FLOOR
from . import eig3


def _eigh(A):
    """numpy.linalg.eigh (the default), or the closed form of fesolver/eig3.py with FE_EIG=closed."""
    return np.linalg.eigh(A) if not eig3.CLOSED else eig3.eigh(A)


def _eigvalsh(A):
    """numpy.linalg.eigvalsh (the default), or the closed form of fesolver/eig3.py with FE_EIG=closed."""
    return np.linalg.eigvalsh(A) if not eig3.CLOSED else eig3.eigvalsh(A)


SQ2, SQ3, SQ6 = np.sqrt(2.0), np.sqrt(3.0), np.sqrt(6.0)
PAIRS = ((0, 1), (1, 2), (2, 0))


@dataclass
class FracturePlastic(Cementitious2):
    """Cementitious2 parameters (E, nu, ft, fc, Gf, fc0, eps_cp, wd, e_ecc, beta, sF, fc_red,
    crush_kills_tension) plus the numerical ones of ATENA's input."""
    ft_multip: float = 2.1          # FT_MULTIP: f_t of the plastic surface = 2.1 f_t (the surfaces intersect)
    substeps_per_ft: float = 3.0    # SUBSTEPS_PER_FT
    max_substeps: int = 10          # MAX_SUBSTEPS
    max_iter: int = 30              # Algorithm 2 iterations
    tol: float = 1e-5               # Algorithm 2: |eps^f(i) - eps^f(i-1)| <= tol f_t/E
    chi: float = 0.5                # requested (linear) convergence rate of Algorithm 2


def new_state_fp(n):
    """History of n points: strain, plastic strain and eps^p_eq at the last commit, the maximal
    fracturing strain per frame direction, the crack frame and whether it is fixed."""
    return dict(eps=np.zeros((n, 6)), ep=np.zeros((n, 6)), kap=np.zeros(n), kt=np.zeros((n, 3)),
                frame=np.broadcast_to(np.eye(3), (n, 3, 3)).copy(), has=np.zeros(n, bool))


# ----------------------------------------------------------------------------- helpers
def _tens(v, eng):
    t = np.empty((len(v), 3, 3)); f = 0.5 if eng else 1.0
    t[:, 0, 0] = v[:, 0]; t[:, 1, 1] = v[:, 1]; t[:, 2, 2] = v[:, 2]
    t[:, 0, 1] = t[:, 1, 0] = f * v[:, 3]
    t[:, 1, 2] = t[:, 2, 1] = f * v[:, 4]
    t[:, 0, 2] = t[:, 2, 0] = f * v[:, 5]
    return t


def _voigt(t, eng):
    f = 2.0 if eng else 1.0
    return np.stack([t[:, 0, 0], t[:, 1, 1], t[:, 2, 2], f * t[:, 0, 1], f * t[:, 1, 2], f * t[:, 0, 2]], 1)


def _consts(mat):
    E, nu = mat.E, mat.nu
    lam = E * nu / ((1 + nu) * (1 - 2 * nu)); G = E / (2 * (1 + nu)); K = E / (3 * (1 - 2 * nu))
    return E, nu, lam, G, K, lam + 2 * G


def _compliance(mat):
    E, nu, G = mat.E, mat.nu, mat.E / (2 * (1 + mat.nu))
    C = np.zeros((6, 6)); C[:3, :3] = -nu / E
    C[np.arange(3), np.arange(3)] = 1.0 / E
    C[np.arange(3, 6), np.arange(3, 6)] = 1.0 / G
    return C


def _bands(V, Xe, L):
    """Size of the element projected into the three frame directions (ATENA Fig. 2-20), (n,3)."""
    if Xe is None:
        return np.repeat(np.asarray(L, float)[:, None], 3, 1)
    proj = np.einsum("nkd,ndi->nki", Xe, V)
    return proj.max(axis=1) - proj.min(axis=1)


def _dhordijk(w, mat, wc):
    """d(sigma/ft)/dw of the Hordijk law."""
    x = np.clip(w / wc, 0.0, 1.0); c1, c2 = mat.c1, mat.c2
    d = 3 * c1 ** 3 * x ** 2 * np.exp(-c2 * x) - c2 * (1 + (c1 * x) ** 3) * np.exp(-c2 * x) - (1 + c1 ** 3) * np.exp(-c2)
    return np.where((w >= 0.0) & (w < wc), d / wc, 0.0)


def _traction(e, c, ft3, L3, wc3, open_, mat):
    """Normal traction of a crack direction at the fracturing strain e >= 0 and its slope: on the
    secant to the origin below the largest crack (e/c), on the Hordijk envelope beyond it
    (f_t(L e)), i.e. min(e/c, f_t(L e)) since the envelope only falls; f_t at e = 0 for a direction
    that never cracked (c = 0); zero for a point without tensile strength."""
    w = e * L3
    f = ft3 * hordijk(w, mat, wc3); df = ft3 * L3 * _dhordijk(w, mat, wc3)
    with np.errstate(divide="ignore", invalid="ignore"):
        sec = np.where(c > 0.0, e / np.where(c > 0.0, c, 1.0), np.inf)
        dsec = np.where(c > 0.0, 1.0 / np.where(c > 0.0, c, 1.0), 0.0)
    on_sec = sec < f
    S = np.where(on_sec, sec, f); dS = np.where(on_sec, dsec, df)
    return np.where(open_, 0.0, S), np.where(open_, 0.0, dS)


def _crack_strains(en, c, ft3, L3, wc3, open_, En, mat):
    """Normal fracturing strains of the three frame directions: sigma = En (en - ef) and, per
    direction, either ef_k = 0 with sigma_k <= S_k(0) or ef_k > 0 with sigma_k = S_k(ef_k) (the
    Rankine return of Eq. 2.42 with the Poisson coupling of E_ijkk).  Semi-smooth Newton with an
    active set, the three directions together, batched 3 x 3 solves."""
    n = len(en)
    ef = np.zeros((n, 3))
    S0, _ = _traction(ef, c, ft3, L3, wc3, open_, mat)
    I3 = np.eye(3)
    live = np.arange(n)
    tolR = 1e-10 * max(mat.ft, 1.0)
    etiny = 1e-13 * max(mat.ft / mat.E, 1e-12)                                 # below this a fracturing strain is zero
    for _ in range(50):
        if not len(live):
            break
        e = ef[live]
        sg = (en[live] - e) @ En
        S, dS = _traction(e, c[live], ft3[live], L3[live], wc3[live], open_[live], mat)
        act = (e > etiny) | (sg > S0[live] + tolR)
        R = np.where(act, sg - S, e)
        J = np.where(act[:, :, None], -En[None, :, :] - dS[:, :, None] * I3[None], I3[None])
        d = np.linalg.solve(J, -R[:, :, None])[:, :, 0]
        en_ = e + d
        ef[live] = np.where(en_ > etiny, en_, 0.0)                              # a closed crack is exactly zero
        done = (np.abs(R).max(1) <= tolR) & (np.abs(d).max(1) <= 1e-15 + 1e-11 * np.abs(e).max(1))
        live = live[~done]
    return ef


# ----------------------------------------------------------------------------- fracture
def fracture(efe, mat, kt, frame, has, ft, Xe=None, L=None):
    """Rankine fracture of the strain ``efe`` = eps - eps^p (n,6) from the committed maximal
    fracturing strains ``kt`` (n,3) in the frame ``frame``/``has``, tensile strength ``ft`` (n,).
    Returns dict(sig, ef (global fracturing strain, engineering), kt (new maxima), V (frame),
    cn (normal crack compliance), cs (shear crack compliance))."""
    E, nu, lam, G, K, Ekk = _consts(mat)
    n = len(efe)
    et = _tens(efe, True)
    _, Vcur = _eigh(et)
    V = np.where(has[:, None, None], frame, Vcur)
    Ef = np.einsum("nki,nkl,nlj->nij", V, et, V)
    en = np.stack([Ef[:, 0, 0], Ef[:, 1, 1], Ef[:, 2, 2]], 1)
    gs = 2.0 * np.stack([Ef[:, 0, 1], Ef[:, 1, 2], Ef[:, 2, 0]], 1)
    L3 = _bands(V, Xe, L)
    ft3 = np.repeat(np.asarray(ft, float)[:, None], 3, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        wc3 = np.where(ft3 > 0.0, 5.14 * mat.Gf / np.maximum(ft3, 1e-300), 1.0)
    flim = np.where(ft3 > 0.0, ft3 * hordijk(kt * L3, mat, wc3), 0.0)          # current strength per direction
    open_ = (ft3 <= 0.0) | ((kt > 0.0) & (flim <= 1e-9 * mat.ft))              # no tension left
    with np.errstate(divide="ignore", invalid="ignore"):
        c = np.where((kt > 0.0) & ~open_, kt / np.maximum(flim, 1e-300), 0.0)  # secant crack compliance (to the origin)
    En = np.full((3, 3), lam) + 2 * G * np.eye(3)
    ef = _crack_strains(en, c, ft3, L3, wc3, open_, En, mat)
    kt_new = np.maximum(kt, ef)
    sn = (en - ef) @ En
    flim_n = np.where(ft3 > 0.0, ft3 * hordijk(kt_new * L3, mat, wc3), 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        Ecr = np.where(kt_new > 0.0, flim_n / kt_new, np.inf)                  # Eq. 2.46
    tau = np.empty((n, 3)); Gsec = np.empty((n, 3))
    for r, (i, j) in enumerate(PAIRS):
        Gcr = mat.sF * np.minimum(Ecr[:, i], Ecr[:, j])                        # Eq. 2.47
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            Gs = np.where(np.isfinite(Gcr), G * Gcr / (G + Gcr), G)          # in series with G (Eq. 2.49)
        t = Gs * gs[:, r]
        cracked = (kt_new[:, i] > 0.0) | (kt_new[:, j] > 0.0)
        cap = np.where(cracked, np.asarray(ft, float), np.inf)                # |tau| <= f_t on a crack
        t = np.sign(t) * np.minimum(np.abs(t), cap)
        tau[:, r] = t
        with np.errstate(divide="ignore", invalid="ignore"):
            Gsec[:, r] = np.where(np.abs(gs[:, r]) > 1e-15, t / gs[:, r], Gs)
    Gsec = np.clip(np.nan_to_num(Gsec, nan=G), SECANT_FLOOR * G, G)
    S = np.zeros((n, 3, 3)); S[:, 0, 0], S[:, 1, 1], S[:, 2, 2] = sn[:, 0], sn[:, 1], sn[:, 2]
    F = np.zeros((n, 3, 3)); F[:, 0, 0], F[:, 1, 1], F[:, 2, 2] = ef[:, 0], ef[:, 1], ef[:, 2]
    for r, (i, j) in enumerate(PAIRS):
        S[:, i, j] = S[:, j, i] = tau[:, r]
        F[:, i, j] = F[:, j, i] = 0.5 * (gs[:, r] - tau[:, r] / G)
    sig = _voigt(np.einsum("nik,nkl,njl->nij", V, S, V), False)
    efg = _voigt(np.einsum("nik,nkl,njl->nij", V, F, V), True)
    with np.errstate(divide="ignore", invalid="ignore"):
        cn = np.where((ef > 0.0) & (sn > 0.0), ef / sn, 0.0)                    # compliance of the open cracks
    cn = np.where((ef > 0.0) & (sn <= 1e-12 * mat.ft), (1.0 / SECANT_FLOOR - 1.0) / E, cn)
    cn = np.minimum(np.nan_to_num(cn), (1.0 / SECANT_FLOOR - 1.0) / E)
    cs = 1.0 / Gsec - 1.0 / G
    return dict(sig=sig, ef=efg, kt=kt_new, V=V, cn=cn, cs=cs)


# ----------------------------------------------------------------------------- plasticity
def _r_theta(cth, e):
    a = 4 * (1 - e * e) * cth ** 2
    return (a + (2 * e - 1) ** 2) / (2 * (1 - e * e) * cth + (2 * e - 1) * np.sqrt(np.maximum(a + 5 * e * e - 4 * e, 0.0)))


def hardening(kap, mat, Lc):
    """c of Eq. 2.56 at the equivalent plastic strain ``kap`` (<= 0): elliptic hardening from
    f_c0 to f_c at eps_cp (Eq. 2.57), then linear in w = (kap - eps_cp) L_c to zero at w_d."""
    fc, fc0 = abs(mat.fc), abs(mat.fc0)
    x = kap / mat.eps_cp
    hard = fc0 + (fc - fc0) * np.sqrt(np.clip(1.0 - (1.0 - x) ** 2, 0.0, 1.0))
    soft = fc * np.maximum(1.0 - (kap - mat.eps_cp) * Lc / mat.wd, 0.0)
    s = np.where(x <= 1.0, hard, soft)
    return (s / fc) ** 2


def mw_surface(sig, mat, rc=1.0):
    """Haigh-Westergaard pieces of the Menetrey-Willam surface: (xi, rho, r(theta), friction m),
    with the compressive strength r_c f_c of a cracked point (Eq. 2.78: sigma_c = r_c f_c; the
    strength of the surface is reduced, so its tensile cut stays outside the Rankine surface)."""
    fc = rc * abs(mat.fc); ftp = mat.ft * mat.ft_multip; e = mat.e_ecc
    I1 = sig[:, :3].sum(1)
    s = _tens(sig, False); s[:, np.arange(3), np.arange(3)] -= (I1 / 3.0)[:, None]
    J2 = 0.5 * (s * s).sum((1, 2)); rho = np.sqrt(2 * J2)
    J3 = np.linalg.det(s)
    with np.errstate(divide="ignore", invalid="ignore"):
        c3 = np.where(J2 > 1e-30, 1.5 * SQ3 * J3 / np.maximum(J2, 1e-30) ** 1.5, 1.0)
    th = np.arccos(np.clip(c3, -1.0, 1.0)) / 3.0                              # 0 tensile, pi/3 compressive meridian
    m = 3.0 * (fc * fc - ftp * ftp) / (fc * ftp) * e / (e + 1.0)
    return I1 / SQ3, rho, _r_theta(np.cos(th), e), m, s


def F_plastic(xi, rho, r, m, c, mat, rc=1.0):
    fc = rc * abs(mat.fc)
    return (1.5 * rho * rho) / (fc * fc) + m * (rho * r / (SQ6 * fc) + xi / (SQ3 * fc)) - c


def plastic(sig_t, kap0, mat, Lc, rc):
    """Algorithm 1 from the trial stress ``sig_t`` (n,6) and the committed eps^p_eq ``kap0``:
    returns dict(dep (engineering), dkap, active, sig)."""
    E, nu, lam, G, K, Ekk = _consts(mat)
    n = len(sig_t)
    rc = np.broadcast_to(np.asarray(rc, float), (n,))
    xi, rho, r, m, s = mw_surface(sig_t, mat, rc)
    f0 = F_plastic(xi, rho, r, m, hardening(kap0, mat, Lc), mat, rc)
    act = f0 > 1e-10
    dep = np.zeros((n, 6)); dkap = np.zeros(n); sig = sig_t.copy()
    if not act.any():
        return dict(dep=dep, dkap=dkap, active=act, sig=sig)
    i = np.flatnonzero(act)
    xi_, rho_, r_, s_, k0, Lc_, rc_, m_ = xi[i], rho[i], r[i], s[i], kap0[i], Lc[i], rc[i], m[i]
    with np.errstate(divide="ignore", invalid="ignore"):
        nd = np.where(rho_[:, None, None] > 1e-30, s_ / rho_[:, None, None], 0.0)       # d sqrt(2 J2)/d sigma
    smin = _eigvalsh(nd)[:, 0] + mat.beta / SQ3                                # smallest principal of m_ij
    def g(dl):
        return F_plastic(xi_ - 3 * K * mat.beta * dl, np.maximum(rho_ - 2 * G * dl, 0.0), r_, m_,
                         hardening(k0 + np.minimum(dl * smin, 0.0), mat, Lc_), mat, rc_)
    a = np.zeros(len(i)); fa = f0[i]
    b = rho_ / (2 * G); fb = g(b)
    ok = fb < 0.0                                         # bracketed; else the return reaches the hydrostatic axis
    side = np.zeros(len(i))
    for _ in range(80):                                   # Illinois (bracketed secant, Eqs. 2.64 to 2.69)
        with np.errstate(divide="ignore", invalid="ignore"):
            x = np.where(ok, b - fb * (b - a) / (fb - fa), b)
        x = np.where(np.isfinite(x), x, 0.5 * (a + b))
        fx = g(x)
        same = np.sign(fx) == np.sign(fb)
        a = np.where(ok & ~same, b, a); fa = np.where(ok & ~same, fb, fa)
        fa = np.where(ok & same & (side == -1), 0.5 * fa, fa)
        side = np.where(same, -1, 1)
        b = np.where(ok, x, b); fb = np.where(ok, fx, fb)
        if np.all(~ok | (np.abs(fx) < 1e-12) | (np.abs(b - a) < 1e-15 * (np.abs(b) + 1e-30))):
            break
    dl = np.where(ok, b, rho_ / (2 * G))
    mdir = nd.copy(); mdir[:, np.arange(3), np.arange(3)] += mat.beta / SQ3
    dep[i] = dl[:, None] * _voigt(mdir, True)
    dkap[i] = np.minimum(dl * smin, 0.0)
    sig[i] = sig_t[i] - dl[:, None] * (2 * G * _voigt(nd, False) + SQ3 * K * mat.beta * np.r_[1, 1, 1, 0, 0, 0][None, :])
    return dict(dep=dep, dkap=dkap, active=act, sig=sig)


def _crush_band(sig, Xe, L):
    """L_c: the element projected into the direction of the smallest principal stress."""
    if Xe is None:
        return np.asarray(L, float)
    _, W = _eigh(_tens(sig, False))
    d = W[:, :, 0]
    p = np.einsum("nkd,nd->nk", Xe, d)
    return p.max(1) - p.min(1)


# ----------------------------------------------------------------------------- Algorithm 2
def _combined(eps, ep0, kap0, kt0, frame0, has0, mat, Xe, L):
    """One (sub)step of Algorithm 2 for n points from their committed history."""
    E = mat.E; Ce = _compliance(mat); Dl = np.linalg.inv(Ce)
    n = len(eps)
    crush = mat.crush_kills_tension
    ft_pt = np.where(crush & (kap0 < 0.0), 0.0, mat.ft)
    kt_eff = np.maximum(kt0, (mat.ft / abs(mat.fc)) * (-kap0)[:, None])                  # Eq. 2.77
    rc = np.clip(1.0 / (0.8 + 170.0 * kt0.max(1)), mat.fc_red, 1.0) if mat.fc_red is not None else np.ones(n)
    fr = fracture(eps - ep0, mat, kt_eff, frame0, has0, ft_pt, Xe, L)                     # fracture first
    Lc = _crush_band(fr["sig"], Xe, L)
    pl = plastic(fr["sig"], kap0, mat, Lc, rc)
    dep = np.zeros((n, 6)); dkap = np.zeros(n)
    act = np.flatnonzero(pl["active"])
    n_it = np.zeros(n, int)
    if len(act):
        ef = fr["ef"][act].copy(); e_ = eps[act]; ep_ = ep0[act]; k_ = kap0[act]
        Xa = None if Xe is None else Xe[act]; La = None if L is None else np.asarray(L)[act]
        cor_prev = np.zeros_like(ef); dep_prev = np.zeros_like(ef); b_prev = np.zeros(len(act)); b = np.zeros(len(act))
        live = np.ones(len(act), bool)
        out = dict(fr=None, dep=np.zeros_like(ef), dkap=np.zeros(len(act)))
        tol = mat.tol * mat.ft / E
        res_fr = {k: None for k in ("sig", "ef", "kt", "V", "cn", "cs")}
        for it in range(mat.max_iter):
            j = np.flatnonzero(live)
            sig_t = (e_[j] - ep_[j] - ef[j] + b[j, None] * cor_prev[j]) @ Dl.T                # Step 1 (Eq. 2.73)
            pj = plastic(sig_t, k_[j], mat, Lc[act][j], rc[act][j])
            ftj = np.where(crush & ((k_[j] + pj["dkap"]) < 0.0), 0.0, ft_pt[act][j])
            fj = fracture(e_[j] - ep_[j] - pj["dep"], mat, kt_eff[act][j], frame0[act][j], has0[act][j], ftj,
                          None if Xa is None else Xa[j], None if La is None else La[j])         # Step 2
            cor = fj["ef"] - ef[j]                                                            # Step 3
            ncor = np.linalg.norm(cor, axis=1); dp = np.linalg.norm(pj["dep"] - dep_prev[j], axis=1)
            ncp = np.linalg.norm(cor_prev[j], axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                q = np.where((dp > 0) & (ncp > 0), (ncor / dp) * (dp / ncp), 0.0)               # alpha_f alpha_p (Eq. 2.74)
            q = np.nan_to_num(q)
            with np.errstate(divide="ignore", invalid="ignore"):
                bn = np.where(q <= mat.chi, 0.0, np.where(q < 1.0, 1.0 - q / mat.chi, 1.0 - mat.chi / np.maximum(q, 1e-30)))
            bj = 0.5 * (bn + b_prev[j])                                                       # Eq. 2.76
            b_prev[j] = bn; b[j] = bj
            ef[j] = fj["ef"]; cor_prev[j] = cor; dep_prev[j] = pj["dep"]
            out["dep"][j] = pj["dep"]; out["dkap"][j] = pj["dkap"]
            for k in res_fr:
                if res_fr[k] is None:
                    res_fr[k] = np.zeros((len(act),) + fj[k].shape[1:])
                res_fr[k][j] = fj[k]
            n_it[act[j]] = it + 1
            done = ncor <= tol
            live[j[done]] = False
            if not live.any():
                break
        dep[act] = out["dep"]; dkap[act] = out["dkap"]
        for k in res_fr:
            fr[k] = fr[k].copy(); fr[k][act] = res_fr[k]
    return dict(fr=fr, dep=dep, dkap=dkap, rc=rc, n_it=n_it)


def _secant(sig, fr, ep, mat):
    """D_s = (C_e + C_f + C_p)^-1 in the crack frame, rotated to the global axes."""
    n = len(sig)
    T = strain_rotation(fr["V"])
    C = np.broadcast_to(_compliance(mat), (n, 6, 6)).copy()
    C[:, np.arange(3), np.arange(3)] += fr["cn"]
    C[:, np.arange(3, 6), np.arange(3, 6)] += fr["cs"]
    w = (sig * ep).sum(1)
    pl = (np.abs(ep).max(1) > 0.0) & (w > 1e-12 * mat.ft * mat.ft / mat.E)
    if pl.any():
        epf = np.einsum("nij,nj->ni", T[pl], ep[pl])                              # plastic strain in the frame
        C[pl] += epf[:, :, None] * epf[:, None, :] / w[pl, None, None]
    Df = np.linalg.inv(C)
    return np.einsum("nki,nkl,nlj->nij", T, Df, T)


def _onset_frame(e0, de, ep, mat):
    """Principal frame of the stress where the largest principal stress first reaches f_t on the
    straight strain path e0 + t de (elastic before it), by bisection on t: the crack direction
    that ATENA's substeps approximate."""
    Dl = mat.Del(); lo = np.zeros(len(e0)); hi = np.ones(len(e0))
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        sm = _eigvalsh(_tens((e0 + mid[:, None] * de - ep) @ Dl.T, False))[:, 2]
        over = sm > mat.ft
        hi = np.where(over, mid, hi); lo = np.where(over, lo, mid)
    return _eigh(_tens((e0 + hi[:, None] * de - ep) @ Dl.T, False))[1]


def response_fp(eps, st, mat, L=None, Xe=None, want_D=True):
    """Stress, secant matrix and new history of n points at the total strain ``eps`` (n,6) from the
    committed history ``st`` (dict of new_state_fp).  ``L`` the scalar band per point, ``Xe`` (n,4,3)
    the element corners for the projected bands."""
    E = mat.E; Dl = mat.Del()
    n = len(eps)
    eps = np.nan_to_num(np.clip(eps, -0.5, 0.5))
    ep, kap, kt, frame, has = st["ep"], st["kap"], st["kt"], st["frame"], st["has"]
    sig = (eps - ep) @ Dl.T
    # elastic points: never cracked or yielded, trial inside both surfaces
    smax = _eigvalsh(_tens(sig, False))[:, 2]
    rc = np.clip(1.0 / (0.8 + 170.0 * kt.max(1)), mat.fc_red, 1.0) if mat.fc_red is not None else np.ones(n)
    xi, rho, r, m, _ = mw_surface(sig, mat, rc)
    fp0 = F_plastic(xi, rho, r, m, hardening(kap, mat, 1.0 if L is None else np.asarray(L, float)), mat, rc)
    nl_ = has | (kap < 0.0) | (np.abs(ep).max(1) > 0.0) | (smax > mat.ft) | (fp0 > 0.0)
    new = dict(eps=eps.copy(), ep=ep.copy(), kap=kap.copy(), kt=kt.copy(), frame=frame.copy(), has=has.copy())
    D = np.broadcast_to(Dl, (n, 6, 6)).copy() if want_D else None
    i = np.flatnonzero(nl_)
    info = dict(n_nonlinear=len(i), substeps=0, alg2_max=0)
    if len(i):
        e0 = st["eps"][i]; de = eps[i] - e0
        Li_all = None if L is None else np.broadcast_to(np.asarray(L, float), (n,))[i]
        Xi_all = None if Xe is None else Xe[i]
        ep_, kap_, kt_, fr_, has_ = ep[i].copy(), kap[i].copy(), kt[i].copy(), frame[i].copy(), has[i].copy()
        res = {q: np.zeros((len(i),) + sh) for q, sh in (("sig", (6,)), ("V", (3, 3)), ("cn", (3,)), ("cs", (3,)))}

        def run(j, nsub):
            """Points j (indices into i) from their committed state, in nsub[j] substeps."""
            for k in range(1, int(nsub.max()) + 1):
                jj = j[nsub >= k]
                ek = e0[jj] + de[jj] * (k / nsub[nsub >= k])[:, None]
                out = _combined(ek, ep_[jj], kap_[jj], kt_[jj], fr_[jj], has_[jj], mat,
                                None if Xi_all is None else Xi_all[jj], None if Li_all is None else Li_all[jj])
                f = out["fr"]
                ep_[jj] += out["dep"]; kap_[jj] += out["dkap"]; kt_[jj] = f["kt"]
                newly = ~has_[jj] & (f["kt"].max(1) > 0.0)
                fr_[jj[newly]] = f["V"][newly]; has_[jj] = has_[jj] | newly
                for q in res:
                    res[q][jj] = f[q]
                info["alg2_max"] = max(info["alg2_max"], int(out["n_it"].max()) if len(out["n_it"]) else 0)

        # the update depends on the path only where plasticity is involved: the fracture part is a secant law
        # of the strain in a fixed frame.  Pass 1: one evaluation of every point without plastic history, a
        # point that cracks in this increment with its frame at the exact onset (_onset_frame, in place of the
        # substep grid); pass 2: the points with plastic history or that yield in pass 1 again from the
        # committed state in substeps (SUBSTEPS_PER_FT, MAX_SUBSTEPS)
        hist_pl = (kap[i] < 0.0) | (np.abs(ep[i]).max(1) > 0.0)
        has0 = has_.copy()
        o = np.flatnonzero(~has_ & ~hist_pl & (smax[i] > mat.ft))
        if len(o):
            fr_[o] = _onset_frame(e0[o], de[o], ep_[o], mat); has_[o] = True
        j1 = np.flatnonzero(~hist_pl)
        if len(j1):
            run(j1, np.ones(len(j1), int))
        yielded = np.zeros(len(i), bool); yielded[j1] = (kap_[j1] < kap[i][j1]) | (np.abs(ep_[j1] - ep[i][j1]).max(1) > 0.0)
        if len(o):                                                              # an onset frame stays only where a crack opened
            no = o[kt_[o].max(1) <= 0.0]
            has_[no] = has0[no]; fr_[no] = frame[i][no]
        j2 = np.flatnonzero(hist_pl | yielded)
        if len(j2):
            ep_[j2], kap_[j2], kt_[j2], fr_[j2], has_[j2] = ep[i][j2], kap[i][j2], kt[i][j2], frame[i][j2], has[i][j2]
            dmax = np.abs(_eigvalsh(_tens(de[j2], True))).max(1)
            nsub = np.clip(np.ceil(dmax / (mat.ft / (mat.substeps_per_ft * E))), 1, mat.max_substeps).astype(int)
            run(j2, nsub)
            info["substeps"] = int(nsub.max())
        info["n_plastic"] = len(j2)
        sig[i] = res["sig"]
        new["ep"][i] = ep_; new["kap"][i] = kap_; new["kt"][i] = kt_; new["frame"][i] = fr_; new["has"][i] = has_
        if want_D:
            D[i] = _secant(res["sig"], dict(V=res["V"], cn=res["cn"], cs=res["cs"]), ep_, mat)
    return sig, D, new, info
