"""ATENA ``CC3DNonLinCementitious2`` fracture-plastic concrete, implemented as a
small-strain constitutive point for this solver.

The mathematics is the one transcribed in ``docs/Cementitious2_Solver_Math.pdf`` from the ATENA
2026h Theory manual (Chapter 2.2, Cervenka, Cervenka & Eligehausen 1998). The
point combines

* a **Rankine** tensile model with exponential **Hordijk** softening regularised
  by the **crack band** L_t (Bazant & Oh 1983), a rotated smeared crack, and
* a **Menetrey--Willam** compressive cap (Menetrey & Willam 1995) with the
  elliptic hardening / displacement-softening law (2.57, Van Mier).

Conventions of the solver (same as ``elements.py``): Voigt strain
``[exx, eyy, ezz, gxy, gyz, gzx]`` with **engineering** shear, stress
``[sxx, syy, szz, sxy, syz, szx]``, units N and mm so stresses are MPa.
Compressive strengths and compressive strains are **negative** (ATENA sign
convention). A crack opening ``w = e_cr * L_t`` turns the stress--opening law
into a stress--strain law for the element, which is what makes the dissipated
fracture energy G_f mesh-objective.

What is faithful and what is simplified is stated at each step and in the
notebook ``Cementitious2.ipynb``: the tensile side (Rankine + Hordijk + crack
band, rotated crack, secant unloading) is the full model and the governing
mechanism for the tension, bending and plan-load cases run here; the compressive
Menetrey--Willam surface is evaluated exactly and used as the multiaxial
strength, while the return is taken per principal direction with the uniaxial
law (2.57), i.e. without the confinement gain of a full triaxial return -- which
is immaterial at the near-zero confinement of these problems.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from . import spacing
from . import fe_kernels as fk
from . import eig3

# ------------------------------------------------------------------ parameters
@dataclass
class Cementitious2:
    """Material parameters. Either give them directly or call
    :meth:`from_cube` to generate the ATENA defaults from a cube strength."""
    E: float = 23800.0          # Young's modulus [MPa]
    nu: float = 0.2             # Poisson's ratio
    ft: float = 2.3             # tensile strength [MPa] (> 0)
    fc: float = -68.0           # compressive strength [MPa] (< 0)
    Gf: float = 5.75e-5         # specific fracture energy [MN/m] = N/mm  (0.000025*ft -> here fib/record)
    fc0: float = None           # onset of compressive non-linearity [MPa] (< 0); default 2/3 fc
    eps_cp: float = None        # plastic strain at fc (< 0); default fc/E
    wd: float = -5.0e-4 * 1000  # critical compressive displacement [mm] (-0.5 mm)
    e_ecc: float = 0.52         # Menetrey--Willam eccentricity in [0.5, 1]
    beta: float = 0.0           # dilatancy multiplier of the plastic potential
    fU: float = 0.0             # unloading factor (0 = to origin, default)
    # Hordijk constants
    c1: float = 3.0
    c2: float = 6.93
    rho: float = 2.4e-6         # density [kg/mm^3] (for self-weight)
    sF: float = 20.0            # shear factor of the crack shear stiffness (ATENA SHEAR_FACTOR)
    c_ts: float = 0.0           # tension stiffening: the traction of a crack stays at c_ts f_t or above (ATENA TENSION_STIFF, default 0, Model Code 1990 0.4)
    Gf_crack: float = None      # the fracture energy of a crack [N/mm], with a spacing ratio per point (fesolver.spacing): Gf is then the law of the tension coupons
    crush_kills_tension: bool = True   # ATENA Sec. 2.2.9: a point past the elastic limit in compression loses its tensile strength
    crush_at: str = "elastic"   # where that rule acts: "elastic" = past fc0/E (ATENA); "peak" = past the compressive peak, total strain
                                # fc/E + eps_cp, i.e. crushed. "peak" for the constants equivalent to M7, whose fc0 is 5 to 11 % of fc
                                # (outputs/material_equivalence.json): at fc0/E the rule would act at 0.14 per mille, over every compressed
                                # point long before crushing (user 17 Nov 2026: cracked and crushed concrete lose their capacity)
    band: str = "projected"     # crack band: "projected" = element size projected into the crack direction (ATENA Fig. 2-20),
                                # per frame direction; "volume" = (6 V_e)^(1/3) for every direction
    fc_red: float = 0.45        # ATENA FC_REDUCTION r_c^lim (Theory Eq. 2.78): compressive strength of a cracked point
                                # scaled by r_c = 1/(0.8 + 170 eps_1) >= r_c^lim, eps_1 the largest fracturing strain; None = off.
                                # 0.45: the limit Kollegger et al. 1988 derived for concrete reinforced with a fine mesh (ATENA Theory
                                # Sec. 2.1.8), the textile grids; cracked concrete loses capacity (user, 17 Nov 2026: "turn it all")
    form: str = "sqrt"          # secant matrix of the cracked point in its frame: "compliance" = ATENA's (Rots & Blaauwendraad,
                                # Theory after Eq. 2.48): D_s = (C_e + diag(c_i))^-1 with the crack compliance c_i = (1 - r_i)/(r_i E)
                                # on the normals only, the elastic Poisson coupling untouched; "sqrt" = orthotropic-damage form with
                                # r_i E on the diagonal and sqrt(r_i r_k) nu E coupling (the earlier version; identical in uniaxial stress)

    def __post_init__(self):
        if self.fc0 is None:
            self.fc0 = (2.0 / 3.0) * self.fc
        if self.eps_cp is None:
            self.eps_cp = self.fc / self.E
        self.wc = 5.14 * self.Gf / self.ft        # Hordijk opening at full release [mm]

    @classmethod
    def from_cube(cls, f_cu, **over):
        """ATENA / SBETA default generation from the nominal cube strength
        ``f_cu`` [MPa] (Theory 2.1.13): fc=-0.85 f_cu, ft=0.24 f_cu^(2/3),
        E=(6000-15.5 f_cu) sqrt(f_cu), Gf=2.5e-5 ft (Vos 1983)."""
        fc = -0.85 * f_cu
        ft = 0.24 * f_cu ** (2.0 / 3.0)
        E = (6000.0 - 15.5 * f_cu) * np.sqrt(f_cu)
        Gf = 2.5e-5 * ft                            # N/mm
        return cls(E=E, ft=ft, fc=fc, Gf=Gf, **over)

    # elastic 6x6 (engineering shear), same layout as elements.D_iso
    def Del(self):
        E, nu = self.E, self.nu
        c = E / ((1 + nu) * (1 - 2 * nu))
        D = np.zeros((6, 6))
        D[:3, :3] = c * nu
        D[np.arange(3), np.arange(3)] = c * (1 - nu)
        D[np.arange(3, 6), np.arange(3, 6)] = c * (1 - 2 * nu) / 2
        return D


# ------------------------------------------------------------- Hordijk softening
def hordijk(w, mat: Cementitious2, wc=None, sr=None):
    """Tensile stress ratio sigma/ft for crack opening ``w`` [mm] (Theory 2.13).
    Returns 1 at w<=0 and 0 beyond w_c (``wc`` per point if given). Vectorised.
    ``sr``: the crack spacing over that of the tension coupons per point, fesolver.spacing."""
    w = np.asarray(w, dtype=float)
    wc_ = mat.wc if wc is None else np.asarray(wc, float)
    if sr is not None:
        return np.where(w <= 0.0, 1.0, np.maximum(spacing.envelope(w, wc_, wc_ * mat.Gf_crack / mat.Gf, sr), mat.c_ts))
    x = np.clip(w / wc_, 0.0, 1.0)
    c1, c2 = mat.c1, mat.c2
    s = (1 + (c1 * x) ** 3) * np.exp(-c2 * x) - x * (1 + c1 ** 3) * np.exp(-c2)
    return np.where(w <= 0.0, 1.0, np.maximum(np.where(w >= wc_, 0.0, s), mat.c_ts))   # ATENA TENSION_STIFF: the traction stays at c_ts f_t or above (Theory Sec. 2.2.7)


def _crack_strain_for(eps_n, ehat, mat, Lt):
    """Solve the 1-D Rankine return (Theory 2.42) for a single principal
    direction in tension. Given the total principal (elastic+crack) strain
    ``eps_n`` and the stored maximum crack strain ``ehat``, return
    ``(sigma, ehat_new)`` on the softening envelope with secant unloading.

    Uniaxial split  eps_n = sigma/E + e_cr,  sigma = ft * g(e_cr * Lt),
    monotone in e_cr, solved by bisection; unloading is secant to origin with
    the frozen maximum crack strain (fU = 0)."""
    E, ft = mat.E, mat.ft
    if eps_n <= 0.0:
        return E * eps_n, ehat                      # compression handled elsewhere
    # envelope (first loading) maximum crack strain consistent with eps_n
    # f(e) = sigma/E + e - eps_n = ft*g(e*Lt)/E + e - eps_n = 0
    def resid(e):
        return ft * hordijk(e * Lt, mat) / E + e - eps_n
    lo, hi = 0.0, max(eps_n, mat.wc / Lt)
    # ensure bracket
    if resid(0.0) >= 0.0:                           # still elastic (sigma=E*eps_n below ft)
        sig = E * eps_n
        if sig <= ft:
            return sig, ehat
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if resid(mid) > 0.0:
            hi = mid
        else:
            lo = mid
    e_env = 0.5 * (lo + hi)
    if e_env <= ehat:                               # unloading / reloading below the envelope
        sig_env = ft * hordijk(ehat * Lt, mat)
        eps_env = sig_env / E + ehat
        Esec = sig_env / eps_env if eps_env > 0 else E
        return Esec * eps_n, ehat
    sig = ft * hordijk(e_env * Lt, mat)
    return sig, e_env


# ------------------------------------------------------- compressive uniaxial law
def compression_stress(eps, mat: Cementitious2, Lc):
    """Uniaxial compressive envelope sigma(eps) (both < 0), Theory 2.57:
    elliptic hardening fc0 -> fc up to eps_cp, then linear displacement
    softening over the critical displacement ``wd`` across the band ``Lc``.
    Returns the (negative) stress magnitude on the envelope."""
    fc, fc0, ecp = mat.fc, mat.fc0, mat.eps_cp
    if eps >= 0.0:
        return 0.0
    if eps >= ecp:                                  # hardening branch (|eps| < |ecp|)
        r = (ecp - eps) / ecp                       # in [0,1]
        return fc0 + (fc - fc0) * np.sqrt(max(0.0, 1.0 - r * r))
    # softening: linear in displacement w_c_comp = (eps-ecp)*Lc down to 0 at wd
    wsoft = (eps - ecp) * Lc                        # <= 0
    frac = 1.0 - wsoft / mat.wd                      # wd<0, wsoft<0 -> frac decreasing
    return fc * max(0.0, frac)


# ----------------------------------------------- Menetrey--Willam surface (check)
def menetrey_willam(sig6, mat: Cementitious2, c=1.0):
    """Value of the Menetrey--Willam failure function F^p (Theory 2.54) for a
    stress in Voigt form; F>0 means outside the surface. ``c`` in [0,1] is the
    hardening/softening scalar. Used as the multiaxial compressive strength
    check and reported in the notebook."""
    s = np.array([[sig6[0], sig6[3], sig6[5]],
                  [sig6[3], sig6[1], sig6[4]],
                  [sig6[5], sig6[4], sig6[2]]])
    I1 = np.trace(s)
    dev = s - I1 / 3.0 * np.eye(3)
    J2 = 0.5 * np.sum(dev * dev)
    J3 = np.linalg.det(dev)
    rho = np.sqrt(2.0 * J2)
    xi = I1 / np.sqrt(3.0)
    # Lode angle
    if J2 > 1e-12:
        arg = np.clip(3.0 * np.sqrt(3.0) / 2.0 * J3 / J2 ** 1.5, -1.0, 1.0)
        theta = np.arccos(arg) / 3.0
    else:
        theta = 0.0
    fc, ft, e = -mat.fc, mat.ft, mat.e_ecc          # fc as positive magnitude
    m = 3.0 * (fc ** 2 - ft ** 2) / (fc * ft) * e / (e + 1.0)
    num = 4.0 * (1 - e ** 2) * np.cos(theta) ** 2 + (2 * e - 1) ** 2
    den = 2 * (1 - e ** 2) * np.cos(theta) + (2 * e - 1) * np.sqrt(
        max(1e-12, 4 * (1 - e ** 2) * np.cos(theta) ** 2 + 5 * e ** 2 - 4 * e))
    r = num / den
    F = (np.sqrt(1.5) * rho / fc) ** 2 + m * (rho / (np.sqrt(6.0) * fc) * r + xi / (np.sqrt(3.0) * fc)) - c
    return F


# ------------------------------------------------------------ the material point
def _voigt_to_tensor(e6):
    return np.array([[e6[0], 0.5 * e6[3], 0.5 * e6[5]],
                     [0.5 * e6[3], e6[1], 0.5 * e6[4]],
                     [0.5 * e6[5], 0.5 * e6[4], e6[2]]])


def _principal_T(vecs):
    """6x6 strain(engineering)->principal rotation so that eps_pr = T @ eps6.
    ``vecs`` columns are the principal directions (orthonormal)."""
    a = vecs
    T = np.zeros((6, 6))
    # normal rows
    for i in range(3):
        l, m, n = a[0, i], a[1, i], a[2, i]
        T[i] = [l * l, m * m, n * n, l * m, m * n, n * l]
    # engineering shear rows (gamma) in principal frame are zero by construction
    # but fill the transformation for completeness (not used, stresses rebuilt directly)
    return T


def new_state():
    """Per-integration-point state: max crack strain in the three current
    principal directions and the accumulated compressive softening marker."""
    return dict(ehat=np.zeros(3), eps_c_min=0.0)


def response(eps6, state, mat: Cementitious2, Lt, Lc):
    """Rotated smeared-crack secant response.

    Returns ``(sig6, D6, state)``: the stress, a secant 6x6 material stiffness
    for the global tangent, and the updated state. The crack frame rotates with
    the principal strain directions (rotated crack), so the normal principal
    stresses follow the uniaxial tension/compression envelopes and the shear
    stiffness between two principal directions is the secant (sigma_i-sigma_j)/
    (eps_i-eps_j) (Rashid rotating crack)."""
    E, nu = mat.E, mat.nu
    et = _voigt_to_tensor(eps6)
    w, vecs = np.linalg.eigh(et)                    # ascending principal strains
    # work in the principal frame: elastic coupling through nu
    # principal elastic trial normal stresses (full 3-D Hooke in principal axes)
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    G = E / (2 * (1 + nu))
    tr = w.sum()
    sig_pr = lam * tr + 2 * G * w                   # trial principal normal stress
    ehat = state["ehat"].copy()
    sig_n = np.zeros(3)
    Esec = np.zeros(3)
    for i in range(3):
        if w[i] > 0.0:                              # tension: Rankine + Hordijk
            s, ehat[i] = _crack_strain_for(w[i], ehat[i], mat, Lt)
            # blend: keep the multiaxial elastic trial but cap the normal
            # principal stress at the softening traction
            sig_n[i] = min(sig_pr[i], s) if sig_pr[i] > 0 else s
            Esec[i] = sig_n[i] / w[i] if abs(w[i]) > 1e-14 else E
        else:                                       # compression: envelope cap
            env = compression_stress(w[i], mat, Lc)     # negative
            sig_n[i] = max(sig_pr[i], env) if sig_pr[i] < 0 else sig_pr[i]
            Esec[i] = sig_n[i] / w[i] if abs(w[i]) > 1e-14 else E
    # rebuild stress tensor in global frame from principal normal stresses
    sig_t = (vecs * sig_n) @ vecs.T
    sig6 = np.array([sig_t[0, 0], sig_t[1, 1], sig_t[2, 2],
                     sig_t[0, 1], sig_t[1, 2], sig_t[2, 0]])
    # secant orthotropic stiffness in principal frame, rotated to global
    D6 = _secant_D(Esec, sig_n, w, nu, G, vecs)
    state = dict(ehat=ehat, eps_c_min=min(state["eps_c_min"], float(w.min())))
    return sig6, D6, state


def _secant_D(Esec, sig_n, w, nu, G, vecs):
    """Assemble a secant 6x6 stiffness from per-direction secant normal moduli
    and rotating-crack secant shear moduli, rotated to the global frame."""
    # principal-frame orthotropic (diagonal normal block with Poisson coupling
    # scaled by the damaged normal moduli; simple and robust)
    Dp = np.zeros((6, 6))
    En = np.clip(Esec, 1e-6 * abs(Esec).max() if np.any(Esec) else 1.0, None)
    # normal block: scale an isotropic-like matrix by the geometric-mean damage
    for i in range(3):
        for j in range(3):
            if i == j:
                Dp[i, j] = En[i] * (1 - nu) / ((1 + nu) * (1 - 2 * nu))
            else:
                Dp[i, j] = np.sqrt(En[i] * En[j]) * nu / ((1 + nu) * (1 - 2 * nu))
    # rotating-crack secant shear moduli
    pairs = [(0, 1), (1, 2), (2, 0)]
    for k, (i, j) in enumerate(pairs):
        if abs(w[i] - w[j]) > 1e-12:
            Gs = 0.5 * (sig_n[i] - sig_n[j]) / (w[i] - w[j])
        else:
            Gs = 0.5 * (En[i] + En[j]) / (2 * (1 + nu))
        Dp[3 + k, 3 + k] = max(Gs, 1e-6 * G)
    # rotate: build the 6x6 Voigt rotation for stress, D_global = R^T Dp R? Use
    # transformation of the engineering-strain operator via Bond-style matrices.
    Tsig = _voigt_rotation(vecs)                    # sigma_pr = Tsig @ sigma_glob
    # strain transf (engineering): eps_pr = Teps @ eps_glob, Teps = Tsig^{-T}
    Teps = np.linalg.inv(Tsig).T
    return Teps.T @ Dp @ Teps


def _voigt_rotation(a):
    """6x6 matrix mapping a global stress (Voigt) to the principal frame whose
    axes are the columns of ``a``: sigma_pr = Tsig @ sigma_glob."""
    l = a[:, 0]; m = a[:, 1]; n = a[:, 2]
    L = np.array([
        [l[0]**2, l[1]**2, l[2]**2, 2*l[0]*l[1], 2*l[1]*l[2], 2*l[2]*l[0]],
        [m[0]**2, m[1]**2, m[2]**2, 2*m[0]*m[1], 2*m[1]*m[2], 2*m[2]*m[0]],
        [n[0]**2, n[1]**2, n[2]**2, 2*n[0]*n[1], 2*n[1]*n[2], 2*n[2]*n[0]],
        [l[0]*m[0], l[1]*m[1], l[2]*m[2], l[0]*m[1]+l[1]*m[0], l[1]*m[2]+l[2]*m[1], l[2]*m[0]+l[0]*m[2]],
        [m[0]*n[0], m[1]*n[1], m[2]*n[2], m[0]*n[1]+m[1]*n[0], m[1]*n[2]+m[2]*n[1], m[2]*n[0]+m[0]*n[2]],
        [n[0]*l[0], n[1]*l[1], n[2]*l[2], n[0]*l[1]+n[1]*l[0], n[1]*l[2]+n[2]*l[1], n[2]*l[0]+n[0]*l[2]],
    ])
    return L


# ------------------------------------------------------- single-point driver
def drive_uniaxial(mat: Cementitious2, eps_axial, Lt, Lc, lateral_free=True):
    """Strain-controlled uniaxial driver (ATENA 'Material Driver' analogue).

    Prescribe the axial strain path ``eps_axial`` (array). If ``lateral_free``
    the two lateral normal stresses are driven to zero at each step by a local
    Newton on the lateral strains (true uniaxial stress); otherwise lateral
    strains are held at zero (confined). Returns ``(sigma_axial, eps_axial,
    crack_opening)``."""
    state = new_state()
    out_s, out_w = [], []
    e_lat = np.zeros(2)
    for ea in eps_axial:
        if lateral_free:
            for _ in range(30):
                eps6 = np.array([ea, e_lat[0], e_lat[1], 0, 0, 0])
                sig6, D6, st = response(eps6, state, mat, Lt, Lc)
                r = np.array([sig6[1], sig6[2]])
                if np.linalg.norm(r) < 1e-8 * (abs(sig6[0]) + mat.ft):
                    break
                Jl = D6[np.ix_([1, 2], [1, 2])]
                e_lat -= np.linalg.solve(Jl + 1e-9 * np.eye(2), r)
        else:
            eps6 = np.array([ea, 0, 0, 0, 0, 0])
            sig6, D6, st = response(eps6, state, mat, Lt, Lc)
        state = st
        out_s.append(sig6[0])
        out_w.append(max(state["ehat"][2] if ea > 0 else 0.0, 0.0) * Lt)
    return np.array(out_s), np.asarray(eps_axial), np.array(out_w)


# =====================================================================
# Vectorised, stateless total-strain secant response (valid for the
# monotonic, proportional loading of the tension/bending/push cases run
# in Cementitious2.ipynb). Operates on a stack of integration points at
# once via batched eigendecomposition, which is what makes the FE loop
# fast. Rotated smeared crack: the principal normal stresses follow the
# uniaxial tension (Rankine+Hordijk) / compression (elliptic+softening)
# envelopes, the shear stiffness between principal directions is the
# rotating-crack secant.
# =====================================================================
#: floor of the isotropic secant scale used for the global tangent (a fully cracked
#: point keeps this fraction of the elastic stiffness in the operator, never in the stress)
SECANT_FLOOR = 1e-3   # floor of the secant ratios, in the stress AND the matrix (consistent). The value is a compromise
                      # between physics and the secant iteration: at 1e-2 a crack open 1 mm over a 20 mm band carried
                      # 12 MPa (six f_t) and held the module's hinge at 10 kN; at 1e-4 (1.2 MPa at a 5 mm opening) the
                      # secant Newton lost convergence from 7 mm on, with or without a line search on the norm, with
                      # 30 iterations, with a finite-difference tangent or a hybrid (harness_module.py); at 1e-3 a 1 mm
                      # opening carries 1.2 MPa and the steps to 10 mm stay within 6 to 19 %


def tensile_strength(eps_n, mat: Cementitious2, Lt):
    """Current Rankine tensile strength limit for a principal direction at
    total strain ``eps_n`` (>0): ``ft`` while uncracked (E*eps_n <= ft), then
    the Hordijk softening traction ft*g(e_cr*Lt), with the crack strain e_cr
    from the uniaxial split eps_n = sigma/E + e_cr (bisection)."""
    E, ft = mat.E, mat.ft
    eps_n = np.asarray(eps_n, float)
    Lt = np.broadcast_to(np.asarray(Lt, float), eps_n.shape)
    cracked = E * eps_n > ft
    lo = np.zeros_like(eps_n)
    hi = np.maximum(eps_n, mat.wc / np.maximum(Lt, 1e-30))
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        g = ft * hordijk(mid * Lt, mat) / E + mid - eps_n       # residual of split
        pos = g > 0.0
        hi = np.where(pos, mid, hi)
        lo = np.where(pos, lo, mid)
    e_cr = 0.5 * (lo + hi)
    return np.where(cracked, ft * hordijk(e_cr * Lt, mat), ft)


def crack_strain(eps_n, mat: Cementitious2, Lt, ft=None, sr=None):
    """Crack strain e_cr of the uniaxial split eps_n = sigma/E + e_cr on the
    Hordijk envelope (0 while E*eps_n <= ft).  ``ft`` per point if given (the
    Weibull-scattered strength of the elements); w_c = 5.14 G_f / ft follows.
    Vectorised bisection."""
    E = mat.E
    eps_n = np.asarray(eps_n, float)
    ft = np.broadcast_to(mat.ft if ft is None else np.asarray(ft, float), eps_n.shape)
    Lt = np.broadcast_to(np.asarray(Lt, float), eps_n.shape)
    if fk.FAST and eps_n.ndim == 1:                     # the same bisection, compiled (fesolver/fe_kernels.py)
        spaced = sr is not None
        srv = np.ascontiguousarray(np.broadcast_to(np.asarray(sr if spaced else 1.0, float), eps_n.shape))
        return fk.crack_strain(np.ascontiguousarray(eps_n), np.ascontiguousarray(ft, dtype=float), np.ascontiguousarray(Lt), float(E), float(mat.Gf),
                               float(mat.Gf_crack if spaced else mat.Gf), float(mat.c1), float(mat.c2), float(mat.c_ts), srv, spaced)
    wc = 5.14 * mat.Gf / ft
    cracked = E * eps_n > ft
    lo = np.zeros_like(eps_n)
    hi = np.maximum(eps_n, wc / np.maximum(Lt, 1e-30))
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        g = ft * hordijk(mid * Lt, mat, wc, sr) / E + mid - eps_n
        pos = g > 0.0
        hi = np.where(pos, mid, hi)
        lo = np.where(pos, lo, mid)
    return np.where(cracked, 0.5 * (lo + hi), 0.0)


def response_batch(eps6, mat: Cementitious2, Lt, Lc, kt=None, kc=None, freeze=False):
    """(n,6) strains -> (sig6 (n,6), D6 (n,6,6)) [, kt_new, kc_new].

    Secant response of the rotated smeared crack: the principal normal stresses
    are the elastic trial capped by the Rankine tensile strength (tension) and
    the compressive envelope (compression); the global tangent is the isotropic
    elastic matrix scaled by the worst principal ratio (SPD, exact when elastic).

    With the history ``kt`` (n,) -- the largest crack strain a point has reached
    -- and ``kc`` (n,) -- its most compressive principal strain -- the damage
    only grows: the tensile strength is ft*g(max(kt, e_cr now) Lt) in every
    tensile direction (unloading at the elastic stiffness up to it), the
    compressive cap is the secant of the envelope at min(kc, eps now).  The
    updated history is returned and is to be committed by the caller when a
    step has converged (within the iterations it is a trial)."""
    eps6 = np.atleast_2d(np.asarray(eps6, float))
    eps6 = np.nan_to_num(np.clip(eps6, -0.5, 0.5), nan=0.0)      # sanitise against runaway steps
    n = len(eps6)
    Lt = np.broadcast_to(np.asarray(Lt, float), (n,))
    Lc = np.broadcast_to(np.asarray(Lc, float), (n,))
    et = np.zeros((n, 3, 3))
    et[:, 0, 0] = eps6[:, 0]; et[:, 1, 1] = eps6[:, 1]; et[:, 2, 2] = eps6[:, 2]
    et[:, 0, 1] = et[:, 1, 0] = 0.5 * eps6[:, 3]
    et[:, 1, 2] = et[:, 2, 1] = 0.5 * eps6[:, 4]
    et[:, 0, 2] = et[:, 2, 0] = 0.5 * eps6[:, 5]
    w, V = np.linalg.eigh(et) if not eig3.CLOSED else eig3.eigh(et)   # (n,3) ascending, (n,3,3); FE_EIG=closed: fesolver/eig3.py
    E, nu = mat.E, mat.nu
    lam = E * nu / ((1 + nu) * (1 - 2 * nu)); G = E / (2 * (1 + nu))
    tr = w.sum(1, keepdims=True)
    sig_tr = lam * tr + 2 * G * w                    # elastic principal normal stress
    sig_n = sig_tr.copy()
    Lt3 = np.repeat(Lt, 3).reshape(n, 3)
    Lc3 = np.repeat(Lc, 3).reshape(n, 3)
    tmask = w > 0
    cmask = w < 0
    if kt is None:                                   # stateless (monotonic proportional paths)
        if tmask.any():
            lim = tensile_strength(w[tmask], mat, Lt3[tmask])
            sig_n[tmask] = np.minimum(sig_tr[tmask], lim)
        if cmask.any():
            env = _compression_envelope(w[cmask], mat, Lc3[cmask])
            sig_n[cmask] = np.maximum(sig_tr[cmask], env)
        kt_new = kc_new = None
    else:
        # IMPLEX damage form: the history (frozen within a step, trial at the commit)
        # gives per-point secant moduli, and the stress is LINEAR in the principal
        # strains with the orthotropic secant -- stress and tangent exactly consistent,
        # so a frozen step is (almost) a linear problem.  Tension: secant to the origin
        # of the Hordijk envelope at the largest crack strain (ATENA unloading f_U = 0);
        # compression: secant of the envelope at the most compressive strain.
        kt = np.asarray(kt, float); kc = np.asarray(kc, float)
        if freeze:
            kt_new, kc_new = kt, kc
        else:
            kt_new = np.maximum(kt, crack_strain(np.maximum(w[:, 2], 0.0), mat, Lt))
            kc_new = np.minimum(kc, w[:, 0])
        lim = mat.ft * hordijk(kt_new * Lt, mat)
        eps_env = lim / E + kt_new
        with np.errstate(divide="ignore", invalid="ignore"):
            rt = np.where(kt_new > 0.0, lim / (E * eps_env), 1.0)                       # tensile secant ratio
            rc = np.where(kc_new < 0.0, _compression_envelope(kc_new, mat, Lc) / (E * kc_new), 1.0)   # compressive
        ratio = np.where(w > 0.0, rt[:, None], np.where(w < 0.0, rc[:, None], 1.0))
        ratio = np.clip(np.nan_to_num(ratio, nan=1.0), SECANT_FLOOR, 1.0)               # (n,3) consistent floor
        f = 1.0 / ((1 + nu) * (1 - 2 * nu))
        Sn = np.sqrt(ratio[:, :, None] * ratio[:, None, :]) * (E * nu * f)               # coupling sqrt(r_i r_k) lambda
        Sn[:, np.arange(3), np.arange(3)] = ratio * (E * (1 - nu) * f)                   # r_i (lambda + 2G)
        sig_n = np.einsum("nik,nk->ni", Sn, w)
        sig_t = np.einsum("nik,nk,njk->nij", V, sig_n, V)
        sig6 = np.stack([sig_t[:, 0, 0], sig_t[:, 1, 1], sig_t[:, 2, 2],
                         sig_t[:, 0, 1], sig_t[:, 1, 2], sig_t[:, 0, 2]], 1)
        D6 = orthotropic_tangent(ratio, sig_n, w, E, nu, V)
        return sig6, D6, kt_new, kc_new
    sig_t = np.einsum("nik,nk,njk->nij", V, sig_n, V)
    sig6 = np.stack([sig_t[:, 0, 0], sig_t[:, 1, 1], sig_t[:, 2, 2],
                     sig_t[:, 0, 1], sig_t[:, 1, 2], sig_t[:, 0, 2]], 1)
    # orthotropic secant tangent in the principal frame, rotated to global axes:
    # per-direction secant normal moduli (the cap ratio times E), Poisson coupling
    # scaled by the geometric mean of the two, rotating-crack secant shear moduli
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(np.abs(sig_tr) > 1e-9, sig_n / sig_tr, 1.0)
    ratio = np.clip(ratio, SECANT_FLOOR, 1.0)                        # (n,3)
    D6 = orthotropic_tangent(ratio, sig_n, w, E, nu, V)
    if kt is None:
        return sig6, D6
    return sig6, D6, kt_new, kc_new


def strain_rotation(V):
    """(n,6,6) engineering-strain transformation to the principal frame whose axes
    are the columns of ``V``: eps_pr = T eps_glob (Voigt xx,yy,zz,xy,yz,zx)."""
    a = np.transpose(V, (0, 2, 1))                      # a[:,k,:] = principal axis k in global coords
    n = len(a); T = np.zeros((n, 6, 6))
    for k in range(3):
        ak = a[:, k, :]
        T[:, k, 0] = ak[:, 0] ** 2; T[:, k, 1] = ak[:, 1] ** 2; T[:, k, 2] = ak[:, 2] ** 2
        T[:, k, 3] = ak[:, 0] * ak[:, 1]; T[:, k, 4] = ak[:, 1] * ak[:, 2]; T[:, k, 5] = ak[:, 2] * ak[:, 0]
    for r, (k, l) in enumerate(((0, 1), (1, 2), (2, 0))):
        ak, al = a[:, k, :], a[:, l, :]
        T[:, 3 + r, 0] = 2 * ak[:, 0] * al[:, 0]; T[:, 3 + r, 1] = 2 * ak[:, 1] * al[:, 1]; T[:, 3 + r, 2] = 2 * ak[:, 2] * al[:, 2]
        T[:, 3 + r, 3] = ak[:, 0] * al[:, 1] + ak[:, 1] * al[:, 0]
        T[:, 3 + r, 4] = ak[:, 1] * al[:, 2] + ak[:, 2] * al[:, 1]
        T[:, 3 + r, 5] = ak[:, 2] * al[:, 0] + ak[:, 0] * al[:, 2]
    return T


def orthotropic_tangent(ratio, sig_n, w, E, nu, V):
    """(n,6,6) secant tangent: in the principal frame the normal moduli are
    ratio_i E, the Poisson coupling sqrt(ratio_i ratio_j) nu, the shear moduli
    the rotating-crack secant (sigma_i - sigma_j) / (2 (eps_i - eps_j)) floored
    by the smaller ratio times G; rotated with the strain transformation,
    D_glob = T^T D_pr T (the strain energy is invariant).  Equals the isotropic
    elastic matrix when all ratios are one."""
    n = len(ratio); f = 1.0 / ((1 + nu) * (1 - 2 * nu)); G = E / (2 * (1 + nu))
    Dp = np.zeros((n, 6, 6))
    for i in range(3):
        for j in range(3):
            Dp[:, i, j] = (ratio[:, i] * E * (1 - nu) * f) if i == j else (np.sqrt(ratio[:, i] * ratio[:, j]) * E * nu * f)
    for r, (i, j) in enumerate(((0, 1), (1, 2), (2, 0))):
        dw = w[:, i] - w[:, j]
        gmin = np.minimum(ratio[:, i], ratio[:, j]) * G
        with np.errstate(divide="ignore", invalid="ignore"):
            gs = np.where(np.abs(dw) > 1e-12, 0.5 * (sig_n[:, i] - sig_n[:, j]) / dw, gmin)
        Dp[:, 3 + r, 3 + r] = np.clip(gs, gmin, G)
    T = strain_rotation(V)
    return np.einsum("nki,nkl,nlj->nij", T, Dp, T)


def _compression_envelope(eps_n, mat, Lc, rc=1.0):
    """Uniaxial compressive envelope of ATENA Eq. 2.57 at the total compressive strain ``eps_n``
    (negative) with the band ``Lc``; ``rc`` the strength reduction of a cracked point (Eq. 2.78),
    scaling fc and fc0.  Elastic to fc0; elliptic hardening written in the PLASTIC strain
    p = eps - sigma/E up to the plastic strain eps_cp at fc (total strain fc/E + eps_cp), which is
    a quadratic in sigma; linear softening in the plastic displacement w = (p - eps_cp) Lc to zero
    at w = wd (Fig. 2-21)."""
    fc, fc0, ecp, E, wd = mat.fc * rc, mat.fc0 * rc, mat.eps_cp, mat.E, mat.wd
    eps_n = np.asarray(eps_n, float); Lc = np.broadcast_to(np.asarray(Lc, float), eps_n.shape)
    fc = np.broadcast_to(np.asarray(fc, float), eps_n.shape); fc0 = np.broadcast_to(np.asarray(fc0, float), eps_n.shape)
    e_el = fc0 / E                                 # elastic limit (total strain)
    e_pk = fc / E + ecp                            # total strain at the peak
    out = np.where(eps_n < 0.0, E * eps_n, 0.0)    # elastic branch
    # hardening: ((s - fc0)/(fc - fc0))^2 + ((ecp - eps + s/E)/ecp)^2 = 1  ->  a s^2 + b s + d = 0
    with np.errstate(divide="ignore", invalid="ignore"):
        A = 1.0 / (fc - fc0) ** 2; c = ecp - eps_n
        a = A + 1.0 / (E * ecp) ** 2
        b = -2.0 * A * fc0 + 2.0 * c / (E * ecp * ecp)
        d = A * fc0 * fc0 + (c / ecp) ** 2 - 1.0
        disc = np.sqrt(np.clip(b * b - 4.0 * a * d, 0.0, None))
        s_h = (-b - disc) / (2.0 * a)              # the more compressive root, between fc0 and fc
        s_h = np.clip(s_h, fc, fc0)
        # softening: s = fc (1 - (p - ecp) Lc / wd), p = eps - s/E
        s_s = fc * (1.0 - (Lc / wd) * (eps_n - ecp)) / (1.0 - fc * Lc / (E * wd))
        s_s = np.minimum(s_s, 0.0)
    out = np.where((eps_n < e_el) & (eps_n >= e_pk), s_h, out)
    out = np.where(eps_n < e_pk, s_s, out)
    return out


def uniaxial_response(mat: Cementitious2, eps_axial, Lt, Lc):
    """Single integration-point uniaxial-STRESS driver (the ATENA Material
    Driver analogue): for each prescribed axial strain, the two lateral normal
    stresses are driven to zero by a damped local Newton on the lateral strains.
    Returns (sigma_axial, crack_opening_mm). Robust for monotonic paths."""
    eps_axial = np.asarray(eps_axial, float)
    sig = np.zeros_like(eps_axial); wopen = np.zeros_like(eps_axial)
    elat = np.zeros(2)
    for i, ea in enumerate(eps_axial):
        for _ in range(60):
            e = np.array([[ea, elat[0], elat[1], 0, 0, 0]])
            s, D = response_batch(e, mat, Lt, Lc)
            res = np.array([s[0, 1], s[0, 2]])
            if np.linalg.norm(res) < 1e-7 * (abs(s[0, 0]) + mat.ft):
                break
            J = D[0][np.ix_([1, 2], [1, 2])] + 1e-6 * mat.E * np.eye(2)
            elat -= 0.7 * np.linalg.solve(J, res)          # damped
        sig[i] = s[0, 0]
        if ea > 0:                                         # crack opening from the tensile crack strain
            ecr = max(0.0, ea - s[0, 0] / mat.E)
            wopen[i] = ecr * Lt
    return sig, wopen


def response_crack(eps6, mat: Cementitious2, Lt, Lc, frame, has, kt, kc, freeze=False, ft=None, Xe=None, consistent=False, sr=None):
    """Fixed smeared crack with one strength per crack direction (ATENA FIXED 1).

    ``frame`` (n,3,3) the crack frame of each point (columns = crack normals),
    valid where ``has`` (n,) is True; elsewhere the current principal strain
    frame is used (rotating until the first crack).  ``kt``, ``kc`` (n,3) the
    largest crack strain and the most compressive strain of each frame direction.
    Returns (sig6, D6, kt_new, kc_new, frame_new, has_new).  With ``freeze`` the
    histories are kept (IMPLEX within a step); otherwise they are updated and a
    point whose largest direction cracks gets its frame fixed (the commit).

    In the frame the normal stresses are the orthotropic secant of the
    per-direction ratios (sqrt coupling), the shear stresses are G_ij gamma_ij
    with the crack shear stiffness in series with G, G_ij = (1/G + 1/(s_F min
    E^cr))^-1, E^cr_i = traction / crack strain of a cracked direction (ATENA
    Eqs. 2.46, 2.47, 2.49).  Stress and tangent are exactly consistent and
    linear in the strain of a frozen step.

    ``consistent``: the matrix returned is the consistent tangent of the implicit update (history at the
    current strain) instead of the secant: in the frame D_t = D_s + sum_k (dD_s/dr_k) eps dr_k/deps_k, with
    dr_k/deps_k from the slope of the tension envelope (Hordijk in the crack strain, the uniaxial split
    eps = sigma/E + e_cr) or of the compression envelope where the direction loads, zero where it unloads or
    where the ratio sits on its floor or at 1; the capped crack shear has a zero tangent (floored). The
    shear-normal coupling through the crack stiffness E^cr is left out. Non-symmetric."""
    eps6 = np.atleast_2d(np.asarray(eps6, float))
    eps6 = np.nan_to_num(np.clip(eps6, -0.5, 0.5), nan=0.0)
    n = len(eps6)
    Lt = np.broadcast_to(np.asarray(Lt, float), (n,)); Lc = np.broadcast_to(np.asarray(Lc, float), (n,))
    et = np.zeros((n, 3, 3))
    et[:, 0, 0] = eps6[:, 0]; et[:, 1, 1] = eps6[:, 1]; et[:, 2, 2] = eps6[:, 2]
    et[:, 0, 1] = et[:, 1, 0] = 0.5 * eps6[:, 3]
    et[:, 1, 2] = et[:, 2, 1] = 0.5 * eps6[:, 4]
    et[:, 0, 2] = et[:, 2, 0] = 0.5 * eps6[:, 5]
    has = np.asarray(has, bool)
    if fk.FAST and has.any():                       # the principal frame only where no crack has fixed one (it is not used elsewhere), fesolver/fe_kernels.py
        Vcur = np.array(frame, float, copy=True)
        if not has.all():
            Vcur[~has] = np.linalg.eigh(et[~has])[1] if not eig3.CLOSED else eig3.eigh(et[~has])[1]      # FE_EIG=closed: fesolver/eig3.py
    else:
        _, Vcur = np.linalg.eigh(et) if not eig3.CLOSED else eig3.eigh(et)
    V = np.where(has[:, None, None], frame, Vcur)
    # ATENA's crack band (Theory Sec. 2.1.3, Fig. 2-20): the size of the element projected into the crack
    # direction, per frame direction, when the element's nodes ``Xe`` (n,k,3) are given; else the scalar band
    if Xe is not None:
        proj = np.asarray(Xe, float) @ V if fk.FAST else np.einsum("nkd,ndi->nki", np.asarray(Xe, float), V)      # (n,k,3) node coordinates along the frame axes
        Lt3_proj = proj.max(axis=1) - proj.min(axis=1)                   # (n,3) extent along each frame direction
    Ef = np.transpose(V, (0, 2, 1)) @ et @ V if fk.FAST else np.einsum("nki,nkl,nlj->nij", V, et, V)   # strain tensor in the frame
    en = np.stack([Ef[:, 0, 0], Ef[:, 1, 1], Ef[:, 2, 2]], 1)         # normal strains
    gs = 2.0 * np.stack([Ef[:, 0, 1], Ef[:, 1, 2], Ef[:, 2, 0]], 1)   # engineering shears (12, 23, 31)
    E, nu = mat.E, mat.nu
    ft1 = np.broadcast_to(mat.ft if ft is None else np.asarray(ft, float), (n,))   # per-point tensile strength
    ft3 = np.repeat(ft1, 3).reshape(n, 3); wc3 = 5.14 * mat.Gf / ft3
    sr3 = None if sr is None else np.repeat(np.broadcast_to(np.asarray(sr, float), (n,)), 3)     # the spacing ratio of the point in its three directions
    lam = E * nu / ((1 + nu) * (1 - 2 * nu)); G = E / (2 * (1 + nu))
    kt = np.asarray(kt, float); kc = np.asarray(kc, float)
    ecr = None
    if freeze:
        kt_new, kc_new = kt, kc
    else:
        Lt3 = Lt3_proj if Xe is not None else np.repeat(Lt, 3).reshape(n, 3)
        ecr = crack_strain(np.maximum(en, 0.0).ravel(), mat, Lt3.ravel(), ft=ft3.ravel(), sr=sr3).reshape(n, 3)
        kt_new = np.maximum(kt, ecr)
        kc_new = np.minimum(kc, en)
    Lt3 = Lt3_proj if Xe is not None else np.repeat(Lt, 3).reshape(n, 3)
    Lc3 = Lt3 if Xe is not None else np.repeat(Lc, 3).reshape(n, 3)
    # ATENA (Theory Sec. 2.2.9): once the plasticity criterion has been violated, i.e. the most compressive
    # strain of the point is past the elastic limit fc0/E, the tensile strength of all its directions is zero
    e_crush = mat.fc0 / E if mat.crush_at == "elastic" else mat.fc / E + mat.eps_cp      # (negative) the strain the rule acts at
    yielded = (kc_new.min(axis=1) < e_crush) if mat.crush_kills_tension else np.zeros(n, bool)
    if np.any(yielded):
        ft3 = np.where(yielded[:, None], 0.0, ft3)
        kt_new = np.where(yielded[:, None], np.maximum(kt_new, 1e-12), kt_new)
    lim = ft3 * hordijk((kt_new * Lt3).ravel(), mat, wc3.ravel(), sr3).reshape(n, 3)   # traction after the worst crack, per direction
    eps_env = lim / E + kt_new
    with np.errstate(divide="ignore", invalid="ignore"):
        rt = np.where(kt_new > 0.0, lim / (E * eps_env), 1.0)
        if mat.fc_red is not None:                                           # ATENA FC_REDUCTION, Eq. 2.78
            rfac = np.clip(1.0 / (0.8 + 170.0 * kt_new.max(axis=1)), mat.fc_red, 1.0)
            rfac3 = np.repeat(rfac, 3)
        else:
            rfac3 = 1.0
        rc = np.where(kc_new < 0.0, _compression_envelope(kc_new.ravel(), mat, Lc3.ravel(), rfac3).reshape(n, 3) / (E * kc_new), 1.0)
        Ecr = np.where(kt_new > 0.0, lim / kt_new, np.inf)                 # crack stiffness traction / crack strain
    ratio_raw = np.nan_to_num(np.where(en > 0.0, rt, np.where(en < 0.0, rc, 1.0)), nan=1.0)
    ratio = np.clip(ratio_raw, SECANT_FLOOR, 1.0)   # consistent floor, see SECANT_FLOOR
    dr = None
    if consistent and not freeze:
        # d ratio_k / d eps_k on the loading branches (the history follows the strain), zero elsewhere
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            x = np.clip(kt_new * Lt3 / wc3, 0.0, 1.0)
            c1_, c2_ = mat.c1, mat.c2
            dh = np.where(x < 1.0, 3 * c1_ ** 3 * x ** 2 * np.exp(-c2_ * x) - c2_ * (1 + (c1_ * x) ** 3) * np.exp(-c2_ * x)
                          - (1 + c1_ ** 3) * np.exp(-c2_), 0.0)
            H = ft3 * dh * Lt3 / wc3                                       # d sigma / d e_cr on the tension envelope
            if sr3 is not None:                                            # the envelope of the spacing ratio, central difference
                w_, dw_ = (kt_new * Lt3).ravel(), 1e-5
                H = ((ft3.ravel() * (hordijk(w_ + dw_, mat, wc3.ravel(), sr3) - hordijk(np.maximum(w_ - dw_, 1e-12), mat, wc3.ravel(), sr3)) / (w_ + dw_ - np.maximum(w_ - dw_, 1e-12))).reshape(n, 3)) * Lt3
            dsig_t = E * H / np.maximum(H + E, 1e-6 * E)                    # d sigma / d eps (eps = sigma/E + e_cr)
            load_t = (en > 0.0) & (ecr > kt) & (kt_new > 0.0)
            dr_t = (dsig_t - E * ratio_raw) / (E * en)                     # r = sigma/(E eps): dr = (sigma' - E r)/(E eps)
            dlt = 1e-7                                                     # slope of the compression envelope, central difference
            sc_p = _compression_envelope((en + dlt).ravel(), mat, Lc3.ravel(), rfac3).reshape(n, 3)
            sc_m = _compression_envelope((en - dlt).ravel(), mat, Lc3.ravel(), rfac3).reshape(n, 3)
            dsig_c = (sc_p - sc_m) / (2 * dlt)
            load_c = (en < 0.0) & (en <= kc)
            dr_c = (dsig_c - E * ratio_raw) / (E * en)
            dr = np.where(load_t, dr_t, np.where(load_c, dr_c, 0.0))
            dr = np.where((ratio_raw > SECANT_FLOOR) & (ratio_raw < 1.0), np.nan_to_num(dr, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    ratio_k = ratio
    f = 1.0 / ((1 + nu) * (1 - 2 * nu))
    if getattr(mat, "form", "sqrt") == "compliance":
        # ATENA's secant in the frame: elastic compliance plus the crack (or crush) compliance on the normals
        Ce = np.full((3, 3), -nu / E); Ce[np.arange(3), np.arange(3)] = 1.0 / E
        Cs = np.broadcast_to(Ce, (n, 3, 3)).copy()
        Cs[:, np.arange(3), np.arange(3)] += (1.0 - ratio) / (ratio * E)
        Sn = np.linalg.inv(Cs)
        Snk = Sn
    else:
        Sn = np.sqrt(ratio[:, :, None] * ratio[:, None, :]) * (E * nu * f)
        Sn[:, np.arange(3), np.arange(3)] = ratio * (E * (1 - nu) * f)
        Snk = np.sqrt(ratio_k[:, :, None] * ratio_k[:, None, :]) * (E * nu * f)
        Snk[:, np.arange(3), np.arange(3)] = ratio_k * (E * (1 - nu) * f)
    sn = (Sn @ en[:, :, None])[:, :, 0] if fk.FAST else np.einsum("nik,nk->ni", Sn, en)
    # shear moduli of the three pairs
    Gp = np.empty((n, 3))
    for r_, (i, j) in enumerate(((0, 1), (1, 2), (2, 0))):
        Gcr = mat.sF * np.minimum(Ecr[:, i], Ecr[:, j])
        with np.errstate(divide="ignore", invalid="ignore"):
            series = np.where(np.isfinite(Gcr), 1.0 / (1.0 / G + 1.0 / np.maximum(Gcr, 1e-12)), G)
            # rotating points (no frame): the rotating-crack secant for the tangent
            de = en[:, i] - en[:, j]
            rot = np.where(np.abs(de) > 1e-12, 0.5 * (sn[:, i] - sn[:, j]) / de, np.minimum(ratio[:, i], ratio[:, j]) * G)
        g_ = np.where(has, series, rot)
        Gp[:, r_] = np.clip(np.nan_to_num(g_, nan=G), SECANT_FLOOR * G, G)
    # ATENA's default without aggregate interlock (Theory after Eq. 2.48): the shear stress on a crack surface
    # cannot exceed the tensile strength; applied as a secant cap on the cracked pairs (stress and matrix alike)
    cracked_pair = np.stack([(kt_new[:, i] > 0) | (kt_new[:, j] > 0) for i, j in ((0, 1), (1, 2), (2, 0))], 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        cap = np.where(cracked_pair & (np.abs(gs) > 1e-15), ft3 / np.abs(gs), np.inf)
    capped = cap < Gp
    Gp = np.minimum(Gp, cap)
    Gpk = Gp
    ss = Gp * gs                                                        # shear stresses in the frame
    sigf = np.concatenate([sn, ss], 1)                                  # frame Voigt (11,22,33,12,23,31)
    Dp = np.zeros((n, 6, 6)); Dp[:, :3, :3] = Snk
    Dp[:, 3, 3] = Gpk[:, 0]; Dp[:, 4, 4] = Gpk[:, 1]; Dp[:, 5, 5] = Gpk[:, 2]
    if dr is not None:
        # consistent tangent in the frame: d sn_i/d e_k = Sn_ik + (dSn/dr_k e)_i dr_k
        if getattr(mat, "form", "sqrt") == "compliance":
            corr = Sn * (sn / (ratio ** 2 * E))[:, None, :] * dr[:, None, :]
        else:
            A_, B_ = E * nu * f, E * (1 - nu) * f
            sq = np.sqrt(ratio)
            O = 0.5 * A_ * (sq[:, :, None] / sq[:, None, :]) * en[:, None, :]          # o_ik = A/2 sqrt(r_i/r_k) e_k
            O[:, np.arange(3), np.arange(3)] = 0.0
            q = B_ * en + 0.5 * A_ * ((sq[:, None, :] / sq[:, :, None]) * en[:, None, :]).sum(2) - 0.5 * A_ * en   # B e_i + A/2 sum_{j!=i} sqrt(r_j/r_i) e_j
            corr = O.copy(); corr[:, np.arange(3), np.arange(3)] = q
            corr = corr * dr[:, None, :]
        Dp[:, :3, :3] = Sn + corr
        Gt = np.where(capped, SECANT_FLOOR * G, Gpk)                      # the capped shear stress does not grow
        Dp[:, 3, 3] = Gt[:, 0]; Dp[:, 4, 4] = Gt[:, 1]; Dp[:, 5, 5] = Gt[:, 2]
    T = strain_rotation(V)
    if fk.FAST:                                                         # batched matrix products (fesolver/fe_kernels.py)
        Tt = np.transpose(T, (0, 2, 1)); sig6 = (Tt @ sigf[:, :, None])[:, :, 0]; D6 = Tt @ Dp @ T
    else:
        sig6 = np.einsum("nki,nk->ni", T, sigf)                         # sigma_glob = T^T sigma_frame
        D6 = np.einsum("nki,nkl,nlj->nij", T, Dp, T)
    if freeze:
        return sig6, D6, kt_new, kc_new, frame, has
    newly = (~has) & (kt_new[:, 2] > 0.0)                               # first crack: fix the frame
    frame_new = np.where(newly[:, None, None], Vcur, np.where(has[:, None, None], frame, Vcur))
    has_new = has | newly
    return sig6, D6, kt_new, kc_new, frame_new, has_new
