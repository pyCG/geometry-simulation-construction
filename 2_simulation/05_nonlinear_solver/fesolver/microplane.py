"""Microplane model M7 for concrete (Caner & Bažant 2013, J. Eng. Mech. 139(12) 1714-1723 and
1724-1735, with the 2015 erratum), as a point law for the nonlinear solver of this package.

The formulation follows the paper's algorithm (its Eqs. 11 to 32) and was checked against the
authors' reference code (the M7f subroutine of Caner, Bažant and Wendner 2013 with the fibre
volume V_f = 0, as redistributed under the MIT licence in Rahimi and Moutsanidis' SPH code),
whose constants are the ones used here where the two differ (c17 = 1.7 and c18 = 25.5 MPa,
the damage function f(zeta) = 1/(1 + (40 zeta)^2 + (40 zeta)^4)).

Kinematic constraint: on a microplane of normal n with in-plane unit vectors m, l the strains
are eps_N = N:eps, eps_M = M:eps, eps_L = L:eps with N = n n, M = sym(m n), L = sym(l n)
(Eq. 1-3).  The stress tensor is the virtual-work sum over the 37 microplanes of Bažant and
Oh's 13th-degree formula on the hemisphere, sigma = 6 sum_mu w_mu (sigma_N N + sigma_L L +
sigma_M M), the weights w_mu summing to 1/2 (Eq. 6-7).  Elastic microplane moduli
E_N = E/(1 - 2 nu), E_T = E_N (1 - 4 nu)/(1 + nu) (Eq. 9).

Per load step (increment of the strain tensor from the committed state, history from the
committed state), the stress on every microplane is the elastic trial capped by the
stress-strain boundaries (vertical return at constant strain): the normal stress by the
tensile normal boundary from above and by the sum of the compressive volumetric and
deviatoric boundaries from below (Eq. 24), the shear resultant by the plastic-frictional
boundary (Eq. 27-30).  The normal elastic modulus carries the damage (Eq. 19-21) and the
volumetric stress of the previous step enters the boundaries (Eq. 13-14, 23, 26-28).

Here the strain vector is Voigt with ENGINEERING shear [exx, eyy, ezz, gxy, gyz, gzx], the
projection vectors N, M, L of the planes are built so that N.eps gives N_ij eps_ij with the
engineering shear, and the stress is returned in the same Voigt form.

Crack band.  M7 softens in strain and is mesh-objective only with the crack band: the
inelastic strain of the normal tensile boundary is scaled by the ratio of the element band
h to the reference size h0 for which the constants hold, an affinity with respect to the
elastic line as the axis (Part II, after Fig. 1; Bažant and Caner 2005), so that the
fracture energy per unit area of a crack is independent of the element size.  h0 is a
material parameter calibrated to the fracture energy; None switches the scaling off.

Secant matrix for the structural Newton of :mod:`nonlinear`: the microplane secant moduli
sigma_N/eps_N and |sigma_T|/|eps_T| (floored) assembled with the same weights,
D_s = 6 sum w (E_N^s N N^T + E_T^s (M M^T + L L^T)), symmetric and positive definite.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from . import spacing
from . import fe_kernels as fk
from . import eig3

# --------------------------------------------------------- the 37 microplanes
# Bažant & Oh (1986) 37-point, 13th-degree formula on the hemisphere: (z, y, x, weight) as the
# reference code tabulates them; the weights sum to 1/2.
_TE = np.array([
    [0.0, 0.0, 1.0, 1.072388573030e-02], [0.0, 1.0, 0.0, 1.072388573030e-02], [1.0, 0.0, 0.0, 1.072388573030e-02],
    [0.0, 0.707106781187, 0.707106781187, 2.114160951980e-02], [0.0, -0.707106781187, 0.707106781187, 2.114160951980e-02],
    [0.707106781187, 0.0, 0.707106781187, 2.114160951980e-02], [-0.707106781187, 0.0, 0.707106781187, 2.114160951980e-02],
    [0.707106781187, 0.707106781187, 0.0, 2.114160951980e-02], [-0.707106781187, 0.707106781187, 0.0, 2.114160951980e-02],
    [0.0, 0.308951267775, 0.951077869651, 5.355055908370e-03], [0.0, -0.308951267775, 0.951077869651, 5.355055908370e-03],
    [0.0, 0.951077869651, 0.308951267775, 5.355055908370e-03], [0.0, -0.951077869651, 0.308951267775, 5.355055908370e-03],
    [0.308951267775, 0.0, 0.951077869651, 5.355055908370e-03], [-0.308951267775, 0.0, 0.951077869651, 5.355055908370e-03],
    [0.951077869651, 0.0, 0.308951267775, 5.355055908370e-03], [-0.951077869651, 0.0, 0.308951267775, 5.355055908370e-03],
    [0.308951267775, 0.951077869651, 0.0, 5.355055908370e-03], [-0.308951267775, 0.951077869651, 0.0, 5.355055908370e-03],
    [0.951077869651, 0.308951267775, 0.0, 5.355055908370e-03], [-0.951077869651, 0.308951267775, 0.0, 5.355055908370e-03],
    [0.880535518310, 0.335154591939, 0.335154591939, 1.677709091560e-02], [-0.880535518310, 0.335154591939, 0.335154591939, 1.677709091560e-02],
    [0.880535518310, -0.335154591939, 0.335154591939, 1.677709091560e-02], [-0.880535518310, -0.335154591939, 0.335154591939, 1.677709091560e-02],
    [0.335154591939, 0.880535518310, 0.335154591939, 1.677709091560e-02], [-0.335154591939, 0.880535518310, 0.335154591939, 1.677709091560e-02],
    [0.335154591939, -0.880535518310, 0.335154591939, 1.677709091560e-02], [-0.335154591939, -0.880535518310, 0.335154591939, 1.677709091560e-02],
    [0.335154591939, 0.335154591939, 0.880535518310, 1.677709091560e-02], [-0.335154591939, 0.335154591939, 0.880535518310, 1.677709091560e-02],
    [0.335154591939, -0.335154591939, 0.880535518310, 1.677709091560e-02], [-0.335154591939, -0.335154591939, 0.880535518310, 1.677709091560e-02],
    [0.577350269190, 0.577350269190, 0.577350269190, 1.884823095080e-02], [-0.577350269190, 0.577350269190, 0.577350269190, 1.884823095080e-02],
    [0.577350269190, -0.577350269190, 0.577350269190, 1.884823095080e-02], [-0.577350269190, -0.577350269190, 0.577350269190, 1.884823095080e-02],
])
NP = len(_TE)


def _planes():
    """Normals, in-plane vectors and the Voigt projection vectors N, M, L (NP, 6) for a strain
    vector with engineering shear (and, by the same vectors, the stress assembly)."""
    n = _TE[:, [2, 1, 0]].copy()                       # the table stores (z, y, x)
    n /= np.linalg.norm(n, axis=1)[:, None]
    w = 6.0 * _TE[:, 3]                                # sum = 3: sigma = sum w s  (Eq. 6 with 6 sum w_mu, w_mu summing to 1/2)
    m = np.zeros_like(n)
    for k, nk in enumerate(n):                         # a deterministic in-plane direction: n x e_z, else n x e_x
        a = np.cross(nk, [0.0, 0.0, 1.0])
        if np.linalg.norm(a) < 1e-6:
            a = np.cross(nk, [1.0, 0.0, 0.0])
        m[k] = a / np.linalg.norm(a)
    l = np.cross(n, m)
    pairs = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0)]
    N = np.array([[nk[i] * nk[j] for i, j in pairs] for nk in n])
    M = np.array([[0.5 * (mk[i] * nk[j] + mk[j] * nk[i]) for i, j in pairs] for nk, mk in zip(n, m)])
    L = np.array([[0.5 * (lk[i] * nk[j] + lk[j] * nk[i]) for i, j in pairs] for nk, lk in zip(n, l)])
    return n, w, N, M, L


NORMALS, WEIGHTS, PN, PM, PL = _planes()
_WNN = np.einsum("p,pi,pj->pij", WEIGHTS, PN, PN).reshape(NP, 36)                     # w_p N_p (x) N_p, and the same of M and L summed: D = r_N E_N0 . _WNN + r_T E_T . _WTT
_WTT = (np.einsum("p,pi,pj->pij", WEIGHTS, PM, PM) + np.einsum("p,pi,pj->pij", WEIGHTS, PL, PL)).reshape(NP, 36)
_M7_C = ("k2", "k3", "k4", "k5") + tuple("c%d" % i for i in range(1, 22)) + ("fc0", "E0", "fc", "c_ts", "floor")   # the constants of fe_kernels.m7_core after E, E_N0, E_T


@dataclass
class M7:
    """Material M7.  Free parameters (Part II, Table 2): E, nu, k1 (radial scaling of the
    strains), k2 (asymptote of the frictional boundary), k3, k4 (volumetric boundary), k5
    (volumetric-deviatoric coupling).  Fixed constants c1 to c21 (Table 1, erratum and the
    reference code).  ``fc`` enters only through gamma_0 = fc0/E0 - fc/E of the deviatoric
    boundary.  ``h0``: reference band of the crack band scaling (None = off); ``floor``:
    the secant floor of the microplane moduli."""
    E: float = 25000.0
    nu: float = 0.18
    c_ts: float = 0.0           # tension stiffening of the tensile boundary (not in M7, the factor of ATENA TENSION_STIFF)
    ft_factor: object = None    # the tensile strength scattered per point, a factor on its boundary (n,) or None
    ts_ft: float = None         # with a spacing ratio per point sr_elem (fesolver.spacing): the tensile strength and the openings w_c of the law of the tension coupons and w_cf of a crack, the largest principal tension kept within their envelope
    ts_wc: float = None
    ts_wcf: float = None
    cap_fc: float = None        # the compression envelope, not in M7: the largest principal compression stays within the measured f_c [MPa], whatever the confinement,
    cap_ecp: float = -0.002     # up to the total strain cap_ecp - cap_fc/E, the peak of Cementitious2 (ATENA EPS_CP), then it falls linearly with the
    cap_wd: float = -0.5        # displacement over the band h to zero at cap_wd [mm] (ATENA WD): one compression law for both models
    cap_red: float = None       # the strength of cracked concrete: g times 1/(0.8 + 170 eps_1) within (cap_red, 1), eps_1 the largest principal strain reached (ATENA FC_REDUCTION, Theory Eq. 2.78)
    k1: float = 1.5e-4
    k2: float = 110.0
    k3: float = 30.0
    k4: float = 100.0
    k5: float = 1.0e-4
    fc: float = 40.0
    c1: float = 0.089
    c2: float = 0.176
    c3: float = 4.0
    c4: float = 50.0
    c5: float = 3500.0
    c6: float = 20.0
    c7: float = 1.0
    c8: float = 8.0
    c9: float = 0.012
    c10: float = 0.33
    c11: float = 0.5
    c12: float = 2.36
    c13: float = 4500.0
    c14: float = 300.0
    c15: float = 4000.0
    c16: float = 60.0
    c17: float = 1.7
    c18: float = 25.5
    c19: float = 1000.0
    c20: float = 1.8
    c21: float = 250.0
    fc0: float = 15.08
    E0: float = 20000.0
    h0: float = None
    floor: float = 1e-3
    name: str = "M7"

    @property
    def EN(self):
        return self.E / (1.0 - 2.0 * self.nu)

    @property
    def ET(self):
        return self.EN * (1.0 - 4.0 * self.nu) / (1.0 + self.nu)


def new_state_m7(n):
    """History of ``n`` points: committed strain, microplane stresses, the extreme normal
    strains reached in tension and compression, the volumetric stress and zeta."""
    return dict(eps0=np.zeros((n, 6)), sN=np.zeros((n, NP)), sL=np.zeros((n, NP)), sM=np.zeros((n, NP)),
                eN_pos=np.zeros((n, NP)), eN_neg=np.zeros((n, NP)), sV=np.zeros(n), zeta=np.zeros(n), e3=np.zeros(n), e1=np.zeros(n))


def _macaulay(x):
    return np.maximum(x, 0.0)


def response_m7(eps, state, mat, h=None, want_D=True):
    """Stress (n, 6), secant matrix (n, 6, 6) and the updated history of the points with
    total strain ``eps`` (n, 6) from the committed ``state``; ``h`` (n,) the crack band of
    the points for the scaling against ``mat.h0``."""
    n = len(eps)
    E, nu = mat.E, mat.nu
    EN0, ET = mat.EN, mat.ET
    k1 = np.broadcast_to(np.asarray(mat.k1, float), (n,))         # k1, c17, h0 one per point (the element's band) or one for all
    c17 = np.broadcast_to(np.asarray(mat.c17, float), (n,))
    eps = np.asarray(eps, float)
    consts = [0.0 if a == "c17" else getattr(mat, a) for a in _M7_C]               # c17 goes per point; the others are one number for all
    fast = fk.FAST and all(np.ndim(v) == 0 for v in consts)
    if fast:                                                                       # the same formulas compiled, point by point (fesolver/fe_kernels.py)
        scaled = mat.h0 is not None and h is not None
        ratio = np.ascontiguousarray(np.broadcast_to(np.asarray(h, float) / np.asarray(mat.h0, float), (n,))) if scaled else np.ones(n)
        ftf = np.ascontiguousarray(np.broadcast_to(np.asarray(1.0 if mat.ft_factor is None else mat.ft_factor, float), (n,)))
        cc = np.array([E, EN0, ET] + consts, float)
        sig, sN, sL, sM, eN_pos, eN_neg, sV, zeta, rN_k, rT_k = fk.m7_core(
            np.ascontiguousarray(eps), np.ascontiguousarray(state["eps0"]), np.ascontiguousarray(state["sN"]), np.ascontiguousarray(state["sL"]),
            np.ascontiguousarray(state["sM"]), np.ascontiguousarray(state["eN_pos"]), np.ascontiguousarray(state["eN_neg"]),
            np.ascontiguousarray(state["sV"], dtype=float), np.ascontiguousarray(state["zeta"], dtype=float),
            np.ascontiguousarray(k1), np.ascontiguousarray(c17), ratio, ftf, PN, PL, PM, WEIGHTS, cc, scaled)
    else:
        deps = eps - state["eps0"]
        # microplane strains at the end of the step and their increments (Eq. 11)
        eN = eps @ PN.T; eL = eps @ PL.T; eM = eps @ PM.T
        dN = deps @ PN.T; dL = deps @ PL.T; dM = deps @ PM.T
        eN0 = eN - dN
        # volumetric strains (Eq. 12) and the volumetric stress of the previous step
        eV0 = state["eps0"][:, :3].sum(1) / 3.0; dV = deps[:, :3].sum(1) / 3.0; eV = eV0 + dV
        sV0 = state["sV"]
        eps_e = _macaulay(-sV0 / EN0)                                                 # Eq. 13: <-sigma_V^0/E_N0>
        # volumetric boundary (Eq. 13-14 with the erratum): alpha from the principal strain difference
        dpr = eN.max(1) - eN.min(1)
        alpha = mat.k5 / (1.0 + np.minimum(_macaulay(-sV0), mat.c21) / EN0) * (dpr / k1) ** mat.c20 + mat.k4
        sVb = -E * k1 * mat.k3 * np.exp(-eV / (k1 * alpha))
        # deviatoric boundary (Eq. 15-18)
        eD = eN - eV[:, None]
        gamma0 = mat.fc0 / mat.E0 - mat.fc / E
        gamma1 = np.exp(gamma0) * np.tanh(mat.c9 * _macaulay(-eV) / k1)
        beta2 = mat.c5 * gamma1 + mat.c7; beta3 = mat.c6 * gamma1 + mat.c8
        sDb = -E * (k1 * beta3)[:, None] / (1.0 + (_macaulay(-eD) / (k1 * beta2)[:, None]) ** 2)
        # damaged normal modulus (Eq. 19-21, the reference code's f(zeta))
        sN0 = state["sN"]
        z40 = 40.0 * state["zeta"]
        fz = 1.0 / (1.0 + z40 ** 2 + z40 ** 4)
        EN_t = EN0 * fz[:, None] * np.exp(-mat.c13 * state["eN_pos"])
        reload = (sN0 > EN0 * eN) & (sN0 * dN < 0.0)                                   # Eq. 20: unloading above the elastic line
        EN_t = np.where(reload, EN0, EN_t)
        EN_c = EN0 * (np.exp(-mat.c14 * np.abs(state["eN_neg"]) / (1.0 + mat.c15 * eps_e[:, None])) + mat.c16 * eps_e[:, None])
        ENd = np.where(sN0 > 0.0, EN_t, EN_c)
        sNe = sN0 + ENd * dN                                                           # Eq. 22
        # tensile normal boundary (Eq. 23 with the erratum), with the crack band affinity
        beta1 = -mat.c1 + c17 * np.exp(-mat.c19 * _macaulay(-sV0 - mat.c18) / EN0)
        if mat.ft_factor is not None:                                                  # the tensile strength scattered per point (the Weibull field of run_bending.py)
            beta1 = beta1 * mat.ft_factor
        e_peak = beta1 * mat.c2 * k1
        e_soft = mat.c4 * eps_e + k1 * mat.c3
        fstar = E * k1 * beta1
        if mat.h0 is not None and h is not None:
            ratio = (np.asarray(h, float) / np.asarray(mat.h0, float))[:, None]
            # affinity about the elastic line: the inelastic part eps_N - sigma/E_N0 beyond the peak scales by h/h0
            x = _macaulay(eN - e_peak[:, None])
            sNb = fstar[:, None] * np.exp(-x / e_soft[:, None])
            for _ in range(3):
                x = _macaulay((eN - sNb / EN0) * ratio + sNb / EN0 - e_peak[:, None])
                sNb = fstar[:, None] * np.exp(-x / e_soft[:, None])
        else:
            sNb = fstar[:, None] * np.exp(-_macaulay(eN - e_peak[:, None]) / e_soft[:, None])
        if mat.c_ts > 0.0:                                                             # tension stiffening: the tensile boundary stays at c_ts of its peak (as ATENA TENSION_STIFF)
            sNb = np.maximum(sNb, mat.c_ts * fstar[:, None])
        # normal stress (Eq. 24) and the extreme strains (step 8)
        lower = sVb[:, None] + sDb
        sN = np.maximum(np.minimum(sNe, sNb), lower)
        eN_pos = np.where(sNe > sNb, eN, state["eN_pos"])
        eN_neg = np.where(sNe < lower, eN, state["eN_neg"])
        # volumetric stress for the next step (Eq. 25: the mean over the hemisphere) and zeta
        sV = (sN * WEIGHTS).sum(1) / 3.0
        bulk = (ENd * WEIGHTS).sum(1) / 3.0
        # the volumetric change plane by plane, ENd dN where a plane stays elastic: no difference of two nearly equal stresses
        # (fe_kernels.m7_core, 23 Nov 2026); the same number in exact arithmetic as (sV - sV0)
        dsN = np.where(sN == sNe, ENd * dN, sN - sN0)
        dsV = (dsN * WEIGHTS).sum(1) / 3.0
        dzeta = np.where((sV0 > 0.0) & (sV > 0.0), np.abs(dV - dsV / np.maximum(bulk, 1e-30)), 0.0)
        zeta = state["zeta"] + dzeta
        # shear: frictional boundary (Eq. 26-28) and the return (Eq. 29-32)
        s0 = (k1 * mat.k2 * ET)[:, None]
        sNhat = ET * _macaulay(k1 * mat.c11 - mat.c12 * _macaulay(eV))
        arg = _macaulay(sNhat[:, None] - sN)
        sTb = np.where(sN <= 0.0, 1.0 / (1.0 / np.maximum(mat.c10 * arg, 1e-30) + 1.0 / s0),
                       1.0 / (1.0 / np.maximum(mat.c10 * sNhat[:, None], 1e-30) + 1.0 / s0))
        sLe = state["sL"] + ET * dL; sMe = state["sM"] + ET * dM
        sTe = np.sqrt(sLe ** 2 + sMe ** 2)
        sT = np.minimum(sTb, sTe)
        scale = np.where(sTe > 1e-30, sT / np.maximum(sTe, 1e-30), 0.0)
        sL = sLe * scale; sM = sMe * scale
        # stress tensor (Eq. 6-7)
        sig = (sN * WEIGHTS) @ PN + (sL * WEIGHTS) @ PL + (sM * WEIGHTS) @ PM
    new = dict(eps0=eps.copy(), sN=sN, sL=sL, sM=sM, eN_pos=eN_pos, eN_neg=eN_neg, sV=sV, zeta=zeta)
    capf = None
    if mat.cap_fc is not None:                                                     # the compression envelope: the stress tensor scaled so that its largest compression lies on it
        T = np.zeros((n, 3, 3)); T[:, 0, 0], T[:, 1, 1], T[:, 2, 2] = sig[:, 0], sig[:, 1], sig[:, 2]
        T[:, 0, 1] = T[:, 1, 0] = sig[:, 3]; T[:, 1, 2] = T[:, 2, 1] = sig[:, 4]; T[:, 0, 2] = T[:, 2, 0] = sig[:, 5]
        s3 = (np.linalg.eigvalsh(T) if not eig3.CLOSED else eig3.eigvalsh(T))[:, 0]           # FE_EIG=closed: fesolver/eig3.py
        Te = np.zeros((n, 3, 3)); Te[:, 0, 0], Te[:, 1, 1], Te[:, 2, 2] = eps[:, 0], eps[:, 1], eps[:, 2]
        Te[:, 0, 1] = Te[:, 1, 0] = 0.5 * eps[:, 3]; Te[:, 1, 2] = Te[:, 2, 1] = 0.5 * eps[:, 4]; Te[:, 0, 2] = Te[:, 2, 0] = 0.5 * eps[:, 5]
        ev = np.linalg.eigvalsh(Te) if not eig3.CLOSED else eig3.eigvalsh(Te); e3 = np.minimum(state["e3"] if "e3" in state else 0.0, ev[:, 0]); e1 = np.maximum(state["e1"] if "e1" in state else 0.0, ev[:, 2])
        hh = 1.0 if h is None else np.asarray(h, float)
        over = np.maximum(mat.cap_ecp - mat.cap_fc / E - e3, 0.0) * hh                # the displacement past the peak
        g = mat.cap_fc * np.maximum(1.0 - over / abs(mat.cap_wd), 0.02)
        if mat.cap_red is not None:
            g = g * np.clip(1.0 / (0.8 + 170.0 * e1), mat.cap_red, 1.0)
        capf = np.where(-s3 > g, g / np.maximum(-s3, 1e-12), 1.0)
        sig = sig * capf[:, None]
        new["e3"] = e3; new["e1"] = e1
    elif "e3" in state:
        new["e3"] = state["e3"]; new["e1"] = state["e1"]
    sr = getattr(mat, "sr_elem", None); over = None
    if sr is not None and mat.ts_ft is not None:                                   # the spacing ratio: the largest principal tension on the envelope of fesolver.spacing, which takes e1 of the compression envelope
        T = np.zeros((n, 3, 3)); T[:, 0, 0], T[:, 1, 1], T[:, 2, 2] = sig[:, 0], sig[:, 1], sig[:, 2]
        T[:, 0, 1] = T[:, 1, 0] = sig[:, 3]; T[:, 1, 2] = T[:, 2, 1] = sig[:, 4]; T[:, 0, 2] = T[:, 2, 0] = sig[:, 5]
        vals, vecs = np.linalg.eigh(T) if not eig3.CLOSED else eig3.eigh(T); s1, nv = vals[:, 2], vecs[:, :, 2]
        w_ = np.maximum(new["e1"] - mat.ts_ft / E, 0.0) * (1.0 if h is None else np.asarray(h, float)); srn = np.broadcast_to(np.asarray(sr, float), (n,))
        lim = mat.ts_ft * spacing.envelope(w_, mat.ts_wc, mat.ts_wcf, srn)
        over = (srn < 0.999) & (w_ > 0.0) & (s1 > lim)
        nn = np.stack([nv[:, 0] ** 2, nv[:, 1] ** 2, nv[:, 2] ** 2, nv[:, 0] * nv[:, 1], nv[:, 1] * nv[:, 2], nv[:, 2] * nv[:, 0]], axis=1)
        sig = sig - np.where(over, s1 - lim, 0.0)[:, None] * nn
        fs = np.where(over, np.clip(lim / np.maximum(s1, 1e-12), mat.floor, 1.0), 1.0)
    D = None
    if want_D and fast:
        D = ((rN_k * EN0) @ _WNN + (rT_k * ET) @ _WTT).reshape(n, 6, 6)         # the ratios of fesolver/fe_kernels.m7_core, the same sums as products with the plane dyads
    elif want_D:
        # microplane secant moduli, floored, assembled with the weights: SPD
        with np.errstate(divide="ignore", invalid="ignore"):
            rN = np.where((np.abs(eN) > 1e-14) & (sN * eN > 0.0), sN / (EN0 * eN), 1.0)
            eT = np.sqrt(eL ** 2 + eM ** 2)
            rT = np.where(eT > 1e-14, sT / (ET * eT), 1.0)
        rN = np.clip(np.nan_to_num(rN, nan=1.0), mat.floor, 1.0)
        rT = np.clip(np.nan_to_num(rT, nan=1.0), mat.floor, 1.0)
        D = np.einsum("np,p,pi,pj->nij", rN * EN0, WEIGHTS, PN, PN) + np.einsum("np,p,pi,pj->nij", rT * ET, WEIGHTS, PM, PM) \
            + np.einsum("np,p,pi,pj->nij", rT * ET, WEIGHTS, PL, PL)
    if want_D:
        if capf is not None:
            D = D * capf[:, None, None]
        if over is not None and over.any():                                        # the secant along that direction scaled alike, a rank-one update: stays SPD
            mv = nn * np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0]); Dm = np.einsum("nij,nj->ni", D, mv); mDm = np.maximum(np.einsum("ni,ni->n", mv, Dm), 1e-12)
            D = D - ((1.0 - fs) / mDm)[:, None, None] * np.einsum("ni,nj->nij", Dm, Dm)
    return sig, D, new


def elastic_matrix(mat):
    """The microplane elastic matrix (equals the isotropic one for the moduli of Eq. 9)."""
    return (mat.EN * np.einsum("p,pi,pj->ij", WEIGHTS, PN, PN) + mat.ET * (np.einsum("p,pi,pj->ij", WEIGHTS, PM, PM)
                                                                           + np.einsum("p,pi,pj->ij", WEIGHTS, PL, PL)))


def uniaxial(mat, eps_axial, h=None, lateral_free=True, n_sub=1):
    """Stress path of one point under an imposed axial strain history ``eps_axial`` (1-D
    array of total strains along x), the lateral strains relaxed so that the lateral stresses
    vanish (secant iterations) when ``lateral_free``.  Returns sigma_xx and eps_yy (= eps_zz)
    per step and the final state."""
    st = new_state_m7(1); eps = np.zeros((1, 6)); out_s, out_l = [], []
    hh = None if h is None else np.array([h], float)
    for ea in eps_axial:
        eps = eps.copy(); eps[0, 0] = ea
        if lateral_free:
            for _ in range(40):
                sig, D, _ = response_m7(eps, st, mat, hh)
                r = -sig[0, 1:3]
                if np.abs(r).max() < 1e-6 * max(abs(sig[0, 0]), 1.0):
                    break
                K = D[0][1:3, 1:3]
                eps[0, 1:3] += np.linalg.solve(K, r)
        sig, _, st = response_m7(eps, st, mat, hh)
        out_s.append(sig[0, 0]); out_l.append(eps[0, 1])
    return np.array(out_s), np.array(out_l), st
