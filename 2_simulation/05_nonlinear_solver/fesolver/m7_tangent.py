"""The algorithmic (consistent) tangent of the microplane M7 point update by forward-mode automatic differentiation.

(user, 29 Nov 2026: "why do we use secant and not consistent tangent?", "focus on the M7, we will not do Cem2 now")

What is differentiated.  The point update of :func:`microplane.response_m7` is a function sigma(eps; h_n) of the total strain eps at
the end of the step, with the history h_n committed at the start of the step (eps0, the plane stresses sN, sL, sM, the extreme normal
strains, the volumetric stress sV and zeta), the crack band h and the constants. The solver evaluates it implicitly: every iteration
of a step starts again from h_n. Its derivative D = d sigma / d eps (6 x 6, Voigt with engineering shear, non-symmetric) is the
consistent tangent of the structural Newton (Simo and Taylor 1985).

How.  Forward mode (Griewank and Walther 2008, ch. 3): every intermediate quantity x of the update is carried as a pair (x, dx/deps)
with the six seeds eps_j, and each operation applies its own chain rule. The formulas below are the lines of response_m7 (the NumPy
reference path, which fe_kernels.m7_core compiles with the same arithmetic), operation for operation, so the tangent is the derivative
of the branches the update takes: a max/min/where takes the derivative of the selected argument; at a switch (a plane exactly at its
boundary, two principal strains equal) it is one-sided. Nothing is derived by hand.

Not covered (refused, the secant stays the matrix there): the compression cap ``cap_fc`` and the spacing envelope ``sr_elem`` (neither
is used by the M7 cases of nlrun.laws_of).
"""
from __future__ import annotations

import numpy as np

from . import microplane as mpl

K = 6                                   # the seeds: the six Voigt strains


class F:
    """A value v (shape S) with its derivative g (shape S + (K,)) with respect to the six strains."""
    __slots__ = ("v", "g")

    def __init__(self, v, g):
        self.v = v
        self.g = g

    @staticmethod
    def c(v):
        v = np.asarray(v, float)
        return F(v, np.zeros(v.shape + (K,)))

    def __add__(self, o):
        if isinstance(o, F):
            return F(self.v + o.v, self.g + o.g)
        o = np.asarray(o, float)
        return F(self.v + o, np.broadcast_to(self.g, np.broadcast_shapes(self.v.shape, o.shape) + (K,)).copy())

    __radd__ = __add__

    def __neg__(self):
        return F(-self.v, -self.g)

    def __sub__(self, o):
        return self + (-o)

    def __rsub__(self, o):
        return (-self) + o

    def __mul__(self, o):
        if isinstance(o, F):
            return F(self.v * o.v, self.g * o.v[..., None] + o.g * self.v[..., None])
        o = np.asarray(o, float)
        return F(self.v * o, self.g * o[..., None])

    __rmul__ = __mul__

    def __truediv__(self, o):
        if isinstance(o, F):
            return F(self.v / o.v, (self.g * o.v[..., None] - o.g * self.v[..., None]) / (o.v * o.v)[..., None])
        o = np.asarray(o, float)
        return F(self.v / o, self.g / o[..., None])

    def __rtruediv__(self, o):
        o = np.asarray(o, float)
        return F(o / self.v, (-o / (self.v * self.v))[..., None] * self.g)

    def __pow__(self, a):                                    # a constant exponent
        with np.errstate(divide="ignore", invalid="ignore"):
            d = np.where(self.v > 0.0, a * self.v ** (a - 1.0), 0.0) if a > 1.0 else a * self.v ** (a - 1.0)
        return F(self.v ** a, d[..., None] * self.g)

    def __getitem__(self, k):
        return F(self.v[k], self.g[k])


def lift(x):
    return x if isinstance(x, F) else F.c(x)


def where(mask, a, b):
    a, b = lift(a), lift(b)
    shp = np.broadcast_shapes(np.shape(mask), a.v.shape, b.v.shape)
    m = np.broadcast_to(mask, shp)
    return F(np.where(m, np.broadcast_to(a.v, shp), np.broadcast_to(b.v, shp)),
             np.where(m[..., None], np.broadcast_to(a.g, shp + (K,)), np.broadcast_to(b.g, shp + (K,))))


def maximum(a, b):
    a, b = lift(a), lift(b)
    return where(a.v >= b.v, a, b)                           # np.maximum: the first argument where equal


def minimum(a, b):
    a, b = lift(a), lift(b)
    return where(a.v <= b.v, a, b)


def macaulay(x):
    return maximum(x, 0.0)


def exp(x):
    e = np.exp(x.v)
    return F(e, e[..., None] * x.g)


def tanh(x):
    t = np.tanh(x.v)
    return F(t, (1.0 - t * t)[..., None] * x.g)


def sqrt(x):
    s = np.sqrt(x.v)
    return F(s, (0.5 / np.maximum(s, 1e-300))[..., None] * x.g)


def absolute(x):
    return F(np.abs(x.v), np.sign(x.v)[..., None] * x.g)


def matvec(x, P):
    """x (n, 6) times P^T (P (m, 6) constant): (n, m)."""
    return F(x.v @ P.T, np.einsum("njk,pj->npk", x.g, P))


def rowmax(x):
    i = np.argmax(x.v, axis=1); r = np.arange(len(i))
    return F(x.v[r, i], x.g[r, i])


def rowmin(x):
    i = np.argmin(x.v, axis=1); r = np.arange(len(i))
    return F(x.v[r, i], x.g[r, i])


def supported(mat):
    """True when the forward-mode tangent covers the law (M7 without the compression cap and the spacing envelope)."""
    return isinstance(mat, mpl.M7) and mat.cap_fc is None and getattr(mat, "sr_elem", None) is None


def tangent_m7(eps, state, mat, h=None, info=False):
    """Stress (n, 6) and the consistent tangent D = d sigma / d eps (n, 6, 6) of the M7 update at the total strain ``eps`` (n, 6) from
    the committed ``state`` (microplane.new_state_m7 layout), ``h`` (n,) the crack band of the points. D[:, i, j] = d sigma_i / d eps_j.
    ``info``: also the branches the planes take (n, counts over the 37 planes): on the tensile boundary, on the compressive (lower)
    boundary, on the frictional boundary, reloading above the elastic line (Eq. 20)."""
    if not supported(mat):
        raise NotImplementedError("m7_tangent: the compression cap (cap_fc) and the spacing envelope (sr_elem) have no forward-mode "
                                  "tangent; run them with the secant matrix")
    eps = np.asarray(eps, float); n = len(eps)
    PN, PL, PM, W = mpl.PN, mpl.PL, mpl.PM, mpl.WEIGHTS
    E = mat.E; EN0, ET = mat.EN, mat.ET
    k1 = np.broadcast_to(np.asarray(mat.k1, float), (n,))
    c17 = np.broadcast_to(np.asarray(mat.c17, float), (n,))
    e = F(eps, np.broadcast_to(np.eye(K), (n, K, K)).copy())                 # the seeds: d eps_i / d eps_j = delta_ij
    eps0 = np.asarray(state["eps0"], float)
    de = e - eps0
    # microplane strains at the end of the step and their increments (Eq. 11)
    eN = matvec(e, PN); eL = matvec(e, PL); eM = matvec(e, PM)
    dN = matvec(de, PN); dL = matvec(de, PL); dM = matvec(de, PM)
    # volumetric strains (Eq. 12), the volumetric stress of the previous step (a constant of the step)
    eV0 = eps0[:, :3].sum(1) / 3.0
    dV = (de[:, 0] + de[:, 1] + de[:, 2]) / 3.0
    eV = dV + eV0
    sV0 = np.asarray(state["sV"], float)
    eps_e = np.maximum(-sV0 / EN0, 0.0)
    # volumetric boundary (Eq. 13-14 with the erratum)
    dpr = rowmax(eN) - rowmin(eN)
    alpha = (dpr / k1) ** mat.c20 * (mat.k5 / (1.0 + np.minimum(np.maximum(-sV0, 0.0), mat.c21) / EN0)) + mat.k4
    sVb = exp(-eV / (alpha * k1)) * (-E * k1 * mat.k3)
    # deviatoric boundary (Eq. 15-18)
    eD = eN - eV[:, None]
    gamma0 = mat.fc0 / mat.E0 - mat.fc / E
    gamma1 = tanh(macaulay(-eV) * (mat.c9 / k1)) * np.exp(gamma0)
    beta2 = gamma1 * mat.c5 + mat.c7; beta3 = gamma1 * mat.c6 + mat.c8
    sDb = (beta3 * k1 * (-E))[:, None] / (((macaulay(-eD) / (beta2 * k1)[:, None]) ** 2.0) + 1.0)
    # damaged normal modulus (Eq. 19-21): the history of the step, a constant; the reload switch (Eq. 20) taken at the current strain
    sN0 = np.asarray(state["sN"], float)
    z40 = 40.0 * np.asarray(state["zeta"], float)
    fz = 1.0 / (1.0 + z40 ** 2 + z40 ** 4)
    EN_t = EN0 * fz[:, None] * np.exp(-mat.c13 * np.asarray(state["eN_pos"], float))
    reload = (sN0 > EN0 * eN.v) & (sN0 * dN.v < 0.0)
    EN_t = np.where(reload, EN0, EN_t)
    EN_c = EN0 * (np.exp(-mat.c14 * np.abs(np.asarray(state["eN_neg"], float)) / (1.0 + mat.c15 * eps_e[:, None])) + mat.c16 * eps_e[:, None])
    ENd = np.where(sN0 > 0.0, EN_t, EN_c)
    sNe = dN * ENd + sN0                                                       # Eq. 22
    # tensile normal boundary (Eq. 23 with the erratum), with the crack band affinity: constants of the step but for eN
    beta1 = -mat.c1 + c17 * np.exp(-mat.c19 * np.maximum(-sV0 - mat.c18, 0.0) / EN0)
    if mat.ft_factor is not None:
        beta1 = beta1 * mat.ft_factor
    e_peak = beta1 * mat.c2 * k1
    e_soft = mat.c4 * eps_e + k1 * mat.c3
    fstar = E * k1 * beta1
    if mat.h0 is not None and h is not None:
        ratio = (np.broadcast_to(np.asarray(h, float), (n,)) / np.broadcast_to(np.asarray(mat.h0, float), (n,)))[:, None]
        x = macaulay(eN - e_peak[:, None])
        sNb = exp(-x / e_soft[:, None]) * fstar[:, None]
        for _ in range(3):
            x = macaulay((eN - sNb / EN0) * ratio + sNb / EN0 - e_peak[:, None])
            sNb = exp(-x / e_soft[:, None]) * fstar[:, None]
    else:
        sNb = exp(-macaulay(eN - e_peak[:, None]) / e_soft[:, None]) * fstar[:, None]
    if mat.c_ts > 0.0:
        sNb = maximum(sNb, mat.c_ts * fstar[:, None])
    # normal stress (Eq. 24)
    lower = sDb + sVb[:, None]
    sN = maximum(minimum(sNe, sNb), lower)
    # shear: frictional boundary (Eq. 26-28) and the return (Eq. 29-32)
    s0 = (k1 * mat.k2 * ET)[:, None]
    sNhat = macaulay(-macaulay(eV) * mat.c12 + k1 * mat.c11) * ET
    arg = macaulay(sNhat[:, None] - sN)
    sTb = where(sN.v <= 0.0, 1.0 / (1.0 / maximum(arg * mat.c10, 1e-30) + 1.0 / s0),
                1.0 / (1.0 / maximum(sNhat[:, None] * mat.c10, 1e-30) + 1.0 / s0))
    sLe = dL * ET + np.asarray(state["sL"], float); sMe = dM * ET + np.asarray(state["sM"], float)
    sTe = sqrt(sLe * sLe + sMe * sMe)
    sT = minimum(sTb, sTe)
    # a plane without shear strain (sTe = 0, e.g. the planes of the axes under a uniaxial strain): the update writes scale 0 there, the
    # same stress as any scale (sLe = sMe = 0); its derivative is that of the branch a small shear strain takes: elastic (scale 1)
    # while the frictional boundary is open (sTb > 0), zero where it is closed (sTb at its 1e-30 floor: sNhat = 0 on a plane in tension)
    scale = where(sTe.v > 1e-30, sT / maximum(sTe, 1e-30), np.where(sTb.v > 1e-20, 1.0, 0.0))
    sL = sLe * scale; sM = sMe * scale
    # stress tensor (Eq. 6-7): sigma = sum_p w_p (sN N + sL L + sM M)
    sig_v = (sN.v * W) @ PN + (sL.v * W) @ PL + (sM.v * W) @ PM
    D = np.einsum("npk,p,pi->nik", sN.g, W, PN) + np.einsum("npk,p,pi->nik", sL.g, W, PL) + np.einsum("npk,p,pi->nik", sM.g, W, PM)
    if info:
        return sig_v, D, dict(tensile=((sNe.v > sNb.v) & (sN.v == sNb.v)).sum(1), lower=(sN.v == lower.v).sum(1),
                              frictional=(sTb.v < sTe.v).sum(1), reload=reload.sum(1))
    return sig_v, D
