"""Cementitious2 on the device: stage 2 of FE_DEVICE=gpu (user, 23 Nov 2026: "You need to optimize the whole solver and structure to run
only on GPU"). On the CLAIX H100 the point law on the CPU was the largest steady cost of the WB1.0 C2 run after stage 1 (63.8 s of
168 s, gpu_newton "law"); here it runs as one Warp kernel, one thread per integration point.

The law is cementitious2.response_crack with the secant matrix (the matrix of every run of nlrun), written out for one point:

 1. the strain clipped to [-0.5, 0.5], NaN to 0, as the tensor et;
 2. the frame V: the fixed crack frame where the point has one, else the principal axes of et, ascending (cyclic Jacobi, Kopp's
    dsyevj3 as in fesolver/eig3.py: accurate to round-off for every tensor, also with equal eigenvalues);
 3. the crack band per frame direction: the extent of the element's nodes along the direction (ATENA Fig. 2-20), else the scalar L_t;
 4. the normal strains en and the engineering shears gs in the frame;
 5. the crack strain of the uniaxial split en = f_t g(e_cr L_t)/E + e_cr (the 50 halvings of fe_kernels.crack_strain) and the histories
    kt = max(kt, e_cr), kc = min(kc, en), unless frozen;
 6. the crushing rule (ATENA Sec. 2.2.9): past e_crush in compression the point loses its tensile strength;
 7. the secant ratios: tension r = lim / (E (lim/E + kt)) after the worst crack, compression r = envelope(kc) / (E kc) with the
    strength reduction of a cracked point (ATENA Eq. 2.78), floored at SECANT_FLOOR;
 8. the normal stiffness in the frame ("sqrt": r_i E (1-nu) f on the diagonal, sqrt(r_i r_k) nu E f off it; "compliance": the inverse
    of the elastic compliance plus (1 - r_i)/(r_i E) on the diagonal);
 9. the shear moduli of the three pairs (the crack shear stiffness in series with G where the frame is fixed, the rotating-crack secant
    where it is not), capped where a pair is cracked so that the shear stress stays below f_t;
10. the stress and the matrix back to the global axes, sigma = T^T s, D = T^T Dp T.

Not here (the CPU law stays in use for them): the consistent tangent (tangent="consistent"), the finite-difference tangent (tangent="fd"),
and the states without history. Every array is float64; the results agree with the CPU law to round-off (tests/test_gpu_c2.py)."""
from __future__ import annotations

import time

import numpy as np
import warp as wp

from . import cementitious2 as c2

f8 = wp.float64
vec6d = wp.types.vector(length=6, dtype=f8)
mat66d = wp.types.matrix(shape=(6, 6), dtype=f8)


@wp.struct
class C2Params:
    """The scalars of the material (cementitious2.Cementitious2) and the switches of the call."""
    E: f8
    nu: f8
    ft: f8                 # the tensile strength where no per-element strength is given
    Gf: f8
    Gf_crack: f8
    c1: f8
    c2: f8
    c_ts: f8
    sF: f8
    fc: f8
    fc0: f8
    eps_cp: f8
    wd: f8
    fc_red: f8             # ATENA FC_REDUCTION; 0: off
    e_crush: f8            # the (negative) strain of the crushing rule
    kill: int              # 1: crush_kills_tension
    compliance: int        # 1: form "compliance", 0: form "sqrt"
    spaced: int            # 1: the spacing ratio per element is given (fesolver.spacing)
    has_ft: int            # 1: the tensile strength per element is given
    has_xe: int            # 1: the element nodes are given (the projected crack band)
    freeze: int            # 1: the histories are kept (IMPLEX within a step)
    floor: f8              # cementitious2.SECANT_FLOOR
    per_point: int         # 1: the band of every point (nonlinear.solve band="point"): Lt_pt[i], the corners scaled by sc_pt[i]


# ------------------------------------------------------------------------------------------------ small functions
@wp.func
def _hordijk_g(x_in: f8, c1: f8, c2: f8) -> f8:
    """The softening of Hordijk at x = w / w_c, x clipped to [0, 1] (fe_kernels._g)."""
    x = wp.min(wp.max(x_in, f8(0.0)), f8(1.0))
    cx = c1 * x
    return (f8(1.0) + cx * cx * cx) * wp.exp(-c2 * x) - x * (f8(1.0) + c1 * c1 * c1) * wp.exp(-c2)


@wp.func
def _traction(w: f8, wc: f8, wcf: f8, sr: f8, p: C2Params) -> f8:
    """cementitious2.hordijk for one point: 1 at w <= 0, else the law (with the spacing envelope where spaced), at c_ts or above."""
    if w <= f8(0.0):
        return f8(1.0)
    s = f8(0.0)
    if p.spaced != 0:
        s = wp.max(_hordijk_g(w / wcf, f8(3.0), f8(6.93)), sr * _hordijk_g(sr * w / wc, f8(3.0), f8(6.93)))
    else:
        if w < wc:
            s = _hordijk_g(w / wc, p.c1, p.c2)
    return wp.max(s, p.c_ts)


@wp.func
def _crack_strain(en: f8, ft: f8, Lt: f8, sr: f8, p: C2Params) -> f8:
    """The crack strain of en = f_t g(e_cr L_t)/E + e_cr: 50 halvings of [0, max(en, w_c/L_t)] (fe_kernels.crack_strain); 0 while
    E en <= f_t."""
    if not (p.E * en > ft):
        return f8(0.0)
    wc = f8(5.14) * p.Gf / ft
    wcf = wc
    if p.spaced != 0:
        wcf = wc * p.Gf_crack / p.Gf
    lo = f8(0.0)
    hi = wp.max(en, wc / wp.max(Lt, f8(1e-30)))
    for _ in range(50):
        mid = f8(0.5) * (lo + hi)
        g = ft * _traction(mid * Lt, wc, wcf, sr, p) / p.E + mid - en
        if g > f8(0.0):
            hi = mid
        else:
            lo = mid
    return f8(0.5) * (lo + hi)


@wp.func
def _compression(eps: f8, Lc: f8, rc: f8, p: C2Params) -> f8:
    """cementitious2._compression_envelope for one strain: elastic to fc0, elliptic hardening to fc, linear softening to zero."""
    fc = p.fc * rc
    fc0 = p.fc0 * rc
    ecp = p.eps_cp
    E = p.E
    e_el = fc0 / E
    e_pk = fc / E + ecp
    out = f8(0.0)
    if eps < f8(0.0):
        out = E * eps
    if eps < e_el and eps >= e_pk:
        A = f8(1.0) / ((fc - fc0) * (fc - fc0))
        c = ecp - eps
        a = A + f8(1.0) / ((E * ecp) * (E * ecp))
        b = f8(-2.0) * A * fc0 + f8(2.0) * c / (E * ecp * ecp)
        d = A * fc0 * fc0 + (c / ecp) * (c / ecp) - f8(1.0)
        disc = wp.sqrt(wp.max(b * b - f8(4.0) * a * d, f8(0.0)))
        s_h = (-b - disc) / (f8(2.0) * a)
        out = wp.min(wp.max(s_h, fc), fc0)
    if eps < e_pk:
        s_s = fc * (f8(1.0) - (Lc / p.wd) * (eps - ecp)) / (f8(1.0) - fc * Lc / (E * p.wd))
        out = wp.min(s_s, f8(0.0))
    return out


@wp.func
def _set33(A: wp.mat33d, r: int, c: int, v: f8) -> wp.mat33d:
    B = A
    B[r, c] = v
    return B


@wp.func
def _eigvec3(a00: f8, a01: f8, a02: f8, a11: f8, a12: f8, a22: f8) -> wp.mat33d:
    """The eigenvectors (columns) of the symmetric 3 x 3, ascending eigenvalues: cyclic Jacobi (Kopp's dsyevj3, fesolver/eig3._jacobi),
    then an insertion sort of the three pairs."""
    A = wp.mat33d(a00, a01, a02, a01, a11, a12, a02, a12, a22)
    Q = wp.identity(n=3, dtype=f8)
    for sweep in range(50):
        so = wp.abs(A[0, 1]) + wp.abs(A[0, 2]) + wp.abs(A[1, 2])
        if so == f8(0.0):
            break
        thresh = f8(0.0)
        if sweep < 3:
            thresh = f8(0.2) * so / f8(9.0)
        for pq in range(3):
            p = 0
            q = pq + 1
            if pq == 2:
                p = 1
                q = 2
            apq = A[p, q]
            g = f8(100.0) * wp.abs(apq)
            if sweep > 3 and wp.abs(A[p, p]) + g == wp.abs(A[p, p]) and wp.abs(A[q, q]) + g == wp.abs(A[q, q]):
                A = _set33(A, p, q, f8(0.0))
                A = _set33(A, q, p, f8(0.0))
                continue
            if wp.abs(apq) <= thresh or apq == f8(0.0):
                continue
            h = A[q, q] - A[p, p]
            t = f8(0.0)
            if wp.abs(h) + g == wp.abs(h):
                t = apq / h
            else:
                theta = f8(0.5) * h / apq
                t = f8(1.0) / (wp.abs(theta) + wp.sqrt(f8(1.0) + theta * theta))
                if theta < f8(0.0):
                    t = -t
            c = f8(1.0) / wp.sqrt(f8(1.0) + t * t)
            s = t * c
            tau = s / (f8(1.0) + c)
            A = _set33(A, p, p, A[p, p] - t * apq)
            A = _set33(A, q, q, A[q, q] + t * apq)
            A = _set33(A, p, q, f8(0.0))
            A = _set33(A, q, p, f8(0.0))
            for r in range(3):
                if r != p and r != q:
                    arp = A[r, p]
                    arq = A[r, q]
                    A = _set33(A, r, p, arp - s * (arq + tau * arp))
                    A = _set33(A, p, r, A[r, p])
                    A = _set33(A, r, q, arq + s * (arp - tau * arq))
                    A = _set33(A, q, r, A[r, q])
            for r in range(3):
                qrp = Q[r, p]
                qrq = Q[r, q]
                Q = _set33(Q, r, p, qrp - s * (qrq + tau * qrp))
                Q = _set33(Q, r, q, qrq + s * (qrp - tau * qrq))
    w = wp.vec3d(A[0, 0], A[1, 1], A[2, 2])
    for k in range(2):                              # insertion sort of three, the columns along
        for j in range(2 - k):
            if w[j] > w[j + 1]:
                tmp = w[j]
                w[j] = w[j + 1]
                w[j + 1] = tmp
                for r in range(3):
                    tq = Q[r, j]
                    Q = _set33(Q, r, j, Q[r, j + 1])
                    Q = _set33(Q, r, j + 1, tq)
    return Q


@wp.func
def _strain_rotation(V: wp.mat33d) -> mat66d:
    """cementitious2.strain_rotation: eps_frame = T eps_global (engineering shears), the axes the columns of V."""
    T = mat66d()
    for k in range(3):
        T[k, 0] = V[0, k] * V[0, k]
        T[k, 1] = V[1, k] * V[1, k]
        T[k, 2] = V[2, k] * V[2, k]
        T[k, 3] = V[0, k] * V[1, k]
        T[k, 4] = V[1, k] * V[2, k]
        T[k, 5] = V[2, k] * V[0, k]
    for r in range(3):
        k = r
        l = r + 1
        if r == 2:
            l = 0
        T[3 + r, 0] = f8(2.0) * V[0, k] * V[0, l]
        T[3 + r, 1] = f8(2.0) * V[1, k] * V[1, l]
        T[3 + r, 2] = f8(2.0) * V[2, k] * V[2, l]
        T[3 + r, 3] = V[0, k] * V[1, l] + V[1, k] * V[0, l]
        T[3 + r, 4] = V[1, k] * V[2, l] + V[2, k] * V[1, l]
        T[3 + r, 5] = V[2, k] * V[0, l] + V[0, k] * V[2, l]
    return T


# ------------------------------------------------------------------------------------------------ the kernel
@wp.kernel
def _c2_k(eps: wp.array2d(dtype=f8), frame: wp.array3d(dtype=f8), has: wp.array(dtype=wp.int32), kt: wp.array2d(dtype=f8),
          kc: wp.array2d(dtype=f8), Lt: wp.array(dtype=f8), ft_el: wp.array(dtype=f8), sr_el: wp.array(dtype=f8),
          Xe: wp.array3d(dtype=f8), T_el: int, p: C2Params, Lt_pt: wp.array(dtype=f8), sc_pt: wp.array(dtype=f8),
          sig: wp.array2d(dtype=f8), D: wp.array3d(dtype=f8), kt_new: wp.array2d(dtype=f8), kc_new: wp.array2d(dtype=f8),
          frame_new: wp.array3d(dtype=f8), has_new: wp.array(dtype=wp.int32)):
    """One integration point i (stacked point by point: the element is i mod T_el). Steps 1-10 of the module docstring."""
    i = wp.tid()
    e = i % T_el
    E = p.E
    nu = p.nu
    G = E / (f8(2.0) * (f8(1.0) + nu))
    f = f8(1.0) / ((f8(1.0) + nu) * (f8(1.0) - f8(2.0) * nu))
    # 1. the strain tensor
    ev = vec6d()
    for j in range(6):
        x = eps[i, j]
        if x != x:
            x = f8(0.0)
        ev[j] = wp.min(wp.max(x, f8(-0.5)), f8(0.5))
    et = wp.mat33d(ev[0], f8(0.5) * ev[3], f8(0.5) * ev[5],
                   f8(0.5) * ev[3], ev[1], f8(0.5) * ev[4],
                   f8(0.5) * ev[5], f8(0.5) * ev[4], ev[2])
    # 2. the frame
    had = has[i] != 0
    V = wp.mat33d()
    if had:
        for r in range(3):
            for c in range(3):
                V[r, c] = frame[i, r, c]
    else:
        V = _eigvec3(et[0, 0], et[0, 1], et[0, 2], et[1, 1], et[1, 2], et[2, 2])
    # 3. the crack band per direction
    Lt3 = wp.vec3d()
    if p.per_point == 0:
        Lt3 = wp.vec3d(Lt[e], Lt[e], Lt[e])
    else:
        # band="point" (user, 28 Nov 2026: "crack band per Gauss point for Hex27"): the band of the point itself, and with the
        # projected band the element's corners shrunk by the point's share (V_g / V_e)^(1/3), as nonlinear.internal_and_tangent
        # scales them for the CPU law (the coordinates scaled first, then projected)
        Lt3 = wp.vec3d(Lt_pt[i], Lt_pt[i], Lt_pt[i])
    if p.has_xe != 0:
        sc = f8(1.0)
        if p.per_point != 0:
            sc = sc_pt[i]
        for d in range(3):
            lo = f8(1e300)
            hi = f8(-1e300)
            for k in range(Xe.shape[1]):
                x = f8(0.0)
                if p.per_point != 0:
                    x = (Xe[e, k, 0] * sc) * V[0, d] + (Xe[e, k, 1] * sc) * V[1, d] + (Xe[e, k, 2] * sc) * V[2, d]
                else:
                    x = Xe[e, k, 0] * V[0, d] + Xe[e, k, 1] * V[1, d] + Xe[e, k, 2] * V[2, d]
                lo = wp.min(lo, x)
                hi = wp.max(hi, x)
            Lt3[d] = hi - lo
    Lc3 = Lt3                                         # the call passes Lc = Lt; with the nodes both are the projected band
    # 4. the strains in the frame
    Ef = wp.transpose(V) * et * V
    en = wp.vec3d(Ef[0, 0], Ef[1, 1], Ef[2, 2])
    gs = wp.vec3d(f8(2.0) * Ef[0, 1], f8(2.0) * Ef[1, 2], f8(2.0) * Ef[2, 0])
    # 5. the histories
    ft1 = p.ft
    if p.has_ft != 0:
        ft1 = ft_el[e]
    sr = f8(1.0)
    if p.spaced != 0:
        sr = sr_el[e]
    wc = f8(5.14) * p.Gf / ft1
    ktn = wp.vec3d(kt[i, 0], kt[i, 1], kt[i, 2])
    kcn = wp.vec3d(kc[i, 0], kc[i, 1], kc[i, 2])
    if p.freeze == 0:
        for d in range(3):
            ecr = _crack_strain(wp.max(en[d], f8(0.0)), ft1, Lt3[d], sr, p)
            ktn[d] = wp.max(kt[i, d], ecr)
            kcn[d] = wp.min(kc[i, d], en[d])
    # 6. the crushing rule
    ft3 = ft1
    if p.kill != 0:
        if wp.min(kcn[0], wp.min(kcn[1], kcn[2])) < p.e_crush:
            ft3 = f8(0.0)
            for d in range(3):
                ktn[d] = wp.max(ktn[d], f8(1e-12))
    # 7. the secant ratios
    rfac = f8(1.0)
    if p.fc_red > f8(0.0):
        ktmax = wp.max(ktn[0], wp.max(ktn[1], ktn[2]))
        rfac = wp.min(wp.max(f8(1.0) / (f8(0.8) + f8(170.0) * ktmax), p.fc_red), f8(1.0))
    wcf = wc
    if p.spaced != 0:
        wcf = wc * p.Gf_crack / p.Gf
    lim = wp.vec3d()
    Ecr = wp.vec3d()
    ratio = wp.vec3d()
    for d in range(3):
        lim[d] = ft3 * _traction(ktn[d] * Lt3[d], wc, wcf, sr, p)
        rt = f8(1.0)
        Ecr[d] = f8(1e308) * f8(10.0)                  # +inf: no crack in this direction
        if ktn[d] > f8(0.0):
            rt = lim[d] / (E * (lim[d] / E + ktn[d]))
            Ecr[d] = lim[d] / ktn[d]
        rc = f8(1.0)
        if kcn[d] < f8(0.0):
            rc = _compression(kcn[d], Lc3[d], rfac, p) / (E * kcn[d])
        r_raw = f8(1.0)
        if en[d] > f8(0.0):
            r_raw = rt
        elif en[d] < f8(0.0):
            r_raw = rc
        if r_raw != r_raw:
            r_raw = f8(1.0)
        ratio[d] = wp.min(wp.max(r_raw, p.floor), f8(1.0))
    # 8. the normal stiffness in the frame
    Sn = wp.mat33d()
    if p.compliance != 0:
        Cs = wp.mat33d()
        for a in range(3):
            for b in range(3):
                Cs[a, b] = -nu / E
            Cs[a, a] = f8(1.0) / E + (f8(1.0) - ratio[a]) / (ratio[a] * E)
        Sn = wp.inverse(Cs)
    else:
        for a in range(3):
            for b in range(3):
                Sn[a, b] = wp.sqrt(ratio[a] * ratio[b]) * (E * nu * f)
            Sn[a, a] = ratio[a] * (E * (f8(1.0) - nu) * f)
    sn = Sn * en
    # 9. the shear moduli of the pairs (0,1), (1,2), (2,0)
    Gp = wp.vec3d()
    for r in range(3):
        a = r
        b = r + 1
        if r == 2:
            b = 0
        series = G
        Gcr = p.sF * wp.min(Ecr[a], Ecr[b])
        if Gcr < f8(1e308):
            series = f8(1.0) / (f8(1.0) / G + f8(1.0) / wp.max(Gcr, f8(1e-12)))
        de = en[a] - en[b]
        rot = wp.min(ratio[a], ratio[b]) * G
        if wp.abs(de) > f8(1e-12):
            rot = f8(0.5) * (sn[a] - sn[b]) / de
        g = rot
        if had:
            g = series
        if g != g:
            g = G
        g = wp.min(wp.max(g, p.floor * G), G)
        if (ktn[a] > f8(0.0) or ktn[b] > f8(0.0)) and wp.abs(gs[r]) > f8(1e-15):
            g = wp.min(g, ft3 / wp.abs(gs[r]))
        Gp[r] = g
    # 10. back to the global axes
    sf = vec6d(sn[0], sn[1], sn[2], Gp[0] * gs[0], Gp[1] * gs[1], Gp[2] * gs[2])
    Dp = mat66d()
    for a in range(3):
        for b in range(3):
            Dp[a, b] = Sn[a, b]
        Dp[3 + a, 3 + a] = Gp[a]
    Tm = _strain_rotation(V)
    s6 = wp.transpose(Tm) * sf
    D6 = wp.transpose(Tm) * (Dp * Tm)
    for a in range(6):
        sig[i, a] = s6[a]
        for b in range(6):
            D[i, a, b] = D6[a, b]
    for d in range(3):
        kt_new[i, d] = ktn[d]
        kc_new[i, d] = kcn[d]
    newly = (not had) and ktn[2] > f8(0.0) and p.freeze == 0
    hn = 0
    if had or newly:
        hn = 1
    if p.freeze != 0:
        hn = has[i]
    has_new[i] = hn
    for r in range(3):
        for c in range(3):
            if p.freeze != 0 and had:
                frame_new[i, r, c] = frame[i, r, c]
            elif p.freeze != 0:
                frame_new[i, r, c] = frame[i, r, c]
            else:
                frame_new[i, r, c] = V[r, c]


# ------------------------------------------------------------------------------------------------ the host side
def supported(mat, consistent, tangent):
    """True where the device law gives what response_crack gives: a Cementitious2 with history, the secant matrix."""
    if consistent or tangent == "fd":
        return False
    if not isinstance(mat, c2.Cementitious2):
        return False
    return getattr(mat, "form", "sqrt") in ("sqrt", "compliance")


def params(mat, freeze, has_ft, spaced, has_xe, per_point=False):
    p = C2Params()
    p.E = float(mat.E)
    p.nu = float(mat.nu)
    p.ft = float(mat.ft)
    p.Gf = float(mat.Gf)
    p.Gf_crack = float(mat.Gf_crack if mat.Gf_crack is not None else mat.Gf)
    p.c1 = float(mat.c1)
    p.c2 = float(mat.c2)
    p.c_ts = float(mat.c_ts)
    p.sF = float(mat.sF)
    p.fc = float(mat.fc)
    p.fc0 = float(mat.fc0)
    p.eps_cp = float(mat.eps_cp)
    p.wd = float(mat.wd)
    p.fc_red = float(mat.fc_red) if mat.fc_red is not None else 0.0
    if mat.crush_at == "elastic":
        p.e_crush = float(mat.fc0 / mat.E)
    else:
        p.e_crush = float(mat.fc / mat.E + mat.eps_cp)
    p.kill = 1 if mat.crush_kills_tension else 0
    p.compliance = 1 if getattr(mat, "form", "sqrt") == "compliance" else 0
    p.spaced = 1 if spaced else 0
    p.has_ft = 1 if has_ft else 0
    p.has_xe = 1 if has_xe else 0
    p.freeze = 1 if freeze else 0
    p.floor = float(c2.SECANT_FLOOR)
    p.per_point = 1 if per_point else 0
    return p


class DeviceC2:
    """The law of one run on the device. ``T`` the elements; the element constants (the nodes Xe for the crack band) are put on the
    device once, the strengths and spacing ratios per element at every call (they are T numbers)."""

    def __init__(self, dev, T, Xe=None):
        self.dev = dev
        self.T = T
        self.Xe = None
        if Xe is not None:
            self.Xe = wp.array(np.ascontiguousarray(Xe, float), dtype=f8, device=dev)
        self.empty3 = wp.zeros((1, 1, 3), dtype=f8, device=dev)
        self.empty1 = wp.zeros(1, dtype=f8, device=dev)
        self.seconds = 0.0
        self.calls = 0

    def _up(self, a, dtype=f8):
        return wp.array(np.ascontiguousarray(a), dtype=dtype, device=self.dev)

    def response_crack(self, eps, mat, Lt, frame, has, kt, kc, freeze=False, ft=None, sr=None, want=True, Lt_pt=None, sc_pt=None):
        """cementitious2.response_crack(eps, mat, Lt, Lt, frame, has, kt, kc, freeze, ft, Xe, consistent=False, sr) on the device;
        eps (n, 6) with n = k T, the arrays per element (Lt, ft, sr) of length T. Returns the same six arrays on the host (D None when
        not wanted). ``Lt_pt`` (n,): the band of every point (band="point", 28 Nov 2026), stacked as eps, in place of Lt; ``sc_pt``
        (n,) the scale of the element's corners at every point (V_g / V_e)^(1/3) for the projected band."""
        t0 = time.time()
        n = len(eps)
        if n % self.T != 0:
            raise ValueError("gpu_c2: the points must be stacked point by point over all the elements")
        per_point = Lt_pt is not None
        p = params(mat, freeze, ft is not None, sr is not None, self.Xe is not None, per_point)
        if per_point and (len(Lt_pt) != n or (self.Xe is not None and (sc_pt is None or len(sc_pt) != n))):
            raise ValueError("gpu_c2: the band per point (Lt_pt) and the corner scale (sc_pt) are stacked as the strains")
        eps_d = self._up(np.asarray(eps, float))
        frame_d = self._up(np.asarray(frame, float))
        has_d = self._up(np.asarray(has).astype(np.int32), wp.int32)
        kt_d = self._up(np.asarray(kt, float))
        kc_d = self._up(np.asarray(kc, float))
        Lt_d = self._up(np.broadcast_to(np.asarray(Lt, float), (self.T,))) if not per_point else self.empty1
        ft_d = self._up(np.broadcast_to(np.asarray(ft, float), (self.T,))) if ft is not None else self.empty1
        sr_d = self._up(np.broadcast_to(np.asarray(sr, float), (self.T,))) if sr is not None else self.empty1
        Xe_d = self.Xe if self.Xe is not None else self.empty3
        Lpt_d = self._up(np.asarray(Lt_pt, float)) if per_point else self.empty1
        spt_d = self._up(np.asarray(sc_pt, float)) if (per_point and sc_pt is not None) else self.empty1
        sig = wp.zeros((n, 6), dtype=f8, device=self.dev)
        D = wp.zeros((n, 6, 6), dtype=f8, device=self.dev)
        ktn = wp.zeros((n, 3), dtype=f8, device=self.dev)
        kcn = wp.zeros((n, 3), dtype=f8, device=self.dev)
        frn = wp.zeros((n, 3, 3), dtype=f8, device=self.dev)
        hsn = wp.zeros(n, dtype=wp.int32, device=self.dev)
        wp.launch(_c2_k, dim=n, inputs=[eps_d, frame_d, has_d, kt_d, kc_d, Lt_d, ft_d, sr_d, Xe_d, self.T, p, Lpt_d, spt_d,
                                        sig, D, ktn, kcn, frn, hsn], device=self.dev)
        out = (sig.numpy(), D.numpy() if want else None, ktn.numpy(), kcn.numpy(), frn.numpy(), hsn.numpy().astype(bool))
        self.seconds += time.time() - t0
        self.calls += 1
        return out
