"""The compiled parts of the nonlinear coupon runs (user, 9 Nov 2026: "improve the performance of the cem2 and m7, like you did with the MDO").

The profile of a bending coupon put 90 % of the time in the point laws, called on 160 elements at a time: the 50-step bisection of the
crack strain of Cementitious2 (1.6 million calls of the Hordijk law in 6 mm of deflection) and the three-operand einsums of both laws.
The algorithms stay as they are. crack_strain() is the same bisection, the same 50 steps and the same arithmetic, compiled with numba;
the einsums become batched matrix products in cementitious2.py and microplane.py; nonlinear.internal_and_tangent evaluates all the
points of a fibre in one call of the law instead of one call per point.

FAST: False with the environment variable FE_KERNELS=reference, the code of before, kept for the checks of outputs/kernel_speed.py."""
import os
import numpy as np
import numba
from numba import njit, prange

FAST = os.environ.get("FE_KERNELS", "fast") != "reference"
THREADS = int(os.environ.get("FE_THREADS", "4"))    # the points of a call over this many cores; a job runs its two coupons side by side
numba.set_num_threads(max(1, min(THREADS, numba.config.NUMBA_NUM_THREADS)))

_S1, _S2 = 3.0, 6.93                    # fesolver.spacing.C1, C2


@njit(cache=True, inline="always")
def _g(x, c1, c2):
    """The softening of Hordijk at x = w / w_c, x clipped to [0, 1]."""
    x = min(max(x, 0.0), 1.0)
    return (1.0 + (c1 * x) ** 3) * np.exp(-c2 * x) - x * (1.0 + c1 ** 3) * np.exp(-c2)


@njit(cache=True, inline="always")
def _traction(w, wc, wcf, sr, c1, c2, c_ts, spaced):
    """cementitious2.hordijk for one point: 1 at w <= 0, else the law (with the spacing envelope of fesolver.spacing when spaced), at c_ts or above."""
    if w <= 0.0:
        return 1.0
    if spaced:
        s = max(_g(w / wcf, _S1, _S2), sr * _g(sr * w / wc, _S1, _S2))
    else:
        s = 0.0 if w >= wc else _g(w / wc, c1, c2)
    return max(s, c_ts)


@njit(cache=True)
def crack_strain(eps_n, ft, Lt, E, Gf, Gf_crack, c1, c2, c_ts, sr, spaced):
    """cementitious2.crack_strain point by point: the bisection of eps_n = f_t g(e_cr L_t)/E + e_cr, 50 halvings of [0, max(eps_n, w_c/L_t)]."""
    n = eps_n.shape[0]; out = np.zeros(n)
    for i in range(n):
        if not E * eps_n[i] > ft[i]:
            continue
        wc = 5.14 * Gf / ft[i]; wcf = wc * Gf_crack / Gf if spaced else wc
        lo = 0.0; hi = max(eps_n[i], wc / max(Lt[i], 1e-30))
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            g = ft[i] * _traction(mid * Lt[i], wc, wcf, sr[i] if spaced else 1.0, c1, c2, c_ts, spaced) / E + mid - eps_n[i]
            if g > 0.0:
                hi = mid
            else:
                lo = mid
        out[i] = 0.5 * (lo + hi)
    return out


def tiled(mat, T, k):
    """A shallow copy of the material whose per-element arrays (first axis T) repeat k times, for k points of every element in one call."""
    import copy
    if k == 1:
        return mat
    m = copy.copy(mat)
    for a, v in vars(mat).items():
        if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == T:
            setattr(m, a, np.concatenate([v] * k, axis=0))
    return m


@njit(cache=True, parallel=True)
def m7_core(eps, eps0, sN0, sL0, sM0, eNp0, eNn0, sV0, zeta0, k1, c17, ratio, ftf, PN, PL, PM, W, c, scaled):
    """microplane.response_m7 up to the stress and the secant ratios, point by point and plane by plane, the same formulas (Caner and
    Bazant 2013, Eqs. 11-32). c: E, E_N0, E_T, k2, k3, k4, k5, c1 ... c21, fc0, E0, fc, c_ts, floor (the order of _M7_C).
    ratio: h / h0 per point when scaled (the crack band affinity). Returns sig, sN, sL, sM, eN_pos, eN_neg, sV, zeta, rN, rT."""
    E, EN0, ET, k2, k3, k4, k5 = c[0], c[1], c[2], c[3], c[4], c[5], c[6]
    c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15, c16, c17_, c18, c19, c20, c21 = c[7:28]
    fc0, E0, fc, c_ts, floor = c[28], c[29], c[30], c[31], c[32]
    n, NP = eps.shape[0], PN.shape[0]
    sig = np.zeros((n, 6)); sN = np.empty((n, NP)); sL = np.empty((n, NP)); sM = np.empty((n, NP)); eNp = np.empty((n, NP)); eNn = np.empty((n, NP))
    sV = np.empty(n); zeta = np.empty(n); rN = np.empty((n, NP)); rT = np.empty((n, NP))
    eN_ = np.empty((n, NP)); eL_ = np.empty((n, NP)); eM_ = np.empty((n, NP)); dN_ = np.empty((n, NP)); dL_ = np.empty((n, NP)); dM_ = np.empty((n, NP))
    ENd_ = np.empty((n, NP)); sNe_ = np.empty((n, NP))
    gamma0 = fc0 / E0 - fc / E
    for i in prange(n):                            # the points are independent: the same numbers on any number of threads
        eN = eN_[i]; eL = eL_[i]; eM = eM_[i]; dN = dN_[i]; dL = dL_[i]; dM = dM_[i]; ENd = ENd_[i]; sNe = sNe_[i]
        for p in range(NP):
            a = 0.0; b = 0.0; d = 0.0; da = 0.0; db = 0.0; dd = 0.0
            for j in range(6):
                de = eps[i, j] - eps0[i, j]
                a += eps[i, j] * PN[p, j]; b += eps[i, j] * PL[p, j]; d += eps[i, j] * PM[p, j]
                da += de * PN[p, j]; db += de * PL[p, j]; dd += de * PM[p, j]
            eN[p] = a; eL[p] = b; eM[p] = d; dN[p] = da; dL[p] = db; dM[p] = dd
        eV0 = (eps0[i, 0] + eps0[i, 1] + eps0[i, 2]) / 3.0
        dV = ((eps[i, 0] - eps0[i, 0]) + (eps[i, 1] - eps0[i, 1]) + (eps[i, 2] - eps0[i, 2])) / 3.0
        eV = eV0 + dV
        s0v = sV0[i]; eps_e = max(-s0v / EN0, 0.0)
        dpr = eN.max() - eN.min()
        alpha = k5 / (1.0 + min(max(-s0v, 0.0), c21) / EN0) * (dpr / k1[i]) ** c20 + k4
        sVb = -E * k1[i] * k3 * np.exp(-eV / (k1[i] * alpha))
        gamma1 = np.exp(gamma0) * np.tanh(c9 * max(-eV, 0.0) / k1[i])
        beta2 = c5 * gamma1 + c7; beta3 = c6 * gamma1 + c8
        z40 = 40.0 * zeta0[i]; fz = 1.0 / (1.0 + z40 ** 2 + z40 ** 4)
        beta1 = (-c1 + c17[i] * np.exp(-c19 * max(-s0v - c18, 0.0) / EN0)) * ftf[i]
        e_peak = beta1 * c2 * k1[i]; e_soft = c4 * eps_e + k1[i] * c3; fstar = E * k1[i] * beta1
        sv = 0.0; bulk = 0.0; dsv = 0.0
        for p in range(NP):
            s_old = sN0[i, p]
            if s_old > 0.0:                        # only the branch that is used is evaluated; exp(-0) = 1 exactly, so a plane below its peak skips it
                if s_old > EN0 * eN[p] and s_old * dN[p] < 0.0:
                    ENd[p] = EN0
                else:
                    ENd[p] = EN0 * fz * np.exp(-c13 * eNp0[i, p])
            else:
                ENd[p] = EN0 * (np.exp(-c14 * abs(eNn0[i, p]) / (1.0 + c15 * eps_e)) + c16 * eps_e)
            sNe[p] = s_old + ENd[p] * dN[p]
            x = max(eN[p] - e_peak, 0.0); sb = fstar * (np.exp(-x / e_soft) if x > 0.0 else 1.0)
            if scaled:
                for _ in range(3):
                    x = max((eN[p] - sb / EN0) * ratio[i] + sb / EN0 - e_peak, 0.0); sb = fstar * (np.exp(-x / e_soft) if x > 0.0 else 1.0)
            if c_ts > 0.0:
                sb = max(sb, c_ts * fstar)
            sDb = -E * (k1[i] * beta3) / (1.0 + (max(-(eN[p] - eV), 0.0) / (k1[i] * beta2)) ** 2)
            lower = sVb + sDb
            s = max(min(sNe[p], sb), lower)
            sN[i, p] = s
            eNp[i, p] = eN[p] if sNe[p] > sb else eNp0[i, p]
            eNn[i, p] = eN[p] if sNe[p] < lower else eNn0[i, p]
            sv += s * W[p]; bulk += ENd[p] * W[p]
            # the change of the plane stress: ENd dN where it stays elastic (s is sNe = s_old + ENd dN), so the volumetric change has no
            # difference of two nearly equal stresses: with zeta large, bulk ~ 1e-16 EN0 and (sv - s0v) / bulk was rounding noise / ~0
            # (the CPU and the GPU gave different noise). The same number in exact arithmetic (user, 23 Nov 2026: "the GPU should be good
            # for results also, fix it")
            ds = ENd[p] * dN[p] if s == sNe[p] else s - s_old
            dsv += ds * W[p]
        sv /= 3.0; bulk /= 3.0; dsv /= 3.0; sV[i] = sv
        dz = abs(dV - dsv / max(bulk, 1e-30)) if (s0v > 0.0 and sv > 0.0) else 0.0
        zeta[i] = zeta0[i] + dz
        s0 = k1[i] * k2 * ET
        sNhat = ET * max(k1[i] * c11 - c12 * max(eV, 0.0), 0.0)
        for p in range(NP):
            s = sN[i, p]
            if s <= 0.0:
                sTb = 1.0 / (1.0 / max(c10 * max(sNhat - s, 0.0), 1e-30) + 1.0 / s0)
            else:
                sTb = 1.0 / (1.0 / max(c10 * sNhat, 1e-30) + 1.0 / s0)
            sLe = sL0[i, p] + ET * dL[p]; sMe = sM0[i, p] + ET * dM[p]
            sTe = np.sqrt(sLe ** 2 + sMe ** 2); sT = min(sTb, sTe)
            scale = sT / max(sTe, 1e-30) if sTe > 1e-30 else 0.0
            sL[i, p] = sLe * scale; sM[i, p] = sMe * scale
            for j in range(6):
                sig[i, j] += (s * W[p]) * PN[p, j] + (sL[i, p] * W[p]) * PL[p, j] + (sM[i, p] * W[p]) * PM[p, j]
            r = s / (EN0 * eN[p]) if (abs(eN[p]) > 1e-14 and s * eN[p] > 0.0) else 1.0
            r = 1.0 if np.isnan(r) else r
            rN[i, p] = min(max(r, floor), 1.0)
            eT = np.sqrt(eL[p] ** 2 + eM[p] ** 2)
            r = sT / (ET * eT) if eT > 1e-14 else 1.0
            r = 1.0 if np.isnan(r) else r
            rT[i, p] = min(max(r, floor), 1.0)
    return sig, sN, sL, sM, eNp, eNn, sV, zeta, rN, rT


# ------------------------------------------------------------------ the Warp backend (GPU plan D3), an addition behind a switch
# FE_KERNELS=warp: crack_strain and m7_core above stay as they are (crack_strain_numba, m7_core_numba); the names the laws call are bound
# to the same algorithms as NVIDIA Warp kernels (fesolver/warp_kernels.py, device FE_WARP_DEVICE, "cpu" by default). Unset or "fast":
# numba, as before; "reference": the NumPy code of before, as before.
crack_strain_numba, m7_core_numba = crack_strain, m7_core
BACKEND = "numba"


def use(backend):
    """Bind crack_strain and m7_core to 'numba' (the default) or 'warp'; FE_KERNELS=warp does it at import."""
    global crack_strain, m7_core, BACKEND
    if backend == "warp":
        from . import warp_kernels as _wk
        crack_strain, m7_core = _wk.crack_strain, _wk.m7_core
    elif backend == "numba":
        crack_strain, m7_core = crack_strain_numba, m7_core_numba
    else:
        raise ValueError("backend 'numba' or 'warp', not %r" % backend)
    BACKEND = backend


if os.environ.get("FE_KERNELS") == "warp":
    use("warp")
