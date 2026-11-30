"""The point laws of fesolver/fe_kernels.py as NVIDIA Warp kernels (GPU plan D3, PhD/15_GPU_FEM/docs/nvidia_workflow.tex).

The same two algorithms in double precision (wp.float64), one thread per point:

* crack_strain: the 50-step bisection of the uniaxial split eps_n = f_t g(e_cr L_t)/E + e_cr of Cementitious2 on the Hordijk
  envelope, with the crack-spacing envelope of fesolver.spacing when a spacing ratio is given;
* m7_core: microplane M7 (Caner and Bazant 2013, Eqs. 11-32) up to the stress and the secant ratios of the 37 planes, the per-plane
  temporaries in local vectors of 37 entries.

The arithmetic follows fe_kernels.py operation by operation (the integer powers as the products numba makes of them), so both paths
agree to round-off (tests/test_warp_kernels.py, 1e-11). Selected by FE_KERNELS=warp (fe_kernels.BACKEND). The device is
FE_WARP_DEVICE: "cpu" (default; on macOS Warp runs on the CPU only, one thread for all the points) or "cuda" / "cuda:0" on an NVIDIA
GPU, the same code. A device that is not there falls back to the CPU with a message."""
import logging
import os
import numpy as np
import warp as wp

wp.config.log_level = logging.WARNING      # no banner and no line per module load
wp.set_module_options({"enable_backward": False})   # forward kernels only: no adjoints compiled
f8 = wp.float64
NPL = 37                                     # the microplanes of microplane.py (Bazant and Oh's 37-point formula)
vec37d = wp.types.vector(length=NPL, dtype=wp.float64)

_S1 = wp.constant(wp.float64(3.0))           # fesolver.spacing.C1, C2
_S2 = wp.constant(wp.float64(6.93))
_DEVICE = None


def device():
    """The Warp device of FE_WARP_DEVICE, initialised once."""
    global _DEVICE
    if _DEVICE is None:
        wp.init()
        want = os.environ.get("FE_WARP_DEVICE", "cpu")
        try:
            _DEVICE = wp.get_device(want)
        except Exception:
            print("warp_kernels: device %r not available, running on the CPU" % want)
            _DEVICE = wp.get_device("cpu")
    return _DEVICE


# ------------------------------------------------------------------ Cementitious2: the crack strain
@wp.func
def _g(x: f8, c1: f8, c2: f8):
    """The softening of Hordijk at x = w / w_c, x clipped to [0, 1]."""
    x = wp.min(wp.max(x, f8(0.0)), f8(1.0))
    t = c1 * x
    c = c1
    return (f8(1.0) + t * (t * t)) * wp.exp(-c2 * x) - x * (f8(1.0) + c * (c * c)) * wp.exp(-c2)


@wp.func
def _traction(w: f8, wc: f8, wcf: f8, sr: f8, c1: f8, c2: f8, c_ts: f8, spaced: int):
    """cementitious2.hordijk for one point: 1 at w <= 0, else the law (the spacing envelope when spaced), at c_ts or above."""
    if w <= f8(0.0):
        return f8(1.0)
    s = f8(0.0)
    if spaced != 0:
        s = wp.max(_g(w / wcf, _S1, _S2), sr * _g(sr * w / wc, _S1, _S2))
    else:
        if w >= wc:
            s = f8(0.0)
        else:
            s = _g(w / wc, c1, c2)
    return wp.max(s, c_ts)


@wp.kernel
def _crack_strain_k(eps_n: wp.array(dtype=f8), ft: wp.array(dtype=f8), Lt: wp.array(dtype=f8), sr: wp.array(dtype=f8),
                    E: f8, Gf: f8, Gf_crack: f8, c1: f8, c2: f8, c_ts: f8, spaced: int, out: wp.array(dtype=f8)):
    i = wp.tid()
    e = eps_n[i]
    f = ft[i]
    if not (E * e > f):
        out[i] = f8(0.0)
        return
    wc = f8(5.14) * Gf / f
    wcf = wc
    s_r = f8(1.0)
    if spaced != 0:
        wcf = wc * Gf_crack / Gf
        s_r = sr[i]
    L = Lt[i]
    lo = f8(0.0)
    hi = wp.max(e, wc / wp.max(L, f8(1e-30)))
    for _ in range(50):
        mid = f8(0.5) * (lo + hi)
        g = f * _traction(mid * L, wc, wcf, s_r, c1, c2, c_ts, spaced) / E + mid - e
        if g > f8(0.0):
            hi = mid
        else:
            lo = mid
    out[i] = f8(0.5) * (lo + hi)


def _in(a, dev):
    """A float64 Warp array on the device: the numpy memory itself on the CPU, a copy on a GPU."""
    a = np.ascontiguousarray(a, dtype=np.float64)
    return wp.array(a, dtype=f8, device=dev, copy=not dev.is_cpu)


def crack_strain(eps_n, ft, Lt, E, Gf, Gf_crack, c1, c2, c_ts, sr, spaced):
    """fe_kernels.crack_strain on the Warp device, the same arguments and result."""
    dev = device(); n = eps_n.shape[0]
    out = wp.zeros(n, dtype=f8, device=dev)
    if n:
        wp.launch(_crack_strain_k, dim=n, device=dev, inputs=[_in(eps_n, dev), _in(ft, dev), _in(Lt, dev), _in(sr, dev), f8(E), f8(Gf), f8(Gf_crack),
                                                              f8(c1), f8(c2), f8(c_ts), int(bool(spaced))], outputs=[out])
    return np.array(out.numpy(), copy=True) if not dev.is_cpu else out.numpy()


# ------------------------------------------------------------------ M7: the microplane core
@wp.kernel
def _m7_k(eps: wp.array2d(dtype=f8), eps0: wp.array2d(dtype=f8), sN0: wp.array2d(dtype=f8), sL0: wp.array2d(dtype=f8), sM0: wp.array2d(dtype=f8),
          eNp0: wp.array2d(dtype=f8), eNn0: wp.array2d(dtype=f8), sV0: wp.array(dtype=f8), zeta0: wp.array(dtype=f8),
          k1a: wp.array(dtype=f8), c17a: wp.array(dtype=f8), ratio: wp.array(dtype=f8), ftf: wp.array(dtype=f8),
          PN: wp.array2d(dtype=f8), PL: wp.array2d(dtype=f8), PM: wp.array2d(dtype=f8), W: wp.array(dtype=f8), c: wp.array(dtype=f8), scaled: int,
          sig: wp.array2d(dtype=f8), sN: wp.array2d(dtype=f8), sL: wp.array2d(dtype=f8), sM: wp.array2d(dtype=f8), eNp: wp.array2d(dtype=f8),
          eNn: wp.array2d(dtype=f8), sV: wp.array(dtype=f8), zeta: wp.array(dtype=f8), rN: wp.array2d(dtype=f8), rT: wp.array2d(dtype=f8)):
    i = wp.tid()
    E = c[0]
    EN0 = c[1]
    ET = c[2]
    k2 = c[3]
    k3 = c[4]
    k4 = c[5]
    k5 = c[6]
    c1 = c[7]
    c2 = c[8]
    c3 = c[9]
    c4 = c[10]
    c5 = c[11]
    c6 = c[12]
    c7 = c[13]
    c8 = c[14]
    c9 = c[15]
    c10 = c[16]
    c11 = c[17]
    c12 = c[18]
    c13 = c[19]
    c14 = c[20]
    c15 = c[21]
    c16 = c[22]
    c18 = c[24]
    c19 = c[25]
    c20 = c[26]
    c21 = c[27]
    fc0 = c[28]
    E0 = c[29]
    fc = c[30]
    c_ts = c[31]
    floor = c[32]
    k1 = k1a[i]
    gamma0 = fc0 / E0 - fc / E
    eN = vec37d()
    eL = vec37d()
    eM = vec37d()
    dN = vec37d()
    dL = vec37d()
    dM = vec37d()
    ENd = vec37d()
    sNe = vec37d()
    for p in range(NPL):
        a = f8(0.0)
        b = f8(0.0)
        d = f8(0.0)
        da = f8(0.0)
        db = f8(0.0)
        dd = f8(0.0)
        for j in range(6):
            de = eps[i, j] - eps0[i, j]
            a = a + eps[i, j] * PN[p, j]
            b = b + eps[i, j] * PL[p, j]
            d = d + eps[i, j] * PM[p, j]
            da = da + de * PN[p, j]
            db = db + de * PL[p, j]
            dd = dd + de * PM[p, j]
        eN[p] = a
        eL[p] = b
        eM[p] = d
        dN[p] = da
        dL[p] = db
        dM[p] = dd
    eV0 = (eps0[i, 0] + eps0[i, 1] + eps0[i, 2]) / f8(3.0)
    dV = ((eps[i, 0] - eps0[i, 0]) + (eps[i, 1] - eps0[i, 1]) + (eps[i, 2] - eps0[i, 2])) / f8(3.0)
    eV = eV0 + dV
    s0v = sV0[i]
    eps_e = wp.max(-s0v / EN0, f8(0.0))
    emax = eN[0]
    emin = eN[0]
    for p in range(1, NPL):
        emax = wp.max(emax, eN[p])
        emin = wp.min(emin, eN[p])
    dpr = emax - emin
    alpha = k5 / (f8(1.0) + wp.min(wp.max(-s0v, f8(0.0)), c21) / EN0) * wp.pow(dpr / k1, c20) + k4
    sVb = -E * k1 * k3 * wp.exp(-eV / (k1 * alpha))
    gamma1 = wp.exp(gamma0) * wp.tanh(c9 * wp.max(-eV, f8(0.0)) / k1)
    beta2 = c5 * gamma1 + c7
    beta3 = c6 * gamma1 + c8
    z40 = f8(40.0) * zeta0[i]
    z2 = z40 * z40
    fz = f8(1.0) / (f8(1.0) + z2 + z2 * z2)
    beta1 = (-c1 + c17a[i] * wp.exp(-c19 * wp.max(-s0v - c18, f8(0.0)) / EN0)) * ftf[i]
    e_peak = beta1 * c2 * k1
    e_soft = c4 * eps_e + k1 * c3
    fstar = E * k1 * beta1
    sv = f8(0.0)
    bulk = f8(0.0)
    dsv = f8(0.0)
    for p in range(NPL):
        s_old = sN0[i, p]
        if s_old > f8(0.0):                  # only the branch that is used is evaluated, as fe_kernels.m7_core
            if s_old > EN0 * eN[p] and s_old * dN[p] < f8(0.0):
                ENd[p] = EN0
            else:
                ENd[p] = EN0 * fz * wp.exp(-c13 * eNp0[i, p])
        else:
            ENd[p] = EN0 * (wp.exp(-c14 * wp.abs(eNn0[i, p]) / (f8(1.0) + c15 * eps_e)) + c16 * eps_e)
        sNe[p] = s_old + ENd[p] * dN[p]
        x = wp.max(eN[p] - e_peak, f8(0.0))
        sb = fstar
        if x > f8(0.0):
            sb = fstar * wp.exp(-x / e_soft)
        if scaled != 0:
            for _ in range(3):
                x = wp.max((eN[p] - sb / EN0) * ratio[i] + sb / EN0 - e_peak, f8(0.0))
                if x > f8(0.0):
                    sb = fstar * wp.exp(-x / e_soft)
                else:
                    sb = fstar * f8(1.0)
        if c_ts > f8(0.0):
            sb = wp.max(sb, c_ts * fstar)
        q = wp.max(-(eN[p] - eV), f8(0.0)) / (k1 * beta2)
        sDb = -E * (k1 * beta3) / (f8(1.0) + q * q)
        lower = sVb + sDb
        s = wp.max(wp.min(sNe[p], sb), lower)
        sN[i, p] = s
        if sNe[p] > sb:
            eNp[i, p] = eN[p]
        else:
            eNp[i, p] = eNp0[i, p]
        if sNe[p] < lower:
            eNn[i, p] = eN[p]
        else:
            eNn[i, p] = eNn0[i, p]
        sv = sv + s * W[p]
        bulk = bulk + ENd[p] * W[p]
        ds = s - s_old                       # the change of the plane stress; ENd dN where it stays elastic (fe_kernels.m7_core, 23 Nov 2026)
        if s == sNe[p]:
            ds = ENd[p] * dN[p]
        dsv = dsv + ds * W[p]
    sv = sv / f8(3.0)
    bulk = bulk / f8(3.0)
    dsv = dsv / f8(3.0)
    sV[i] = sv
    dz = f8(0.0)
    if s0v > f8(0.0) and sv > f8(0.0):
        dz = wp.abs(dV - dsv / wp.max(bulk, f8(1e-30)))
    zeta[i] = zeta0[i] + dz
    s0 = k1 * k2 * ET
    sNhat = ET * wp.max(k1 * c11 - c12 * wp.max(eV, f8(0.0)), f8(0.0))
    g0 = f8(0.0)
    g1 = f8(0.0)
    g2 = f8(0.0)
    g3 = f8(0.0)
    g4 = f8(0.0)
    g5 = f8(0.0)
    for p in range(NPL):
        s = sN[i, p]
        sTb = f8(0.0)
        if s <= f8(0.0):
            sTb = f8(1.0) / (f8(1.0) / wp.max(c10 * wp.max(sNhat - s, f8(0.0)), f8(1e-30)) + f8(1.0) / s0)
        else:
            sTb = f8(1.0) / (f8(1.0) / wp.max(c10 * sNhat, f8(1e-30)) + f8(1.0) / s0)
        sLe = sL0[i, p] + ET * dL[p]
        sMe = sM0[i, p] + ET * dM[p]
        sTe = wp.sqrt(sLe * sLe + sMe * sMe)
        sT = wp.min(sTb, sTe)
        scale = f8(0.0)
        if sTe > f8(1e-30):
            scale = sT / wp.max(sTe, f8(1e-30))
        sl = sLe * scale
        sm = sMe * scale
        sL[i, p] = sl
        sM[i, p] = sm
        ws = s * W[p]
        wl = sl * W[p]
        wm = sm * W[p]
        g0 = g0 + (ws * PN[p, 0] + wl * PL[p, 0] + wm * PM[p, 0])
        g1 = g1 + (ws * PN[p, 1] + wl * PL[p, 1] + wm * PM[p, 1])
        g2 = g2 + (ws * PN[p, 2] + wl * PL[p, 2] + wm * PM[p, 2])
        g3 = g3 + (ws * PN[p, 3] + wl * PL[p, 3] + wm * PM[p, 3])
        g4 = g4 + (ws * PN[p, 4] + wl * PL[p, 4] + wm * PM[p, 4])
        g5 = g5 + (ws * PN[p, 5] + wl * PL[p, 5] + wm * PM[p, 5])
        r = f8(1.0)
        if wp.abs(eN[p]) > f8(1e-14) and s * eN[p] > f8(0.0):
            r = s / (EN0 * eN[p])
        if wp.isnan(r):
            r = f8(1.0)
        rN[i, p] = wp.min(wp.max(r, floor), f8(1.0))
        eT = wp.sqrt(eL[p] * eL[p] + eM[p] * eM[p])
        r = f8(1.0)
        if eT > f8(1e-14):
            r = sT / (ET * eT)
        if wp.isnan(r):
            r = f8(1.0)
        rT[i, p] = wp.min(wp.max(r, floor), f8(1.0))
    sig[i, 0] = g0
    sig[i, 1] = g1
    sig[i, 2] = g2
    sig[i, 3] = g3
    sig[i, 4] = g4
    sig[i, 5] = g5


_CONST = {}


def _const(a, dev):
    """The plane tables (PN, PL, PM, W) on the device, uploaded once."""
    key = (id(a), str(dev))
    if key not in _CONST:
        _CONST[key] = (a, _in(a, dev))
    return _CONST[key][1]


def m7_core(eps, eps0, sN0, sL0, sM0, eNp0, eNn0, sV0, zeta0, k1, c17, ratio, ftf, PN, PL, PM, W, c, scaled):
    """fe_kernels.m7_core on the Warp device: the same arguments and the same ten results."""
    dev = device(); n, NP = eps.shape[0], PN.shape[0]
    assert NP == NPL, "warp_kernels.m7_core is built for the 37 microplanes"
    out2 = [wp.zeros((n, k), dtype=f8, device=dev) for k in (6, NP, NP, NP, NP, NP)]
    out1 = [wp.zeros(n, dtype=f8, device=dev) for _ in range(2)]
    outr = [wp.zeros((n, NP), dtype=f8, device=dev) for _ in range(2)]
    if n:
        ins = [_in(a, dev) for a in (eps, eps0, sN0, sL0, sM0, eNp0, eNn0, sV0, zeta0, k1, c17, ratio, ftf)]
        ins += [_const(a, dev) for a in (PN, PL, PM, W)] + [_in(c, dev), int(bool(scaled))]
        wp.launch(_m7_k, dim=n, device=dev, inputs=ins, outputs=out2 + out1 + outr)
    res = out2 + out1 + outr                 # sig, sN, sL, sM, eN_pos, eN_neg, sV, zeta, rN, rT
    return tuple(r.numpy() if dev.is_cpu else np.array(r.numpy(), copy=True) for r in res)
