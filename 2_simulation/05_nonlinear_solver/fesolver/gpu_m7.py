"""Microplane M7 on the device: stage 3 of FE_DEVICE=gpu (user, 23 Nov 2026: "You need to optimize the whole solver and structure to run
only on GPU"). Stage 2 put the Cementitious2 law on the device (fesolver/gpu_c2.py); this file does the same for M7.

The law is microplane.response_m7 on its compiled path (fe_kernels.m7_core), with the secant matrix, written for one point per thread:

 1. warp_kernels._m7_k, the M7 kernel that FE_KERNELS=warp already uses (and that agrees with fe_kernels.m7_core to round-off,
    tests/test_warp_kernels.py and the zeta fix of 23 Nov 2026): the microplane strains, the volumetric, deviatoric, tensile and
    frictional boundaries, the stresses of the 37 planes, the stress tensor, the history (sN, sL, sM, eN_pos, eN_neg, sV, zeta) and
    the secant ratios rN, rT of every plane;
 2. _m7_secant_k (this file): the secant matrix D = sum_p (rN_p E_N0) w_p N_p (x) N_p + sum_p (rT_p E_T) w_p (M_p (x) M_p + L_p (x) L_p),
    the same two sums as microplane.response_m7 makes with its tables _WNN and _WTT. The ratios rN, rT stay on the device.

Not here (the CPU law stays in use for them, supported() says no): the compression envelope (cap_fc), the spacing law of the tension
coupons (sr_elem with ts_ft), and a material whose constants other than k1, c17, h0 and ft_factor vary per point (the uncompiled path of
response_m7). Every array is float64; the results agree with the CPU law to round-off (tests/test_gpu_m7.py)."""
from __future__ import annotations

import time

import numpy as np
import warp as wp

from . import microplane as mpl
from . import warp_kernels as wk

f8 = wp.float64
NPL = mpl.NP                                 # the 37 microplanes


# ------------------------------------------------------------------------------------------------ kernel
@wp.kernel
def _m7_secant_k(rN: wp.array2d(dtype=f8), rT: wp.array2d(dtype=f8), WNN: wp.array2d(dtype=f8), WTT: wp.array2d(dtype=f8),
                 EN0: f8, ET: f8, D: wp.array3d(dtype=f8)):
    """One thread per (point, entry of D): the two sums over the planes, then their sum (the order of microplane.response_m7)."""
    i, ab = wp.tid()
    a = ab // 6
    b = ab - 6 * a
    sum_n = f8(0.0)
    sum_t = f8(0.0)
    for p in range(NPL):
        sum_n = sum_n + (rN[i, p] * EN0) * WNN[p, ab]
        sum_t = sum_t + (rT[i, p] * ET) * WTT[p, ab]
    D[i, a, b] = sum_n + sum_t


# ------------------------------------------------------------------------------------------------ the host side
def supported(mat):
    """True where the device law gives what microplane.response_m7 gives: an M7 on the compiled path, without the compression
    envelope and without the spacing law."""
    if not isinstance(mat, mpl.M7):
        return False
    if mat.cap_fc is not None:
        return False
    if getattr(mat, "sr_elem", None) is not None and mat.ts_ft is not None:
        return False
    for name in mpl._M7_C:
        if name == "c17":
            continue
        if np.ndim(getattr(mat, name)) != 0:
            return False
    return True


class DeviceM7:
    """The M7 law of one run on the device. The plane tables are put on the device once."""

    def __init__(self, dev):
        self.dev = dev
        self.PN = self._up(mpl.PN)
        self.PL = self._up(mpl.PL)
        self.PM = self._up(mpl.PM)
        self.W = self._up(mpl.WEIGHTS)
        self.WNN = self._up(mpl._WNN)
        self.WTT = self._up(mpl._WTT)
        self.seconds = 0.0
        self.calls = 0

    def _up(self, a):
        return wp.array(np.ascontiguousarray(a, dtype=np.float64), dtype=f8, device=self.dev)

    def _per_point(self, value, n):
        """A number or an array of n numbers as n numbers on the device."""
        return self._up(np.broadcast_to(np.asarray(value, float), (n,)))

    def response_m7(self, eps, state, mat, h=None, want_D=True):
        """microplane.response_m7(eps, state, mat, h, want_D) on the device, for a material that supported() accepts: the stress (n, 6),
        the secant matrix (n, 6, 6) or None, and the new history, all on the host."""
        t0 = time.time()
        eps = np.asarray(eps, float)
        n = len(eps)
        E = float(mat.E)
        EN0 = float(mat.EN)
        ET = float(mat.ET)
        # the constants of fe_kernels.m7_core after E, E_N0, E_T, c17 as a placeholder (it goes per point), as in response_m7
        consts = []
        for name in mpl._M7_C:
            if name == "c17":
                consts.append(0.0)
            else:
                consts.append(float(getattr(mat, name)))
        cc = np.array([E, EN0, ET] + consts, float)
        scaled = mat.h0 is not None and h is not None
        if scaled:
            ratio = np.asarray(h, float) / np.asarray(mat.h0, float)
        else:
            ratio = 1.0
        if mat.ft_factor is None:
            ftf = 1.0
        else:
            ftf = mat.ft_factor
        # inputs
        eps_d = self._up(eps)
        eps0_d = self._up(state["eps0"])
        sN0_d = self._up(state["sN"])
        sL0_d = self._up(state["sL"])
        sM0_d = self._up(state["sM"])
        eNp0_d = self._up(state["eN_pos"])
        eNn0_d = self._up(state["eN_neg"])
        sV0_d = self._up(state["sV"])
        zeta0_d = self._up(state["zeta"])
        k1_d = self._per_point(mat.k1, n)
        c17_d = self._per_point(mat.c17, n)
        ratio_d = self._per_point(ratio, n)
        ftf_d = self._per_point(ftf, n)
        cc_d = self._up(cc)
        # outputs
        sig = wp.zeros((n, 6), dtype=f8, device=self.dev)
        sN = wp.zeros((n, NPL), dtype=f8, device=self.dev)
        sL = wp.zeros((n, NPL), dtype=f8, device=self.dev)
        sM = wp.zeros((n, NPL), dtype=f8, device=self.dev)
        eNp = wp.zeros((n, NPL), dtype=f8, device=self.dev)
        eNn = wp.zeros((n, NPL), dtype=f8, device=self.dev)
        sV = wp.zeros(n, dtype=f8, device=self.dev)
        zeta = wp.zeros(n, dtype=f8, device=self.dev)
        rN = wp.zeros((n, NPL), dtype=f8, device=self.dev)
        rT = wp.zeros((n, NPL), dtype=f8, device=self.dev)
        if n:
            wp.launch(wk._m7_k, dim=n, device=self.dev,
                      inputs=[eps_d, eps0_d, sN0_d, sL0_d, sM0_d, eNp0_d, eNn0_d, sV0_d, zeta0_d, k1_d, c17_d, ratio_d, ftf_d,
                              self.PN, self.PL, self.PM, self.W, cc_d, int(bool(scaled))],
                      outputs=[sig, sN, sL, sM, eNp, eNn, sV, zeta, rN, rT])
        D_host = None
        if want_D:
            D = wp.zeros((n, 6, 6), dtype=f8, device=self.dev)
            if n:
                wp.launch(_m7_secant_k, dim=(n, 36), device=self.dev, inputs=[rN, rT, self.WNN, self.WTT, f8(EN0), f8(ET)], outputs=[D])
            D_host = D.numpy()
        new = dict(eps0=eps.copy(), sN=sN.numpy(), sL=sL.numpy(), sM=sM.numpy(), eN_pos=eNp.numpy(), eN_neg=eNn.numpy(),
                   sV=sV.numpy(), zeta=zeta.numpy())
        if "e3" in state:                     # the envelope is off here, so its strains stay as they were (as response_m7)
            new["e3"] = state["e3"]
            new["e1"] = state["e1"]
        sig_host = sig.numpy()
        self.seconds += time.time() - t0
        self.calls += 1
        return sig_host, D_host, new
