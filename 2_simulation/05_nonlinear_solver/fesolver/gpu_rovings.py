"""The embedded rovings (nonlinear.Reinforcement) on the device for the placement study of 24 Nov 2026 (FE_DEVICE_PLACE rovings:gpu):
the axial strain of every piece, its stress by the uniaxial law of Reinforcement.sigma / dsigma, the internal force (atomic adds) and
the stiffness k = A dsigma/de / L of the tangent, one thread per piece. The same formulas as the host code, the geometrically linear
case only (the device path runs without the geometric nonlinearity).

    dev = DeviceRovings(reinf, device)          # the pieces put on the device once
    dev.add(u_dev, f_dev)                       # f += sum_p A sigma(e_p) S_a t
    k = dev.stiff(u_dev)                        # (P,) on the device
"""
from __future__ import annotations

import numpy as np
import warp as wp

f8 = wp.float64


@wp.func
def _eps_max(e: f8, tp: f8, L: f8, E_r: f8, A: f8, has_tp: int) -> f8:
    """Reinforcement.eps_max: the strain itself in perfect bond, the band-chord value with the bond tp."""
    ep = wp.max(e, f8(0.0))
    if has_tp == 0:
        return ep
    chord = wp.sqrt(tp * L * ep / (E_r * A))
    return wp.min(ep, chord)


@wp.kernel
def _strain_k(fi: wp.array2d(dtype=wp.int32), fw: wp.array2d(dtype=f8), L: wp.array(dtype=f8), u: wp.array(dtype=f8),
              e: wp.array(dtype=f8)):
    """e_p = sum_j u[fi[p, j]] fw[p, j] / L_p (Reinforcement.strain, linear)."""
    p = wp.tid()
    s = f8(0.0)
    for j in range(fi.shape[1]):
        s += u[fi[p, j]] * fw[p, j]
    e[p] = s / L[p]


@wp.kernel
def _force_k(fi: wp.array2d(dtype=wp.int32), fw: wp.array2d(dtype=f8), L: wp.array(dtype=f8), A: wp.array(dtype=f8),
             broken: wp.array(dtype=wp.int32), u: wp.array(dtype=f8), E_r: f8, f_y: f8, eps_u: f8, residual: f8, tp: f8,
             has_tp: int, implicit: int, f: wp.array(dtype=f8)):
    """Reinforcement.add: the axial force A sigma(e) of piece p onto its tied dofs."""
    p = wp.tid()
    s = f8(0.0)
    for j in range(fi.shape[1]):
        s += u[fi[p, j]] * fw[p, j]
    e = s / L[p]
    em = _eps_max(e, tp, L[p], E_r, A[p], has_tp)
    sig = wp.clamp(E_r * em, f8(0.0), f_y)
    gone = broken[p] != 0
    if implicit != 0 and em > eps_u:
        gone = True
    if gone:
        sig = wp.clamp(residual * f_y + E_r * (em - eps_u), f8(0.0), residual * f_y)
    P = A[p] * sig
    for j in range(fi.shape[1]):
        wp.atomic_add(f, fi[p, j], P * fw[p, j])


@wp.kernel
def _stiff_k(fi: wp.array2d(dtype=wp.int32), fw: wp.array2d(dtype=f8), L: wp.array(dtype=f8), A: wp.array(dtype=f8),
             broken: wp.array(dtype=wp.int32), u: wp.array(dtype=f8), E_r: f8, f_y: f8, eps_y: f8, eps_u: f8, residual: f8,
             tp: f8, has_tp: int, implicit: int, comp_el: int, k: wp.array(dtype=f8)):
    """Reinforcement.stiff: k = A dsigma/de / L of piece p. ``comp_el`` 1: compression="elastic" (E_r on a piece at e <= 0; as the
    host, only without the band chord tp)."""
    p = wp.tid()
    s = f8(0.0)
    for j in range(fi.shape[1]):
        s += u[fi[p, j]] * fw[p, j]
    e = s / L[p]
    em = _eps_max(e, tp, L[p], E_r, A[p], has_tp)
    soft = f8(1e-3) * E_r
    d = soft
    if e > f8(0.0) and em < eps_y:
        d = E_r
        if has_tp != 0 and em < e:
            dch = f8(0.5) * wp.sqrt(tp * L[p] / (E_r * A[p] * wp.max(e, f8(1e-12))))
            d = E_r * dch
    if has_tp == 0 and comp_el != 0 and e <= f8(0.0):
        d = E_r
    gone = broken[p] != 0
    if implicit != 0 and em > eps_u:
        gone = True
    if gone:
        on_plateau = em >= eps_u
        low = em <= eps_u - residual * f_y / E_r
        if on_plateau or low:
            d = soft
        else:
            d = E_r
    k[p] = A[p] * d / L[p]


class DeviceRovings:
    """The pieces of one Reinforcement on the device; ``sync_broken`` after every commit of the host (the rupture state is committed
    on the host at converged steps, Reinforcement.commit, and copied here)."""

    def __init__(self, reinf, device):
        if getattr(reinf, "gnl", False):
            raise ValueError("gpu_rovings: the geometrically nonlinear rovings stay on the host")
        if getattr(reinf, "rupture_w", 0.0) > 0.0:
            raise ValueError("gpu_rovings: the gradual rupture (rupture_w > 0) stays on the host")
        # the options of nonlinear.Reinforcement of 28 Nov 2026 (user, 28 Nov 2026: "the whole simulation need to run on two versions,
        # complete on CPU or complete on GPU"): compression="elastic" in _stiff_k; bond="slip": the pieces carry the two slip dofs
        # of their ends in fi / fw (the same kernels), the bond springs are fesolver/gpu_members.DeviceBond
        if getattr(reinf, "compression", "soft") not in ("soft", "elastic"):
            raise ValueError(f"gpu_rovings: compression {reinf.compression!r}")
        self.r = reinf
        self.dev = device
        self.P = int(reinf.n_pieces)
        self.fi = wp.array(np.ascontiguousarray(reinf.fi, dtype=np.int32), dtype=wp.int32, device=device)
        self.fw = wp.array(np.ascontiguousarray(reinf.fw, dtype=np.float64), dtype=f8, device=device)
        self.L = wp.array(np.ascontiguousarray(reinf.L, dtype=np.float64), dtype=f8, device=device)
        self.A = wp.array(np.ascontiguousarray(reinf.A, dtype=np.float64), dtype=f8, device=device)
        self.broken = wp.zeros(self.P, dtype=wp.int32, device=device)
        self.e = wp.zeros(self.P, dtype=f8, device=device)
        self.k = wp.zeros(self.P, dtype=f8, device=device)
        self.sync_broken()

    def _consts(self):
        r = self.r
        tp = 0.0 if r.tp is None else float(r.tp)
        has_tp = 0 if r.tp is None else 1
        return tp, has_tp, 1 if r.implicit_rupture else 0

    def _comp_el(self):
        return 1 if getattr(self.r, "compression", "soft") == "elastic" else 0

    def sync_broken(self):
        wp.copy(self.broken, wp.array(np.asarray(self.r.broken, dtype=np.int32), dtype=wp.int32, device=self.dev))

    def strain(self, u):
        wp.launch(_strain_k, dim=self.P, inputs=[self.fi, self.fw, self.L, u, self.e], device=self.dev)
        return self.e

    def add(self, u, f):
        r = self.r
        tp, has_tp, imp = self._consts()
        wp.launch(_force_k, dim=self.P, inputs=[self.fi, self.fw, self.L, self.A, self.broken, u, f8(r.E_r), f8(r.f_y),
                                                f8(r.eps_u), f8(r.residual), f8(tp), has_tp, imp, f], device=self.dev)

    def stiff(self, u):
        r = self.r
        tp, has_tp, imp = self._consts()
        wp.launch(_stiff_k, dim=self.P, inputs=[self.fi, self.fw, self.L, self.A, self.broken, u, f8(r.E_r), f8(r.f_y),
                                                f8(r.eps_y), f8(r.eps_u), f8(r.residual), f8(tp), has_tp, imp, self._comp_el(),
                                                self.k],
                  device=self.dev)
        return self.k
