"""The members of nonlinear.solve beside the concrete and the roving pieces, on the device (FE_DEVICE=gpu; user, 28 Nov 2026: "the
whole simulation need to run on two versions, complete on CPU or complete on GPU"):

    DeviceBond    the bond springs of the bond-slip rovings (nonlinear.BondMember, Reinforcement bond="slip"): one row per roving node
                  on its slip dof, the force l T(s) and the stiffness l dT/ds of nonlinear.BondLaw (the multilinear envelope, the
                  elastic unloading with k0 from the plastic slip s_p, the largest slip s_hist), one thread per roving node
    DeviceRows    the one-sided rows: nonlinear.Unilateral (interface rows of the node-to-surface joint, bearing, supports, the beam
                  load) and joint_matched.MatchedContact (the augmented Lagrangian of the matched joint): the overlap
                  p = sum_a v_a . u_a - g0, the force, the stiffness of the row, and the Uzawa update of the multipliers, one thread
                  per row, the forces by atomic adds
    DeviceLinear  the linear members (the constant matrix Kx of the bolts, plates, k_theta): f += Kx u, one thread per row of Kx

The formulas are those of the host classes, written out for one item; the state the host commits at a converged step (s_p, s_hist of
the bond, lambda of the matched joint) is copied to the device when the host replaced it (the host assigns new arrays there, so the
object identity tells). The reductions of the augment step (the largest change, the comparison with the last overlap) and the step
control stay on the host with the per-row results of the device.

    bond = DeviceBond(reinf.bond_member, device); bond.add(u_d, f_d); k_d = bond.stiff(u_d)
    rows = DeviceRows(spring, device);           rows.add(u_d, f_d); k_d = rows.stiff(u_d); p, lam_new = rows.trial(u_d)
    lin = DeviceLinear(Kx, device);              lin.add(u_d, f_d)
"""
from __future__ import annotations

import numpy as np
import warp as wp

f8 = wp.float64


# ------------------------------------------------------------------------------------------------ the bond law (nonlinear.BondLaw)
@wp.struct
class BondParams:
    T_max: f8
    s_1: f8
    s_2: f8
    s_3: f8
    T_f: f8              # the friction as a share of T_max
    k0: f8               # T_max / s_1
    k_min: f8


@wp.func
def _envelope(s_in: f8, b: BondParams) -> f8:
    """BondLaw.envelope at |s|."""
    s = wp.abs(s_in)
    Tf = b.T_f * b.T_max
    out = Tf
    if s <= b.s_1:
        out = b.k0 * s
    elif s <= b.s_2:
        out = b.T_max
    elif s <= b.s_3:
        out = b.T_max + (Tf - b.T_max) * (s - b.s_2) / (b.s_3 - b.s_2)
    return out


@wp.func
def _yield(m: f8, b: BondParams) -> f8:
    """BondLaw._yield: T_max up to s_1, the envelope beyond."""
    out = b.T_max
    if m > b.s_1:
        out = _envelope(m, b)
    return out


@wp.func
def _bond_force(s: f8, sh: f8, sp: f8, b: BondParams) -> f8:
    """BondLaw.force: k0 (s - s_p) limited to the envelope at max(|s|, s_hist)."""
    m = wp.max(wp.abs(s), sh)
    Ty = _yield(m, b)
    return wp.min(wp.max(b.k0 * (s - sp), -Ty), Ty)


@wp.func
def _bond_tangent(s: f8, sh: f8, sp: f8, b: BondParams) -> f8:
    """BondLaw.tangent: k0 while elastic, the slope of the envelope at the largest slip, at least k_min k0."""
    a = wp.abs(s)
    m = wp.max(a, sh)
    Tf = b.T_f * b.T_max
    slope = f8(0.0)
    if a > b.s_2 and a <= b.s_3:
        slope = (Tf - b.T_max) / (b.s_3 - b.s_2)
    if a < sh:
        slope = f8(0.0)
    d = slope
    if wp.abs(b.k0 * (s - sp)) < _yield(m, b):
        d = b.k0
    return wp.max(d, b.k_min * b.k0)


@wp.kernel
def _bond_force_k(dofs: wp.array(dtype=wp.int32), l: wp.array(dtype=f8), sh: wp.array(dtype=f8), sp: wp.array(dtype=f8),
                  u: wp.array(dtype=f8), b: BondParams, f: wp.array(dtype=f8)):
    """BondMember.add: f[dof] += l T(s) of roving node i."""
    i = wp.tid()
    d = dofs[i]
    wp.atomic_add(f, d, l[i] * _bond_force(u[d], sh[i], sp[i], b))


@wp.kernel
def _bond_stiff_k(dofs: wp.array(dtype=wp.int32), l: wp.array(dtype=f8), sh: wp.array(dtype=f8), sp: wp.array(dtype=f8),
                  u: wp.array(dtype=f8), b: BondParams, k: wp.array(dtype=f8)):
    """BondMember.stiff: l dT/ds of roving node i."""
    i = wp.tid()
    k[i] = l[i] * _bond_tangent(u[dofs[i]], sh[i], sp[i], b)


def bond_params(law):
    p = BondParams()
    p.T_max = float(law.T_max)
    p.s_1 = float(law.s_1)
    p.s_2 = float(law.s_2)
    p.s_3 = float(law.s_3)
    p.T_f = float(law.T_f)
    p.k0 = float(law.k0)
    p.k_min = float(law.k_min)
    return p


class DeviceBond:
    """The bond springs of one nonlinear.BondMember on the device."""

    def __init__(self, member, device):
        self.m = member
        self.dev = device
        self.R = int(member.n_rows)
        self.p = bond_params(member.law)
        self.dofs = wp.array(np.ascontiguousarray(member.dofs, dtype=np.int32), dtype=wp.int32, device=device)
        self.l = wp.array(np.ascontiguousarray(member.l, dtype=np.float64), dtype=f8, device=device)
        self.sh = wp.zeros(self.R, dtype=f8, device=device)
        self.sp = wp.zeros(self.R, dtype=f8, device=device)
        self.k = wp.zeros(self.R, dtype=f8, device=device)
        self._seen = (None, None, None)
        self.sync()

    def sync(self):
        """The committed slips of the host (BondMember.commit assigns new arrays), copied when they were replaced."""
        m = self.m
        if self._seen[0] is not m.s_hist or self._seen[1] is not m.s_p or self._seen[2] is not m.l:
            wp.copy(self.sh, wp.array(np.ascontiguousarray(m.s_hist, dtype=np.float64), dtype=f8, device=self.dev))
            wp.copy(self.sp, wp.array(np.ascontiguousarray(m.s_p, dtype=np.float64), dtype=f8, device=self.dev))
            wp.copy(self.l, wp.array(np.ascontiguousarray(m.l, dtype=np.float64), dtype=f8, device=self.dev))
            self._seen = (m.s_hist, m.s_p, m.l)

    def add(self, u, f):
        self.sync()
        wp.launch(_bond_force_k, dim=self.R, inputs=[self.dofs, self.l, self.sh, self.sp, u, self.p, f], device=self.dev)

    def stiff(self, u):
        self.sync()
        wp.launch(_bond_stiff_k, dim=self.R, inputs=[self.dofs, self.l, self.sh, self.sp, u, self.p, self.k], device=self.dev)
        return self.k


# ------------------------------------------------------------------------------------------------ one-sided rows
@wp.kernel
def _rows_force_k(fi: wp.array2d(dtype=wp.int32), fw: wp.array2d(dtype=f8), g0: wp.array(dtype=f8), a: wp.array(dtype=f8),
                  c: f8, wf: wp.array(dtype=f8), u: wp.array(dtype=f8), f: wp.array(dtype=f8)):
    """The force of row i: t = a_i + c p_i with the overlap p_i = sum_j fw_ij u[fi_ij] - g0_i (Unilateral: a = 0, c = 1, so t = p;
    MatchedContact: a = lambda, c = rho), its value wf_i max(t, 0) (Unilateral: kappa; MatchedContact: w), onto the row's dofs."""
    i = wp.tid()
    s = f8(0.0)
    for j in range(fi.shape[1]):
        s += u[fi[i, j]] * fw[i, j]
    t = a[i] + c * (s - g0[i])
    lam = wf[i] * wp.max(t, f8(0.0))
    if lam == f8(0.0):
        return
    for j in range(fi.shape[1]):
        wp.atomic_add(f, fi[i, j], lam * fw[i, j])


@wp.kernel
def _rows_stiff_k(fi: wp.array2d(dtype=wp.int32), fw: wp.array2d(dtype=f8), g0: wp.array(dtype=f8), a: wp.array(dtype=f8),
                  c: f8, ks: wp.array(dtype=f8), u: wp.array(dtype=f8), k: wp.array(dtype=f8)):
    """The stiffness of row i: ks_i where it is closed (t >= 0), else 0 (Unilateral: kappa; MatchedContact: rho w)."""
    i = wp.tid()
    s = f8(0.0)
    for j in range(fi.shape[1]):
        s += u[fi[i, j]] * fw[i, j]
    t = a[i] + c * (s - g0[i])
    k[i] = f8(0.0)
    if t >= f8(0.0):
        k[i] = ks[i]


@wp.kernel
def _rows_trial_k(fi: wp.array2d(dtype=wp.int32), fw: wp.array2d(dtype=f8), g0: wp.array(dtype=f8), a: wp.array(dtype=f8),
                  c: f8, u: wp.array(dtype=f8), p: wp.array(dtype=f8), lam_new: wp.array(dtype=f8)):
    """The overlap p_i and the updated multiplier max(lambda_i + rho p_i, 0) of row i (MatchedContact.augment)."""
    i = wp.tid()
    s = f8(0.0)
    for j in range(fi.shape[1]):
        s += u[fi[i, j]] * fw[i, j]
    pi = s - g0[i]
    p[i] = pi
    lam_new[i] = wp.max(a[i] + c * pi, f8(0.0))


class DeviceRows:
    """The rows of one nonlinear.Unilateral or joint_matched.MatchedContact on the device (geometrically linear: the device path runs
    without the geometric nonlinearity, so the vectors of the rows do not turn)."""

    def __init__(self, member, device):
        if float(getattr(member, "k_min", 0.0)) > 0.0:
            raise NotImplementedError("analysis.K_min_ratio > 0 (the minimal stiffness of the open rows, 29 Nov 2026) is not on the "
                                      "device rows yet: run it on the CPU path")
        self.m = member
        self.dev = device
        self.R = int(member.n_rows)
        self.matched = hasattr(member, "augment") and hasattr(member, "rho")
        self.fi = wp.array(np.ascontiguousarray(member.fi, dtype=np.int32), dtype=wp.int32, device=device)
        self.fw = wp.array(np.ascontiguousarray(member.fw, dtype=np.float64), dtype=f8, device=device)
        self.g0 = wp.array(np.ascontiguousarray(member.g0, dtype=np.float64), dtype=f8, device=device)
        if self.matched:
            self.c = float(member.rho)
            self.wf = wp.array(np.ascontiguousarray(member.w, dtype=np.float64), dtype=f8, device=device)
            self.ks = wp.array(np.ascontiguousarray(member.rho * member.w, dtype=np.float64), dtype=f8, device=device)
        else:
            self.c = 1.0
            self.wf = wp.array(np.ascontiguousarray(member.kappa, dtype=np.float64), dtype=f8, device=device)
            self.ks = self.wf
        self.a = wp.zeros(self.R, dtype=f8, device=device)
        self.k = wp.zeros(self.R, dtype=f8, device=device)
        self._lam = None
        self.sync()

    def sync(self):
        """The multipliers of the matched joint (MatchedContact.augment assigns a new array), copied when they were replaced."""
        if self.matched and self._lam is not self.m.lam:
            wp.copy(self.a, wp.array(np.ascontiguousarray(self.m.lam, dtype=np.float64), dtype=f8, device=self.dev))
            self._lam = self.m.lam

    def add(self, u, f):
        if self.R == 0:
            return
        self.sync()
        wp.launch(_rows_force_k, dim=self.R, inputs=[self.fi, self.fw, self.g0, self.a, f8(self.c), self.wf, u, f], device=self.dev)

    def stiff(self, u):
        if self.R:
            self.sync()
            wp.launch(_rows_stiff_k, dim=self.R, inputs=[self.fi, self.fw, self.g0, self.a, f8(self.c), self.ks, u, self.k], device=self.dev)
        return self.k

    def trial(self, u):
        """(p, lambda_new) on the host: the overlaps and the updated multipliers of the rows at u (the matched joint)."""
        self.sync()
        p = wp.zeros(self.R, dtype=f8, device=self.dev)
        lam = wp.zeros(self.R, dtype=f8, device=self.dev)
        if self.R:
            wp.launch(_rows_trial_k, dim=self.R, inputs=[self.fi, self.fw, self.g0, self.a, f8(self.c), u, p, lam], device=self.dev)
        return p.numpy(), lam.numpy()


# ------------------------------------------------------------------------------------------------ linear members
@wp.kernel
def _csr_add_k(indptr: wp.array(dtype=wp.int32), indices: wp.array(dtype=wp.int32), data: wp.array(dtype=f8),
               x: wp.array(dtype=f8), y: wp.array(dtype=f8)):
    """y[row] += (A x)[row], one thread per row of the CSR matrix A."""
    row = wp.tid()
    s = f8(0.0)
    for j in range(indptr[row], indptr[row + 1]):
        s = s + data[j] * x[indices[j]]
    if s != f8(0.0):
        y[row] = y[row] + s


class DeviceLinear:
    """The constant matrix Kx of the linear members (nonlinear.solve extra["K"]) on the device, f += Kx u."""

    def __init__(self, K, device):
        import scipy.sparse as sp
        A = sp.csr_matrix(K)                       # the order of the host product Kx @ u kept (no sort of the indices)
        self.dev = device
        self.n = A.shape[0]
        self.indptr = wp.array(A.indptr.astype(np.int32), dtype=wp.int32, device=device)
        self.indices = wp.array(A.indices.astype(np.int32), dtype=wp.int32, device=device)
        self.data = wp.array(A.data.astype(np.float64), dtype=f8, device=device)

    def add(self, u, f):
        if self.n:
            wp.launch(_csr_add_k, dim=self.n, inputs=[self.indptr, self.indices, self.data, u, f], device=self.dev)
