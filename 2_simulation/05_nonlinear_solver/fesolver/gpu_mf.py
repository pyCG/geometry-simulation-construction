"""The matrix-free tangent of the device path (FE_DEVICE_OP=mf, fesolver/gpu_solvers.py): the reduced product

    A v = T^T ( sum_e sum_g w B_g^T D_g B_g (T v)_e  +  K_aux (T v) )

with the concrete element by element (the strains of the vector, the point matrices D of the last law call, the internal-force
kernel: three launches, no matrix stored) and K_aux the small blocks of the rovings and the fixed part (regularisation, constant
members), applied by the block product of gpu_newton. T is the null-space matrix of the constraints (fe_struct.Structure.T).

The diagonal for Jacobi and Chebyshev comes from the diagonal 3 x 3 blocks only (one kernel over the element nodes, never the
off-diagonal blocks): diag(T^T K T) = (T o T)^T diag(K) - exact for every retained dof that stands for one dof (a column of T with a
single entry), the cross terms of the tied dofs left out (a preconditioner, not the operator)."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import warp as wp

from . import gpu_newton as gn

f8 = wp.float64


@wp.kernel
def _dmul_k(D: wp.array4d(dtype=f8), eps: wp.array3d(dtype=f8), sig: wp.array3d(dtype=f8)):
    """sig[g, e] = D_sym[g, e] eps[g, e] at every point, D_sym = (D + D^T) / 2: the matrix the assembled blocks hold
    (gpu_newton._blocks_k), so the matrix-free product and the assembled one are the same operator."""
    g, e = wp.tid()
    for i in range(6):
        s = f8(0.0)
        for j in range(6):
            s += f8(0.5) * (D[g, e, i, j] + D[g, e, j, i]) * eps[g, e, j]
        sig[g, e, i] = s


@wp.kernel
def _diag_blocks_k(B: wp.array4d(dtype=f8), D: wp.array4d(dtype=f8), wv: wp.array2d(dtype=f8), posd: wp.array2d(dtype=wp.int32),
                   out: wp.array(dtype=f8)):
    """The diagonal entries of the diagonal blocks (a, a) of element e: sum over the points of w (B_a^T D B_a)_rr, into the block of
    node a (atomic: a node is shared by its elements)."""
    e, a = wp.tid()
    q = posd[e, a]
    if q < 0:
        return
    for r in range(3):
        c = 3 * a + r
        s = f8(0.0)
        for g in range(B.shape[0]):
            t = f8(0.0)
            for i in range(6):
                bi = B[g, e, i, c]
                if bi != f8(0.0):
                    di = f8(0.0)
                    for j in range(6):
                        di += D[g, e, i, j] * B[g, e, j, c]
                    t += bi * di
            s += wv[g, e] * t
        wp.atomic_add(out, 9 * q + 4 * r, s)


def to_warp(a, dev):
    """An array of the array module (NumPy or CuPy) as a Warp array on ``dev`` (no copy for CuPy on the GPU)."""
    if isinstance(a, np.ndarray):
        return wp.array(np.ascontiguousarray(a, dtype=np.float64), dtype=f8, device=dev)
    return wp.from_dlpack(a)


def from_warp(w, xp):
    """A Warp array as an array of the array module (no copy for CuPy)."""
    if xp is np:
        return w.numpy()
    return xp.from_dlpack(w)


class MatrixFree:
    """The reduced matrix-free product of one run. ``B, wv, dofs`` the device arrays of gpu_newton.DevicePath; ``op`` its
    fe_struct.Structure; ``xp`` the array module of the solvers (NumPy on the Mac, CuPy on the GPU)."""

    def __init__(self, op, B, wv, dofs, ngp, T, dev, xp):
        self.op = op
        self.B = B
        self.wv = wv
        self.dofs = dofs
        self.ngp = ngp
        self.T = T
        self.dev = dev
        self.xp = xp
        self.n = op.n
        Tm = sp.csr_matrix(op.T)
        T2 = Tm.multiply(Tm).T.tocsr()
        if xp is np:
            self.Tm = Tm
            self.TT = Tm.T.tocsr()
            self.T2T = T2
        else:
            from . import gpu_linsolve as gls
            self.Tm = gls._csr_gpu(Tm)
            self.TT = gls._csr_gpu(Tm.T.tocsr())
            self.T2T = gls._csr_gpu(T2)
        m = op.pos_el.shape[1]
        posd = np.empty((op.pos_el.shape[0], m), dtype=np.int32)
        for a in range(m):
            posd[:, a] = op.pos_el[:, a, a]
        self.posd = wp.array(posd, dtype=wp.int32, device=dev)
        self.m = m
        diag_q = np.flatnonzero(op.bA == op.bB)                  # the diagonal blocks and their node
        self.diag_q = diag_q
        self.diag_node = op.bA[diag_q].astype(np.int64)
        self.eps = wp.zeros((ngp, T, 6), dtype=f8, device=dev)
        self.sig = wp.zeros((ngp, T, 6), dtype=f8, device=dev)
        self.f = wp.zeros(self.n, dtype=f8, device=dev)
        self.y = wp.zeros(self.n, dtype=f8, device=dev)
        self.Dpts = None
        self.aux = None
        self.applies = 0

    def set_tangent(self, Dpts, aux):
        """Dpts (ngp, T, 6, 6) Warp: the point matrices of the tangent; aux (9 nb,) Warp: the blocks of the rovings and the fixed
        part."""
        self.Dpts = Dpts
        self.aux = aux

    def full_apply(self, v):
        """K v on all n dofs (Warp in, Warp out)."""
        wp.launch(gn._strain_k, dim=(self.ngp, self.T), inputs=[self.B, v, self.dofs, self.eps], device=self.dev)
        wp.launch(_dmul_k, dim=(self.ngp, self.T), inputs=[self.Dpts, self.eps, self.sig], device=self.dev)
        self.f.zero_()
        wp.launch(gn._force_k, dim=(self.ngp, self.T), inputs=[self.B, self.sig, self.wv, self.dofs, self.f], device=self.dev)
        self.y.zero_()
        wp.launch(gn._block_matvec_k, dim=self.op.nb, inputs=[self.op_bA, self.op_bB, self.aux, v, self.y], device=self.dev)
        return self.f, self.y

    def bind_blocks(self, bA, bB):
        self.op_bA = bA
        self.op_bB = bB

    def apply(self, v_r):
        """A v_r for a reduced vector of the array module."""
        xp = self.xp
        v = self.Tm @ v_r
        vw = to_warp(xp.ascontiguousarray(v), self.dev)
        f, y = self.full_apply(vw)
        Kv = from_warp(f, xp) + from_warp(y, xp)
        self.applies += 1
        return self.TT @ Kv

    def diagonal(self):
        """diag(T^T K T) from the diagonal blocks (see the module text), in the array module."""
        xp = self.xp
        out = wp.zeros(9 * self.op.nb, dtype=f8, device=self.dev)
        wp.launch(_diag_blocks_k, dim=(self.T, self.m), inputs=[self.B, self.Dpts, self.wv, self.posd, out], device=self.dev)
        blocks = out.numpy().reshape(-1, 3, 3)
        aux = self.aux.numpy().reshape(-1, 3, 3)
        Kd = np.zeros(self.n)
        for r in range(3):
            Kd[3 * self.diag_node + r] = blocks[self.diag_q, r, r] + aux[self.diag_q, r, r]
        return self.T2T @ xp.asarray(Kd)
