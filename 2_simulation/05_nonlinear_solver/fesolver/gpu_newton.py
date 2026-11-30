"""The structural level of nonlinear.solve on the device (user, 23 Nov 2026: "You need to optimize the whole solver and structure to run
only on GPU"). Switch FE_DEVICE=gpu; the default (FE_DEVICE unset or "cpu") is the code of before, unchanged.

Stage 1 (this file). With cuDSS the linear algebra of the WB1.0 module run was 7 % of the run; the rest was the CPU work around it:
the strains at the integration points, the internal force, the element matrices B^T D B, their scatter into the 3 x 3 blocks of
fesolver/fe_struct.py, the rovings into the same blocks, the reduced matrix P D and its copy to the GPU. These run here as NVIDIA Warp
kernels on the device of FE_WARP_DEVICE (fesolver/warp_kernels.device(): "cuda" on Engaging, "cpu" on the Mac for the tests), and the
reduced matrix goes into the cuDSS buffer of fesolver/gpu_linsolve.py without leaving the device. The element matrices are never
formed: each (element, node pair) thread sums w B_a^T D B_b over the points straight into its block.

What stays on the CPU in stage 1: the point laws (C2 response_crack, M7 response_m7; their strains come from the device and their
stresses and matrices go back), the forces of the rovings (Reinforcement.add) and the Newton control (scalars).

Stage 2: the C2 law (secant matrix) on the device, fesolver/gpu_c2.py, called from nonlinear.internal_and_tangent through the sink
(FE_DEVICE_LAW=cpu keeps the CPU law). Stage 3: the M7 law (secant matrix) on the device, fesolver/gpu_m7.py, the same way. The rovings
and the device-resident state follow.

The kernels are plain loops, one thread per item, sums with atomic adds (the order of the additions is not fixed, so the results agree
with the CPU path to round-off, not to the last bit). fe_struct and nonlinear are used as they are; nothing of them is copied."""
from __future__ import annotations

import os
import time

import numpy as np
import warp as wp

from . import elements as el
from . import gpu_c2
from . import gpu_m7
from . import warp_kernels as wk

f8 = wp.float64


# ------------------------------------------------------------------------------------------------ kernels
@wp.kernel
def _strain_k(B: wp.array4d(dtype=f8), u: wp.array(dtype=f8), dofs: wp.array2d(dtype=wp.int32), eps: wp.array3d(dtype=f8)):
    """eps[g, e] = B[g, e] u_e: the strain of point g of element e."""
    g, e = wp.tid()
    M = dofs.shape[1]
    for i in range(6):
        s = f8(0.0)
        for j in range(M):
            s = s + B[g, e, i, j] * u[dofs[e, j]]
        eps[g, e, i] = s


@wp.kernel
def _force_k(B: wp.array4d(dtype=f8), sig: wp.array3d(dtype=f8), wv: wp.array2d(dtype=f8), dofs: wp.array2d(dtype=wp.int32),
             f: wp.array(dtype=f8)):
    """f += w B^T sig for point g of element e."""
    g, e = wp.tid()
    M = dofs.shape[1]
    w = wv[g, e]
    for j in range(M):
        s = f8(0.0)
        for i in range(6):
            s = s + B[g, e, i, j] * sig[g, e, i]
        wp.atomic_add(f, dofs[e, j], w * s)


@wp.kernel
def _blocks_k(B: wp.array4d(dtype=f8), D: wp.array4d(dtype=f8), wv: wp.array2d(dtype=f8), pos: wp.array3d(dtype=wp.int32),
              out: wp.array(dtype=f8)):
    """The block (a, b) of element e: sum over the points of w B_a^T D_sym B_b, into out[9 q ...] with q = pos[e, a, b].
    D_sym = (D + D^T) / 2 gives exactly the symmetric part 0.5 (Ke_ab + Ke_ba^T) that fe_struct.scatter_elements writes."""
    e, a, b = wp.tid()
    q = pos[e, a, b]
    if q < 0:
        return
    ngp = B.shape[0]
    for r in range(3):
        for c in range(3):
            acc = f8(0.0)
            for g in range(ngp):
                w = wv[g, e]
                for i in range(6):
                    bi = B[g, e, i, 3 * a + r]
                    if bi == f8(0.0):
                        continue
                    for k in range(6):
                        dik = f8(0.5) * (D[g, e, i, k] + D[g, e, k, i])
                        acc = acc + w * bi * dik * B[g, e, k, 3 * b + c]
            wp.atomic_add(out, 9 * q + 3 * r + c, acc)


@wp.kernel
def _rank1_k(pos: wp.array3d(dtype=wp.int32), v: wp.array3d(dtype=f8), k: wp.array(dtype=f8), out: wp.array(dtype=f8)):
    """Member i (a roving piece, a spring row) with stiffness k[i]: its block (a, b) is k v_a v_b^T (fe_struct.scatter_rank1)."""
    i, a, b = wp.tid()
    q = pos[i, a, b]
    if q < 0:
        return
    ki = k[i]
    if ki == f8(0.0):
        return
    for r in range(3):
        x = ki * v[i, a, r]
        for c in range(3):
            wp.atomic_add(out, 9 * q + 3 * r + c, x * v[i, b, c])


@wp.kernel
def _csr_matvec_k(indptr: wp.array(dtype=wp.int32), indices: wp.array(dtype=wp.int32), data: wp.array(dtype=f8),
                  x: wp.array(dtype=f8), y: wp.array(dtype=f8)):
    """y = A x for a CSR matrix, one thread per row: here the reduced matrix P D (P fixed, D the blocks)."""
    row = wp.tid()
    s = f8(0.0)
    for j in range(indptr[row], indptr[row + 1]):
        s = s + data[j] * x[indices[j]]
    y[row] = s


@wp.kernel
def _block_matvec_k(bA: wp.array(dtype=wp.int32), bB: wp.array(dtype=wp.int32), D: wp.array(dtype=f8), x: wp.array(dtype=f8),
                    y: wp.array(dtype=f8)):
    """y = K x for the symmetric matrix kept as its upper 3 x 3 blocks (fe_struct.Structure.matvec): block q at (A, B) adds D x_B
    to y_A and, off the diagonal, D^T x_A to y_B."""
    q = wp.tid()
    A = bA[q]
    Bn = bB[q]
    for r in range(3):
        s = f8(0.0)
        for c in range(3):
            s = s + D[9 * q + 3 * r + c] * x[3 * Bn + c]
        wp.atomic_add(y, 3 * A + r, s)
    if A != Bn:
        for c in range(3):
            s = f8(0.0)
            for r in range(3):
                s = s + D[9 * q + 3 * r + c] * x[3 * A + r]
            wp.atomic_add(y, 3 * Bn + c, s)


@wp.kernel
def _axpy_k(a: f8, x: wp.array(dtype=f8), y: wp.array(dtype=f8)):
    """y += a x."""
    i = wp.tid()
    y[i] = y[i] + a * x[i]


# ------------------------------------------------------------------------------------------------ the device path
class DeviceBlocks:
    """The blocks (nb x 9 values, flat) of one tangent on the device. ``elements``: the blocks of the concrete alone, as conc gives
    them; the secant adds the members and the fixed part."""

    def __init__(self, arr, elements=False):
        self.arr = arr
        self.elements = elements


class _Sink:
    """What internal_and_tangent hands to the device instead of its own strains and assembly (nonlinear.internal_and_tangent,
    argument ``sink``)."""

    def __init__(self, path):
        self.path = path

    def strains(self, u):
        """The strains of all points, stacked point by point (ngp T, 6), as the law takes them."""
        return self.path.strains(u)

    def assemble(self, sigs, Ds):
        """The internal force (host, 3N) and, when Ds is given, the blocks of the concrete on the device."""
        return self.path.assemble(sigs, Ds)

    def c2_supported(self, mat, consistent, tangent):
        """True when the law of this call runs on the device (stage 2, fesolver/gpu_c2.py; FE_DEVICE_LAW=cpu keeps the CPU law)."""
        return self.path.law_on_device and gpu_c2.supported(mat, consistent, tangent)

    def response_crack(self, eps, mat, Lt, Xe, frame, has, kt, kc, freeze=False, ft=None, sr=None, want=True, Lt_pt=None, sc_pt=None):
        """cementitious2.response_crack on the device (secant matrix); the arrays per element (Lt, Xe, ft, sr) untiled. ``Lt_pt``,
        ``sc_pt``: band="point" (28 Nov 2026), the band of every point and the scale of the corners there, stacked as eps."""
        if Lt_pt is None:
            return self.path.response_crack(eps, mat, Lt, Xe, frame, has, kt, kc, freeze, ft, sr, want)
        return self.path.response_crack(eps, mat, Lt, Xe, frame, has, kt, kc, freeze, ft, sr, want, Lt_pt=Lt_pt, sc_pt=sc_pt)

    def law_on_device(self):
        """True unless FE_DEVICE_LAW=cpu / FE_DEVICE_PLACE=law:cpu placed the law on the host."""
        return self.path.law_on_device

    def m7_supported(self, mat):
        """True when the M7 law of this call runs on the device (stage 3, fesolver/gpu_m7.py; FE_DEVICE_LAW=cpu keeps the CPU law)."""
        return self.path.law_on_device and gpu_m7.supported(mat)

    def response_m7(self, eps, state, mat, h=None, want_D=True):
        """microplane.response_m7 on the device (secant matrix); mat and h tiled over the points, as the CPU law takes them."""
        return self.path.response_m7(eps, state, mat, h, want_D)


class DevicePath:
    """The structural level of one run of nonlinear.solve on the device. Built once per run from the fe_struct.Structure ``op``
    of the run, the B matrices, volumes and weights of the points, the fixed part Dfix (regularisation and constant members), the
    rank-one members (rovings, springs) and the cuDSS solver ``gdirect`` (None: the factorisation of fe_struct on the CPU, for the
    tests without a GPU)."""

    def __init__(self, op, B, V, W, tets, Dfix, members, gdirect=None, log=print):
        self.dev = wk.device()
        self.op = op
        self.gdirect = gdirect
        self.log = log
        self.members = members
        self.ngp = len(B)
        self.T = len(tets)
        t0 = time.time()
        Bs = np.ascontiguousarray(np.stack([np.asarray(b, float) for b in B]))             # (ngp, T, 6, M)
        wv = np.empty((self.ngp, self.T))
        for g in range(self.ngp):
            wv[g] = V * np.broadcast_to(np.asarray(W[g], float), (self.T,))
        dofs = el.element_dofs(np.asarray(tets)).astype(np.int32)
        self.n3 = 3 * int(np.asarray(tets).max() + 1)
        self.B = wp.array(Bs, dtype=f8, device=self.dev)
        self.wv = wp.array(wv, dtype=f8, device=self.dev)
        self.dofs = wp.array(dofs, dtype=wp.int32, device=self.dev)
        self.pos = wp.array(np.ascontiguousarray(op.pos_el, dtype=np.int32), dtype=wp.int32, device=self.dev)
        self.m = op.pos_el.shape[1]
        self.r1 = []
        for p, v in zip(op.pos_r1, op.v_r1):
            self.r1.append((wp.array(np.ascontiguousarray(p, dtype=np.int32), dtype=wp.int32, device=self.dev),
                            wp.array(np.ascontiguousarray(v, dtype=float), dtype=f8, device=self.dev), p.shape))
        self.nb9 = 9 * op.nb
        self.Dfix = wp.array(np.ascontiguousarray(Dfix, float).ravel(), dtype=f8, device=self.dev)
        self.bA = wp.array(op.bA.astype(np.int32), dtype=wp.int32, device=self.dev)
        self.bB = wp.array(op.bB.astype(np.int32), dtype=wp.int32, device=self.dev)
        self.P_up = None                           # the product P of fe_struct (made by its analyse), put on the device at first use
        self.n_red = 0 if op.P is None else op.P.shape[0]      # the entries of the reduced upper triangle
        self.u = wp.zeros(op.n, dtype=f8, device=self.dev)
        self.eps = wp.zeros((self.ngp, self.T, 6), dtype=f8, device=self.dev)
        self.f = wp.zeros(op.n, dtype=f8, device=self.dev)
        self.first = True                          # cuDSS: the first factorisation makes the plan from the host pattern
        self.law_on_device = os.environ.get("FE_DEVICE_LAW", "gpu") == "gpu"     # stage 2: the C2 law on the device
        self.c2 = None                             # gpu_c2.DeviceC2, made at the first call of the law (it needs the element nodes)
        self.m7 = None                             # gpu_m7.DeviceM7 (stage 3), made at the first call of the M7 law
        setup = time.time() - t0
        # The kernels of this file are compiled here, once, and timed on their own (CLAIX H100, 23 Nov: without this the
        # compilation fell into the first strains call, 83 s of "strains").
        t0 = time.time()
        wp.load_module(module=__name__, device=self.dev)
        wp.load_module(module=gpu_c2.__name__, device=self.dev)
        wp.load_module(module=gpu_m7.__name__, device=self.dev)
        wp.load_module(module=wk.__name__, device=self.dev)     # warp_kernels._m7_k, the M7 kernel of stage 3
        compile_s = time.time() - t0
        self.t_strains_done = None                 # when the last strains call returned: the law runs until the next assemble
        self.stats = dict(device=str(self.dev), setup=setup, compile=compile_s, strains=0.0, strains_max=0.0, law=0.0,
                          assemble=0.0, tangent=0.0, reduce=0.0, factor=0.0, solve=0.0, matvec=0.0,
                          factor_first=0.0, factor_first_host=0.0, tangent_copy=0.0, tangent_members=0.0, tangent_fix=0.0,
                          tangent_max=0.0, law_device=0.0, calls_law_device=0, calls_tangent_host=0, calls_strains=0, calls_assemble=0, calls_tangent=0, factors=0, solves=0)
        self.t_start = time.time()                 # the run: wall = now - t_start, other = wall - the sum of the timers
        log(f"  device path (FE_DEVICE=gpu): {self.dev}, {self.T} elements x {self.ngp} points, {op.nb} blocks, "
            f"{self.n_red} reduced entries, setup {self.stats['setup']:.1f} s")

    def sink(self):
        return _Sink(self)

    def _sync(self):
        """Waits until the device has finished all the work given to it. Every timer ends with this call, so each timer holds its
        own work only: kernel launches return at once, and without the wait their time was charged to the next timer that waited
        (CLAIX H100, 23 Nov: "factor" 13.7 -> 56.1 s and "strains" 83 -> 0.24 s between two runs of the same code)."""
        wp.synchronize_device(self.dev)
        if self.gdirect is not None:
            import cupy as cp
            cp.cuda.Device().synchronize()

    # -------------------------------------------------------------------------------------- concrete
    def strains(self, u):
        t0 = time.time()
        un = np.ascontiguousarray(np.asarray(u, float)[:self.op.n])
        if len(un) < self.op.n:
            un = np.concatenate([un, np.zeros(self.op.n - len(un))])
        wp.copy(self.u, wp.array(un, dtype=f8, device=self.dev))
        wp.launch(_strain_k, dim=(self.ngp, self.T), inputs=[self.B, self.u, self.dofs, self.eps], device=self.dev)
        out = self.eps.numpy().reshape(self.ngp * self.T, 6)
        dt = time.time() - t0
        self.stats["strains"] += dt
        self.stats["strains_max"] = max(self.stats["strains_max"], dt)
        self.stats["calls_strains"] += 1
        self.t_strains_done = time.time()
        return out

    def assemble(self, sigs, Ds):
        t0 = time.time()
        if self.t_strains_done is not None:
            # the time between the strains and this assembly: the point law on the CPU (and the commit of its state)
            self.stats["law"] += t0 - self.t_strains_done
            self.t_strains_done = None
        sig = np.ascontiguousarray(np.stack([np.asarray(s, float) for s in sigs]))                # (ngp, T, 6)
        sig_d = wp.array(sig, dtype=f8, device=self.dev)
        self.f.zero_()
        wp.launch(_force_k, dim=(self.ngp, self.T), inputs=[self.B, sig_d, self.wv, self.dofs, self.f], device=self.dev)
        blocks = None
        if Ds is not None:
            D = np.ascontiguousarray(np.stack([np.broadcast_to(np.asarray(d, float), (self.T, 6, 6)) for d in Ds]))   # (ngp, T, 6, 6)
            D_d = wp.array(D, dtype=f8, device=self.dev)
            out = wp.zeros(self.nb9, dtype=f8, device=self.dev)
            wp.launch(_blocks_k, dim=(self.T, self.m, self.m), inputs=[self.B, D_d, self.wv, self.pos, out], device=self.dev)
            blocks = DeviceBlocks(out, elements=True)
        f = self.f.numpy()[:self.n3].copy()
        self.stats["assemble"] += time.time() - t0
        self.stats["calls_assemble"] += 1
        return f, blocks

    def response_crack(self, eps, mat, Lt, Xe, frame, has, kt, kc, freeze, ft, sr, want, Lt_pt=None, sc_pt=None):
        """The C2 law on the device. The element nodes are put on the device at the first call: the device path runs without the
        geometric nonlinearity, so the nodes do not move during the run. ``Lt_pt``, ``sc_pt``: the band per point (band="point")."""
        if self.c2 is None:
            self.c2 = gpu_c2.DeviceC2(self.dev, self.T, Xe)
        t0 = time.time()
        out = self.c2.response_crack(eps, mat, Lt, frame, has, kt, kc, freeze=freeze, ft=ft, sr=sr, want=want, Lt_pt=Lt_pt, sc_pt=sc_pt)
        self.stats["law_device"] += time.time() - t0
        self.stats["calls_law_device"] += 1
        return out

    def response_m7(self, eps, state, mat, h, want_D):
        """The M7 law on the device (stage 3, fesolver/gpu_m7.py); timed in the same law_device counters as the C2 law."""
        if self.m7 is None:
            self.m7 = gpu_m7.DeviceM7(self.dev)
        t0 = time.time()
        out = self.m7.response_m7(eps, state, mat, h=h, want_D=want_D)
        self.stats["law_device"] += time.time() - t0
        self.stats["calls_law_device"] += 1
        return out

    # -------------------------------------------------------------------------------------- structure
    def tangent(self, Ke, ks):
        """The blocks of the tangent: the concrete (DeviceBlocks of assemble, or host element matrices), the members with the
        stiffnesses ks (one array per group, None to leave a group out) and the fixed part."""
        t0 = time.time()
        out = wp.zeros(self.nb9, dtype=f8, device=self.dev)
        if isinstance(Ke, DeviceBlocks):
            wp.copy(out, Ke.arr)
        elif Ke is not None:                               # host element matrices (never on the device path; kept for safety)
            out = wp.array(self.op.blocks(Ke).ravel(), dtype=f8, device=self.dev)
            self.stats["calls_tangent_host"] += 1
        self._sync()
        t1 = time.time()
        self.stats["tangent_copy"] += t1 - t0
        for (pos, v, shape), k in zip(self.r1, ks):
            if k is None:
                continue
            # the stiffnesses of the members on the device (gpu_place.SolverPath.member_stiffs) are used where they are
            k_d = k if isinstance(k, wp.array) else wp.array(np.ascontiguousarray(k, dtype=float), dtype=f8, device=self.dev)
            wp.launch(_rank1_k, dim=shape, inputs=[pos, v, k_d, out], device=self.dev)
        self._sync()
        t2 = time.time()
        self.stats["tangent_members"] += t2 - t1
        wp.launch(_axpy_k, dim=self.nb9, inputs=[f8(1.0), self.Dfix, out], device=self.dev)
        self._sync()
        dt = time.time() - t0
        self.stats["tangent_fix"] += time.time() - t2
        self.stats["tangent"] += dt
        self.stats["tangent_max"] = max(self.stats["tangent_max"], dt)
        self.stats["calls_tangent"] += 1
        return DeviceBlocks(out)

    def reduced(self, D):
        """The values of the reduced upper triangle (fe_struct.Structure._reduced) on the device: P D."""
        t0 = time.time()
        if self.P_up is None:
            P = self.op.P.tocsr()
            self.P_up = (wp.array(P.indptr.astype(np.int32), dtype=wp.int32, device=self.dev),
                         wp.array(P.indices.astype(np.int32), dtype=wp.int32, device=self.dev),
                         wp.array(P.data.astype(float), dtype=f8, device=self.dev))
            self.n_red = P.shape[0]
        vals = wp.zeros(self.n_red, dtype=f8, device=self.dev)
        wp.launch(_csr_matvec_k, dim=self.n_red, inputs=[self.P_up[0], self.P_up[1], self.P_up[2], D.arr, vals], device=self.dev)
        self._sync()
        self.stats["reduce"] += time.time() - t0
        return vals

    def factor(self, D):
        """A solver of the reduced tangent of the blocks D: cuDSS with the values put into its buffer on the device; without
        gdirect the factorisation of fe_struct on the CPU (the Mac tests)."""
        if self.gdirect is None:
            t0 = time.time()
            s = self.op.factor(D.arr.numpy().reshape(-1, 3, 3))
            self.stats["factor"] += time.time() - t0
            self.stats["factors"] += 1
            return _HostHandle(self, s)
        vals = self.reduced(D)
        return _CudssHandle(self, vals)

    def matvec(self, D, x):
        """K x for the blocks D (DeviceBlocks, or host blocks as fe_struct gives them)."""
        if not isinstance(D, DeviceBlocks):
            return self.op.matvec(D, x)
        t0 = time.time()
        xd = wp.array(np.ascontiguousarray(np.asarray(x, float)), dtype=f8, device=self.dev)
        y = wp.zeros(self.op.n, dtype=f8, device=self.dev)
        wp.launch(_block_matvec_k, dim=self.op.nb, inputs=[self.bA, self.bB, D.arr, xd, y], device=self.dev)
        out = y.numpy()
        self.stats["matvec"] += time.time() - t0
        return out

    def summary(self):
        s = dict(self.stats)
        timed = ("strains", "law", "assemble", "tangent", "reduce", "factor", "solve", "matvec")
        s["wall"] = time.time() - self.t_start
        total = 0.0
        for k in timed:
            total += s[k]
        s["other"] = s["wall"] - total             # Python of nonlinear.solve, the rovings, the memo hits, the Newton control
        for k in ("setup", "compile", "strains", "strains_max", "law", "law_device", "assemble", "tangent", "tangent_copy", "tangent_members",
                  "tangent_fix", "tangent_max", "reduce", "factor", "factor_first", "factor_first_host", "solve", "matvec", "wall",
                  "other"):
            s[k] = round(float(s[k]), 3)
        return s


class _HostHandle:
    def __init__(self, path, s):
        self.path, self.s = path, s

    def solve(self, b):
        t0 = time.time()
        x = self.s.solve(b)
        self.path.stats["solve"] += time.time() - t0
        self.path.stats["solves"] += 1
        return x


class _CudssHandle:
    """A factorisation of cuDSS whose values came from the device (gdirect.cur, fesolver/gpu_linsolve.Cudss). The first one makes
    the plan through Cudss.factor with the host pattern of fe_struct; every later one writes its values into the same buffer and
    factorises again, as Cudss.factor does for a repeated pattern. A handle whose factor was replaced by a later tangent puts its
    values back and factorises again before it solves (counted as refactors_stale, as gpu_linsolve._Handle does)."""

    def __init__(self, path, vals):
        import cupy as cp
        self.path = path
        g = path.gdirect
        t0 = time.time()
        if path.first:
            import scipy.sparse as sp
            op = path.op
            Ku = sp.csc_matrix((vals.numpy(), op.indices, op.indptr), shape=(op.nr, op.nr))
            path.stats["factor_first_host"] += time.time() - t0      # the values to the host and the host matrix, once
            g.factor(Ku)                            # plan + first factorisation, the pattern from the host once
            path.first = False
            self.vals = cp.asarray(g.cur.Lg.data).copy()
            path._sync()
            path.stats["factor_first"] += time.time() - t0     # the plan (analysis) and the first factorisation, also in "factor"
        else:
            self.vals = cp.asarray(vals).astype(g.cur.Lg.data.dtype)
            self._factorise()
        path._sync()
        self.gen = g.gen
        path.stats["factor"] += time.time() - t0
        path.stats["factors"] += 1

    def _factorise(self):
        import cupy as cp
        g = self.path.gdirect
        t0 = time.time()
        g.cur.Lg.data[...] = self.vals
        g.cur.solver.factorize()
        cp.cuda.Device().synchronize()
        g.gen += 1
        g.stats["factors"] += 1
        g.stats["t_factor"] += time.time() - t0

    def solve(self, b):
        g = self.path.gdirect
        t0 = time.time()
        if g.gen != self.gen:
            self._factorise()
            self.gen = g.gen
            g.stats["refactors_stale"] += 1
        x = g.cur.solve(b)
        self.path._sync()
        g.stats["solves"] += 1
        g.stats["t_solve"] += g.cur.times["solve"]
        self.path.stats["solve"] += time.time() - t0
        self.path.stats["solves"] += 1
        return x
