"""The placement study of 24 Nov 2026 on the device path (FE_DEVICE=gpu): which phase of the Newton loop runs on the GPU and which on
the CPU, decided by measured times, and the solver families of fesolver/gpu_solvers.py inside the device Newton loop.

    FE_DEVICE_PLACE   per phase, e.g. "law:gpu,rovings:cpu" (default since 26 Nov 2026: law and rovings on the GPU, the GPU-only path;
                      user: "I want to have the two types of solver, only on GPU and only on CPU"; before: rovings on the CPU, as stage 3
                      left them). FE_DEVICE_D1=1 gives the plain stage-3 path of before (rovings on the CPU), number for number.
                      The strains, the internal force, the tangent blocks and their reduction are on the GPU on the device path by its
                      construction (the blocks never leave the device); the placement with those on the CPU is the run without
                      FE_DEVICE (FE_LINSOLVE=cudss, or direct).
    FE_PROFILE=1      the phase profile (fesolver/phase_profile.py): every phase timed on its own side with the device synchronised,
                      the host <-> device copies apart, and every FE_PROFILE_EVERY-th call the other side's implementation on a copy of
                      the same inputs (the "shadow"; its result is thrown away, its seconds are kept apart).

``make_path`` returns the plain gpu_newton.DevicePath when none of these switches (nor a non-default FE_DEVICE_SOLVER) is set and the
run has no rovings, or FE_DEVICE_D1=1; a run with rovings goes through SolverPath with the rovings on the GPU (the P3 placement, the
same forces as D1 to 1e-11 on the v10 module, 115.3 s against 130.9 s warm on the H100)."""
from __future__ import annotations

import os
import time

import numpy as np
import warp as wp

from . import gpu_newton as gn
from . import gpu_solvers as gsv
from . import phase_profile as pp

f8 = wp.float64
PLACEABLE = ("law", "rovings", "springs")


def placement():
    """FE_DEVICE_PLACE as a dict phase -> "cpu" | "gpu" (where not given: the law where FE_DEVICE_LAW puts it, default the GPU;
    the rovings (with the bond springs of bond="slip", 28 Nov 2026) on the GPU since 26 Nov 2026; FE_DEVICE_D1=1 keeps them on the
    CPU. The springs (the one-sided rows of the joints, bearings, supports and the beam load, the matched joint with its augment
    step, and the linear members Kx): their kernels are in fesolver/gpu_members.py ("springs:gpu"), the default stays the host
    evaluation with the scatter of their matrix on the device, until the H100 profile decides (user, 24 Nov 2026: the placement
    by measured time, "not everything on GPU"; coordinator, 28 Nov 2026: the contact on the device after the H100 profile)."""
    law = "cpu" if os.environ.get("FE_DEVICE_LAW", "gpu") == "cpu" else "gpu"     # FE_DEVICE_LAW of stage 2 still counts
    d1 = os.environ.get("FE_DEVICE_D1") == "1"
    out = dict(law=law, rovings="cpu" if d1 else "gpu", springs="cpu")
    spec = os.environ.get("FE_DEVICE_PLACE", "").strip()
    if spec == "":
        return out
    for item in spec.split(","):
        item = item.strip()
        if item == "":
            continue
        name, side = item.split(":")
        name = name.strip()
        side = side.strip().lower()
        if name not in PLACEABLE:
            raise ValueError(f"FE_DEVICE_PLACE: {name!r} is not placeable on the device path (placeable: {', '.join(PLACEABLE)}); "
                             "the run without FE_DEVICE puts the strains, the assembly and the reduction on the CPU")
        if side not in ("cpu", "gpu"):
            raise ValueError(f"FE_DEVICE_PLACE: {name}:{side} (cpu or gpu)")
        out[name] = side
    return out


def wanted():
    """True when any switch of this module asks for more than the plain device path."""
    cfg = gsv.settings()
    if cfg["solver"] != "direct" or cfg["precision"] != "fp64":
        return True
    if pp.enabled():
        return True
    if os.environ.get("FE_DEVICE_PLACE", "").strip() != "":
        return True
    return False


def make_path(op, B, V, W, tets, Dfix, members, gdirect, log, nodes=None, n=None, n3=None, reinf=None, near=None, body=None,
              springs=None, Kx=None):
    """The device path of a run: the plain one (gpu_newton.DevicePath) unless a switch of this module is set or the run has members
    (rovings, springs, linear members Kx) for the device."""
    plain = reinf is None and not springs and Kx is None
    if not wanted() and (plain or os.environ.get("FE_DEVICE_D1") == "1"):
        return gn.DevicePath(op, B, V, W, tets, Dfix, members, gdirect, log)
    return SolverPath(op, B, V, W, tets, Dfix, members, gdirect, log, reinf=reinf, near=near, body=body, springs=springs, Kx=Kx)


class SolverPath(gn.DevicePath):
    """The device path with the solver families, the placement of the law and the rovings, and the phase profile."""

    def __init__(self, op, B, V, W, tets, Dfix, members, gdirect=None, log=print, reinf=None, near=None, body=None, springs=None,
                 Kx=None):
        super().__init__(op, B, V, W, tets, Dfix, members, gdirect, log)
        self.cfg = gsv.settings()
        self.place = placement()
        self.law_on_device = self.place["law"] == "gpu"
        self.custom = self.cfg["solver"] != "direct" or self.cfg["precision"] != "fp64"
        self.xp = gsv.array_module(gdirect is not None)
        self.near = near
        self.body = body
        self.pattern = None
        self.solvers = None
        self.mf = None
        self.prof = pp.enabled()
        self.reinf = reinf
        self.drov = None
        if reinf is not None and self.place["rovings"] == "gpu" and getattr(reinf, "rupture_w", 0.0) > 0.0:
            # the gradual rupture has no device kernel (gpu_rovings): an error, no longer a silent move of the rovings to the host
            # (coordinator, 28 Nov 2026: a "gpu" run is always fully GPU); FE_DEVICE_PLACE=rovings:cpu places them there on purpose
            raise ValueError("FE_DEVICE=gpu: the gradual rupture of the rovings (rupture_w > 0) has no device kernel; run it with "
                             "FE_DEVICE=cpu, or FE_DEVICE_PLACE=rovings:cpu to place the rovings on the host on purpose")
        if reinf is not None and self.place["rovings"] == "gpu" or (reinf is not None and self.prof and getattr(reinf, "rupture_w", 0.0) == 0.0):
            from . import gpu_rovings as gr
            self.drov = gr.DeviceRovings(reinf, self.dev)
        from . import gpu_members as gmb
        wp.load_module(module=gmb.__name__, device=self.dev)
        self.dbond = None                               # bond="slip": the bond springs of the roving nodes (fesolver/gpu_members.py)
        if self.drov is not None and getattr(reinf, "bond_member", None) is not None:
            self.dbond = gmb.DeviceBond(reinf.bond_member, self.dev)
        self.springs = list(springs or [])
        self.drows = {}                                 # id(spring) -> gpu_members.DeviceRows (the springs placed on the GPU)
        self.dlin = None                                # the linear members Kx on the GPU
        if self.place["springs"] == "gpu":
            for sg in self.springs:
                self.drows[id(sg)] = gmb.DeviceRows(sg, self.dev)
            if Kx is not None:
                self.dlin = gmb.DeviceLinear(Kx, self.dev)
        self.springs_on_device = self.place["springs"] == "gpu"
        self.host_B = None
        if self.prof:                                   # host copies for the CPU shadows of the strains and the assembly
            self.host_B = [np.asarray(b, float) for b in B]
            self.host_w = [V * np.broadcast_to(np.asarray(W[g], float), (len(tets),)) for g in range(len(B))]
            self.host_dofs = self.dofs.numpy().astype(np.int64)
            self.chol = None                            # the CHOLMOD factor of the shadow (its symbolic part kept)
        log(f"  device path, study switches: solver {self.cfg['solver']}/{self.cfg['prec']}/{self.cfg['op']}/{self.cfg['precision']}, "
            f"placement {self.place}, profile {'on' if self.prof else 'off'}")

    # ------------------------------------------------------------------------------------------ strains
    def strains(self, u):
        t0 = time.time()
        un = np.ascontiguousarray(np.asarray(u, float)[:self.op.n])
        if len(un) < self.op.n:
            un = np.concatenate([un, np.zeros(self.op.n - len(un))])
        c0 = pp.clock()
        wp.copy(self.u, wp.array(un, dtype=f8, device=self.dev))
        self._sync()
        c1 = pp.clock()
        wp.launch(gn._strain_k, dim=(self.ngp, self.T), inputs=[self.B, self.u, self.dofs, self.eps], device=self.dev)
        self._sync()
        c2 = pp.clock()
        out = self.eps.numpy().reshape(self.ngp * self.T, 6)
        c3 = pp.clock()
        pp.add("strains", "gpu", c2 - c1)
        pp.transfer("strains", (c1 - c0) + (c3 - c2), un.nbytes + out.nbytes)
        if pp.shadow_due("strains"):
            w0 = pp.clock()
            s0 = w0
            ue = un[self.host_dofs]
            parts = []
            for g in range(self.ngp):
                parts.append(np.einsum("tij,tj->ti", self.host_B[g], ue))
            np.concatenate(parts, axis=0)
            pp.shadow("strains", "cpu", pp.clock() - s0, c2 - c1)
            pp.overhead(pp.clock() - w0)
        dt = time.time() - t0
        self.stats["strains"] += dt
        self.stats["strains_max"] = max(self.stats["strains_max"], dt)
        self.stats["calls_strains"] += 1
        self.t_strains_done = time.time()
        return out

    # ------------------------------------------------------------------------------------------ internal force and blocks
    def assemble(self, sigs, Ds):
        t0 = time.time()
        if self.t_strains_done is not None:
            self.stats["law"] += t0 - self.t_strains_done
            self.t_strains_done = None
        c0 = pp.clock()
        sig = np.ascontiguousarray(np.stack([np.asarray(s, float) for s in sigs]))
        sig_d = wp.array(sig, dtype=f8, device=self.dev)
        D_d = None
        D = None
        if Ds is not None:
            D = np.ascontiguousarray(np.stack([np.broadcast_to(np.asarray(d, float), (self.T, 6, 6)) for d in Ds]))
            D_d = wp.array(D, dtype=f8, device=self.dev)
        self._sync()
        c1 = pp.clock()
        self.f.zero_()
        wp.launch(gn._force_k, dim=(self.ngp, self.T), inputs=[self.B, sig_d, self.wv, self.dofs, self.f], device=self.dev)
        self._sync()
        c2 = pp.clock()
        blocks = None
        if D_d is not None:
            if self.cfg["op"] == "mf":
                blocks = gn.DeviceBlocks(None, elements=True)   # matrix-free: the blocks only when a preconditioner is built
            else:
                out = wp.zeros(self.nb9, dtype=f8, device=self.dev)
                wp.launch(gn._blocks_k, dim=(self.T, self.m, self.m), inputs=[self.B, D_d, self.wv, self.pos, out], device=self.dev)
                blocks = gn.DeviceBlocks(out, elements=True)
            blocks.Dpts = D_d
        self._sync()
        c3 = pp.clock()
        f = self.f.numpy()[:self.n3].copy()
        c4 = pp.clock()
        pp.add("force", "gpu", c2 - c1)
        if D_d is not None:
            pp.add("tangent", "gpu", c3 - c2)
        pp.transfer("force", (c1 - c0) + (c4 - c3), sig.nbytes + f.nbytes + (0 if D is None else D.nbytes))
        if pp.shadow_due("force"):
            w0 = pp.clock()
            self._shadow_assembly(sig, D, c2 - c1, c3 - c2)
            pp.overhead(pp.clock() - w0)
        self.stats["assemble"] += time.time() - t0
        self.stats["calls_assemble"] += 1
        return f, blocks

    def _shadow_assembly(self, sig, D, gpu_force, gpu_blocks):
        """The CPU assembly of nonlinear.internal_and_tangent (assemble): f += w B^T sig, Ke += w B^T D B, then fe_struct.blocks."""
        s0 = pp.clock()
        f = np.zeros(self.op.n)
        for g in range(self.ngp):
            Bg = self.host_B[g]
            f_e = self.host_w[g][:, None] * (Bg.transpose(0, 2, 1) @ sig[g][:, :, None])[:, :, 0]
            np.add.at(f, self.host_dofs.ravel(), f_e.ravel())
        s1 = pp.clock()
        pp.shadow("force", "cpu", s1 - s0, gpu_force)
        if D is not None:
            Ke = np.zeros((self.T, self.host_B[0].shape[2], self.host_B[0].shape[2]))
            for g in range(self.ngp):
                Bg = self.host_B[g]
                Ke += self.host_w[g][:, None, None] * (np.transpose(Bg, (0, 2, 1)) @ (D[g] @ Bg))
            self.op.blocks(Ke)
            pp.shadow("tangent", "cpu", pp.clock() - s1, gpu_blocks)

    def _materialise(self, D):
        """The blocks of a matrix-free tangent, assembled now (at the build of a preconditioner): concrete + members + fixed part."""
        if D.arr is not None:
            return D
        out = wp.zeros(self.nb9, dtype=f8, device=self.dev)
        wp.launch(gn._blocks_k, dim=(self.T, self.m, self.m), inputs=[self.B, D.conc.Dpts, self.wv, self.pos, out], device=self.dev)
        wp.launch(gn._axpy_k, dim=self.nb9, inputs=[f8(1.0), D.aux, out], device=self.dev)
        D.arr = out
        return D

    def tangent(self, Ke, ks):
        if self.cfg["op"] != "mf":
            return super().tangent(Ke, ks)
        # matrix-free: the members and the fixed part as their own small blocks; the concrete stays as its point matrices
        t0 = time.time()
        aux = wp.zeros(self.nb9, dtype=f8, device=self.dev)
        for (pos, v, shape), k in zip(self.r1, ks):
            if k is None:
                continue
            k_d = k if isinstance(k, wp.array) else wp.array(np.ascontiguousarray(k, dtype=float), dtype=f8, device=self.dev)
            wp.launch(gn._rank1_k, dim=shape, inputs=[pos, v, k_d, aux], device=self.dev)
        wp.launch(gn._axpy_k, dim=self.nb9, inputs=[f8(1.0), self.Dfix, aux], device=self.dev)
        self._sync()
        D = gn.DeviceBlocks(None)
        D.conc = Ke
        D.aux = aux
        self.stats["tangent"] += time.time() - t0
        self.stats["calls_tangent"] += 1
        return D

    def matvec(self, D, x):
        if isinstance(D, gn.DeviceBlocks) and D.arr is None:
            mf = self._mf()
            mf.set_tangent(D.conc.Dpts, D.aux)
            t0 = time.time()
            f, y = mf.full_apply(wp.array(np.ascontiguousarray(np.asarray(x, float)), dtype=f8, device=self.dev))
            out = f.numpy() + y.numpy()
            self.stats["matvec"] += time.time() - t0
            return out
        return super().matvec(D, x)

    def _mf(self):
        if self.mf is None:
            from . import gpu_mf as gm
            self.mf = gm.MatrixFree(self.op, self.B, self.wv, self.dofs, self.ngp, self.T, self.dev, self.xp)
            self.mf.bind_blocks(self.bA, self.bB)
        return self.mf

    # ------------------------------------------------------------------------------------------ laws
    def response_m7(self, eps, state, mat, h, want_D):
        c0 = pp.clock()
        out = super().response_m7(eps, state, mat, h, want_D)
        c1 = pp.clock()
        pp.add("law", "gpu", c1 - c0)
        if pp.shadow_due("law"):
            from . import microplane as mpl
            w0 = pp.clock()
            st = {k: np.array(v, copy=True) for k, v in state.items()}
            e2 = np.array(eps, copy=True)
            s0 = pp.clock()
            mpl.response_m7(e2, st, mat, h=h, want_D=want_D)
            pp.shadow("law", "cpu", pp.clock() - s0, c1 - c0)
            pp.overhead(pp.clock() - w0)
        return out

    def response_crack(self, eps, mat, Lt, Xe, frame, has, kt, kc, freeze, ft, sr, want, Lt_pt=None, sc_pt=None):
        c0 = pp.clock()
        out = super().response_crack(eps, mat, Lt, Xe, frame, has, kt, kc, freeze, ft, sr, want, Lt_pt=Lt_pt, sc_pt=sc_pt)
        c1 = pp.clock()
        pp.add("law", "gpu", c1 - c0)
        return out

    # ------------------------------------------------------------------------------------------ rovings
    def rovings_add(self, ut, f_):
        """The internal force of the rovings into f_ on the side FE_DEVICE_PLACE gives them; the other side as the shadow."""
        r = self.reinf
        on_gpu = self.place["rovings"] == "gpu"
        if on_gpu:
            c0 = pp.clock()
            self.drov.sync_broken()                     # the rupture state the host committed
            u_d = wp.array(np.ascontiguousarray(np.asarray(ut, float)), dtype=f8, device=self.dev)
            fr = wp.zeros(len(ut), dtype=f8, device=self.dev)
            self._sync()
            c1 = pp.clock()
            self.drov.add(u_d, fr)
            if self.dbond is not None:                  # bond="slip": the bond of every roving node on its slip dof
                self.dbond.add(u_d, fr)
            self._sync()
            c2 = pp.clock()
            f_ += fr.numpy()[:len(f_)]
            c3 = pp.clock()
            pp.add("rovings", "gpu", c2 - c1)
            pp.transfer("rovings", (c1 - c0) + (c3 - c2), 3 * 8 * len(ut))
            if pp.shadow_due("rovings"):
                s0 = pp.clock()
                r.add(ut, np.zeros_like(f_))
                pp.shadow("rovings", "cpu", pp.clock() - s0, c2 - c1)
                pp.overhead(pp.clock() - s0)
            return
        c0 = pp.clock()
        r.add(ut, f_)
        c1 = pp.clock()
        pp.add("rovings", "cpu", c1 - c0)
        if self.drov is not None and pp.shadow_due("rovings"):
            t0 = pp.clock()
            self.drov.sync_broken()
            u_d = wp.array(np.ascontiguousarray(np.asarray(ut, float)), dtype=f8, device=self.dev)
            fr = wp.zeros(len(ut), dtype=f8, device=self.dev)
            self._sync()
            t1 = pp.clock()
            self.drov.add(u_d, fr)
            self._sync()
            t2 = pp.clock()
            fr.numpy()
            t3 = pp.clock()
            pp.shadow("rovings", "gpu", t2 - t1, c1 - c0)
            pp.transfer("rovings", (t1 - t0) + (t3 - t2), 3 * 8 * len(ut))
            pp.overhead(t3 - t0)

    def springs_add(self, ut, f_, Kx, springs):
        """The linear members (Kx u) and the one-sided rows (Unilateral, MatchedContact) into f_: on the GPU when placed there
        (fesolver/gpu_members.py, 28 Nov 2026), else on the host as nonlinear.solve adds them (timed as the phase "springs")."""
        if not self.springs_on_device:
            c0 = pp.clock()
            if Kx is not None:
                f_ += Kx @ ut
            for sg in springs:
                sg.add(ut, f_)
            pp.add("springs", "cpu", pp.clock() - c0)
            return
        c0 = pp.clock()
        u_d = wp.array(np.ascontiguousarray(np.asarray(ut, float)), dtype=f8, device=self.dev)
        fr = wp.zeros(len(ut), dtype=f8, device=self.dev)
        if Kx is not None:
            self.dlin.add(u_d, fr)
        for sg in springs:
            self.drows[id(sg)].add(u_d, fr)
        self._sync()
        c1 = pp.clock()
        f_ += fr.numpy()[:len(f_)]
        pp.add("springs", "gpu", c1 - c0)

    def augment(self, sg, u):
        """The augment hook of nonlinear.solve for one member (the matched joint): the overlaps and the updated multipliers of its
        rows on the GPU, the convergence test of MatchedContact.augment on the host with them."""
        d = self.drows.get(id(sg))
        if d is None or not d.matched:
            return sg.augment(u)
        u_d = wp.array(np.ascontiguousarray(np.asarray(u, float)), dtype=f8, device=self.dev)
        return sg.augment(u, pl=d.trial(u_d))

    def member_stiffs(self, members, ut):
        """The stiffnesses of the members for the tangent; the rovings (and their bond) and the springs on the GPU when placed
        there, kept on the device (wp.array) for the tangent."""
        out = []
        u_d = None
        for m in members:
            dm = None
            if self.place["rovings"] == "gpu" and m is self.reinf:
                dm = self.drov
            elif self.dbond is not None and m is self.dbond.m:
                dm = self.dbond
            elif id(m) in self.drows:
                dm = self.drows[id(m)]
            if dm is None:
                c0 = pp.clock()
                out.append(m.stiff(ut))
                if m is not self.reinf:
                    pp.add("springs_stiff", "cpu", pp.clock() - c0)
                continue
            if u_d is None:
                u_d = wp.array(np.ascontiguousarray(np.asarray(ut, float)), dtype=f8, device=self.dev)
            out.append(wp.clone(dm.stiff(u_d)))
        return out

    def phase(self, name, seconds):
        """A phase timed by nonlinear.solve itself (the line search, with the residual evaluations in it) into the profile."""
        pp.add(name, "cpu", seconds)

    # ------------------------------------------------------------------------------------------ norms
    def norm(self, rf):
        """The residual norm of a Newton iteration, on the host as before (the same number); the GPU shadow puts the vector on the
        device and takes its norm there."""
        c0 = pp.clock()
        rn = np.linalg.norm(rf)
        c1 = pp.clock()
        pp.add("norms", "cpu", c1 - c0)
        if self.prof and self.xp is not np and pp.shadow_due("norms"):
            t0 = pp.clock()
            v = self.xp.asarray(rf)
            self.xp.cuda.Device().synchronize()
            t1 = pp.clock()
            float(self.xp.linalg.norm(v))
            t2 = pp.clock()
            pp.shadow("norms", "gpu", t2 - t1, c1 - c0)
            pp.transfer("norms", t1 - t0, rf.nbytes)
            pp.overhead(pp.clock() - t0)
        return rn

    # ------------------------------------------------------------------------------------------ reduction, factor, solve
    def reduced(self, D):
        c0 = pp.clock()
        vals = super().reduced(D)
        pp.add("reduce", "gpu", pp.clock() - c0)
        if pp.shadow_due("reduce"):
            w0 = pp.clock()
            Dh = D.arr.numpy().reshape(-1, 3, 3)
            s0 = pp.clock()
            self.op._reduced(Dh)
            pp.shadow("reduce", "cpu", pp.clock() - s0)
            pp.overhead(pp.clock() - w0)
        return vals

    def factor(self, D):
        if not self.custom:
            c0 = pp.clock()
            h = super().factor(D)
            pp.add("factor", "gpu", pp.clock() - c0)
            if self.prof and pp.shadow_due("factor"):
                self._shadow_factor(D)
            return _Timed(self, h)
        return self._custom(D)

    def _shadow_factor(self, D):
        """CHOLMOD as the CPU run factorises (fe_struct.Structure.factor): the reduced matrix in the METIS order found once, then
        cho_factor(order="natural") on it. The first shadow finds the order (timed apart as factor_first, with its analysis); the
        permutation into that order is outside the timer (the CPU run builds its matrix in that order directly, P D). The
        factorize() of a kept sksparse 0.5 factor was not used: on the test block it took 5x a fresh cho_factor (Mac, 24 Nov 2026)."""
        import scipy.sparse as sp
        import sksparse.cholmod as ch
        w0 = pp.clock()
        Ku = self.op._reduced(D.arr.numpy().reshape(-1, 3, 3))
        if self.chol is None:
            s0 = pp.clock()
            self.chol = ch.cho_factor(Ku, supernodal_mode="supernodal", order="metis")
            pp.shadow("factor_first", "cpu", pp.clock() - s0)
            self.chol_perm = np.asarray(self.chol.perm).ravel()
            self.chol_natural = False
        else:
            F = (Ku + sp.triu(Ku, 1).T).tocsr()
            p = self.chol_perm
            Kp = sp.triu(F[p][:, p], format="csc")
            Kp.sort_indices()
            s0 = pp.clock()
            self.chol = ch.cho_factor(Kp, supernodal_mode="supernodal", order="natural")
            pp.shadow("factor", "cpu", pp.clock() - s0)
            self.chol_natural = True
        pp.overhead(pp.clock() - w0)

    def _custom(self, D):
        xp = self.xp
        cfg = self.cfg
        if self.pattern is None:
            perm = getattr(self.op, "perm", None)
            self.pattern = gsv.ReducedPattern(self.op.indptr, self.op.indices, self.op.nr, xp, perm)
        if self.solvers is None:
            self.solvers = gsv.DeviceSolvers(cfg, xp, self.near, self.body, self.log)
        from . import gpu_mf as gm
        c0 = pp.clock()
        if cfg["op"] == "assembled":
            vals = self.reduced(D)
            A, diag = self.pattern.matrix(gm.from_warp(vals, xp))
            A_op = lambda v: A @ v                                   # noqa: E731
            A_host = lambda: self.pattern.host(A)                    # noqa: E731
        else:
            mf = self._mf()
            mf.set_tangent(D.conc.Dpts, D.aux)
            A_op = mf.apply
            diag = mf.diagonal() if cfg["prec"] in ("jacobi", "chebyshev") else None

            def A_host():
                Dm = self._materialise(D)
                return self.pattern.host(self.pattern.matrix(gm.from_warp(self.reduced(Dm), xp))[0])
        h = self.solvers.handle(A_host, A_op, diag)
        self._sync()
        pp.add("factor", "gpu", pp.clock() - c0)
        self.stats["factors"] += 1
        return _Timed(self, h)

    def summary(self):
        s = super().summary()
        if self.solvers is not None:
            s["solver"] = self.solvers.summary()
        if self.solvers is not None:
            self.solvers.write_stats()
        prof = os.environ.get("FE_PROFILE_OUT")
        if prof:
            pp.write(prof)
        return s


class _Timed:
    """A solve handle with the solve phase timed (and shadowed by CHOLMOD under FE_PROFILE)."""

    def __init__(self, path, h):
        self.path = path
        self.h = h

    def solve(self, b):
        c0 = pp.clock()
        x = self.h.solve(b)
        c1 = pp.clock()
        pp.add("solve", "gpu", c1 - c0)
        p = self.path
        if p.prof and p.chol is not None and pp.shadow_due("solve"):
            w0 = pp.clock()
            bb = np.asarray(b, float)
            if p.chol_natural:
                bb = bb[p.chol_perm]                    # the right-hand side in the order of the shadow factor
            s0 = pp.clock()
            p.chol.solve(bb)
            pp.shadow("solve", "cpu", pp.clock() - s0, c1 - c0)
            pp.overhead(pp.clock() - w0)
        return x
