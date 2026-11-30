"""Option B prototype: the search loop rewritten so that the M-k curves of a whole population are solved together.

Every design of the population runs slab_capacity.evaluate in its own thread. Section.moment_curvature is replaced by a request to a
batcher: when every live design waits on a curve, the batcher solves all pending curves in ONE compiled call, parallel over the curves
(numba prange, all cores, no GIL), and wakes the designs. The tuning logic of evaluate is untouched, so the results are those of A.
"""
import sys, threading
import numpy as np
from numba import njit, prange
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "2_simulation", "05_nonlinear_solver"))
from fesolver import moment_curvature as mc
from fesolver import mk_kernels as kk


@njit(parallel=True, cache=True)
def curves(KAP, Z, B, NF, DZ, Z0, ZR, AR, CR, NR, P):
    nc, nk = KAP.shape
    KS, MS, ES = np.zeros((nc, nk + 1)), np.zeros((nc, nk + 1)), np.zeros((nc, nk + 1))
    N, KIND, KF, MF = np.zeros(nc, np.int64), np.zeros(nc, np.int64), np.zeros(nc), np.zeros(nc)
    for i in prange(nc):
        ks, ms, es, n, kind, kf, mf = kk.curve(KAP[i], Z[i, :NF[i]], B[i, :NF[i]], DZ[i], Z0[i], ZR[i, :NR[i]], AR[i, :NR[i]], CR[i, :NR[i]], P[i])
        KS[i], MS[i], ES[i], N[i], KIND[i], KF[i], MF[i] = ks, ms, es, n, kind, kf, mf
    return KS, MS, ES, N, KIND, KF, MF


class Batcher:
    def __init__(self, n_live):
        self.cv, self.live, self.pending, self.batches, self.sizes = threading.Condition(), n_live, [], 0, []

    def _solve(self):
        reqs, self.pending = self.pending, []
        nk = max(len(r["kap"]) for r in reqs)
        nf, nr = max(len(r["z"]) for r in reqs), max(max(len(r["z_r"]) for r in reqs), 1)
        n = len(reqs)
        KAP = np.zeros((n, nk)); Z = np.zeros((n, nf)); B = np.zeros((n, nf)); ZR = np.zeros((n, nr)); AR = np.zeros((n, nr)); CR = np.zeros((n, nr))
        NF, NR = np.zeros(n, np.int64), np.zeros(n, np.int64); DZ, Z0 = np.zeros(n), np.zeros(n); P = np.zeros((n, 11))
        for i, r in enumerate(reqs):
            assert len(r["kap"]) == nk
            KAP[i] = r["kap"]; NF[i] = len(r["z"]); Z[i, :NF[i]] = r["z"]; B[i, :NF[i]] = r["b"]
            NR[i] = len(r["z_r"]); ZR[i, :NR[i]] = r["z_r"]; AR[i, :NR[i]] = r["a_r"]; CR[i, :NR[i]] = r["c_r"]
            DZ[i], Z0[i], P[i] = r["dz"], r["z0"], r["p"]
        KS, MS, ES, N, KIND, KF, MF = curves(KAP, Z, B, NF, DZ, Z0, ZR, AR, CR, NR, P)
        for i, r in enumerate(reqs):
            n_i = int(N[i]); ks, ms, es = KS[i, :n_i].copy(), MS[i, :n_i].copy(), ES[i, :n_i].copy(); j = int(np.argmax(ms))
            first = None if KIND[i] == 0 else (("rovings", "concrete")[KIND[i] - 1], float(KF[i]), float(MF[i]))
            r["out"] = dict(kappa=ks, M=ms, eps_0=es, M_R=float(ms[j]), kappa_R=float(ks[j]), first=first)
        self.batches += 1; self.sizes.append(n)

    def request(self, r):
        with self.cv:
            self.pending.append(r)
            if len(self.pending) == self.live:
                self._solve(); self.cv.notify_all()
            while "out" not in r:
                self.cv.wait()
        return r["out"]

    def done(self):
        with self.cv:
            self.live -= 1
            if self.pending and len(self.pending) == self.live:
                self._solve(); self.cv.notify_all()


def evaluate_population(rows):
    import slab_capacity as sc
    bat = Batcher(len(rows))
    orig = mc.Section.moment_curvature

    def mk(self, m, kappa_max=None, n_k=240, tension=True):
        depth = float(self.z.max() - self.z.min())
        kappa_max = kappa_max or 4.0 * m["f_ru"] / m["E_r"] / depth
        z, b, z_r, a_r, c_r = self._arrays()
        return bat.request(dict(kap=np.geomspace(kappa_max * 1e-4, kappa_max, n_k), z=z, b=b, z_r=z_r, a_r=a_r, c_r=c_r,
                                dz=self.dz, z0=self.z_0, p=kk.params_of(m, tension)))
    out = [None] * len(rows)

    def work(i):
        try:
            out[i] = sc.evaluate(dict(rows[i]))
        finally:
            bat.done()
    mc.Section.moment_curvature = mk
    try:
        ts = [threading.Thread(target=work, args=(i,)) for i in range(len(rows))]
        [t.start() for t in ts]; [t.join() for t in ts]
    finally:
        mc.Section.moment_curvature = orig
    return out, bat
