"""H6 multi-GPU: distributed Jacobi-PCG and pipelined CG over the GPUs of one node, with NCCL (CuPy).

Partition: the free DOFs of the box problem (clamped at z = 0) are ordered node plane by node plane in z
(DOF = 3*node + c, node id = i + (nx+1)(j + (ny+1)k)). Each GPU (one process, one rank) owns a slab of whole
z planes. A Hex8 row couples only the planes k-1, k, k+1, so before every SpMV a rank needs one plane from each
neighbour (the halo): 3 (nx+1)(ny+1) values, sent and received with NCCL send/recv. Dot products are a local
cuBLAS dot plus one NCCL allReduce.

- `partition(K_ff, b, plane_size, p)`  host side: the CSR rows of each rank, columns shifted to its extended
                                        vector [left halo | own | right halo]
- `run_rank(...)`                       one process: NCCL communicator, local operator, the solvers
- `solve(...)`                          spawns p processes and returns iterations, times and the solution

Per iteration: PCG = 1 halo exchange + 3 allReduce of one number (p^T A p, r^T r for the stopping test,
r^T z); pipelined CG = 1 halo exchange + 1 allReduce of three numbers. Same operations in the same order as
krylov.cg / krylov.pipelined_cg with Jacobi; with p = 1 it is the single-GPU run of the same code.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp


# ------------------------------------------------------------------------------------------------ host side
def partition(K_ff: sp.csr_matrix, b: np.ndarray, plane_size: int, p: int, folder: Path):
    """Write rank r's rows (CSR, columns relative to its extended vector), right-hand side and diagonal to
    folder/rank<r>.npz. Returns the row ranges [(start, stop), ...]."""
    n = K_ff.shape[0]
    if n % plane_size:
        raise ValueError("the free DOFs must be whole z planes")
    planes = n // plane_size
    if planes < p:
        raise ValueError(f"{planes} planes cannot be split over {p} ranks")
    bounds = np.linspace(0, planes, p + 1).round().astype(int)
    ranges = []
    diag = K_ff.diagonal()
    folder.mkdir(parents=True, exist_ok=True)
    for r in range(p):
        start = int(bounds[r]) * plane_size
        stop = int(bounds[r + 1]) * plane_size
        left = plane_size if r > 0 else 0
        rows = K_ff[start:stop]
        cols = rows.indices.astype(np.int64)
        if cols.min() < start - left or cols.max() >= stop + (plane_size if r < p - 1 else 0):
            raise ValueError("a row couples more than one neighbour plane: not a slab-local stencil")
        local_indices = (cols - (start - left)).astype(np.int32)
        np.savez(folder / f"rank{r}.npz", indptr=rows.indptr.astype(np.int64), indices=local_indices,
                 data=rows.data, b=b[start:stop], diag=diag[start:stop], start=start, stop=stop,
                 left=left, right=plane_size if r < p - 1 else 0, plane=plane_size)
        ranges.append((start, stop))
    return ranges


# ------------------------------------------------------------------------------------------------ one rank
class _Rank:
    """The local operator and the collective operations of one rank."""

    def __init__(self, rank, p, uid, folder):
        import cupy as cp
        from cupy.cuda import nccl

        from .gpu import GpuCsr
        self.cp = cp
        self.nccl = nccl
        self.rank = rank
        self.p = p
        cp.cuda.Device(rank).use()
        self.comm = nccl.NcclCommunicator(p, uid, rank)
        d = np.load(folder / f"rank{rank}.npz")
        self.left = int(d["left"])
        self.right = int(d["right"])
        self.plane = int(d["plane"])
        self.n_own = int(d["stop"]) - int(d["start"])
        self.start = int(d["start"])
        n_ext = self.left + self.n_own + self.right
        indptr = d["indptr"]
        if indptr[-1] >= 2**31:
            raise ValueError("local nnz >= 2^31: use more ranks")
        A = sp.csr_matrix((d["data"], d["indices"], indptr.astype(np.int32)), shape=(self.n_own, n_ext))
        self.A = GpuCsr(A, kernel="vector")
        self.b = cp.asarray(d["b"])
        self.m_inv = 1.0 / cp.asarray(d["diag"])
        self.ext = cp.zeros(n_ext)
        self.red = cp.zeros(3)
        self.halo_calls = 0
        self.allreduce_calls = 0

    def stream(self):
        return self.cp.cuda.get_current_stream().ptr

    def matvec(self, v):
        """y_own = A_local [halo_left | v | halo_right]; the halo planes come from the neighbours."""
        cp, nccl = self.cp, self.nccl
        L, n, P = self.left, self.n_own, self.plane
        self.ext[L:L + n] = v
        if self.p > 1:
            s = self.stream()
            nccl.groupStart()
            if self.left:
                self.comm.send(self.ext.data.ptr + 8 * L, P, nccl.NCCL_FLOAT64, self.rank - 1, s)
                self.comm.recv(self.ext.data.ptr, P, nccl.NCCL_FLOAT64, self.rank - 1, s)
            if self.right:
                self.comm.send(self.ext.data.ptr + 8 * (L + n - P), P, nccl.NCCL_FLOAT64, self.rank + 1, s)
                self.comm.recv(self.ext.data.ptr + 8 * (L + n), P, nccl.NCCL_FLOAT64, self.rank + 1, s)
            nccl.groupEnd()
            self.halo_calls += 1
        return self.A @ self.ext

    def allreduce(self, values):
        """Sum over the ranks of a short list of 0-d device arrays; returns a device array (no host read)."""
        cp, nccl = self.cp, self.nccl
        k = len(values)
        for i in range(k):
            self.red[i] = values[i]
        if self.p > 1:
            self.comm.allReduce(self.red.data.ptr, self.red.data.ptr, k, nccl.NCCL_FLOAT64, nccl.NCCL_SUM,
                                self.stream())
        self.allreduce_calls += 1
        return self.red[:k].copy()

    def dot(self, a, b):
        return self.allreduce([a @ b])[0]


def _pcg(R, tol, maxiter):
    """krylov.cg with Jacobi, distributed. Returns x_own, iterations, converged."""
    cp = R.cp
    x = cp.zeros(R.n_own)
    r = R.b.copy()
    b_norm = float(cp.sqrt(R.dot(R.b, R.b)))
    z = R.m_inv * r
    p = z.copy()
    rz = R.dot(r, z)
    for k in range(1, maxiter + 1):
        Ap = R.matvec(p)
        alpha = rz / R.dot(p, Ap)
        x += alpha * p
        r -= alpha * Ap
        rel = float(cp.sqrt(R.dot(r, r))) / b_norm          # the one host read per iteration
        if rel < tol:
            return x, k, True
        z = R.m_inv * r
        rz_new = R.dot(r, z)
        beta = rz_new / rz
        p = z + beta * p
        rz = rz_new
    return x, maxiter, False


def _pipelined(R, tol, maxiter):
    """krylov.pipelined_cg with Jacobi, distributed: one allReduce of (r.u, w.u, r.r) per iteration."""
    cp = R.cp
    x = cp.zeros(R.n_own)
    b_norm = float(cp.sqrt(R.dot(R.b, R.b)))
    r = R.b.copy()
    u = R.m_inv * r
    w = R.matvec(u)
    z = q = s = p = None
    gamma_old = alpha = None
    for i in range(maxiter + 1):
        red = R.allreduce([r @ u, w @ u, r @ r])
        gamma = red[0]
        delta = red[1]
        rr_host = float(red[2])
        if np.sqrt(rr_host) / b_norm < tol:
            return x, i, True
        if i == maxiter:
            break
        m = R.m_inv * w
        nvec = R.matvec(m)
        if i == 0:
            alpha = gamma / delta
            z, q, s, p = nvec, m, w.copy(), u.copy()
        else:
            beta = gamma / gamma_old
            alpha = gamma / (delta - beta * gamma / alpha)
            z = nvec + beta * z
            q = m + beta * q
            s = w + beta * s
            p = u + beta * p
        x += alpha * p
        r = r - alpha * s
        u = u - alpha * q
        w = w - alpha * z
        gamma_old = gamma
    return x, maxiter, False


def run_rank(rank, p, uid, folder, method, tol, maxiter, repeats, out):
    R = _Rank(rank, p, uid, Path(folder))
    cp = R.cp
    solver = _pcg if method == "pcg" else _pipelined
    best = float("inf")
    x = None
    its = 0
    conv = False
    for rep in range(repeats + 1):                     # repetition 0 is the warm-up (kernel compilation)
        R.halo_calls = 0
        R.allreduce_calls = 0
        R.dot(R.b, R.b)                                # all ranks start together
        cp.cuda.Device().synchronize()
        t0 = time.perf_counter()
        x, its, conv = solver(R, tol, maxiter)
        cp.cuda.Device().synchronize()
        t = time.perf_counter() - t0
        if rep > 0:
            best = min(best, t)
    halo_calls = R.halo_calls
    allreduce_calls = R.allreduce_calls
    # true residual ||b - A x|| / ||b|| over all ranks
    res = R.b - R.matvec(x)
    rr = float(R.dot(res, res))
    bb = float(R.dot(R.b, R.b))
    np.save(Path(folder) / f"x{rank}.npy", x.get())
    out.put(dict(rank=rank, time_s=best, iterations=its, converged=conv, true_residual=np.sqrt(rr / bb),
                 halo_calls=halo_calls, allreduce_calls=allreduce_calls, n_own=R.n_own,
                 halo_doubles=R.left + R.right))


def solve(K_ff, b, plane_size, p, method="pcg", tol=1e-8, maxiter=None, repeats=2, folder=None):
    """Distributed solve on GPUs 0..p-1 of this node. Returns (x, info dict); time = slowest rank, best of
    `repeats` after one warm-up."""
    from cupy.cuda import nccl
    folder = Path(folder or os.environ.get("TMPDIR", "/tmp")) / f"multigpu_p{p}"
    partition(K_ff, b, plane_size, p, folder)
    uid = nccl.get_unique_id()
    maxiter = 10 * K_ff.shape[0] if maxiter is None else maxiter
    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    procs = [ctx.Process(target=run_rank, args=(r, p, uid, str(folder), method, tol, maxiter, repeats, out))
             for r in range(p)]
    for pr in procs:
        pr.start()
    results = [out.get() for _ in range(p)]
    for pr in procs:
        pr.join()
        if pr.exitcode != 0:
            raise RuntimeError(f"a rank failed (exit code {pr.exitcode})")
    results.sort(key=lambda d: d["rank"])
    x = np.concatenate([np.load(folder / f"x{r}.npy") for r in range(p)])
    info = dict(p=p, method=method, time_s=max(d["time_s"] for d in results), iterations=results[0]["iterations"],
                converged=all(d["converged"] for d in results), true_residual=results[0]["true_residual"],
                halo_calls=results[0]["halo_calls"], allreduce_calls=results[0]["allreduce_calls"],
                halo_doubles_per_exchange=sum(d["halo_doubles"] for d in results),
                rows_per_rank=[d["n_own"] for d in results])
    return x, info
