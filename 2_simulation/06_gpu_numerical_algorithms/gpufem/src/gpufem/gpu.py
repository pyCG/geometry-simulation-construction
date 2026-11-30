"""M3 on the device: gpufem operators, Krylov solvers and the multigrid V-cycle on an NVIDIA GPU (CuPy).

Needs CuPy and an NVIDIA GPU; the kernels in gpu_kernels.cu are compiled at run time (NVRTC) for the GPU that
runs them. Every class here is built FROM the CPU object of the earlier milestones, which stays the reference:

- `GpuCsr(A, dtype, kernel)`       CSR SpMV: kernel 'vector' (own, one warp per row), 'scalar' (own, one thread
                                   per row) or 'cusparse' (cupyx.scipy.sparse, cuSPARSE)
- `assemble_hex8(mesh, D, K_cpu)`  Hex8 element stiffness on the GPU, added into the CSR values of K_cpu's
                                   pattern, colour by colour (M2 on the device)
- `GpuMatrixFree(op, mesh)`        the M4 matrix-free Q1/Q2 operator (`MatrixFreeElasticity`) on the device
- `cg`, `pipelined_cg`             krylov.cg and krylov.pipelined_cg, same operations in the same order
- `GpuMultigrid(mg)`               the M5 V-cycle (`GeometricMultigrid`, float64 or float32) on the device

Vectors are cupy arrays. Dot products are cuBLAS calls; the host reads one number per iteration (the stopping
test), every other scalar stays on the device.
"""
from __future__ import annotations

import time
from pathlib import Path

import cupy as cp
import cupyx.scipy.sparse as cpsp
import numpy as np
import scipy.sparse as sp

from . import core
from .krylov import KrylovInfo
from .matrixfree import MatrixFreeElasticity

THREADS = 256

_NAMES = ["spmv_csr_vector<float>", "spmv_csr_vector<double>", "spmv_csr_scalar<float>", "spmv_csr_scalar<double>",
          "hex8_assemble_colour"]
for _p in (1, 2):
    for _t in ("float", "double"):
        _NAMES += [f"mf_apply_colour<{_p}, {_t}>", f"mf_apply_atomic<{_p}, {_t}>"]

_module = None


def _kernel(name: str):
    """The compiled kernel `name` (the module is compiled on the first call)."""
    global _module
    if _module is None:
        source = Path(__file__).with_name("gpu_kernels.cu").read_text()
        _module = cp.RawModule(code=source, options=("-std=c++17",), name_expressions=_NAMES)
    return _module.get_function(name)


def _ctype(dtype) -> str:
    return "double" if np.dtype(dtype) == np.float64 else "float"


def _blocks(n_threads: int) -> int:
    return int(min((n_threads + THREADS - 1) // THREADS, 1 << 20))


def synchronize():
    cp.cuda.Device().synchronize()


def device_name() -> str:
    props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    name = props["name"]
    return name.decode() if isinstance(name, bytes) else str(name)


def structured_colours(elem_index: np.ndarray):
    """8 colours of a structured hex mesh by the parity of the element index: elements of one colour share no
    node (true for Q1 and for Q2 built on the same element grid). Returns a list of int32 device arrays."""
    code = (elem_index[:, 0] % 2) + 2 * (elem_index[:, 1] % 2) + 4 * (elem_index[:, 2] % 2)
    colours = []
    for c in range(8):
        ids = np.flatnonzero(code == c).astype(np.int32)
        if ids.size:
            colours.append(cp.asarray(ids))
    return colours


# ------------------------------------------------------------------------------------------------ CSR
class GpuCsr:
    """A scipy CSR matrix on the device; `@` runs the chosen SpMV kernel."""

    def __init__(self, A, dtype=np.float64, kernel: str = "vector"):
        A = sp.csr_matrix(A)
        if not A.has_sorted_indices:
            A = A.sorted_indices()
        if A.nnz >= 2**31:
            raise ValueError("nnz must be < 2^31 (32-bit CSR offsets)")
        if kernel not in ("vector", "scalar", "cusparse"):
            raise ValueError(f"unknown SpMV kernel {kernel!r}")
        self.dtype = np.dtype(dtype)
        self.shape = A.shape
        self.nnz = A.nnz
        self.kernel = kernel
        self.indptr = cp.asarray(A.indptr.astype(np.int32))
        self.indices = cp.asarray(A.indices.astype(np.int32))
        self.data = cp.asarray(A.data.astype(self.dtype))
        self._diag = None
        self._cusparse = None

    @property
    def nbytes(self) -> int:
        return int(self.data.nbytes + self.indices.nbytes + self.indptr.nbytes)

    def diagonal(self):
        if self._diag is None:
            self._diag = self.as_cusparse().diagonal()
        return self._diag

    def as_cusparse(self):
        if self._cusparse is None:
            self._cusparse = cpsp.csr_matrix((self.data, self.indices, self.indptr), shape=self.shape)
        return self._cusparse

    def to_scipy(self) -> sp.csr_matrix:
        return sp.csr_matrix((self.data.get(), self.indices.get(), self.indptr.get()), shape=self.shape)

    def __matmul__(self, x):
        x = cp.asarray(x, dtype=self.dtype)
        if self.kernel == "cusparse":
            return self.as_cusparse() @ x
        y = cp.empty(self.shape[0], dtype=self.dtype)
        n_rows = self.shape[0]
        if self.kernel == "vector":
            fn = _kernel(f"spmv_csr_vector<{_ctype(self.dtype)}>")
            fn((_blocks(32 * n_rows),), (THREADS,), (np.int32(n_rows), self.indptr, self.indices, self.data, x, y))
        else:
            fn = _kernel(f"spmv_csr_scalar<{_ctype(self.dtype)}>")
            fn((_blocks(n_rows),), (THREADS,), (np.int32(n_rows), self.indptr, self.indices, self.data, x, y))
        return y

    matvec = __matmul__


def assemble_hex8(mesh, D, K_pattern: sp.csr_matrix, order: int = 2) -> GpuCsr:
    """K on the device: Hex8 element stiffness computed on the GPU and added into the values of the CSR pattern
    of `K_pattern` (the full K from `core.assemble`, before Dirichlet elimination). Deterministic: one launch per
    element colour. Returns a GpuCsr with the same pattern."""
    K = GpuCsr(K_pattern, dtype=np.float64)
    K.data[:] = 0.0
    dN, w = core._hex8_tables(order)
    if dN.shape[0] != 8:
        raise ValueError("hex8_assemble_colour is written for the 2 x 2 x 2 Gauss rule")
    conn = cp.asarray(mesh.elements.astype(np.int32))
    nodes = cp.asarray(np.ascontiguousarray(mesh.nodes, dtype=np.float64))
    d_dN = cp.asarray(dN)
    d_w = cp.asarray(w)
    d_D = cp.asarray(np.ascontiguousarray(D, dtype=np.float64))
    bad = cp.zeros(1, dtype=np.int32)
    fn = _kernel("hex8_assemble_colour")
    for elems in structured_colours(mesh.elem_index):
        m = int(elems.size)
        fn((_blocks(m),), (THREADS,), (np.int32(m), elems, conn, nodes, d_dN, d_w, d_D, K.indptr, K.indices,
                                        K.data, bad))
    if int(bad.get()[0]):
        raise ValueError("element(s) inverted (det J <= 0) or a block missing from the CSR pattern")
    return K


# ------------------------------------------------------------------------------------------------ matrix-free
class GpuMatrixFree:
    """`MatrixFreeElasticity` (Q1 or Q2) on the device. `scatter` = 'colour' (deterministic) or 'atomic'.

    `elem_index` is the structured index of the Hex8 elements the Q_p mesh was built on (mesh.elem_index); it
    gives the 8 colours. With fixed DOFs, `@` acts on the free DOFs only, as the CPU operator does."""

    def __init__(self, op: MatrixFreeElasticity, elem_index: np.ndarray, scatter: str = "colour"):
        if op.qm.p not in (1, 2):
            raise ValueError("GPU kernels exist for Q1 and Q2")
        if scatter not in ("colour", "atomic"):
            raise ValueError(f"unknown scatter {scatter!r}")
        self.p = op.qm.p
        self.dtype = op.dtype
        self.scatter = scatter
        self.shape = op.shape
        self.n_full = op.qm.n_dofs
        self.ne = op.qm.n_elements
        NQ = op.dxi_dx.shape[1]
        geo = np.empty((NQ, 10, self.ne), dtype=self.dtype)          # component-major: [q][t][e]
        geo[:, :9, :] = np.transpose(op.dxi_dx.reshape(self.ne, NQ, 9), (1, 2, 0))
        geo[:, 9, :] = op.wdet.T
        self.geo = cp.asarray(np.ascontiguousarray(geo))
        self.conn = cp.asarray(op.qm.elements.astype(np.int32))
        self.Dmat = cp.asarray(op.D.astype(self.dtype))
        self.B1 = cp.asarray(np.ascontiguousarray(op.ref.B, dtype=self.dtype))
        self.D1 = cp.asarray(np.ascontiguousarray(op.ref.D, dtype=self.dtype))
        self.colours = structured_colours(elem_index)
        self.free = None if op.free is None else cp.asarray(op.free)
        self._diag = cp.asarray(op.diagonal())                       # computed on the CPU, element by element
        self._nbytes = int(self.geo.nbytes + self.conn.nbytes)

    @property
    def nbytes(self) -> int:
        return self._nbytes

    def diagonal(self):
        return self._diag

    def apply_full(self, x):
        x = cp.asarray(x, dtype=self.dtype)
        y = cp.zeros(self.n_full, dtype=self.dtype)
        t = _ctype(self.dtype)
        if self.scatter == "atomic":
            fn = _kernel(f"mf_apply_atomic<{self.p}, {t}>")
            fn((_blocks(self.ne),), (THREADS,), (np.int32(self.ne), self.conn, self.geo, self.Dmat, self.B1,
                                                  self.D1, x, y))
            return y
        fn = _kernel(f"mf_apply_colour<{self.p}, {t}>")
        for elems in self.colours:
            m = int(elems.size)
            fn((_blocks(m),), (THREADS,), (np.int32(m), elems, np.int32(self.ne), self.conn, self.geo, self.Dmat,
                                            self.B1, self.D1, x, y))
        return y

    def __matmul__(self, v):
        if self.free is None:
            return self.apply_full(v)
        u = cp.zeros(self.n_full, dtype=self.dtype)
        u[self.free] = v
        return self.apply_full(u)[self.free]

    matvec = __matmul__


# ------------------------------------------------------------------------------------------------ Krylov
def _precond(A, M):
    if M is None or M == "none":
        return lambda r: r.copy()
    if isinstance(M, str):
        if M != "jacobi":
            raise ValueError(f"unknown preconditioner {M!r}")
        m_inv = 1.0 / cp.asarray(A.diagonal(), dtype=cp.float64)
        return lambda r: m_inv * r
    return M


def _true_residual(A, b, x, b_norm):
    if b_norm == 0:
        return 0.0
    r = b - cp.asarray(A @ x, dtype=cp.float64)
    return float(cp.linalg.norm(r)) / b_norm


def cg(A, b, M="jacobi", tol: float = 1e-10, maxiter: int = None, flexible: bool = False):
    """krylov.cg on the device (x0 = 0), same operations in the same order."""
    synchronize()
    t0 = time.perf_counter()
    prec = _precond(A, M)
    b = cp.asarray(b, dtype=cp.float64)
    n = b.shape[0]
    maxiter = 10 * n if maxiter is None else maxiter
    x = cp.zeros(n)
    r = b - cp.asarray(A @ x, dtype=cp.float64)
    b_norm = float(cp.linalg.norm(b))
    name = "fcg" if flexible else "pcg"
    vec = 6 if flexible else 5

    def done(k, conv, hist):
        synchronize()
        t = time.perf_counter() - t0
        return x, KrylovInfo(name, conv, k, t, hist, vec, 2, _true_residual(A, b, x, b_norm))

    if b_norm == 0.0:
        return done(0, True, [0.0])
    history = [float(cp.linalg.norm(r)) / b_norm]
    if history[0] < tol:
        return done(0, True, history)
    z = prec(r)
    p = z.copy()
    rz = r @ z
    for k in range(1, maxiter + 1):
        Ap = cp.asarray(A @ p, dtype=cp.float64)
        alpha = rz / (p @ Ap)
        x += alpha * p
        r -= alpha * Ap
        history.append(float(cp.linalg.norm(r)) / b_norm)    # the one number the host reads per iteration
        if history[-1] < tol:
            return done(k, True, history)
        z_old = z
        z = prec(r)
        rz_new = r @ z
        if flexible:
            beta = (rz_new - r @ z_old) / rz
        else:
            beta = rz_new / rz
        p = z + beta * p
        rz = rz_new
    return done(maxiter, False, history)


def pipelined_cg(A, b, M="jacobi", tol: float = 1e-10, maxiter: int = None):
    """krylov.pipelined_cg on the device (Ghysels & Vanroose 2014, Alg. 4). The three dot products of an
    iteration are three cuBLAS calls on one stream: no overlap with M and A here (that needs a second stream
    or several GPUs); what is measured is the arithmetic and the one host read per iteration."""
    synchronize()
    t0 = time.perf_counter()
    prec = _precond(A, M)
    b = cp.asarray(b, dtype=cp.float64)
    nrow = b.shape[0]
    maxiter = 10 * nrow if maxiter is None else maxiter
    x = cp.zeros(nrow)
    b_norm = float(cp.linalg.norm(b))

    def done(k, conv, hist):
        synchronize()
        t = time.perf_counter() - t0
        return x, KrylovInfo("pipelined-pcg", conv, k, t, hist, 10, 1, _true_residual(A, b, x, b_norm))

    if b_norm == 0.0:
        return done(0, True, [0.0])
    r = b - cp.asarray(A @ x, dtype=cp.float64)
    u = prec(r)
    w = cp.asarray(A @ u, dtype=cp.float64)
    z = q = s = p = None
    history = []
    gamma_old = alpha = None
    for i in range(maxiter + 1):
        gamma = r @ u
        delta = w @ u
        rr = r @ r
        gamma_host, delta_host, rr_host = cp.stack([gamma, delta, rr]).get()   # one host read
        history.append(np.sqrt(rr_host) / b_norm)
        if history[-1] < tol:
            return done(i, True, history)
        if not (np.isfinite(gamma_host) and np.isfinite(delta_host) and gamma_host > 0.0):
            history.pop()
            return done(i, False, history)
        if i == maxiter:
            break
        m = prec(w)
        nvec = cp.asarray(A @ m, dtype=cp.float64)
        if i == 0:
            beta = 0.0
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
    return done(maxiter, False, history)


# ------------------------------------------------------------------------------------------------ multigrid
class GpuMultigrid:
    """The V-cycle of a CPU `GeometricMultigrid` on the device (same smoother, same transfers, same dtype).

    Assembled levels become GpuCsr (kernel as given), a matrix-free fine level becomes GpuMatrixFree, P and R
    are GpuCsr. The coarsest level is solved with its explicit inverse (dense, computed once in float64 on the
    host from the coarsest matrix), where the CPU uses a SuperLU factor: same result to rounding."""

    def __init__(self, mg, kernel: str = "vector", scatter: str = "colour"):
        t0 = time.perf_counter()
        self.dtype = mg.dtype
        self.smoother = mg.smoother
        self.degree = mg.degree
        self.ratio = mg.ratio
        self.cycles = 0
        self.levels = []
        for lev in mg.levels:
            if isinstance(lev.A, MatrixFreeElasticity):
                A = GpuMatrixFree(lev.A, lev.mesh.elem_index, scatter=scatter)
            else:
                A = GpuCsr(lev.A.A, dtype=self.dtype, kernel=kernel)
            P = None if lev.P is None else GpuCsr(lev.P.A, dtype=self.dtype, kernel=kernel)
            R = None if lev.R is None else GpuCsr(lev.R.A, dtype=self.dtype, kernel=kernel)
            self.levels.append(dict(A=A, dinv=cp.asarray(lev.dinv), lmax=lev.lmax, P=P, R=R, shape=lev.mesh.shape))
        coarse = mg.levels[-1].A.A.toarray().astype(np.float64)
        self.coarse_inv = cp.asarray(np.linalg.inv(coarse).astype(self.dtype))
        synchronize()
        self.setup_time = time.perf_counter() - t0

    def _smooth(self, lev, b, x=None):
        A = lev["A"]
        dinv = lev["dinv"]
        typ = self.dtype.type
        if self.smoother == "jacobi":
            omega = typ(4.0 / (3.0 * lev["lmax"]))
            for _ in range(self.degree):
                r = b if x is None else b - A @ x
                x = omega * dinv * r if x is None else x + omega * dinv * r
            return x
        hi = lev["lmax"]
        lo = hi / self.ratio
        theta = 0.5 * (hi + lo)
        delta = 0.5 * (hi - lo)
        sigma = theta / delta
        rho = 1.0 / sigma
        r = b.copy() if x is None else b - A @ x
        d = (dinv * r) * typ(1.0 / theta)
        x = d.copy() if x is None else x + d
        for _ in range(1, self.degree):
            r -= A @ d
            rho_new = 1.0 / (2.0 * sigma - rho)
            d = typ(rho_new * rho) * d + typ(2.0 * rho_new / delta) * (dinv * r)
            x += d
            rho = rho_new
        return x

    def _vcycle(self, l: int, b):
        lev = self.levels[l]
        if l == len(self.levels) - 1:
            return self.coarse_inv @ b
        x = self._smooth(lev, b)
        r = b - lev["A"] @ x
        ec = self._vcycle(l + 1, lev["R"] @ r)
        x += lev["P"] @ ec
        return self._smooth(lev, b, x)

    def __call__(self, r):
        self.cycles += 1
        z = self._vcycle(0, r.astype(self.dtype, copy=False))
        return z.astype(cp.float64, copy=False)
