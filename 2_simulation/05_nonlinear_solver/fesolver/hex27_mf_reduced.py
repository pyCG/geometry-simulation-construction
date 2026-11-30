"""The matrix-free Hex27 operator (fesolver/hex27_mf.py) on the reduced system of a real case: the supports, ties, symmetry planes and
the other rows of the null-space constraint u = T q + g of fesolver/run.py, so that the WB1.0 module quarter and the 2 x 2 assembly
quarter on the tailored mesh can be solved without storing their stiffness (user, 28 Nov 2026: "We can run on the GPU, the single
and 2x2 modules of WB1.0 with 40mm mesh"). A new path beside hex27_mf; nothing of the solver calls it (the benchmark
outputs/gpu_mf/bench_mf_wb10.py does).

The operator applied is

    A_r q = T^T (K_c (T q)[:n3] (+) K_x (T q)),

K_c the concrete of the Hex27 mesh, applied matrix-free (Hex27Operator.apply_K: NumPy, or the Warp kernel on FE_WARP_DEVICE), T the
sparse constraint (n_all x n_r), K_x the sparse linear part of the case: the bolt shanks (Timoshenko beams of the discrete bolts),
the rovings as elastic trusses, and the one-sided rows (interface, hole wall, head and nut, bearing) as LINEAR springs, every row
without an initial gap closed (Unilateral.stiff(elastic=True), the state the nonlinear run starts from). Not in it: the opening of
the one-sided rows, the cracking and the rupture (the nonlinear run, fesolver/nonlinear.py), the matched joints
(fesolver/joint_matched.py: their augmented Lagrangian is not a linear spring), the regularisation 1e-5 K of the secant.

The system of a case is taken from the production set-up itself (``capture``): fesolver.nlrun.run_nl runs up to the call of
nonlinear.solve, which is replaced for that one call by a function that keeps its arguments and stops the run; nothing of the
set-up is copied here. ``save`` / ``load`` keep the system in an npz file, so the cluster needs neither the waterbomb package nor
the mesher for the linear benchmark.

The p-multigrid of the reduced system (``ReducedPMultigrid``) is the two-level V-cycle of hex27_mf on the reduced unknowns:
  - every column j of T has a home row h(j), a row of T with the single entry 1 in column j (checked; the retained dof itself), so
    R u = u[h] maps a field of all dofs to the unknowns and R T = I;
  - coarse space: the trilinear Q1 field on the corner nodes (hex27_mf.CoarseQ1's prolongation P, unconstrained), on the unknowns
    P_r = R P (the rows of the bolt dofs empty, the coarse dofs without any home row dropped);
  - coarse matrix: exact Galerkin A_c = P_r^T A_r P_r = M^T (K_c + K_x) M with M = T P_r, K_c element by element from the Hex27
    element matrices (hex27.element_stiffness) in chunks on the host: a set-up cost, the fine matrix is never assembled;
  - smoother: Chebyshev on D^-1 A_r, D the exact diagonal of A_r (from the same element matrices, colsum((S T) o (K_e S T)));
  - coarse solve: CHOLMOD on the host, or cuDSS (fesolver/gpu_linsolve.Cudss) on the GPU with the coarse vector kept on the device
    (``coarse_solver="cudss"``; Cudss._solve_gpu).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from . import hex27
from . import hex27_mf as mf


# ------------------------------------------------------------------ the system of a case
class _Captured(Exception):
    pass


def capture(case, out_dir, log=None):
    """The linear system of a case as the nonlinear run sets it up: run_nl until nonlinear.solve, its arguments kept.

    Returns dict(nodes, hexes, T (csr), g, Kx (csr, n_all x n_all), f0 (self weight and pretension, n_all), fext, E, nu, n3, n_all,
    info). ``out_dir`` receives the status file of the set-up (a scratch folder)."""
    from . import nlrun
    from . import nonlinear as nl
    got = {}

    def keep(X, tets, law, fixed, **kw):
        got.update(X=X, tets=tets, law=law, **kw)
        raise _Captured()

    case = json.loads(Path(case).read_text()) if not isinstance(case, dict) else dict(case)
    an = case["analysis"]
    old = nl.solve
    nl.solve = keep
    t0 = time.perf_counter()
    try:
        nlrun.run_nl(case, out_dir, verbose=False)
    except _Captured:
        pass
    finally:
        nl.solve = old
    if not got:
        raise RuntimeError("the set-up of the case did not reach nonlinear.solve")
    t_setup = time.perf_counter() - t0
    X = np.asarray(got["X"], float)
    H = np.asarray(got["tets"])
    if H.shape[1] != 27:
        raise ValueError(f"hex27_mf_reduced takes Hex27 meshes, the case has {H.shape[1]}-node elements")
    n3 = 3 * len(X)
    T = sp.csr_matrix(got["constraint"]["T"])
    g = np.asarray(got["constraint"]["g"], float)
    n_all = T.shape[0]
    Kx = sp.csr_matrix((n_all, n_all))
    parts = {}
    extra = got.get("extra")
    if extra is not None:
        if extra.get("K") is not None:
            Kx = Kx + _pad(sp.csr_matrix(extra["K"]), n_all)
            parts["bolts and plates (linear)"] = int(sp.csr_matrix(extra["K"]).nnz)
        for s in extra.get("springs", []):
            kind = type(s).__name__
            if not hasattr(s, "tangent"):
                raise ValueError(f"a member of the case ({kind}) has no linear tangent: not in the matrix-free benchmark")
            Ks = _pad(sp.csr_matrix(s.tangent(np.zeros(n_all), elastic=True)), n_all)
            Kx = Kx + Ks
            parts[f"one-sided rows ({kind}, all closed)"] = parts.get(f"one-sided rows ({kind}, all closed)", 0) + int(getattr(s, "n_rows", 0))
    reinf = got.get("reinf")
    if reinf is not None and reinf.n_pieces:
        Kr = sp.csr_matrix(reinf.tangent(np.zeros(reinf.n), elastic=True))
        Kx = Kx + _pad(Kr, n_all)
        parts["rovings (elastic trusses)"] = int(reinf.n_pieces)
    f0 = got.get("f0")
    f0 = np.zeros(n_all) if f0 is None else _padv(np.asarray(f0, float), n_all)
    fext = got.get("fext")
    fext = np.zeros(n_all) if fext is None else _padv(np.asarray(fext, float), n_all)
    info = dict(name=case.get("name"), setup_s=t_setup, elements=int(len(H)), nodes=int(len(X)), n3=int(n3), n_all=int(n_all),
                retained=int(T.shape[1]), T_nnz=int(T.nnz), Kx_nnz=int(Kx.nnz), linear_parts=parts, E=float(an["E"]), nu=float(an["nu"]),
                w_imposed=float(np.abs(g).max()) if len(g) else 0.0)
    return dict(nodes=X, hexes=H, T=T, g=g, Kx=sp.csr_matrix(Kx), f0=f0, fext=fext, E=float(an["E"]), nu=float(an["nu"]), n3=n3,
                n_all=n_all, info=info)


def _pad(M, n):
    M = sp.csr_matrix(M)
    if M.shape[0] == n:
        return M
    if M.shape[0] > n:
        raise ValueError(f"a member matrix of {M.shape[0]} dofs in a system of {n}")
    return sp.block_diag([M, sp.csr_matrix((n - M.shape[0], n - M.shape[0]))], format="csr")


def _padv(v, n):
    return v if len(v) == n else np.concatenate([v, np.zeros(n - len(v))])


def save(sysd, path):
    """The system in one npz file (the sparse matrices as their CSR arrays)."""
    T, Kx = sysd["T"], sysd["Kx"]
    np.savez(path, nodes=sysd["nodes"], hexes=sysd["hexes"], g=sysd["g"], f0=sysd["f0"], fext=sysd["fext"],
             T_data=T.data, T_indices=T.indices, T_indptr=T.indptr, T_shape=np.array(T.shape),
             Kx_data=Kx.data, Kx_indices=Kx.indices, Kx_indptr=Kx.indptr, Kx_shape=np.array(Kx.shape),
             E=sysd["E"], nu=sysd["nu"], info=json.dumps(sysd["info"]))


def load(path):
    d = np.load(path)
    T = sp.csr_matrix((d["T_data"], d["T_indices"], d["T_indptr"]), shape=tuple(d["T_shape"]))
    Kx = sp.csr_matrix((d["Kx_data"], d["Kx_indices"], d["Kx_indptr"]), shape=tuple(d["Kx_shape"]))
    return dict(nodes=d["nodes"], hexes=d["hexes"], T=T, g=d["g"], Kx=Kx, f0=d["f0"], fext=d["fext"], E=float(d["E"]), nu=float(d["nu"]),
                n3=3 * len(d["nodes"]), n_all=T.shape[0], info=json.loads(str(d["info"])))


def assembled(sysd):
    """The assembled reference: K = K_c (+) K_x on all dofs (CSR) and the reduced A_r = T^T K T (CSR)."""
    Kc = hex27.stiffness(sysd["nodes"], sysd["hexes"], sysd["E"], sysd["nu"])
    K = (_pad(Kc, sysd["n_all"]) + sysd["Kx"]).tocsr()
    T = sysd["T"]
    A = sp.csr_matrix(T.T @ K @ T)
    A.sort_indices()
    return K, A


def rhs(sysd, K=None, Kmul=None):
    """b = T^T (f0 + fext - K g): the self weight (and pretension) with the imposed displacement of the whole run, the elastic step.
    K the assembled matrix or Kmul a product u -> K u."""
    f = sysd["f0"] + sysd["fext"]
    Kg = K @ sysd["g"] if K is not None else Kmul(sysd["g"])
    return np.asarray(sysd["T"].T @ (f - Kg)).ravel()


def home_rows(T):
    """h (n_r,): for every column j the row of T whose single entry is 1 in column j; raises if a column has none."""
    T = sp.csr_matrix(T)
    nr = np.diff(T.indptr)
    rows = np.flatnonzero(nr == 1)
    cols = T.indices[T.indptr[rows]]
    vals = T.data[T.indptr[rows]]
    ok = vals == 1.0
    h = -np.ones(T.shape[1], np.int64)
    h[cols[ok]] = rows[ok]                                       # a column with several unit rows: any one of them
    if (h < 0).any():
        raise ValueError(f"{int((h < 0).sum())} columns of T have no row with the single entry 1: no restriction R with R T = I")
    return h


# ------------------------------------------------------------------ the operator
class ReducedOperator:
    """A_r = T^T (K_c (+) K_x) T with K_c matrix-free (Hex27Operator, backend "numpy" / "warp"), T and K_x sparse.

    On a CUDA Warp device the vectors are CuPy arrays (xp = cupy) and T, T^T, K_x CuPy CSR matrices; on the Mac (Warp on the CPU)
    NumPy and SciPy."""

    def __init__(self, sysd, backend=None, xp=None):
        t0 = time.perf_counter()
        self.sysd = sysd
        self.op = mf.Hex27Operator(sysd["nodes"], sysd["hexes"], sysd["E"], sysd["nu"], fixed=None, backend=backend, xp=xp)
        self.xp = self.op.xp
        self.n3, self.n_all = sysd["n3"], sysd["n_all"]
        self.T = sp.csr_matrix(sysd["T"])
        self.TT = sp.csr_matrix(self.T.T)
        self.Kx = sp.csr_matrix(sysd["Kx"])
        self.has_x = self.Kx.nnz > 0
        self.n = self.T.shape[1]
        if self.xp is not np:
            import cupyx.scipy.sparse as csp
            self.T_x, self.TT_x, self.Kx_x = csp.csr_matrix(self.T), csp.csr_matrix(self.TT), csp.csr_matrix(self.Kx)
        else:
            self.T_x, self.TT_x, self.Kx_x = self.T, self.TT, self.Kx
        self.t_setup = time.perf_counter() - t0

    def apply_full(self, u):
        """K u on all dofs (n_all): the concrete matrix-free on the first n3, K_x sparse."""
        xp = self.xp
        y = self.Kx_x @ u if self.has_x else xp.zeros(self.n_all)
        y[:self.n3] += self.op.apply_K(xp.ascontiguousarray(u[:self.n3]))
        return y

    def apply(self, q):
        """A_r q."""
        return self.TT_x @ self.apply_full(self.T_x @ q)

    def nbytes(self):
        """Bytes kept by the operator: the geometric factors of the Hex27 operator, T, T^T and K_x (CSR, int32 indices)."""
        def csr(M):
            return int(M.data.size * 8 + M.indices.size * 4 + M.indptr.size * 4)
        return int(self.op.nbytes() + csr(self.T) + csr(self.TT) + csr(self.Kx))


def galerkin(op: ReducedOperator, M, diag_only=False, chunk=1000):
    """M^T (K_c (+) K_x) M for a sparse M (n_all x m), K_c element by element (hex27.element_stiffness in chunks, never assembled);
    ``diag_only``: only the diagonal of it (colsum(M o K M))."""
    s = op.sysd
    M = sp.csr_matrix(M)
    Mc = M[:op.n3]
    H = s["hexes"]
    dofs = hex27.element_dofs(H).astype(np.int64)
    out = np.zeros(M.shape[1]) if diag_only else sp.csr_matrix((M.shape[1], M.shape[1]))
    r81 = np.arange(81)
    for a in range(0, len(H), chunk):
        sl = slice(a, a + chunk)
        Ke = hex27.element_stiffness(s["nodes"], H[sl], s["E"], s["nu"])
        ne = len(Ke)
        rows = (np.arange(ne)[:, None, None] * 81 + r81[None, :, None]).repeat(81, axis=2)
        cols = (np.arange(ne)[:, None, None] * 81 + r81[None, None, :]).repeat(81, axis=1)
        Kb = sp.csr_matrix((Ke.ravel(), (rows.ravel(), cols.ravel())), shape=(81 * ne, 81 * ne))
        Me = Mc[dofs[sl].ravel()]                               # (81 ne, m): the rows of M at the element dofs
        KM = Kb @ Me
        if diag_only:
            out += np.asarray(Me.multiply(KM).sum(axis=0)).ravel()
        else:
            out = out + (Me.T @ KM)
    if op.has_x:
        KxM = op.Kx @ M
        if diag_only:
            out += np.asarray(M.multiply(KxM).sum(axis=0)).ravel()
        else:
            out = out + (M.T @ KxM)
    return out if diag_only else sp.csr_matrix(out)


def coarse_prolongation(op: ReducedOperator):
    """P_r (n_r x nc_r) = R P of the Q1 corner field, and the kept coarse dofs; R from the home rows of T."""
    H = op.sysd["hexes"]
    nN = len(op.sysd["nodes"])
    corners = np.unique(H[:, :8])
    cid = -np.ones(nN, np.int64)
    cid[corners] = np.arange(len(corners))
    nc = 3 * len(corners)
    cnt = np.bincount(H.ravel(), minlength=nN).astype(float)
    rows = (3 * H[:, :, None, None] + np.arange(3)[None, None, None, :])
    cols = (3 * cid[H[:, :8]][:, None, :, None] + np.arange(3)[None, None, None, :])
    rows, cols = np.broadcast_arrays(rows, cols)
    vals = np.broadcast_to(mf.P_LOC[None, :, :, None] / cnt[H][:, :, None, None], rows.shape)
    P = sp.csr_matrix((vals.ravel(), (rows.ravel(), cols.ravel())), shape=(op.n3, nc))
    P.sum_duplicates()
    P.eliminate_zeros()
    h = home_rows(op.T)
    inmesh = h < op.n3                                           # the unknowns of the bolt and plate nodes get no coarse part
    R = sp.csr_matrix((np.ones(int(inmesh.sum())), (np.flatnonzero(inmesh), h[inmesh])), shape=(op.n, op.n3))
    Pr = sp.csr_matrix(R @ P)
    keep = np.flatnonzero(np.diff(sp.csc_matrix(Pr).indptr) > 0)
    return sp.csr_matrix(Pr[:, keep]), keep


class _DeviceCudss:
    """The coarse factor of cuDSS with the coarse vector kept on the device (Cudss._solve_gpu: CuPy in, CuPy out)."""

    def __init__(self, A):
        self.c = mf._cudss_factor(A)

    def solve(self, b):
        return self.c.solve(b)

    def solve_device(self, b):
        return self.c._solve_gpu(b)


class ReducedPMultigrid:
    """Two-level p-multigrid V-cycle Q2 -> Q1 of A_r (module doc): Chebyshev, the coarse correction P_r A_c^-1 P_r^T, Chebyshev."""

    def __init__(self, op: ReducedOperator, degree=3, ratio=20.0, coarse_solver="cholmod", eig_steps=12):
        t0 = time.perf_counter()
        xp = op.xp
        self.op = op
        self.diag = galerkin(op, op.T, diag_only=True)
        if (self.diag <= 0).any():
            raise ValueError(f"{int((self.diag <= 0).sum())} unknowns with diag(A_r) <= 0")
        self.dinv = xp.asarray(1.0 / self.diag)
        self.t_diag = time.perf_counter() - t0
        t1 = time.perf_counter()
        self.lam_max = mf.lanczos_max(op.apply, self.dinv, op.n, steps=eig_steps, xp=xp)
        self.t_eig = time.perf_counter() - t1
        self.smooth = mf.Chebyshev(op.apply, self.dinv, self.lam_max, degree=degree, ratio=ratio)
        t2 = time.perf_counter()
        self.P, self.keep = coarse_prolongation(op)
        self.PT = sp.csr_matrix(self.P.T)
        self.t_P = time.perf_counter() - t2
        t3 = time.perf_counter()
        self.Ac = galerkin(op, op.T @ self.P)
        self.t_Ac = time.perf_counter() - t3
        t4 = time.perf_counter()
        self.device_coarse = False
        if callable(coarse_solver):
            self.solver = coarse_solver(self.Ac)
        elif coarse_solver == "cudss":
            self.solver = _DeviceCudss(self.Ac)
            self.device_coarse = xp is not np
        else:
            self.solver = mf._cholmod_factor(self.Ac)
        self.coarse_solver = coarse_solver if isinstance(coarse_solver, str) else "custom"
        self.t_factor = time.perf_counter() - t4
        self.nc = self.Ac.shape[0]
        if xp is not np:
            import cupyx.scipy.sparse as csp
            self.P_x, self.PT_x = csp.csr_matrix(self.P), csp.csr_matrix(self.PT)
        else:
            self.P_x, self.PT_x = self.P, self.PT
        self.t_setup = time.perf_counter() - t0

    def correct(self, r):
        xp = self.op.xp
        rc = self.PT_x @ r
        if xp is np:
            return self.P_x @ self.solver.solve(rc)
        if self.device_coarse:
            return self.P_x @ self.solver.solve_device(rc)       # cuDSS: the coarse vector stays on the device
        return self.P_x @ xp.asarray(self.solver.solve(xp.asnumpy(rc)))

    def __call__(self, r):
        A = self.op.apply
        x = self.smooth(r)
        x += self.correct(r - A(x))
        x += self.smooth(r - A(x))
        return x

    def setup_parts(self):
        return {"diag": self.t_diag, "lanczos": self.t_eig, "P": self.t_P, "coarse_matrix": self.t_Ac, "coarse_factor": self.t_factor}
