"""M5: geometric multigrid preconditioner on structured Hex8 box meshes (and M6/G3 in float32).

Hierarchy: the mesh with (nx, ny, nz) elements is coarsened to (nx/2, ny/2, nz/2) by keeping every
second node (node coordinates injected, so a perturbed fine mesh gives a perturbed coarse mesh),
until a side would drop below `coarsest_n` elements or becomes odd. The coarsest level is
factorised once (SuperLU).

- Prolongation P: trilinear interpolation on the node grid, P_1D = [1; 1/2 1/2; 1; ...] per
  direction, P_nodes = P_z ⊗ P_y ⊗ P_x, P = P_nodes ⊗ I_3, restricted to free DOFs. Restriction = P^T.
- Coarse operators: 'rediscretise' (assemble Hex8 on the coarse mesh) or 'galerkin' (A_c = P^T A P).
  On an undistorted box both are identical (the coarse trilinear space is nested and the 2x2x2 Gauss
  rule is exact on affine elements).
- Fine operator: 'assembled' (CSR) or 'matrix_free' (M4 operator, no global K on the fine level).
- Smoother: Chebyshev of degree k on D^-1 A (Adams et al. 2003), targeting [lmax/ratio, lmax], with
  lmax from a few Lanczos steps (CG coefficients) times 1.1; or damped Jacobi, omega = 4/(3 lmax).
  Pre- and post-smoothing use the same polynomial, so the V-cycle is symmetric (a valid CG preconditioner).
- dtype float32 runs the whole cycle (operators, P, diagonals, coarse factor) in single precision;
  the outer CG stays in float64 (G3).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, replace

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from . import core
from .matrixfree import MatrixFreeElasticity, q_mesh
from .mesh import HexMesh, box_mesh
from .solver import apply_dirichlet


def coarsen(mesh: HexMesh) -> HexMesh:
    """Every second node of a structured mesh with even (nx, ny, nz)."""
    nx, ny, nz = mesh.shape
    if nx % 2 or ny % 2 or nz % 2:
        raise ValueError(f"cannot coarsen shape {mesh.shape}: all sides must be even")
    c = box_mesh(1.0, 1.0, 1.0, nx // 2, ny // 2, nz // 2)
    fi = 2 * c.node_index
    fine_ids = fi[:, 0] + (nx + 1) * (fi[:, 1] + (ny + 1) * fi[:, 2])
    return replace(c, nodes=mesh.nodes[fine_ids].copy())


def prolongation_1d(nc: int) -> sp.csr_matrix:
    """(2 nc + 1) x (nc + 1) linear interpolation on a 1-D node grid."""
    rows, cols, vals = [], [], []
    for i in range(2 * nc + 1):
        if i % 2 == 0:
            rows.append(i); cols.append(i // 2); vals.append(1.0)
        else:
            rows += [i, i]; cols += [i // 2, i // 2 + 1]; vals += [0.5, 0.5]
    return sp.csr_matrix((vals, (rows, cols)), shape=(2 * nc + 1, nc + 1))


def prolongation(coarse_shape) -> sp.csr_matrix:
    """Trilinear P for interleaved DOFs (3*node + c), node ids x fastest."""
    nx, ny, nz = coarse_shape
    Pn = sp.kron(prolongation_1d(nz), sp.kron(prolongation_1d(ny), prolongation_1d(nx)))
    return sp.kron(Pn, sp.identity(3), format="csr")


def lanczos_lmax(A, dinv, steps: int = 12, seed: int = 0) -> float:
    """Largest eigenvalue of D^-1 A from `steps` Jacobi-PCG iterations (Lanczos tridiagonal)."""
    n = A.shape[0]
    b = np.random.default_rng(seed).standard_normal(n)
    x = np.zeros(n)
    r = b.copy()
    z = dinv * r
    p = z.copy()
    rz = r @ z
    alphas, betas = [], []
    for _ in range(min(steps, n)):
        Ap = np.asarray(A @ p, dtype=float)
        pAp = p @ Ap
        if pAp <= 0:
            break
        alpha = rz / pAp
        x += alpha * p
        r -= alpha * Ap
        z = dinv * r
        rz_new = r @ z
        beta = rz_new / rz
        alphas.append(alpha)
        betas.append(beta)
        p = z + beta * p
        rz = rz_new
        if rz_new <= 0:
            break
    k = len(alphas)
    T = np.zeros((k, k))
    for j in range(k):
        T[j, j] = 1.0 / alphas[j] + (betas[j - 1] / alphas[j - 1] if j > 0 else 0.0)
        if j + 1 < k:
            T[j, j + 1] = T[j + 1, j] = np.sqrt(betas[j]) / alphas[j]
    return float(np.linalg.eigvalsh(T).max())


@dataclass
class Level:
    mesh: HexMesh
    n: int                 # free DOFs
    A: object              # operator in the cycle dtype (@, diagonal)
    dinv: np.ndarray
    lmax: float
    P: object = None       # prolongation from the next coarser level (cycle dtype)
    R: object = None       # P^T
    A64: object = None     # float64 scipy CSR (assembled levels), for Galerkin products
    nnz: int = 0


class GeometricMultigrid:
    """V-cycle preconditioner; call it as z = mg(r) (float64 in, float64 out)."""

    def __init__(self, mesh: HexMesh, D, fixed, fine: str = "assembled", coarse: str = "rediscretise",
                 smoother: str = "chebyshev", degree: int = 3, ratio: float = 15.0, coarsest_n: int = 4,
                 dtype=np.float64, backend_: str = "auto", K_ff=None, A_fine=None, lanczos_steps: int = 12):
        t0 = time.perf_counter()
        if fine not in ("assembled", "matrix_free") or coarse not in ("rediscretise", "galerkin"):
            raise ValueError("fine in {'assembled', 'matrix_free'}, coarse in {'rediscretise', 'galerkin'}")
        if fine == "matrix_free" and coarse == "galerkin":
            raise ValueError("Galerkin coarse operators need an assembled fine operator")
        if smoother not in ("chebyshev", "jacobi"):
            raise ValueError(f"unknown smoother {smoother!r}")
        self.D, self.fixed = np.asarray(D, dtype=float), fixed
        self.dtype = np.dtype(dtype)
        self.backend = core.backend(backend_)
        self.smoother, self.degree, self.ratio = smoother, degree, ratio
        self.coarse, self.fine = coarse, fine
        self.cycles = 0

        meshes = [mesh]
        while all(s % 2 == 0 and s // 2 >= coarsest_n for s in meshes[-1].shape):
            meshes.append(coarsen(meshes[-1]))

        frees = []
        for m in meshes:
            mask = np.ones(m.n_dofs, dtype=bool)
            mask[np.asarray(fixed(m), dtype=np.int64)] = False
            frees.append(np.flatnonzero(mask))

        self.levels = []
        for l, m in enumerate(meshes):
            A64 = None
            if l == 0 and fine == "matrix_free" and A_fine is not None:
                if np.dtype(A_fine.dtype) != self.dtype or A_fine.shape[0] != frees[0].size:
                    raise ValueError("A_fine must be a MatrixFreeElasticity on the free DOFs in the cycle dtype")
                A, nnz = A_fine, 0
            elif l == 0 and fine == "matrix_free":
                A = MatrixFreeElasticity(q_mesh(m, 1), self.D, fixed(m), backend_=self.backend, dtype=self.dtype)
                nnz = 0
            else:
                if l == 0 and K_ff is not None:
                    A64 = sp.csr_matrix(K_ff)
                elif l > 0 and coarse == "galerkin":
                    Pf = self.levels[-1]._P64
                    A64 = (Pf.T @ self.levels[-1].A64 @ Pf).tocsr()
                    A64.sort_indices()
                else:
                    K = core.assemble(m, self.D, backend_=self.backend)
                    A64, _, _, _ = apply_dirichlet(K, np.zeros(m.n_dofs), fixed(m))
                A = core.CsrOperator(A64, dtype=self.dtype, backend_=self.backend)
                nnz = A64.nnz
            dinv = (1.0 / np.asarray(A.diagonal(), dtype=float)).astype(self.dtype)
            lmax = 1.1 * lanczos_lmax(A, dinv.astype(float), steps=lanczos_steps)
            lev = Level(m, frees[l].size, A, dinv, lmax, A64=A64, nnz=nnz)
            if l + 1 < len(meshes):
                P = prolongation(meshes[l + 1].shape)[frees[l]][:, frees[l + 1]].tocsr()
                lev._P64 = P
                lev.P = core.CsrOperator(P, dtype=self.dtype, backend_=self.backend)
                lev.R = core.CsrOperator(P.T.tocsr(), dtype=self.dtype, backend_=self.backend)
            self.levels.append(lev)

        self._lu = spla.splu(sp.csc_matrix(self.levels[-1].A64, dtype=self.dtype))
        for lev in self.levels:                     # float64 copies were only needed for the setup
            lev.A64 = None
            lev.__dict__.pop("_P64", None)
        self.setup_time = time.perf_counter() - t0

    # ------------------------------------------------------------------ smoothing
    def _smooth(self, lev: Level, b, x=None):
        A, dinv = lev.A, lev.dinv
        if self.smoother == "jacobi":
            omega = self.dtype.type(4.0 / (3.0 * lev.lmax))
            for _ in range(self.degree):
                r = b if x is None else b - A @ x
                x = omega * dinv * r if x is None else x + omega * dinv * r
            return x
        hi = lev.lmax
        lo = hi / self.ratio
        theta, delta = 0.5 * (hi + lo), 0.5 * (hi - lo)
        sigma = theta / delta
        rho = 1.0 / sigma
        r = b.copy() if x is None else b - A @ x
        d = (dinv * r) * self.dtype.type(1.0 / theta)
        x = d.copy() if x is None else x + d
        for _ in range(1, self.degree):
            r -= A @ d
            rho_new = 1.0 / (2.0 * sigma - rho)
            d = self.dtype.type(rho_new * rho) * d + self.dtype.type(2.0 * rho_new / delta) * (dinv * r)
            x += d
            rho = rho_new
        return x

    def _vcycle(self, l: int, b):
        lev = self.levels[l]
        if l == len(self.levels) - 1:
            return self._lu.solve(b).astype(self.dtype, copy=False)
        x = self._smooth(lev, b)
        r = b - lev.A @ x
        ec = self._vcycle(l + 1, lev.R @ r)
        x += lev.P @ ec
        return self._smooth(lev, b, x)

    def __call__(self, r):
        self.cycles += 1
        z = self._vcycle(0, np.asarray(r, dtype=self.dtype))
        return np.asarray(z, dtype=np.float64)

    # ------------------------------------------------------------------ reporting
    @property
    def shapes(self):
        return [lev.mesh.shape for lev in self.levels]

    def operator_complexity(self) -> float:
        """sum of nnz over assembled levels / nnz of the finest assembled level (nan if matrix-free)."""
        if self.levels[0].nnz == 0:
            return float("nan")
        return sum(lev.nnz for lev in self.levels) / self.levels[0].nnz

    def nbytes(self) -> int:
        """Bytes the cycle reads from memory structures: operators, P, P^T, D^-1 (coarse LU excluded)."""
        total = 0
        for lev in self.levels:
            total += lev.A.nbytes + lev.dinv.nbytes
            for T in (lev.P, lev.R):
                if T is not None:
                    total += T.nbytes
        return total

    def fine_matvecs_per_cycle(self) -> int:
        """Fine-level operator applications per V-cycle: pre (k - 1, zero start) + residual + post (k)."""
        return 2 * self.degree
