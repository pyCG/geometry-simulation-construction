"""The compiled structural level of the nonlinear runs (user, 13 Nov 2026: "Optimize the fe_solver, so that we can calculate it
faster, as we did with Cem2 and M7").

fe_kernels.py compiled the point laws, which were 90 % of a coupon. On a module or an assembly the laws are 10 % and the structural
matrix is the rest: per iteration of the unit of five modules (12 288 TET10, 18 592 roving pieces, 63 554 retained dofs) 2.0 s in
the factorisation, 1.6 s in the tangent of the rovings, 0.6 s in the sums and in T^T K T, against 0.25 s in the laws. The matrix
stays the same matrix, only the way to it changes.

1. One pattern for everything. The matrix is kept as 3 x 3 node blocks, the upper ones only (it is symmetric and CHOLMOD reads one
   triangle). The elements, the roving pieces, the unilateral springs of a bolted assembly and the constant members (the shanks)
   scatter into the same array, so no sparse matrix is added to another.
2. The rovings as what they are. The tangent of a piece is k g g^T with g the weights of its tied nodes times its direction, one
   number k per piece. It goes into the blocks from g, where nonlinear.Reinforcement.tangent held 3600 products per piece (535 MB
   for the unit) and summed them through a sort.
3. T^T K T as one product. The pattern is fixed, so the reduced matrix is linear in the blocks: red = P D with P built once from T
   (every block entry, its mirror, and the rows of T at both ends), in the order of the factorisation.
4. The ordering once. METIS orders the first matrix, every later one is assembled in that order and factorised with the natural
   ordering (the nested dissection was more than half of each factorisation).

FAST: False with the environment variable FE_STRUCT=reference (or FE_KERNELS=reference), the code of before."""
import os

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from numba import njit

from . import fe_kernels as fk

FAST = fk.FAST and os.environ.get("FE_STRUCT", "fast") != "reference"
REORDER = os.environ.get("FE_REORDER", "1") != "0"     # the order once more on the factorised pattern (Structure.analyse); FE_REORDER=0: the order of before
MIN_DOFS = int(os.environ.get("FE_STRUCT_MIN_DOFS", "20000"))   # below it the sparse matrices of before: a coupon has nothing to gain,
# and its runs stay as they were to the last digit. FE_STRUCT_MIN_DOFS=0 puts every model on this path (the solver study of 27 Nov 2026
# compares both paths at the same size, outputs/solver_study/solver_study.py C5/C6).

try:
    import sksparse.cholmod as _cholmod
except ImportError:                                 # pragma: no cover
    _cholmod = None
    FAST = False


@njit(cache=True)
def scatter_elements(D, pos, Ke):
    """The element matrices Ke (T, 3m, 3m) into the blocks D (nb, 3, 3): the pair (a, b) of an element with node_a <= node_b at
    pos[e, a, b], the symmetric part of its block (pos < 0: the mirror of a pair that is there)."""
    T, m = pos.shape[0], pos.shape[1]
    for e in range(T):
        for a in range(m):
            for b in range(m):
                q = pos[e, a, b]
                if q < 0:
                    continue
                for r in range(3):
                    for c in range(3):
                        D[q, r, c] += 0.5 * (Ke[e, 3 * a + r, 3 * b + c] + Ke[e, 3 * b + c, 3 * a + r])


@njit(cache=True)
def scatter_rank1(D, pos, v, k):
    """sum_i k_i g_i g_i^T into the blocks: the member i ties the nodes of its row with the vectors v[i, a] (3,), its block (a, b) is
    k_i v_a v_b^T."""
    R, m = pos.shape[0], pos.shape[1]
    for i in range(R):
        ki = k[i]
        if ki == 0.0:
            continue
        for a in range(m):
            for b in range(m):
                q = pos[i, a, b]
                if q < 0:
                    continue
                for r in range(3):
                    x = ki * v[i, a, r]
                    for c in range(3):
                        D[q, r, c] += x * v[i, b, c]


class _Solver:
    """A factorisation in the order of the structure: solve(b) for the retained dofs in their own order."""

    def __init__(self, f, perm=None, kind="cholmod"):
        self.f, self.perm, self.kind = f, perm, kind

    def solve(self, b):
        if self.perm is None:
            x = self.f.solve(b)
            return np.asarray(x).ravel() if self.kind == "cholmod" else x
        x = self.f.solve(np.ascontiguousarray(b[self.perm]))
        out = np.empty(len(b))
        out[self.perm] = np.asarray(x).ravel()
        return out


class Structure:
    """The pattern of the structural matrix of n dofs (3 per node, the six generalised dofs of a fastening point count as two
    nodes) and its reduction to the retained dofs.

    ``conn``   (T, m) the nodes of every element.
    ``rank1``  list of (nodes (R, m) with -1 where a row has fewer, v (R, m, 3)): members whose tangent is k g g^T.
    ``const``  list of sparse symmetric matrices (n, n) that do not change (the shank beams).
    ``T``      the null-space matrix of the constraints (n, n_r), or ``free`` the free dofs.
    ``dense_rank1`` every 3 x 3 entry of the blocks of the rank-one members in the pattern, not only those their vectors fill now:
               the vectors of a geometrically nonlinear run turn with the material (nonlinear.Reinforcement.follow,
               Unilateral.follow), and an entry left out of the pattern would be dropped from the matrix, which is then no longer
               positive definite (an interface row along z fills the zz entries only, turned it fills all nine)."""

    CHUNK = 150000          # blocks per pass of the build of P

    def __init__(self, n, conn, rank1=(), const=(), T=None, free=None, dense_rank1=False):
        if n % 3:
            raise ValueError("the dofs come three per node")
        self.n, self.nn = n, n // 3
        nn = self.nn
        conn = np.ascontiguousarray(conn, dtype=np.int64)
        keys = []

        def pair_keys(nodes):                       # (R, m) -> (R, m, m) keys A nn + B where A <= B, -1 elsewhere
            A, Bn = nodes[:, :, None], nodes[:, None, :]
            ok = (A >= 0) & (Bn >= 0) & (A <= Bn)
            return np.where(ok, A * nn + Bn, -1)

        k_el = pair_keys(conn)
        keys.append(k_el[k_el >= 0])
        k_r1 = []
        for nodes, _ in rank1:
            k = pair_keys(np.ascontiguousarray(nodes, dtype=np.int64))
            k_r1.append(k); keys.append(k[k >= 0])
        k_c = []
        for K in const:
            C = sp.coo_matrix(K)
            A, Bn = C.row.astype(np.int64) // 3, C.col.astype(np.int64) // 3
            ok = A <= Bn
            k_c.append((C, ok, A * nn + Bn)); keys.append((A * nn + Bn)[ok])
        uniq = np.unique(np.concatenate(keys))
        self.nb = len(uniq)
        self.bA, self.bB = (uniq // nn).astype(np.int32), (uniq % nn).astype(np.int32)
        self.bptr = np.searchsorted(self.bA, np.arange(nn + 1)).astype(np.int32)
        self.diag = np.flatnonzero(self.bA == self.bB)

        def slots(k):
            return np.where(k >= 0, np.searchsorted(uniq, np.maximum(k, 0)), -1).astype(np.int32)

        self.pos_el = slots(k_el)
        self.pos_r1 = [slots(k) for k in k_r1]
        self.v_r1 = [np.ascontiguousarray(v, dtype=float) for _, v in rank1]
        self.Dconst = np.zeros((self.nb, 3, 3))
        Dpat = np.zeros((self.nb, 3, 3))            # where an entry can ever be other than zero
        for C, ok, k in k_c:                        # the upper blocks of a constant matrix, the whole of a diagonal one
            at = (np.searchsorted(uniq, k[ok]), C.row[ok] % 3, C.col[ok] % 3)
            np.add.at(self.Dconst, at, C.data[ok]); np.add.at(Dpat, at, np.abs(C.data[ok]))
        np.add.at(Dpat, self.pos_el[self.pos_el >= 0], 1.0)
        for pos, v in zip(self.pos_r1, self.v_r1):
            scatter_rank1(Dpat, pos, np.ones_like(v) if dense_rank1 else np.abs(v), np.ones(len(pos)))
        self._Dpat = Dpat
        if T is None:
            free = np.asarray(free, dtype=np.int64)
            T = sp.csr_matrix((np.ones(len(free)), (free, np.arange(len(free)))), shape=(n, len(free)))
        self.T = sp.csr_matrix(T)
        self.T.sum_duplicates(); self.T.eliminate_zeros(); self.T.sort_indices()
        self.Tt = self.T.T.tocsr()
        self.nr = self.T.shape[1]
        self.perm = self.P = None

    # ------------------------------------------------------------------ the blocks
    def blocks(self, Ke=None, ks=()):
        """The blocks of the element matrices and of the rank-one members with the stiffnesses ks (one array per group, None to
        leave a group out), without the constant matrices."""
        D = np.zeros((self.nb, 3, 3))
        if Ke is not None:
            scatter_elements(D, self.pos_el, np.ascontiguousarray(Ke))
        for pos, v, k in zip(self.pos_r1, self.v_r1, ks):
            if k is not None:
                scatter_rank1(D, pos, v, np.ascontiguousarray(k, dtype=float))
        return D

    def _upper(self, D):
        return sp.bsr_matrix((D, self.bB, self.bptr), shape=(self.n, self.n))

    def matvec(self, D, x):
        """K x for the whole (not reduced) matrix of the blocks D."""
        U = self._upper(D)
        y = U @ x + U.T @ x
        y.reshape(-1, 3)[self.bA[self.diag]] -= np.einsum("qrc,qc->qr", D[self.diag], x.reshape(-1, 3)[self.bA[self.diag]])
        return y

    def full(self, D):
        """The whole matrix as CSR (both triangles)."""
        U = self._upper(D).tocsr()
        Dg = sp.bsr_matrix((D[self.diag], self.bA[self.diag], np.searchsorted(self.bA[self.diag], np.arange(self.nn + 1))), shape=(self.n, self.n))
        return (U + U.T - Dg.tocsr()).tocsr()

    # ------------------------------------------------------------------ the reduction and the factorisation
    def analyse(self, D, factor=True):
        """The first factorisation: T^T K T by sparse products, METIS, and from its order the product P that gives every later
        reduced matrix from the blocks. Returns the solver of this first matrix.

        factor=False (FE_LINSOLVE=krylov, fesolver/krylov.py): no factorisation and no METIS, P in the natural order of the
        retained dofs; returns None. A later ``factor`` (the direct fallback of a Krylov solve) then orders by METIS itself."""
        if not factor:
            self.perm = np.arange(self.nr, dtype=np.int64)
            self._build_P()
            self.ordered = False
            return None
        Kr = (self.Tt @ self.full(D) @ self.T).tocsc()
        try:
            f = _cholmod.cho_factor(Kr, supernodal_mode="supernodal", order="metis")
            first = _Solver(f)
            self.perm = np.asarray(f.get_perm()).ravel().astype(np.int64)
        except _cholmod.CholmodError:                # not positive definite: SuperLU, as nonlinear._Factor does, and the order of METIS alone
            first = _Solver(spla.splu(Kr), None, "superlu")
            self.perm = np.asarray(_cholmod.metis(Kr)).ravel().astype(np.int64)
        Dpat = self._Dpat
        self._build_P()
        if REORDER and first.kind == "cholmod":
            # The order again, on the pattern that is factorised (user, 18 Nov 2026: "optimize for M1"). METIS above saw Kr of the
            # elastic state, where the members at zero (the contact rows that start with a gap, the springs that are open) are
            # not there, so it ignored the couplings they make once closed; every later matrix has them in its pattern. Ordered
            # on that pattern, the factor of the WB1.0 quarter (131 211 dofs, 17 459 contact rows) has 84 million entries, not
            # 165, and a factorisation takes 2 s, not 7 to 10. Once, at the start; every later matrix is assembled in the new order.
            g = _cholmod.cho_factor(self._reduced(D), supernodal_mode="supernodal", order="metis")
            q = np.asarray(g.get_perm()).ravel().astype(np.int64)
            first = _Solver(g, self.perm)                # the first matrix, solved in the old order (g permutes inside)
            self.perm = self.perm[q]
            self._Dpat = Dpat
            self._build_P()
        ref = sp.triu(Kr[self.perm][:, self.perm], format="csc"); ref.sort_indices()
        got = self._reduced(D)
        if got.nnz < ref.nnz or abs(got - ref).max() > 1e-9 * abs(ref).max():      # the product against the sparse products, once
            raise RuntimeError("fe_struct: the reduced matrix of the blocks differs from T^T K T")
        return first

    def _build_P(self):
        nr, T = self.nr, self.T
        ptr, col, val = T.indptr.astype(np.int64), T.indices.astype(np.int64), T.data
        iperm = np.empty(nr, dtype=np.int64); iperm[self.perm] = np.arange(nr)
        keys, ws, ss = [], [], []

        def expand(I, J, s):
            cI, cJ = ptr[I + 1] - ptr[I], ptr[J + 1] - ptr[J]
            m = cI * cJ
            one = m == 1
            if one.any():
                pi, pj = ptr[I[one]], ptr[J[one]]
                a, b = iperm[col[pi]], iperm[col[pj]]
                keep = a <= b
                keys.append(b[keep] * nr + a[keep]); ws.append((val[pi] * val[pj])[keep]); ss.append(s[one][keep])
            gen = m > 1
            if gen.any():
                Ig, Jg, sg, cJg, mg = I[gen], J[gen], s[gen], cJ[gen], m[gen]
                idx = np.repeat(np.arange(len(Ig)), mg)
                loc = np.arange(len(idx)) - np.repeat(np.cumsum(mg) - mg, mg)
                pi, pj = ptr[Ig[idx]] + loc // cJg[idx], ptr[Jg[idx]] + loc % cJg[idx]
                a, b = iperm[col[pi]], iperm[col[pj]]
                keep = a <= b
                keys.append(b[keep] * nr + a[keep]); ws.append((val[pi] * val[pj])[keep]); ss.append(sg[idx][keep])

        rc = np.arange(9)
        for q0 in range(0, self.nb, self.CHUNK):
            q = np.arange(q0, min(q0 + self.CHUNK, self.nb))
            I = (3 * self.bA[q].astype(np.int64)[:, None] + rc[None, :] // 3).ravel()
            J = (3 * self.bB[q].astype(np.int64)[:, None] + rc[None, :] % 3).ravel()
            s = (9 * q[:, None] + rc[None, :]).ravel()
            expand(I, J, s)
            off = np.repeat(self.bA[q] != self.bB[q], 9)             # the mirror of an off-diagonal block
            expand(J[off], I[off], s[off])
        key = np.concatenate(keys); w = np.concatenate(ws); s = np.concatenate(ss)
        del keys, ws, ss
        order = np.argsort(key, kind="stable")
        key = key[order]
        first = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
        uniq = key[first]
        P = sp.csr_matrix((w[order], s[order].astype(np.int32), np.r_[first, len(key)]), shape=(len(uniq), 9 * self.nb))
        # An entry no state can fill is left out of the pattern: a roving along x ties the x dofs of two elements only, and
        # with the eight zeros of its block kept the factor of the unit of five modules has 87 million entries, not 39.
        live = np.flatnonzero(abs(P) @ self._Dpat.ravel() > 0.0)
        self.P = P[live].tocsr()
        uniq = uniq[live]
        self.indices = (uniq % nr).astype(np.int32)
        self.indptr = np.searchsorted(uniq // nr, np.arange(nr + 1)).astype(np.int32)
        self._Dpat = None

    def _reduced(self, D):
        """The upper triangle of T^T K T in the order of the factorisation, CSC."""
        return sp.csc_matrix((self.P @ D.ravel(), self.indices, self.indptr), shape=(self.nr, self.nr))

    def factor(self, D):
        """The factorisation of T^T K T for the blocks D: CHOLMOD in the order found once; SuperLU when the matrix is not positive
        definite, as nonlinear._Factor does."""
        Ku = self._reduced(D)
        if not getattr(self, "ordered", True):          # analyse(factor=False): the natural order, METIS here
            try:
                return _Solver(_cholmod.cho_factor(Ku, supernodal_mode="supernodal", order="metis"))
            except _cholmod.CholmodError:
                return _Solver(spla.splu((Ku + sp.triu(Ku, 1).T).tocsc()), None, "superlu")
        try:
            return _Solver(_cholmod.cho_factor(Ku, supernodal_mode="supernodal", order="natural"), self.perm)
        except _cholmod.CholmodError:
            return _Solver(spla.splu((Ku + sp.triu(Ku, 1).T).tocsc()), self.perm, "superlu")

    def reduced_full(self, D):
        """T^T K T with both triangles, CSR, in the order of the factorisation (self.perm): the matrix of a Krylov solve
        (fesolver/krylov.py)."""
        Ku = self._reduced(D)
        A = (Ku + sp.triu(Ku, 1).T).tocsr()
        A.sort_indices()
        return A
