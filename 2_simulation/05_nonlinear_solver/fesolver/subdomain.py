"""Modules as subdomains (plan item F2 of 15_GPU_FEM/docs/nvidia_workflow.tex): the LINEAR solve of an assembly with every
module one subdomain, the CPU reference of a later GPU / multi-GPU version (one GPU per module).

The model is the linear one of fesolver.run: K of the TET10 mesh (per-module modulus), the constraints of
``run.assemble_and_factor`` (supports, imposed displacement, bonded node-to-surface ties of the touching pairs) eliminated by
the null-space matrix T, u = T u_r + g.  Interfaces in contact are, in the closed (compressive) state, linearised as the
interface elements of the conforming mesh (``constraints.interface_contact``, node to node on the coincident pairs): a spring
k_n A n n^T in the normal direction and k_t A (I - n n^T) in the plane (k_t = 0 is ATENA's frictionless K_tt = 0), K_x.

Partition (algebraic, exact).  Every mesh node belongs to one body and every body to one subdomain (a module; the web of a
piece, bonded to it, joins the subdomain of its piece).  K is block diagonal over the bodies.  Every interface spring (P, Q)
is split into two springs of 2 k in series with a virtual dof m per direction (the normal; the tangents when k_t > 0): the
half towards P belongs to P's subdomain, the other to Q's, m to both; eliminating m gives k back, so the solution is that of
K + K_x.  With T_s the rows of T at the dofs of subdomain s and its non-zero columns (the local retained dofs),

    K_r = sum_s P_s^T A_s P_s,        A_s = T_s^T K_s T_s.

A retained dof touched by two subdomains (a master dof of a tie whose slave lies in another subdomain, a virtual spring dof)
is an interface dof (Gamma), every other one is interior to its subdomain.  The interface problem is

    S u_G = g_G,   S = sum_s R_s^T S_s R_s,   S_s = A_BB - A_BI A_II^-1 A_IB,
    g_G = sum_s R_s^T (b_B - A_BI A_II^-1 b_I),     b_s = T_s^T (f_s - K_s g_s),

and the interiors follow from u_I = A_II^-1 (b_I - A_IB u_B): the primal Schur complement method (substructuring), equal
to the monolithic solve to the tolerance of the interface Krylov solve.  The master dofs a slave subdomain sees through T_s
("foreign" dofs) are grounded in its local Neumann problem (a master facet finer than its slave facet has motions no slave
node sees): ``ground`` times the owner's diagonal, 1 with the stiffness weights, a token 1e-10 with the owner weights.

Interface solve: PCG on S, S applied matrix-free (one pair of triangular solves with the Cholesky factor of A_II per
subdomain and application).  Preconditioners:
  "bddc"    balancing domain decomposition by constraints (Dohrmann 2003), the primal counterpart of FETI-DP (Farhat et al.
            2001; same spectrum, Mandel, Dohrmann and Tezaur 2005): ``n_primal`` interface nodes per module (farthest-point
            sampling; < 1: that fraction of its interface nodes) are primal, fixed in the local Neumann problems (so a floating
            module is no longer singular, its rigid and soft folding modes go to the coarse problem), the coarse basis Psi_s
            the energy-minimising extension of unit primal values, the coarse matrix sum Psi_s^T A_s Psi_s (dense, Cholesky);
            M r = sum_s R_s^T D_s (Psi_s u_Pi + w_s).  The default with weights="owner".
  "nn"      balancing Neumann-Neumann (Mandel 1993): M = sum_s R_s^T D_s S_s^+ D_s R_s by the local Neumann problems, with
            the coarse space of the rigid-body modes Z = [R_s^T D_s N_s] (N_s the null space of the local Neumann matrix: six
            modes for a floating module, those the supports leave free for a partly supported one; ``coarse="all"`` the six of
            every module), x_0 = Z S_0^-1 Z^T g, z = (I - Z S_0^-1 Z^T S) M r keeps the residual balanced, the singular local
            problems solved as a generalised inverse (the null space fixed at the dofs a pivoted QR of N_s picks).
  "lumped"  as "nn" with S_s^+ replaced by A_BB^-1;  "jacobi"  diagonal of sum_s A_BB;  "none".
  weights   "stiffness": D_s = diag(A_s) / sum_t diag(A_t) on Gamma; "owner": every node dof to the subdomain of its node (the
            shared virtual dofs by stiffness).  On the folded modules stacked face to face (the stacked facets are the
            interface) the owner weights with BDDC converge; NN with rigid modes only stalls on the soft folding modes of the
            free centre module (see outputs/subdomain/).

Execution: ``workers=0`` runs every subdomain in this process one after the other (the per-subdomain times are then the
split a GPU per module would take); ``workers=n`` starts n processes (spawn), each holding its subdomains, their matrices
and factors, the interface vectors travel over pipes (distributed memory, the model of one GPU per module; CHOLMOD through
cholespy holds the GIL, threads give no speed-up).

    python -m fesolver.subdomain --workers 5     # unit, WB1.0 quarter bonded, WB1.0 quarter springs: outputs/subdomain/
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "outputs" / "subdomain"


def hms(sec):
    """0h00m57s; below a minute with two decimals of the second (0h00m00.42s), the phases of the small cases are that short."""
    sec = float(sec)
    h, r = divmod(sec, 3600.0)
    m, s = divmod(r, 60.0)
    return f"{int(h)}h{int(m):02d}m{s:05.2f}s" if sec < 60 else f"{int(h)}h{int(m):02d}m{int(round(s)):02d}s"


# ─── sparse Cholesky (CHOLMOD through cholespy, as fesolver.run._Cholesky; SuperLU when cholespy is missing) ───────────

class _Factor:
    def __init__(self, A):
        A = sp.csr_matrix(A)
        self.n = A.shape[0]
        if self.n == 0:
            self.kind = "empty"
            return
        try:
            from cholespy import CholeskySolverD, MatrixType
            C = A.tocoo()
            self.f = CholeskySolverD(self.n, C.row.astype(np.int32), C.col.astype(np.int32), C.data.astype(np.float64), MatrixType.COO)
            self.kind = "cholesky"
        except ImportError:                                                   # pragma: no cover
            import scipy.sparse.linalg as spla
            self.f = spla.splu(A.tocsc(), permc_spec="COLAMD")
            self.kind = "direct"

    def solve(self, b):
        b = np.ascontiguousarray(b, dtype=np.float64)
        if self.n == 0:
            return np.zeros_like(b)
        if self.kind == "direct":
            return self.f.solve(b)
        x = np.zeros_like(b)
        self.f.solve(b, x)
        return x


def rigid_modes(X, E):
    """The six rigid-body modes (translations, rotations about the centroid, scaled by the size) at dofs that measure the
    displacement of the point X along the unit vector E (a node dof: E a unit axis; a virtual interface dof: the normal or a
    tangent of its pair); orthonormal columns."""
    c = X.mean(axis=0)
    L = max(float(np.abs(X - c).max()), 1e-12)
    r = (X - c) / L
    Y = np.zeros((len(X), 6))
    Y[:, :3] = E
    for k in range(3):
        e = np.zeros(3); e[k] = 1.0
        Y[:, 3 + k] = np.einsum("ij,ij->i", E, np.cross(e, r))
    return np.linalg.qr(Y)[0]


# ─── one subdomain: its local matrices, factors and the operations of the interface solve ───────────────────────────────

class Subdomain:
    """A_s (local retained dofs, the half springs of its split interface springs included), the interior / boundary split,
    the grounding G of its foreign dofs, the rigid modes and (BDDC) the positions P of its primal dofs in B.

    ``factor`` factorises A_II (the Dirichlet problem, every S application), the local Neumann matrix (preconditioner "nn")
    or A_BB ("lumped"), and finds the null space of the Neumann matrix among the rigid modes."""

    def __init__(self, sid, A, Ax, I, B, Y, precond="nn", coarse="floating", G=None, P=None):
        self.sid, self.I, self.B, self.precond, self.coarse = sid, np.asarray(I), np.asarray(B), precond, coarse
        A = sp.csr_matrix(A)
        self.A_II = A[self.I][:, self.I].tocsr()
        self.A_IB = A[self.I][:, self.B].tocsr()
        self.A_BB = A[self.B][:, self.B].tocsr()
        self.An = (A + Ax).tocsr() if Ax is not None else A           # the local Neumann matrix
        self.Y = Y
        self.G = G
        self.P = np.asarray(P if P is not None else [], int)              # BDDC: positions in B of the primal dofs
        self.times = dict(factor_dirichlet=0.0, factor_neumann=0.0, schur=0.0, neumann=0.0, condense=0.0, recover=0.0)
        self.n_apply = 0

    def factor(self):
        t = time.perf_counter()
        self.F_II = _Factor(self.A_II)
        self.times["factor_dirichlet"] = time.perf_counter() - t
        t = time.perf_counter()
        An = self.An
        d = An.diagonal()
        E = self.Y.T @ (An @ self.Y)                                    # energy of the rigid modes (Y orthonormal)
        w, V = np.linalg.eigh(0.5 * (E + E.T))
        tol = 1e-9 * max(float(d.mean()), 1e-300)
        N = self.Y @ V[:, w < tol]                                      # the null space of the Neumann matrix
        self.kernel = N.shape[1]
        self.fix = np.array([], int)
        self.kernel_neumann = self.kernel
        if self.G is not None and np.any(self.G):                       # the foreign dofs grounded
            An = (An + sp.diags(self.G)).tocsr()
            E = self.Y.T @ (An @ self.Y)
            w, V = np.linalg.eigh(0.5 * (E + E.T))
            Nn = self.Y @ V[:, w < tol]
            self.kernel_neumann = Nn.shape[1]
        else:
            Nn = N
        if self.precond == "nn":
            if self.kernel_neumann:
                piv = sla.qr(Nn.T, pivoting=True, mode="r")[1]
                self.fix = np.sort(piv[:self.kernel_neumann])           # the dofs that fix the null space (generalised inverse)
            self.free = np.setdiff1d(np.arange(An.shape[0]), self.fix)
            self.F_N = _Factor(An[self.free][:, self.free])
            self.An_reg = An
        elif self.precond == "lumped":
            self.F_N = _Factor(An[self.B][:, self.B])
        elif self.precond == "bddc":
            self._bddc(An)
        modes = N if self.coarse != "all" or self.kernel == 6 else self.Y
        self.N_B = modes[self.B] if (self.kernel or self.coarse == "all") and self.precond in ("nn", "lumped") else np.zeros((len(self.B), 0))
        self.times["factor_neumann"] = time.perf_counter() - t
        extra = dict(Kc=self.Kc) if self.precond == "bddc" else {}
        return dict(extra, sid=self.sid, kernel=int(self.kernel), kernel_neumann=int(self.kernel_neumann), n_foreign=int(np.count_nonzero(self.G)) if self.G is not None else 0, N_B=self.N_B, diagB=d[self.B], n_I=int(len(self.I)), n_B=int(len(self.B)),
                    times=dict(self.times))

    def _bddc(self, An):
        """The local Neumann matrix with the primal dofs fixed (factorised), the coarse basis Psi on B (the energy-minimising
        extension of a unit primal value, Dohrmann 2003) and the local coarse matrix Psi^T A Psi."""
        n = An.shape[0]
        Bp = self.B[self.P]
        r = np.setdiff1d(np.arange(n), Bp)
        try:
            self.F_r = _Factor(An[r][:, r])
        except ValueError as e:
            raise ValueError(f"subdomain {self.sid}: the primal dofs leave its Neumann problem singular, take more primal nodes") from e
        A_rp = An[r][:, Bp].toarray()
        Psi_r = -self.F_r.solve(A_rp) if len(Bp) else np.zeros((len(r), 0))
        self.Kc = An[Bp][:, Bp].toarray() + A_rp.T @ Psi_r
        self.pos_r = -np.ones(n, int)
        self.pos_r[r] = np.arange(len(r))
        self.nonP = np.setdiff1d(np.arange(len(self.B)), self.P)
        Psi_B = np.zeros((len(self.B), len(Bp)))
        Psi_B[self.nonP] = Psi_r[self.pos_r[self.B[self.nonP]]]
        Psi_B[self.P, np.arange(len(Bp))] = 1.0
        self.Psi_B, self.r = Psi_B, r

    def bddc_local(self, yB):
        """The local correction of BDDC: the Neumann problem with the primal dofs fixed, load y on B, result on B."""
        t = time.perf_counter()
        rhs = np.zeros(len(self.r))
        rhs[self.pos_r[self.B[self.nonP]]] = yB[self.nonP]
        w = self.F_r.solve(rhs)
        x = np.zeros(len(self.B))
        x[self.nonP] = w[self.pos_r[self.B[self.nonP]]]
        c = self.Psi_B.T @ yB                                             # the coarse right-hand side of this module
        self.times["neumann"] += time.perf_counter() - t
        return x, c

    def bddc_prolong(self, uP, x):
        """Psi_s u_Pi + w_s: the coarse correction extended into the module, plus its local correction."""
        t = time.perf_counter()
        z = self.Psi_B @ uP + x
        self.times["neumann"] += time.perf_counter() - t
        return z

    def schur(self, xB):
        """S_s x_B = A_BB x_B - A_BI A_II^-1 A_IB x_B (x_B one vector or a block of columns)."""
        t = time.perf_counter()
        y = self.A_BB @ xB - self.A_IB.T @ self.F_II.solve(self.A_IB @ xB)
        self.times["schur"] += time.perf_counter() - t
        self.n_apply += 1
        return y

    def neumann(self, yB):
        """S_s^+ y_B ("nn", the Neumann problem, balanced y) or A_BB^-1 y_B ("lumped")."""
        t = time.perf_counter()
        if self.precond == "lumped":
            x = self.F_N.solve(yB)
        else:
            r = np.zeros(self.An_reg.shape[0])
            r[self.B] = yB
            z = np.zeros_like(r)
            z[self.free] = self.F_N.solve(r[self.free])
            x = z[self.B]
        self.times["neumann"] += time.perf_counter() - t
        return x

    def condense(self, b):
        """b_B - A_BI A_II^-1 b_I of the local right-hand side b (local retained dofs)."""
        t = time.perf_counter()
        y = b[self.B] - self.A_IB.T @ self.F_II.solve(b[self.I])
        self.times["condense"] += time.perf_counter() - t
        return y

    def recover(self, b, uB):
        t = time.perf_counter()
        uI = self.F_II.solve(b[self.I] - self.A_IB @ uB)
        self.times["recover"] += time.perf_counter() - t
        return uI


def _worker(conn, payloads, precond, coarse):
    """A process holding some subdomains: receives (command, {sid: argument}) and answers {sid: result}."""
    subs = {p["sid"]: Subdomain(p["sid"], p["A"], p["Ax"], p["I"], p["B"], p["Y"], precond, coarse, p.get("G"), p.get("P")) for p in payloads}
    conn.send("ready")
    while True:
        cmd, args = conn.recv()
        if cmd == "stop":
            break
        t = time.perf_counter()
        if cmd == "factor":
            out = {s: d.factor() for s, d in subs.items()}
        elif cmd == "times":
            out = {s: dict(d.times, n_apply=d.n_apply) for s, d in subs.items()}
        else:
            out = {s: getattr(subs[s], cmd)(*a) for s, a in args.items()}
        conn.send((out, time.perf_counter() - t))
    conn.close()


class Pool:
    """The subdomains, in this process (workers = 0) or in worker processes; ``call(cmd, {sid: args})`` -> {sid: result}."""

    def __init__(self, payloads, precond, coarse, workers=0):
        self.workers = int(workers)
        self.busy = 0.0                                     # summed compute time inside the workers (or here)
        if self.workers <= 0:
            self.subs = {p["sid"]: Subdomain(p["sid"], p["A"], p["Ax"], p["I"], p["B"], p["Y"], precond, coarse, p.get("G"), p.get("P")) for p in payloads}
            return
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        n = min(self.workers, len(payloads))
        groups = [payloads[k::n] for k in range(n)]
        self.owner, self.conns, self.procs = {}, [], []
        for k, g in enumerate(groups):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, g, precond, coarse), daemon=True)
            p.start()
            self.conns.append(a); self.procs.append(p)
            for q in g:
                self.owner[q["sid"]] = k
        for c in self.conns:
            assert c.recv() == "ready"

    def call(self, cmd, args=None):
        if self.workers <= 0:
            if cmd == "factor":
                return {s: d.factor() for s, d in self.subs.items()}
            if cmd == "times":
                return {s: dict(d.times, n_apply=d.n_apply) for s, d in self.subs.items()}
            return {s: getattr(self.subs[s], cmd)(*a) for s, a in args.items()}
        per = [dict() for _ in self.conns]
        if args is not None:
            for s, a in args.items():
                per[self.owner[s]][s] = a
        for c, a in zip(self.conns, per):
            c.send((cmd, a))
        out = {}
        for c in self.conns:
            o, _ = c.recv()
            out.update(o)
        return out

    def close(self):
        if self.workers > 0:
            for c in self.conns:
                c.send(("stop", None))
            for p in self.procs:
                p.join(timeout=10)


# ─── the decomposition of the assembled linear system ─────────────────────────────────────────────────────────────────

@dataclass
class Decomposition:
    T: sp.csr_matrix
    g: np.ndarray
    dofs: dict                 # sid -> physical dofs of the subdomain
    cols: dict                 # sid -> local retained dofs (global retained index)
    Tl: dict                   # sid -> T_s restricted to its columns
    K_s: dict                  # sid -> K of the subdomain (physical dofs)
    gamma: np.ndarray          # retained index of every interface dof
    gB: dict                   # sid -> position in gamma of the local boundary dofs
    K_x: sp.csr_matrix | None  # the interface springs (physical), None without
    Ax_G: sp.csr_matrix | None # T^T K_x T on gamma
    payloads: list = field(default_factory=list)
    I_cols: dict = field(default_factory=dict)  # sid -> retained index of its interior dofs
    owner_G: np.ndarray | None = None  # the subdomain whose physical dof each interface dof is
    gamma_node: np.ndarray | None = None  # the mesh node of every interface dof
    X: np.ndarray | None = None
    times: dict = field(default_factory=dict)


def pieces_of(K, node_sub):
    """The stiffness of every subdomain from K block diagonal over the subdomains given per node: {sid: (dofs, K_s)}."""
    K = sp.csr_matrix(K)
    dof_sub = np.repeat(np.asarray(node_sub), 3)
    out, nnz = {}, 0
    for s in sorted(int(q) for q in np.unique(node_sub)):
        d = np.flatnonzero(dof_sub == s)
        out[s] = (d, K[d][:, d].tocsr())
        nnz += out[s][1].nnz
    if nnz != K.nnz:
        raise ValueError(f"K couples two subdomains ({K.nnz - nnz} entries outside the blocks): an element across two subdomains")
    return out


def decompose(pieces, T, g, keep, Xd, Ed, owner_dof, ground=1.0):
    """Split the constrained system into its subdomains.

    ``pieces`` {sid: (dofs, K_s)}: the stiffness of every subdomain on its dofs (they may share dofs, the virtual dofs of the
    split interface springs; K = sum of the pieces); T, g, keep of run.assemble_and_factor (extended by the virtual dofs);
    per dof its point Xd, direction Ed and owner (the subdomain of its node, -1 for a shared virtual dof)."""
    t0 = time.perf_counter()
    T = sp.csr_matrix(T)
    sids = sorted(pieces)
    dofs, cols, Tl, K_s = {}, {}, {}, {}
    count = np.zeros(T.shape[1], int)
    for s in sids:
        d, Ks = pieces[s]
        dofs[s], K_s[s] = np.asarray(d), sp.csr_matrix(Ks)
        Ts = T[dofs[s]]
        c = np.unique(Ts.indices)
        cols[s] = c
        Tl[s] = Ts[:, c].tocsr()
        count[c] += 1
    if (count == 0).any():
        raise ValueError(f"{int((count == 0).sum())} retained dofs belong to no subdomain")
    on_G = count >= 2
    gamma = np.flatnonzero(on_G)
    pos = -np.ones(T.shape[1], int)
    pos[gamma] = np.arange(len(gamma))
    keep = np.asarray(keep)                                              # the dof of every retained column (T = I there)
    gB, payloads, I_cols = {}, [], {}
    for s in sids:
        c = cols[s]
        A = (Tl[s].T @ K_s[s] @ Tl[s]).tocsr()
        isB = on_G[c]
        I, B = np.flatnonzero(~isB), np.flatnonzero(isB)
        gB[s] = pos[c[B]]
        Y = rigid_modes(Xd[keep[c]], Ed[keep[c]])
        payloads.append(dict(sid=s, A=A, Ax=None, I=I, B=B, Y=Y, G=None))
        I_cols[s] = c[I]
    # foreign columns: master dofs of a tie that belong to another subdomain (the slave side of s sees them through T_s); a
    # master facet finer than its slave facet has motions no slave node sees, the local Neumann matrix is singular there, so
    # the foreign dofs are grounded on ``ground`` times the diagonal of their owner (1: a Robin-type condition, the neighbour
    # holds them; a token 1e-10 with the owner weights, which put no load on them)
    owner = np.asarray(owner_dof)[keep]
    d_own = np.zeros(T.shape[1])
    for q in payloads:
        c = cols[q["sid"]]
        mine = owner[c] == q["sid"]
        d_own[c[mine]] = q["A"].diagonal()[mine]
    for q in payloads:
        c = cols[q["sid"]]
        q["G"] = ground * np.where((owner[c] == q["sid"]) | (owner[c] < 0), 0.0, d_own[c])
    return Decomposition(owner_G=owner[gamma], gamma_node=None, X=Xd[keep[gamma]], T=T, g=np.asarray(g, float), dofs=dofs, cols=cols,
                         Tl=Tl, K_s=K_s, gamma=gamma, gB=gB, K_x=None, Ax_G=None, payloads=payloads, I_cols=I_cols,
                         times=dict(decompose=time.perf_counter() - t0))


# ─── the solver ───────────────────────────────────────────────────────────────────────────────────────────────────────

class SchurSolver:
    """Primal Schur complement method over the subdomains of a Decomposition (see the module docstring)."""

    def __init__(self, dec, precond="nn", coarse="floating", workers=0, tol=1e-12, maxiter=3000, log=None, weights="stiffness", n_primal=24):
        self.dec, self.precond, self.coarse, self.tol, self.maxiter, self.weights = dec, precond, coarse, tol, maxiter, weights
        self.log = log or (lambda *a, **k: None)
        self.nG = len(dec.gamma)
        self.n_primal = 0
        if precond == "bddc":
            self._primal(n_primal)
        t = time.perf_counter()
        self.pool = Pool(dec.payloads, precond, coarse, workers)
        self.times = dict(start_workers=time.perf_counter() - t)
        t = time.perf_counter()
        info = self.pool.call("factor")
        self.times["factor"] = time.perf_counter() - t
        self.info = info
        self.sids = sorted(info)
        # stiffness weights: D_s = diag_s / sum_t diag_t on the boundary dofs (a partition of unity on Gamma)
        tot = np.zeros(self.nG)
        for s in self.sids:
            tot[dec.gB[s]] += info[s]["diagB"]
        if weights == "owner":                                          # the subdomain that owns the physical dof takes it all
            self.D = {s: np.where(dec.owner_G[dec.gB[s]] < 0, info[s]["diagB"] / tot[dec.gB[s]],     # shared virtual dofs: stiffness
                                  (dec.owner_G[dec.gB[s]] == s).astype(float)) for s in self.sids}
        else:
            self.D = {s: info[s]["diagB"] / tot[dec.gB[s]] for s in self.sids}
        self.jac = tot + (dec.Ax_G.diagonal() if dec.Ax_G is not None else 0.0)
        t = time.perf_counter()
        cols = []
        for s in self.sids:
            NB = info[s]["N_B"]
            for k in range(NB.shape[1]):
                z = np.zeros(self.nG)
                z[dec.gB[s]] += self.D[s] * NB[:, k]
                cols.append(z)
        self.Z = np.array(cols).T if cols and precond in ("nn", "lumped") else np.zeros((self.nG, 0))
        if self.Z.shape[1]:
            self.SZ = self.apply_S(self.Z)
            S0 = self.Z.T @ self.SZ
            w, V = np.linalg.eigh(0.5 * (S0 + S0.T))
            keep = w > 1e-12 * w.max()
            self.S0inv = (V[:, keep] / w[keep]) @ V[:, keep].T
        if precond == "bddc":
            nP = len(self.pi_G)
            SP = np.zeros((nP, nP))
            for s in self.sids:
                g = self.pi_idx[s]
                SP[np.ix_(g, g)] += info[s]["Kc"]
            self.SP = sla.cho_factor(0.5 * (SP + SP.T))
            self.Z = np.zeros((self.nG, 0))
        self.times["coarse"] = time.perf_counter() - t
        self.n_floating = sum(1 for s in self.sids if info[s]["kernel"] == 6)
        self.n_partial = sum(1 for s in self.sids if 0 < info[s]["kernel"] < 6)

    def _primal(self, k):
        """Primal (corner) nodes of BDDC: per subdomain, k nodes of its interface (k < 1: that fraction of them) spread by
        farthest-point sampling; every
        interface dof of a chosen node is primal (continuous in the coarse problem), in every subdomain that has it."""
        dec = self.dec
        chosen = set()
        key = np.unique(np.round(dec.X, 6), axis=0, return_inverse=True)[1].ravel()    # interface dofs at one point: one node
        first = np.zeros(key.max() + 1, int)
        first[key[::-1]] = np.arange(len(key))[::-1]
        for q in dec.payloads:
            nodes = np.unique(key[dec.gB[q["sid"]]])
            if not len(nodes):
                continue

            P = dec.X[first[nodes]]
            pick = [int(np.argmax(np.linalg.norm(P - P.mean(0), axis=1)))]
            dist = np.linalg.norm(P - P[pick[0]], axis=1)
            kk = int(np.ceil(k * len(nodes))) if k < 1 else int(k)          # a count, or a fraction of the interface nodes
            for _ in range(min(max(kk, 3), len(nodes)) - 1):
                j = int(np.argmax(dist)); pick.append(j)
                dist = np.minimum(dist, np.linalg.norm(P - P[j], axis=1))
            chosen.update(int(nodes[j]) for j in pick)
        prim = np.isin(key, np.array(sorted(chosen)))
        self.pi_G = np.flatnonzero(prim)
        pos = -np.ones(self.nG, int)
        pos[self.pi_G] = np.arange(len(self.pi_G))
        self.pi_idx = {}
        for q in dec.payloads:
            Pl = np.flatnonzero(prim[dec.gB[q["sid"]]])
            q["P"] = Pl
            self.pi_idx[q["sid"]] = pos[dec.gB[q["sid"]][Pl]]
        self.n_primal = int(len(chosen))

    # interface operators
    def apply_S(self, x):
        dec = self.dec
        out = self.pool.call("schur", {s: (x[dec.gB[s]],) for s in self.sids})
        y = dec.Ax_G @ x if dec.Ax_G is not None else np.zeros_like(x)
        for s in self.sids:
            y[dec.gB[s]] += out[s]
        return y

    def _proj(self, z):
        return z - self.Z @ (self.S0inv @ (self.SZ.T @ z)) if self.Z.shape[1] else z

    def apply_M(self, r):
        if self.precond == "none":
            return r.copy()
        if self.precond == "jacobi":
            return r / self.jac
        dec = self.dec
        if self.precond == "bddc":
            out = self.pool.call("bddc_local", {s: (self.D[s] * r[dec.gB[s]],) for s in self.sids})
            fP = np.zeros(len(self.pi_G))
            for s in self.sids:
                fP[self.pi_idx[s]] += out[s][1]                           # indices unique within a module
            uP = sla.cho_solve(self.SP, fP)
            zs = self.pool.call("bddc_prolong", {s: (uP[self.pi_idx[s]], out[s][0]) for s in self.sids})
            z = np.zeros_like(r)
            for s in self.sids:
                z[dec.gB[s]] += self.D[s] * zs[s]
            return z
        out = self.pool.call("neumann", {s: (self.D[s] * r[dec.gB[s]],) for s in self.sids})
        z = np.zeros_like(r)
        for s in self.sids:
            z[dec.gB[s]] += self.D[s] * out[s]
        return self._proj(z)

    def pcg(self, b):
        x = self.Z @ (self.S0inv @ (self.Z.T @ b)) if self.Z.shape[1] else np.zeros_like(b)
        r = b - self.apply_S(x) if self.Z.shape[1] else b.copy()
        nb = max(np.linalg.norm(b), 1e-300)
        hist = [np.linalg.norm(r) / nb]
        z = self.apply_M(r)
        p = z.copy()
        rz = r @ z
        it = 0
        while hist[-1] > self.tol and it < self.maxiter:
            q = self.apply_S(p)
            a = rz / (p @ q)
            x += a * p
            r -= a * q
            it += 1
            hist.append(np.linalg.norm(r) / nb)
            if hist[-1] <= self.tol:
                break
            z = self.apply_M(r)
            rz_new = r @ z
            p = z + (rz_new / rz) * p
            rz = rz_new
        return x, it, hist

    def solve(self, f):
        """u (physical), the PCG iterations and history, the times of the phases."""
        dec = self.dec
        t = time.perf_counter()
        b = {s: dec.Tl[s].T @ (f[dec.dofs[s]] - dec.K_s[s] @ dec.g[dec.dofs[s]]) for s in self.sids}   # b_s = T_s^T (f_s - K_s g_s)
        cond = self.pool.call("condense", {s: (b[s],) for s in self.sids})
        gG = np.zeros(self.nG)
        if dec.K_x is not None and np.any(dec.g):
            gG -= (dec.T.T @ (dec.K_x @ dec.g))[dec.gamma]
        for s in self.sids:
            gG[dec.gB[s]] += cond[s]
        t_rhs = time.perf_counter() - t
        t = time.perf_counter()
        uG, it, hist = self.pcg(gG)
        t_pcg = time.perf_counter() - t
        t = time.perf_counter()
        uI = self.pool.call("recover", {s: (b[s], uG[dec.gB[s]]) for s in self.sids})
        ur = np.zeros(dec.T.shape[1])
        ur[dec.gamma] = uG
        for s in self.sids:
            ur[dec.I_cols[s]] = uI[s]
        u = dec.T @ ur + dec.g
        t_rec = time.perf_counter() - t
        return u, it, hist, dict(rhs=t_rhs, interface=t_pcg, recovery=t_rec)

    def close(self):
        self.pool.close()


def reactions(sysm, K_s, dofs, u, f, n):
    """The reactions of fesolver.run.solve_load from a displacement: r = K u - f, assembled subdomain by subdomain (K_s u_s,
    the half springs of the split interface included), the tie forces handed on to the dofs that carry them (Wf), kept at the
    fixed dofs; ``n`` the physical dofs (the virtual dofs of the springs follow them)."""
    r = -np.asarray(f, float).copy()
    for s in K_s:
        r[dofs[s]] += K_s[s] @ u[dofs[s]]
    r = r[:n]
    Wf, slaves = sysm["Wf"], sysm["slaves"]
    fixed = np.zeros(len(r), dtype=bool)
    fixed[sysm["fixed"]] = True
    tied = ~fixed[slaves]
    full = r + Wf[tied].T @ r[slaves[tied]]
    return np.where(fixed, full, 0.0)


# ─── the cases: the linear model of fesolver.run, then both solves ─────────────────────────────────────────────────────

def interface_springs(mesh, prox, k_n, k_t, n):
    """K_x of the interface elements of the conforming mesh in the closed state: per node pair (P, Q) with the normal n and
    the tributary area A, k_n A n n^T + k_t A (I - n n^T) on u_P - u_Q."""
    P, Q = prox["nodes"][:, 0], prox["nodes"][:, 1]
    nv = prox["v"][:, 1]                                               # +n at Q (v at P is -n)
    A = prox["area"]
    k = k_n * A[:, None, None] * np.einsum("ni,nj->nij", nv, nv) + k_t * A[:, None, None] * (np.eye(3)[None] - np.einsum("ni,nj->nij", nv, nv))
    rows, cols, vals = [], [], []
    for a, sa in ((P, 1.0), (Q, -1.0)):
        for b, sb in ((P, 1.0), (Q, -1.0)):
            for i in range(3):
                for j in range(3):
                    rows.append(3 * a + i); cols.append(3 * b + j); vals.append(sa * sb * k[:, i, j])
    return sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()


def spring_data(prox, k_n, k_t):
    """The closed interface elements as data: the node pairs (P, Q), the normal n (outward of Q's body), the area, k_n, k_t."""
    return dict(P=np.asarray(prox["nodes"][:, 0], int), Q=np.asarray(prox["nodes"][:, 1], int), n=np.asarray(prox["v"][:, 1], float),
                A=np.asarray(prox["area"], float), k_n=float(k_n), k_t=float(k_t))


def _tangents(n):
    t = np.where(np.abs(n[:, :1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
    t1 = np.cross(n, t); t1 /= np.linalg.norm(t1, axis=1)[:, None]
    return t1, np.cross(n, t1)


def split_system(model):
    """The system of the subdomains: K split into its pieces; every interface spring (P, Q) split into two springs of twice
    the stiffness in series with a virtual dof m per direction (the normal; the two tangents when k_t > 0) between them,
    2 k A (e.u_P - m)^2 / 2 in P's subdomain and 2 k A (m - e.u_Q)^2 / 2 in Q's: m is shared, an interface dof, and
    eliminating it gives back k A (e.(u_P - u_Q))^2 / 2, so the solution is that of K + K_x (a floating module held by springs
    only keeps its rigid modes in its local Neumann problem, as a module held by ties).  Returns pieces, T, g, keep, the
    point, direction and owner of every dof, f and the number of physical dofs."""
    sysm, mesh = model["sysm"], model["mesh"]
    X = np.asarray(mesh.nodes, float)
    node_sub = np.asarray(model["node_sub"])
    n = 3 * len(X)
    d = np.arange(n)
    Xd, Ed, own = X[d // 3], np.eye(3)[d % 3], node_sub[d // 3]
    T, g, keep, f = sp.csr_matrix(sysm["T"]), np.asarray(sysm["g"], float), np.asarray(sysm["keep"]), np.asarray(model["f"], float)
    pieces = pieces_of(model["K"], node_sub)
    sd_ = model.get("springs")
    if not sd_:
        return pieces, T, g, keep, Xd, Ed, own, f, n
    P, Q, nv, A = sd_["P"], sd_["Q"], sd_["n"], sd_["A"]
    dirs = [(nv, sd_["k_n"])]
    if sd_["k_t"] > 0:
        t1, t2 = _tangents(nv)
        dirs += [(t1, sd_["k_t"]), (t2, sd_["k_t"])]
    m = len(P)
    nvir = m * len(dirs)
    rows, cols, vals, tag = [], [], [], []
    vX, vE, vown = [], [], []
    for j, (e, k) in enumerate(dirs):
        mv = n + j * m + np.arange(m)                                    # the virtual dofs of this direction
        vX.append(X[P]); vE.append(e)
        vown.append(np.where(node_sub[P] == node_sub[Q], node_sub[P], -1))
        for node in (P, Q):
            idx = np.column_stack([3 * node, 3 * node + 1, 3 * node + 2, mv])               # (m, 4)
            v = np.column_stack([e, -np.ones(m)])                                              # e.u - m
            kk = 2.0 * k * A
            for a in range(4):
                for b in range(4):
                    rows.append(idx[:, a]); cols.append(idx[:, b]); vals.append(kk * v[:, a] * v[:, b]); tag.append(node_sub[node])
    rows, cols, vals, tag = map(np.concatenate, (rows, cols, vals, tag))
    N = n + nvir
    out = {}
    for s, (ds, Ks) in pieces.items():
        sel = tag == s
        dv = np.unique(np.concatenate([rows[sel][rows[sel] >= n], ds[:0]]))                  # this subdomain's virtual dofs
        dd = np.concatenate([ds, dv])
        loc = -np.ones(N, int); loc[dd] = np.arange(len(dd))
        Kh = sp.coo_matrix((vals[sel], (loc[rows[sel]], loc[cols[sel]])), shape=(len(dd), len(dd)))
        out[s] = (dd, (sp.block_diag([Ks, sp.csr_matrix((len(dv), len(dv)))]) + Kh).tocsr())
    T = sp.block_diag([T, sp.identity(nvir)]).tocsr()
    keep = np.concatenate([keep, n + np.arange(nvir)])
    g = np.concatenate([g, np.zeros(nvir)])
    f = np.concatenate([f, np.zeros(nvir)])
    return (out, T, g, keep, np.vstack([Xd] + vX), np.vstack([Ed] + vE), np.concatenate([own] + vown), f, n)


def model(mesh, by_index, pairs, supports, f, E, nu, tie="nts", springs=None, prescribed=None, node_sub=None):
    """The linear system of a meshed assembly (any solids): K (E scalar or per element), the constraints of
    run.assemble_and_factor (supports, imposed displacement, ties; a pair in "contact" gets no row, its springs are K_x), the
    load f; the subdomain of every node is its body unless ``node_sub`` says otherwise.  ``springs`` (spring_data): the
    closed interface elements of the contact pairs, K_x in the monolithic system, split in the subdomain one."""
    from . import elements as el
    from .run import assemble_and_factor
    K = el.stiffness(mesh.nodes, mesh.tets, E, nu).tocsr()
    K_x = None
    if springs:
        K_x = interface_springs(mesh, dict(nodes=np.column_stack([springs["P"], springs["Q"]]), v=np.stack([-springs["n"], springs["n"]], 1),
                                           area=springs["A"]), springs["k_n"], springs["k_t"], mesh.n_dofs)
    sysm = assemble_and_factor(mesh, by_index, pairs, supports, dict(E=float(np.mean(E)), nu=nu), lambda *a, **k: None, None, tie, None, "cholesky",
                               E=E, K=K if K_x is None else (K + K_x).tocsr(), prescribed=prescribed, penalty=True, factor=False)
    return dict(mesh=mesh, by_index=by_index, pairs=pairs, tie=tie, sysm=sysm, K=K, K_x=K_x, springs=springs, f=np.asarray(f, float),
                node_sub=np.asarray(mesh.node_module if node_sub is None else node_sub), n_springs=len(springs["P"]) if springs else 0, times={})


def linear_model(case, interface="tie", k_n=None, k_t=0.0, merge_webs=True, mesh_size=None, log=print):
    """The linear system of a case as fesolver.run builds it: geometry, mesh, per-module modulus, supports, ties, loads.

    ``interface`` "tie": every touching pair bonded (node to surface, ``tie`` of the case if it is "nts" or "mortar"), the bolts
    and the pretension left out (they are the nonlinear part); "springs": the pairs ``real_assembly.ties`` (or the case) puts
    in contact become the closed interface elements of the conforming mesh (k_n [N/mm^3], default 10 E / h as nlrun; k_t),
    the others stay bonded.  The load: the force entries and the self-weight, or the imposed displacement (unscaled) with the
    self-weight.  Returns a dict with mesh, sysm (constraints of run.assemble_and_factor, not factorised), K (bodies), K_x,
    f, node_sub (subdomain of every node: the module; a web joins its piece when ``merge_webs``)."""
    from . import elements as el
    from .constraints import interface_contact
    from .geometry import apply_lines, build_module, resolve_instructions, touching_facets
    from .material import homogenise_modules
    from .mesh import mesh_assembly
    from .real_assembly import case_solids
    from .run import assemble_and_factor, load_case, load_vector

    case = load_case(case)
    t0 = time.perf_counter()
    material = dict(case.get("material") or {})
    reinf = {k: material[k] for k in ("l_x", "l_y", "n_layers") if k in material}
    mod = build_module({**(case.get("parameters") or {}), **reinf})
    kind = case.get("kind", "TMSE")
    instructions = resolve_instructions(case.get("assembly", case.get("instructions", "unit")))
    solids, mod = case_solids(case, mod, kind, instructions)
    solids = apply_lines(solids, case)
    by_index = {s["index"]: s for s in solids}
    pairs = touching_facets(solids)
    if interface == "tie":
        tie = case.get("tie") if case.get("tie") in ("nts", "mortar") else "nts"
    elif interface == "springs":
        if case.get("real"):
            from .real_assembly import ties as real_ties
            tie = real_ties(solids, pairs)
        else:
            tie = {"default": "contact"}
    else:
        raise ValueError(f"interface {interface!r}: 'tie' or 'springs'")
    mat, per_module = homogenise_modules(material, solids, mod.h)
    l_e = float(mesh_size or case.get("mesh_size", mod.h))
    mesh = mesh_assembly(solids, l_e, hole_size=case.get("hole_size"))
    mesh.spec_cache = {}
    E_mod = {m["module"]: m["E"] for m in per_module}
    rho_mod = {m["module"]: m["rho"] for m in per_module}
    E_e = np.array([E_mod[int(m)] for m in mesh.tet_module])
    rho_e = np.array([rho_mod[int(m)] for m in mesh.tet_module])
    t_mesh = time.perf_counter() - t0
    loads = case.get("loads", [])
    disp = [e for e in loads if e["type"] == "displacement"]
    pres = dict(disp[0], scale="none") if disp else None
    t = time.perf_counter()
    K = el.stiffness(mesh.nodes, mesh.tets, E_e, mat["nu"]).tocsr()
    t_K = time.perf_counter() - t
    n = mesh.n_dofs
    K_x, n_springs, springs = None, 0, None
    if interface == "springs":
        bonded = {frozenset((int(i), int(j))) for i, _, j, _ in pairs
                  if (tie.get("%d-%d" % tuple(sorted((int(i), int(j)))), tie.get("default", "nts")) if isinstance(tie, dict) else tie) != "contact"}
        prox = interface_contact(mesh, by_index, bonded, skip=set())
        if prox is None or not len(prox["nodes"]):
            raise ValueError("no coincident node pairs: the springs need a conforming mesh (mesh.mesh_conforming)")
        k_n = float(k_n if k_n is not None else 10.0 * float(mat["E"]) / float(mod.h))
        K_x = interface_springs(mesh, prox, k_n, float(k_t), n)
        springs = spring_data(prox, k_n, k_t)
        n_springs = int(len(prox["nodes"]))
    sysm = assemble_and_factor(mesh, by_index, pairs, case.get("supports", []), mat, lambda *a, **k: None, None, tie, None, "cholesky",
                               E=E_e, K=K if K_x is None else (K + K_x).tocsr(), prescribed=pres, penalty=True, factor=False)
    f = np.zeros(n)
    for e in loads:
        if e["type"] not in ("displacement", "pretension"):
            f += load_vector(e, mesh, by_index, rho_e)
    if case.get("self_weight", True) and not any(e["type"] == "self_weight" for e in loads):
        f += load_vector({"type": "self_weight"}, mesh, by_index, rho_e)
    sub = {}
    for s in solids:
        sub[s["index"]] = int(s["of"]) if (merge_webs and s.get("role") == "web" and "of" in s) else int(s["index"])
    node_sub = np.array([sub[int(m)] for m in mesh.node_module])
    log(f"[{hms(time.perf_counter() - t0)}] {case.get('name')}: {len(solids)} bodies, {len(set(sub.values()))} subdomains, {len(mesh.nodes)} nodes, "
        f"{len(mesh.tets)} TET10, {n} dofs ({len(sysm['keep'])} retained), {len(pairs)} touching pairs, "
        f"{'interface springs: %d node pairs, k_n %.0f, k_t %.0f N/mm3' % (n_springs, k_n, k_t) if K_x is not None else 'bonded ties (%s)' % tie}"
        + (", imposed displacement" if pres else ""))
    return dict(case=case, mesh=mesh, by_index=by_index, solids=solids, pairs=pairs, tie=tie, sysm=sysm, K=K, K_x=K_x, springs=springs, f=f, node_sub=node_sub,
                n_springs=n_springs, k_n=k_n, k_t=k_t, times=dict(mesh=t_mesh, stiffness=t_K))


def monolithic(model, log=print):
    """The monolithic linear solve of fesolver.run: K_r = T^T K T, CHOLMOD (run.make_solver), run.solve_load."""
    from .run import make_solver, solve_load
    sysm, mesh = model["sysm"], model["mesh"]
    K = sysm["K"]
    t = time.perf_counter()
    Kr = (sysm["T"].T @ K @ sysm["T"]).tocsr()
    t_red = time.perf_counter() - t
    t = time.perf_counter()
    lu = make_solver(Kr, mesh.nodes, sysm["keep"], "cholesky")
    t_fac = time.perf_counter() - t
    t = time.perf_counter()
    fr = sysm["T"].T @ (model["f"] - K @ sysm["g"])
    lu.solve(fr)                                                           # the pair of triangular solves alone
    t_tri = time.perf_counter() - t
    t = time.perf_counter()
    u, res, R, _ = solve_load(dict(sysm, Kr=Kr, lu=lu), model["f"])        # run.solve_load: solve, residual check, reactions
    t_sol = time.perf_counter() - t
    return u, R, dict(reduce=t_red, factor=t_fac, triangular=t_tri, solve=t_sol, total=t_red + t_fac + t_sol, residual=float(res),
                      n_r=int(Kr.shape[0]), nnz=int(Kr.nnz))


def substructured(model, precond="nn", coarse="floating", workers=0, tol=1e-12, log=print, weights="stiffness", maxiter=3000, n_primal=24):
    """The same system by the primal Schur complement method over the modules."""
    sysm, mesh = model["sysm"], model["mesh"]
    ground = 1e-10 if weights == "owner" else 1.0                     # owner weights: the foreign dofs get no load, a token ground suffices
    t = time.perf_counter()
    pieces, T, g, keep, Xd, Ed, own, f, n = split_system(model)
    t_split = time.perf_counter() - t
    dec = decompose(pieces, T, g, keep, Xd, Ed, own, ground)
    dec.times["decompose"] += t_split
    S = SchurSolver(dec, precond, coarse, workers, tol, maxiter, weights=weights, n_primal=n_primal)
    try:
        u, it, hist, tt = S.solve(f)
        t = time.perf_counter()
        R = reactions(sysm, dec.K_s, dec.dofs, u, f, n)
        u = u[:n]
        t_R = time.perf_counter() - t
        per = S.pool.call("times")
    finally:
        S.close()
    times = dict(decompose=dec.times["decompose"], start_workers=S.times["start_workers"], factor=S.times["factor"], coarse=S.times["coarse"],
                 **tt, reactions=t_R)
    times["total"] = sum(v for k, v in times.items() if k != "start_workers")
    subs = []
    for s in S.sids:
        p = next(q for q in dec.payloads if q["sid"] == s)
        subs.append(dict(sid=int(s), n_I=int(len(p["I"])), n_B=int(len(p["B"])), kernel=int(S.info[s]["kernel"]),
                         **{k: float(v) for k, v in per[s].items()}))
    return u, R, dict(times=times, iterations=int(it), history=[float(h) for h in hist], n_gamma=int(len(dec.gamma)),
                      n_sub=len(S.sids), floating=S.n_floating, partial=S.n_partial, n_coarse=int(S.Z.shape[1]), subdomains=subs,
                      precond=precond, coarse=coarse, workers=int(workers), weights=weights, converged=bool(hist[-1] <= tol),
                      n_primal_nodes=S.n_primal, n_primal_dofs=int(len(getattr(S, "pi_G", []))))


VARIANTS = [dict(precond="jacobi"), dict(precond="nn", weights="owner", maxiter=1000), dict(precond="bddc", weights="owner", n_primal=96)]


def compare(model, variants=None, tol=1e-12, log=print):
    """Monolithic, then the substructured variants (dicts of precond, coarse, weights, workers, maxiter), back to back in one
    process; relative errors in u and R against the monolithic solve."""
    variants = VARIANTS if variants is None else variants
    u0, R0, mono = monolithic(model, log)
    log(f"  monolithic: K_r {mono['n_r']} dofs, nnz {mono['nnz']}: T^T K T {hms(mono['reduce'])}, factor {hms(mono['factor'])}, "
        f"solve {hms(mono['solve'])}, total {hms(mono['total'])}")
    rows = []
    for v in variants:
        v = dict(dict(precond="nn", coarse="floating", workers=0, weights="stiffness", maxiter=3000, n_primal=24), **v)
        u, R, info = substructured(model, v["precond"], v["coarse"], v["workers"], tol, log, v["weights"], v["maxiter"], v["n_primal"])
        info["n_primal_arg"] = v["n_primal"]
        eu = float(np.linalg.norm(u - u0) / np.linalg.norm(u0))
        eR = float(np.linalg.norm(R - R0) / max(np.linalg.norm(R0), 1e-300))
        tt = info["times"]
        log(f"  {v['precond']:6s} {v['weights']:9s} coarse {v['coarse']:8s} workers {v['workers']}: Gamma {info['n_gamma']} dofs, {info['n_sub']} subdomains "
            f"({info['floating']} floating, {info['partial']} partly), coarse {info['n_coarse'] or info['n_primal_dofs']}, {info['iterations']} PCG iterations"
            f"{'' if info['converged'] else ' (NOT converged, residual %.1e)' % info['history'][-1]}; "
            f"factor {hms(tt['factor'])}, coarse {hms(tt['coarse'])}, interface {hms(tt['interface'])}, recovery {hms(tt['recovery'])}, "
            f"total {hms(tt['total'])}; |du|/|u| {eu:.1e}, |dR|/|R| {eR:.1e}", flush=True)
        rows.append(dict(info, err_u=eu, err_R=eR, history=info["history"][::max(1, len(info["history"]) // 200)]))
    return dict(monolithic=mono, variants=rows, n_dofs=int(len(u0)))


def table(name, res):
    """The comparison of one case as markdown (times as 0h00m00.00s): the phases of every method, then the split per module of
    the first BDDC variant in this process (the work a GPU per module would take)."""
    m = res["monolithic"]
    out = [f"### {name}: {res['n_dofs']} dofs, K_r {m['n_r']} (nnz {m['nnz']})",
           "| method | Gamma | coarse | PCG it. | factor | interface | recovery | total | err u | err R |",
           "|---|---|---|---|---|---|---|---|---|---|",
           f"| monolithic CHOLMOD | - | - | - | {hms(m['factor'])} | {hms(m['triangular'])} (solve) | - | {hms(m['total'])} | - | - |"]
    for v in res["variants"]:
        t = v["times"]
        nc = v["n_coarse"] or v["n_primal_dofs"]
        it = f"{v['iterations']}" + ("" if v["converged"] else " (not conv.)")
        out.append(f"| {v['precond']} {v['weights']}{' %g primal/module' % v['n_primal_arg'] if v['precond'] == 'bddc' else ''}, "
                   f"{'%d processes' % v['workers'] if v['workers'] else 'serial'} | {v['n_gamma']} | {nc} | {it} | {hms(t['factor'] + t['coarse'])} | "
                   f"{hms(t['interface'])} | {hms(t['recovery'])} | {hms(t['total'])} | {v['err_u']:.1e} | {v['err_R']:.1e} |")
    v = next((q for q in res["variants"] if q["precond"] == "bddc" and not q["workers"]), None)
    if v:
        out += ["", f"per module ({v['precond']}, serial): n_I, n_B, kernel, factor (Dirichlet + Neumann/coarse basis), S applications, local preconditioner",
                "| module | n_I | n_B | rigid modes | factor | S apply | precond |", "|---|---|---|---|---|---|---|"]
        for q in v["subdomains"]:
            out.append(f"| {q['sid']} | {q['n_I']} | {q['n_B']} | {q['kernel']} | {hms(q['factor_dirichlet'] + q['factor_neumann'])} | "
                       f"{hms(q['schur'])} | {hms(q['neumann'])} |")
    return "\n".join(out)


def main(argv=None):
    import argparse
    from .presets import wb10_assembly
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cases", default="unit,wb10_tie,wb10_springs")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--maxiter_nn", type=int, default=1000)
    ap.add_argument("--n_primal", type=float, default=96, help="BDDC primal nodes per subdomain (< 1: fraction of its interface nodes)")
    ap.add_argument("--mesh", type=float, default=None)
    ap.add_argument("--k_t", type=float, default=0.0, help="tangential stiffness of the interface springs [N/mm3] (0: frictionless)")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    ROOT = HERE.parent
    variants = [dict(precond="jacobi"), dict(precond="nn", weights="owner", maxiter=a.maxiter_nn),
                dict(precond="bddc", weights="owner", n_primal=a.n_primal, maxiter=a.maxiter_nn)]
    if a.workers:
        variants.append(dict(precond="bddc", weights="owner", n_primal=a.n_primal, maxiter=a.maxiter_nn, workers=a.workers))
    for name in a.cases.split(","):
        if name == "unit":
            model = linear_model(ROOT / "cases" / "TMSE_1x1_plan_load.json", "tie", mesh_size=a.mesh)
        elif name == "wb10_tie":
            model = linear_model(wb10_assembly(law="linear", F_p=0.0), "tie", mesh_size=a.mesh)
        elif name == "wb10_springs":
            model = linear_model(wb10_assembly(law="linear", F_p=0.0), "springs", k_t=a.k_t, mesh_size=a.mesh)
        else:
            raise ValueError(name)
        res = compare(model, variants)
        res.update(case=name, mesh=model["times"], nodes=int(len(model["mesh"].nodes)), n_springs=model["n_springs"])
        (OUT / f"{name}.json").write_text(json.dumps(res, indent=1))
        (OUT / f"{name}_table.txt").write_text(table(name, res) + "\n")
        print(table(name, res), flush=True)


if __name__ == "__main__":
    main()
