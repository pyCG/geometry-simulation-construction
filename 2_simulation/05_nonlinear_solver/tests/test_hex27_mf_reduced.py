"""fesolver/hex27_mf_reduced.py: the matrix-free reduced operator A_r = T^T (K_c (+) K_x) T against the assembled one, its exact
diagonal and Galerkin coarse matrix, the reduced p-multigrid PCG against CHOLMOD; on a curved Hex27 block with clamped, tied and
extra (bolt-like) dofs, and on the cached WB1.0 module quarter system (outputs/gpu_mf/wb10q_system.npz) when it is there."""
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from fesolver import hex27
from fesolver import hex27_mf as mf
from fesolver import hex27_mf_reduced as mr

ROOT = Path(__file__).resolve().parents[1]


def _rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _system():
    """A 3 x 2 x 2 Hex27 block, nodes moved randomly; the bottom clamped, the dofs of four top nodes tied to the mean of two other
    nodes (as a node-to-surface tie), three extra dofs (a bolt node) on a spring to one top node, a rank-one member (a roving)."""
    rng = np.random.default_rng(5)
    nodes, hexes = hex27.box_mesh(30.0, 20.0, 15.0, 3, 2, 2)
    nodes = nodes + 0.5 * rng.uniform(-1, 1, nodes.shape)
    nN = len(nodes)
    n3 = 3 * nN
    n_all = n3 + 3
    z = nodes[:, 2]
    bottom = np.flatnonzero(z < z.min() + 1.0)
    top = np.flatnonzero(z > z.max() - 1.0)
    slaves = top[:4]
    masters = top[4:12].reshape(4, 2)
    fixed = np.zeros(n_all, bool)
    fixed[(3 * bottom[:, None] + np.arange(3)).ravel()] = True
    pres = 3 * top[-4] + 2                                       # a prescribed dof (the imposed displacement): no column of T
    fixed[pres] = True
    slave = np.zeros(n_all, bool)
    slave[(3 * slaves[:, None] + np.arange(3)).ravel()] = True
    keep = np.flatnonzero(~fixed & ~slave)
    col = -np.ones(n_all, np.int64)
    col[keep] = np.arange(len(keep))
    r, c, v = list(keep), list(col[keep]), [1.0] * len(keep)
    for s_, (a_, b_) in zip(slaves, masters):
        for k in range(3):
            for m_ in (a_, b_):
                r.append(3 * s_ + k)
                c.append(col[3 * m_ + k])
                v.append(0.5)
    T = sp.csr_matrix((v, (r, c)), shape=(n_all, len(keep)))
    # K_x: a spring of 1e4 N/mm between the extra node and top node top[-1] in all three directions, and a rank-one member
    j = top[-1]
    rows, cols, vals = [], [], []
    for k in range(3):
        a_, b_ = n3 + k, 3 * j + k
        rows += [a_, a_, b_, b_]
        cols += [a_, b_, a_, b_]
        vals += [1e4, -1e4, -1e4, 1e4]
    Kx = sp.csr_matrix((vals, (rows, cols)), shape=(n_all, n_all))
    gv = np.zeros(n_all)
    p, q = top[-2], top[-3]
    gv[3 * p] = 1.0
    gv[3 * q] = -1.0
    Kx = (Kx + 5e3 * sp.csr_matrix(np.outer(gv, gv))).tocsr()
    g = np.zeros(n_all)
    g[pres] = -0.1
    f0 = hex27.body_force(nodes, hexes, [0.0, 0.0, -2.4e-6 * 9.81])
    f0 = np.concatenate([f0, np.zeros(3)])
    E = rng.uniform(2.0e4, 3.0e4)
    s = dict(nodes=nodes, hexes=hexes, T=T, g=g, Kx=Kx, f0=f0, fext=np.zeros(n_all), E=E, nu=0.2, n3=n3, n_all=n_all, info={})
    return s


@pytest.mark.parametrize("backend", ["numpy", "warp"])
def test_reduced_product_equals_assembled(backend):
    s = _system()
    K, A = mr.assembled(s)
    op = mr.ReducedOperator(s, backend=backend, xp=np)
    x = np.random.default_rng(0).standard_normal(op.n)
    assert _rel(op.apply(x), A @ x) < 1e-12
    u = np.random.default_rng(1).standard_normal(s["n_all"])
    assert _rel(op.apply_full(u), K @ u) < 1e-12


def test_exact_diagonal_and_galerkin_coarse():
    s = _system()
    _, A = mr.assembled(s)
    op = mr.ReducedOperator(s, backend="numpy")
    d = mr.galerkin(op, op.T, diag_only=True, chunk=5)           # chunks smaller than the mesh: the sum over chunks
    assert _rel(d, A.diagonal()) < 1e-12
    P, keep = mr.coarse_prolongation(op)
    Ac = mr.galerkin(op, op.T @ P, chunk=5)
    assert _rel(Ac.toarray(), (P.T @ A @ P).toarray()) < 1e-12
    # R T = I through the home rows, and the Q1 field of a rigid translation is reproduced on the unknowns of the mesh
    h = mr.home_rows(op.T)
    assert np.array_equal((op.T[h] @ np.arange(op.n, dtype=float)), np.arange(op.n, dtype=float))
    nc = P.shape[1]
    assert nc < op.n and len(keep) == nc


def test_home_rows_refuse_a_column_without_one():
    T = sp.csr_matrix(np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 0.5]]))
    with pytest.raises(ValueError):
        mr.home_rows(T)


@pytest.mark.parametrize("backend", ["numpy", "warp"])
def test_reduced_pmg_pcg_equals_cholmod(backend):
    import sksparse.cholmod as ch
    s = _system()
    K, A = mr.assembled(s)
    b = mr.rhs(s, K=K)
    op = mr.ReducedOperator(s, backend=backend, xp=np)
    assert _rel(mr.rhs(s, Kmul=op.apply_full), b) < 1e-12
    pm = mr.ReducedPMultigrid(op, degree=3)
    u, info = mf.pcg(op.apply, b, pm, rtol=1e-10, maxiter=500)
    ud = np.asarray(ch.cho_factor(sp.csc_matrix(A), supernodal_mode="supernodal", order="metis").solve(b)).ravel()
    assert info["converged"] and info["true_relres"] < 1e-9
    assert _rel(u, ud) < 1e-8
    assert info["iterations"] < 60, info["iterations"]


def test_save_and_load(tmp_path):
    s = _system()
    s["info"] = {"name": "block"}
    mr.save(s, tmp_path / "s.npz")
    t = mr.load(tmp_path / "s.npz")
    assert (abs(t["T"] - s["T"]).sum() == 0) and (abs(t["Kx"] - s["Kx"]).sum() == 0)
    assert np.array_equal(t["hexes"], s["hexes"]) and t["info"] == {"name": "block"} and t["E"] == s["E"]


WB10Q = ROOT / "outputs" / "gpu_mf" / "wb10q_system.npz"


@pytest.mark.skipif(not WB10Q.exists(), reason="outputs/gpu_mf/wb10q_system.npz not made (bench_mf_wb10.py --case wb10q)")
def test_wb10_module_quarter_reduced():
    """The production system of the WB1.0 module quarter (tailored Hex27, l_e 38.1 mm, 19 000 unknowns): product to 1e-12 of the
    assembled A_r, p-MG PCG to 1e-8 and equal to CHOLMOD to 1e-6."""
    import sksparse.cholmod as ch
    s = mr.load(WB10Q)
    K, A = mr.assembled(s)
    b = mr.rhs(s, K=K)
    op = mr.ReducedOperator(s, backend="warp", xp=np)
    x = np.random.default_rng(0).standard_normal(op.n)
    assert _rel(op.apply(x), A @ x) < 1e-12
    pm = mr.ReducedPMultigrid(op, degree=3)
    u, info = mf.pcg(op.apply, b, pm, rtol=1e-8, maxiter=2000)
    ud = np.asarray(ch.cho_factor(sp.csc_matrix(A), supernodal_mode="supernodal", order="metis").solve(b)).ravel()
    assert info["converged"]
    assert _rel(u, ud) < 1e-6


def _cuda():
    try:
        import cupy
        from fesolver import warp_kernels as wk
        return cupy.cuda.runtime.getDeviceCount() > 0 and wk.device().is_cuda
    except Exception:
        return False


@pytest.mark.skipif(not _cuda(), reason="needs CUDA, CuPy and FE_WARP_DEVICE=cuda (the gate job tailored_job1_gate_claix.sh)")
@pytest.mark.parametrize("coarse", ["cholmod", "cudss"])
def test_reduced_pmg_on_the_device(coarse):
    """On the H100: the Warp kernel with CuPy vectors, T and K_x as CuPy CSR; the coarse solve by CHOLMOD (host round trip) or cuDSS
    with the coarse vector on the device (the hook wired 28 Nov 2026, first run on CUDA in the gate job)."""
    pytest.importorskip("nvmath")
    import cupy as cp
    import sksparse.cholmod as ch
    s = _system()
    K, A = mr.assembled(s)
    b = mr.rhs(s, K=K)
    op = mr.ReducedOperator(s, backend="warp")
    assert op.xp is cp
    x = np.random.default_rng(0).standard_normal(op.n)
    assert _rel(cp.asnumpy(op.apply(cp.asarray(x))), A @ x) < 1e-12
    pm = mr.ReducedPMultigrid(op, degree=3, coarse_solver=coarse)
    assert pm.device_coarse == (coarse == "cudss")
    u, info = mf.pcg(op.apply, cp.asarray(b), pm, rtol=1e-10, maxiter=500, xp=cp)
    ud = np.asarray(ch.cho_factor(sp.csc_matrix(A), supernodal_mode="supernodal", order="metis").solve(b)).ravel()
    assert info["converged"] and _rel(cp.asnumpy(u), ud) < 1e-8


@pytest.mark.skipif(not _cuda(), reason="needs CUDA, CuPy and FE_WARP_DEVICE=cuda")
def test_coarse_q1_cudss_hook_on_the_device():
    """hex27_mf.PMultigrid(coarse_solver="cudss") on the device: CoarseQ1.correct keeps the coarse vector on the GPU and equals the
    CHOLMOD coarse correction to round-off."""
    pytest.importorskip("nvmath")
    import cupy as cp
    nodes, hexes = hex27.box_mesh(30.0, 20.0, 15.0, 3, 2, 2)
    fixed = mf.clamp_below(nodes, 1.0)
    op = mf.Hex27Operator(nodes, hexes, 3.0e4, 0.2, fixed=fixed, backend="warp")
    assert op.xp is cp
    a = mf.CoarseQ1(op, coarse_solver="cholmod")
    c = mf.CoarseQ1(op, coarse_solver="cudss")
    assert hasattr(c.solver, "_solve_gpu")
    r = cp.asarray(np.where(fixed, 0.0, np.random.default_rng(1).standard_normal(op.n)))
    ya, yc = cp.asnumpy(a.correct(r)), cp.asnumpy(c.correct(r))
    assert _rel(yc, ya) < 1e-10
