"""fesolver/gpu_newton.py (FE_DEVICE=gpu, stage 1) against fesolver/fe_struct.py on a small synthetic mesh: every device kernel gives
what the CPU code gives (the strains, the internal force, the blocks of B^T D B, the rank-one members, the reduced matrix P D, the
block product K x). Warp runs on the device of FE_WARP_DEVICE (the CPU on the Mac)."""
import numpy as np
import pytest

warp = pytest.importorskip("warp")

from fesolver import elements as el
from fesolver import fe_struct as fs
from fesolver import gpu_newton as gn


def small_problem(seed=0):
    """12 ten-node elements on 40 nodes, 4 points each, random B, volumes and symmetric point matrices; 5 rank-one members."""
    rng = np.random.default_rng(seed)
    nn, T, ngp = 40, 12, 4
    tets = np.array([rng.choice(nn, 10, replace=False) for _ in range(T)])
    n = 3 * nn
    B = [rng.standard_normal((T, 6, 30)) for _ in range(ngp)]
    V = rng.uniform(0.5, 1.5, T)
    W = np.full(ngp, 0.25)
    D = []
    for _ in range(ngp):
        A = rng.standard_normal((T, 6, 6))
        D.append(np.einsum("tij,tkj->tik", A, A) + 6 * np.eye(6))      # symmetric positive definite, like a secant
    r_nodes = np.array([rng.choice(nn, 4, replace=False) for _ in range(5)])
    r_v = rng.standard_normal((5, 4, 3))
    free = np.sort(rng.choice(n, n - 9, replace=False))
    op = fs.Structure(n, tets, rank1=[(r_nodes, r_v)], free=free)
    return dict(tets=tets, n=n, B=B, V=V, W=W, D=D, op=op, rng=rng)


def reference_Ke(p):
    Ke = np.zeros((len(p["tets"]), 30, 30))
    for g in range(len(p["B"])):
        Bg, w = p["B"][g], p["V"] * p["W"][g]
        Ke += w[:, None, None] * np.transpose(Bg, (0, 2, 1)) @ (p["D"][g] @ Bg)
    return Ke


def test_strains_force_and_blocks():
    p = small_problem()
    op = p["op"]
    path = gn.DevicePath(op, p["B"], p["V"], p["W"], p["tets"], np.zeros((op.nb, 3, 3)), [], None, log=lambda s: None)
    u = p["rng"].standard_normal(p["n"])
    eps = path.strains(u)
    dofs = el.element_dofs(p["tets"])
    eps_ref = np.concatenate([np.einsum("tij,tj->ti", Bg, u[dofs]) for Bg in p["B"]], axis=0)
    assert np.allclose(eps, eps_ref, rtol=1e-12, atol=1e-12)
    sigs = [p["rng"].standard_normal((len(p["tets"]), 6)) for _ in p["B"]]
    f, blocks = path.assemble(sigs, p["D"])
    f_ref = np.zeros(p["n"])
    for g, Bg in enumerate(p["B"]):
        w = p["V"] * p["W"][g]
        np.add.at(f_ref, dofs.ravel(), (w[:, None] * (np.transpose(Bg, (0, 2, 1)) @ sigs[g][:, :, None])[:, :, 0]).ravel())
    assert np.allclose(f, f_ref, rtol=1e-11, atol=1e-11)
    D_ref = op.blocks(reference_Ke(p))
    assert np.allclose(blocks.arr.numpy().reshape(-1, 3, 3), D_ref, rtol=1e-11, atol=1e-10)


def test_tangent_reduction_and_matvec():
    p = small_problem(1)
    op = p["op"]
    Dfix = 1e-3 * op.blocks(reference_Ke(p))
    path = gn.DevicePath(op, p["B"], p["V"], p["W"], p["tets"], Dfix, [], None, log=lambda s: None)
    _, blocks = path.assemble([np.zeros((len(p["tets"]), 6)) for _ in p["B"]], p["D"])
    k = p["rng"].uniform(1.0, 2.0, 5)
    D = path.tangent(blocks, [k])
    D_ref = op.blocks(reference_Ke(p), [k]) + Dfix
    assert np.allclose(D.arr.numpy().reshape(-1, 3, 3), D_ref, rtol=1e-11, atol=1e-10)
    op.analyse(D_ref, factor=False)                      # the natural order and P, as the cuDSS path does
    path2 = gn.DevicePath(op, p["B"], p["V"], p["W"], p["tets"], Dfix, [], None, log=lambda s: None)
    vals = path2.reduced(D).numpy()
    assert np.allclose(vals, op._reduced(D_ref).data, rtol=1e-11, atol=1e-10)
    x = p["rng"].standard_normal(p["n"])
    assert np.allclose(path2.matvec(D, x), op.matvec(D_ref, x), rtol=1e-11, atol=1e-10)
