"""The matrix-free Hex27 operator and its p-multigrid PCG (fesolver/hex27_mf.py) against the assembled stiffness (hex27.stiffness)
and a direct sparse solve (CHOLMOD)."""
import json
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from fesolver import hex27
from fesolver import hex27_mf as mf

ROOT = Path(__file__).resolve().parents[1]
G = 9.81                                                         # m/s^2: kg/mm^3 x m/s^2 x mm^3 = N (fesolver/run.py)


def _rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _block():
    """A 2 x 2 x 2 Hex27 block with every node moved randomly (curved, non-affine elements), E per element."""
    rng = np.random.default_rng(3)
    nodes, hexes = hex27.box_mesh(30.0, 20.0, 15.0, 2, 2, 2)
    nodes = nodes + 0.6 * rng.uniform(-1, 1, nodes.shape)
    E = rng.uniform(2.0e4, 4.0e4, len(hexes))
    return nodes, hexes, E, rng


@pytest.mark.parametrize("backend", ["numpy", "warp"])
def test_block_equals_assembled(backend):
    nodes, hexes, E, rng = _block()
    nu = np.where(np.arange(len(hexes)) % 2 == 0, 0.2, 0.3)       # nu per element too
    K = (hex27.stiffness(nodes, hexes[nu == 0.2], E[nu == 0.2], 0.2, chunk=1000) +
         hex27.stiffness(nodes, hexes[nu == 0.3], E[nu == 0.3], 0.3, chunk=1000))
    op = mf.Hex27Operator(nodes, hexes, E, nu, backend=backend, xp=np)
    x = rng.standard_normal(K.shape[0])
    assert _rel(op.apply_K(x), K @ x) < 1e-12
    assert _rel(op.diagonal_K(), K.diagonal()) < 1e-12
    fixed = mf.clamp_below(nodes, 2.0)
    op.fixed[:] = fixed
    op.free_f[:] = (~fixed).astype(float)
    if backend == "warp":
        op.free_x = op.free_f
    Mf = sp.diags((~fixed).astype(float))
    A = Mf @ K @ Mf + sp.diags(fixed.astype(float))
    assert _rel(op.apply(x), A @ x) < 1e-12


def test_coarse_is_galerkin():
    """The coarse matrix of coarse="galerkin" is P^T A P of the assembled, constrained fine matrix."""
    nodes, hexes, E, _ = _block()
    fixed = mf.clamp_below(nodes, 2.0)
    op = mf.Hex27Operator(nodes, hexes, E, 0.2, fixed=fixed)
    K = hex27.stiffness(nodes, hexes, E, 0.2)
    Mf = sp.diags((~fixed).astype(float))
    A = Mf @ K @ Mf + sp.diags(fixed.astype(float))
    C = mf.CoarseQ1(op)
    PAP = (C.P.T @ A @ C.P).toarray()
    assert np.abs(PAP - C.Ac.toarray()).max() < 1e-12 * np.abs(PAP).max()
    # on an undistorted box (nodes at the trilinear positions), P maps the corner coordinates to every node's coordinates
    nodes0, hexes0 = hex27.box_mesh(30.0, 20.0, 15.0, 2, 2, 2)
    C0 = mf.CoarseQ1(mf.Hex27Operator(nodes0, hexes0, 3.0e4, 0.2), coarse_solver=lambda A: None)   # unsupported: no factor
    corners = np.unique(hexes0[:, :8])
    assert np.abs(C0.P @ nodes0[corners].ravel() - nodes0.ravel()).max() < 1e-12


# ------------------------------------------------------------------ the tailored WB2.0 module (2560 Hex27, 78 243 dofs)
@pytest.fixture(scope="module")
def wb20():
    from fesolver.mesh_study import case_solids
    from fesolver.run import mesh_case
    case = json.loads((ROOT / "cases" / "predefined" / "wb20_module_tailored.json").read_text())
    _, solids = case_solids(case)
    m = mesh_case(case, solids, float(case["mesh_size"]))
    assert m.element == "HEX27" and m.n_gauss == 3
    mat = case["material"]
    K = hex27.stiffness(m.nodes, m.hexes, mat["E_c"], mat["nu_c"])
    return m.nodes, m.hexes, mat, K


@pytest.mark.parametrize("backend", ["numpy", "warp"])
def test_wb20_operator_equals_assembled(wb20, backend):
    nodes, hexes, mat, K = wb20
    assert K.shape[0] == 78243
    op = mf.Hex27Operator(nodes, hexes, mat["E_c"], mat["nu_c"], backend=backend, xp=np)
    x = np.random.default_rng(0).standard_normal(op.n)
    assert _rel(op.apply_K(x), K @ x) < 1e-12
    assert _rel(op.diagonal_K(), K.diagonal()) < 1e-12


def test_wb20_pmg_pcg_equals_direct(wb20):
    """Clamped at all nodes below z_min + 1 mm, self weight: p-MG PCG reaches 1e-8 and equals CHOLMOD to 1e-6."""
    import sksparse.cholmod as ch
    nodes, hexes, mat, K = wb20
    fixed = mf.clamp_below(nodes, 1.0)
    op = mf.Hex27Operator(nodes, hexes, mat["E_c"], mat["nu_c"], fixed=fixed)
    b = hex27.body_force(nodes, hexes, [0.0, 0.0, -mat["rho_c"] * G])
    b[fixed] = 0.0
    pm = mf.PMultigrid(op, degree=3)
    u8, info8 = mf.pcg(op.apply, b, pm, rtol=1e-8, maxiter=500)
    assert info8["converged"] and info8["true_relres"] < 2e-8, info8["iterations"]
    free = ~fixed
    Kf = sp.csc_matrix(K[free][:, free])
    ud = np.zeros(op.n)
    ud[free] = np.asarray(ch.cho_factor(Kf, supernodal_mode="supernodal", order="metis").solve(b[free])).ravel()
    print(f"p-MG PCG: {info8['iterations']} iterations to 1e-8, true relres {info8['true_relres']:.2e}, "
          f"|u - u_direct| / |u_direct| = {_rel(u8, ud):.2e}")
    assert _rel(u8, ud) < 1e-6
    assert np.abs(u8[fixed]).max() == 0.0
