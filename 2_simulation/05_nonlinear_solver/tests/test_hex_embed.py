"""The rovings in the swept Hex20 mesh, compiled (fesolver/hex_embed.py, 21 Nov 2026): the host search against the NumPy one of
before, the pieces cut at the faces of the mesh (both ends in one element, so the matrix keeps the pattern of the elements)."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fesolver import hex_embed as he, nlrun, nonlinear as nl, swept_mesh as sm   # noqa: E402
from fesolver.geometry import assembly_solids, build_module, resolve_instructions  # noqa: E402

CASE = ROOT / "simulations" / "WB1.0_module_Hex20R_Cem2_shared_nl_case.json"


@pytest.fixture(scope="module")
def setup():
    if not CASE.exists():
        pytest.skip("the stored WB1.0 Hex20R case is not there")
    c = json.loads(CASE.read_text())
    solids = assembly_solids(build_module(c["parameters"]), c["kind"], resolve_instructions(c["assembly"]), web=c.get("web"))
    m = sm.mesh_assembly_swept(solids, 30.0, 2)
    bars = nlrun.roving_bars(solids, c["analysis"])
    return m, bars


def test_hosts_as_before(setup, monkeypatch):
    m, bars = setup
    P = np.array([np.asarray(p0) + t * (np.asarray(p1) - np.asarray(p0)) for p0, p1, _, _ in bars[:200] for t in (0.0, 0.37, 1.0)])
    D1, W1, i1 = nl.hex_hosts(m.nodes, m.hexes, P)
    monkeypatch.setattr(he, "FAST", False)
    D0, W0, i0 = nl.hex_hosts(m.nodes, m.hexes, P)
    same = (D1 == D0).all(axis=1)
    assert same.mean() > 0.995 and i1["inside"] == i0["inside"]
    assert np.abs(W1 - W0)[same].max() < 1e-9
    # where the host differs (a point on a face shared by two elements) both ties put it at the same place
    X = m.nodes
    img = lambda D, W: np.einsum("pa,pai->pi", W, X[D // 3])          # noqa: E731
    assert np.abs(img(D1, W1) - img(D0, W0)).max() < 1e-6


def test_host_pieces(setup):
    m, bars = setup
    t, L, A, S, D, info = he.host_pieces(m.nodes, m.hexes, bars, 10.0)
    assert D.shape[1] == 20                                             # both ends of every piece in one element: one row of its nodes
    assert L.max() <= 10.0 + 1e-9 and L.min() >= 0.05 * 10.0 - 1e-9
    total = sum(float(np.linalg.norm(np.asarray(p1) - np.asarray(p0))) for p0, p1, _, _ in bars)
    assert abs(L.sum() + info["length_left_out"] - total) < 1e-6 * total
    assert info["length_left_out_share"] < 0.005
    assert np.allclose(S.sum(1), 0.0)                                   # N(xi_1) - N(xi_0): a rigid motion strains no piece
    assert len(info["mid"]) == len(L)


def test_pattern_is_that_of_the_elements(setup):
    """With host pieces the rovings add no entry to the matrix: every node pair they tie is a pair of one element."""
    m, bars = setup
    _, _, _, _, D, _ = he.host_pieces(m.nodes, m.hexes, bars, 10.0)
    nn = m.nodes.shape[0]
    pairs = lambda conn: np.unique((conn[:, :, None] * nn + conn[:, None, :]).ravel())   # noqa: E731
    el = pairs(np.asarray(m.hexes, np.int64))
    r1 = pairs((D // 3).astype(np.int64))
    assert np.isin(r1, el).all()


def test_pieces_switch(setup):
    m, bars = setup
    r = nl.Reinforcement(m.nodes, m.hexes, bars[:20], E_r=1e5, f_y=1e3, eps_y=1e-2, element="HEX20", pieces="host")
    assert r.n_pieces == len(r.piece_mid) and r.host_info["pieces_mode"] == "host"
    with pytest.raises(ValueError, match="pieces"):
        nl.Reinforcement(m.nodes, m.hexes, bars[:20], E_r=1e5, f_y=1e3, eps_y=1e-2, element="HEX20", pieces="sliced")
