"""The 3-D view of the WB1.0 runs: what outputs/wb10_module.view_mesh writes (the skin, its edges, the roving pieces and the
matrix of their end displacements) and what fesolver/wb10view.py hands to the page, on a small box with rovings."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from fesolver import nonlinear as nl
from fesolver.meshgen import box_mesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "outputs"))
import wb10_module as wb          # noqa: E402
from fesolver import wb10view as wv          # noqa: E402

LX, LY, LZ = 200.0, 40.0, 20.0
BARS = [((5.0, y, 5.0), (195.0, y, 5.0), 1.8, "warp") for y in (8.0, 20.0, 32.0)] + [((5.0, 6.0, 4.0), (195.0, 34.0, 16.0), 0.7, "weft")]


def _model():
    X, tets = box_mesh(LX, LY, LZ, 20.0)
    reinf = nl.Reinforcement(X, tets, BARS, E_r=110000.0, f_y=1500.0, eps_y=1500.0 / 110000.0, step=10.0)
    left = np.flatnonzero(np.abs(X[:, 0]) < 1e-9); right = np.flatnonzero(np.abs(X[:, 0] - LX) < 1e-9); top = np.flatnonzero((np.abs(X[:, 0] - 100.0) < 1e-9) & (X[:, 2] > LZ - 1e-9))
    D = dict(X=X, tets=tets, rollers=[(int(p), 0.3) for p in left[:3]] + [(int(p), -0.3) for p in right[:3]], fixed=[3 * int(left[0]), 3 * int(left[0]) + 1],
             load={int(p): -1.0 for p in top}, A=int(left[0]))
    return D, reinf


def test_view_mesh_skin_edges_and_pieces(tmp_path):
    D, reinf = _model(); X = D["X"]
    wb.view_mesh(D, reinf, tmp_path)
    Z = np.load(tmp_path / "mesh.npz"); M = wv._mesh(str(tmp_path / "mesh.npz"), 0.0)
    tri = X[Z["tris"]]; n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    assert np.isclose(0.5 * np.linalg.norm(n, axis=1).sum(), 2 * (LX * LY + LX * LZ + LY * LZ))               # the whole skin, once
    assert np.all(np.einsum("ij,ij->i", n, tri.mean(1) - np.array([LX, LY, LZ]) / 2) > 0)                     # turned outwards
    seg = lambda q: np.linalg.norm(X[q[:, 0]] - X[q[:, 1]], axis=1).sum()                                      # noqa: E731
    assert np.isclose(seg(Z["edges"]), 4 * (LX + LY + LZ))                                                      # the twelve edges of the box
    assert seg(Z["mesh_edges"]) > seg(Z["edges"])
    P = reinf.n_pieces; ends = Z["pieces"].reshape(P, 2, 3)
    assert np.allclose(np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1), reinf.L, atol=1e-3)                    # the two ends of every piece, on its bar
    assert np.allclose(np.cross(ends[:, 1] - ends[:, 0], reinf.t), 0.0, atol=1e-3)
    assert np.allclose(M["W"] @ np.ones(len(X)), 1.0, atol=1e-5)
    u = X @ np.array([[0.0, 0.01, 0.0], [-0.01, 0.0, 0.002], [0.0, -0.002, 0.0]]) + np.array([0.3, -0.2, 0.1])  # a small rotation and a translation
    pu = (M["W"] @ u).reshape(P, 2, 3)
    assert np.allclose(np.einsum("pi,pi->p", pu[:, 1] - pu[:, 0], reinf.t) / reinf.L, reinf.strain(u.ravel()), atol=1e-5)    # the strain the solver sees


def test_listing_curve_and_step(tmp_path, monkeypatch):
    D, reinf = _model(); X = D["X"]; N, P = len(X), reinf.n_pieces
    out, view = tmp_path / "out", tmp_path / "view"; out.mkdir()
    monkeypatch.setattr(wb, "OUT", out); monkeypatch.setattr(wb, "VIEW", view)
    monkeypatch.setattr(wv, "_references", lambda: dict(atena=dict(w=[0.0, 1.0], F=[0.0, 2.0]), tests={}))
    wb.view_mesh(D, reinf, view / "c2")
    rng = np.random.default_rng(0); res = dict(law="c2", name="Cementitious2", n_steps=3, substep=0, max_iter=40, tol=0.05, w_imposed=1.0, nodes=N, tets=len(D["tets"]),
                                               bands=[10.0, 15.0, 20.0], concrete=dict(E=30000.0, nu=0.2, f_t=3.0, f_c=40.0, G_F=0.1), material=dict(constants="the deck's"),
                                               rovings=dict(E_r=110000.0, f_ru=1500.0, pieces=P, segments=len(BARS)), w=[], F=[], iters=[], resid=[], broken=[], seconds=[],
                                               substeps=[], subfail=[], range={})
    states = []
    for s in (1, 2):                                                                                            # two of three steps saved: a stopped run
        u = (1e-3 * s * rng.standard_normal((N, 3))).astype(np.float32); fld = {k: rng.standard_normal(N).astype(np.float32) for k in wb.FIELDS}
        er = reinf.strain(u.ravel().astype(float)).astype(np.float32); br = np.zeros(P, bool); br[s] = True
        np.savez_compressed(view / "c2" / ("step_%03d.npz" % s), u=u, er=er, broken=br, **fld); states.append((u, fld, er, br))
        res["w"].append(0.5 * s); res["F"].append(1.0 * s); res["iters"].append(5); res["resid"].append(0.01 if s == 1 else 0.2); res["broken"].append(s); res["seconds"].append(float(s))
        res["substeps"].append(1); res["subfail"].append(0)
        for k, v in dict(fld, u_z=u[:, 2], u_abs=np.linalg.norm(u, axis=1)).items():
            res["range"].setdefault(k, []).append([float(v.min()), float(v.max())])
    (out / "c2.json").write_text(json.dumps(res))
    (out / "m7.json").write_text(json.dumps(res))                                                              # a run without its states is not listed
    L = wv.listing()
    assert [r["run"] for r in L] == ["c2"] and L[0]["steps"] == 2 and L[0]["state"] == "stopped" and L[0]["within"] == 1
    C = wv.curve("c2")
    assert C["ok"] == [True, False] and len(C["range"]["w_cr"]) == 2 and C["w"] == [0.5, 1.0]
    Dt = wv.detail("c2")
    assert Dt["n"] == N and Dt["pieces_n"] == P and len(Dt["nodes"]) == 3 * N and Dt["layout"][0] == "u" and Dt["layout"][-3:] == ["piece_u", "er", "broken"]
    assert {f["key"] for f in Dt["fields"]} == set(wb.FIELDS) | {"u_z", "u_abs"}
    a = np.frombuffer(wv.step("c2", 1), np.float32); u, fld, er, br = states[1]
    nf = len(wb.FIELDS); assert len(a) == (3 + nf) * N + 8 * P
    assert np.array_equal(a[:3 * N], u.ravel())
    for j, k in enumerate(wb.FIELDS):
        assert np.array_equal(a[(3 + j) * N:(4 + j) * N], fld[k])
    o = (3 + nf) * N
    assert np.allclose(a[o:o + 6 * P].reshape(P, 6), (wv._mesh(str(view / "c2" / "mesh.npz"), (view / "c2" / "mesh.npz").stat().st_mtime)["W"] @ u).reshape(P, 6), atol=1e-6)
    assert np.array_equal(a[o + 6 * P:o + 7 * P], er) and np.array_equal(a[o + 7 * P:], br.astype(np.float32))
    with pytest.raises(FileNotFoundError):
        wv.step("c2", 2)
    with pytest.raises(FileNotFoundError):
        wv.detail("../c2")
