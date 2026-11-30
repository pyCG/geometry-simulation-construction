"""Closed forms of the derivation: body force weights, face and edge loads, quadrature."""
import numpy as np

from fesolver import elements as el


def test_tet10_partition_of_unity_and_quadrature_weights():
    for xi in el.GP:
        assert abs(el.tet10_N(xi).sum() - 1) < 1e-14
        assert np.abs(el.tet10_dN(xi).sum(axis=0)).max() < 1e-14
    assert abs(sum(el.BODY_W) - 1) < 1e-14 and el.BODY_W[0] == -1 / 20 and el.BODY_W[4] == 1 / 5


def test_body_force_closed_form():
    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    mids = np.array([(nodes[a] + nodes[b]) / 2 for a, b in el.MID])
    X = np.vstack([nodes, mids])
    tets = np.arange(10)[None, :]
    f = el.body_force(X, tets, [0, 0, -1.0]).reshape(-1, 3)[:, 2]
    V = 1 / 6
    assert np.allclose(f[:4], V / 20) and np.allclose(f[4:], -V / 5)      # b_z = -1: corners get -w V, mids +w V reversed


def test_face_and_edge_loads_closed_form():
    tri = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    f = el.facet_traction(tri, np.arange(6)[None, :], [0, 0, 3.0]).reshape(-1, 3)[:, 2]
    assert np.allclose(f[:3], 0) and np.allclose(f[3:], 2.0 / 3 * 3.0)          # A = 2, mids A/3 p
    seg = np.array([[0, 0, 0], [6, 0, 0], [3, 0, 0]], float)
    g = el.edge_load(seg, np.arange(3)[None, :], [0, 0, -1.0]).reshape(-1, 3)[:, 2]
    assert np.allclose(g, [-1.0, -1.0, -4.0])                                     # L/6, L/6, 2L/3 for L = 6


def test_isotropic_matrix():
    D = el.D_iso(30000.0, 0.2)
    assert np.allclose(D, D.T) and np.linalg.eigvalsh(D).min() > 0
