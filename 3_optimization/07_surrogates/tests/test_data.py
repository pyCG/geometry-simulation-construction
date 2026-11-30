"""The dataset builder, the flat-folded map and the transfer to the textile grid."""
import numpy as np

from mlsurr import fe_data as fd
from mlsurr import grid as gr
from mlsurr.graph import MID, build_graph


def test_record_shapes(record):
    a, m = record
    n_st, S = a["u"].shape[:2]
    assert a["u"].shape == (n_st, S, 3) and a["w_cr"].shape == (n_st, S) and a["eta_c"].shape == (n_st, S)
    assert len(a["w"]) == len(a["F"]) == len(a["resid"]) == n_st
    R = len(a["p0"])
    assert a["eps"].shape == (n_st, R) and a["broken"].shape == (n_st, R) and a["xi_rov"].shape == (R, 2)
    assert a["X"].shape == (m["nodes"], 3) and a["xi"].shape == (m["nodes"], 2)
    assert m["mesh_ok"] and a["tets"].shape[1] == 10 and len(a["skin"]) == S
    assert a["theta"].shape == (len(fd.THETA),)
    assert a["support"].any() and a["load"].any()


def test_regenerated_mesh_is_the_run_mesh(record):
    a, m = record
    assert m["mesh_match_mm"] < 1e-9                                  # WB2.0: gmsh gives the stored skin node for node
    X, T = a["X"], a["tets"].astype(int)
    for k, (i, j) in enumerate(MID):                                   # mid-edge node order of fesolver.elements
        assert np.abs(X[T[:, 4 + k]] - 0.5 * (X[T[:, i]] + X[T[:, j]])).max() < 1e-3
    assert m["host_bary_min"] > -1e-4                                  # every roving midpoint inside its host element


def test_unfold_round_trip(record):
    a, m = record
    tm = m["textile_map"]
    assert tm.fit_residual < 1e-9                                      # every face moves rigidly
    X = a["X"].astype(float)
    xi, zeta, face = tm.to_flat(X)
    P, _ = tm.to_folded(xi, zeta)
    err = np.linalg.norm(P - X, axis=1)
    assert np.mean(err < 1e-4) > 0.9995                                # all but the nodes at the four slit corners (WB2.0: 4 of 18782)
    h = m["parameters"]["h"]
    assert np.abs(zeta).max() <= 0.5 * h + 1e-3                        # vertical thickening about the textile layer (X in float32)
    assert np.abs(a["zeta_rov"]).max() < 1e-6                          # rovings lie in the textile layer
    s = m["l_x"]                                                        # rovings at (i + 1/2) s in the flat sheet: the cell centres
    warp = a["warp"] == 1
    off = np.abs((a["xi_rov"][warp, 0] / s - 0.5) - np.round(a["xi_rov"][warp, 0] / s - 0.5))
    assert np.median(off) < 0.02


def test_grid_round_trip_on_a_known_field(record, grid):
    """A field linear in the folded coordinates, given on the skin nodes, moved to the grid, equals the field at the folded
    image phi(x_ij) +- h/2 e_z of every cell centre fully on the sheet."""
    a, m = record
    X = a["X"].astype(float)[a["skin"]]
    f = (0.01 * X[:, 0] - 0.02 * X[:, 1] + 0.03 * X[:, 2]).astype(np.float32)
    b = dict(a, u=np.stack([f, f, f], 1)[None], w_cr=f[None], eta_c=f[None], eps=a["eps"][:1], broken=a["broken"][:1])
    g = gr.build_design_grid(b, m, grid)
    C = grid.centers().reshape(-1, 2)
    full = g.inputs[0] == 1.0
    assert full.sum() > 1000
    h = m["parameters"]["h"]
    for ch, z in ((3, 0.5 * h), (4, -0.5 * h)):
        P, _ = m["textile_map"].to_folded(C, z)
        exact = (0.01 * P[:, 0] - 0.02 * P[:, 1] + 0.03 * P[:, 2]).reshape(grid.shape)
        assert np.abs(g.fields[0, ch] - exact)[full].max() < 1e-4


def test_grid_shapes_and_mirror(records, grid):
    a, m = records[0]
    g = gr.load_design_grid(a, m, grid, log=lambda *x: None)
    H, W = grid.shape
    assert H % 8 == 0 and W % 8 == 0
    assert g.inputs.shape == (len(gr.IN_CHANNELS), H, W)
    assert g.fields.shape == (a["u"].shape[0], len(gr.OUT_CHANNELS), H, W)
    mx = gr.mirror(g.inputs, "x", gr.IN_SIGN["x"])                     # a perfect design: its input image is mirror-invariant
    on = (g.inputs[0] == 1) & (mx[0] == 1)
    assert np.abs(mx[:7] - g.inputs[:7])[:, on].max() < 1e-3


def test_curve_grid(records):
    wg = fd.curve_grid(records)
    for a, _ in records:
        F, v = fd.curve_on_grid(a, wg)
        assert F.shape == v.shape == wg.shape and v[0] and F[v].min() > 0


def test_graph_shapes(record):
    a, m = record
    q = build_graph(a, m)
    N, R = m["nodes"], m["rovings"]
    assert q.x.shape[0] == N + R and q.edges.shape[0] == 2 and q.edges.shape[1] == q.edge_attr.shape[0]
    assert q.edges.max() < N + R and q.y_node.shape == (len(a["skin"]), 5) and q.y_rov.shape == (R, 2)
    emb = q.edge_attr[:, 6] == 1
    assert emb.sum() == 2 * 4 * R                                       # every piece tied to the four corners of its host
    q10 = build_graph(a, m, mid_edges=True, embed=10)
    assert (q10.edge_attr[:, 6] == 1).sum() == 2 * 10 * R and q10.edges.shape[1] > q.edges.shape[1]
    assert (q.edge_attr[:, 5] == 1).sum() > 0                           # chain edges along the rovings
