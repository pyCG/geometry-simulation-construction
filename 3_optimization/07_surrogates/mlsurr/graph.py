"""The graph of one design for the graph network (L2, ICCES 2027): the TET10 mesh with the rovings as nodes of their own.

Nodes
    mesh    every node of the TET10 mesh (corners and mid-edge nodes)
    roving  every roving piece of the solver (Reinforcement, piece length 10 mm), at its midpoint
Edges (both directions, edge type one-hot)
    mesh    along the element edges, corner - mid-edge node (12 per element; fesolver.elements.MID order); with mid_edges=True
            also between the mid-edge nodes of an element whose edges share a corner (12 per element, 3.4x the edges)
    chain   between consecutive pieces of one roving (shared end point): the axial load path of the textile
    embed   roving piece <-> the nodes of its host element (point location of the midpoint): the bond, as the solver ties the
            piece to the element through the shape functions; embed=10 all ten nodes, embed=4 the corners (the default: on the
            CPU smoke run the ten-node embedding alone held 45 % of the edges)
Node features: position / L_ref, zeta / h (height over the textile), skin, support, load, corner, roving, warp, and the design
vector theta (scaled) on every node. Edge features: relative position (receiver - sender) / L_ref, its length, type.
Targets: on the skin nodes u, w_cr, eta_c of the final step (last step in equilibrium); on the roving nodes eps and broken.
Interior nodes carry no target (the solver keeps fields on the skin only).

A record without its TET10 mesh (fe_data mesh_ok False) gets the skin graph instead: the skin triangle edges and embedding edges
to the six nearest skin nodes.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .fe_data import final_step

MID = [(0, 1), (1, 2), (0, 2), (0, 3), (2, 3), (1, 3)]                # fesolver.elements.MID: node 4 + k lies on edge MID[k]
L_REF = 500.0                                                          # mm, scale of the positions
NODE_FEATURES = ("x", "y", "z", "zeta", "skin", "support", "load", "corner", "roving", "warp")
EDGE_TYPES = ("mesh", "chain", "embed")
NODE_TARGETS = ("u_x", "u_y", "u_z", "w_cr", "eta_c")
ROVING_TARGETS = ("eps", "broken")


def tet10_edges(tets: np.ndarray, mid_edges: bool = False) -> np.ndarray:
    """Undirected edges (E, 2) of TET10 elements: corner - mid, and with mid_edges mid - mid of edges sharing a corner."""
    pairs = []
    for k, (a, b) in enumerate(MID):
        pairs += [(a, 4 + k), (b, 4 + k)]
    for i in range(6 if mid_edges else 0):
        for j in range(i + 1, 6):
            if set(MID[i]) & set(MID[j]):
                pairs.append((4 + i, 4 + j))
    loc = np.array(pairs)
    e = tets[:, loc].reshape(-1, 2)
    return np.unique(np.sort(e, axis=1), axis=0)


def chain_edges(p0: np.ndarray, p1: np.ndarray, decimals: int = 3) -> np.ndarray:
    """Consecutive pieces of a roving: the end of one is the start of the next."""
    key = lambda P: [tuple(r) for r in np.round(P, decimals)]           # noqa: E731
    start = {}
    for i, k in enumerate(key(p0)):
        start.setdefault(k, []).append(i)
    e = [(i, j) for i, k in enumerate(key(p1)) for j in start.get(k, []) if j != i]
    return np.array(e, int).reshape(-1, 2)


@dataclass
class DesignGraph:
    x: np.ndarray          # (N + R, F) node features (without theta)
    edges: np.ndarray      # (2, E) sender, receiver
    edge_attr: np.ndarray  # (E, 3 + 1 + 3)
    n_mesh: int
    skin: np.ndarray       # (S,) mesh node index of the skin nodes (rows of y_node)
    y_node: np.ndarray     # (S, 5) final step on the skin nodes
    y_rov: np.ndarray      # (R, 2)
    theta: np.ndarray
    meta: dict


def build_graph(arrays: dict, meta: dict, step: int | None = None, mid_edges: bool = False, embed: int = 4) -> DesignGraph:
    s = final_step(arrays) if step is None else step
    X = arrays["X"].astype(float); N = len(X)
    h = float(meta["parameters"]["h"])
    mid = 0.5 * (arrays["p0"] + arrays["p1"]).astype(float); R = len(mid)
    skin = arrays["skin"].astype(int)
    is_skin = np.zeros(N, bool); is_skin[skin] = True
    corner = np.zeros(N, bool)
    if meta["mesh_ok"]:
        tets = arrays["tets"].astype(int)
        corner[np.unique(tets[:, :4])] = True
        e_mesh = tet10_edges(tets, mid_edges)
        emb = np.stack([np.repeat(np.arange(R), embed), tets[arrays["host"]][:, :embed].reshape(-1)], 1)
    else:
        t = arrays["skin_tris"].astype(int)
        e_mesh = np.unique(np.sort(np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1), axis=0)
        from scipy.spatial import cKDTree
        _, nn = cKDTree(X).query(mid, k=6)
        emb = np.stack([np.repeat(np.arange(R), 6), nn.reshape(-1)], 1)
    e_chain = chain_edges(arrays["p0"].astype(float), arrays["p1"].astype(float)) + N
    e_emb = np.stack([emb[:, 0] + N, emb[:, 1]], 1)
    und = [(e_mesh, 0), (e_chain, 1), (e_emb, 2)]
    snd, rcv, typ = [], [], []
    for e, t in und:
        snd += [e[:, 0], e[:, 1]]; rcv += [e[:, 1], e[:, 0]]; typ += [np.full(2 * len(e), t)]
    snd, rcv, typ = np.concatenate(snd), np.concatenate(rcv), np.concatenate(typ)
    pos = np.vstack([X, mid]) / L_REF
    d = pos[rcv] - pos[snd]
    ea = np.hstack([d, np.linalg.norm(d, axis=1, keepdims=True), np.eye(3)[typ]])
    xf = np.zeros((N + R, len(NODE_FEATURES)))
    xf[:, 0:3] = pos
    xf[:N, 3] = arrays["zeta"] / h; xf[N:, 3] = arrays["zeta_rov"] / h
    xf[:N, 4] = is_skin; xf[:N, 5] = arrays["support"]; xf[:N, 6] = arrays["load"]; xf[:N, 7] = corner
    xf[N:, 8] = 1.0; xf[N:, 9] = arrays["warp"]
    y_node = np.hstack([arrays["u"][s], arrays["w_cr"][s][:, None], arrays["eta_c"][s][:, None]])
    y_rov = np.stack([arrays["eps"][s], arrays["broken"][s].astype(float)], 1)
    return DesignGraph(x=xf.astype(np.float32), edges=np.stack([snd, rcv]).astype(np.int64), edge_attr=ea.astype(np.float32), n_mesh=N,
                       skin=skin, y_node=y_node.astype(np.float32), y_rov=y_rov.astype(np.float32), theta=arrays["theta"].astype(np.float32),
                       meta=dict(uid=meta["uid"], step=int(s), nodes=N, rovings=R, edges_mesh=int(len(e_mesh)), edges_chain=int(len(e_chain)),
                                 edges_embed=int(len(e_emb)), mesh_ok=bool(meta["mesh_ok"]), mid_edges=mid_edges, embed=embed))
