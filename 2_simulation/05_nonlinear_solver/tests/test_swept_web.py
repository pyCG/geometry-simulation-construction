"""The web of the WB1.0 module on the swept Hex20 mesh, meshed conforming with its module (default since 20 Nov 2026) and,
behind webs="tied", the earlier own mesh with the node-to-surface tie."""
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fesolver import presets, swept_mesh as sm                      # noqa: E402
from fesolver.geometry import assembly_solids, build_module, resolve_instructions, touching_facets   # noqa: E402
from fesolver.hex20 import FACES, volumes                           # noqa: E402


@pytest.fixture(scope="module")
def solids():
    c = presets.wb10_module("c2")
    return assembly_solids(build_module(c["parameters"]), c["kind"], resolve_instructions(c["assembly"]), web=c.get("web"))


@pytest.fixture(scope="module")
def meshes(solids):
    return {w: sm.mesh_assembly_swept(solids, 30.0, 2, webs=w) for w in sm.WEB_MESH}


def test_web_host(solids):
    assert sm.web_hosts(solids) == {1: 0}


def test_volumes_exact(solids, meshes):
    for m in meshes.values():
        for s in solids:
            V = volumes(m.nodes, m.hexes[m.hex_module == s["index"]]).sum()
            assert abs(V / s["volume"] - 1) < 1e-6


def test_conforming_shares_the_footprint(solids, meshes):
    m = meshes["conforming"]
    web_nodes = np.unique(m.hexes[m.hex_module == 1])
    mod_nodes = np.unique(m.hexes[m.hex_module == 0])
    shared = np.intersect1d(web_nodes, mod_nodes)
    assert len(shared) > 100
    assert (m.node_module[shared] == 0).all()
    # no web node has a twin at its point: the footprint is one set of nodes (the module's own twins sit at the slit step
    # walls, where the step-wall tie joins them)
    used = np.union1d(web_nodes, mod_nodes)
    _, inv, cnt = np.unique(np.round(m.nodes[used], 6), axis=0, return_inverse=True, return_counts=True)
    twins = used[cnt[inv.ravel()] > 1]
    assert not np.isin(twins, web_nodes).any()
    # every face seen once over all hexes is a tagged boundary face, except the step-wall slave faces of the slits
    cnt = Counter(frozenset(h[F[:4]].tolist()) for h in m.hexes for F in FACES if len(set(h[F[:4]].tolist())) >= 3)
    tagged = {frozenset(q[:4].tolist()) for Q in m.facet_quads.values() for q in Q}
    single = {k for k, v in cnt.items() if v == 1}
    assert tagged <= single
    assert len(single - tagged) == sum(len(t["slave"]) for t in m.ties)


def test_conforming_needs_no_web_tie(solids, meshes):
    by_index = {s["index"]: s for s in solids}
    pairs = touching_facets(solids)
    for p in pairs:
        rows, info = sm.quad_tie_rows(meshes["conforming"], by_index, p)
        assert rows == {} and info["conforming"]
    assert sum(len(sm.quad_tie_rows(meshes["tied"], by_index, p)[0]) for p in pairs) > 0


def test_web_faces_tagged(solids, meshes):
    m = meshes["conforming"]
    web = solids[1]
    lo, up, wall = sm._classify(web)
    tagged = {f for (mm, f) in m.facet_quads if mm == 1}
    assert set(up) <= tagged and set(wall) <= tagged and not (set(lo) & tagged)       # the floor is inside


def test_quality_not_worse(meshes):
    assert meshes["conforming"].quality["sj_min"] >= meshes["tied"].quality["sj_min"] - 1e-9
    assert meshes["conforming"].quality["refused"] == 0


def test_bad_switch(solids):
    with pytest.raises(ValueError, match="webs"):
        sm.mesh_assembly_swept(solids, 30.0, 2, webs="glued")
