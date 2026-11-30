"""The parametric mesh X(p) (fesolver/param_mesh.py) on WB2.0 tailored: the base design reproduced exactly, the same connectivity
for +-1 % of each parameter, node positions continuous in p, sensitivities that converge with the step and agree with the exact
derivatives of the solid's vertices (waterbomb/symmetric/derivatives.py).

a and gamma are changed along the flat rule (coupling "flat": c follows c_flat(a, gamma)); alone, a change of a, c or gamma
tilts the end walls, which the swept mesher cannot keep (the plan arrangement changes), and the test of c checks that this is
refused with a clear reason. 0h02m18s on the M1 (28 Nov 2026; one mesh_at 2.6-2.7 s)."""
import json
from pathlib import Path

import numpy as np
import pytest

from fesolver import param_mesh as pm

CASE = Path(__file__).resolve().parents[1] / "cases" / "predefined" / "wb20_module_tailored.json"
FREE = ("b", "e_x", "e_y", "h")                     # each alone keeps the topology
FLAT = ("a", "gamma")                               # with c on the flat rule


def _coupling(k):
    return "flat" if k in FLAT else "none"


@pytest.fixture(scope="module")
def case():
    return json.loads(CASE.read_text())


@pytest.fixture(scope="module")
def topo(case):
    return pm.topology(case)


def _at(topo, k, rel):
    p = topo["p0"].copy()
    p[pm.PARAMS.index(k)] *= 1 + rel
    return pm.coupled(topo, p, _coupling(k))


def test_base_design_reproduced_exactly(case, topo):
    m = pm.mesh_at(case, topo["p0"], topo)
    assert pm.same_topology(m, topo["mesh"]) and pm.same_topology(m, topo)
    assert np.array_equal(m.nodes, topo["mesh"].nodes)                  # bit for bit
    assert topo["element"] == "HEX27" and topo["hexes"].shape[1] == 27


def test_same_topology_sees_a_changed_element(topo):
    m = topo["mesh"]
    other = dict(n_nodes=len(m.nodes), hexes=np.asarray(m.hexes).copy())
    other["hexes"][0, [0, 1]] = other["hexes"][0, [1, 0]]
    assert pm.same_topology(m, topo) and not pm.same_topology(m, other)
    assert not pm.same_topology(m, dict(n_nodes=len(m.nodes) + 1, hexes=m.hexes))


@pytest.mark.parametrize("k", FREE + FLAT)
@pytest.mark.parametrize("sign", (1, -1))
def test_one_percent_keeps_the_connectivity(case, topo, k, sign):
    m = pm.mesh_at(case, _at(topo, k, sign * 0.01), topo)
    assert pm.same_topology(m, topo)
    assert np.array_equal(m.hexes, topo["hexes"]) and len(m.nodes) == topo["n_nodes"]
    assert not np.array_equal(m.nodes, topo["mesh"].nodes)               # the nodes did move
    assert m.quality["refused"] == 0


@pytest.mark.parametrize("k", ("c", "a", "gamma"))
def test_tilted_end_walls_are_refused_clearly(case, topo, k):
    p = topo["p0"].copy()
    p[pm.PARAMS.index(k)] *= 1.01                                       # alone: the end walls tilt
    with pytest.raises(pm.TopologyLost) as e:
        pm.mesh_at(case, p, topo)
    assert e.value.reason in ("arrangement", "mesher") and str(e.value)


@pytest.mark.parametrize("k", ("b", "a"))
def test_nodes_continuous_in_p(case, topo, k):
    """A small change of p gives a small change of X, in proportion: |X(p0 + 10 d) - X0| = 10 |X(p0 + d) - X0| to 1 %."""
    X0 = topo["mesh"].nodes
    d1 = np.abs(pm.mesh_at(case, _at(topo, k, 1e-4), topo).nodes - X0).max()
    d10 = np.abs(pm.mesh_at(case, _at(topo, k, 1e-3), topo).nodes - X0).max()
    dp = 1e-4 * topo["p0"][pm.PARAMS.index(k)]
    assert 0 < d1 < 5.0 * dp                                             # no jump: the nodes move like the parameter
    assert abs(d10 / d1 - 10.0) < 0.1


@pytest.mark.parametrize("k", ("b", "a"))
def test_sensitivities_converge_and_match_the_geometry(case, topo, k):
    S = pm.node_sensitivities(case, topo, rel=1e-5, params=(k,), coupling=_coupling(k))
    assert S["change"][0] < 1e-4                                         # halving the step changes dX/dp by < 0.01 %
    vn, vs = pm.vertex_nodes(topo)
    J = pm.exact_vertex_jacobian(topo, coupling=_coupling(k))[vs, :, pm.PARAMS.index(k)]
    assert np.abs(S["dX"][vn, :, 0] - J).max() < 1e-5 * max(1.0, np.abs(J).max())


# ─── the recorded counts as an argument of the mesher (user, 28 Nov 2026: "do all points") ───────────────────────────────

def _recorded(m):
    from fesolver.swept_mesh import plan_topology
    return {int(i): plan_topology(r) for i, r in m.parts.items() if "counts" in r and "host" not in r}


@pytest.mark.parametrize("name, element", [("wb20_module_tailored", None), ("wb10_assembly", "HEX20")])
def test_given_counts_reproduce_the_free_mesh(name, element):
    """run.mesh_case with the counts of the free mesh (counts=) gives the free mesh bit for bit, also for the five bodies of the
    WB1.0 assembly quarter at l_e 40; a count that breaks a cell's rule is refused with the reason "counts"."""
    from fesolver.mesh_study import case_solids
    from fesolver.run import mesh_case
    from fesolver.swept_mesh import PlanChanged
    c = json.loads((CASE.parent / f"{name}.json").read_text())
    if element:
        c["element"] = element
    _, solids = case_solids(c)
    m0 = mesh_case(c, solids, 40.0)
    rec = _recorded(m0)
    m1 = mesh_case(c, solids, 40.0, counts=rec)
    assert np.array_equal(m1.nodes, m0.nodes) and np.array_equal(m1.hexes, m0.hexes)
    assert np.array_equal(m1.hex_module, m0.hex_module)
    i = next(iter(rec))
    bad = dict(rec)
    bad[i] = dict(rec[i], counts=[(a, b, n + 1) if k == 0 else (a, b, n) for k, (a, b, n) in enumerate(rec[i]["counts"])])
    with pytest.raises(PlanChanged) as e:
        mesh_case(c, solids, 40.0, counts=bad)
    assert e.value.reason == "counts"


def test_counts_survive_ten_percent_of_h_with_the_textile_plane(case, topo):
    """h + 10 %: the base counts are kept (same element array), and the node plane stays at the textile, which is now at the same
    fraction of h (tailored_mesh.textile: the recorded 7.5 mm of h = 15 mm become 8.25 mm of 16.5 mm, the fraction 0.5)."""
    from fesolver.tailored_mesh import textile
    p = topo["p0"].copy()
    p[pm.PARAMS.index("h")] *= 1.10
    m = pm.mesh_at(case, p, topo)
    assert pm.same_topology(m, topo) and m.quality["refused"] == 0
    layers, _, h = textile(pm.case_at(topo, p))
    assert h == pytest.approx(16.5) and layers == pytest.approx([8.25])
    # since 29 Nov 2026 the tailored profile has no node planes at the textile and one Hex27 layer through the thickness (user:
    # "the number of element across-thickness need to stay independend of the number of reinforcement layers", "i want one element
    # along the thickness"): the planes stay those of the base (none), and every column is one element from the lower to the upper
    # face, its middle nodes at half the column height (Hex27: nodes 20-25 face centres, the mid-height ring 8-11 of a Hex20 order
    # is not checked; the element array is what the topology fixes)
    assert m.profile["planes"] == pytest.approx(topo["mesh"].profile["planes"]) and m.profile["planes"] == ()
    assert topo["n_layers"] == 1 and m.n_layers == 1
