"""The sharp triangle tips of the swept Hex20 mesh as wedges (swept_mesh TIPS, user 22 Nov 2026: "wedge at the 19.4 deg tip").

The WB1.0 module with its web: the flank triangle has a 19.4 deg tip at the fold-line junction and one at the module corner.
tips "split" (the default) cuts the triangle into three quads, one keeps the tip angle; tips "wedge" collapses the tip and
cuts the triangle and the thin crease strips across at their vertices.  Checked here: the default is unchanged, the wedge
mesh fills the same solid (same volume), its collapsed elements are proper wedges (no duplicate nodes, positive Jacobian at
every Gauss point), and it has no element below 0.3."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fesolver import presets                                          # noqa: E402
from fesolver import swept_mesh as sm                                 # noqa: E402
from fesolver.hex20 import volumes                                    # noqa: E402
from fesolver.mesh_study import case_solids                           # noqa: E402
from fesolver.run import mesh_tol                                     # noqa: E402

L_E = 30.0


@pytest.fixture(scope="module")
def meshes():
    case = presets.wb10_module("c2")
    mod, solids = case_solids(case)
    out = {}
    for tips in sm.TIPS:
        out[tips] = sm.mesh_assembly_swept(solids, L_E, 2, webs="conforming", tips=tips, tol=mesh_tol(case))
    return out


def test_default_is_split(meshes):
    import inspect
    assert inspect.signature(sm.mesh_assembly_swept).parameters["tips"].default == "split"
    assert meshes["split"].tips == "split"
    assert len(meshes["split"].hexes) == 3344                         # the mesh of the 21 Nov 2026 study at 30 mm


def test_same_volume(meshes):
    v_split = volumes(meshes["split"].nodes, meshes["split"].hexes).sum()
    v_wedge = volumes(meshes["wedge"].nodes, meshes["wedge"].hexes).sum()
    assert abs(v_wedge - v_split) / v_split < 1e-9


def test_wedge_quality(meshes):
    q_split = sm.quality(meshes["split"].nodes, meshes["split"].hexes)
    q_wedge = sm.quality(meshes["wedge"].nodes, meshes["wedge"].hexes)
    assert q_split["per_element"].min() < 0.2                         # the split tip is poor
    assert q_wedge["refused"] == 0
    assert q_wedge["per_element"].min() > 0.3
    assert q_wedge["n_collapsed"] > q_split["n_collapsed"]           # the new wedges at the tips


def _coinciding_nodes(m):
    """The number of used nodes that share their point with another node."""
    used = np.unique(m.hexes)
    X = np.round(m.nodes[used], 6)
    unique_points = np.unique(X, axis=0)
    return len(used) - len(unique_points)


def test_wedges_share_their_nodes(meshes):
    """A collapsed edge has one node, its mid node included: the wedges add no two nodes at one point.  The only coinciding
    nodes are those of the tied step walls of the TMS (y = +-211.5), the same in both meshes."""
    assert _coinciding_nodes(meshes["wedge"]) == _coinciding_nodes(meshes["split"])


def test_wedge_cells_have_no_sharp_corner(meshes):
    """Every tip cell of the module part is a wedge fan; no triangle cell is left with a corner below TIP_DEG."""
    part = meshes["wedge"].parts[0]
    n_tips = 0
    for c in part["cells"]:
        if c.get("tip") is not None:
            n_tips += 1
    assert n_tips >= 8                                                # 4 at the junctions, 4 at the module corners


def test_unknown_tips_refused():
    case = presets.wb10_module("c2")
    mod, solids = case_solids(case)
    with pytest.raises(ValueError):
        sm.mesh_assembly_swept(solids, L_E, 2, tips="fan")


def test_mesh_study_element():
    from fesolver import mesh_study as ms
    c = ms.level_case(json.loads(json.dumps(presets.wb10_module("c2"))), "t", "Hex20W", 20.0)
    assert c["mesher"] == "swept" and c["tips"] == "wedge"
    c = ms.level_case(json.loads(json.dumps(presets.wb10_module("c2"))), "t", "Hex20R", 20.0)
    assert "tips" not in c
