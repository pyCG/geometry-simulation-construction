"""The swept Hex20 mesh with the columns along the plate (sweep "normal", 21 Nov 2026, behind the switch; "vertical" stays
the default): the column map of the WB1.0 module, a valid mesh with the web conforming, the fallback to vertical columns."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fesolver import presets, swept_mesh as sm                      # noqa: E402
from fesolver.geometry import assembly_solids, build_module, resolve_instructions   # noqa: E402
from fesolver.hex20 import volumes                                  # noqa: E402


@pytest.fixture(scope="module")
def solids():
    c = presets.wb10_module("c2")
    return assembly_solids(build_module(c["parameters"]), c["kind"], resolve_instructions(c["assembly"]), web=c.get("web"))


@pytest.fixture(scope="module")
def meshes(solids):
    return {w: sm.mesh_assembly_swept(solids, 30.0, 2, sweep=w) for w in sm.SWEEPS}


def test_default_is_vertical(solids):
    m = sm.mesh_assembly_swept(solids, 30.0, 2)
    assert m.sweep == "vertical" and set(m.sweeps.values()) == {"vertical"}


def test_column_map_of_the_wb10_module(solids):
    cm = sm._ColumnMap(solids[0], 1e-3)
    assert cm.ok and not cm.inconsistent
    X = np.asarray(solids[0]["X"])
    # the WB1.0 module is its lower surface lifted by 15 mm: every vertex column is vertical
    assert max(np.linalg.norm(q - X[v][:2]) for v, q in cm.vmap.items()) < 1e-6
    assert len(cm.vertical_faces) == 4                                # the chamfers at the four slit ends


def test_normal_mesh_is_valid(solids, meshes):
    m = meshes["normal"]
    assert set(m.sweeps.values()) == {"normal"}
    assert m.quality["refused"] == 0
    for s in solids:
        V = volumes(m.nodes, m.hexes[m.hex_module == s["index"]]).sum()
        assert abs(V / s["volume"] - 1) < 1e-5
    web = np.unique(m.hexes[m.hex_module == 1]); mod = np.unique(m.hexes[m.hex_module == 0])
    assert len(np.intersect1d(web, mod)) > 100                       # the web shares its footprint
    assert sum(len(t["slave"]) for t in m.ties) == sum(len(t["slave"]) for t in meshes["vertical"].ties)


def test_normal_columns_lean_on_the_flanks(solids, meshes):
    """Fewer sheared hexahedra (scaled Jacobian below 0.5) than the vertical sweep, the trade-off measured on 21 Nov 2026."""
    q = {w: np.concatenate([p["quality"]["per_element"] for p in m.parts.values()]) for w, m in meshes.items()}
    assert (q["normal"] < 0.5).sum() < 0.8 * (q["vertical"] < 0.5).sum()
    assert q["normal"].mean() > q["vertical"].mean()


def test_fallback_to_vertical(solids, monkeypatch):
    monkeypatch.setattr(sm._ColumnMap, "BLEND", 0.5)                  # a blend too short folds elements: vertical columns
    r = sm.mesh_solid_swept(solids[0], 30.0, 2, caps=(solids[1],), sweep="normal")
    assert r["sweep"].startswith("vertical (the normal sweep failed")
    assert r["quality"]["refused"] == 0


def test_bad_switch(solids):
    with pytest.raises(ValueError, match="sweep"):
        sm.mesh_assembly_swept(solids, 30.0, 2, sweep="diagonal")
