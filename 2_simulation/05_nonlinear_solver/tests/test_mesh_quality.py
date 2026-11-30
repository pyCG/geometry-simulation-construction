"""The element quality of the Mesh view (fesolver/mesh_quality.py, 21 Nov 2026)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fesolver import presets, swept_mesh as sm                      # noqa: E402
from fesolver.geometry import assembly_solids, build_module, resolve_instructions   # noqa: E402
from fesolver.mesh_quality import SEND_BELOW, quality_view, tet_scaled_jacobian    # noqa: E402


def test_regular_tet_is_one_and_flat_is_zero():
    X = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1], [0.5, 0.5, 0]], float)
    assert abs(tet_scaled_jacobian(X, np.array([[0, 1, 2, 3]]))[0]) == pytest.approx(1.0)
    q = tet_scaled_jacobian(X, np.array([[0, 1, 2, 3], [1, 0, 2, 3]]))     # the sign follows the winding of the mesh, not of the element
    assert np.abs(q) == pytest.approx([1.0, 1.0]) and q[0] * q[1] < 0
    F = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.3, 0.3, 0]], float)
    assert tet_scaled_jacobian(F, np.array([[0, 1, 2, 3]]))[0] == pytest.approx(0.0, abs=1e-12)


def test_view_of_the_swept_mesh():
    c = presets.wb10_module("c2")
    solids = assembly_solids(build_module(c["parameters"]), c["kind"], resolve_instructions(c["assembly"]), web=c.get("web"))
    m = sm.mesh_assembly_swept(solids, 30.0, 2)
    sk = sm.skin_of_swept(m)
    v = quality_view(m, sk["index"])
    assert len(v["faces"]) == sum(len(q) for q in m.facet_quads.values())
    assert np.isfinite(v["face_q"]).all() and min(v["face_q"]) >= v["q_min"] - 1e-4
    assert all(0 <= i < len(sk["index"]) for f in v["faces"] for i in f)
    assert sum(v["hist"]) == len(m.hexes) == v["n"]
    assert v["q_min"] == pytest.approx(min(m.quality["sj_min"], m.quality.get("sj_gauss_min", 1)), abs=0.02)
    assert [e["q"] for e in v["poor"]] == sorted(e["q"] for e in v["poor"]) and all(e["q"] < SEND_BELOW for e in v["poor"])
