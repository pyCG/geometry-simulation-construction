"""Facade + service regression tests (pytest)."""
import numpy as np
import pytest

from waterbomb import WaterbombModule
from waterbomb.symmetric.service import build, geometry, mesh_json, default_params, PARAM_SCHEMA


@pytest.fixture(scope="module")
def wb():
    m = WaterbombModule()
    m.compute.all()
    return m


def test_compute_all_builds_every_stage(wb):
    for stage in ("TM", "TMS", "TMSE", "TMSEB"):
        X = getattr(wb, f"X_ur_{stage}")
        assert len(X) > 0
        assert np.isfinite(np.asarray(X, dtype=float)).all()


def test_facade_matches_longform():
    m1 = WaterbombModule()
    m1.compute.all()
    m2 = WaterbombModule()
    m2.zero_thickness_module(); m2.thick_module()
    m2.compute_translation_vector()
    m2.thick_module_slits(factor=0.5)
    m2.thick_module_slits_extended()
    m2.thick_module_slits_extended_bolts()
    assert np.allclose(m1.X_ur_TMSEB, m2.X_ur_TMSEB)


def test_fixed_vector_extrusion(wb):
    """TM is the ZTM surface plus its copy shifted by exactly (0, 0, h)."""
    tm = np.asarray(wb.X_ur_TM, dtype=float)
    n = len(tm) // 2
    assert np.allclose(tm[n:] - tm[:n], [0.0, 0.0, wb.h])


def test_plot_namespace_returns_scene(wb):
    assert type(wb.plot.tmseb()).__name__ == "Plot"


def test_service_build_and_geometry():
    m = build({"gamma": 0.6})
    out = geometry(m, stage="TMSEB")
    assert out["n_vertices"] == len(out["vertices"])
    assert all(i < out["n_vertices"] for p in out["polygons"] for i in p)


def test_service_rejects_unknown_param():
    with pytest.raises(ValueError):
        build({"gama": 1.0})


def test_mesh_json_roundtrip():
    out = mesh_json(stage="TMSE")
    assert out["stage"] == "TMSE"
    assert set(out["params"]) == set(PARAM_SCHEMA)


def test_defaults_are_finite():
    assert all(np.isfinite(v) for v in default_params().values())
