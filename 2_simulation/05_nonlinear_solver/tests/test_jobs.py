"""The jobs of a project: what is refused before a job is built, the state of a job whose process is gone, the mesh that counts as
converged, the strain of the coupon's top face over a gauge."""
import json

import numpy as np
import pytest

from fesolver.calib import jobs as jb, mesh as me, project as pj


@pytest.fixture
def folder(tmp_path):
    f = tmp_path / "p"
    for k in pj.ex.KINDS:
        (f / "tests" / k).mkdir(parents=True)
    pj.save(f, pj.load(f))
    return f


def test_a_job_that_cannot_run_is_refused(folder):
    with pytest.raises(ValueError, match="no tension test"):
        jb.create(folder, dict(kind="calibration", target="coupons"))
    with pytest.raises(ValueError, match="supports and one imposed displacement"):
        jb.create(folder, dict(kind="mesh", target="module", module_case=dict(supports=[], loads=[]), sizes=[30], material=dict(law="c2")))
    bolted = dict(kind="TMSEB", supports=[dict(module=0, facet=0)], loads=[dict(type="displacement", u=[0, 0, -1])])
    job = jb.create(folder, dict(kind="mesh", target="module", module_case=bolted, sizes=[30], material=dict(law="c2")))   # a bolted kind runs nonlinear since 13 Nov 2026
    assert job
    with pytest.raises(ValueError, match="element sizes"):
        jb.create(folder, dict(kind="mesh", target="coupons", material=dict(law="c2")))


def test_a_running_job_without_its_process_is_interrupted(tmp_path):
    j = tmp_path / "job_001"; j.mkdir()
    (j / "run.pid").write_text("999999")
    (j / "status.json").write_text(json.dumps(dict(state="running", cases=[dict(id="a", state="running", percent=40.0), dict(id="b", state="done", percent=100.0)])))
    st = jb.status_of(j)
    assert st["state"] == "interrupted" and st["cases"][0]["state"] == "stopped"
    assert jb._progress(st) == (1, 2, 70.0)


def test_the_finest_mesh_proves_nothing_about_itself(folder, monkeypatch):
    m = jb.MeshJob.__new__(jb.MeshJob); m.target, m.mean, m.m, m.law, m.f_t, m.G_F, m.E_r = "coupons", None, {}, "c2", 3.0, 1.0, 1e5
    m.P = pj.load(folder)
    w = [0.0, 10.0, 20.0]
    far = m.report([dict(l_e=30.0, w=w, F=[0.0, 100.0, 200.0]), dict(l_e=7.5, w=w, F=[0.0, 150.0, 300.0])], 1.0)
    assert far["converged"] is None and far["studies"][0]["rows"][-1]["change"] == 0.0
    near = m.report([dict(l_e=30.0, w=w, F=[0.0, 299.0, 599.0]), dict(l_e=15.0, w=w, F=[0.0, 300.0, 600.0])], 1.0)
    assert near["converged"] == 30.0


def test_the_strain_of_the_top_face_over_a_gauge(tmp_path):
    x = np.linspace(-100.0, 100.0, 41); X = np.array([[v, y, z] for v in x for y in (-50.0, 50.0) for z in (0.0, 15.0)])
    eps, kappa = -3e-3, 4e-4                                   # the plane section: u_x = x (eps + kappa (15 - z)) with eps at the top face
    U = np.zeros_like(X); U[:, 0] = X[:, 0] * (eps + kappa * (15.0 - X[:, 2]))
    f = tmp_path / "s.npz"; np.savez(f, nodes=X, tets=np.zeros((1, 10), int), u=U.ravel()[None, :])
    assert me.face_strain(f, [50.0], 50.0, gauge=40.0) == pytest.approx(3e-3, rel=1e-9)
