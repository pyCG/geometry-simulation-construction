"""The steps of the pipeline on synthetic point clouds, no scan data: points sampled from the closed-form WB 2.0 module
S_0 with 0.1 mm noise, moved by a known rigid motion, standing on its edge y = -L_y/2 on a floor plane as the modules
were scanned.  Floor removal (RANSAC + total least squares), registration (floor start poses + ICP) and the as-built
parameter refit (Method 1) must give back what was put in.  Runs in the temporary campaign of test_scanapp.py when
that file ran first, in one of its own otherwise."""
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

os.environ.setdefault("SCAN_APP_ROOT", tempfile.mkdtemp(prefix="scanapp_synthetic_"))
(Path(os.environ["SCAN_APP_ROOT"]) / "A" / "raw").mkdir(parents=True, exist_ok=True)

from scanapp import campaign as cp                                # noqa: E402
from waterbomb.symmetric import scan as sc                        # noqa: E402

NOISE = 0.1                                                       # mm, scanner noise of the synthetic points


@pytest.fixture(scope="module")
def sp():
    return cp.activate("A")


@pytest.fixture(scope="module")
def motion():
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", [17, -8, 33], degrees=True).as_matrix()
    T[:3, 3] = [120.0, -45.0, 300.0]
    return T


@pytest.fixture(scope="module")
def module_points(sp):
    rng = np.random.default_rng(0)
    return np.asarray(sp.nominal_mesh.sample(30_000, seed=0)) + rng.normal(0, NOISE, (30_000, 3))


def test_the_floor_is_found_and_removed(sp, module_points, motion):
    rng = np.random.default_rng(1)
    lo, hi = sp.nominal_mesh.bounds
    g = rng.uniform([lo[0] - 300, lo[2] - 300], [hi[0] + 300, hi[2] + 300], (40_000, 2))
    floor = np.column_stack([g[:, 0], np.full(len(g), lo[1]), g[:, 1]]) + rng.normal(0, NOISE, (40_000, 3))
    X = trimesh.transform_points(np.vstack([module_points, floor]), motion)
    kept, info = sc.remove_floor_plane(X)
    n_y = motion[:3, :3] @ [0.0, 1.0, 0.0]
    assert info["floor_detected"] and abs(np.dot(info["floor_normal"], n_y)) > 0.9999
    assert info["n_removed"] >= 40_000 and len(kept) > 0.9 * len(module_points)     # the floor and a strip above it
    height = (kept - trimesh.transform_points([[0, lo[1], 0]], motion)[0]) @ n_y
    assert np.abs(height).min() > 12.0 - 1e-9                                         # removal margin of 12 mm


def test_the_registration_gives_back_the_rigid_motion(sp, module_points, motion):
    n_F = motion[:3, :3] @ [0.0, 1.0, 0.0]                        # from the floor into the module
    T, aligned, rms, candidates = sc.register_scan(trimesh.transform_points(module_points, motion), sp.nominal_mesh,
                                                   floor_normal=n_F)
    C = T @ motion                                                 # identity, or the half-turn about z of the module
    half_turn = np.diag([-1.0, -1.0, 1.0])
    assert min(np.abs(C[:3, :3] - np.eye(3)).max(), np.abs(C[:3, :3] - half_turn).max()) < 1e-3
    assert np.abs(C[:3, 3]).max() < 0.1 and rms < 1.5 * NOISE and len(candidates) == 2
    d, _, _ = sc.deviation_field(aligned, sp.nominal_mesh)
    assert sc.deviation_stats(d)["rms"] < 1.5 * NOISE


def test_method_1_finds_a_changed_parameter_of_the_as_built_module(sp):
    true = dict(sp.BASE_KWARGS, a=sp.BASE_KWARGS["a"] + 6.0)        # the cast module 6 mm larger in a
    points = np.asarray(sp.fit_mesh(true).sample(3000, seed=1))
    fit = sp.fit_parameters(points, sp.BASE_KWARGS, free_params=sp.free_parameters(), kind=sp.KIND, n_sub=800,
                            bounds_rel=sp.M1_BOUNDS_REL)
    got = fit["fitted_kwargs"]
    assert abs(got["a"] - true["a"]) < 0.5 and not fit["at_bound"]
    assert all(abs(got[k] - true[k]) < 1.0 for k in sp.free_parameters() if k != "gamma")
    assert fit["rms_after"] < 0.2 * fit["rms_before"]
