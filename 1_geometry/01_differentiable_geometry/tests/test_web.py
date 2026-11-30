"""Webs of the module (web.py) against the kernel geometry, flat and curved (pytest)."""
from collections import Counter

import numpy as np
import pytest

from waterbomb import WaterbombModule, module_inputs
from waterbomb.symmetric.mapping import orient_faces, signed_volume, solid_volume
from waterbomb.symmetric.web_checks import NEIGHBOURS, pocket_points, ray_heights, winding

#: crease line c as a multiple of the flat value a / (1 + sin gamma): flat, theta > 0, theta < 0
KINDS = {"flat": 1.0, "theta>0": 0.8, "theta<0": 1.6}


def module(kind="flat", **overrides):
    p = module_inputs(**overrides)
    p["c"] = KINDS[kind] * p["a"] / (1.0 + np.sin(p["gamma"]))
    wb = WaterbombModule(**p)
    wb.compute.all()
    return wb


@pytest.fixture(scope="module", params=list(KINDS))
def wb(request):
    return module(request.param)


def cases(wb):
    """(t_xz, t_yz) pairs covering every range of both sections, alone and crossing."""
    x_V = wb.e_x + wb.c * wb.sg
    x_U = wb.a + wb.e_x
    t_x, t_y = wb.web_t_max("xz"), wb.web_t_max("yz")
    return [(0.5 * wb.e_y, 0), (2 * wb.e_y + 1, 0), (0.4 * t_x, 0), (t_x, 0),
            (0, 0.5 * wb.e_x), (0, wb.e_x + x_V), (0, x_V + x_U), (0, t_y),
            (wb.h, wb.h), (2 * wb.e_y + 30, 2 * x_V - 10), (0.6 * t_x, 0.7 * t_y), (t_x, t_y)]


def test_kinds_have_the_intended_angle():
    assert abs(module("flat").theta) < 1e-9
    assert module("theta>0").theta > 0.01
    assert module("theta<0").theta < -0.01


def test_module_without_pocket_is_rejected():
    p = module_inputs()
    p["c"] = 1.05 * p["a"] / np.sin(p["gamma"])           # fold line runs inward, a < c sin(gamma)
    wb = WaterbombModule(**p)
    with pytest.raises(ValueError, match="pocket"):
        wb.build_web(10.0)


def test_thickness_bounded_by_pocket(wb):
    assert wb.web_t_max("xz") == pytest.approx(2.0 * (wb.y_folded + wb.e_y))
    assert wb.web_t_max("yz") == pytest.approx(2.0 * (wb.a + wb.e_x))
    with pytest.raises(ValueError, match="pocket"):
        wb.build_web(wb.web_t_max("xz") + 1.0)
    with pytest.raises(ValueError, match="pocket"):
        wb.build_web(0, wb.web_t_max("yz") + 1.0)
    with pytest.raises(ValueError):
        wb.build_web(0.0, 0.0)


def test_cap_passes_through_the_rim(wb):
    """The fold line, the edge between facets II and III and H lie on the cap,
    whose slope over the fold facets is tan(theta / 2)."""
    s = np.linspace(0.0, 1.0, 21)
    fold = wb.V_ur_i[None] + s[:, None] * (wb.U_ur_i - wb.V_ur_i)[None]
    rim = np.vstack([fold, [wb.V_ur_i - [0, wb.e_y, 0], wb.H_mu_i]])
    assert np.allclose(wb.web_cap(rim[:, 1]), rim[:, 2] + wb.h, atol=1e-9)
    slope = (wb.web_cap(wb.e_y + wb.y_folded) - wb.web_cap(wb.e_y)) / wb.y_folded
    assert slope == pytest.approx(np.tan(wb.theta / 2), abs=1e-12)
    X = wb.catalogue_surfaces("TM", 0)[0]
    assert X[:, 2].max() == pytest.approx(max(wb.c * wb.cg, wb.z_folded) + wb.h, abs=1e-9)


def test_yz_area_closed_form_matches_floor(wb):
    """web_area_yz equals the integral of cap - floor over the pocket section."""
    y = np.linspace(-(wb.y_folded + wb.e_y), wb.y_folded + wb.e_y, 200001)
    for x in np.linspace(0.0, 0.999 * (wb.a + wb.e_x), 13):
        f = wb.web_floor(np.full_like(y, x), y)
        d = np.where(np.isnan(f), 0.0, wb.web_cap(y) - f)
        assert wb.web_area_yz(x) == pytest.approx(np.trapezoid(d, y), rel=1e-6, abs=1e-3)


@pytest.mark.parametrize("kind", list(KINDS))
@pytest.mark.parametrize("offsets", [{}, {"e_x": 0.0, "e_y": 0.0}, {"e_x": 0.0}, {"e_y": 0.0}])
def test_volume_closed_form_matches_mesh(kind, offsets):
    wb = module(kind, **offsets)
    for t_xz, t_yz in cases(wb):
        if t_xz + t_yz <= 0:
            continue
        X, F = wb.build_web(t_xz, t_yz)
        v = wb.web_volume(t_xz, t_yz)
        assert 4.0 * signed_volume(X, F) == pytest.approx(v, rel=1e-10)
        assert solid_volume(*wb.catalogue_web(0)) == pytest.approx(v, rel=1e-10)
        assert wb.pocket_volume(wb.web_rects(t_xz, t_yz)) == pytest.approx(v, rel=1e-10)
    full = wb.web_volume_xz(wb.web_t_max("xz"))
    assert wb.web_volume_yz(wb.web_t_max("yz")) == pytest.approx(full, rel=1e-12)


def test_section_integrals(wb):
    for t in (wb.e_y, 3 * wb.e_y, 0.5 * wb.web_t_max("xz")):
        y = np.linspace(-t / 2, t / 2, 20001)
        assert np.trapezoid(wb.web_area_xz(y), y) == pytest.approx(wb.web_volume_xz(t), rel=1e-6)
    for t in (wb.e_x, 2 * wb.e_x + 20, wb.web_t_max("yz")):
        x = np.linspace(-t / 2, t / 2, 20001)
        assert np.trapezoid(wb.web_area_yz(x), x) == pytest.approx(wb.web_volume_yz(t), rel=1e-6)


def test_webs_are_closed_and_inside_the_box(wb):
    X_TM = wb.catalogue_surfaces("TM", 0)[0]
    lo, hi = X_TM.min(axis=0), X_TM.max(axis=0)
    for t_xz, t_yz in cases(wb):
        wb.build_web(t_xz, t_yz)
        X, F = wb.catalogue_web(0)
        edges = Counter(frozenset((f[k], f[(k + 1) % len(f)]))
                        for f in orient_faces(X, F) for k in range(len(f)))
        assert set(edges.values()) == {2}
        used = X[sorted({i for f in F for i in f})]
        assert np.all(used >= lo - 1e-9) and np.all(used <= hi + 1e-9)
        on = np.minimum(np.abs(used[:, 2] - wb.web_floor(used[:, 0], used[:, 1])),
                        np.abs(used[:, 2] - wb.web_cap(used[:, 1])))
        assert on.max() < 1e-9                         # every node on the floor or on the cap


def test_floor_is_the_upper_surface_of_the_kernel(wb):
    """web_floor and the facet planes of pocket_facets equal the height where a
    vertical ray meets the upper faces of the kernel's TM quarter (faces 7-13)."""
    rng = np.random.default_rng(1)
    y = rng.uniform(0.0, wb.y_folded + wb.e_y, 400)
    x = rng.uniform(0.0, 0.995, 400) * wb.web_section_xz(y)[1]
    z_ray = ray_heights(np.asarray(wb.X_ur_TM, dtype=float), wb.I_ur_SURFACES_TM[7:14], x, y)
    assert not np.isnan(z_ray).any()
    assert np.allclose(wb.web_floor(x, y), z_ray, atol=1e-9)
    assert (wb.web_cap(y) - wb.web_floor(x, y)).min() > 0.0
    for poly, (f0, fx, fy), (g0, gx, gy) in wb.pocket_facets().values():
        P = poly.mean(axis=0)
        assert f0 + fx * P[0] + fy * P[1] == pytest.approx(float(wb.web_floor(P[0], P[1])), abs=1e-9)
        assert g0 + gx * P[0] + gy * P[1] == pytest.approx(float(wb.web_cap(P[1])), abs=1e-9)


def test_full_pocket_is_free_of_module_and_neighbours(wb):
    """Module O and its eight closest neighbours of the package assembly (flat:
    translations, curved: the shifted rotation by theta) leave the pocket free."""
    P = pocket_points(wb, 3000, seed=0)
    for m in wb.assemble_instructions("TMSE", NEIGHBOURS):
        X = np.asarray(m["X"], float)
        F = orient_faces(X, m["I"])
        T = np.array([[f[0], f[k], f[k + 1]] for f in F for k in range(1, len(f) - 1)])
        assert np.abs(winding(P, X, T)).max() < 0.5


def test_bolt_heads_bound_both_webs(wb):
    heads = wb.web_bolt_heads()
    assert heads, "the diagonal connection puts a bolt head into the pocket"
    for plane, key in (("xz", "y_min"), ("yz", "x_min")):
        t_b = wb.web_t_bolts(plane)
        assert 0.0 < t_b < wb.web_t_max(plane)
        assert t_b == pytest.approx(2.0 * min(h[key] for h in heads))
    for h in heads:
        assert h["n"][2] > 0.0
        if abs(h["n"][0]) < 1e-9:                      # axis in a plane x = const (facet IV)
            assert h["x_min"] == pytest.approx(abs(h["exit"][0]) - wb.d_head / 2)
