"""Curved assembly finder against the waterbomb package (pytest)."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import assembly_finder as af                      # noqa: E402  (adds the package path)
import curved_assembly_finder as cf               # noqa: E402
from waterbomb import WaterbombModule              # noqa: E402

FORWARD = [  # a, b, gamma, e_x, e_y, h, c / c_flat
    (120.0, 330.0, 0.524, 40.0, 20.0, 15.0, 0.80),
    (120.0, 330.0, 0.524, 40.0, 20.0, 15.0, 1.25),
    (200.0, 400.0, 0.900, 10.0, 30.0, 20.0, 0.70),
    (200.0, 400.0, 0.900, 0.0, 0.0, 20.0, 1.40),
]
VAULT = dict(L_x=2400.0, depth=100.0, h=15.0, n_x=2, n_y=3, e_x=40.0, e_y=20.0)
TARGETS = [(side, at, rise) for side in ("outside", "inside") for at in ("crease", "fold")
           for rise in (100.0, 400.0, 800.0)]


def _module(a, b, g, ex, ey, h, cfac):
    return WaterbombModule(a=a, b=b, c=cfac * float(af.c_flat(a, g)), e_x=ex, e_y=ey, gamma=g, h=h)


@pytest.mark.parametrize("a,b,g,ex,ey,h,cfac", FORWARD)
def test_dihedral_angle_and_slide_coefficient(a, b, g, ex, ey, h, cfac):
    wb = _module(a, b, g, ex, ey, h, cfac)
    wb.zero_thickness_module()
    wb.compute_translation_vector()
    f = cf.fold_state(a, b, cfac * float(af.c_flat(a, g)), g, h)
    assert wb.theta == pytest.approx(f["theta"], abs=1e-14)
    assert wb.lambda_1 == pytest.approx(f["slide"], rel=1e-12)
    assert wb.lambda_2 == pytest.approx(f["slide"], rel=1e-12)


@pytest.mark.parametrize("a,b,g,ex,ey,h,cfac", FORWARD)
def test_neighbour_map_is_a_half_turn_with_the_closed_form_translation(a, b, g, ex, ey, h, cfac):
    wb = _module(a, b, g, ex, ey, h, cfac)
    A, b1 = wb._quadrant_transforms()[1]
    th = wb.theta
    n = np.array([0.0, -math.sin(th / 2), math.cos(th / 2)])
    assert np.allclose(A @ A, np.eye(3), atol=1e-14)
    assert np.allclose(A @ n, n, atol=1e-14)
    assert np.allclose(A @ b1, -b1, atol=1e-10)
    c = cfac * float(af.c_flat(a, g))
    assert np.allclose(b1, cf.neighbour_translation(a, b, c, g, ex, ey, h), atol=1e-10)


@pytest.mark.parametrize("a,b,g,ex,ey,h,cfac", FORWARD)
def test_facet_thicknesses_against_the_package_normals(a, b, g, ex, ey, h, cfac):
    c = cfac * float(af.c_flat(a, g))
    d = cf.VaultDesign(a, b, c, g, ex, ey, h)
    measured = cf.facet_thickness_from_package(d)
    for name, t in d.t.items():
        if not math.isnan(measured[name]):
            assert abs(t) == pytest.approx(measured[name], abs=1e-10)


@pytest.mark.parametrize("side,at,rise", TARGETS)
def test_round_trip_through_the_package(side, at, rise):
    d = cf.solve_vault(VAULT["L_x"], VAULT["depth"], VAULT["h"], VAULT["n_x"], VAULT["n_y"],
                       VAULT["e_x"], VAULT["e_y"], span=3000.0, rise=rise, fold_nodes=side, depth_at=at)
    v = d.dimensions
    assert v["L_x"] == pytest.approx(VAULT["L_x"], abs=1e-9)
    assert v["span"] == pytest.approx(3000.0, abs=1e-9)
    assert v["rise"] == pytest.approx(rise, abs=1e-9)
    assert v["depth_" + at] == pytest.approx(VAULT["depth"], abs=1e-9)
    assert math.copysign(1.0, d.theta) == cf.FOLD_NODES[side]
    r = cf.verify(d)
    assert r["ok"], r["deviation"]


@pytest.mark.parametrize("at", cf.DEPTH_AT)
def test_flat_limit_is_the_flat_finder(at):
    d = cf.solve_vault(VAULT["L_x"], VAULT["depth"], VAULT["h"], VAULT["n_x"], VAULT["n_y"],
                       VAULT["e_x"], VAULT["e_y"], span=3000.0, rise=0.0, depth_at=at)
    f = af.solve_fixed_offsets((VAULT["L_x"], 3000.0, VAULT["depth"]), VAULT["e_x"], VAULT["e_y"],
                               VAULT["h"], VAULT["n_x"], VAULT["n_y"])
    for name in ("a", "b", "c", "gamma"):
        assert getattr(d, name) == pytest.approx(getattr(f, name), abs=1e-10)
    assert abs(d.theta) < 1e-14


def test_radius_and_opening_give_the_same_design_as_span_and_rise():
    r, phi = cf.vault_from_span_rise(3000.0, 400.0)
    kw = dict(fold_nodes="outside")
    d1 = cf.solve_vault(2400.0, 100.0, 15.0, 2, 3, 40.0, 20.0, span=3000.0, rise=400.0, **kw)
    d2 = cf.solve_vault(2400.0, 100.0, 15.0, 2, 3, 40.0, 20.0, radius=r, opening=phi, **kw)
    assert np.allclose([d1.a, d1.b, d1.c, d1.gamma], [d2.a, d2.b, d2.c, d2.gamma], atol=1e-10)
    assert d1.dimensions["radius"] == pytest.approx(-r, rel=1e-12)


@pytest.mark.parametrize("side,at", [(s, a) for s in ("outside", "inside") for a in cf.DEPTH_AT])
def test_existence_bounds_are_exact(side, at):
    kw = dict(span=3000.0, rise=400.0, fold_nodes=side, depth_at=at)
    b = cf.existence_bounds(2400.0, 100.0, 15.0, 2, 3, 20.0, **kw)
    eps = 1e-6
    cf.solve_vault(2400.0, 100.0, 15.0, 2, 3, 0.0, b["e_y_hi"] - eps, **kw)
    with pytest.raises(ValueError):
        cf.solve_vault(2400.0, 100.0, 15.0, 2, 3, 0.0, b["e_y_hi"] + eps, **kw)
    d = cf.solve_vault(2400.0, 100.0, 15.0, 2, 3, b["e_x_hi"] - eps, 20.0, **kw)
    assert 0.0 < d.gamma < 1e-3
    with pytest.raises(ValueError):
        cf.solve_vault(2400.0, 100.0, 15.0, 2, 3, b["e_x_hi"] + eps, 20.0, **kw)


def test_fold_height_bound_of_a_sharp_vault():
    # few rows and a large rise turn each row far enough for z_corner to reach zero
    kw = dict(span=3000.0, rise=1200.0, fold_nodes="outside")
    turn, S_yz = cf.row_chord(1, span=3000.0, rise=1200.0)
    lo = cf.e_y_infimum(S_yz, -turn, 100.0, 15.0)
    assert lo > 0.0
    cf.solve_vault(2400.0, 100.0, 15.0, 2, 1, 40.0, lo + 1e-6, **kw)
    with pytest.raises(ValueError):
        cf.solve_vault(2400.0, 100.0, 15.0, 2, 1, 40.0, lo - 1e-6, **kw)


def test_casting_bound_on_the_fold_angle():
    d = cf.solve_vault(2400.0, 100.0, 15.0, 2, 3, 40.0, 20.0, span=3000.0, rise=800.0, fold_nodes="inside")
    t_cast = 9.0
    g = cf.gamma_for_t_cast(t_cast, d.w_corner, d.z_corner, d.theta, d.h)
    S_x = d.dimensions["S_x"]
    e_x = cf.e_x_of_gamma(S_x, g, d.c_z, d.z_corner, d.h)
    m = cf.solve_vault(2400.0, 100.0, 15.0, 2, 3, e_x, 20.0, span=3000.0, rise=800.0, fold_nodes="inside")
    assert m.gamma == pytest.approx(g, abs=1e-12)
    assert min(m.t["V"], m.t["VI"]) == pytest.approx(t_cast, abs=1e-9)


def test_later_kinds_build_for_a_curved_module():
    d = cf.solve_vault(2400.0, 100.0, 15.0, 2, 3, 40.0, 20.0, span=3000.0, rise=400.0)
    for kind in ("TMS", "TMSE", "TMSEB"):
        _, asm, _, _ = cf.assemble(d, kind)
        assert len(asm) == af.lattice_pieces(2, 3).__len__()
