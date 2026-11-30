"""The folding table: the lower surface of the module flat on the table and folded, with the facet centroids (pytest)."""
import numpy as np
import pytest

from waterbomb import WaterbombModule
from waterbomb.symmetric import folding_table as ft
from waterbomb.symmetric import holes, refold

# the flat slab with the bolt offsets that keep every bolt on its facet, as in test_refold
BASE = dict(a=162.39, b=400.13, c=103.44, e_x=25.0, e_y=20.0, gamma=0.6064, h=15.0, d1=35.0, d2=5.0, d_b=10.0)


def _points(table, kind, state):
    return np.array([[r["%s_%s" % (a, state)] for a in "xyz"] for r in table["rows"] if r["kind"] == kind])


def _area(P):
    return 0.5 * np.linalg.norm(holes.newell(P))


@pytest.fixture(scope="module")
def wb():
    return WaterbombModule(**BASE)


@pytest.fixture(scope="module")
def table(wb):
    return ft.folding_table(wb, "TMSEB")


def test_the_flat_lower_surface_lies_on_the_table(table):
    for kind in ("centroid", "facet", "surface"):
        assert np.abs(_points(table, kind, "flat")[:, 2]).max() < 1e-3


def test_facet_i_stays_on_the_table_and_the_folded_surface_is_the_piece(wb, table):
    I = [r for r in table["rows"] if r["facet"] == "I"]
    assert I and max(abs(r[a + "_flat"] - r[a + "_folded"]) for r in I for a in "xyz") < 1e-3
    X, faces, _ = holes.solid(wb, "TMSEB", "E")
    S = [r for r in table["rows"] if r["kind"] == "surface"]
    assert np.abs(_points(table, "surface", "folded") - X[[r["vertex"] for r in S]]).max() < 1e-9
    assert {r["face"] for r in S} == {f for f, _, _ in refold.lower_faces(wb, X, faces)}


def test_the_midpoint_halves_the_plan_distance_of_the_centroids(table):
    C = [r for r in table["rows"] if r["kind"] == "centroid"]
    assert len(C) == 28
    for r in C:
        assert abs(r["x_mid"] - 0.5 * (r["x_flat"] + r["x_folded"])) < 1e-12
        assert abs(r["y_mid"] - 0.5 * (r["y_flat"] + r["y_folded"])) < 1e-12


def test_the_facets_are_rigid(table):
    groups = {}
    for r in table["rows"]:
        if r["kind"] == "facet":
            groups.setdefault((r["quarter"], r["facet"]), []).append(r)
    assert len(groups) == 28
    for rows in groups.values():
        P0 = np.array([[r[a + "_flat"] for a in "xyz"] for r in rows])
        P1 = np.array([[r[a + "_folded"] for a in "xyz"] for r in rows])
        d0 = np.linalg.norm(P0[:, None] - P0[None], axis=2)
        d1 = np.linalg.norm(P1[:, None] - P1[None], axis=2)
        assert np.abs(d0 - d1).max() < 1e-3 and abs(_area(P0) - _area(P1)) < 1e-6 * _area(P1) + 1e-2


def test_the_lower_surface_of_tm_is_the_crease_pattern(wb):
    T = ft.folding_table(wb, "TM")
    for state in ("flat", "folded"):
        F, S = _points(T, "facet", state), _points(T, "surface", state)
        assert max(np.linalg.norm(F - s, axis=1).min() for s in S) < 1e-6
        assert max(np.linalg.norm(S - f, axis=1).min() for f in F) < 1e-6


def test_folded_at_another_angle_moves_the_centroid_with_its_facet(wb):
    X, faces, _ = holes.solid(wb, "TMSEB", "E")
    T = ft.folding_table(wb, "TMSEB", gamma_to=1.0, piece=(X, faces))
    C = refold.facet_centroids(wb, X, faces)
    Y = refold.refold(wb, np.array([c for _, _, _, c in C]), 1.0, np.array([k for _, k, _, _ in C]),
                      np.array([s for s, _, _, _ in C]))
    got = _points(T, "centroid", "folded")
    assert max(np.linalg.norm(got - y, axis=1).min() for y in Y) < 1e-9
    assert T["gamma"] == 1.0 and T["design"]["gamma"] == wb.gamma


@pytest.mark.parametrize("part, quarters", [("V_l", {"ul", "ll"}), ("H_u", {"ul", "ur"}), ("Q_lr", {"lr"})])
def test_the_boundary_pieces_have_the_domains_of_e_in_their_quarters(wb, table, part, quarters):
    X, faces, _ = holes.solid(wb, "TMSEB", part)
    T = ft.folding_table(wb, "TMSEB", piece=(X, faces))
    E = {(r["quarter"], r["facet"]): r for r in table["rows"] if r["kind"] == "centroid"}
    C = [r for r in T["rows"] if r["kind"] == "centroid"]
    assert {r["quarter"] for r in C} == quarters and len(C) == 7 * len(quarters)
    for r in C:
        e = E[(r["quarter"], r["facet"])]
        assert all(abs(r[c] - e[c]) < 1e-6 for c in ("area", "x_flat", "y_flat", "x_folded", "y_folded", "z_folded"))
