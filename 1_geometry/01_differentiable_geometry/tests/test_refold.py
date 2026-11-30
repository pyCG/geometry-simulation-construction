"""Refolding a piece by the facet-wise maps, and the rovings around the bolt openings (pytest)."""
from collections import Counter

import numpy as np
import pytest

from waterbomb import WaterbombModule, build_module
from waterbomb.symmetric import holes, refold

# the flat slab with the bolt offsets that keep every bolt on its facet (web_checks.BOLTS, TMSEB.check_bolts)
BASE = dict(a=162.39, b=400.13, c=103.44, e_x=25.0, e_y=20.0, gamma=0.6064, h=15.0, d1=35.0, d2=5.0)


def _closed_and_oriented(tris):
    edges = Counter((t[k], t[(k + 1) % 3]) for t in tris for k in range(3))
    return all(n == 1 for n in edges.values()) and all(edges[(b, a)] == 1 for a, b in edges)


@pytest.mark.parametrize("kind", ("TM", "TMS", "TMSE", "TMSEB"))
def test_refold_is_the_identity_at_gamma_and_keeps_the_piece_closed(kind):
    wb = WaterbombModule(d_b=10.0, **BASE)
    X, faces, walls = holes.solid(wb, kind, "E")
    facet, signs = refold.assign(wb, X)
    assert np.abs(refold.refold(wb, X, wb.gamma, facet, signs) - X).max() < 1e-9
    _, tris = holes.triangles(X, faces, walls)
    for gamma in (0.45, 1.0, np.pi / 2):
        Y = refold.refold(wb, X, gamma, facet, signs)
        assert _closed_and_oriented(tris) and holes.volume(Y, tris) > 0


def test_refolded_tm_is_the_tm_built_at_the_new_angle():
    wb = WaterbombModule(**BASE)
    X, _ = wb.catalogue_surfaces("TM", "E")
    for gamma in (0.9, 1.2):
        Y = refold.refold(wb, X, gamma)
        Z = np.asarray(WaterbombModule(**dict(BASE, gamma=gamma)).catalogue_surfaces("TM", "E")[0], float)
        assert max(np.linalg.norm(Z - y, axis=1).min() for y in Y) < 1e-9


def test_flat_state_is_a_slab_of_thickness_h():
    wb = WaterbombModule(**BASE)
    X, _ = wb.catalogue_surfaces("TMSE", "E")
    Y = refold.refold(wb, X, np.pi / 2)
    assert abs(Y[:, 2].min()) < 1e-3 and abs(Y[:, 2].max() - wb.h) < 1e-3


def test_facet_domains_of_tm_are_the_ztm_facets():
    wb = WaterbombModule(**BASE)
    X, faces, _ = holes.solid(wb, "TM", "E")
    domains = refold.facet_centroids(wb, X, faces)
    from waterbomb.symmetric.mapping import polygon_area
    Z = np.asarray(wb.X_ur_ZTM, float)
    assert len(domains) == 4 * len(wb.I_ur_SURFACES_ZTM)
    for signs, k, area, _ in domains:
        assert abs(area - polygon_area(Z[wb.I_ur_SURFACES_ZTM[k]])) < 1e-6 * area


@pytest.mark.parametrize("d_b, c_reinf, layers", [(8.0, 0.0, [7.5]), (10.0, 0.0, [7.5]), (8.0, 2.0, [7.5]),
                                                   (8.0, 0.0, [3.0, 12.0])])
def test_rovings_stop_at_the_bolt_openings(d_b, c_reinf, layers):
    wb = WaterbombModule(d_b=d_b, c_reinf=c_reinf, layers=layers, **BASE)
    R = wb.catalogue_reinforcement("TMSEB", "E", "folded")
    P = np.vstack([np.asarray(v[d][0], float) for v in R.values() for d in ("warp", "weft")])
    nearest = np.inf
    for p0, p1 in holes.hole_axes(wb, "E"):
        u = (p1 - p0) / np.linalg.norm(p1 - p0)
        w = P - p0
        nearest = min(nearest, np.linalg.norm(w - np.outer(w @ u, u), axis=1).min())
    assert nearest >= d_b / 2 - 1e-6


def test_refold_of_the_design_record_module():
    wb = build_module()
    X, faces, walls = holes.solid(wb, "TMSEB", "E")
    Y = refold.refold(wb, X, 1.2)
    assert np.isfinite(Y).all() and Y.shape == X.shape
