"""The bolt openings built into the connectivity of the catalogue pieces (pytest)."""
from collections import Counter

import numpy as np
import pytest

from waterbomb import build_module
from waterbomb.symmetric import holes

PIECES = ("E", "V_l", "H_u", "Q_ll")


def _closed_and_oriented(tris):
    edges = Counter((t[k], t[(k + 1) % 3]) for t in tris for k in range(3))
    return all(n == 1 for n in edges.values()) and all(edges[(b, a)] == 1 for a, b in edges)


@pytest.mark.parametrize("kind", ("TM", "TMS", "TMSE"))
def test_pieces_without_openings_are_closed_solids(kind):
    wb = build_module()
    for part in PIECES:
        X, faces, walls = holes.solid(wb, kind, part)
        X, tris = holes.triangles(X, faces, walls)
        assert not walls and _closed_and_oriented(tris) and holes.volume(X, tris) > 0


def test_tmseb_openings_are_closed_and_remove_their_prisms():
    wb = build_module()
    n_seg, r = 32, wb.d_b / 2.0
    for part in PIECES:
        X0, I0 = wb.catalogue_surfaces("TMSEB", part)
        X0, tris0 = holes.triangles(X0, holes.planar_faces(X0, I0))
        X, faces, walls = holes.solid(wb, "TMSEB", part, n_seg=n_seg)
        X, tris = holes.triangles(X, faces, walls)
        assert len(walls) == len(holes.hole_axes(wb, part)) and _closed_and_oriented(tris)
        # each opening removes the n-gon prism between its rings (the axes are normal to their faces)
        area = 0.5 * n_seg * r ** 2 * np.sin(2 * np.pi / n_seg)
        removed = sum(area * np.linalg.norm(X[a].mean(0) - X[b].mean(0)) for a, b in walls)
        assert abs(holes.volume(X0, tris0) - holes.volume(X, tris) - removed) < 1e-6 * holes.volume(X0, tris0)


def test_openings_lie_on_their_faces():
    wb = build_module()
    X, I = wb.catalogue_surfaces("TMSEB", "E")
    axes = holes.hole_axes(wb, "E")
    X, faces, walls = holes.drill(X, I, axes, wb.d_b / 2.0)
    for op in holes.openings(X, faces, walls, axes, wb.d_b / 2.0):
        for (f, q, n), ring in zip(op["ends"], op["rings"]):
            assert list(ring) in faces[f][1:]
            assert np.abs((X[ring] - q) @ n).max() < 1e-9


def test_an_opening_across_a_face_edge_is_refused():
    """A bolt whose opening would cross a fold of its facet: TMSEB.check_bolts
    refuses the module before any opening is drilled."""
    wb = build_module(a=150.0, b=250.0, c=86.2, gamma=0.5, e_x=10.0, e_y=10.0, h=12.0, d_b=8.0)
    with pytest.raises(ValueError, match="leaves the facet"):
        wb.compute.all()
