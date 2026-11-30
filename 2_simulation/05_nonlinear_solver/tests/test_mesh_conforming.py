"""Touching bodies on the swept mesher (Gmsh, and with it the fragment that made the bodies share the nodes of a common surface,
was removed on 27 Nov 2026): every body is meshed on its own and conforming inside, the bodies are joined by node-to-surface interface
rows (every node of the slave facet on the master facet under it), and bodies that overlap are refused."""
import numpy as np
import pytest

from boxes import box, facet_with_normal
from fesolver.mesh import check_conforming, mesh_assembly


def _stack(dz=0.0):
    A, B = box(0, 0, 40, 0, 40, 0, 20), box(1, 10, 55, 5, 35, 20 + dz, 35 + dz)     # B half on A, partly beyond its edge
    return A, B


def test_touching_bodies_are_conforming_inside_and_exact_in_volume():
    A, B = _stack()
    mesh = mesh_assembly([A, B], 8.0)
    check_conforming(mesh)                                                     # inside each body: no hanging node
    X = mesh.nodes
    vol = sum(abs(np.einsum("ti,ti->t", Xt[:, 1] - Xt[:, 0], np.cross(Xt[:, 2] - Xt[:, 0], Xt[:, 3] - Xt[:, 0]))).sum() / 6
              for Xt in [X[mesh.tets[mesh.tet_module == m][:, :4]] for m in (0, 1)])
    assert np.isclose(vol, 40 * 40 * 20 + 45 * 30 * 15, rtol=1e-9)
    top, bot = mesh.facet_nodes(0, facet_with_normal(A, [0, 0, 1])), mesh.facet_nodes(1, facet_with_normal(B, [0, 0, -1]))
    assert set(mesh.node_module[top]) == {0} and set(mesh.node_module[bot]) == {1}   # two bodies, two node sets


def test_overlapping_bodies_are_refused():
    A, B = _stack(dz=-1.0)
    with pytest.raises(ValueError, match="overlap"):
        mesh_assembly([A, B], 8.0)


def test_node_to_surface_interface_rows():
    """The bonded node-to-surface tie of the common face (constraints.interface_rows): every node of B's underside that lies over A is
    written by the six-node triangle of A's top under it, the weights summing to one; the nodes of B beyond A's edge stay free."""
    from fesolver.constraints import interface_rows
    from fesolver.geometry import touching_facets
    A, B = _stack()
    mesh = mesh_assembly([A, B], 8.0)
    by_index = {0: A, 1: B}
    pair = next(p for p in touching_facets([A, B]))
    rows, info = interface_rows(mesh, by_index, pair, "nts")
    X = mesh.nodes
    slaves = sorted({d // 3 for d in rows})
    assert len(slaves) > 20
    assert all(X[s, 0] <= 40 + 1e-6 and abs(X[s, 2] - 20) < 1e-9 for s in slaves)  # on A's top, inside its edge
    for d, w in list(rows.items())[:30]:
        assert abs(sum(w.values()) - 1.0) < 1e-9                                       # a partition of unity of the master face
