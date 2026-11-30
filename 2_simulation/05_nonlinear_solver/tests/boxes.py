"""Box solids and two-block meshes for the verification cases (V1 to V4 of the derivation)."""
import numpy as np

from fesolver.geometry import _merge_points, _newell
from fesolver.mesh import AssemblyMesh, mesh_solid


def box(idx, x0, x1, y0, y1, z0, z1):
    from waterbomb.symmetric.atena import Atena
    X = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0], [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], float)
    faces = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
    X, faces = _merge_points(X, faces, 1e-6)
    faces = Atena._orient_faces_outward(X, faces)
    normals = np.array([_newell(X[f]) for f in faces])
    areas = np.linalg.norm(normals, axis=1)
    normals /= areas[:, None]
    vol = sum(X[f[0]] @ np.cross(X[f[k]], X[f[k + 1]]) for f in faces for k in range(1, len(f) - 1)) / 6
    return dict(index=idx, type="box", transform=None, X=X, faces=faces, normals=normals, areas=areas,
                centroids=np.array([X[f].mean(axis=0) for f in faces]), volume=vol)


def facet_with_normal(s, n):
    return int(np.argmax(s["normals"] @ np.asarray(n, float)))


def two_blocks(A, B, la, lb):
    nA, nB = mesh_solid(A, la), mesh_solid(B, lb)
    off = len(nA[0])
    nodes = np.vstack([nA[0], nB[0]])
    tets = np.vstack([nA[1], nB[1] + off])
    ft = {(0, k): v for k, v in nA[2].items()}
    ft.update({(1, k): v + off for k, v in nB[2].items()})
    es = {(0, a, b): v for (a, b), v in nA[3].items()}
    es.update({(1, a, b): v + off for (a, b), v in nB[3].items()})
    return AssemblyMesh(nodes, np.concatenate([np.zeros(len(nA[0]), int), np.ones(len(nB[0]), int)]), tets,
                        np.concatenate([np.zeros(len(nA[1]), int), np.ones(len(nB[1]), int)]), ft, es, [A, B], la)
