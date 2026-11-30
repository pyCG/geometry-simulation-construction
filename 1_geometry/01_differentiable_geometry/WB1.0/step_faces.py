#!/usr/bin/env python
"""Faces of WB1.0.stp (Rhino export of the WB1.0 module: the module, four compensation pads, the
web) as planar polygons in the module frame, for the drawings and the analysis.

gmsh reads the STEP, meshes its surfaces, and every surface's triangles are merged back into one
polygon (with holes) per face; cylinders (the bolt holes) are kept as triangles of one smooth group
each and summarised by axis, centre and radius. The module frame: x, y at the centre of the web,
z = 0 at the lowest point of the module. Writes wb10_faces.json next to this file.
"""
import json
import sys
from pathlib import Path

import gmsh
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "90_Papers" / "01_JP_Design" / "nc_review"))
import make_test_setup as T                                   # noqa: E402  (merge_coplanar, face)

STP = HERE / "WB1.0.stp"
VOLUME_KIND = {1: "module", 2: "pad", 3: "pad", 4: "pad", 5: "pad", 6: "module"}


def read(mesh_max=12.0):
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.open(str(STP))
    gmsh.option.setNumber("Mesh.MeshSizeMax", mesh_max)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 24)
    gmsh.model.mesh.generate(2)
    bb = np.array(gmsh.model.getBoundingBox(3, 1)).reshape(2, 3)
    web = np.array(gmsh.model.getBoundingBox(3, 6)).reshape(2, 3)
    origin = np.array([web[:, 0].mean(), web[:, 1].mean(), bb[0, 2]])
    faces, holes, smooth = [], [], 0
    for dim, vol in gmsh.model.getEntities(3):
        kind = VOLUME_KIND[vol]
        for d2, stag in gmsh.model.getBoundary([(3, vol)], oriented=True, recursive=False):
            tag, sign = abs(stag), np.sign(stag)
            typ = gmsh.model.getType(2, tag)
            ub = gmsh.model.getParametrizationBounds(2, tag)
            n_mid = sign * np.array(gmsh.model.getNormal(tag, [0.5 * (ub[0][0] + ub[1][0]), 0.5 * (ub[0][1] + ub[1][1])]))
            ntags, coords, _ = gmsh.model.mesh.getNodes(2, tag, includeBoundary=True)
            xyz = {int(t): np.array(coords[3 * i:3 * i + 3]) - origin for i, t in enumerate(ntags)}
            etypes, etags, enodes = gmsh.model.mesh.getElements(2, tag)
            tris = []
            for et, en in zip(etypes, enodes):
                if et == 2:
                    tris += [[xyz[int(t)] for t in en[3 * i:3 * i + 3]] for i in range(len(en) // 3)]
            if typ == "Plane":
                for tri in tris:
                    P = np.array(tri)
                    n, a = T.newell(P)
                    if a < 1e-6:
                        continue
                    if np.dot(n, n_mid) < 0:
                        P = P[::-1]
                    faces.append(T.face(P, n_mid, kind, 1000 * vol + tag))
            else:                                                  # cylinders and the few B-spline faces
                smooth += 1
                for tri in tris:
                    P = np.array(tri)
                    n, a = T.newell(P)
                    if a < 1e-6:
                        continue
                    c = P.mean(0)
                    par = gmsh.model.getParametrization(2, tag, list(c + origin))
                    nn = sign * np.array(gmsh.model.getNormal(tag, par))
                    if np.dot(n, nn) < 0:
                        P = P[::-1]
                    faces.append(T.face(P, nn, kind, 1000 * vol + tag, smooth=smooth))
                if typ == "Cylinder":
                    pts, nrm = [], []
                    for u in np.linspace(ub[0][0], ub[1][0], 9):
                        for v in np.linspace(ub[0][1], ub[1][1], 5):
                            pts.append(gmsh.model.getValue(2, tag, [u, v])); nrm.append(gmsh.model.getNormal(tag, [u, v]))
                    pts, nrm = np.array(pts) - origin, np.array(nrm)
                    axis = np.linalg.svd(nrm)[2][-1]
                    if axis[2] < 0:
                        axis = -axis
                    c = pts.mean(0)
                    r = float(np.median([np.linalg.norm(np.cross(p - c, axis)) for p in pts]))
                    holes.append(dict(volume=vol, surface=tag, axis=axis.tolist(), centre=c.tolist(), radius=r,
                                      z_range=[float(pts[:, 2].min()), float(pts[:, 2].max())]))
    gmsh.finalize()
    faces = T.merge_coplanar(faces)
    return faces, holes, origin


def main():
    faces, holes, origin = read()
    out = dict(origin=origin.tolist(),
               faces=[dict(kind=f["kind"], piece=f["piece"], n=f["n"].tolist(), smooth=f["smooth"],
                           P=f["P"].tolist(), holes=[h.tolist() for h in f["holes"]]) for f in faces],
               holes=holes)
    (HERE / "wb10_faces.json").write_text(json.dumps(out))
    planar = [f for f in faces if f["smooth"] is None]
    print("faces %d (planar %d), holes %d, origin %s" % (len(faces), len(planar), len(holes), origin.round(2)))


if __name__ == "__main__":
    main()
