"""Read the pieces of an ATENA ``.inp`` task needed to re-run it with this
solver: the ``CC3DNonLinCementitious2`` concrete, the polyhedral region
(vertices, straight curves, planar patches), the discrete reinforcement bars
(macro-joint coordinates + element groups + truss areas), and the
boundary-condition load cases (fixed curves, prescribed-displacement patches).

Used for the FLAT_MODULE_005 case of ``Cementitious2.ipynb`` against the ATENA file in
``PhD/10_Modeling/atena/FLAT_MODULE_005_1_AtenaCalculation``.  Units in that file are
SI_MN_m (force MN, length m); this reader converts to the solver's N and mm.
"""
from __future__ import annotations

import re
import numpy as np

TET10 = 11
M_TO_MM = 1000.0
MN_TO_N = 1.0e6
MPA = MN_TO_N / (M_TO_MM ** 2)        # MN/m^2 -> N/mm^2 = 1.0, stresses already MPa


def parse(path):
    """Parse the task file. Returns a dict with ``material`` (SI->MPa,mm),
    ``vertices`` {id:(x,y,z) in mm}, ``curves`` {id:(v0,v1)}, ``patches``
    [{'id':p,'loop':[signed curve ids]}], ``joints`` {id:(x,y,z) mm},
    ``bars`` [(j0,j1,group)], ``areas`` {group_geom: area mm^2}, and the
    boundary conditions ``fixed_curves`` [ids], ``pres_patches`` [ids],
    ``pres_value`` (mm, signed), ``pres_dof`` (1..3)."""
    txt = open(path, "r", errors="ignore").read()
    lines = txt.splitlines()

    # ---- material CC3DNonLinCementitious2
    mat = {}
    m = re.search(r'MATERIAL ID \d+ NAME "[^"]*" TYPE "CC3DNonLinCementitious2"(.*?);', txt, re.S)
    blk = m.group(1)
    for key in ("E", "MU", "RHO", "FT", "FC", "GF", "WD", "EXC", "BETA", "FC0", "EPS_CP",
                "FC_REDUCTION", "FIXED", "ALPHA"):
        mm = re.search(rf'\b{key}\s+(-?[0-9.Ee+-]+)', blk)
        if mm:
            mat[key] = float(mm.group(1))

    # ---- geometry: vertices, curves, patches
    vertices = {}
    for mm in re.finditer(r'^vertex\s+(\d+)\s+xyz\s+(\S+)\s+(\S+)\s+(\S+)', txt, re.M):
        i = int(mm.group(1))
        vertices[i] = np.array([float(mm.group(2)), float(mm.group(3)), float(mm.group(4))]) * M_TO_MM
    curves = {}
    for mm in re.finditer(r'^curve\s+(\d+)\s+vertex\s+(\d+)\s+(\d+)', txt, re.M):
        curves[int(mm.group(1))] = (int(mm.group(2)), int(mm.group(3)))
    patches = []
    for mm in re.finditer(r'^patch\s+(\d+)\s+normal\s+\S+\s+\S+\s+\S+\s+boundary curve\s+([-\d ]+)', txt, re.M):
        loop = [int(x) for x in mm.group(2).split()]
        patches.append(dict(id=int(mm.group(1)), loop=loop))

    # ---- reinforcement joints, bars, truss areas
    joints = {}
    mj = re.search(r'MACRO_JOINT COORDINATES(.*?)(?=\n[A-Z/]|\nMACRO_ELEMENT|\Z)', txt, re.S)
    if mj:
        for ln in mj.group(1).splitlines():
            p = ln.split()
            if len(p) == 4 and p[0].isdigit():
                joints[int(p[0])] = np.array([float(p[1]), float(p[2]), float(p[3])]) * M_TO_MM
    bars = []
    for mm in re.finditer(r'THROUGH NODES\s+(\d+)\s+(\d+)', txt):
        bars.append((int(mm.group(1)), int(mm.group(2))))
    areas = {}
    for mm in re.finditer(r'GEOMETRY ID (\d+) NAME "[^"]*" TYPE "Truss"\s*\n\s*AREA\s+(\S+)', txt):
        areas[int(mm.group(1))] = float(mm.group(2)) * (M_TO_MM ** 2)     # m^2 -> mm^2

    # ---- reinforcement stress-strain function (bilinear) -> E_r, f_y, eps_y
    reinf_law = None
    mf = re.search(r'TYPE "CCMultiLinearFunction".*?xvalues\s+([-0-9.eE ]+)\s+yvalues\s+([-0-9.eE ]+)', txt, re.S)
    if mf:
        xs = [float(x) for x in mf.group(1).split()]
        ys = [float(x) for x in mf.group(2).split()]
        reinf_law = (xs, ys)

    # ---- boundary conditions (first load case blocks with SUPPORT lines)
    fixed_curves, pres_patches, pres_value, pres_dof = [], [], None, 3
    for mm in re.finditer(r'SUPPORT SIMPLE SELECTION "\$N\$([PC])(\d+)_&T"\s+dof\s+(\d+)\s+(VALUE|const)\s+(-?[0-9.Ee+-]+)', txt):
        kind, gid, dof, how, val = mm.group(1), int(mm.group(2)), int(mm.group(3)), mm.group(4), float(mm.group(5))
        if how == "VALUE" and val != 0.0:
            pres_patches.append(gid); pres_value = val * M_TO_MM; pres_dof = dof
        elif val == 0.0:
            if kind == "C":
                fixed_curves.append(gid)
    return dict(material=mat, vertices=vertices, curves=curves, patches=patches,
                joints=joints, bars=bars, areas=areas, reinf_law=reinf_law,
                fixed_curves=sorted(set(fixed_curves)), pres_patches=sorted(set(pres_patches)),
                pres_value=pres_value, pres_dof=pres_dof)


def mesh_region(data, l_e, verbose=False, n_layers=2):
    """The polyhedron of the task as a solid (its patches the facets) meshed to ten-node tets by the swept mesher (27 Nov 2026,
    Gmsh removed: the region of FLAT_MODULE_005 is a z-monotone plate, its walls vertical): the nodes of the prescribed-displacement
    patches are those of their facets, the fixed curves those of their edges. Returns dict(nodes, tets, pres_nodes, fixed_nodes)."""
    from waterbomb.symmetric.atena import Atena
    from .mesh import mesh_assembly
    from .real_assembly import _solid
    V, C, P = data["vertices"], data["curves"], data["patches"]
    ids = sorted(V)
    at = {v: k for k, v in enumerate(ids)}
    X = np.array([V[v] for v in ids], float)
    faces = []
    for pt in P:                                     # a signed curve loop -> the loop of its start vertices
        loop = []
        for c in pt["loop"]:
            a, b = C[abs(int(c))]
            loop.append(at[a if int(c) > 0 else b])
        faces.append(loop)
    faces = Atena._orient_faces_outward(X, faces)
    s = _solid(0, "ATENA", X, faces, (np.eye(3), np.zeros(3)), "module")
    m = mesh_assembly([s], l_e, n_layers=n_layers)
    pid = {pt["id"]: k for k, pt in enumerate(P)}
    pres = [m.facet_nodes(0, pid[q]) for q in data["pres_patches"] if (0, pid[q]) in m.facet_tris]
    fixed = []
    for cid in data["fixed_curves"]:
        a, b = (at[v] for v in C[abs(int(cid))])
        key = (0, min(a, b), max(a, b))
        if key in m.edge_segs:
            fixed.append(np.unique(m.edge_segs[key]))
    cat = lambda L: np.unique(np.concatenate(L)).astype(int) if L else np.array([], dtype=int)    # noqa: E731
    return dict(nodes=np.asarray(m.nodes, float), tets=np.asarray(m.tets), pres_nodes=cat(pres), fixed_nodes=cat(fixed))


def reinf_law_moduli(data):
    """Initial modulus, yield stress and yield strain from the bilinear law."""
    xs, ys = data["reinf_law"]
    E_r = ys[1] / xs[1] * MPA
    f_y = ys[1] * MPA
    eps_y = xs[1]
    return E_r, f_y, eps_y
