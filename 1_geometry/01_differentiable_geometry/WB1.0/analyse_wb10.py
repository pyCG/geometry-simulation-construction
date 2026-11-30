#!/usr/bin/env python
"""Parameters of the WB1.0 module from WB1.0.stp (faces of step_faces.py), read on the lower
facets, the design surface: the bottom faces meet along the crease lines, the 15 mm of the sheet
lie above them normal to every facet, the 8 mm compensation pads on the lateral quads and the
web in the valley on top. Writes wb10_parameters.json and prints the table of README.md.

Conventions of the package (waterbomb.symmetric): the module frame has x along the mountain
ridge, y across, z up, the origin at the middle of the central valley crease; the upper-right
quarter is the reference. Nodes: C_i = (e_x, 0, 0) end of the central crease, V = C_i + c (sin g,
0, cos g) end of the diagonal valley fold (g measured from the vertical), M = V + (a + e_x, 0, 0)
end of the ridge, U = (a + e_x, y_folded, z_folded) and H = (0, y_folded, z_folded) the outer
corner and the middle of the outer edge, with b = |H|.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
d = json.loads((HERE / "wb10_faces.json").read_text())
faces = [f for f in d["faces"] if f["smooth"] is None]


def face(tag):
    f = next(f for f in faces if f["piece"] == tag)
    return np.array(f["P"]), np.array(f["n"])


def nearest(P, target):
    return P[np.argmin(np.linalg.norm(P - target, axis=1))]


# the design surface of the upper-right quarter: the top trapezoid (face 19) and the lateral quad (face 21) below
P19, n19 = face(1019)
P21, n21 = face(1021)
C_i = nearest(P19, [70, 0, 0])
U = nearest(P19, [320, 380, 135])
H = np.array([0.0, U[1], U[2]])
V = nearest(P21, [160, 0, 135])
M = nearest(P21, [480, 0, 135])
Q = nearest(P21, [410, 380, 0])                         # inner corner of the outer short edge
e_x = float(C_i[0])
c = float(np.linalg.norm(V - C_i))
gamma = float(np.arctan2(V[0] - C_i[0], V[2] - C_i[2]))      # from the vertical
a = float(M[0] - V[0] - e_x)
y_f, z_f = float(U[1]), float(U[2])
b = float(np.linalg.norm(H))
cg, sg = np.cos(gamma), np.sin(gamma)
z_f_rule = a * (1 - sg) / cg
theta = 2 * np.arctan2(z_f - c * cg, y_f)
ridge_fold = 2 * np.degrees(np.arctan2(abs(n21[1]), abs(n21[2])))   # the paper's gamma: the dihedral at the mountain ridge
# the sheet: normal distance between the parallel top and bottom faces
P33, _ = face(1033)
t_sheet = float(abs(np.dot(P33[0] - V, n21)))
# pads: thickness and which facet
pads = [f for f in d["faces"] if f["kind"] == "pad" and f["smooth"] is None]
vol3 = [f for f in pads if f["piece"] // 1000 == 3]
big = sorted(vol3, key=lambda f: -len(f["P"]))
planes = [(np.array(f["n"]), np.array(f["P"])[0]) for f in big[:2]]
t_pad = float(abs(np.dot(planes[0][1] - planes[1][1], planes[0][0])))
# the web
Pw = np.vstack([np.array(f["P"]) for f in d["faces"] if f["piece"] // 1000 == 6 and f["smooth"] is None])
web = dict(length=round(float(Pw[:, 0].max() - Pw[:, 0].min()), 1), thickness=round(float(Pw[:, 1].max() - Pw[:, 1].min()), 1),
           z=[round(float(Pw[:, 2].min()), 1), round(float(Pw[:, 2].max()), 1)])
# the holes of the upper-right quarter on the design surface
holes = [h for h in d["holes"] if h["volume"] == 1 and h["radius"] > 5 and h["centre"][0] > 0 and h["centre"][1] > 0]
cent = [np.array(h["centre"]) for h in holes]
used, merged = set(), []
for i, c0 in enumerate(cent):
    if i in used:
        continue
    j = min((k for k in range(len(cent)) if k != i and k not in used), key=lambda k: np.linalg.norm(cent[k] - c0))
    used |= {i, j}
    merged.append((0.5 * (c0 + cent[j]), np.array(holes[i]["axis"]), 2 * holes[i]["radius"]))


def on_plane(cm, ax, p0, n):
    t = np.dot(p0 - cm, n) / np.dot(ax, n)
    return cm + t * ax


def dist_line(p, q0, q1):
    dq = q1 - q0
    return float(np.linalg.norm(np.cross(p - q0, dq)) / np.linalg.norm(dq))


hole_rows = []
for cm, ax, dia in sorted(merged, key=lambda m: m[0][0]):
    if ax[1] < 0:                                      # on the top trapezoid f0
        p = on_plane(cm, ax, C_i, n19)
        row = dict(facet="top trapezoid", centre=p.round(2).tolist(), diameter=round(dia, 2),
                   to_central_crease=round(dist_line(p, np.array([-e_x, 0, 0]), C_i), 1),
                   to_diagonal_fold=round(dist_line(p, C_i, U), 1), to_outer_edge=round(dist_line(p, U, U * [-1, 1, 1]), 1))
    else:                                              # on the lateral quad f3
        p = on_plane(cm, ax, V, n21)
        row = dict(facet="lateral quad", centre=p.round(2).tolist(), diameter=round(dia, 2),
                   to_ridge=round(dist_line(p, V, M), 1), to_diagonal_fold=round(dist_line(p, V, Q), 1),
                   to_outer_edge=round(dist_line(p, Q, np.array([M[0], Q[1], Q[2]])), 1),
                   to_module_end=round(dist_line(p, M, np.array([M[0], Q[1], Q[2]])), 1))
    hole_rows.append(row)
# the neighbour: the module turned by 180 deg about z and shifted by s, its two holes on the top trapezoid onto
# this module's two holes on the lateral quad (the axes coincide, the bottom surfaces t_sheet + t_pad apart)
A, B = [np.array(r["centre"]) for r in hole_rows if r["facet"] == "top trapezoid"]
Cc, D = [np.array(r["centre"]) for r in hole_rows if r["facet"] == "lateral quad"]
nrm = -n21 / np.linalg.norm(n21)                       # up through the lateral quad
rot = lambda p: np.array([-p[0], -p[1], p[2]])         # the neighbour turned by 180 deg about z
s1 = Cc + (t_sheet + t_pad) * nrm - rot(B)
s2 = D + (t_sheet + t_pad) * nrm - rot(A)
s = 0.5 * (s1 + s2)

out = dict(
    source="WB1.0.stp (Rhino 8, 2026-10-24), lower facets = design surface, frame of the package, ur quarter",
    a=round(a, 2), b=round(b, 2), c=round(c, 2), e_x=round(e_x, 2), e_y=0.0, gamma=round(gamma, 4),
    gamma_deg=round(np.degrees(gamma), 2), ridge_fold_angle_deg=round(float(ridge_fold), 2),
    h=round(t_sheet, 2), thickness="normal to the facets", t_pad=round(t_pad, 2), pads="on the four lateral quads, top side",
    web=web, nodes=dict(C_i=C_i.round(2).tolist(), V=V.round(2).tolist(), M=M.round(2).tolist(), U=U.round(2).tolist(),
                        H=H.round(2).tolist()),
    y_folded=round(y_f, 2), z_folded=round(z_f, 2), z_folded_rule=round(float(z_f_rule), 2), theta=round(float(theta), 5),
    L=dict(x=round(float(2 * M[0]), 1), y_design=round(2 * y_f, 1), y_bbox=771.3, z=round(float(z_f + t_sheet), 1)),
    holes_ur=hole_rows, neighbour=dict(rotation="180 deg about z", s=s.round(2).tolist(),
                                       s_from_pairs=[s1.round(2).tolist(), s2.round(2).tolist()]),
)
(HERE / "wb10_parameters.json").write_text(json.dumps(out, indent=1))
for k in ("a", "b", "c", "e_x", "gamma", "gamma_deg", "ridge_fold_angle_deg", "h", "t_pad", "y_folded", "z_folded", "z_folded_rule", "theta", "L", "web"):
    print("%-22s %s" % (k, out[k]))
for r in hole_rows:
    print("hole", r)
print("neighbour s", out["neighbour"]["s"], "from the two pairs", out["neighbour"]["s_from_pairs"])
