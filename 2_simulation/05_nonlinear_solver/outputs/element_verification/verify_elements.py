"""Verification of the element formulations of fesolver (27 Nov 2026): TET10, Hex20R, Hex20, Hex20W, Hex27, Hex27W.

Every check calls the solver's own routines (shape functions, Jacobians, element and global stiffness, Gauss-point strains and
stresses, consistent surface loads); nothing of fesolver is edited.  One local helper: ``tet10_ke`` (the element matrices of
elements.stiffness without the sparse assembly, for the timing), and ``tet10_detJ`` (the isoparametric det J of a TET10 at its
Gauss points; the solver itself takes the affine J of the four corners, elements.jacobians).

Elements (the name the logs and the mesh study use):
    TET10   ten-node tetrahedron, 4-point rule (elements.py)
    Hex20R  twenty-node serendipity hexahedron, 2x2x2 Gauss (hex20.py, n_gauss=2, the default of the swept mesh)
    Hex20   the same element, 3x3x3 Gauss (n_gauss=3)
    Hex20W  Hex20R with the face 2-3-7-6 collapsed to the edge 2=3 / 6=7, as swept_mesh builds a wedge at a sharp tip (tips
            "wedge"): repeated node indices in the connectivity, corners 2=3 (with mid node 10), 6=7 (with 14) and the vertical
            mid nodes 18=19; the repeated dofs are summed by the assembly
    Hex27   twenty-seven-node Lagrange hexahedron, 3x3x3 Gauss (hex27.py)
    Hex27W  Hex27 on the same wedge, upgraded as swept_mesh._upgrade_part_hex27 does: the centre of the collapsed face is a node
            of its own, coincident with the mid node 18=19

Cases: (a) the reference element (unit cube, unit prism, unit right tetrahedron), (b) the element distorted (corners moved by up
to 15 % of the edge, mid nodes on the straight-edge midpoints) and curved (Hex: every mid-edge node moved by up to 10 % of the
edge), (c) patches: a 2x2x2 lattice with the interior and face nodes moved (box faces kept plane), 2x2x1 and 4x1x1 lattices, the
7-element cube patch of MacNeal & Harder (1985) for the hexahedra, a fan (four wedges at the tip, swept_mesh._wedge_fan) and a
prism patch (every quad split into two wedges) for the wedges, the Kuhn split (6 tets per cube) for TET10.

Run (from PhD/10_Modeling):
    ../../Parametrization/bin/python outputs/element_verification/verify_elements.py [--quick]
writes outputs/element_verification/element_verification.json and element_verification.md.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from itertools import permutations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]                                            # PhD/10_Modeling
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fesolver import elements as el                               # noqa: E402
from fesolver import hex20 as hx                                  # noqa: E402
from fesolver import hex27 as h27                                 # noqa: E402
from fesolver import mesh_quality as mq                           # noqa: E402

E0, NU0 = 30000.0, 0.2                                            # MPa, -
ZERO_TOL = 1e-8                                                   # eigenvalue counted zero below ZERO_TOL * lambda_max
SEED = 20261127
#: the 8 interior nodes of the MacNeal-Harder (1985) 3-D patch in the unit cube, in the VTK corner order of the inner hexahedron
MH_INNER = np.array([[0.249, 0.342, 0.192], [0.826, 0.288, 0.288], [0.850, 0.649, 0.263], [0.273, 0.750, 0.230],
                     [0.320, 0.186, 0.643], [0.677, 0.305, 0.683], [0.788, 0.693, 0.644], [0.165, 0.745, 0.702]])
#: the linear displacement field of the patch test u = A x + b (strain and rotation in every component)
A_PATCH = np.array([[1.0e-3, 2.0e-4, -3.0e-4], [5.0e-4, -2.0e-3, 1.0e-4], [-1.0e-4, 3.0e-4, 1.5e-3]])
B_PATCH = np.array([1.0e-3, -2.0e-3, 5.0e-4])
#: the constant stress of the force patch test, Voigt xx yy zz xy yz zx (MPa)
SIG_PATCH = np.array([1.0, -0.5, 0.3, 0.4, -0.2, 0.25])
TET_FACES = ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))
_TET_MID = {frozenset(p): 4 + k for k, p in enumerate(el.MID)}


def hms(t):
    t = int(round(t))
    return f"{t // 3600}h{(t % 3600) // 60:02d}m{t % 60:02d}s"


# ─── kinds: the solver routines per element ─────────────────────────────────────────────────────────────────────────

KINDS = {
    "TET10": dict(family="tet", ng=None, wedge=False),
    "Hex20R": dict(family="hex20", ng=2, wedge=False),
    "Hex20": dict(family="hex20", ng=3, wedge=False),
    "Hex20W": dict(family="hex20", ng=2, wedge=True),
    "Hex27": dict(family="hex27", ng=3, wedge=False),
    "Hex27W": dict(family="hex27", ng=3, wedge=True),
}


def K_global(kind, X, T, E=E0, nu=NU0):
    k = KINDS[kind]
    if k["family"] == "tet":
        return el.stiffness(X, T, E, nu).tocsr()
    if k["family"] == "hex20":
        return hx.stiffness(X, T, E, nu, n_gauss=k["ng"])
    return h27.stiffness(X, T, E, nu, n_gauss=k["ng"])


def gp_stress(kind, X, T, u, E=E0, nu=NU0):
    k = KINDS[kind]
    if k["family"] == "tet":
        return el.gauss_stresses(X, T, u, E, nu)
    if k["family"] == "hex20":
        return hx.gauss_stress(X, T, u, E, nu, n_gauss=k["ng"])
    return h27.gauss_stress(X, T, u, E, nu, n_gauss=k["ng"])


def gp_strain(kind, X, T, u):
    k = KINDS[kind]
    if k["family"] == "tet":
        return el.gauss_strains(X, T, u)
    if k["family"] == "hex20":
        return hx.gauss_strain(X, T, u, n_gauss=k["ng"])
    return h27.gauss_strain(X, T, u, n_gauss=k["ng"])


def mod(kind):
    return {"hex20": hx, "hex27": h27}.get(KINDS[kind]["family"])


def rule(kind):
    """Gauss points and dN/dxi at them, the element's own rule."""
    k = KINDS[kind]
    if k["family"] == "tet":
        return el.GP, np.array([el.tet10_dN(x) for x in el.GP])
    P, _, dN = mod(kind)._rule(k["ng"])
    return P, dN


def shape(kind, xi):
    if KINDS[kind]["family"] == "tet":
        return np.array([el.tet10_N(x) for x in xi]), np.array([el.tet10_dN(x) for x in xi])
    return mod(kind).shape(xi)


def nat(kind):
    """Parent coordinates of the nodes (TET10: (zeta_1, zeta_2, zeta_3))."""
    if KINDS[kind]["family"] == "tet":
        c = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
        return np.vstack([c, [0.5 * (c[a] + c[b]) for a, b in el.MID]])
    return mod(kind).NAT


# ─── mesh builders (corners -> quadratic elements, as the meshers number them) ──────────────────────────────────────

class _Nodes:
    def __init__(self):
        self.ids, self.X = {}, []

    def corner(self, p):
        key = tuple(np.round(np.asarray(p, float), 9) + 0.0)
        if key not in self.ids:
            self.ids[key] = len(self.X)
            self.X.append(np.asarray(p, float))
        return self.ids[key]

    def keyed(self, key, p):
        if key not in self.ids:
            self.ids[key] = len(self.X)
            self.X.append(np.asarray(p, float))
        return self.ids[key]


def build_hex(corners, element="HEX20"):
    """Hex20 (or Hex27) mesh of hexahedra given by their 8 corner points (E, 8, 3), VTK order: coincident corners are one
    node (a collapsed edge: a wedge), a mid-edge node is the midpoint of its two corners and the corner itself on a
    collapsed edge (swept_mesh.mesh_solid_swept); Hex27 adds the face and body centres as swept_mesh._upgrade_part_hex27."""
    nd = _Nodes()
    T = []
    for c8 in np.asarray(corners, float):
        K = [nd.corner(p) for p in c8]
        e = list(K)
        for a, b in hx.EDGES:
            ka, kb = K[a], K[b]
            e.append(ka if ka == kb else nd.keyed(("m", min(ka, kb), max(ka, kb)), 0.5 * (nd.X[ka] + nd.X[kb])))
        T.append(e)
    X, T = np.array(nd.X), np.array(T)
    return upgrade27(X, T) if element == "HEX27" else (X, T)


def upgrade27(X, T):
    """Face centres (Quad8 at (0, 0): 0.5 sum mids - 0.25 sum corners, one node per sorted corner set, so the collapsed face
    of a wedge gets a node of its own) and the body centre, as swept_mesh._upgrade_part_hex27."""
    order = (5, 3, 2, 4, 0, 1)
    X = list(X)
    fc = {}
    H = np.empty((len(T), 27), dtype=int)
    H[:, :20] = T
    for t, h in enumerate(T):
        for slot, f in enumerate(order):
            F = hx.FACES[f]
            key = tuple(sorted(int(h[F[i]]) for i in range(4)))
            if key not in fc:
                fc[key] = len(X)
                X.append(0.5 * sum(X[h[F[4 + i]]] for i in range(4)) - 0.25 * sum(X[h[F[i]]] for i in range(4)))
            H[t, 20 + slot] = fc[key]
        H[t, 26] = len(X)
        X.append(0.25 * sum(X[h[i]] for i in range(8, 20)) - 0.25 * sum(X[h[i]] for i in range(8)))
    return np.array(X), H


def build_tet(corners):
    """TET10 mesh of tetrahedra given by their 4 corners (E, 4, 3); a negative one is turned (corners 1 <-> 2)."""
    nd = _Nodes()
    T = []
    for c4 in np.asarray(corners, float):
        if np.linalg.det(np.array([c4[1] - c4[0], c4[2] - c4[0], c4[3] - c4[0]])) < 0:
            c4 = c4[[0, 2, 1, 3]]
        K = [nd.corner(p) for p in c4]
        T.append(K + [nd.keyed(("m", min(K[a], K[b]), max(K[a], K[b])), 0.5 * (nd.X[K[a]] + nd.X[K[b]])) for a, b in el.MID])
    return np.array(nd.X), np.array(T)


def lattice(n, L, rng=None, amp=0.0):
    """Corner lattice (n+1)^3 points of the box [0, L]: every coordinate not on the box's min / max plane of its direction
    moved by up to amp * h (the box faces stay plane)."""
    n, L = np.asarray(n), np.asarray(L, float)
    h = L / n
    g = np.stack(np.meshgrid(*[np.arange(k + 1) for k in n], indexing="ij"), axis=-1).astype(float) * h
    if rng is not None and amp > 0:
        idx = np.stack(np.meshgrid(*[np.arange(k + 1) for k in n], indexing="ij"), axis=-1)
        free = (idx > 0) & (idx < n)
        g = g + free * rng.uniform(-1, 1, g.shape) * amp * h
    return g


def hex_cells(g):
    off = ((hx.NAT[:8] + 1) / 2).astype(int)
    n = np.array(g.shape[:3]) - 1
    return np.array([[g[i + a, j + b, k + c] for a, b, c in off] for i in range(n[0]) for j in range(n[1]) for k in range(n[2])])


def prism_cells(g):
    """Every lattice cell's bottom quad split along its diagonal into two triangles, each a hexahedron with corners 2 = 3
    (and 6 = 7): the wedges of swept_mesh."""
    out = []
    for c in hex_cells(g):
        b, t = c[:4], c[4:]
        for tri in ((0, 1, 2), (0, 2, 3)):
            q = list(tri) + [tri[2]]
            out.append(np.vstack([b[q], t[q]]))
    return np.array(out)


def fan_cells(g):
    """The lattice mapped onto a triangle whose top side y = L_y collapses to the tip x = L_x / 2 (swept_mesh._wedge_fan):
    the last row of cells are wedges [a, b, tip, tip]."""
    Lx, Ly = g[-1, 0, 0, 0], g[0, -1, 0, 1]
    m = g.copy()
    m[..., 0] = 0.5 * Lx + (g[..., 0] - 0.5 * Lx) * (1.0 - g[..., 1] / Ly)
    m[:, -1] = m[(len(m) - 1) // 2, -1][None]                         # the top row is one column of tip nodes
    return hex_cells(m)


def kuhn_cells(g):
    """Every lattice cell split into 6 tetrahedra along its main diagonal (conforming between cells)."""
    out = []
    n = np.array(g.shape[:3]) - 1
    for i in range(n[0]):
        for j in range(n[1]):
            for k in range(n[2]):
                for p in permutations(range(3)):
                    v = np.zeros(3, int)
                    path = [v.copy()]
                    for d in p:
                        v[d] += 1
                        path.append(v.copy())
                    out.append([g[i + q[0], j + q[1], k + q[2]] for q in path])
    return np.array(out)


def mh_cells():
    """The 7 hexahedra of the MacNeal-Harder cube patch: the inner hexahedron and one per face of the unit cube."""
    outer = (hx.NAT[:8] + 1) / 2
    cells = [MH_INNER]
    for F in hx.FACES:                                            # wound outward: inner face at the bottom, outer at the top
        f = F[:4]
        cells.append(np.vstack([MH_INNER[f], outer[f]]))
    return np.array(cells)


def mesh_of(kind, cells):
    k = KINDS[kind]
    if k["family"] == "tet":
        return build_tet(cells)
    return build_hex(cells, "HEX27" if k["family"] == "hex27" else "HEX20")


def cells_for(kind, n, L, rng=None, amp=0.0, layout=None):
    g = lattice(n, L, rng, amp)
    if KINDS[kind]["family"] == "tet":
        return kuhn_cells(g)
    if KINDS[kind]["wedge"]:
        return fan_cells(g) if layout == "fan" else prism_cells(g)
    return hex_cells(g)


# ─── boundary of a mesh ─────────────────────────────────────────────────────────────────────────────────────────────

def boundary_faces(kind, X, T):
    """Faces met once (node lists in the element's face order, wound outward) and the element of each; collapsed faces
    of wedges (fewer than three distinct corners) are left out."""
    k = KINDS[kind]
    seen = {}
    if k["family"] == "tet":
        for e, t in enumerate(T):
            for f in TET_FACES:
                opp = ({0, 1, 2, 3} - set(f)).pop()
                c = [t[i] for i in f]
                tri = c + [t[_TET_MID[frozenset((f[0], f[1]))]], t[_TET_MID[frozenset((f[1], f[2]))]],
                           t[_TET_MID[frozenset((f[2], f[0]))]]]
                n = np.cross(X[c[1]] - X[c[0]], X[c[2]] - X[c[0]])
                if n @ (X[c[0]] - X[t[opp]]) < 0:
                    tri = [tri[0], tri[2], tri[1], tri[5], tri[4], tri[3]]
                seen.setdefault(frozenset(c), []).append((e, tri))
    else:
        F = h27.FACES if k["family"] == "hex27" else hx.FACES
        for e, h in enumerate(T):
            for f in F:
                c = frozenset(int(h[i]) for i in f[:4])
                if len(c) < 3:
                    continue
                seen.setdefault(c, []).append((e, [int(h[i]) for i in f]))
    return [v[0] for v in seen.values() if len(v) == 1]


def boundary_nodes(kind, X, T):
    b = set()
    for _, f in boundary_faces(kind, X, T):
        b.update(f)
    return np.array(sorted(b))


def traction_load(kind, X, T, faces, sig):
    """Consistent nodal forces of the traction sigma n on the given boundary faces (constant normal per plane face),
    with the solver's own face loads."""
    f = np.zeros(3 * len(X))
    S = np.array([[sig[0], sig[3], sig[5]], [sig[3], sig[1], sig[4]], [sig[5], sig[4], sig[2]]])
    fam = KINDS[kind]["family"]
    for e, q in faces:
        q = np.array([q])
        if fam == "tet":
            c = X[q[0, :3]]
            n = np.cross(c[1] - c[0], c[2] - c[0])
            n /= np.linalg.norm(n)
            el.facet_traction(X, q, S @ n, f)
        else:
            m = mod(kind)
            n = (hx.quad8_normals if fam == "hex20" else h27.quad9_normals)(X, q)[0]
            cen = X[T[e]].mean(axis=0)
            if n @ (X[q[0]].mean(axis=0) - cen) < 0:
                n = -n
            m.surface_traction(X, q, S @ n, f)
    return f


# ─── single-element checks ──────────────────────────────────────────────────────────────────────────────────────────

def ref_corners(kind, rng=None, amp=0.0):
    """Corners of the reference element (edge 1): unit right tetrahedron, unit cube, or the unit cube with the corners 2, 3
    (and 6, 7) on their midpoint (a prism); amp > 0 moves every distinct corner by up to amp * edge."""
    if KINDS[kind]["family"] == "tet":
        c = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    else:
        c = (hx.NAT[:8] + 1) / 2
        if KINDS[kind]["wedge"]:
            c[2] = c[3] = 0.5 * (c[2] + c[3])
            c[6] = c[7] = 0.5 * (c[6] + c[7])
    if rng is not None and amp > 0:
        _, inv = np.unique(np.round(c, 12), axis=0, return_inverse=True)
        d = rng.uniform(-1, 1, (inv.max() + 1, 3)) * amp
        c = c + d[inv.ravel()]
    return c[None]


def single(kind, case, rng):
    """(X, T) of one element: case "reference", "distorted" or "curved" (Hex: every non-collapsed mid-edge node moved by up to
    0.1 edge after the distortion; the Hex27 face and body centres follow the curved Hex20 map)."""
    amp = 0.0 if case == "reference" else 0.15
    c = ref_corners(kind, rng, amp)
    if KINDS[kind]["family"] == "tet":
        X, T = build_tet(c)
        if case == "curved":
            X[T[0, 4:]] += rng.uniform(-1, 1, (6, 3)) * 0.1
        return X, T
    X, T = build_hex(c, "HEX20")
    if case == "curved":
        mids = np.setdiff1d(np.unique(T[0, 8:]), T[0, :8])
        X[mids] += rng.uniform(-1, 1, (len(mids), 3)) * 0.1
    if KINDS[kind]["family"] == "hex27":
        X, T = upgrade27(X, T)
    return X, T


def tet10_detJ(X, T, pts):
    """Isoparametric det J of TET10 at parent points (local helper; the solver uses the affine corner J)."""
    dN = np.array([el.tet10_dN(x) for x in pts])
    return np.linalg.det(np.einsum("tai,gaj->tgij", X[T], dN))


def detJ_gp(kind, X, T):
    if KINDS[kind]["family"] == "tet":
        return tet10_detJ(X, T, el.GP)
    _, dN = rule(kind)
    return np.linalg.det(mod(kind).jacobians(X, T, dN))


def scaled_jac(kind, X, T):
    """Knupp's scaled Jacobian, corners and Gauss points (min, mean; nan = a collapsed corner, left out, counted)."""
    if KINDS[kind]["family"] == "tet":
        cor = mq.tet_scaled_jacobian(X, T)                                       # the solver's: min over the 4 corners
        J = np.einsum("tai,gaj->tgij", X[T], np.array([el.tet10_dN(x) for x in el.GP]))
        gp = np.linalg.det(J) / np.linalg.norm(J, axis=2).prod(axis=2)
        return dict(corners_min=float(cor.min()), corners_mean=float(cor.mean()), corners_nan=0,
                    gauss_min=float(gp.min()), gauss_mean=float(gp.mean()),
                    note="corners: mesh_quality.tet_scaled_jacobian (min of 4 corners, sqrt 2 scaled); Gauss: det J / prod |J_i| of the parametric columns (1 at the right-angle reference)")
    m = mod(kind)
    sc = m.scaled_jacobian(X, T, "corners")
    P, dN = rule(kind)
    J = m.jacobians(X, T, dN)
    sg = np.linalg.det(J) / np.linalg.norm(J, axis=2).prod(axis=2)
    ok = np.isfinite(sc)
    return dict(corners_min=float(sc[ok].min()), corners_mean=float(sc[ok].mean()), corners_nan=int((~ok).sum()),
                gauss_min=float(sg.min()), gauss_mean=float(sg.mean()))


def mesh_quality_metric(kind, X, T):
    """fesolver/mesh_quality.element_quality on a one-mesh namespace (Hex: swept_mesh.quality, the min over corners and the
    27 Gauss points, collapsed corners left out; TET10: the corner scaled Jacobian)."""
    try:
        m = SimpleNamespace(nodes=X, hexes=T, tets=T, element={"tet": "TET10", "hex20": "HEX20", "hex27": "HEX27"}[KINDS[kind]["family"]])
        _, q, _ = mq.element_quality(m)
        return float(np.min(q))
    except Exception as exc:                                                     # swept_mesh is being edited elsewhere
        return f"unavailable: {type(exc).__name__}: {exc}"


def collapse_P(T_e, n_nodes):
    """(slots, nodes) matrix: N_node = sum of the N of its slots (a repeated index is one node)."""
    P = np.zeros((len(T_e), n_nodes))
    P[np.arange(len(T_e)), T_e] = 1.0
    return P


def shape_checks(kind, X, T, rng, n=200):
    """Partition of unity, linear completeness in the parent space (sum N xi_a = xi), the geometric map against the
    trilinear (affine for TET10) map of the corners, physical gradient completeness (sum dN/dx (x) x_a = I), quadratic
    completeness in the parent space, dN against central differences of N."""
    fam = KINDS[kind]["family"]
    if fam == "tet":
        z = rng.dirichlet(np.ones(4), n)
        xi = z[:, 1:]
    else:
        xi = rng.uniform(-0.95, 0.95, (n, 3))
    N, dN = shape(kind, xi)
    A = nat(kind)
    out = dict(pu=float(np.abs(N.sum(1) - 1).max()), sum_dN=float(np.abs(dN.sum(1)).max()),
               lin_parent=float(np.abs(N @ A - xi).max()))
    quad = lambda p: np.column_stack([p[:, i] * p[:, j] for i in range(3) for j in range(i, 3)])     # noqa: E731
    out["quad_parent"] = float(np.abs(N @ quad(A) - quad(xi)).max())
    h = 1e-6
    fd = np.stack([(shape(kind, xi + h * e)[0] - shape(kind, xi - h * e)[0]) / (2 * h) for e in np.eye(3)], axis=2)
    out["dN_fd"] = float(np.abs(fd - dN).max())
    Te = T[0]
    P = collapse_P(Te, len(X))
    Nn, dNn = N @ P, np.einsum("gaj,an->gnj", dN, P)                             # per distinct node
    xm = Nn @ X
    if fam == "tet":
        c = X[Te[:4]]
        lin = c[0] + xi @ (c[1:] - c[0])
    else:
        Nl = np.prod(1 + xi[:, None, :] * hx.NAT[None, :8, :], axis=2) / 8
        lin = Nl @ X[Te[:8]]
    out["map_vs_corner_map"] = float(np.abs(xm - lin).max())
    J = np.einsum("ni,gnj->gij", X, dNn)
    dNdx = np.einsum("gnj,gji->gni", dNn, np.linalg.inv(J))
    out["grad_completeness"] = float(np.abs(np.einsum("ni,gnj->gij", X, dNdx) - np.eye(3)).max())
    out["quad_phys"] = float(np.abs(Nn @ quad(X) - quad(xm)).max())                # complete quadratic in x (bending)
    return out


def eig_report(K):
    K = K.toarray() if sp.issparse(K) else np.asarray(K)
    sym = float(np.linalg.norm(K - K.T) / np.linalg.norm(K))
    w = np.linalg.eigvalsh(0.5 * (K + K.T))
    lmax = float(np.abs(w).max())
    r = w / lmax
    zero = int((np.abs(r) < ZERO_TOL).sum())
    nz = r[np.abs(r) >= ZERO_TOL]
    return dict(n_dof=len(K), sym=sym, n_zero=zero, spurious=zero - 6, min_eig_rel=float(r.min()),
                first_nonzero_rel=float(nz.min()) if len(nz) else float("nan"), psd=bool(r.min() > -ZERO_TOL))


def element_report(kind, case, rng):
    X, T = single(kind, case, rng)
    d = detJ_gp(kind, X, T)
    out = dict(kind=kind, case=case, n_nodes=len(X))
    out["shape"] = shape_checks(kind, X, T, rng)
    out["detJ_gp_min"] = float(d.min())
    out["detJ_gp_max"] = float(d.max())
    if KINDS[kind]["family"] == "tet":
        _, _, V = el.jacobians(X, T)
        out["detJ_solver_affine"] = float(6 * V[0])
        out["detJ_iso_over_affine_min"] = float(d.min() / (6 * V[0]))
    out["scaled_jacobian"] = scaled_jac(kind, X, T)
    out["mesh_quality_element_quality"] = mesh_quality_metric(kind, X, T)
    try:
        K = K_global(kind, X, T)
        out["K"] = eig_report(K)
    except ValueError as exc:
        out["K"] = dict(error=str(exc))
    return out


# ─── patches: zero modes and patch tests ────────────────────────────────────────────────────────────────────────────

def patch_mesh(kind, name, rng, curved=False):
    """(X, T, plane_boundary) of a named patch: "lattice2" (2x2x2, interior and face nodes moved by 15 % h), "plate" (2x2x1),
    "row" (4x1x1), "mh" (MacNeal-Harder, hexahedra), "fan" (wedges at a tip), "prism" (2x2x2 split into wedges, the Hex20W/
    Hex27W "lattice2")."""
    layout = None
    if name == "mh":
        if KINDS[kind]["family"] == "tet" or KINDS[kind]["wedge"]:
            return None
        cells = mh_cells()
    else:
        n = {"lattice2": (2, 2, 2), "plate": (2, 2, 1), "row": (4, 1, 1), "row2": (2, 1, 1), "row8": (8, 1, 1),
             "strip": (4, 1, 2), "fan": (2, 2, 2)}[name]
        L = np.array(n, float)
        if name == "fan":
            if not KINDS[kind]["wedge"]:
                return None
            layout = "fan"
        cells = cells_for(kind, n, L, rng, 0.15, layout)
    fam = KINDS[kind]["family"]
    if fam == "hex27":
        X, T = build_hex(cells, "HEX20")
    else:
        X, T = mesh_of(kind, cells)
    if curved:                                                         # interior mid-edge nodes moved by up to 5 % of h
        kk = "Hex20R" if fam == "hex27" else kind
        bn = set(boundary_nodes(kk, X, T).tolist())
        mids = np.setdiff1d(np.unique(T[:, (4 if fam == "tet" else 8):(10 if fam == "tet" else 20)]), T[:, :(4 if fam == "tet" else 8)])
        mids = np.array([m for m in mids if m not in bn])
        X = X.copy()
        X[mids] += rng.uniform(-1, 1, (len(mids), 3)) * 0.05
    if fam == "hex27":
        X, T = upgrade27(X, T)
    return X, T


def patch_tests(kind, X, T):
    """Displacement patch test (u = A x + b on the boundary nodes, interior solved) and force patch test (traction sigma n
    on the plane boundary faces, three non-collinear nodes held at the exact displacement): max errors of the free
    displacements and of the stresses at every Gauss point, relative to the max of the exact values."""
    K = K_global(kind, X, T).tocsc()
    nd = 3 * len(X)
    bn = boundary_nodes(kind, X, T)
    eps = np.array([A_PATCH[0, 0], A_PATCH[1, 1], A_PATCH[2, 2], A_PATCH[0, 1] + A_PATCH[1, 0],
                    A_PATCH[1, 2] + A_PATCH[2, 1], A_PATCH[0, 2] + A_PATCH[2, 0]])
    D = el.D_iso(E0, NU0)
    sig_ex = D @ eps
    u_ex = (X @ A_PATCH.T + B_PATCH).ravel()
    fixed = (3 * bn[:, None] + np.arange(3)).ravel()
    free = np.setdiff1d(np.arange(nd), fixed)
    out = dict(n_nodes=len(X), n_elem=len(T), n_free_nodes=len(X) - len(bn))
    u = u_ex.copy()
    if len(free):
        u[free] = spla.spsolve(K[free][:, free], -K[free][:, fixed] @ u_ex[fixed])
    out["disp_u_err"] = float(np.abs(u - u_ex).max() / np.abs(u_ex).max())
    S = gp_stress(kind, X, T, u)
    out["disp_sig_err"] = float(np.abs(S - sig_ex).max() / np.abs(sig_ex).max())
    # force patch test
    faces = boundary_faces(kind, X, T)
    f = traction_load(kind, X, T, faces, SIG_PATCH)
    eps0 = np.linalg.solve(D, SIG_PATCH)
    Et = np.array([[eps0[0], eps0[3] / 2, eps0[5] / 2], [eps0[3] / 2, eps0[1], eps0[4] / 2], [eps0[5] / 2, eps0[4] / 2, eps0[2]]])
    u0 = (X @ Et.T).ravel()
    a = int(np.argmin(np.linalg.norm(X - X.min(0), axis=1)))
    b = int(np.argmax(np.linalg.norm(X - X[a], axis=1)))
    ab = (X[b] - X[a]) / np.linalg.norm(X[b] - X[a])
    r = X - X[a]
    c = int(np.argmax(np.linalg.norm(r - np.outer(r @ ab, ab), axis=1)))
    held = np.array([a, b, c])
    fx = (3 * held[:, None] + np.arange(3)).ravel()
    fr = np.setdiff1d(np.arange(nd), fx)
    u = u0.copy()
    u[fr] = spla.spsolve(K[fr][:, fr], f[fr] - K[fr][:, fx] @ u0[fx])
    out["force_u_err"] = float(np.abs(u - u0).max() / np.abs(u0).max())
    S = gp_stress(kind, X, T, u)
    out["force_sig_err"] = float(np.abs(S - SIG_PATCH).max() / np.abs(SIG_PATCH).max())
    reac = K[fx] @ u - f[fx]
    out["force_reaction_rel"] = float(np.abs(reac).max() / np.abs(f).max())
    out["detJ_gp_min"] = float(detJ_gp(kind, X, T).min())
    return out


def patch_report(kind, name, rng, curved=False, tests=True):
    m = patch_mesh(kind, name, rng, curved)
    if m is None:
        return None
    X, T = m
    out = dict(kind=kind, name=name + (" curved" if curved else ""), n_elem=len(T), n_nodes=len(X),
               n_wedges=int(sum(len(set(t[:8])) < 8 for t in T)) if KINDS[kind]["family"] != "tet" else 0)
    try:
        out["K"] = eig_report(K_global(kind, X, T))
        if tests:
            out["patch"] = patch_tests(kind, X, T)
    except ValueError as exc:
        out["error"] = str(exc)
    return out


# ─── cantilever: bending, shear and volumetric locking ──────────────────────────────────────────────────────────────

def cantilever(kind, nx, ny, nz, nu, L=500.0, b=100.0, t=15.0, P=100.0):
    """Tip deflection of a clamped cantilever (x = 0 fully held, a uniform shear traction P / (b t) in -z on x = L) at the
    node (L, b/2, t/2), against Euler-Bernoulli + Timoshenko shear (kappa = 5/6)."""
    g = lattice((nx, ny, nz), (L, b, t))
    if KINDS[kind]["family"] == "tet":
        cells = kuhn_cells(g)
    elif KINDS[kind]["wedge"]:
        cells = prism_cells(g)
    else:
        cells = hex_cells(g)
    X, T = mesh_of(kind, cells)
    tol = 1e-9 * L
    faces = [(e, q) for e, q in boundary_faces(kind, X, T) if np.all(np.abs(X[q, 0] - L) < tol)]
    p = np.array([0.0, 0.0, -P / (b * t)])
    f = np.zeros(3 * len(X))
    fam = KINDS[kind]["family"]
    Q = np.array([q for _, q in faces])
    if fam == "tet":
        el.facet_traction(X, Q, p, f)
    else:
        mod(kind).surface_traction(X, Q, p, f)
    t0 = time.perf_counter()
    K = K_global(kind, X, T, E0, nu)
    fixed = np.flatnonzero(np.repeat(np.abs(X[:, 0]) < tol, 3))
    free = np.setdiff1d(np.arange(3 * len(X)), fixed)
    u = np.zeros(3 * len(X))
    Kff = K[free][:, free].tocsc()
    try:
        from sksparse.cholmod import cholesky
        u[free] = cholesky(Kff)(f[free])
    except Exception:
        u[free] = spla.spsolve(Kff, f[free])
    dt = time.perf_counter() - t0
    tip = int(np.argmin(np.linalg.norm(X - np.array([L, b / 2, t / 2]), axis=1)))
    assert np.linalg.norm(X[tip] - [L, b / 2, t / 2]) < tol, "no node at the tip centre"
    w = -u[3 * tip + 2]
    I, A, G = b * t ** 3 / 12, b * t, E0 / (2 * (1 + nu))
    w_eb = P * L ** 3 / (3 * E0 * I)
    w_ti = w_eb + P * L / (5 / 6 * G * A)
    return dict(kind=kind, mesh=f"{nx}x{ny}x{nz}", nz=nz, nu=nu, n_elem=len(T), n_dof=3 * len(X), w=float(w),
                w_eb=float(w_eb), w_timo=float(w_ti), ratio_timo=float(w / w_ti), time_s=dt)


# ─── timing ─────────────────────────────────────────────────────────────────────────────────────────────────────────

def tet10_ke(nodes, tets, E, nu):
    """Element matrices (t, 30, 30) of elements.stiffness without the sparse assembly (local helper for the timing)."""
    D = el.D_iso(1.0, nu)
    _, Jinv, V = el.jacobians(nodes, tets)
    Ke = np.zeros((len(tets), 30, 30))
    for g in range(4):
        B = el.B_matrices(el.tet10_dN(el.GP[g]), Jinv)
        Ke += (E * V / 4)[:, None, None] * np.einsum("tki,kl,tlj->tij", B, D, B)
    return Ke


def timing(kind, rng, n=2000, rep=7):
    """Median over ``rep`` repeats of the time per element: the element-matrix kernel on n disconnected distorted
    elements, and the solver's global stiffness() on a box mesh of about n elements."""
    fam = KINDS[kind]["family"]
    X1, T1 = single(kind, "distorted", rng)
    nn = len(X1)
    X = np.vstack([X1 + rng.uniform(-0.01, 0.01, X1.shape) for _ in range(n)])
    T = np.vstack([T1 + i * nn for i in range(n)])
    if fam == "tet":
        f = lambda: tet10_ke(X, T, E0, NU0)                                      # noqa: E731
    else:
        f = lambda: mod(kind).element_stiffness(X, T, E0, NU0, n_gauss=KINDS[kind]["ng"])   # noqa: E731
    f()
    tk = []
    for _ in range(rep):
        t0 = time.perf_counter(); f(); tk.append(time.perf_counter() - t0)
    shape_ = (10, 10, 3) if fam == "tet" else ((10, 10, 10) if KINDS[kind]["wedge"] else (20, 10, 10))
    cells = cells_for(kind, shape_, np.array(shape_, float) * 10.0)
    Xm, Tm = mesh_of(kind, cells)
    K_global(kind, Xm, Tm)
    ta = []
    for _ in range(max(3, rep // 2)):
        t0 = time.perf_counter(); K_global(kind, Xm, Tm); ta.append(time.perf_counter() - t0)
    return dict(kind=kind, kernel_us=float(np.median(tk) / n * 1e6), kernel_n=n,
                assembled_us=float(np.median(ta) / len(Tm) * 1e6), assembled_n=len(Tm), rep=rep)


# ─── driver ─────────────────────────────────────────────────────────────────────────────────────────────────────────

def run(quick=False):
    t_start = time.perf_counter()
    rng = np.random.default_rng(SEED)
    res = dict(meta=dict(date="2026-11-27", E=E0, nu=NU0, zero_tol=ZERO_TOL, seed=SEED, python=platform.python_version(),
                         numpy=np.__version__, machine=platform.machine(), processor=platform.processor(),
                         A_patch=A_PATCH.tolist(), b_patch=B_PATCH.tolist(), sig_patch=SIG_PATCH.tolist(),
                         mh_inner=MH_INNER.tolist()))
    res["elements"] = [element_report(k, c, rng) for k in KINDS for c in ("reference", "distorted", "curved")]
    res["patches"] = []
    for k in KINDS:
        for name in ("lattice2", "plate", "strip", "row2", "row", "row8", "mh", "fan"):
            r = patch_report(k, name, rng)
            if r is not None:
                res["patches"].append(r)
        for name in ("lattice2", "mh"):
            r = patch_report(k, name, rng, curved=True)
            if r is not None:
                res["patches"].append(r)
    res["cantilever"] = []
    for nu in (0.2, 0.49):
        for k in KINDS:
            for nz in (1, 2):
                res["cantilever"].append(cantilever(k, 20, 4, nz, nu))
        if not quick:
            for k in ("Hex27", "Hex20R"):
                r = cantilever(k, 40, 8, 4, nu)
                r["reference"] = True
                res["cantilever"].append(r)
    if not quick:
        for nu in (0.2, 0.49):
            ref = next(r for r in res["cantilever"] if r.get("reference") and r["kind"] == "Hex27" and r["nu"] == nu)
            for r in res["cantilever"]:
                if r["nu"] == nu:
                    r["ratio_ref"] = r["w"] / ref["w"]
    res["timing"] = [timing(k, rng, n=500 if quick else 2000, rep=3 if quick else 7) for k in KINDS]
    res["meta"]["run_time"] = hms(time.perf_counter() - t_start)
    return res


def gates(res):
    """The failures: det J <= 0 at a Gauss point, patch test error > 1e-8 (straight-edged patches), spurious zero modes that
    survive in an assembled patch, a non-symmetric (> 1e-12) or indefinite stiffness."""
    fails = []
    for r in res["elements"]:
        if r["detJ_gp_min"] <= 0:
            fails.append(f"{r['kind']} {r['case']}: det J min {r['detJ_gp_min']:.3e} <= 0")
        K = r["K"]
        if "error" in K:
            fails.append(f"{r['kind']} {r['case']}: {K['error']}")
            continue
        if K["sym"] > 1e-12 or not K["psd"]:
            fails.append(f"{r['kind']} {r['case']}: sym {K['sym']:.1e}, psd {K['psd']}")
    for r in res["patches"]:
        if "error" in r:
            fails.append(f"{r['kind']} {r['name']}: {r['error']}")
            continue
        if r["K"]["spurious"] > 0:
            fails.append(f"{r['kind']} {r['name']}: {r['K']['spurious']} communicable spurious zero modes (K singular: its patch "
                         f"tests are not evaluated)")
            continue
        p = r.get("patch")
        if p and "curved" not in r["name"]:
            for key in ("disp_u_err", "disp_sig_err", "force_u_err", "force_sig_err"):
                if p[key] > 1e-8:
                    fails.append(f"{r['kind']} {r['name']}: {key} {p[key]:.2e} > 1e-8")
    return fails


def _f(x, fmt=".1e"):
    return x if isinstance(x, str) else format(x, fmt)


def markdown(res):
    m = res["meta"]
    L = [f"# Element verification of fesolver ({m['date']})", "",
         f"E = {m['E']:.0f} MPa, nu = {m['nu']}; zero eigenvalue: |lambda| < {m['zero_tol']:g} lambda_max; seed {m['seed']}; "
         f"run time {m['run_time']} on {m['machine']} (Python {m['python']}, NumPy {m['numpy']}).", "",
         "Expectations (literature): 6 rigid-body modes for every element; Hex20 with 2x2x2 Gauss has 6 spurious zero-energy "
         "modes as a single element, none surviving in an assembled patch; Hex20 3x3x3, Hex27 3x3x3 and TET10 4-point have "
         "none. The patch tests pass to round-off on straight-edged elements.", "",
         "## 1. Single elements: shape functions, Jacobian, stiffness", "",
         "| element | case | PU | lin. parent | quad. parent | quad. physical | map vs corner map | grad compl. | dN FD | det J min (GP) | SJ corners min/mean (nan) | SJ GP min/mean | mesh_quality | sym | zero modes | spurious | min eig/lmax | 1st nonzero/lmax |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in res["elements"]:
        s, sj, K = r["shape"], r["scaled_jacobian"], r["K"]
        mqv = r["mesh_quality_element_quality"]
        Kc = ("| " + " | ".join([_f(K["sym"]), str(K["n_zero"]), str(K["spurious"]), _f(K["min_eig_rel"]), _f(K["first_nonzero_rel"])]) + " |") \
            if "error" not in K else f"| {K['error']} | | | | |"
        L.append(f"| {r['kind']} | {r['case']} | {_f(s['pu'])} | {_f(s['lin_parent'])} | {_f(s['quad_parent'])} | {_f(s['quad_phys'])} | {_f(s['map_vs_corner_map'])} | "
                 f"{_f(s['grad_completeness'])} | {_f(s['dN_fd'])} | {r['detJ_gp_min']:.4f} | {sj['corners_min']:.3f}/{sj['corners_mean']:.3f} ({sj['corners_nan']}) | "
                 f"{sj['gauss_min']:.3f}/{sj['gauss_mean']:.3f} | {_f(mqv, '.3f')} {Kc}")
    tets = [r for r in res["elements"] if r["kind"] == "TET10"]
    L += ["", "TET10: the solver takes the affine Jacobian of the four corners (elements.jacobians); isoparametric det J at the "
          "Gauss points / affine det J, min: " + ", ".join(f"{r['case']} {r['detJ_iso_over_affine_min']:.4f}" for r in tets) +
          ". 'map vs corner map' of a curved element is the mid-node offset, not an error.", "",
          "## 2. Patches: zero modes and patch tests", "",
          "| element | patch | elements (wedges) | nodes | det J min | zero modes | spurious (communicable) | sym | disp. test u err | disp. test sigma err | force test u err | force test sigma err | force reaction |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in res["patches"]:
        if "error" in r:
            L.append(f"| {r['kind']} | {r['name']} | {r['n_elem']} ({r['n_wedges']}) | {r['n_nodes']} | {r['error']} | | | | | | | | |")
            continue
        p, K = r.get("patch", {}), r["K"]
        L.append(f"| {r['kind']} | {r['name']} | {r['n_elem']} ({r['n_wedges']}) | {r['n_nodes']} | {p.get('detJ_gp_min', float('nan')):.4f} | "
                 f"{K['n_zero']} | {K['spurious']} | {_f(K['sym'])} | {_f(p['disp_u_err'])} | {_f(p['disp_sig_err'])} | "
                 f"{_f(p['force_u_err'])} | {_f(p['force_sig_err'])} | {_f(p['force_reaction_rel'])} |")
    L += ["", "Patches: lattice2 = 2x2x2 lattice, interior and face lattice nodes moved by up to 15 % of h (box faces plane); plate = "
          "2x2x1; strip = 4x1x2; row2 / row / row8 = 2 / 4 / 8 x 1 x 1 (one element in two directions); mh = MacNeal-Harder 7-element cube; fan = 2x2x2 lattice on a triangle whose top row ends in the "
          "tip (4 wedges); for the wedge elements lattice2 / plate / row are prism meshes (every quad split into two wedges). "
          "curved: the interior mid-edge nodes moved by up to 5 % of h (Hex27 face / body centres follow). Errors are max "
          "|error| / max |exact|; force reaction = max reaction at the three held nodes / max nodal load.", "",
          "## 3. Cantilever L = 500, b = 100, t = 15 mm, mesh 20 x 4 x n_z, tip shear traction", "",
          "| element | nu | mesh | dofs | w (mm) | w / (EB + Timoshenko) | w / w_ref (Hex27 40x8x4) | solve |",
          "|---|---|---|---|---|---|---|---|"]
    for r in res["cantilever"]:
        L.append(f"| {r['kind']}{' (ref)' if r.get('reference') else ''} | {r['nu']} | {r['mesh']} | {r['n_dof']} | {r['w']:.5f} | "
                 f"{r['ratio_timo']:.4f} | {r.get('ratio_ref', float('nan')):.4f} | {hms(r['time_s'])} ({r['time_s']:.2f} s) |")
    L += ["", "EB + Timoshenko: w = P L^3 / (3 E I) + P L / (kappa G A), kappa = 5/6 (the clamped 3-D plate strip is stiffer by "
          "its Poisson constraint at the clamp and the anticlastic width, so the fine-mesh reference is the locking measure).", "",
          "## 4. Stiffness time per element (M1 CPU, median)", "",
          "| element | Ke kernel (us / element) | elements per call | global stiffness() (us / element) | mesh elements |", "|---|---|---|---|---|"]
    for r in res["timing"]:
        L.append(f"| {r['kind']} | {r['kernel_us']:.1f} | {r['kernel_n']} | {r['assembled_us']:.1f} | {r['assembled_n']} |")
    L += ["", "Ke kernel: hex20/hex27.element_stiffness (Hex) and the inner loop of elements.stiffness (TET10, local helper tet10_ke); "
          "global: the solver's stiffness() with its sparse assembly.", "", "## 5. Gates", ""]
    fails = gates(res)
    L += [f"- FAIL: {x}" for x in fails] if fails else ["- all gates passed"]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="no fine-mesh cantilever reference, shorter timing")
    a = ap.parse_args()
    res = run(quick=a.quick)
    res["gates_failed"] = gates(res)
    (HERE / "element_verification.json").write_text(json.dumps(res, indent=1, default=float))
    (HERE / "element_verification.md").write_text(markdown(res))
    print(markdown(res))


if __name__ == "__main__":
    main()
