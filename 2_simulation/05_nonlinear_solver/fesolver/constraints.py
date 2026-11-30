"""Supports, bonded ties and their elimination (step 5, Sections 7 to 9 of the derivation).

Every constraint is a homogeneous linear row.  Supports fix the nodes of a
facet, or of a polygon edge, in the directions of a set, by default x, y and
the facet normal n (an edge takes the normal of the facet named with it, or
of the first facet that contains it), reduced to an orthonormal basis of
their span (rank from the normal: three on an inclined or horizontal facet,
two on a vertical one).  ``rigid_body_rank`` tells whether the supports
remove all six rigid-body motions, which a single supported line does not
(it leaves the rotation about itself).  An imposed displacement (a
"displacement" load entry) is the same row with a constant, S u_P = S ubar;
``build_T`` resolves the constants through the chains into the particular
solution g, so that u = T u_r + g satisfies every constraint.  Ties express every node of the
finer facet mesh of an interface pair through the six shape functions of the
master triangle under it.  All rows are written as slave dof = weights on
master dofs (a pivoted QR turns a support's rows into that form), chains are
resolved by repeated substitution, and the null-space matrix T maps the
retained dofs to all dofs, G T = 0.  The unilateral contact of a bolted
assembly and the bearing of the shanks and heads are scalar constraints per
node (``contact_specs``, ``bolt_specs``) that ``eliminate_nodes`` turns into
rows jointly per node with the same pivoted QR, and whose multipliers
``spec_force`` recovers after a solve for the active set.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .elements import tri6_N

DIRS = {"x": np.array([1.0, 0, 0]), "y": np.array([0, 1.0, 0]), "z": np.array([0, 0, 1.0])}


def direction_rows(directions, normal, tol=1e-8):
    """Orthonormal rows spanning the direction set ({x, y, n, z, or 3-vectors})."""
    vecs = []
    for d in directions:
        if isinstance(d, str):
            vecs.append(normal if d == "n" else DIRS[d])
        else:
            vecs.append(np.asarray(d, dtype=float))
    A = np.array(vecs).T                                       # 3 x r
    U, s, _ = np.linalg.svd(A, full_matrices=False)
    return U[:, s > tol * max(1.0, s.max())].T               # rank x 3


def slave_rows_of_node(S, node):
    """Master-slave rows of ``S u_P = 0`` (S orthonormal, r x 3): pivoted QR
    picks the r slave dofs, u_s = -R_s^{-1} R_m u_m.  Returns {dof: {dof: w}}."""
    r = S.shape[0]
    if r == 0:
        return {}
    if r == 3:
        return {3 * node + k: {} for k in range(3)}
    Q, R, piv = _qr_pivot(S)
    Rs, Rm = R[:, :r], R[:, r:]
    W = -np.linalg.solve(Rs, Rm)                               # r x (3 - r)
    out = {}
    for i in range(r):
        out[3 * node + piv[i]] = {3 * node + piv[r + j]: float(W[i, j]) for j in range(3 - r) if abs(W[i, j]) > 1e-14}
    return out


def _qr_pivot(S):
    import scipy.linalg as la
    Q, R, piv = la.qr(S, pivoting=True)
    return Q, R, piv


def edge_facets(solid, a, b):
    """Indices of the facets of ``solid`` that contain the polygon edge (a, b) (two on a closed solid)."""
    out = []
    for fi, f in enumerate(solid["faces"]):
        for k in range(len(f)):
            if {f[k], f[(k + 1) % len(f)]} == {a, b}:
                out.append(fi)
                break
    return out


def edge_normal(solid, a, b):
    """Normal of the first facet of ``solid`` that contains the edge (a, b)."""
    facets = edge_facets(solid, a, b)
    if not facets:
        raise ValueError(f"edge ({a}, {b}) is on no facet of module {solid['index']}")
    return solid["normals"][facets[0]]


def support_basis(mesh, by_index, support):
    """Orthonormal direction rows S (r x 3) and the mesh nodes of one entry
    {module, facet | edge | facet + line | facet + point, directions}: the nodes of the
    facet triangles, of the edge segments with the normal of the facet named (or the
    first facet that contains the edge), of the line on the facet, or the node nearest
    to the point."""
    m = int(support["module"])
    solid = by_index[m]
    directions = support.get("directions", ["x", "y", "n"])
    if "point" in support:                                    # a point on a facet (user, 19 Nov 2026: "point, line or surface"): the node of the module nearest to it
        X = np.asarray(mesh.nodes, float); own = np.flatnonzero(np.asarray(mesh.node_module) == m)
        P = own[int(np.argmin(np.linalg.norm(X[own] - np.asarray(support["point"], float), axis=1)))]
        normal = solid["normals"][int(support["facet"])] if "facet" in support else np.array([0.0, 0.0, 1.0])
        return direction_rows(directions, normal), np.array([P], dtype=int)
    if "line" in support and support.get("band"):            # a strip of the facet along the line, the band wide (a bearing plate): its nodes, no cut in the mesh
        fi = int(support["facet"])
        return direction_rows(directions, solid["normals"][fi]), mesh.band_nodes(m, fi, support["line"][0], support["line"][1], float(support["band"]))
    if "line" in support:                                     # a line on a facet: the normal of that facet
        fi = int(support["facet"])
        return direction_rows(directions, solid["normals"][fi]), mesh.line_nodes(m, fi, support["line"][0], support["line"][1])
    if "edge" in support:
        a, b = (int(v) for v in support["edge"])
        nodes = mesh.edge_nodes(m, a, b)
        if "facet" in support:                                # the facet whose normal is n: it must contain the edge
            fi = int(support["facet"])
            if fi not in edge_facets(solid, a, b):
                raise ValueError(f"facet {fi} of module {m} does not contain the edge ({a}, {b}), "
                                 f"its facets are {edge_facets(solid, a, b)}")
            normal = solid["normals"][fi]
        else:
            normal = edge_normal(solid, a, b)
    else:
        fi = int(support["facet"])
        nodes = mesh.facet_nodes(m, fi)
        normal = solid["normals"][fi]
    return direction_rows(directions, normal), nodes


def support_rows(mesh, by_index, support):
    """Rows of one support entry {module, facet | edge | facet + line, directions}."""
    S, nodes = support_basis(mesh, by_index, support)
    rows = {}
    for P in nodes:
        rows.update(slave_rows_of_node(S, int(P)))
    return rows, nodes


def prescribed_rows_of_node(S, node, ubar):
    """Master-slave rows of ``S u_P = S ubar`` with their constants: the same
    pivoted QR as ``slave_rows_of_node``, u_s = -R_s^{-1} R_m u_m + R_s^{-1} Q^T S ubar.
    Returns ({dof: {dof: w}}, {dof: constant})."""
    r = S.shape[0]
    if r == 0:
        return {}, {}
    ubar = np.asarray(ubar, dtype=float)
    if r == 3:
        return {3 * node + k: {} for k in range(3)}, {3 * node + k: float(ubar[k]) for k in range(3)}
    Q, R, piv = _qr_pivot(S)
    Rs, Rm = R[:, :r], R[:, r:]
    W = -np.linalg.solve(Rs, Rm)
    c = np.linalg.solve(Rs, Q.T @ (S @ ubar))
    rows, consts = {}, {}
    for i in range(r):
        rows[3 * node + piv[i]] = {3 * node + piv[r + j]: float(W[i, j]) for j in range(3 - r) if abs(W[i, j]) > 1e-14}
        consts[3 * node + piv[i]] = float(c[i])
    return rows, consts


def displacement_rows(mesh, by_index, entry):
    """Rows, constants, nodes and items of an imposed-displacement entry
    {u: [ux, uy, uz], directions (default: the nonzero components of u),
    facets: [[m, fi]], edges: [[m, a, b]]}.  Every node of the sets gets
    S u_P = S ubar in the directions of the set; the items are the facet and
    edge entries with the directions, as the rigid-body check takes them."""
    ubar = np.asarray(entry["u"], dtype=float)
    directions = entry.get("directions") or [d for d, v in zip("xyz", ubar) if abs(v) > 0] or ["z"]
    items = [dict(module=int(m), facet=int(fi), directions=directions) for m, fi in entry.get("facets", [])]
    items += [dict(module=int(m), edge=[int(a), int(b)], directions=directions) for m, a, b in entry.get("edges", [])]
    band = {"band": float(entry["band"])} if entry.get("band") else {}   # lines with a band: the facet nodes within band / 2 (a bearing strip)
    items += [dict(module=int(m), facet=int(fi), line=[a, b], directions=directions, **band) for m, fi, a, b in entry.get("lines", [])]
    items += [dict(module=int(m), facet=int(fi), point=p, directions=directions) for m, fi, p in entry.get("points", [])]   # points: the node nearest
    rows, consts, nodes_all, basis = {}, {}, [], {}
    for it in items:
        S, nodes = support_basis(mesh, by_index, it)
        for P in nodes:
            r, c = prescribed_rows_of_node(S, int(P), ubar)
            rows.update(r)
            consts.update(c)
            basis[int(P)] = S                                 # the rows of the node, for the force the displacement needs
        nodes_all.append(nodes)
    nodes = np.unique(np.concatenate(nodes_all)) if nodes_all else np.array([], dtype=int)
    if getattr(mesh, "conforming", False) and len(nodes):          # a conforming mesh: the node of another body at the same point
        from scipy.spatial import cKDTree                           # takes the same displacement (its tie to the prescribed node
        X = np.asarray(mesh.nodes, float)                           # is dropped, the prescribed dofs being taken)
        near = cKDTree(X[nodes])
        d, j = near.query(X, distance_upper_bound=1e-6)
        mates = np.where(np.isfinite(d) & (mesh.node_module != mesh.node_module[nodes[np.minimum(j, len(nodes) - 1)]]))[0]
        mates = np.setdiff1d(mates, nodes)
        for Q, k in zip(mates, j[mates]):
            S = basis[int(nodes[k])]
            r, c = prescribed_rows_of_node(S, int(Q), ubar)
            rows.update(r); consts.update(c); basis[int(Q)] = S
        nodes = np.union1d(nodes, mates)
    return rows, consts, nodes, items, basis


def node_constraint_force(S, full_P):
    """Constraint force vector at a node with the rows S u_P = S ubar, from the
    handed residual full_P (3,) of ``solve_load``: the residual sits on the r
    slave dofs the pivoted QR picked, full_s = S_s^T lambda, so lambda =
    (S_s^T)^{-1} full_s and the force is S^T lambda.  Equal to full_P when the
    node is fully fixed (r = 3)."""
    full_P = np.asarray(full_P, dtype=float)
    r = S.shape[0]
    if r == 3:
        return full_P
    _, _, piv = _qr_pivot(S)
    sl = piv[:r]
    return S.T @ np.linalg.solve(S[:, sl].T, full_P[sl])


def rigid_body_rank(mesh, by_index, supports, tol=1e-9):
    """Rank (0 to 6) of the support directions on the six rigid-body motions of
    the assembly, with a description of the free motions.

    A rigid motion is u(x) = t + w x (x - x_0), so a direction d fixed at the
    node P gives the row d^T [I, -[x_P - x_0]_x] on (t, w).  The rows of all
    support nodes and directions must have rank six for K_r to be positive
    definite, which the connectivity check cannot see: a single supported line,
    fixed in x, y and z, leaves the rotation about itself, and a vertical facet
    alone in x, y, n leaves the translation u_z.  Coordinates are scaled by the
    assembly size so that translations and rotations weigh alike."""
    X = mesh.nodes
    x0 = 0.5 * (X.min(axis=0) + X.max(axis=0))
    L = max(float(np.linalg.norm(X.max(axis=0) - X.min(axis=0))), 1e-12)
    M = np.zeros((6, 6))                                      # sum of row^T row, same rank as the stacked rows
    for support in supports:
        S, nodes = support_basis(mesh, by_index, support)    # r x 3
        for P in nodes:
            r = (X[int(P)] - x0) / L
            skew = np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])
            rows = np.hstack([S, -S @ skew])                   # r x 6
            M += rows.T @ rows
    w, V = np.linalg.eigh(M)
    scale = max(float(w.max()), 1e-300)
    free = [V[:, k] for k in range(6) if w[k] <= tol * scale]
    desc = []
    for v in free:
        t, om = v[:3], v[3:]
        if np.linalg.norm(om) < 1e-6:
            desc.append("translation along (" + ", ".join(f"{c:.2f}" for c in t / np.linalg.norm(t)) + ")")
        else:
            desc.append("rotation about an axis along (" + ", ".join(f"{c:.2f}" for c in om / np.linalg.norm(om)) + ")")
    return 6 - len(free), desc


def _frame(n):
    n = n / np.linalg.norm(n)
    t = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(n, t); e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1), n


def tie_rows(mesh, by_index, pair, tol=1e-6):
    """Node-to-surface tie rows of one touching facet pair (i, fi, j, fj): the
    facet of the module with the larger index is the slave, every slave node under
    a master triangle is tied, a slave node outside the master facet (partial
    overlap) stays free and counts as a miss.  Returns ({slave dof: {master dof: w}}, info)."""
    i, fi, j, fj = (int(v) for v in pair)
    tri_i, tri_j = mesh.facet_tris[(i, fi)], mesh.facet_tris[(j, fj)]
    if i > j:                                   # the module with the larger index is the slave: chains run towards
        s_nodes, m_tris, normal = np.unique(tri_i), tri_j, by_index[i]["normals"][fi]      # smaller indices and cannot cycle
        o = by_index[i]["centroids"][fi]
    else:
        s_nodes, m_tris, normal = np.unique(tri_j), tri_i, by_index[j]["normals"][fj]
        o = by_index[j]["centroids"][fj]
    e1, e2, n = _frame(normal)
    X = mesh.nodes
    P2 = np.stack([(X[m_tris[:, :3]] - o) @ e1, (X[m_tris[:, :3]] - o) @ e2], axis=2)     # (n_tri, 3, 2)
    v0, v1, v2 = P2[:, 0], P2[:, 1], P2[:, 2]
    det = (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1]) - (v2[:, 0] - v0[:, 0]) * (v1[:, 1] - v0[:, 1])
    size = np.sqrt(np.abs(det)).max()
    rows, off_plane, misses = {}, 0.0, 0
    for P in s_nodes:
        p = X[P] - o
        off_plane = max(off_plane, abs(p @ n))
        px, py = p @ e1, p @ e2
        l1 = ((v1[:, 0] - v0[:, 0]) * (py - v0[:, 1]) - (px - v0[:, 0]) * (v1[:, 1] - v0[:, 1])) / det   # zeta_2
        l2 = ((px - v0[:, 0]) * (v2[:, 1] - v0[:, 1]) - (v2[:, 0] - v0[:, 0]) * (py - v0[:, 1])) / det   # zeta_1
        l0 = 1 - l1 - l2
        z = np.stack([l0, l2, l1], axis=1)                                                           # (zeta_0, zeta_1, zeta_2)
        k = int(np.argmax(z.min(axis=1)))
        if z[k].min() < -1e-6:
            misses += 1
            continue
        N = tri6_N(np.clip(z[k], 0, 1) / np.clip(z[k], 0, 1).sum())
        masters = m_tris[k]
        for c in range(3):
            rows[3 * int(P) + c] = {3 * int(masters[a]) + c: float(N[a]) for a in range(6) if abs(N[a]) > 1e-12}
    if off_plane > max(tol * max(1.0, size), float(getattr(mesh, "geom_tol", 0.0))):     # swept mesh: the facets agree to its geom_tol
        raise ValueError(f"interface ({i},{fi})-({j},{fj}) is not coincident: {off_plane:.3g} mm off the plane")
    return rows, dict(slave_nodes=len(s_nodes), misses=misses, pair=(i, fi, j, fj))


def build_T(n_dofs, rows, values=None, max_depth=12):
    """Null-space matrix T (n x n_r) from master-slave rows {slave dof: {master dof: w}}.

    Chains (a master that is itself a slave) are resolved by substitution with
    memoisation, a cycle or a chain longer than ``max_depth`` drops the offending
    reference.  ``values`` {slave dof: constant} are the constants of the
    non-homogeneous rows (imposed displacements); they are resolved through the
    same chains into the particular solution ``g`` (n,), zero without them.
    Returns (T, keep, slaves, Wf, g): ``keep`` the retained dofs, ``slaves`` the
    constrained dofs and ``Wf`` (n_slaves x n, sparse) the resolved weights of
    every slave dof on all dofs, the eliminated (support) dofs included, which
    the reaction bookkeeping needs."""
    rows = dict(rows)
    values = dict(values or {})
    fixed = {d for d, w in rows.items() if not w}
    resolved, visiting, cyclic = {}, set(), set()

    def resolve(d, depth):
        if d in resolved:
            return resolved[d]
        out = {}
        visiting.add(d)
        for m, v in rows[d].items():
            if m in fixed or m not in rows:
                out[m] = out.get(m, 0.0) + v                      # fixed master kept for Wf, zero in T
            elif m in visiting or depth >= max_depth:
                cyclic.add(d)                                      # a cycle: this whole constraint is dropped below
            else:
                for mm, vv in resolve(m, depth + 1).items():
                    out[mm] = out.get(mm, 0.0) + v * vv
        visiting.discard(d)
        resolved[d] = out
        return out

    for d in list(rows):
        resolve(d, 0)
    for d in cyclic:                                               # dropping a whole row keeps every other row a partition of unity
        rows.pop(d, None); resolved.pop(d, None)
    if cyclic:
        resolved.clear(); visiting.clear()
        for d in list(rows):
            resolve(d, 0)
    build_T.dropped_cycles = len(cyclic)
    build_T.fixed = np.array(sorted(fixed), dtype=int)       # eliminated dofs (supports, imposed displacements), per dof
    const = {}

    def resolve_c(d, depth):                                   # the constant of a slave, its masters' constants included
        if d in const:
            return const[d]
        c = values.get(d, 0.0)
        for m, v in rows[d].items():
            if m in rows and depth < max_depth:
                c += v * resolve_c(m, depth + 1)
        const[d] = c
        return c

    g = np.zeros(n_dofs)
    if values:
        for d in rows:
            g[d] = resolve_c(d, 0)
    slaves = np.array(sorted(rows), dtype=int)
    is_slave = np.zeros(n_dofs, dtype=bool)
    is_slave[slaves] = True
    keep = np.flatnonzero(~is_slave)
    col = -np.ones(n_dofs, dtype=int)
    col[keep] = np.arange(len(keep))
    tr, tc, tv = list(keep), list(col[keep]), [1.0] * len(keep)
    wr, wc, wv = [], [], []
    pos = {int(d): i for i, d in enumerate(slaves)}
    for d, out in resolved.items():
        for m, v in out.items():
            if abs(v) < 1e-14:
                continue
            wr.append(pos[d]); wc.append(m); wv.append(v)
            if m not in fixed:
                tr.append(d); tc.append(col[m]); tv.append(v)
    T = sp.coo_matrix((tv, (tr, tc)), shape=(n_dofs, len(keep))).tocsr()
    Wf = sp.coo_matrix((wv, (wr, wc)), shape=(len(slaves), n_dofs)).tocsr()
    return T, keep, slaves, Wf, g


# ─── mortar tie (option "mortar": exact patch test, dense coupling of every slave with every master of its interface) ───

#: Dunavant six-point rule on the triangle, degree four (area coordinates, weights sum to 1)
_A1, _B1, _W1 = 0.108103018168070, 0.445948490915965, 0.223381589678011
_A2, _B2, _W2 = 0.816847572980459, 0.091576213509771, 0.109951743655322
DUNAVANT6 = [((_A1, _B1, _B1), _W1), ((_B1, _A1, _B1), _W1), ((_B1, _B1, _A1), _W1),
             ((_A2, _B2, _B2), _W2), ((_B2, _A2, _B2), _W2), ((_B2, _B2, _A2), _W2)]


def _bary2(p, v0, v1, v2):
    det = (v1[0] - v0[0]) * (v2[1] - v0[1]) - (v2[0] - v0[0]) * (v1[1] - v0[1])
    l1 = ((p[0] - v0[0]) * (v2[1] - v0[1]) - (v2[0] - v0[0]) * (p[1] - v0[1])) / det
    l2 = ((v1[0] - v0[0]) * (p[1] - v0[1]) - (p[0] - v0[0]) * (v1[1] - v0[1])) / det
    return np.array([1.0 - l1 - l2, l1, l2])


def mortar_rows(mesh, by_index, pair, tol=1e-6):
    """Mortar tie of one touching facet pair (Eq. mortar of the derivation):
    int psi_c (u_s - u_m) dA = 0 with the slave shape functions as weights,
    integrated exactly on the intersection polygons of the two facet meshes
    (shapely clipping, Dunavant six-point rule on their fan triangles), then
    u_s = M_ss^{-1} M_sm u_m written as master-slave rows.  On a partial
    overlap the slave nodes the master covers by less than one percent of
    their mass stay free and enter the rows of their covered neighbours as
    further masters.  Exact for the patch test, but every slave node couples
    to every master node of the interface, which makes K_r several times
    denser than with ``tie_rows``."""
    from shapely.geometry import Polygon

    i, fi, j, fj = (int(v) for v in pair)
    tri_i, tri_j = mesh.facet_tris[(i, fi)], mesh.facet_tris[(j, fj)]
    if i > j:                                   # same convention as tie_rows: the larger module index is the slave
        s_tris, m_tris, normal, o = tri_i, tri_j, by_index[i]["normals"][fi], by_index[i]["centroids"][fi]
    else:
        s_tris, m_tris, normal, o = tri_j, tri_i, by_index[j]["normals"][fj], by_index[j]["centroids"][fj]
    e1, e2, n = _frame(normal)
    X = mesh.nodes
    s_nodes, m_nodes = np.unique(s_tris), np.unique(m_tris)
    off_plane = max(abs((X[s_nodes] - o) @ n).max(), abs((X[m_nodes] - o) @ n).max())
    si = {int(p): k for k, p in enumerate(s_nodes)}
    mi = {int(p): k for k, p in enumerate(m_nodes)}
    P2 = lambda idx: np.stack([(X[idx] - o) @ e1, (X[idx] - o) @ e2], axis=-1)
    S2, M2 = P2(s_tris[:, :3]), P2(m_tris[:, :3])
    mbox = np.concatenate([M2.min(axis=1), M2.max(axis=1)], axis=1)
    Mss = np.zeros((len(s_nodes), len(s_nodes)))
    Msm = np.zeros((len(s_nodes), len(m_nodes)))
    Mfull = np.zeros(len(s_nodes))                                   # int N_s^2 over the whole slave facet, the coverage reference
    mpolys = [Polygon(q) for q in M2]
    size = np.sqrt(abs(np.linalg.det(np.stack([M2[:, 1] - M2[:, 0], M2[:, 2] - M2[:, 0]], axis=2)))).max()
    for t, Pc in enumerate(S2):
        lo, hi = Pc.min(axis=0), Pc.max(axis=0)
        cand = np.flatnonzero((mbox[:, 0] <= hi[0]) & (mbox[:, 2] >= lo[0]) & (mbox[:, 1] <= hi[1]) & (mbox[:, 3] >= lo[1]))
        sp_ = Polygon(Pc)
        is_ = [si[int(p)] for p in s_tris[t]]
        area_t = 0.5 * abs((Pc[1, 0] - Pc[0, 0]) * (Pc[2, 1] - Pc[0, 1]) - (Pc[2, 0] - Pc[0, 0]) * (Pc[1, 1] - Pc[0, 1]))
        for (z0, z1, z2), w in DUNAVANT6:
            Ns = tri6_N(np.array([z0, z1, z2]))
            Mfull[is_] += w * area_t * Ns ** 2
        for k in cand:
            inter = sp_.intersection(mpolys[k])
            if inter.is_empty or inter.area < 1e-12 * size * size:
                continue
            geoms = [inter] if inter.geom_type == "Polygon" else [g for g in getattr(inter, "geoms", []) if g.geom_type == "Polygon"]
            im = [mi[int(p)] for p in m_tris[k]]
            Qc = M2[k]
            for g in geoms:
                c = np.asarray(g.exterior.coords)[:-1]
                for a in range(1, len(c) - 1):
                    v0, v1, v2 = c[0], c[a], c[a + 1]
                    area = 0.5 * abs((v1[0] - v0[0]) * (v2[1] - v0[1]) - (v2[0] - v0[0]) * (v1[1] - v0[1]))
                    if area < 1e-14:
                        continue
                    for (z0, z1, z2), w in DUNAVANT6:
                        x = z0 * v0 + z1 * v1 + z2 * v2
                        Ns = tri6_N(_bary2(x, *Pc))
                        Nm = tri6_N(_bary2(x, *Qc))
                        Mss[np.ix_(is_, is_)] += w * area * np.outer(Ns, Ns)
                        Msm[np.ix_(is_, im)] += w * area * np.outer(Ns, Nm)
    if off_plane > max(tol * max(1.0, size), float(getattr(mesh, "geom_tol", 0.0))):     # swept mesh: the facets agree to its geom_tol
        raise ValueError(f"interface ({i},{fi})-({j},{fj}) is not coincident: {off_plane:.3g} mm off the plane")
    # partial overlaps: a slave node is tied when the master covers at least ``cover`` of its shape-function mass; the
    # covered nodes are expressed through the master nodes and through their uncovered slave neighbours, whose
    # functions still act on the overlap, so that the partition of unity holds and M_cc stays well conditioned
    cover = 0.01
    frac = np.diag(Mss) / np.where(Mfull > 0, Mfull, 1.0)
    cov = np.flatnonzero(frac > cover)
    unc = np.flatnonzero((frac <= cover) & (np.abs(Mss[cov].sum(axis=0)) > 1e-14 * max(Mss.max(), 1e-300))) if len(cov) else np.array([], dtype=int)
    rows, unity = {}, 0.0
    if len(cov):
        Mcc = Mss[np.ix_(cov, cov)]
        Wm = np.linalg.solve(Mcc, Msm[cov])                              # weights on the master nodes
        Wd = -np.linalg.solve(Mcc, Mss[np.ix_(cov, unc)]) if len(unc) else np.zeros((len(cov), 0))   # and on the uncovered slave nodes
        unity = float(abs(Wm.sum(axis=1) + Wd.sum(axis=1) - 1).max())
        for r_, sidx in enumerate(cov):
            P = s_nodes[sidx]
            for c in range(3):
                row = {3 * int(m_nodes[k]) + c: float(Wm[r_, k]) for k in np.flatnonzero(np.abs(Wm[r_]) > 1e-12)}
                for k in np.flatnonzero(np.abs(Wd[r_]) > 1e-12):
                    row[3 * int(s_nodes[unc[k]]) + c] = float(Wd[r_, k])
                rows[3 * int(P) + c] = row
    return rows, dict(slave_nodes=int(len(cov)), master_nodes=len(m_nodes), unity=unity, pair=(i, fi, j, fj),
                      misses=int(len(s_nodes) - len(cov)), uncovered_as_masters=int(len(unc)))


def interface_rows(mesh, by_index, pair, method="nts", tol=1e-6):
    """Rows of one interface pair: ``"nts"`` (node to surface, default, sparse) or ``"mortar"``."""
    if method == "nts":
        return tie_rows(mesh, by_index, pair, tol)
    if method == "mortar":
        return mortar_rows(mesh, by_index, pair, tol)
    raise ValueError(f"unknown tie method {method!r}")


# ─── unilateral contact (frictionless, non-penetrating) on a touching pair ──────────────────────────────

def _tri_N(mesh, z):
    """The weights of the six nodes of a surface triangle at the barycentric point z: the tri6 functions of the TET10 faces, or
    the three corner weights for a mesh whose surface triangles are straight (swept Hex20, ``tri_linear``: [a, b, c, a, b, c])."""
    if getattr(mesh, "tri_linear", False):
        return np.array([z[0], z[1], z[2], 0.0, 0.0, 0.0])
    return tri6_N(z)


def lumped_areas(nodes, tris6):
    """Tributary area of every node of a six-node facet mesh: each face as its four
    straight sub-triangles (corners and mid-edge nodes), a third of each sub-area to
    its three nodes.  Returns {node: area}."""
    out = {}
    X = nodes
    for a, b, c in ((0, 3, 5), (3, 1, 4), (5, 4, 2), (3, 4, 5)):
        P, Q, R = X[tris6[:, a]], X[tris6[:, b]], X[tris6[:, c]]
        A = 0.5 * np.linalg.norm(np.cross(Q - P, R - P), axis=1) / 3.0
        for k in (a, b, c):
            for n, area in zip(tris6[:, k], A):
                out[int(n)] = out.get(int(n), 0.0) + float(area)
    return out


def contact_specs(mesh, by_index, pair, released=None, tol=1e-6):
    """Scalar constraints of a frictionless unilateral contact on a touching facet
    pair: the normal component of every slave node follows the master surface,

        (u_P - sum_c N_c u_c) . n = 0,

    with n the outward normal of the slave facet, while its tangential components
    stay free.  One spec per slave node that is not in ``released`` (the open
    part), ``{node, d, rhs}`` with d = n and rhs the master-dof weights
    {dof: N_c n_c}, eliminated per node by ``eliminate_node`` together with the
    bearing specs of the same node.  The constraint force on the slave node is
    lambda_P n, negative in compression (the master pushes the slave inward); the
    gap of a released node is g_P = (u_P - sum_c N_c u_c) . n, positive when it
    penetrates.  Returns (specs, info) with info["nodes"] every slave node's data
    (released ones included, for the gap) and the tributary areas."""
    i, fi, j, fj = (int(v) for v in pair)
    tri_i, tri_j = mesh.facet_tris[(i, fi)], mesh.facet_tris[(j, fj)]
    if i > j:
        s_nodes, m_tris, n_s, o = np.unique(tri_i), tri_j, by_index[i]["normals"][fi], by_index[i]["centroids"][fi]
        s_tris = tri_i
    else:
        s_nodes, m_tris, n_s, o = np.unique(tri_j), tri_i, by_index[j]["normals"][fj], by_index[j]["centroids"][fj]
        s_tris = tri_j
    n_s = n_s / np.linalg.norm(n_s)
    e1, e2, n = _frame(n_s)
    X = mesh.nodes
    P2 = np.stack([(X[m_tris[:, :3]] - o) @ e1, (X[m_tris[:, :3]] - o) @ e2], axis=2)
    v0, v1, v2 = P2[:, 0], P2[:, 1], P2[:, 2]
    det = (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1]) - (v2[:, 0] - v0[:, 0]) * (v1[:, 1] - v0[:, 1])
    size = np.sqrt(np.abs(det)).max()
    areas = lumped_areas(X, s_tris)
    specs, nodes_info, off_plane, misses = [], [], 0.0, 0
    for P in s_nodes:
        p = X[P] - o
        off_plane = max(off_plane, abs(p @ n))
        px, py = p @ e1, p @ e2
        l1 = ((v1[:, 0] - v0[:, 0]) * (py - v0[:, 1]) - (px - v0[:, 0]) * (v1[:, 1] - v0[:, 1])) / det
        l2 = ((px - v0[:, 0]) * (v2[:, 1] - v0[:, 1]) - (v2[:, 0] - v0[:, 0]) * (py - v0[:, 1])) / det
        l0 = 1 - l1 - l2
        z = np.stack([l0, l2, l1], axis=1)
        kk = int(np.argmax(z.min(axis=1)))
        if z[kk].min() < -1e-6:
            misses += 1
            continue
        N = _tri_N(mesh, np.clip(z[kk], 0, 1) / np.clip(z[kk], 0, 1).sum())
        masters = m_tris[kk]
        rhs = {}
        for a in range(6):
            if abs(N[a]) < 1e-12:
                continue
            for c in range(3):
                if abs(n_s[c]) > 1e-14:
                    d = 3 * int(masters[a]) + c
                    rhs[d] = rhs.get(d, 0.0) + float(N[a]) * n_s[c]
        spec = dict(node=int(P), kind="contact", d=n_s, rhs=rhs, masters=[int(m) for m in masters], N=[float(w) for w in N],
                    area=areas.get(int(P), 0.0), pair=(i, fi, j, fj))
        nodes_info.append(spec)
        if released is not None and int(P) in released:
            continue
        specs.append(spec)
    if off_plane > max(tol * max(1.0, size), getattr(mesh, "geom_tol", 0.0)):       # geom_tol: the tolerance of the swept mesh of a tested stacking
        raise ValueError(f"interface ({i},{fi})-({j},{fj}) is not coincident: {off_plane:.3g} mm off the plane")
    return specs, dict(slave_nodes=len(s_nodes), misses=misses, pair=(i, fi, j, fj), nodes=nodes_info, normal=n_s)


def proximity_contact(mesh, by_index, bonded, search, skip=None, tol_lateral=0.05):
    """Frictionless unilateral contact between every two bodies that are not bonded to each other, wherever their skins come
    within ``search`` [mm], on a mesh that is not conforming across the bodies (every body meshed on its own).

    Two passes, node to surface: every skin node P of body a near body b is projected on the closest skin triangle of b
    (six-node, shape functions N_c at the foot point x_c) with b's outward facet normal n there. The initial gap is
    g0 = (X_P - x_c) . n, and the overlap of the row

        p = -(u_P - sum_c N_c u_c) . n - g0 ,

    positive when P enters b. The row carries a one-sided spring (nonlinear.Unilateral): the contact transmits pressure
    only, opens freely and slides without friction. Then b's nodes on a. A node whose foot point is not along the normal
    (it lies beyond an edge of b: the lateral offset is more than ``tol_lateral`` of the distance) gets no row from that
    triangle; its neighbours and the other pass cover the edge. A node that already lies inside b (g0 < 0, the stacking
    leaves the modules overlapping) starts closed at its place (g0 = 0), the strain-free adjustment of the initial overclosure
    (Abaqus "adjust", Wriggers 2006, Sec. 5.1). The projection is kept for the run (small sliding).

    ``bonded``: set of frozenset({a, b}) bodies tied to each other, skipped. ``skip``: set of (P, b) the coincident-facet
    contact (contact_specs) already holds. Returns dict(nodes (R, 7), v (R, 7, 3), g0, area, ref, n_overlap, overlap_max)."""
    import trimesh
    X = np.asarray(mesh.nodes, float)
    skip = skip or set()
    tris, fac = {}, {}
    for (m, f), t in mesh.facet_tris.items():
        if f >= len(by_index[m]["faces"]):                       # a hole wall: the bearing of the bolt holds it
            continue
        tris.setdefault(m, []).append(np.asarray(t)); fac.setdefault(m, []).append(np.full(len(t), f))
    T = {m: np.vstack(v) for m, v in tris.items()}
    F = {m: np.concatenate(v) for m, v in fac.items()}
    allT = {m: np.vstack([np.asarray(t) for (mm, _), t in mesh.facet_tris.items() if mm == m]) for m in T}
    area = {m: lumped_areas(X, allT[m]) for m in T}
    nodes_of = {m: np.unique(allT[m]) for m in T}
    TM = {m: trimesh.Trimesh(X, T[m][:, :3], process=False) for m in T}
    box = {m: (X[nodes_of[m]].min(0) - search, X[nodes_of[m]].max(0) + search) for m in T}
    rows_n, rows_v, g0s, areas, refs, n_over, over_max = [], [], [], [], [], 0, 0.0
    for a in T:
        for b in T:
            if a == b or frozenset((a, b)) in bonded:
                continue
            lo, hi = box[b]
            P = nodes_of[a][np.all((X[nodes_of[a]] >= lo) & (X[nodes_of[a]] <= hi), axis=1)]
            P = np.array([p for p in P if (int(p), b) not in skip], dtype=int)
            if not len(P):
                continue
            c, d, tid = trimesh.proximity.closest_point(TM[b], X[P])
            near = d <= search
            for p, x_c, k in zip(P[near], c[near], tid[near]):
                n = np.asarray(by_index[b]["normals"][F[b][k]], float); n = n / np.linalg.norm(n)
                r = X[p] - x_c; g = float(r @ n)
                if np.linalg.norm(r - g * n) > tol_lateral * max(abs(g), 1.0):
                    continue
                t6 = T[b][k]
                z = trimesh.triangles.points_to_barycentric(X[t6[:3]][None], x_c[None])[0]
                z = np.clip(z, 0.0, None); z = z / z.sum()
                N = _tri_N(mesh, z)
                rows_n.append([p] + [int(q) for q in t6])
                rows_v.append([-n] + [N[i] * n for i in range(6)])
                if g < -1e-3:                                     # inside b, beyond round-off (coplanar pad faces sit at 1e-9)
                    n_over += 1; over_max = max(over_max, -g)
                g0s.append(max(g, 0.0)); areas.append(area[a].get(int(p), 0.0)); refs.append((int(a), -1, int(b), -1))
    return dict(nodes=np.array(rows_n, int).reshape(-1, 7), v=np.array(rows_v, float).reshape(-1, 7, 3), g0=np.array(g0s), area=np.array(areas),
                ref=refs, n_overlap=n_over, overlap_max=over_max)


def spec_force(spec, r):
    """The multiplier of a scalar constraint from the residual at the slave dofs of its
    node (Eq. handed): lambda = sum_s lam_w[s] r[slave_s], the force on the node along
    the direction d of the spec.  Zero for a spec that got no row."""
    if "slaves" not in spec:
        return 0.0
    return float(spec["lam_w"] @ r[spec["slaves"]])


def eliminate_node(node, specs, taken, tol=1e-8):
    """Master-slave rows of the scalar constraints ``specs`` of one node, D u_P = rhs
    with the rows d of the specs stacked into D (m x 3) and the rhs the linear forms
    in other dofs.  Dependent directions are dropped in the order given (contact
    before wall before head), the components of the node in ``taken`` (owned by a
    support or an imposed displacement) move to the right-hand side as masters, so
    that a fixed one contributes zero and an imposed one its value, and a pivoted QR
    of the free columns,
    D_f Pi = Q [R_s R_m], picks the m slave components,

        u_s = -R_s^{-1} R_m u_m + R_s^{-1} Q^T rhs ,

    as the support rows of Eq. qr do.  The multiplier of spec j is then lambda_j =
    (Q R_s^{-T} r_s)_j with r_s the residual at the slave dofs, stored on the spec as
    ``slaves`` and ``lam_w`` so that ``spec_force`` recovers it after a solve (for a
    single row it is r_k / d_k).  Returns the rows {slave dof: {master dof: w}}."""
    import scipy.linalg as sla
    free = [c for c in range(3) if 3 * node + c not in taken]
    if not free or not specs:
        return {}
    D, kept = [], []
    for sp in specs:
        cand = np.array(D + [sp["d"]])[:, free]
        if np.linalg.matrix_rank(cand, tol=tol) > len(D):
            D.append(np.asarray(sp["d"], dtype=float)); kept.append(sp)
    if not kept:                                                     # every row acts on components a support owns
        return {}
    D = np.array(D)
    m = len(kept)
    Q, R, piv = sla.qr(D[:, free], pivoting=True)
    Rs, Rm = R[:, :m], R[:, m:]
    s_comps = [free[int(p)] for p in piv[:m]]
    m_comps = [free[int(p)] for p in piv[m:]]
    Rsi = np.linalg.inv(Rs)
    Wm, Wr = -Rsi @ Rm, Rsi @ Q.T
    taken_c = [c for c in range(3) if c not in free]                 # components a support or an imposed displacement owns: masters of
    rows = {}                                                        # these rows (zero or the imposed value), so the row stays consistent
    for jj in range(m):
        row = {3 * node + m_comps[i]: float(Wm[jj, i]) for i in range(len(m_comps)) if abs(Wm[jj, i]) > 1e-14}
        for j in range(m):
            if abs(Wr[jj, j]) < 1e-14:
                continue
            for dof, w in kept[j]["rhs"].items():
                row[dof] = row.get(dof, 0.0) + float(Wr[jj, j] * w)
            for c in taken_c:
                if abs(D[j, c]) > 1e-14:
                    row[3 * node + c] = row.get(3 * node + c, 0.0) - float(Wr[jj, j] * D[j, c])
        rows[3 * node + s_comps[jj]] = {d: w for d, w in row.items() if abs(w) > 1e-14}
    L = Q @ Rsi.T
    for j, sp in enumerate(kept):
        sp["slaves"] = np.array([3 * node + c for c in s_comps], dtype=int)
        sp["lam_w"] = L[j].copy()
    return rows


def eliminate_nodes(specs, taken):
    """Rows of all scalar constraints, grouped per node and eliminated jointly (a node
    on a hole ring and a contact facet has a contact and a bearing constraint at
    once).  ``taken`` are the dofs supports and imposed displacements own."""
    by_node = {}
    for sp in specs:
        sp.pop("slaves", None); sp.pop("lam_w", None)
        by_node.setdefault(sp["node"], []).append(sp)
    rows = {}
    for node, sps in by_node.items():
        rows.update(eliminate_node(node, sps, taken))
    return rows


def contact_state(info, u, r):
    """Per slave node of a contact pair: lambda_P (the normal tie force, negative in
    compression), the gap g_P (positive = penetration), the tangential slip and the
    pressure p_P = -lambda_P / A_P.  ``u`` and ``r = K u - f`` are the full vectors."""
    out = []
    U = u[:3 * (len(u) // 3)].reshape(-1, 3)
    for d in info["nodes"]:
        P, n = d["node"], d["d"]
        um = sum(w * U[m] for w, m in zip(d["N"], d["masters"]))
        rel = U[P] - um
        g = float(rel @ n)
        slip = float(np.linalg.norm(rel - g * n))
        lam = spec_force(d, r)
        out.append(dict(P=P, lam=lam, gap=g, slip=slip, p=(-lam / d["area"]) if d["area"] > 0 else 0.0, area=d["area"]))
    return out


# ─── bolts: distributing coupling of a fastening point to the hole wall and the head annulus, shank as a beam ───

def _bolt_frame(u):
    """Right-handed frame (e1, e2, u) of a bolt axis ``u``."""
    e1, e2, n = _frame(np.asarray(u, dtype=float))
    return e1, e2, n


def bolt_point_sets(mesh, bolt, module):
    """Node sets of the fastening point of ``bolt`` in ``module``: the hole-wall nodes
    with their tributary areas and unit radial vectors, and the annulus under the head
    on the exit facet (r_b <= rho <= r_head) with its areas.  The reference point
    x_P is the mid-depth point of the hole on the axis."""
    from .mesh import radial
    k = bolt["hole"][module]
    h = mesh.holes[(module, k)]
    wall = mesh.facet_tris[(module, h["facet"])]
    w_nodes = np.unique(wall)
    w_area = lumped_areas(mesh.nodes, wall)
    e_r, rho = radial(mesh.nodes[w_nodes], h)
    exit_tris = mesh.facet_tris[(module, bolt["exit_facet"][module])]
    x_nodes = np.unique(exit_tris)
    _, rho_x = radial(mesh.nodes[x_nodes], h)
    ann = x_nodes[(rho_x <= bolt["r_head"] + 1e-6) & (rho_x >= bolt["r_b"] - 1e-6)]
    a_area = lumped_areas(mesh.nodes, exit_tris)
    p0, p1 = np.asarray(h["p0"], dtype=float), np.asarray(h["p1"], dtype=float)
    if len(ann) < 3:
        raise ValueError(f"bolt {bolt['index']}: the head annulus on facet {bolt['exit_facet'][module]} of module {module} has {len(ann)} nodes, refine the hole")
    return dict(module=module, hole=k, x_P=0.5 * (p0 + p1), p0=p0, p1=p1, t=float(np.linalg.norm(p1 - p0)),
                wall=w_nodes, wall_area=np.array([w_area[int(n)] for n in w_nodes]), e_r=e_r, rho=rho,
                annulus=ann, annulus_area=np.array([a_area[int(n)] for n in ann]), X=mesh.nodes)


def bolt_specs(sets, u, base, side, released=None):
    """Scalar constraints of one fastening point, a rigid shank section in its plate:
    the six generalised dofs ``base .. base+5`` in the bolt frame (v_1, v_2 along e_1,
    e_2, v_3 along the axis u, theta_1, theta_2, theta_3) are retained unknowns, and
    every coupled node follows the rigid motion of the shank in one direction,

        wall node i:   u_i . e_ri = (v + theta x r_i) . e_ri      (the shank bears on the wall, no drag along it),
        head node k:   u_k . n_h  = (v + theta x r_k) . n_h       (the head bears on the annulus, n_h into the plate),

    with r_i = x_i - x_P in the frame and n_h = +u on the reference plate (side 0,
    the head sits on the far face and pushes along the axis), -u on the placed
    plate (the nut).  Each is a spec ``{node, d, rhs}`` with rhs = {base + j: c_j},
    c = (d_f, r_f x d_f) the weights of (v, theta) in the frame, eliminated per node
    by ``eliminate_node``; theta_3 is seen by no row and is fixed.  The constraint
    force on a node is lambda d, positive when the shank or the head pushes the
    node into the plate (bearing).  ``released`` nodes (no bearing) get no spec but
    stay in the info for the overlap test.  Returns (specs, info)."""
    e1, e2, n = _bolt_frame(u)
    R = np.column_stack([e1, e2, n])                      # frame -> global
    n_h = n if side == 0 else -n
    specs, info = [], []
    items = [(int(nd), "wall", sets["e_r"][i], float(sets["wall_area"][i])) for i, nd in enumerate(sets["wall"])]
    items += [(int(nd), "head", n_h, float(sets["annulus_area"][i])) for i, nd in enumerate(sets["annulus"])]
    for node, kind, d, area in items:
        d = np.asarray(d, dtype=float)
        r_f = R.T @ (sets["X"][node] - sets["x_P"])
        d_f = R.T @ d
        c = np.concatenate([d_f, np.cross(r_f, d_f)])     # (v + theta x r) . d = v . d + theta . (r x d)
        rec = dict(node=node, kind=kind, d=d, c=c[:5], area=area, rhs={base + j: float(c[j]) for j in range(5) if abs(c[j]) > 1e-14})
        info.append(rec)
        if released is not None and node in released:
            continue
        specs.append(rec)
    return specs, dict(nodes=info, R=R, n_h=n_h, torsion=base + 5)


def beam_stiffness(E, nu, r, L):
    """Twelve-by-twelve Timoshenko beam of a circular shank (radius r, length L)
    between two fastening points, dofs per point in the bolt frame (v_1, v_2, v_3,
    theta_1, theta_2, theta_3) with v_3 along the axis.  Bending in the planes
    (e_1, u) and (e_2, u) with the shear correction kappa = 6(1+nu)/(7+6nu), axial
    E A / L, torsion G J / L (inactive, theta_3 is fixed)."""
    A, I, J = np.pi * r ** 2, np.pi * r ** 4 / 4, np.pi * r ** 4 / 2
    G = E / (2 * (1 + nu))
    kappa = 6 * (1 + nu) / (7 + 6 * nu)
    phi = 12 * E * I / (kappa * G * A * L ** 2)
    c = E * I / ((1 + phi) * L ** 3)
    # standard local beam: axis x, dofs (ux, uy, uz, tx, ty, tz) per node
    K = np.zeros((12, 12))
    ax = E * A / L
    K[np.ix_([0, 6], [0, 6])] += ax * np.array([[1, -1], [-1, 1]])
    K[np.ix_([3, 9], [3, 9])] += (G * J / L) * np.array([[1, -1], [-1, 1]])
    # bending in x-y (v = uy, rotation tz)
    K[np.ix_([1, 5, 7, 11], [1, 5, 7, 11])] += c * np.array([[12, 6 * L, -12, 6 * L], [6 * L, (4 + phi) * L ** 2, -6 * L, (2 - phi) * L ** 2],
                                                            [-12, -6 * L, 12, -6 * L], [6 * L, (2 - phi) * L ** 2, -6 * L, (4 + phi) * L ** 2]])
    # bending in x-z (w = uz, rotation ty)
    K[np.ix_([2, 4, 8, 10], [2, 4, 8, 10])] += c * np.array([[12, -6 * L, -12, -6 * L], [-6 * L, (4 + phi) * L ** 2, 6 * L, (2 - phi) * L ** 2],
                                                            [-12, 6 * L, 12, 6 * L], [-6 * L, (2 - phi) * L ** 2, 6 * L, (4 + phi) * L ** 2]])
    # local (x, y, z) = frame (u, e1, e2): standard dof s of node p <-> frame dof perm[s] of node p
    perm = [2, 0, 1, 5, 3, 4]
    Pm = np.zeros((12, 12))
    for p in range(2):
        for s_, f_ in enumerate(perm):
            Pm[6 * p + f_, 6 * p + s_] = 1.0
    return Pm @ K @ Pm.T, dict(A=A, I=I, W=I / r, J=J, kappa=kappa, phi=phi, L=L)

def interface_contact(mesh, by_index, bonded, skip=None, tol=1e-6):
    """Frictionless contact as a zero-thickness interface on a conforming mesh (mesh.mesh_conforming: a shared surface is
    meshed once, every body keeps its own copy of its nodes), the interface element of ATENA with K_tt = 0, f_t = 0, c = 0
    (user, 18 Nov 2026: "use the interface of the element, that they use the conforming mesh of the modules and it runs
    faster, as the nodes are already in contact, and you can simulate a frictionless contact with it").

    Every skin node P of body a that has a node Q of another body b at the same point (within ``tol`` of the size of the
    model), the two bodies not bonded, gives one row, node to node:

        p = -(u_P - u_Q) . n ,

    n the outward normal of the facet of b at Q that faces a facet of a at P (normals opposite), positive when P enters b. The row carries the one-sided spring of
    nonlinear.Unilateral over the tributary area of P: pressure only, it opens freely and slides without friction, no
    tension and no cohesion. One pass (each pair once), no search, no projection: the rows hold two nodes instead of seven.
    Pairs the coincident-facet contact of a bolted assembly already holds (``skip``) get no second row; the result may then
    hold no row at all, and no proximity search is added (the contact of the touching facets is the interface).
    ``bonded`` and ``skip`` as in proximity_contact. Returns the same dict, or None when the mesh holds no coincident pair
    (not conforming: proximity_contact then)."""
    from scipy.spatial import cKDTree
    X = np.asarray(mesh.nodes, float)
    skip = skip or set()
    allT, nrm = {}, {}
    for (m, f), t in mesh.facet_tris.items():
        allT.setdefault(m, []).append(np.asarray(t))
        if f < len(by_index[m]["faces"]):                        # a hole wall is not an interface (the bearing of the bolt holds it)
            n = np.asarray(by_index[m]["normals"][f], float); n = n / np.linalg.norm(n)
            for q in np.unique(np.asarray(t)):
                nrm.setdefault((m, int(q)), []).append(n)
    allT = {m: np.vstack(v) for m, v in allT.items()}
    area = {m: lumped_areas(X, allT[m]) for m in allT}
    owner = {}
    for m, T in allT.items():
        for q in np.unique(T):
            owner[int(q)] = m
    skin = np.array(sorted(owner), int)
    scale = float(np.linalg.norm(X[skin].max(0) - X[skin].min(0))) or 1.0
    pairs = cKDTree(X[skin]).query_pairs(tol * scale, output_type="ndarray")
    rows_n, rows_v, areas, refs = [], [], [], []
    for i, j in pairs:
        P, Q = int(skin[i]), int(skin[j])
        a, b = owner[P], owner[Q]
        if a == b or frozenset((a, b)) in bonded or (P, b) in skip or (Q, a) in skip:
            continue
        nb = nrm.get((b, Q)); na = nrm.get((a, P))
        if not nb or not na:
            continue
        D = np.array(nb) @ np.array(na).T                                       # the two facets that face each other: normals opposite
        ib, ia = np.unravel_index(int(np.argmin(D)), D.shape)                 # (at an edge or corner the node is on more facets)
        if D[ib, ia] > -0.5:
            continue                                                          # no facets facing each other: not a contact surface
        n = np.asarray(nb[ib], float)                                         # outward of b at the contact
        rows_n.append([P, Q] + [-1] * 5)
        rows_v.append([-n, n] + [np.zeros(3)] * 5)
        areas.append(0.5 * (area[a].get(P, 0.0) + area[b].get(Q, 0.0))); refs.append((int(a), -1, int(b), -1))
    if not len(pairs):
        return None                                                           # no coincident node at all: the mesh is not conforming
    return dict(nodes=np.array(rows_n, int).reshape(-1, 7), v=np.array(rows_v, float).reshape(-1, 7, 3), g0=np.zeros(len(rows_n)),
                area=np.array(areas), ref=refs, n_overlap=0, overlap_max=0.0,
                held=int(len(pairs)) - len(rows_n), interface=True)                           # the pairs the coincident-facet contact (skip) already holds
