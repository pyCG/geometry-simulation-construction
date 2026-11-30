"""Patch tests of the matched joint (fesolver/joint_matched.py, 28 Nov 2026): two Hex27 blocks stacked with coincident interface
nodes, one row per node pair, Gauss-Lobatto weights, frictionless no-tension contact by the augmented Lagrangian.

  uniform     a uniform pressure through the joint: the contact pressure equals the load at every node (no oscillation, also on
              unequal element widths), the overlap below the tolerance, independent of rho
  eccentric   a no-tension joint under an eccentric normal force (e = b/3 > b/6): the compressed length against the closed form
              c = 3 (b/2 - e) of a rigid block on a Winkler layer, the resultant and its moment exact
  opening     the upper block pulled up: every row open, no contact force, the gap = the imposed lift
  clearance   rows with an initial gap g0 (the clearance (d_open - d_b) / 2 of a bolt hole): no force until the gap closes, then
              the force of the closed joint at the displacement minus g0
"""
import numpy as np
import pytest
import scipy.sparse as sp

from fesolver import hex27 as hx
from fesolver.joint_matched import MatchedContact, lobatto_weights, solve_static


def _stretch(P, widths, axis=0):
    """Map the lattice coordinate along ``axis`` piecewise linearly so the elements get the widths given (mid nodes stay at the
    middle: the elements stay affine)."""
    x = P[:, axis]
    n = len(widths)
    edges = np.concatenate([[0.0], np.cumsum(widths)])
    t = x / x.max() * n                                       # 0 .. n in element units
    k = np.minimum(t.astype(int), n - 1)
    P = P.copy()
    P[:, axis] = edges[k] + (t - k) * np.asarray(widths)[k]
    return P


def _two_blocks(b=100.0, d=20.0, t_lo=20.0, t_up=20.0, nx=4, ny=1, nz=2, widths=None):
    """Lower block [0, b] x [0, d] x [0, t_lo], upper block on top, each its own nodes; returns X, H, the top quads of the lower
    block and the bottom quads of the upper one (Quad9), and the node pairs (lower, upper) of the interface."""
    P1, H1 = hx.box_mesh(b, d, t_lo, nx, ny, nz)
    P2, H2 = hx.box_mesh(b, d, t_up, nx, ny, nz, origin=(0.0, 0.0, t_lo))
    if widths is not None:
        P1, P2 = _stretch(P1, widths), _stretch(P2, widths)
    X = np.vstack([P1, P2]); H = np.vstack([H1, H2 + len(P1)])
    lo = np.where(np.isclose(P1[:, 2], t_lo))[0]
    up = np.where(np.isclose(P2[:, 2], t_lo))[0] + len(P1)
    order_lo = np.lexsort((X[lo, 1], X[lo, 0])); order_up = np.lexsort((X[up, 1], X[up, 0]))
    pairs = np.column_stack([up[order_up], lo[order_lo]])         # slave = upper block, master = lower block
    assert np.abs(X[pairs[:, 0]] - X[pairs[:, 1]]).max() < 1e-12
    F = hx.FACES[0]                                                # -z face of the upper elements: the contact face of the slave
    Q_up = np.array([h[F] for h in H2 + len(P1)])
    Q_up = Q_up[np.isclose(X[Q_up].mean(axis=1)[:, 2], t_lo)]
    return X, H, H1, H2 + len(P1), pairs, Q_up, len(P1)


def _contact(X, pairs, Q_up, n, rho, g0=None, tol_p=1e-9):
    w = lobatto_weights(X, Q_up)
    nrm = np.array([0.0, 0.0, -1.0])                               # the outward normal of the slave (upper block) facet
    v = np.stack([np.tile(nrm, (len(pairs), 1)), np.tile(-nrm, (len(pairs), 1))], axis=1)
    return MatchedContact(n, pairs, v, np.array([w[int(s)] for s in pairs[:, 0]]), rho, g0=g0, tol_p=tol_p)


def _stiffness(X, H, E, nu, H_list=None, E_list=None):
    if E_list is None:
        return hx.stiffness(X, H, E, nu)
    K = None
    for Hk, Ek in zip(H_list, E_list):
        Kk = hx.stiffness(X, Hk, Ek, nu)
        K = Kk if K is None else K + Kk
    return K


def _dofs(nodes, comp):
    return 3 * np.asarray(nodes, int) + comp


@pytest.mark.parametrize("rho_factor", [0.1, 1.0, 10.0])
def test_uniform_pressure_no_oscillation(rho_factor):
    E, nu, p = 30000.0, 0.2, 2.0
    X, H, H1, H2, pairs, Q_up, n1 = _two_blocks(nx=4, ny=2, widths=[10.0, 40.0, 15.0, 35.0])
    n = 3 * len(X)
    K = _stiffness(X, H, E, nu)
    top = np.array([h[hx.FACES[1]] for h in H2]); top = top[np.isclose(X[top].mean(axis=1)[:, 2], X[:, 2].max())]
    f = hx.surface_traction(X, top, (0.0, 0.0, -p), np.zeros(n))
    bottom = np.where(np.isclose(X[:, 2], 0.0))[0]
    fixed = np.unique(np.concatenate([_dofs(bottom, 2), _dofs(np.where(np.isclose(X[:, 0], 0.0))[0], 0),
                                      _dofs(np.where(np.isclose(X[:, 1], 0.0))[0], 1)]))
    con = _contact(X, pairs, Q_up, n, rho_factor * E / 20.0)
    u, info = solve_static(K, f, fixed, contact=con)
    lam = con.pressure(u)
    assert np.allclose(lam, p, rtol=1e-8, atol=0.0), (lam.min(), lam.max())
    assert con.overlap(u).max() < 1e-8
    assert abs(con.force(u).sum() - p * 100.0 * 20.0) < 1e-8 * p * 2000.0


def test_eccentric_no_tension_against_closed_form():
    """A stiff block (1000 E) on a layer (E, nu = 0, the Winkler layer of the closed form: a column carries E delta / t), a line
    force N at e = b / 3 from the centre: the joint opens over b - c, c = 3 (b/2 - e) = b / 2."""
    E, b, t, N = 30000.0, 120.0, 6.0, 1000.0
    nx = 48                                                               # 2.5 mm elements: the load line x = b/2 + e = 100 on a node line
    X, H, H1, H2, pairs, Q_up, n1 = _two_blocks(b=b, d=5.0, t_lo=t, t_up=20.0, nx=nx, ny=1, nz=1)
    n = 3 * len(X)
    K = _stiffness(X, H, E, 0.0, H_list=[H1, H2], E_list=[E, 1000.0 * E])
    e = b / 3.0
    x_load = b / 2 + e
    ztop = X[:, 2].max()
    line = np.where(np.isclose(X[:, 2], ztop) & np.isclose(X[:, 0], x_load, atol=1e-9))[0]
    assert len(line), "the load line must lie on a node line"
    f = np.zeros(n)
    f[_dofs(line, 2)] = -N / len(line)
    bottom = np.where(np.isclose(X[:, 2], 0.0))[0]
    fixed = np.unique(np.concatenate([_dofs(bottom, 0), _dofs(bottom, 2), _dofs(np.arange(len(X)), 1),
                                      _dofs([int(line[0])], 0)]))
    con = _contact(X, pairs, Q_up, n, 10.0 * E / (b / nx))
    u, info = solve_static(K, f, fixed, contact=con)
    F = con.force(u)
    xs = X[pairs[:, 0], 0]
    assert abs(F.sum() - N) < 1e-6 * N                                    # the resultant
    assert abs((F * xs).sum() / F.sum() - x_load) < 1e-6 * b               # its line of action: the moment N e
    closed = np.unique(np.round(xs[F > 1e-9 * N], 9))
    opened = np.unique(np.round(xs[F <= 1e-9 * N], 9))
    c_fe = b - 0.5 * (opened.max() + closed.min()) if closed.min() > 0 else None
    c_fe = b - closed.min() if c_fe is None else c_fe
    c_cf = 3.0 * (b / 2 - e)
    h_node = b / (2 * nx)                                                  # the node spacing of the Hex27 face
    assert abs(c_fe - c_cf) <= 2 * h_node, (c_fe, c_cf)
    assert con.overlap(u).max() < 1e-9 + con.tol_p


def test_opening_under_tension_zero_traction():
    E, nu, delta = 30000.0, 0.2, 0.05
    X, H, H1, H2, pairs, Q_up, n1 = _two_blocks(nx=3, ny=2)
    n = 3 * len(X)
    K = _stiffness(X, H, E, nu)
    bottom = np.where(np.isclose(X[:, 2], 0.0))[0]
    top = np.where(np.isclose(X[:, 2], X[:, 2].max()))[0]
    fixed = np.concatenate([_dofs(bottom, 0), _dofs(bottom, 1), _dofs(bottom, 2), _dofs(top, 0), _dofs(top, 1), _dofs(top, 2)])
    values = np.concatenate([np.zeros(3 * len(bottom)), np.zeros(2 * len(top)), np.full(len(top), delta)])
    con = _contact(X, pairs, Q_up, n, E / 20.0)
    u, info = solve_static(K, np.zeros(n), fixed, values=values, contact=con)
    assert np.all(con.force(u) == 0.0)
    assert np.allclose(-con.overlap(u), delta, atol=1e-12)                  # the gap: the lift of the upper block
    r = K @ u
    assert np.abs(r[_dofs(top, 2)]).sum() < 1e-8                            # no force needed to lift it


def test_clearance_no_force_until_gap_closes():
    """Rows with an initial gap g0 (the clearance of a bolt hole, (d_open - d_b) / 2): pushing the upper block down by delta, no
    force while delta < g0; beyond, the force of the joint without gap at delta - g0."""
    E, nu, g0 = 30000.0, 0.2, 0.25
    X, H, H1, H2, pairs, Q_up, n1 = _two_blocks(nx=2, ny=2)
    n = 3 * len(X)
    K = _stiffness(X, H, E, nu)
    bottom = np.where(np.isclose(X[:, 2], 0.0))[0]
    top = np.where(np.isclose(X[:, 2], X[:, 2].max()))[0]

    def push(delta, gap):
        fixed = np.concatenate([_dofs(bottom, 0), _dofs(bottom, 1), _dofs(bottom, 2), _dofs(top, 0), _dofs(top, 1), _dofs(top, 2)])
        values = np.concatenate([np.zeros(3 * len(bottom)), np.zeros(2 * len(top)), np.full(len(top), -delta)])
        con = _contact(X, pairs, Q_up, n, 10 * E / 20.0, g0=np.full(len(pairs), gap))
        u, _ = solve_static(K, np.zeros(n), fixed, values=values, contact=con)
        return con.force(u).sum(), con
    F_half, c = push(0.5 * g0, g0)
    assert F_half == 0.0 and c.closed(np.zeros(n)).sum() == 0
    F_two, _ = push(2.0 * g0, g0)
    F_ref, _ = push(1.0 * g0, 0.0)
    assert F_two > 0 and abs(F_two - F_ref) < 1e-6 * F_ref


def test_lobatto_weights_positive_and_exact_on_affine_faces():
    X, H = hx.box_mesh(30.0, 20.0, 10.0, 3, 2, 1)
    Q = np.array([h[hx.FACES[1]] for h in H])
    w = lobatto_weights(X, Q)
    assert min(w.values()) > 0
    f = hx.surface_traction(X, Q, (0.0, 0.0, 1.0))
    for k, wk in w.items():
        assert abs(f[3 * k + 2] - wk) < 1e-10                             # = int N_a dA (consistent nodal force of a unit pressure)


def _plate(index, x0, x1, y0, y1, z0, slope, h, holes=()):
    """A plate extruded along z by h, its lower face z = z0 + slope y, as a solid of geometry.assembly_solids."""
    from fesolver.real_assembly import _solid
    zl = lambda y: z0 + slope * y                                     # noqa: E731
    X = [[x0, y0, zl(y0)], [x1, y0, zl(y0)], [x1, y1, zl(y1)], [x0, y1, zl(y1)]]
    X = X + [[x, y, z + h] for x, y, z in X]
    faces = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
    s = _solid(index, "P", np.array(X, float), faces, (np.eye(3), np.zeros(3)), "plate")
    s["holes"] = [dict(h) for h in holes]
    return s


def _stacked_plates(with_hole=True):
    slope, h = 0.5, 15.0
    n = np.array([0.0, -slope, 1.0]); n /= np.linalg.norm(n)
    c = np.array([65.0, 50.0, slope * 50.0 + h])                      # the bolt axis on the contact plane
    t = h * n[2]                                                      # the plate thickness along its normal
    holes_a = [dict(p0=c - t * n, p1=c, r=5.0, r_head=10.0, bolt=0)] if with_hole else []
    holes_b = [dict(p0=c, p1=c + t * n, r=5.0, r_head=10.0, bolt=0)] if with_hole else []
    A = _plate(0, 0.0, 100.0, 0.0, 80.0, 0.0, slope, h, holes_a)
    B = _plate(1, 30.0, 130.0, 20.0, 100.0, h, slope, h, holes_b)
    return [A, B]


def test_matched_mesh_two_plates_node_for_node():
    """Two inclined plates stacked with an offset in plan and a bolt through both: the contact region R = [30, 100] x [20, 80] in
    plan, meshed on both sides node for node (the master's quads and the O-grid registered on the contact plane)."""
    from fesolver.joint_matched import mesh_assembly_matched
    from fesolver.swept_mesh import mesh_assembly_swept
    solids = _stacked_plates()
    m = mesh_assembly_matched(solids, 12.7, n_layers=2, planes=(0.5,), tips="wedge", element="HEX27")
    J = m.joint
    assert len(J["regions"]) == 1 and J["unmatched"] == 0
    assert J["mismatch"] < 1e-6
    reg = J["per_region"][0]
    assert reg["slave_nodes"] == reg["master_nodes"] == J["n_pairs"]
    hole = np.pi * 5.0 ** 2
    assert abs(reg["area_slave"] - reg["area_master"]) < 1e-6 * reg["area"]
    assert abs(reg["area_slave"] - (reg["area"] - hole)) < 0.01 * hole              # the O-grid ring is a polygon of the circle
    assert m.quality["refused"] == 0
    # the meshes of before do not match on R (each plate meshed on its own)
    m0 = mesh_assembly_swept(_stacked_plates(), 12.7, n_layers=2, planes=(0.5,), tips="wedge", element="HEX27")
    from fesolver.joint_matched import check_match, colours
    info0 = check_match(m0, J["regions"], J["colours"])
    assert info0["mismatch"] > 1e-3
