"""Patch tests of the zero-thickness 3-D interface element (fesolver/interface3d.py, 29 Nov 2026; user: "so we have node to node
contact, that is not actually a contact, this is a 3d interface layer"): two Hex27 blocks with coincident interface nodes (the
blocks of tests/test_joint_matched.py), the element as node-pair rows with the Gauss-Lobatto weights of the Quad9 faces.

  uniform      a uniform pressure through the joint: t = K_nn [[u]] exactly at every node, also on unequal element widths
  shear        the upper block moved rigidly by (delta_t, 0, -delta_n): tau = min(K_tt delta_t, c + K_nn delta_n tan phi) at every
               pair and the resultant tau A (Mohr-Coulomb, the frictionless no-tension setting gives 0)
  tension      the upper block lifted: sigma = K_nn g up to f_t; beyond, the pairs break for good (history), compression only
  eccentric    a no-tension joint under an eccentric force: the compressed length against the closed form c = 3 (b/2 - e)
  rigid limit  K_nn -> infinity: the solution tends to the augmented Lagrangian of the matched pairs (MatchedContact)
  tangent      the tangent against central differences of the internal force (elastic, open, stick states)
"""
import numpy as np
import pytest

from fesolver import hex27 as hx
from fesolver.interface3d import Interface3D, Interface3DShear
from fesolver.joint_matched import MatchedContact, lobatto_weights, solve_static

from test_joint_matched import _dofs, _stiffness, _two_blocks

NRM = np.array([0.0, 0.0, -1.0])                                    # outward normal of the slave (upper block) facet


def _members(X, pairs, Q_up, n, K_nn, K_tt=0.0, f_t=0.0, c=0.0, tan_phi=0.0, failure="atena"):
    w = lobatto_weights(X, Q_up)
    W = np.array([w[int(s)] for s in pairs[:, 0]])
    v = np.stack([np.tile(NRM, (len(pairs), 1)), np.tile(-NRM, (len(pairs), 1))], axis=1)
    normal = Interface3D(n, pairs, v, W, K_nn, f_t=f_t)
    shear = None
    if K_tt > 0:
        t1, t2 = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
        T = np.array([[t1, -t1], [t2, -t2]] * len(pairs))
        shear = Interface3DShear(n, np.repeat(pairs, 2, axis=0), T, np.repeat(W, 2), normal, np.repeat(np.arange(len(pairs)), 2),
                                 K_tt, c=c, tan_phi=tan_phi, failure=failure)
    return normal, shear, W


@pytest.mark.parametrize("K_nn", [100.0, 3000.0])
def test_uniform_pressure_exact_traction(K_nn):
    E, nu, p = 30000.0, 0.2, 2.0
    X, H, H1, H2, pairs, Q_up, n1 = _two_blocks(nx=4, ny=2, widths=[10.0, 40.0, 15.0, 35.0])
    n = 3 * len(X)
    K = _stiffness(X, H, E, nu)
    top = np.array([h[hx.FACES[1]] for h in H2]); top = top[np.isclose(X[top].mean(axis=1)[:, 2], X[:, 2].max())]
    f = hx.surface_traction(X, top, (0.0, 0.0, -p), np.zeros(n))
    bottom = np.where(np.isclose(X[:, 2], 0.0))[0]
    fixed = np.unique(np.concatenate([_dofs(bottom, 2), _dofs(np.where(np.isclose(X[:, 0], 0.0))[0], 0),
                                      _dofs(np.where(np.isclose(X[:, 1], 0.0))[0], 1)]))
    normal, _, W = _members(X, pairs, Q_up, n, K_nn)
    u, _ = solve_static(K, f, fixed, contact=normal)
    assert np.allclose(normal.pressure(u), p, rtol=1e-9, atol=0.0)                  # no oscillation: the same pressure at every pair
    assert np.allclose(normal.overlap(u), p / K_nn, rtol=1e-9)                       # t = K_nn [[u]]
    assert abs(normal.force(u).sum() - p * 100.0 * 20.0) < 1e-9 * p * 2000.0


@pytest.mark.parametrize("failure", ["keep_cohesion", "atena"])
@pytest.mark.parametrize("dt,dn,c,tan_phi", [(0.01, 0.002, 0.5, 0.6), (0.2, 0.002, 0.5, 0.6), (0.05, 0.0, 0.0, 0.0)])
def test_shear_mohr_coulomb_rigid_blocks(dt, dn, c, tan_phi, failure):
    X, H, H1, H2, pairs, Q_up, n1 = _two_blocks(nx=3, ny=2)
    n = 3 * len(X)
    K_nn, K_tt = 1000.0, 400.0
    normal, shear, W = _members(X, pairs, Q_up, n, K_nn, K_tt=K_tt, c=c, tan_phi=tan_phi, failure=failure)
    u = np.zeros(n)
    up = np.arange(n1, len(X))
    u[_dofs(up, 0)] = dt                                            # the upper block moved rigidly: slip dt, overlap dn
    u[_dofs(up, 2)] = -dn
    sig = -K_nn * dn
    tau_ref = min(K_tt * dt, max(c - sig * tan_phi, 0.0))
    tau = shear.force(u)[0::2] / W
    assert np.allclose(normal.sigma(u), sig, rtol=1e-12)
    assert np.allclose(tau, tau_ref, rtol=1e-12), (tau.min(), tau.max(), tau_ref)
    assert np.allclose(shear.force(u)[1::2], 0.0, atol=1e-12)
    assert abs(shear.force(u).sum() - tau_ref * 100.0 * 20.0) < 1e-9 * max(tau_ref, 1e-9) * 2000.0
    if K_tt * dt > tau_ref:                                         # sliding: the committed plastic slip is dt - tau / K_tt
        shear.commit(u)
        assert np.allclose(shear.s_p[0::2], dt - tau_ref / K_tt)
        if failure == "keep_cohesion":
            assert np.allclose(shear.force(u)[0::2] / W, tau_ref)   # the same state after the commit
        else:                                                       # ATENA: the pair on the limit has failed, friction only
            if dn > 0:                                              # closed and sliding (dn = 0 with f_t = 0: an open pair, no shear)
                assert normal.failed.all() and normal.broken.all()
            assert np.allclose(shear.force(u)[0::2] / W, max(-sig * tan_phi, 0.0))


def test_frictionless_no_tension_setting():
    X, H, H1, H2, pairs, Q_up, n1 = _two_blocks(nx=2, ny=2)
    n = 3 * len(X)
    normal, shear, W = _members(X, pairs, Q_up, n, 1000.0)          # K_tt 0, f_t 0, c 0
    assert shear is None and normal.broken.all()
    u = np.zeros(n)
    u[_dofs(np.arange(n1, len(X)), 2)] = 0.01                       # lift: open, no force
    assert np.all(normal.force(u) == 0.0) and np.all(normal.stiff(u) == 0.0)
    u[_dofs(np.arange(n1, len(X)), 2)] = -0.01                      # push: K_nn
    assert np.allclose(normal.force(u), 1000.0 * 0.01 * W)


def test_tension_cutoff_breaks_for_good():
    X, H, H1, H2, pairs, Q_up, n1 = _two_blocks(nx=2, ny=2)
    n = 3 * len(X)
    K_nn, f_t = 1000.0, 2.0
    normal, _, W = _members(X, pairs, Q_up, n, K_nn, f_t=f_t)
    up = np.arange(n1, len(X))

    def lift(g):
        u = np.zeros(n); u[_dofs(up, 2)] = g
        return u
    u = lift(0.5 * f_t / K_nn)
    assert np.allclose(normal.sigma(u), 0.5 * f_t) and not normal.broken.any()
    normal.commit(u)
    assert not normal.broken.any()
    u = lift(2.0 * f_t / K_nn)                                       # beyond f_t: broken, no traction (already in the trial state)
    assert np.all(normal.sigma(u) == 0.0)
    normal.commit(u)
    assert normal.broken.all()
    assert np.all(normal.sigma(lift(0.5 * f_t / K_nn)) == 0.0)       # the history: no tension any more
    assert np.allclose(normal.sigma(lift(-0.001)), -K_nn * 0.001)    # compression as before


def test_eccentric_no_tension_against_closed_form():
    E, b, t, N = 30000.0, 120.0, 6.0, 1000.0
    nx = 48
    X, H, H1, H2, pairs, Q_up, n1 = _two_blocks(b=b, d=5.0, t_lo=t, t_up=20.0, nx=nx, ny=1, nz=1)
    n = 3 * len(X)
    K = _stiffness(X, H, E, 0.0, H_list=[H1, H2], E_list=[E, 1000.0 * E])
    e = b / 3.0
    x_load = b / 2 + e
    ztop = X[:, 2].max()
    line = np.where(np.isclose(X[:, 2], ztop) & np.isclose(X[:, 0], x_load, atol=1e-9))[0]
    f = np.zeros(n)
    f[_dofs(line, 2)] = -N / len(line)
    bottom = np.where(np.isclose(X[:, 2], 0.0))[0]
    fixed = np.unique(np.concatenate([_dofs(bottom, 0), _dofs(bottom, 2), _dofs(np.arange(len(X)), 1), _dofs([int(line[0])], 0)]))
    normal, _, W = _members(X, pairs, Q_up, n, 1e3 * E / t)          # stiff against the layer (E / t): the layer is the Winkler bed
    u, _ = solve_static(K, f, fixed, contact=normal)
    F = normal.force(u)
    xs = X[pairs[:, 0], 0]
    assert abs(F.sum() - N) < 1e-6 * N
    assert abs((F * xs).sum() / F.sum() - x_load) < 1e-6 * b
    closed = np.unique(np.round(xs[F > 1e-9 * N], 9))
    opened = np.unique(np.round(xs[F <= 1e-9 * N], 9))
    c_fe = b - 0.5 * (opened.max() + closed.min())
    assert abs(c_fe - 3.0 * (b / 2 - e)) <= 2 * b / (2 * nx), c_fe


def test_rigid_limit_is_the_augmented_lagrangian():
    """K_nn -> infinity: the displacement of the eccentric case tends to the augmented-Lagrangian (exact pairing) solution, the
    difference falling about as 1 / K_nn."""
    E, b, t, N = 30000.0, 120.0, 6.0, 1000.0
    X, H, H1, H2, pairs, Q_up, n1 = _two_blocks(b=b, d=5.0, t_lo=t, t_up=20.0, nx=24, ny=1, nz=1)
    n = 3 * len(X)
    K = _stiffness(X, H, E, 0.0)
    x_load = b / 2 + b / 3.0
    line = np.where(np.isclose(X[:, 2], X[:, 2].max()) & np.isclose(X[:, 0], x_load, atol=1e-9))[0]
    f = np.zeros(n); f[_dofs(line, 2)] = -N / len(line)
    bottom = np.where(np.isclose(X[:, 2], 0.0))[0]
    fixed = np.unique(np.concatenate([_dofs(bottom, 0), _dofs(bottom, 2), _dofs(np.arange(len(X)), 1), _dofs([int(line[0])], 0)]))
    w = lobatto_weights(X, Q_up)
    W = np.array([w[int(s)] for s in pairs[:, 0]])
    v = np.stack([np.tile(NRM, (len(pairs), 1)), np.tile(-NRM, (len(pairs), 1))], axis=1)
    u_al, _ = solve_static(K, f, fixed, contact=MatchedContact(n, pairs, v, W, E / t, tol_p=1e-12, max_aug=200))
    err = []
    for K_nn in (1e2 * E / t, 1e4 * E / t):
        u, _ = solve_static(K, f, fixed, contact=Interface3D(n, pairs, v, W, K_nn))
        err.append(np.abs(u - u_al).max() / np.abs(u_al).max())
    assert err[1] < 1e-3 and err[1] < 0.05 * err[0], err


def _fd_tangent(member, u, h=1e-7):
    n = len(u)
    K = member.tangent(u).toarray()
    dofs = np.unique(member.fi.ravel())
    Kfd = np.zeros((n, len(dofs)))
    for j, d in enumerate(dofs):
        up, um = u.copy(), u.copy()
        up[d] += h; um[d] -= h
        fp, fm = np.zeros(n), np.zeros(n)
        member.add(up, fp); member.add(um, fm)
        Kfd[:, j] = (fp - fm) / (2 * h)
    return np.abs(K[:, dofs] - Kfd).max() / max(np.abs(K[:, dofs]).max(), 1e-30)


def test_tangent_against_finite_differences():
    X, H, H1, H2, pairs, Q_up, n1 = _two_blocks(nx=2, ny=1)
    n = 3 * len(X)
    rng = np.random.default_rng(1)
    up = np.arange(n1, len(X))
    for state, (dz, dx) in {"closed+stick": (-0.01, 0.001), "open": (0.01, 0.0)}.items():
        normal, shear, W = _members(X, pairs, Q_up, n, 1000.0, K_tt=300.0, f_t=0.0, c=50.0, tan_phi=0.5)
        u = 1e-5 * rng.standard_normal(n)
        u[_dofs(up, 2)] += dz; u[_dofs(up, 0)] += dx
        assert _fd_tangent(normal, u) < 1e-6, state
        if state != "open":
            assert _fd_tangent(shear, u) < 1e-6, state


# ------------------------------------------------------------------------------------------------ iteration 2 (29 Nov 2026)
def _q9_from(corner_map):
    """The nine points (VTK 28 order) of a Quad9 face from a map of the natural coordinates (xi, eta) -> (x, y)."""
    from fesolver.hex27 import Q9NAT
    return np.array([list(corner_map(xi, eta)) + [0.0] for xi, eta in Q9NAT])


def _consistent(X):
    """int N_a dA of the Quad9 face by the 6 x 6 Gauss rule (the consistent nodal weights)."""
    from fesolver.hex27 import quad9_shape
    g, gw = np.polynomial.legendre.leggauss(6)
    pts = np.array([[a, b] for a in g for b in g])
    W = np.array([a * b for a in gw for b in gw])
    N, dN = quad9_shape(pts)
    T = np.einsum("ai,paj->pij", X, dN)
    J = np.linalg.norm(np.cross(T[..., 0], T[..., 1]), axis=-1)
    return (N * (J * W)[:, None]).sum(0)


@pytest.mark.parametrize("deg", [45.0, 22.5])
@pytest.mark.parametrize("outer", ["arc", "square"])
def test_lobatto_weights_on_curved_o_grid_faces(deg, outer):
    """A face of the O-grid ring around a bolt hole (inner edge on the hole circle r 5 mm, outer edge on a circle r 20 mm or on the
    straight side of the O-grid square, 45 or 22.5 deg): the Lobatto weights are positive and sum to the face area (so a uniform
    traction has the exact resultant), and they differ node by node from the consistent int N_a dA by at most 10 % (measured 29 Nov
    2026: 2.9 % / 0.8 % on the annulus, 8.9 % / 1.9 % with the square side; review I4)."""
    th = np.radians(deg)

    def f(xi, eta):
        s, t = (xi + 1) / 2, th * (eta + 1) / 2
        inner = 5.0 * np.array([np.cos(t), np.sin(t)])
        if outer == "arc":
            out = 20.0 * np.array([np.cos(t), np.sin(t)])
        else:
            out = np.array([20.0, 20.0 * (np.tan(t) if eta != 0 else np.tan(th) / 2)])
        return inner + s * (out - inner)

    X = _q9_from(f)
    w = lobatto_weights(X, np.arange(9)[None])
    wl = np.array([w[a] for a in range(9)])
    cons = _consistent(X)
    assert (wl > 0).all()
    assert abs(wl.sum() - cons.sum()) <= 1e-12 * cons.sum()
    assert np.abs(wl - cons).max() / cons.max() < 0.10
    assert (np.abs(wl - cons) / cons).max() < 0.10


def test_lobatto_weights_on_a_collapsed_wedge_face():
    """A wedge-tip face (Quad9 with corners 2 and 3 on one point: a triangle 30 x 20 mm): the weights are >= 0, zero on the collapsed
    edge (its nodes coincide; the pair there carries no row of its own on this face) and sum to the triangle's area exactly."""
    C = np.array([[0, 0], [30, 0], [0, 20], [0, 20]], float)

    def f(xi, eta):
        N = np.array([(1 - xi) * (1 - eta), (1 + xi) * (1 - eta), (1 + xi) * (1 + eta), (1 - xi) * (1 + eta)]) / 4
        return N @ C

    X = _q9_from(f)
    w = lobatto_weights(X, np.arange(9)[None])
    wl = np.array([w[a] for a in range(9)])
    assert (wl >= 0).all() and wl[[2, 3, 6]].max() == 0.0
    assert abs(wl.sum() - 300.0) < 1e-10


def _blocks_solve(K_nn, f_t, N=6000.0, criteria=None, max_iter=60, n_steps=4, tol=1e-8):
    """The two blocks with the interface layer as a member of nonlinear.solve (elastic blocks, an eccentric load)."""
    from fesolver import nonlinear as nl
    from fesolver.cementitious2 import Cementitious2
    b = 120.0
    X, H, H1, H2, pairs, Q_up, n1 = _two_blocks(b=b, d=20.0, t_lo=20.0, t_up=20.0, nx=12, ny=1, nz=1)
    n = 3 * len(X)
    ztop = X[:, 2].max()
    line = np.where(np.isclose(X[:, 2], ztop) & np.isclose(X[:, 0], b / 2 + b / 3, atol=1e-9))[0]
    f = np.zeros(n)
    f[3 * line + 2] = -N / len(line)
    bottom = np.where(np.isclose(X[:, 2], 0.0))[0]
    fixed = {int(d): 0.0 for d in np.unique(np.concatenate([3 * bottom, 3 * bottom + 2, 3 * np.arange(len(X)) + 1, [3 * int(line[0])]]))}
    normal, _, W = _members(X, pairs, Q_up, n, K_nn, f_t=f_t)
    mat = Cementitious2(E=30000.0, nu=0.2, ft=1e3, fc=-1e4, Gf=0.1, wd=-0.5, fc0=-1e4, eps_cp=-0.002, fc_red=None,
                        crush_kills_tension=False, band="projected")
    kw = dict(criteria=criteria, crit_tol=(1e-6, 1e-6, 1e-6, 1e-9)) if criteria else {}
    r = nl.solve(X, H, mat, fixed, fext=f, extra=dict(n=0, K=None, springs=[normal]), n_steps=n_steps, ngp=27, element="HEX27",
                 implicit=True, update_tangent=True, tol=tol, max_iter=max_iter, log=lambda s: None, reaction_dofs=3 * bottom + 2, **kw)
    return r, normal, W, X, pairs


@pytest.mark.parametrize("criteria", [None, "atena"])
def test_interface_layer_through_nonlinear_solve(criteria):
    """The layer as a member of the production solver (review I4): the joint carries the load (resultant = 6 kN to 1e-6), the open
    pairs carry nothing, the pairs whose tension exceeded f_t are broken for good, and the history is committed once per accepted
    increment with either convergence criteria (review I2)."""
    r, normal, W, X, pairs = _blocks_solve(K_nn=3000.0, f_t=0.02, criteria=criteria)
    u = r["u"]
    F = normal.force(u)
    assert abs(F.sum() - 6000.0) < 6e-3
    sig = normal.sigma(u)
    assert (sig <= 0.02 + 1e-9).all()                               # an intact pair carries tension up to f_t
    assert (sig[normal.broken] <= 1e-12).all()                      # a broken pair carries compression only
    assert normal.broken.any() and (~normal.broken).any()           # some pairs broke (lifted end), the compressed ones did not
    assert normal.n_commit == 4                                     # one commit per accepted increment
    assert np.allclose(F[normal.broken & (sig >= 0)], 0.0)          # the open broken pairs carry nothing


def test_history_committed_on_a_best_iterate_increment():
    """An increment accepted without convergence (max_iter 1: the best iterate is kept) still commits the history (review I2)."""
    r, normal, *_ = _blocks_solve(K_nn=3000.0, f_t=0.5, max_iter=1, n_steps=3, tol=1e-14)
    assert normal.n_commit == 3


def test_atena_failure_friction_kmin_and_fd():
    """(user, 29 Nov 2026: "the zero thickness should have a mohr coulomb law like atena"): an intact pair keeps its cohesion with
    f_t = 0 in compression; a pair that opened loses it for good and, open, keeps K_tt,min; force and stiffness of the stick and the
    open states agree with finite differences."""
    from fesolver import nonlinear as nl
    X, H, H1, H2, pairs, Q_up, n1 = _two_blocks(nx=3, ny=2)
    n = 3 * len(X)
    K_nn, K_tt, c, tan_phi = 1000.0, 400.0, 0.5, 0.6
    normal, shear, W = _members(X, pairs, Q_up, n, K_nn, K_tt=K_tt, c=c, tan_phi=tan_phi)
    up = np.arange(n1, len(X))
    u = np.zeros(n); u[_dofs(up, 0)] = 0.2; u[_dofs(up, 2)] = -0.002       # closed, sliding: c - sigma tan phi = 1.7
    assert np.allclose(shear.force(u)[0::2] / W, 1.7)
    u_open = np.zeros(n); u_open[_dofs(up, 2)] = 0.01                          # the pair opens: committed as failed
    normal.commit(u_open); shear.commit(u_open)
    assert normal.failed.all()
    assert np.allclose(shear.force(u)[0::2] / W, 2.0 * tan_phi)                # closed again: friction only, no cohesion
    nl.set_min_stiffness([normal, shear], 1e-3)
    assert shear.k_min == 1e-3
    u2 = u_open.copy(); u2[_dofs(up, 0)] = 0.05
    assert np.allclose(shear.stiff(u2)[0::2], 1e-3 * shear.kappa[0::2])        # open failed pair: K_tt,min
    assert _fd_tangent(shear, u2) < 1e-6                                       # open failed pair: K_tt,min, consistent
    stick = np.zeros(n); stick[_dofs(up, 2)] = -0.002; stick[_dofs(up, 0)] = 1e-4  # closed, below the friction limit
    assert _fd_tangent(shear, stick) < 1e-6
