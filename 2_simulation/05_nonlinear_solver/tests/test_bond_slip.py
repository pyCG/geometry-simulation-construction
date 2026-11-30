"""Roving bond-slip (nonlinear.Reinforcement bond="slip", BondLaw, 28 Nov 2026; user: "path following + crack band per Gauss point
+ roving bond-slip").

  * pull-out: one roving in a rigid block (every host node fixed), its loaded end pulled out by the slip delta; the force against the
    closed form of the bond law, the 1D problem E A s'' = T(s) with a free far end, integrated from that end (s(L) = s_f, s'(L) = 0)
    for every free-end slip s_f: P = E A s'(0), delta = s(0);
  * perfect-bond limit: a bond a thousand times stiffer than the roving gives the run of bond="perfect";
  * the default is bond="perfect", a bond law is refused when it is not one;
  * the roving nodes: the pieces of one roving share their ends, a warp and a weft roving that cross keep their own.
"""
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from fesolver import hex27 as h27
from fesolver import nonlinear as nl
from fesolver.cementitious2 import Cementitious2

AR, ER = 1.85, 105000.0


def _c2():
    return Cementitious2(E=30000.0, nu=0.2, ft=3.0, fc=-40.0, Gf=0.1, wd=-0.5, fc0=-30.0, eps_cp=-0.002, fc_red=None, crush_kills_tension=False, band="volume")


def _closed_form(law, Lb):
    EA = ER * AR

    def one(sf):
        r = solve_ivp(lambda x, y: [y[1], float(law.envelope(y[0])) / EA], (0.0, Lb), [sf, 0.0], rtol=1e-11, atol=1e-14, max_step=Lb / 400)
        return r.y[0, -1], EA * r.y[1, -1]
    sfs = np.r_[np.geomspace(1e-6, law.s_1, 60), np.linspace(law.s_1, 1.5, 120)[1:]]
    return np.array([one(x) for x in sfs])


def test_pull_out_follows_the_closed_form():
    Lb, H = 40.0, 20.0
    law = nl.BondLaw(T_max=20.0, s_1=0.05, s_2=0.1, s_3=1.0, T_f=0.3)
    X, Hx = h27.box_mesh(Lb, H, H, 4, 1, 1)
    bars = [(np.array([0.0, H / 2, H / 2]), np.array([Lb, H / 2, H / 2]), AR, "warp")]
    rf = nl.Reinforcement(X, Hx, bars, E_r=ER, f_y=1e6, eps_y=1e6 / ER, step=2.0, element="HEX27", pieces="host", bond="slip", bond_law=law)
    rf.attach(3 * len(X))
    assert rf.n_slip == rf.n_pieces + 1                                      # one chain of nodes
    d0 = int(rf.slip_dofs[np.argmin(rf.xyz[:, 0])])
    dmax = 1.2
    r = nl.solve(X, Hx, _c2(), {d: 0.0 for d in range(3 * len(X))}, {d0: -dmax}, reinf=rf, n_steps=60, ngp=27, element="HEX27",
                 implicit=True, update_tangent=True, tol=1e-6, max_iter=100, log=lambda s: None)
    h = r["hist"]
    delta = np.array(h["lam"]) * dmax; P = -np.array(h["reaction"])
    assert (np.array(h["resid"]) <= 1e-6).all()
    cf = _closed_form(law, Lb)
    assert np.all(np.diff(cf[:, 0]) > 0)                                    # no snap-back at this embedment
    Pc = np.interp(delta, cf[:, 0], cf[:, 1])
    assert np.abs(P - Pc).max() < 0.005 * cf[:, 1].max()                      # within 0.5 % of the peak over the whole curve
    assert abs(P.max() - cf[:, 1].max()) < 0.005 * cf[:, 1].max()
    assert abs(P[-1] - law.T_f * law.T_max * Lb) < 1e-3 * P.max()           # fully debonded: the friction over the embedment


def test_stiff_bond_gives_perfect_bond():
    X, Hx = h27.box_mesh(200.0, 40.0, 20.0, 10, 2, 2)
    left = np.flatnonzero(np.abs(X[:, 0]) < 1e-9); right = np.flatnonzero(np.abs(X[:, 0] - 200.0) < 1e-9)
    fixed = {3 * int(p) + c: 0.0 for p in left for c in range(3)}
    pres = {3 * int(p) + 2: -3.0 for p in right}
    bars = [((0.0, 10.0, 16.0), (200.0, 10.0, 16.0), 1.0, "warp"), ((0.0, 30.0, 16.0), (200.0, 30.0, 16.0), 1.0, "warp")]
    kw = dict(n_steps=6, max_iter=40, tol=1e-3, ngp=27, implicit=True, update_tangent=True, ls="crisfield", element="HEX27", log=lambda s: None)
    out = {}
    for bond in ("perfect", "slip"):
        rf = nl.Reinforcement(X, Hx, bars, E_r=120000.0, f_y=1500.0, eps_y=1500.0 / 120000.0, step=10.0, element="HEX27", pieces="host", bond=bond,
                              bond_law=dict(T_max=1e5, s_1=1e-4, s_2=1.0, s_3=2.0, T_f=1.0))       # k0 = 1e9 N/mm2 against E_r A / l = 1.2e4 N/mm
        out[bond] = (nl.solve(X, Hx, _c2(), dict(fixed), dict(pres), reinf=rf, **kw), rf)
    (a, _), (b, rb) = out["perfect"], out["slip"]
    Fa, Fb = np.array(a["hist"]["reaction"]), np.array(b["hist"]["reaction"])
    assert np.abs(Fa - Fb).max() < 2e-3 * np.abs(Fa).max()
    assert np.abs(rb.slip(b["u"])).max() < 1e-3                             # the slips of the stiff bond stay at round-off of the bond
    assert np.allclose(a["u"], b["u"][:len(a["u"])], atol=2e-3 * np.abs(a["u"]).max())


def test_default_perfect_and_law_checked():
    X, Hx = h27.box_mesh(40.0, 20.0, 20.0, 2, 1, 1)
    bars = [((0.0, 10.0, 10.0), (40.0, 10.0, 10.0), AR, "warp")]
    rf = nl.Reinforcement(X, Hx, bars, E_r=ER, f_y=1e6, eps_y=1e6 / ER, element="HEX27", pieces="host")
    assert rf.bond == "perfect" and rf.attach(3 * len(X)) == 0 and rf.bond_member is None
    with pytest.raises(ValueError, match="bond"):
        nl.Reinforcement(X, Hx, bars, E_r=ER, f_y=1e6, eps_y=1e6 / ER, element="HEX27", pieces="host", bond="glued")
    with pytest.raises(ValueError, match="s_1"):
        nl.BondLaw(T_max=10.0, s_1=0.5, s_2=0.1)


def test_roving_nodes_shared_along_a_roving_not_across():
    X, Hx = h27.box_mesh(40.0, 40.0, 20.0, 2, 2, 1)
    bars = [((0.0, 20.0, 10.0), (25.0, 20.0, 10.0), AR, "warp"), ((25.0, 20.0, 10.0), (40.0, 20.0, 12.0), AR, "warp"),   # a kink at x = 25
            ((20.0, 0.0, 10.0), (20.0, 40.0, 10.0), 0.67, "weft")]                                                     # crosses the warp
    rf = nl.Reinforcement(X, Hx, bars, E_r=ER, f_y=1e6, eps_y=1e6 / ER, step=5.0, element="HEX27", pieces="host", bond="slip")
    warp = ~rf.weft
    assert len(np.unique(rf.node_of[warp])) == warp.sum() + 1               # one chain through the kink
    assert len(np.unique(rf.node_of[~warp])) == (~warp).sum() + 1
    assert not np.intersect1d(rf.node_of[warp], rf.node_of[~warp]).size    # the crossing shares no node
    assert np.isclose(rf.l_node.sum(), rf.L.sum())


def test_slip_held_on_a_plane_and_outside_pieces_dropped():
    X, Hx = h27.box_mesh(40.0, 20.0, 20.0, 2, 1, 1)
    bars = [((0.0, 10.0, 10.0), (40.0, 10.0, 10.0), AR, "warp")]
    rf = nl.Reinforcement(X, Hx, bars, E_r=ER, f_y=1e6, eps_y=1e6 / ER, step=5.0, element="HEX27", pieces="host", bond="slip")
    assert rf.fix_slip(0, 0.0) == 1                                          # the end on the plane x = 0 (a symmetry plane)
    rf.attach(3 * len(X))
    with pytest.raises(ValueError, match="before attach"):
        rf.fix_slip(0, 40.0)
    # a roving that leaves the solid: its pieces outside are tied to the nearest face, outside="drop" leaves them out
    out = [((0.0, 10.0, 10.0), (40.0, 10.0, 25.0), 1.0, "warp")]
    a = nl.Reinforcement(X, Hx, out, E_r=ER, f_y=1e6, eps_y=1e6 / ER, element="HEX27", pieces="host")
    b = nl.Reinforcement(X, Hx, out, E_r=ER, f_y=1e6, eps_y=1e6 / ER, element="HEX27", pieces="host", outside="drop")
    assert b.n_pieces == a.n_pieces - b.host_info["dropped_outside"] and b.host_info["dropped_outside"] > 0
    assert len(b.piece_mid) == b.n_pieces


def test_bond_unloads_elastically_from_the_plastic_slip():
    law = nl.BondLaw(T_max=20.0, s_1=0.05, s_2=1.0, s_3=2.0, T_f=1.0)
    m = nl.BondMember(law, np.array([0]), np.array([1.0]), 3)
    u = np.array([0.5, 0.0, 0.0])
    f = np.zeros(3); m.add(u, f); assert np.isclose(f[0], 20.0)              # on the plateau
    m.commit(u); assert np.isclose(m.s_p[0], 0.5 - 20.0 / law.k0)
    u[0] = 0.48; f[:] = 0; m.add(u, f)
    assert np.isclose(f[0], 20.0 - law.k0 * 0.02)                             # back by k0, not along the secant to the origin
    assert np.isclose(m.stiff(u)[0], law.k0)
    u[0] = 0.0; f[:] = 0; m.add(u, f); assert np.isclose(f[0], -20.0)        # reversed to the limit
