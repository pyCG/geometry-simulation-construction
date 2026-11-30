"""Checks of the analytical models: the ACK law by hand, and the mechanism of the WB1.0 module against its own limits."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from fesolver import ack, mechanism as me  # noqa: E402


def test_ack_law_by_hand():
    """Stage I slope, the plateau at N_cr, stage III with slope E_r A_f shifted by d_eps, nothing past rupture."""
    p = dict(E_c=30000.0, E_r=100000.0, A_m=1000.0, A_f=10.0, N_cr=5000.0, d_eps=1e-3, f_ru=1500.0)
    e1, e2, eR = ack.strains(p)
    assert abs(e1 - 5000.0 / (30000.0 * 1000.0 + 100000.0 * 10.0)) < 1e-15
    assert abs(e2 - (5000.0 / 1e6 - 1e-3)) < 1e-15
    N = ack.curve(p, np.array([0.5 * e1, 0.5 * (e1 + e2), 0.01, eR * 1.01]))
    assert abs(N[0] - 0.5 * 5000.0) < 1e-9 and N[1] == 5000.0
    assert abs(N[2] - 1e6 * (0.01 + 1e-3)) < 1e-6 and N[3] == 0.0


def test_ack_identification_consistent():
    """f_t gives back N_1 through the plateau force, and the offset is 0.341 f_t A_m / (E_r A_f) for any spacing."""
    p = ack.identify()
    assert abs(p["f_t"] * (p["A_m"] + p["A_f"] * p["E_r"] / p["E_c"]) - p["N_cr"]) < 1e-6
    assert abs(p["d_eps"] - 1.364 / 4.0 * p["f_t"] * p["A_m"] / (p["E_r"] * p["A_f"])) < 1e-12


def test_mechanism_limits():
    """At one hinge: free creases <= sliding creases <= Coulomb; very strong sliding creases lock as the Coulomb ones do (all locked in WB1.0)."""
    B = me.wb10_module()
    y_h = 40.0
    hc, cr = me.cut(B, y_h), me.creases(B, y_h)
    free = me.bound(B, y_h, "slide", tau=0.0, cr=cr, hinge_cut=hc)["F"]
    mid = me.bound(B, y_h, "slide", tau=4.0, cr=cr, hinge_cut=hc)["F"]
    big = me.bound(B, y_h, "slide", tau=1e3, cr=cr, hinge_cut=hc)
    co = me.bound(B, y_h, "coulomb", cr=cr, hinge_cut=hc)
    assert free < mid < co["F"] + 1e-6
    assert abs(big["F"] - co["F"]) < 1e-3 * co["F"]
    assert len(set(np.round(list(co["z0"].values()), 6))) == 1           # one axis for all plates


def test_assembly_mechanism_reduces_to_the_module_bound():
    """The segment LP of the assembly, applied to the one-piece module, gives the single-hinge bounds of the module (within the 2.5 mm
    bins of the hinge cells)."""
    from fesolver import mechanism as me
    R = me.run_module()
    free, coulomb = me.module_check()
    assert abs(free - R["free"]["free"]["F"]) < 0.01 * R["free"]["free"]["F"]
    assert abs(coulomb - R["coulomb"]["coulomb"]["F"]) < 0.01 * R["coulomb"]["coulomb"]["F"]


def test_assembly_mechanism_order():
    """Bolts and crease strength can only raise the load of the assembly mechanism."""
    from fesolver import mechanism as me
    V = me.run_assembly()["variants"]
    assert V[("free", False)]["F"] <= V[("free", True)]["F"] + 1e-6
    assert V[("free", True)]["F"] <= V[("f_t", True)]["F"] + 1e-6
    assert V[("free", False)]["F"] <= V[("coulomb", False)]["F"] + 1e-6
