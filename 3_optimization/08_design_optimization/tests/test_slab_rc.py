"""Checks of the RC slab of the comparison: the curve and its deflection against hand values, the steel quantity (the LCA coefficients: stage 09)."""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import slab_inputs  # noqa: E402
import slab_rc_mk as mk  # noqa: E402
import slab_rc_reference as rc  # noqa: E402
import slab_section as ss  # noqa: E402

I = dict(slab_inputs.DEFAULTS)


def setup_function():
    mk.configure(I)


def test_mean_values_of_c30_by_hand():
    assert mk.MEAN["f_c"] == 38.0 and mk.MEAN["f_t"] == 2.9 and mk.MEAN["E_c"] == 33000.0 and mk.MEAN["f_ru"] == 550.0
    assert abs(mk.MEAN["G_F"] - 73.0 * 38.0**0.18 * 1e-3) < 1e-12


def test_uncracked_deflection_by_hand():
    """Below the first crack the curve gives 5 q L^4/(384 E I) of the transformed section."""
    sec, m, a_s, d = mk.curve(220.0, 12.0, 150.0)
    alpha, b = mk.MEAN["E_r"] / mk.MEAN["E_c"], 1000.0
    a = a_s * b
    x = (b * 220.0**2 / 2.0 + (alpha - 1.0) * a * d) / (b * 220.0 + (alpha - 1.0) * a)
    i_1 = b * 220.0**3 / 12.0 + b * 220.0 * (x - 110.0)**2 + (alpha - 1.0) * a * (d - x)**2
    m_cr = mk.MEAN["f_t"] * i_1 / (220.0 - x)
    q = 0.6 * 8.0 * m_cr / rc.L**2                                 # N/mm of the width of 1 m
    hand = 5.0 * q * rc.L**4 / (384.0 * mk.MEAN["E_c"] * i_1)
    assert abs(ss.beam_deflection(m, q * rc.L**2 / 8.0, rc.L) / hand - 1.0) < 0.03


def test_peak_by_hand():
    """The steel at its mean yield over the lever arm of the stress block, without the concrete in tension."""
    c = mk.case(I)
    t = c["a_s"] * 1000.0 * mk.MEAN["f_ru"]
    z = c["d"] - t / (1000.0 * mk.MEAN["f_c"]) / 2.0
    assert 0.95 < c["M_R"] * 1e6 / (t * z) < 1.05


def test_steel_quantity_by_hand():
    a = math.pi * 144.0 / 4.0 / 150.0
    assert abs(rc.steel_per_m2(a) - (1.2 * 6200.0 + 2.0 * 0.25 * 1300.0) * a * 7850e-9 * 1.05 / 6000.0 * 1e6) < 1e-9
