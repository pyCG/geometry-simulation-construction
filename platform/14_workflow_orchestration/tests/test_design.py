import numpy as np

from wbpipe.config import DesignSpace
from wbpipe.design import REFERENCE, Design, c_from_a_gamma, sample


def test_flat_dihedral_condition_gives_wb20_c():
    """c = a (1 - sin g) / cos^2 g: fold height equals ridge height; WB2.0 has c = 80 mm (gamma rounded to 0.524)."""
    assert abs(c_from_a_gamma(120.0, 0.524) - 80.0) < 0.05
    a, g = 150.0, 0.6
    c = c_from_a_gamma(a, g)
    assert np.isclose(a * (1 - np.sin(g)) / np.cos(g), c * np.cos(g))


def test_uid_is_content_identity():
    d1 = Design(a=120.0, b=330.0, gamma=0.524, e_x=40, e_y=20, h=15)
    d2 = Design(a=120.0, b=330.0, gamma=0.524, e_x=40.0, e_y=20.0, h=15.0)
    d3 = Design(a=120.1, b=330.0, gamma=0.524, e_x=40, e_y=20, h=15)
    assert d1.uid == d2.uid != d3.uid


def test_sample_is_reproducible_inside_bounds_reference_first():
    sp = DesignSpace(n_designs=9, seed=4)
    s1, s2 = sample(sp), sample(sp)
    assert [d.uid for d in s1] == [d.uid for d in s2] and len(s1) == 9
    assert (s1[0].a, s1[0].b, s1[0].gamma) == (REFERENCE["a"], REFERENCE["b"], REFERENCE["gamma"])
    for d in s1[1:]:
        assert sp.a.lo <= d.a <= sp.a.hi and sp.b.lo <= d.b <= sp.b.hi and sp.gamma.lo <= d.gamma <= sp.gamma.hi
    assert len({d.uid for d in s1}) == 9
