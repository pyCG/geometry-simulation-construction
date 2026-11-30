"""The forward-mode consistent tangent of the M7 update (fesolver/m7_tangent.py) against central finite differences of the same
implicit update (user, 29 Nov 2026: "focus on the M7"): elastic, tensile softening with the crack band scaling, unloading, reloading,
compression, the compressive boundary, shear on the frictional boundary, mixed; and one-sided along the step at a branch switch.
The full study with every state: outputs/sensitivity/m7_tangent_check.py."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "outputs" / "sensitivity"))
import m7_tangent_check as chk                     # noqa: E402
from fesolver import m7_tangent as mt              # noqa: E402
from fesolver import microplane as mpl             # noqa: E402

MAT = chk.material()
H = np.array([chk.H_BAND])
STATES = {name: (path, e) for name, path, e in chk.states(np.random.default_rng(5), 1)}


@pytest.mark.parametrize("name", sorted(STATES))
def test_tangent_equals_fd(name):
    path, e = STATES[name]
    st = chk.drive(MAT, path)
    sig, D = mt.tangent_m7(np.asarray(e, float)[None], st, MAT, H)
    assert chk.rel(sig[0], chk.sig_of(MAT, e, st)) < 1e-12                       # the same stress as the compiled update
    hf = 1e-6 * np.abs(e).max()
    assert chk.rel(D[0], chk.fd(MAT, e, st, hf)) < 1e-6
    assert chk.rel(D[0], chk.fd(MAT, e, st, hf, fast=False)) < 1e-6


def test_elastic_is_the_elastic_matrix():
    st = mpl.new_state_m7(1)
    _, D = mt.tangent_m7(np.full((1, 6), 1e-6), st, MAT, H)
    assert chk.rel(D[0], mpl.elastic_matrix(MAT)) < 1e-12


def test_one_sided_at_a_switch():
    lat = lambda a: np.array([a, -0.2 * a, -0.2 * a, 0.0, 0.0, 0.0])         # noqa: E731
    path, e_end = chk.ramp(lat(2e-5), 2), lat(1.2e-4)                          # the onset of the tensile boundary within the step
    e, st = chk.switch_point(MAT, path, e_end)
    d = e_end - path[-1]; d = d / np.abs(d).max()
    _, D = mt.tangent_m7(e[None], st, MAT, H)
    hd = 1e-6 * np.abs(e).max(); s0 = chk.sig_of(MAT, e, st)
    jf = 2 * (chk.sig_of(MAT, e + 0.5 * hd * d, st) - s0) / (0.5 * hd) - (chk.sig_of(MAT, e + hd * d, st) - s0) / hd
    jb = 2 * (s0 - chk.sig_of(MAT, e - 0.5 * hd * d, st)) / (0.5 * hd) - (s0 - chk.sig_of(MAT, e - hd * d, st)) / hd
    assert chk.rel(D[0] @ d, jf) < 1e-6 and chk.rel(jf, jb) > 1e-2               # the branch of the step side; the other side differs


def test_refuses_the_cap():
    m = chk.material(); m.cap_fc = 68.2
    with pytest.raises(NotImplementedError):
        mt.tangent_m7(np.zeros((1, 6)), mpl.new_state_m7(1), m, H)
