"""The fracture-plastic point (fesolver/fracture_plastic.py) against its closed forms."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "outputs"))
from check_fracture_plastic import MAT, drive, lin, L          # noqa: E402
from fesolver.cementitious2 import hordijk                      # noqa: E402


def test_tension_follows_hordijk_over_the_band():
    R = drive(MAT, lin(0, 0.01, 80), free=(1, 2))
    eps = np.array([r[0][0] for r in R]); sig = np.array([r[1][0] for r in R])
    w = np.linspace(0, 0.34, 400); s_ref = MAT.ft * hordijk(w, MAT); e_ref = s_ref / MAT.E + w / L
    post = eps > 2 * MAT.ft / MAT.E
    assert np.abs(sig[post] - np.interp(eps[post], e_ref, s_ref)).max() < 2e-3


def test_compression_peak_and_onset():
    from dataclasses import replace
    R = drive(replace(MAT, crush_kills_tension=False), lin(0, -0.008, 160), free=(1, 2))
    eps = np.array([r[0][0] for r in R]); sig = np.array([r[1][0] for r in R]); kap = np.array([r[3] for r in R])
    assert abs(sig.min() - MAT.fc) < 0.5
    assert abs(eps[np.argmax(kap < -1e-9)] - MAT.fc0 / MAT.E) < 1e-4


def test_secant_reproduces_stress_and_crack_closes():
    R = drive(MAT, lin(0, 0.0015, 20) + lin(0.0015, -0.0005, 20), free=(1, 2))
    for e, s, D, _, _ in R:
        assert np.abs(D @ e - s).max() < 1e-6 * max(1.0, np.abs(s).max())
    assert abs(R[-1][1][0] - MAT.E * -5e-4) < 0.5
