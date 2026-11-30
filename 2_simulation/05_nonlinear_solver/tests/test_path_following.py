"""Path following past the peak and the crack band per Gauss point (nonlinear.solve control= and band=, 28 Nov 2026).

A Hex27 bar in uniaxial tension, one element weaker in the middle, 1000 mm long: longer than E w_c / (6.96 f_t) = 246 mm, so
the force-elongation curve snaps back after the peak (the bar unloads elastically by more than the crack opens).
  * displacement control (control=None) does not converge past the peak;
  * the indirect control on the dissipated energy (control="indirect") follows the snap-back, every increment converged, the
    elongation on the closed form U(F) = F L / (E A) + w(F) of the crack band;
  * the crack band per Gauss point: the point volumes fill the element, band="point" is refused off HEX27 and on the defaults
    nothing changes.
"""
import numpy as np
import pytest

from fesolver import hex27 as h27
from fesolver import hex20 as h20
from fesolver import nonlinear as nl
from fesolver.cementitious2 import Cementitious2, hordijk

L, A, H = 1000.0, 20.0, 20.0
E, FT, FTW, GF = 30000.0, 3.0, 2.9, 0.1
U_END = 0.3


def _bar():
    X, Hx = h27.box_mesh(L, A, A, int(L / H), 1, 1)
    mid = int(np.argmin(np.abs(X[Hx].mean(1)[:, 0] - L / 2)))
    m = Cementitious2(E=E, nu=0.2, ft=FT, fc=-40.0, Gf=GF, wd=-0.5, fc0=-30.0, eps_cp=-0.002, fc_red=None, crush_kills_tension=False, band="volume")
    f = np.full(len(Hx), FT); f[mid] = FTW; m.ft_elem = f
    left = np.flatnonzero(np.abs(X[:, 0]) < 1e-9); right = np.flatnonzero(np.abs(X[:, 0] - L) < 1e-9)
    fixed = {3 * int(p): 0.0 for p in left}
    fixed.update({3 * int(p) + 1: 0.0 for p in np.flatnonzero(np.abs(X[:, 1]) < 1e-9)})
    fixed.update({3 * int(p) + 2: 0.0 for p in np.flatnonzero(np.abs(X[:, 2]) < 1e-9)})
    return X, Hx, m, fixed, {3 * int(p): U_END for p in right}


KW = dict(ngp=27, element="HEX27", implicit=True, update_tangent=True, ls="crisfield", tol=1e-3, max_iter=60, log=lambda s: None)


def _closed_form():
    m = Cementitious2(E=E, nu=0.2, ft=FT, fc=-40.0, Gf=GF, wd=-0.5, fc0=-30.0, eps_cp=-0.002, fc_red=None, crush_kills_tension=False, band="volume")
    wc = 5.14 * GF / FTW
    w = np.linspace(0.0, wc, 40001)
    sig = FTW * hordijk(w, m, wc)
    return sig, sig * L / E + w


def test_indirect_control_follows_the_snap_back():
    X, Hx, m, fixed, pres = _bar()
    r = nl.solve(X, Hx, m, fixed, pres, n_steps=30, control="indirect", arc=dict(max_inc=60), **KW)
    h = r["hist"]
    F = np.array(h["reaction"]); U = np.array(h["lam"]) * U_END; ok = np.array(h["arc_converged"])
    sig, U_an = _closed_form()
    pk = int(np.argmax(F))
    assert abs(F.max() - FTW * A * A) < 0.01 * FTW * A * A                  # the peak of the weak element
    post = slice(pk + 1, None)
    assert (np.diff(U[pk:pk + 20]) < 0).sum() >= 15                          # the elongation decreases: the snap-back
    checked = 0
    for u_, f_, c_ in zip(U[post], F[post], ok[post]):
        s = f_ / A ** 2
        i = np.flatnonzero((sig[:-1] >= s) & (sig[1:] < s))
        if c_ and len(i) and f_ > 0.4 * F.max() and u_ > U_an[i[0]] - 0.01:   # on the branch of the one crack
            assert abs(u_ - U_an[i[0]]) < 2e-3
            checked += 1
    assert checked >= 15
    assert ok[post][:20].all()


def test_displacement_control_loses_the_snap_back():
    X, Hx, m, fixed, pres = _bar()
    r = nl.solve(X, Hx, m, fixed, pres, n_steps=15, **KW)
    res = np.array(r["hist"]["resid"]); F = np.array(r["hist"]["reaction"])
    after = np.flatnonzero(np.array(r["hist"]["lam"]) * U_END > FTW * L / E + 1e-3)
    assert (res[after] > 1e-3).all()                                         # no step past the peak in equilibrium
    assert F[after].max() > 1.02 * FTW * A * A                               # their best iterates stay on the elastic line, above the peak


def test_point_bands_fill_the_element():
    X, Hx = h27.box_mesh(60.0, 40.0, 20.0, 3, 2, 1)
    B, V, W = nl._gp_B(X, Hx, 27, "HEX27")
    hp = nl.point_bands(V, W)
    assert hp.shape == (len(Hx), 27)
    assert np.allclose((hp ** 3).sum(1), 20.0 ** 3)                          # the point volumes fill the 20 mm cube
    assert np.allclose(hp.max(1), 20.0 * (8 / 18)), hp.max()                  # the centre point: (8/9 of 2 per direction)/2 of the edge
    assert np.allclose(hp.min(1), 20.0 * (5 / 18))


def test_point_band_refused_off_hex27_and_defaults_unchanged():
    X, Hx = h20.box_mesh(40.0, 20.0, 20.0, 2, 1, 1)
    m = Cementitious2(E=E, nu=0.2, ft=FT, fc=-40.0, Gf=GF, wd=-0.5, fc0=-30.0, eps_cp=-0.002, fc_red=None, crush_kills_tension=False, band="volume")
    left = np.flatnonzero(np.abs(X[:, 0]) < 1e-9); right = np.flatnonzero(np.abs(X[:, 0] - 40.0) < 1e-9)
    fixed = {3 * int(p) + c: 0.0 for p in left for c in range(3)}
    pres = {3 * int(p): 0.01 for p in right}
    with pytest.raises(ValueError, match="HEX27"):
        nl.solve(X, Hx, m, fixed, pres, n_steps=2, ngp=8, element="HEX20", band="point", log=lambda s: None)
    with pytest.raises(ValueError, match="control"):
        nl.solve(X, Hx, m, fixed, pres, n_steps=2, ngp=8, element="HEX20", control="arc", log=lambda s: None)
    a = nl.solve(X, Hx, m, fixed, pres, n_steps=2, ngp=8, element="HEX20", log=lambda s: None)
    b = nl.solve(X, Hx, m, fixed, pres, n_steps=2, ngp=8, element="HEX20", band="element", control=None, log=lambda s: None)
    assert np.array_equal(a["u"], b["u"])


@pytest.mark.parametrize("band", ["volume", "projected"])
def test_point_band_runs_elastic(band):
    """The same bar with band="point" (the volume band and the projected one): in the elastic range the force of band="element"."""
    X, Hx, m, fixed, pres = _bar()
    m.band = band
    pres = {d: 0.05 for d in pres}                                           # elastic: half the peak elongation
    a = nl.solve(X, Hx, m, dict(fixed), dict(pres), n_steps=2, **KW)
    b = nl.solve(X, Hx, m, dict(fixed), dict(pres), n_steps=2, band="point", **KW)
    assert b["Lt"].shape == (len(Hx), 27)
    assert np.isclose(a["hist"]["reaction"][-1], b["hist"]["reaction"][-1], rtol=1e-9)
