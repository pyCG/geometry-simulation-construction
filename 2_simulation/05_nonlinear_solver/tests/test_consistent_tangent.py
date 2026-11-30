"""The consistent tangent of the fixed-crack update (response_crack(consistent=True)) against central finite
differences of the implicit stress update: exact where the secant is (unloading), close where the history follows
the strain (tension softening, first crack, compression), and far closer than the secant there."""
import numpy as np
import pytest

from fesolver.cementitious2 import Cementitious2, response_crack

MAT = dict(E=32700.0, nu=0.2, ft=4.76, fc=-89.5, Gf=1.30, wd=-0.5, fc0=-69.8, eps_cp=-0.002, fc_red=0.2)
RNG = np.random.default_rng(3)


def _frames(n):
    return np.array([np.linalg.qr(RNG.normal(size=(3, 3)))[0] for _ in range(n)])


def _voigt(V, e3):
    out = np.zeros((len(V), 6))
    for i, (Q, e) in enumerate(zip(V, e3)):
        Ef = np.diag(e); Ef[0, 1] = Ef[1, 0] = 1e-5; Ef[1, 2] = Ef[2, 1] = -1e-5
        G = Q @ Ef @ Q.T
        out[i] = [G[0, 0], G[1, 1], G[2, 2], 2 * G[0, 1], 2 * G[1, 2], 2 * G[0, 2]]
    return out


def _errors(eps, V, has, kt, kc, form):
    mat = Cementitious2(**MAT); mat.form = form
    _, Dc, *_ = response_crack(eps, mat, 24.0, 24.0, V, has, kt, kc, consistent=True)
    _, Ds, *_ = response_crack(eps, mat, 24.0, 24.0, V, has, kt, kc)
    h = 1e-8; Dfd = np.empty_like(Dc)
    for j in range(6):
        ep, em = eps.copy(), eps.copy(); ep[:, j] += h; em[:, j] -= h
        Dfd[:, :, j] = (response_crack(ep, mat, 24.0, 24.0, V, has, kt, kc)[0] - response_crack(em, mat, 24.0, 24.0, V, has, kt, kc)[0]) / (2 * h)
    sc = np.abs(Dfd).max(axis=(1, 2))
    return np.abs(Dc - Dfd).max(axis=(1, 2)) / sc, np.abs(Ds - Dfd).max(axis=(1, 2)) / sc


@pytest.mark.parametrize("form", ["sqrt", "compliance"])
def test_tension_loading(form):
    n = 40; V = _frames(n)
    e = np.stack([RNG.uniform(-2e-5, 4e-5, n), RNG.uniform(-2e-5, 4e-5, n), RNG.uniform(5e-4, 2e-2, n)], 1)
    kt = np.zeros((n, 3)); kt[:, 2] = 0.3 * e[:, 2]
    ec, es = _errors(_voigt(V, e), V, np.ones(n, bool), kt, np.zeros((n, 3)), form)
    assert np.median(ec) < 1e-3 and np.median(ec) < 0.1 * np.median(es)


@pytest.mark.parametrize("form", ["sqrt", "compliance"])
def test_unloading_equals_secant(form):
    n = 20; V = _frames(n)
    e = np.stack([np.zeros(n), np.zeros(n), RNG.uniform(5e-4, 1e-2, n)], 1)
    kt = np.zeros((n, 3)); kt[:, 2] = 1.5 * e[:, 2]
    ec, es = _errors(_voigt(V, e), V, np.ones(n, bool), kt, np.zeros((n, 3)), form)
    assert ec.max() < 1e-8 and es.max() < 1e-8


def test_first_crack_and_compression():
    n = 30; V = _frames(n)
    e3 = np.stack([np.zeros(n), np.zeros(n), (4.76 / 32700.0) * RNG.uniform(1.05, 3.0, n)], 1)
    ec, es = _errors(_voigt(V, e3), V, np.zeros(n, bool), np.zeros((n, 3)), np.zeros((n, 3)), "sqrt")
    assert np.median(ec) < 1e-6 and np.median(es) > 0.1
    e4 = np.stack([RNG.uniform(-0.004, -0.0023, n), RNG.uniform(0, 3e-4, n), RNG.uniform(0, 3e-4, n)], 1)
    ec, es = _errors(_voigt(V, e4), V, np.ones(n, bool), np.zeros((n, 3)), np.zeros((n, 3)), "sqrt")
    assert np.median(ec) < 2e-2 and np.median(ec) < 0.05 * np.median(es)
