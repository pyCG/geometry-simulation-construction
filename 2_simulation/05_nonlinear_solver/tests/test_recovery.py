"""The recovery of fesolver/recovery.py: the patch fit meets a strain linear in space on TET10 and wedges, and the law at the points is elastic before the first crack and stays
within the tensile strength after it."""
import numpy as np
import pytest

from fesolver import elements as el, nonlinear as nl, recovery as rc, shell
from fesolver.cementitious2 import Cementitious2
from fesolver.microplane import M7


def quadratic_u(X):
    """A displacement quadratic in space, so that the strain is linear: (N, 3)."""
    x, y, z = X.T
    return np.c_[1e-3 * x + 2e-5 * x * z + 1e-5 * x * y, -4e-4 * y + 3e-5 * y * z, 2e-4 * z - 1e-5 * x * x - 1.5e-5 * y * y]


def strain_at(X):
    x, y, z = X.T
    return np.c_[1e-3 + 2e-5 * z + 1e-5 * y, -4e-4 + 3e-5 * z, 2e-4 + np.zeros_like(x), 1e-5 * x, 3e-5 * y - 3e-5 * y, 2e-5 * x - 2e-5 * x]


@pytest.mark.parametrize("rule,levels", [("3x9s", 2), ("3x3s", 2), ("3x5s", 3)])
def test_patch_fit_meets_a_linear_strain_on_wedges(rule, levels):
    m = shell.plate(np.linspace(-60.0, 60.0, 5), np.linspace(-30.0, 30.0, 4), 15.0, levels); X, E = m.nodes, m.tets
    B = nl._gp_B(X, E, rule)[0]; A = rc.patch_matrix(X, E, rc.gp_xyz(X, E, rule))
    got = A @ rc.gp_strains(B, E, quadratic_u(X).ravel()).reshape(-1, 6)
    assert np.allclose(got, strain_at(X), atol=1e-10)




@pytest.mark.parametrize("rule", [4, 14])
def test_patch_fit_meets_a_linear_strain_on_tetrahedra(rule):
    # two tetrahedra of straight edges sharing a face, with their mid-edge nodes
    C = np.array([[0, 0, 0], [30, 0, 0], [0, 30, 0], [0, 0, 15], [30, 30, 15.0]])
    tets_c = np.array([[0, 1, 2, 3], [1, 2, 3, 4]]); nodes = list(map(tuple, C)); ids = {tuple(p): i for i, p in enumerate(C)}; E = []
    for t in tets_c:
        row = list(t)
        for a, b in el.MID:
            q = tuple(0.5 * (C[t[a]] + C[t[b]]))
            if q not in ids:
                ids[q] = len(nodes); nodes.append(q)
            row.append(ids[q])
        E.append(row)
    X = np.array(nodes, float); E = np.array(E)
    B = nl._gp_B(X, E, rule)[0]; A = rc.patch_matrix(X, E, rc.gp_xyz(X, E, rule))
    got = A @ rc.gp_strains(B, E, quadratic_u(X).ravel()).reshape(-1, 6)
    assert np.allclose(got, strain_at(X), atol=1e-10)


C2_ARGS = dict(E=33500.0, nu=0.2, ft=3.45, fc=-89.5, Gf=1.06, wd=-0.5, fc0=-70.0, eps_cp=-0.002, band="volume")


def test_law_points_elastic_then_within_the_strength_c2():
    from dataclasses import asdict
    P = rc.LawPoints("Cementitious2", asdict(Cementitious2(**C2_ARGS)), np.full(2, 25.0))
    e = np.array([[5e-5, 0, 0, 0, 0, 0], [-5e-4, 0, 0, 0, 0, 0]], float)
    s = P.step(e); D = el.D_iso(33500.0, 0.2)
    assert np.allclose(s, e @ D, rtol=1e-6)
    for f in (2.0, 3.0, 10.0, 100.0):                  # past f_t/E = 1.03e-4 in tension
        s = P.step(np.array([[f * 1e-4, 0, 0, 0, 0, 0], [-5e-4, 0, 0, 0, 0, 0]], float))
        assert s[0, 0] <= 3.45 * 1.2


def test_law_points_m7_stays_near_its_strength():
    from dataclasses import asdict
    P = rc.LawPoints("M7", asdict(M7(E=33500.0, nu=0.18, fc=89.5, k1=1.5e-4, c17=0.5, h0=20.0)), np.full(1, 25.0))
    tops = [P.step(np.array([[f * 1e-4, 0, 0, 0, 0, 0]], float))[0, 0] for f in np.linspace(0.2, 40, 40)]
    assert max(tops) < 8.0 and tops[-1] < max(tops)    # softens, and no overshoot of a linear extrapolation
