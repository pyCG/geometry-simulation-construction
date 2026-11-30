"""Lines on facets: the mesh has element edges on them, they fix or load the nodes there, and they keep their place on the facet
when the parameters change; the crushing of the bending coupons from the section."""
from pathlib import Path

import numpy as np
import pytest

from fesolver.geometry import apply_lines, assembly_solids, build_module, check_line, locate_line, resolve_instructions
from fesolver.mesh import mesh_assembly
from fesolver.run import run_case

P = dict(a=150.0, b=300.0, c=91.229, e_x=40.0, e_y=20.0, gamma=0.7, h=15.0)
MAT = dict(E_c=33500.0, nu_c=0.2, rho_c=2.4e-6, f_ct=3.45, include=False, E_r=114000.0, rho_r=1.8e-6, A_warp=1.85, A_weft=0.67, l_x=12.7, l_y=12.7, n_layers=1)
LINES = [((-190.0, -311.8, 69.8), (190.0, -311.8, 69.8)), ((-190.0, 311.8, 69.8), (190.0, 311.8, 69.8))]   # the support lines of the FLAT_MODULE_005 deck


def solids(p=P):
    return assembly_solids(build_module(p), "TMSE", resolve_instructions([]))


def pieces(S):
    return [q for a, b in LINES for q in locate_line(S, a, b)]


def test_a_line_over_two_facets_is_two_pieces():
    q = pieces(solids())
    assert len(q) == 4 and {f for _, f, _, _ in q} == {93, 63, 3, 33}


def test_the_mesh_has_nodes_on_the_line():
    S = solids(); q = pieces(S)
    case = dict(supports=[dict(module=m, facet=f, line=[a, b], directions=["z"]) for m, f, a, b in q], loads=[])
    m = mesh_assembly(apply_lines(S, case), 45.0); X = np.asarray(m.nodes)
    for _, f, a, b in q:
        n = m.line_nodes(0, f, a, b); a, b = np.array(a), np.array(b); d = b - a
        t = (X[n] - a) @ d / (d @ d)
        assert len(n) >= 3 and np.linalg.norm(a + t[:, None] * d - X[n], axis=1).max() < 1e-9
        assert t.min() == pytest.approx(0.0, abs=1e-9) and t.max() == pytest.approx(1.0, abs=1e-9)


def test_a_point_off_the_facet_is_refused():
    S = solids(); _, f, a, b = pieces(S)[0]
    with pytest.raises(ValueError, match="not on facet"):
        check_line(S[0], f, a, (b[0], b[1], b[2] + 5.0))


def test_force_on_a_line_equals_its_resultant_and_the_supports_carry_it(tmp_path):
    S = solids(); q = pieces(S)
    fac = [fi for fi, f in enumerate(S[0]["faces"]) if abs(np.asarray(S[0]["X"])[f, 2].max() - np.asarray(S[0]["X"])[f, 2].min()) < 1e-6 and np.asarray(S[0]["X"])[f, 2].max() > 84.0]
    _, f0, a0, b0 = q[0]
    case = dict(name="line_force", kind="TMSE", parameters=P, assembly=[], mesh_size=45.0, tie="nts", self_weight=False, material=MAT,
                supports=[dict(module=m, facet=f, line=[a, b], directions=["x", "y", "z"]) for m, f, a, b in q[1:]] + [dict(module=0, facet=fac[0], directions=["x", "y"])],
                loads=[dict(type="edge_load", q=[0.0, 0.0, -2.0], lines=[[0, f0, a0, b0]])])
    r = run_case(case, tmp_path, verbose=False, write_html=False)
    Rz = next(s["value"] for s in r.cases[-1].scalars if s["name"] == "sum R_z")
    assert abs(Rz) == pytest.approx(2.0 * np.linalg.norm(np.subtract(b0, a0)) / 1000.0, rel=1e-9)


def test_the_line_keeps_its_place_on_the_facet():
    S = solids(); X = np.asarray(S[0]["X"], float); f = S[0]["faces"][3]
    r = [dict(edge=[f[0], f[1]], t=0.25), dict(edge=[f[2], f[3]], t=0.5)]
    case = dict(supports=[dict(module=0, facet=3, line=[[0, 0, 0], [1, 1, 1]], rel=r, directions=["z"])], loads=[])
    apply_lines(S, case); assert case["supports"][0]["line"][0] == pytest.approx((X[f[0]] + 0.25 * (X[f[1]] - X[f[0]])).tolist())
    S2 = solids(dict(P, b=340.0)); X2 = np.asarray(S2[0]["X"], float)
    apply_lines(S2, case); assert case["supports"][0]["line"][0] == pytest.approx((X2[f[0]] + 0.25 * (X2[f[1]] - X2[f[0]])).tolist())
    assert not np.allclose(X2[f[1]], X[f[1]])


def test_the_crushing_of_the_bending_coupons():
    folder = Path(__file__).resolve().parents[1] / "calibration" / "WB2.0-LC3"
    if not (folder / "tests" / "bending").exists():
        pytest.skip("the WB2.0 tests are not here")
    from fesolver.calib.section import Section
    S_ = Section(folder); c = S_.crushing(114000.0)
    assert c["m_parabola"] == pytest.approx(c["m_R"], rel=0.05)                       # the parabola's peak strain predicts the moment
    assert min(c["eps_cu_tests"]) < c["eps_cu"] < max(c["eps_cu_tests"])
    assert c["T"] < c["n_t"] and c["eps_r"] < 0.0145                                  # the rovings are far from rupture when the face crushes
    N, M, T = S_.envelope(S_.strengths(114000.0), c["eps_cu"]); i = int(np.argmin(np.abs(N)))
    assert M[i] == pytest.approx(c["m_R"], abs=1e-3)
