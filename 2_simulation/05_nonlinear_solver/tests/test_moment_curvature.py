"""Checks of the M-k tool: rectangle by hand, area and rovings of the folded cut, beam deflection against the formula."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from fesolver import moment_curvature as ss  # noqa: E402

WB20 = dict(a=120.0, b=330.0, e_x=40.0, e_y=20.0, gamma=0.524, h=15.0)


def test_elastic_rectangle_matches_ei():
    m = dict(ss.LC3, f_t=1e3, G_F=1e3)                    # no cracking in the range, rovings negligible
    sec = ss.rectangle(100.0, 15.0, 7.5, 1e-9)
    k = 1e-6
    e0 = 0.0
    mom = sec.forces(e0, k, m)[1]
    assert abs(mom - m["E_c"] * 100.0 * 15.0**3 / 12.0 * k) / mom < 0.01


def test_tension_controlled_rectangle_by_hand():
    # no concrete tension, deep section: M_R close to T (d - a/2) with rectangular-ish block
    m = dict(ss.LC3, f_ru=1000.0, eps_cu=0.1)
    sec = ss.rectangle(1000.0, 200.0, 30.0, 100.0)
    mk = sec.moment_curvature(m, tension=False)
    t = 100.0 * 1000.0
    assert 0.95 * t * 170.0 * 0.97 < mk["M_R"] < t * 170.0 * 1.01
    assert mk["first"][0] == "rovings"


def test_folded_cut_has_area_and_rovings():
    sec = ss.folded(WB20)
    assert 0.6 * 2.0 * 266.0 * 15.0 < sec.area() < 3.0 * 2.0 * 266.0 * 15.0
    assert 30 <= len(sec.z_r) <= 90
    assert np.all((sec.c_r > 0.0) & (sec.c_r <= 1.0))


def test_more_layers_more_rovings():
    assert len(ss.folded(dict(WB20, h=25.0), n_l=2).z_r) > 1.5 * len(ss.folded(dict(WB20, h=25.0), n_l=1).z_r)


def test_beam_deflection_linear_matches_formula():
    ei = 1e12
    kappa = np.linspace(0.0, 1e-5, 200)
    w = ss.beam_deflection(dict(kappa=kappa, M=ei * kappa), 5e6, 6000.0)
    assert abs(w - 5.0 / 48.0 * 5e6 * 6000.0**2 / ei) / w < 0.002


def test_first_rupture_is_the_state_before_the_bar_breaks():
    # one bottom layer breaks at once: the moment before it is the peak of the section, not the moment after it
    mk = ss.folded(WB20).moment_curvature(ss.LC3)
    assert mk["first"] is not None and mk["first"][2] <= mk["M_R"]
    sec = ss.rectangle(1000.0, 200.0, 30.0, 100.0)
    m = dict(ss.LC3, f_ru=1000.0, eps_cu=0.1, f_t=1e-3)
    r = sec.moment_curvature(m)
    assert r["first"][0] == "rovings" and r["first"][2] > 0.9 * r["M_R"]


def test_facet_resistance_cracking_governs_by_hand():
    # plain section: f_t h^2/6 = 4.45 * 225 / 6 = 167 N mm/mm; softening and few weft rovings keep the peak near it
    r = ss.facet_resistance(15.0, 1, ss.LC3)
    assert 100.0 < r < 500.0


def test_moment_does_not_depend_on_the_reference_height():
    # with N = 0 the moment about any height is the same; this fails if the equilibrium solve leaves a force
    sec = ss.folded(WB20)
    mk = sec.moment_curvature(ss.LC3)
    i = len(mk["M"]) // 2
    k, e0 = mk["kappa"][i], mk["eps_0"][i]
    n, m0, e_c, e_r = sec.forces(e0, k, ss.LC3)
    s_c, f_r = ss.sigma_c(e_c, ss.LC3), sec.a_r * sec.c_r * ss.sigma_r(e_r, ss.LC3)
    m_other = (s_c * sec.b * (100.0 - sec.z)).sum() * sec.dz + (f_r * (100.0 - sec.z_r)).sum()
    assert abs(n) < 1e-2 * abs(f_r).sum()
    assert abs(m_other - m0) / m0 < 1e-3


def _body(kind, section, load="point", span=500.0):
    m = {k: (ss.LC3[k] * 1e3 if k == "eps_cu" else ss.LC3[k]) for k in mp.MATERIAL_KEYS}
    return dict(type=kind, section=section, material=m, strengths="mean", tension=True, span=span, load=load)


from fesolver import mk_page as mp  # noqa: E402

RECT = dict(b_s=100.0, h_s=15.0, z_r=7.5, n_r=7)


def test_page_coupon_fails_by_crushing_and_marks_it():
    r = mp.answer("/compute", _body("rectangle", RECT))
    assert r["failure"] == "concrete"
    assert any(e["kind"] == "concrete" for e in r["events"]) and r["events"][0]["kind"] == "crack"


def test_page_module_fails_by_roving_rupture_and_counts_broken():
    r = mp.answer("/compute", _body("module", dict(WB20, c=80.0, n_L=1), "uniform", 1500.0))
    assert r["failure"] == "reinforcement"
    s = mp.answer("/step", dict(i=r["i_R"] + 1))
    assert len(s["iterations"][-1]["broken"]) > 0


def test_page_step_has_iterations_ending_in_equilibrium():
    r = mp.answer("/compute", _body("rectangle", RECT))
    s = mp.answer("/step", dict(i=r["i_R"]))
    it = s["iterations"]
    assert len(it) >= 2 and abs(it[-1]["N"]) < 1e-3 * it[-1]["C"]
    assert abs(it[-1]["M"] - r["M"][r["i_R"]]) / r["M"][r["i_R"]] < 1e-3
    assert abs(it[0]["N"]) > abs(it[-1]["N"])


def test_page_manual_section_equals_the_rectangle():
    a = mp.answer("/compute", _body("rectangle", RECT))
    b = mp.answer("/compute", _body("manual", dict(layers="0 15 100", rovings="7.5 7")))
    assert abs(a["M_R"] - b["M_R"]) / a["M_R"] < 1e-3


def test_page_roving_forces_sum_to_the_tension_and_follow_the_law():
    mp.answer("/compute", _body("rectangle", RECT))
    it = mp.answer("/step", dict(i=100))["iterations"][-1]
    assert abs(ss.LC3["A_warp"] * sum(it["s_r"]) - it["T_r"]) <= 1e-3 * it["T_r"]
    assert abs(it["s_r"][0] - ss.LC3["E_r"] * max(it["e_r"][0], 0.0)) <= 1e-3 * it["s_r"][0]


def test_page_axes_hold_every_step_of_the_curve():
    r = mp.answer("/compute", _body("rectangle", RECT))
    lo, hi = r["strain_axis"]
    s_lo, s_hi = r["stress_axis"]
    for i in (1, r["i_R"], len(r["k"]) - 1):
        p = mp.answer("/step", dict(i=i))["iterations"][-1]
        assert lo <= p["top"] and p["bot"] <= hi
        assert s_lo <= min(p["s_c"]) and max(p["s_c"]) <= s_hi


def test_coupon_page_reads_the_stored_fe_runs_and_starts_none():
    from fesolver import coupon_jobs as cj
    before = sorted(x.name for x in cj.JOBS.iterdir())
    p = mp.answer("/presets", dict(coupon=True))
    assert set(p["fe"]) == {"c2", "m7"} and all(v["n"] > 0 and len(v["w"]) == len(v["F"]) for v in p["fe"].values())
    assert sorted(x.name for x in cj.JOBS.iterdir()) == before


def test_module_page_carries_no_coupon():
    assert "tests" not in mp.answer("/presets", {}) and mp.answer("/compute", _body("module", dict(WB20, c=80.0, n_L=1), "uniform", 1500.0))["dev"] is None


def test_coupon_page_follows_the_fields_and_compares_with_the_tests():
    m = {k: (ss.LC3[k] * 1e3 if k == "eps_cu" else ss.LC3[k]) for k in mp.MATERIAL_KEYS}
    a = mp.answer("/compute", dict(_body("rectangle", RECT), material=m, coupon=True))
    b = mp.answer("/compute", dict(_body("rectangle", RECT), material=dict(m, eps_cu=3.5), coupon=True))
    assert a["failure"] == b["failure"] == "concrete" and b["M_R"] < 0.8 * a["M_R"]
    assert [d[0] for d in a["dev"]] == [2.0, 10.0, 20.0, 30.0] and a["dev"][1][1] > 0.0


def test_two_pages_keep_their_own_channel_and_state():
    a, b = mp.MKPage(), mp.MKPage(coupon=True)
    assert a.channel != b.channel and a.channel in a.page and b.channel in b.page and "const COUPON=true" in b.page and "const COUPON=false" in a.page
    mp.answer("/compute", _body("rectangle", RECT), a._state)
    assert "sec" in a._state and "sec" not in b._state


def test_tm_span_is_the_module_dimension_of_the_package():
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "1_geometry", "02_assembly_design", "scripts"))
    import assembly_finder as af
    p = dict(WB20, c=80.0, n_L=1)
    tm = af.module_box(p["a"], p["b"], p["gamma"], p["e_x"], p["e_y"], p["h"], kind="TM")[1]
    assert abs(mp.tm_span(p) - tm) < 1e-6
    r = mp.answer("/compute", dict(_body("module", p, "uniform", 1500.0), span_tm=True))
    assert abs(r["beam"]["L"] - tm) < 1e-6
    assert mp.answer("/compute", dict(_body("rectangle", RECT), span_tm=True))["beam"]["L"] == 500.0


EC2 = dict(E_c=33000.0, f_c=0.85 * 30.0 / 1.5, f_t=2.9, G_F=0.14, s=100.0, eps_c2=2.0e-3, eps_cu=3.5e-3, E_r=200000.0, f_ru=500.0 / 1.15, eps_ud=45e-3, A_warp=1.0)


def test_steel_yields_in_both_directions_and_ends_at_eps_ud():
    s = ss.sigma_r([1e-3, 3e-3, -3e-3, 44e-3, 46e-3], EC2)
    assert abs(s[0] - 200.0) < 1e-9 and abs(s[1] - EC2["f_ru"]) < 1e-9 and abs(s[2] + EC2["f_ru"]) < 1e-9
    assert abs(s[3] - EC2["f_ru"]) < 1e-9 and s[4] == 0.0


def test_ec2_law_of_the_concrete_reaches_f_cd_at_2_per_mille():
    assert abs(ss.sigma_c(-2.0e-3, EC2, False) + EC2["f_c"]) < 1e-9 and abs(ss.sigma_c(-1.0e-3, EC2, False) + 0.75 * EC2["f_c"]) < 1e-9
    assert ss.sigma_c(-3.6e-3, EC2, False) == 0.0


def test_ec2_rc_section_matches_the_stress_block_by_hand():
    h, d, a_s = 260.0, 234.0, 646.0
    sec = ss.rectangle(1000.0, h, h - d, a_s)
    mk = sec.moment_curvature(EC2, kappa_max=(EC2["eps_ud"] + EC2["eps_cu"]) / d, n_k=300, tension=False)
    x = a_s * EC2["f_ru"] / (0.8 * 1000.0 * EC2["f_c"])      # rectangular block, 0.8 x, EN 1992-1-1 3.1.7
    m_hand = a_s * EC2["f_ru"] * (d - 0.4 * x)
    assert abs(mk["M_R"] / m_hand - 1.0) < 0.01
