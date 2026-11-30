"""The answers of the tabbed page of the slab comparison, against the M-k tool directly."""
import json
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import slab_app as a  # noqa: E402
import slab_inputs  # noqa: E402
import slab_rc_mk as mk  # noqa: E402
import slab_report as rep  # noqa: E402


@pytest.fixture(autouse=True)
def default_inputs(tmp_path, monkeypatch):
    """Whatever the page saved in input/slab_inputs.yaml stays as it is, the tests run on the defaults."""
    monkeypatch.setattr(slab_inputs, "PATH", str(tmp_path / "inputs.yaml"))
    rep.reset_inputs()


def strict(x):
    return json.dumps(x, allow_nan=False)                # the page parses JSON, so no inf and no nan


def test_init_is_valid_json_and_holds_every_tab():
    r = a.answer("/init", {})
    strict(r)
    assert len(r["points"]["gwp"]) == rep.stored()[1]["n_designs"]
    assert all(r[k] for k in ("search", "funnel", "inputs", "t_cast"))
    assert r["best"]["start"] is not None and {f["key"] for f in r["form"]["rc"]} >= {"rc_h", "rc_phi", "rc_s"} and {f["key"] for f in r["form"]["load"]} >= {"L_y", "use", "q"}


def test_the_design_moment_by_hand():
    a.answer("/apply", dict(q=3.5, use="residential"))
    r, _, d = rep.stored()
    s = a.answer("/actions", dict(i=0))
    strict(s)
    x = d.iloc[0]
    assert abs(s["span"]["rc"]["m_Ed"] - 1.5 * 3.5 * (rep.sc.L * 1e-3)**2 / 8.0) < 1e-9                   # one m_Ed, the applied loads
    assert abs(s["span"]["rc"]["M_R"] - (r["M_R"] - 1.35 * r["g_self"] * (rep.sc.L * 1e-3)**2 / 8.0)) < 1e-9     # M_R holds the own weight
    mods = s["span"]["wb"]["mods"]                                           # every module, the full ones and those of two half modules
    assert len(mods) == 2 * int(x.n_y) + 1 and abs(max(q["need"] for q in mods) - x.M_req) < 1e-9 and mods[0]["need"] > 0.0
    for k in (0, len(mods) // 4):                                            # the largest m_Ed over the stretch, at its point nearest mid-span
        t = min(max(0.5, mods[k]["y0"] / (x.L_y * 1e-3)), mods[k]["y1"] / (x.L_y * 1e-3))
        assert abs(mods[k]["need"] - x.M_req * 4.0 * t * (1.0 - t)) < 1e-9
    assert "EN 1990 eq. 6.10" in s["html"] and "Table 6.2" in s["html"]


def test_a_design_by_its_inputs_and_by_its_row_is_the_same():
    d = a.answer("/design", dict(i=0))
    strict(d)
    assert d["scene"]["meshes"] and {"warp", "weft", "units"} <= {x["name"] for x in d["scene"]["lines"]}
    assert a.answer("/design", dict(v=d["v"]))["i"] == 0


def test_a_clicked_row_stays_the_same_design_everywhere():
    d = rep.stored()[2]
    for i in (0, len(d) // 2, len(d) - 1):                  # failed designs leave gaps in the index of the family
        q = a.answer("/design", dict(i=i))
        assert q["i"] == i and all(float(d.iloc[i][k]) == q["v"][k] for k in rep.KEYS)
        assert a.answer("/init", {})["points"]["gwp"][i] == a._sig([d.iloc[i].gwp], 4)[0]


def _module_curves(r, sc, ss):
    """The M-k of every module along the span, at its mid-span cut, with its own s_F."""
    r = dict(r)
    solids = ss.solids_of(r, int(r["n_L"]))
    s_y = ss.periods(solids)[1]
    secs = [sc.section(r, y_0=f * s_y, solids=solids)[0] for f in sc.CUT_F]
    s_m = [float(v) for v in r["s_mods"].split(";")]
    n_m = [int(v) for v in r["n_mods"].split(";")]
    m = sc.material(r)
    pos = sc.module_positions(int(r["n_y"]), r["L_y"])
    return secs, [sc.with_spacing(sc.module_section(r, full, k, solids)[0], r, s, s_e=s).moment_curvature(m, n_k=100) for (_, full, _), s, k in zip(pos, s_m, n_m)]


def test_evaluate_tunes_the_spacing_per_module():
    import slab_pareto as p
    sc, ss = rep.sc, rep.ss
    for seed in range(5, 40):                                  # a buildable start may still fail the slit rule of the package
        r = p.decode(p.buildable_start(1, seed)[0])
        q = sc.evaluate(r)
        if q["status"] == "ok":
            break
    assert q["status"] == "ok" and q["tuned"] == 7
    n_m = [int(v) for v in q["n_mods"].split(";")]
    assert n_m == n_m[::-1] and max(n_m) <= q["n_E"] and n_m[0] <= n_m[len(n_m) // 2]    # no more extra layers at the supports than at mid-span
    n = int(q["n_y"])
    s_m = [float(v) for v in q["s_mods"].split(";")]
    assert len(s_m) == 2 * n + 1 and s_m == s_m[::-1] and all(sc.S_MIN <= v <= sc.S_MAX for v in s_m) and abs(s_m[n] - q["s_F"]) < 1e-9
    assert q["s_W"] == sc.web_spacing(r) and q["s_E"] == q["s_F"]      # s_W searched; the extra layers on s_F (user, 2026-11-10)
    secs, curves = _module_curves(q, sc, ss)                   # each module at its own mid-span cut, the tool with its own s_F
    M_m = [float(v) for v in q["M_mods"].split(";")]
    assert all(abs(c - mk["M_R"] / secs[0].width * 1e-3) < 0.01 for c, mk in zip(M_m, curves))
    util = min((c - mo) / me for c, (mo, me) in zip(M_m, sc.module_needs(n, q["L_y"], sc.GAMMA_C * q["t_eq"] * 1e3)) if me > 0)
    assert abs(q["M_R"] / (util * sc.m_required(q["L_y"])) - 1.0) < 1e-3          # own weight included; M_mods are stored to 0.01 kN m/m
    assert 1.0 <= util <= 1.0 + sc.M_OVER or q["s_F"] in (sc.S_MIN, sc.S_MAX)
    e_hs = [float(v) for v in q["e_h_mods"].split(";")]                # each module thickened only as far as its own layers need
    assert abs(sc.quantities(dict(r, e_h=q["e_h_eff"]))["t_eq"] - q["t_eq"]) < 1e-9
    assert abs(sc.quantities(dict(r, e_h=max(e_hs)))["module_kg"] - q["module_kg"]) < 1e-9
    assert q["t_eq"] <= p.closed_form(r)["t_eq"] + 1e-9                  # the closed form, on the e_h of the design, bounds it


def test_module_deflection_of_one_curve_is_the_tool():
    sc, ss = rep.sc, rep.ss
    sec = ss.rectangle(1000.0, 200.0, 30.0, 800.0, n_z=100)
    mk = sec.moment_curvature(dict(ss.LC3), n_k=80)
    m = 0.6 * mk["M_R"]
    assert abs(sc.module_deflection([mk] * 9, 4, m, 6000.0) / ss.beam_deflection(mk, m, 6000.0) - 1.0) < 1e-3


def test_the_deflection_table_gives_the_deflection_of_the_curves():
    sc, ss = rep.sc, rep.ss
    d = rep.stored()[2]
    d = d[d.tuned >= 6] if "tuned" in d else d.iloc[:0]
    for _, r in d[np.isfinite(d.w)].head(2).iterrows():
        secs, curves = _module_curves(r.to_dict(), sc, ss)
        assert abs(r.w / sc.module_deflection(curves, int(r.n_y), r.m_load * 1e3 * secs[0].width, r.L_y) - 1.0) < 0.01


def test_above_the_curve_is_inf_and_not_equivalent():
    a.answer("/apply", dict(q=500.0))
    r, F, d = rep.stored()
    assert np.isinf(r["w"]) and np.isinf(d.w).all() and F["n_equivalent"] == 0 and not d.w_ok.any()
    strict(a.answer("/init", {}))
    strict(a.answer("/rc", {}))
    strict(a.answer("/design", dict(i=0)))


def test_equivalence_by_hand():
    r, F, d = rep.stored()
    m_req = 1.5 * rep.sc.Q * 1e3 * (d.L_y * 1e-3)**2 / 8.0          # one m_Ed, the applied loads; M_R holds the own weight
    assert F["n_equivalent"] == int(((d.M_R >= m_req) & (d.M_R <= (1.0 + rep.sc.M_OVER) * m_req) & rep.rules(d) & np.isfinite(d.w)).sum())
    soft = dict(r, w=1e9)                                  # an RC slab that bends without limit: every design with a finite w is stiff enough
    m, w, make = rep.equivalents(d, soft)
    assert (np.isfinite(d.w) & make).sum() == (w & make).sum() and (m == d.M_ok).all()


def test_pareto_front_by_hand():
    import slab_pareto as p
    assert p.front([1, 2, 3, 2, 4], [3, 2, 1, 3, 1]).tolist() == [True, True, True, False, False]


def test_a_short_search_stores_what_the_page_reads(tmp_path):
    import slab_pareto as p
    path = str(tmp_path / "family.csv")
    i = p.run(pop=12, generations=2, path=path, fresh=True)
    assert i["generations"] == 2 and os.path.exists(path[:-4] + "_search.json")
    if i["n_mk"]:
        assert len(np.load(path[:-4] + "_w.npy")) == i["n_mk"]


def test_a_combination_not_stored_names_the_reason():
    assert "finder limits" in a.answer("/design", dict(v=dict(L_z=150.0, h=15.0, gamma=0.7, n_x=12.0, n_y=12.0, n_L=1.0, n_E=0.0)))["missing"]


def test_rc_scene_and_comparison_with_a_selected_design():
    r = a.answer("/rc", {})
    strict(r)
    assert r["mk"]["m"] and r["ld"]["w"] and r["scene"]["box"][5] == rep.stored()[0]["h"]
    c = a.answer("/compare", dict(i=0))
    strict(c)
    assert len(c["bars"]) == 2 and "WB, selected" in c["html"] and "M_R / m_Ed" in c["html"]


def test_manufacture_is_the_module_of_the_finder():
    af = rep.af
    sc = rep.sc
    w = rep.stored()[2].iloc[0].to_dict()
    m = sc.manufacture(w)
    box = af.module_box(w["a"], w["b"], w["gamma"], w["e_x"], w["e_y"], w["h"], kind="TMSEB")
    assert abs(m["LM_x"] - box[0]) < 1e-6 and abs(m["LM_y"] - box[1]) < 1e-6 and abs(m["LM_z"] - box[2]) < 1e-6
    assert abs(m["t_V"] - af.facet_thickness(w["a"], w["b"], w["gamma"], w["h"])["V"]) < 1e-6
    assert abs(w["t_V"] - m["t_V"]) < 1e-9 and abs(w["gap"] - m["gap"]) < 1e-9


def test_extra_layers_in_the_strip_by_hand():
    sc = rep.sc
    assert sc.strip_layers(1) == 2 and sc.strip_layers(2) == 3 and sc.strip_layers(4) == 5 and sc.t_cast_strip(2) == sc.t_cast_min(3)
    assert sc.t_cast_min(1) == 11.3 and sc.t_cast_min(7) == 7 * 1.3 + 8 * 5.0


def test_inputs_apply_at_once_and_reset():
    a0 = a.answer("/reset", {})
    assert abs(rep.lca.lc3_gwp_m3("central") - 136.2) < 1e-9
    n0 = len(a0["points"]["gwp"])
    b = a.answer("/apply", dict(cover=2.0, lm_x=2000.0, lca={"gwp.lc3_concrete.central": 180.0}))
    assert len(b["points"]["gwp"]) == n0 and abs(rep.lca.lc3_gwp_m3("central") - 180.0) < 1e-9 and rep.lca.lc3_gwp_m3("high") == 180.0
    c = a.answer("/apply", {"lca": {"gwp.rc_concrete_C30_37.central": 300.0}})
    assert abs(c["rc_point"]["gwp"] - rep.stored()[0]["lca"]["central"]["gwp"]) < 1e-9 and rep.lca.MODEL["gwp"]["rc_concrete_C30_37"]["central"] == 300.0
    a.answer("/reset", {})
    assert rep.lca.MODEL["gwp"]["rc_concrete_C30_37"]["central"] == 227.0 and rep.sc.COVER == 5.0


def test_a_new_load_applies_without_a_search_and_a_new_span_asks_for_one():
    d0 = rep.stored()[2].copy()
    a.answer("/apply", dict(q=5.0))
    d1 = rep.stored()[2]
    k = np.isfinite(d1.w)
    assert (d1.w[k] >= d0.w[k]).all() and rep.stored()[0]["w"] > 0.0
    a.answer("/reset", {})
    m = a.answer("/apply", dict(L_y=7123.0))
    strict(m)
    assert m["need_search"] and "L_y = 7123" in m["text"] and "x 7123 x" in m["preview"]["title"] and m["preview"]["sec"]["h"] >= 100.0       # the RC slab of the new span is designed
    assert rep.sc.L == 6000.0 and mk.L == 6000.0


def test_nothing_of_the_code_rules_is_in_the_inputs():
    gone = {"q_k", "g_2", "partition", "psi_0", "psi_1", "psi_2", "uls", "sls", "w_limit", "gamma_r", "phi"}
    assert not gone & set(slab_inputs.DEFAULTS) and not gone & set(slab_inputs.load())
    assert math.isclose(slab_inputs.DEFAULTS["q"], 3.5)
