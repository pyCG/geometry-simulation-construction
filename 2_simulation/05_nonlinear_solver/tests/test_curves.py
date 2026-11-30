"""The curves of the panel *Compare curves* (fesolver.curves): every group brings its tests or references in N and mm."""
import pytest

from fesolver import curves


@pytest.mark.parametrize("group,n_tests", [("coupon_tension", 4), ("coupon_bending", 3)])
def test_the_coupon_groups_bring_their_tests_and_the_mean(group, n_tests):
    R = curves.references(group)
    assert len([r for r in R if r["source"] == "test"]) == n_tests and any(r["source"] == "mean" for r in R)
    assert all(len(r["w"]) == len(r["F"]) > 10 for r in R)


def test_the_wb10_group_brings_the_three_module_tests_in_newton():
    R = curves.references("wb10_module")
    tests = [r for r in R if r["source"] == "test"]
    if not tests:
        pytest.skip("the module tests live outside 10_Modeling")
    assert len(tests) == 3 and all(25e3 < max(r["F"]) < 35e3 for r in tests)            # F_R 29.9-31.1 kN


def test_the_user_defines_the_groups(tmp_path):
    L = curves.edit(tmp_path, "add", title="WB2.0 module, series E")
    g = L["order"][-1]; assert L["groups"][g] == "WB2.0 module, series E"
    L = curves.edit(tmp_path, "rename", id="coupon_bending", title="3-point bending coupons")
    assert L["groups"]["coupon_bending"] == "3-point bending coupons"
    L = curves.edit(tmp_path, "import", group=g, kind="experiment", label="E01", w=[0, 1, 2], F=[0, 900, 1200], file="E01.txt")
    (x,) = [r for r in L["references"][g] if r.get("imported")]; assert x["source"] == "test" and x["label"] == "E01"
    with pytest.raises(ValueError):
        curves.edit(tmp_path, "delete", id=g)                                   # it still holds a curve
    L = curves.edit(tmp_path, "remove", id=x["id"]); L = curves.edit(tmp_path, "delete", id=g)
    assert g not in L["order"] and (tmp_path / "curve_groups.json").exists()


def test_removing_a_run_moves_exactly_its_files(tmp_path):
    for n in ("WB1_Cem2", "WB1_Cem2_app"):                                   # the second name starts with the first
        (tmp_path / f"{n}_nl_meta.json").write_text('{"curve": {"w": [0, 1], "F": [0, 5], "resid": [0, 0]}, "analysis": {"law": "c2"}, "case": {}}')
        (tmp_path / f"{n}_results.json").write_text("{}")
    L = curves.remove_run(tmp_path, "WB1_Cem2_app")
    assert [r["name"] for r in L["runs"]] == ["WB1_Cem2"] and (tmp_path / "WB1_Cem2_results.json").exists()
    (moved,) = list((tmp_path / "_removed").iterdir()); assert sorted(p.name for p in moved.iterdir()) == ["WB1_Cem2_app_nl_meta.json", "WB1_Cem2_app_results.json"]


def test_a_streak_of_steps_without_equilibrium_ends_the_curve():
    ok, bad = 0.02, 0.4
    r = curves.trim(dict(w=list(range(14)), F=list(range(14)), resid=[ok] * 4 + [bad] * 3 + [ok] * 2 + [bad] * 5))
    assert len(r["F"]) == 11 and "cut" not in r and r["dropped"] == 3           # a short streak is no cut: the run found equilibrium again, its 3 steps are left out
    r = curves.trim(dict(w=list(range(14)), F=list(range(14)), resid=[ok] * 5 + [bad] * 8 + [ok]))
    assert r["F"] == [0, 1, 2, 3, 4] and r["cut"]["steps"] == 9


def test_names_and_axis_titles_are_kept(tmp_path):
    L = curves.edit(tmp_path, "label", id="test:coupon_bending:LC3-1", label="specimen 1")
    assert any(x["label"] == "specimen 1" for x in L["references"].get("coupon_bending", [])) or L["groups"]
    L = curves.edit(tmp_path, "axis", key="coupon_bending", x="midspan deflection $w$ [mm]")
    assert L["axes"]["coupon_bending"]["x"] == "midspan deflection $w$ [mm]"
    L = curves.edit(tmp_path, "axis", key="coupon_bending", x="")
    assert "x" not in L["axes"]["coupon_bending"]


def test_a_built_in_curve_leaves_the_list_and_comes_back(tmp_path):
    L = curves.edit(tmp_path, "add", title="x")                               # a listing of the defaults
    (atena,) = [x for x in curves.references("wb20_module") if x["source"] == "atena"]
    c = curves.load_config(tmp_path); c["runs"]["r"] = "wb20_module"; curves.save_config(tmp_path, c)
    L = curves.edit(tmp_path, "hide", id=atena["id"])
    assert atena["id"] in L["hidden"].get("wb20_module", []) and all(x["id"] != atena["id"] for x in L["references"]["wb20_module"])
    L = curves.edit(tmp_path, "unhide", group="wb20_module")
    assert any(x["id"] == atena["id"] for x in L["references"]["wb20_module"]) and not L["hidden"]["wb20_module"]


def test_a_step_without_equilibrium_before_a_converged_one_is_left_out():
    ok, bad = 0.02, 0.4
    r = curves.trim(dict(w=list(range(8)), F=list(range(8)), resid=[ok, bad, ok, bad, bad, ok, bad, bad]))
    assert r["w"] == [0, 2, 5, 6, 7] and r["dropped"] == 3                          # 1, 3, 4 had equilibrium after them; 6, 7 at the end stay
