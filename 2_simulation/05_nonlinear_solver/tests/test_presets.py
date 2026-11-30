"""The predefined simulations (fesolver.presets) build on their geometry: every support and load lands where its source puts it."""
import numpy as np
import pytest

from fesolver import presets
from fesolver.geometry import assembly_solids, build_module, resolve_instructions, touching_facets

MODULES = [k for k in presets.PRESETS if k.endswith("_module")]


@pytest.mark.parametrize("name", MODULES)
def test_every_module_preset_is_a_single_module_with_supports_and_one_imposed_displacement(name):
    c = presets.case(name)
    assert c["assembly"] == [] and c["supports"] and len([L for L in c["loads"] if L["type"] == "displacement"]) == 1
    assert c["analysis"]["law"] in ("linear", "c2", "m7") and c["source"]


def test_the_wb10_module_has_the_web_of_the_deck_bonded_to_it():
    c = presets.case("wb10_module")
    S = assembly_solids(build_module(c["parameters"]), c["kind"], resolve_instructions(c["assembly"]), web=c["web"])
    module, web = S
    X = np.asarray(module["X"]); assert X.max(0) - X.min(0) == pytest.approx([963.5, 761.3, 149.6], abs=0.5)    # WB1.0.stp
    W = np.asarray(web["X"]); assert W.max(0) - W.min(0) == pytest.approx([320.3, 15.0, 129.6], abs=0.5)         # deck: |x| 160.15, |y| 7.5, z 15 to 144.6
    assert web["volume"] / 1e6 == pytest.approx(0.448, abs=0.002)                                                # the deck's web in its box, 0.4479 L
    assert any(p[0] != p[2] for p in touching_facets(S))                                                          # the web is tied to the module
    assert all(f[0] == 1 for f in c["loads"][0]["facets"]) and len(c["loads"][0]["lines"]) == 4


def test_the_wb20_module_has_no_web_and_the_final_coupon_material():
    from fesolver.coupon_jobs import DEFAULTS
    c = presets.case("wb20_module")
    assert c["kind"] == "TMSE" and not c.get("web") and len(c["loads"][0]["facets"]) == 4
    assert c["material"]["f_ct"] == DEFAULTS["f_t"] and c["material"]["G_F"] == DEFAULTS["G_F"] and c["material"]["E_r"] == DEFAULTS["E_r"]


@pytest.mark.parametrize("kind", ["tension", "bending"])
def test_the_coupon_presets_name_a_run_of_each_law(kind):
    c = presets.case("coupon_" + kind)
    assert c["coupon"] == kind and set(c["runs"]) == {"c2", "m7"}


def test_a_web_needs_a_single_module():
    with pytest.raises(ValueError):
        assembly_solids(build_module(presets.WB10), "TMS", resolve_instructions("unit"), web=presets.WEB_WB10)


def test_the_wb10_assembly_is_a_quarter_with_symmetry_on_both_mid_planes_and_pretensioned_bolts():
    """The tested stacking is mirror-symmetric about the centre module's axes, so the quarter carries a quarter of everything."""
    from scipy.spatial import cKDTree
    from fesolver import real_assembly as ra
    full = ra.build(presets.WB10, grid={"n_x": 2, "n_y": 2}, t_pad=8.0, web_top=144.6, kind="TMS")
    X = np.vstack([q["X"] for q in full["solids"]]); c = np.asarray(full["solids"][1]["transform"][1][:2])
    for ax in (0, 1):
        Y = X.copy(); Y[:, ax] = 2 * c[ax] - Y[:, ax]
        assert cKDTree(X).query(Y)[0].max() < 0.15                                  # 0.11 mm: the corner drop rounded
    q = presets.case("wb10_assembly")
    assert q["real"]["quarter"] and q["symmetry"]["factor"] == 4 and q["tie"] == "contact"
    R = ra.build(presets.WB10, grid={"n_x": 2, "n_y": 2}, t_pad=8.0, web_top=144.6, kind="TMS", quarter=True)
    roles = [s["role"] for s in R["solids"]]
    assert roles.count("pad") == 4 and roles.count("web") == 5 and roles.count("corner") == 1 and len(ra.bolts(R["solids"])) == 8
    sym = [e for e in q["supports"] if e.get("symmetry")]
    assert {e["directions"][0] for e in sym} == {"x", "y"} and len(sym) == q["facts"]["symmetry_facets"] > 0
    assert [L["F_p"] for L in q["loads"] if L["type"] == "pretension"] == [presets.F_P_WB10]


def test_the_tested_stacking_carries_the_layers_of_the_material():
    """real_assembly.case_solids lays the textile of the case's material (n_layers 2 for WB1.0), not the package default (one layer)."""
    from fesolver.real_assembly import case_solids
    case = presets.wb10_assembly()
    assert case["material"]["n_layers"] == 2
    solids, _ = case_solids(case, None, case["kind"], None)
    layers = {k for s in solids if s.get("X_LR") for k in s["X_LR"]}
    assert len(layers) == 2


def test_wb10_assembly_without_pads_is_the_package_stacking():
    """stacking "package": the TMSB sheets at the package's lattice, no pad, the corner module in contact on the four lower
    pieces, every solid meshed in one conforming model."""
    from fesolver import presets, real_assembly as ra
    from fesolver.geometry import touching_facets
    c = presets.wb10_assembly(stacking="package", mesh_size=40.0)
    assert c["name"] == "WB1.0_assembly_quarter_nopad_Cem2" and c["kind"] == "TMSB" and c["facts"]["pads"] == 0
    R = ra.build(presets.WB10, kind="TMSB", quarter=True, stacking="package")
    S = R["solids"]
    assert all(s["conforming"] for s in S) and R["lattice_scale"] == [1.0, 1.0]
    tie = ra.ties(S, touching_facets(S))
    assert {k for k, v in tie.items() if v == "contact"} == {"0-1", "1-2", "1-3", "1-4"}
    assert len(ra.bolts(S)) == 16
