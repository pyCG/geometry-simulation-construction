"""Rule of mixtures: nominal smearing and the per-module values from the laid rovings."""
import numpy as np

from fesolver.material import homogenise_modules, smear


def test_nominal_smearing():
    m = dict(E_c=24000, nu_c=0.2, rho_c=2.4e-6, f_ct=2.3, include=True, E_r=170000, rho_r=1.8e-6, A_warp=1.81, A_weft=1.81, l_x=12.7, l_y=12.7, n_layers=1)
    h = 15.0
    out = smear(m, h)
    V = 1 * (1.81 / 12.7 + 1.81 / 12.7) / h
    assert abs(out["V_f"] - V) < 1e-12 and abs(out["E"] - ((1 - V) * 24000 + V * 170000)) < 1e-9
    assert abs(out["A_warp_per_m"] - 1000 * 1.81 / 12.7) < 1e-9 and out["nu"] == 0.2 and out["f_ct"] == 2.3
    assert smear(dict(m, include=False), h)["V_f"] == 0.0


def test_per_module_from_the_laid_rovings():
    from fesolver.geometry import UNIT, assembly_solids, build_module
    m = dict(include=True, A_warp=1.81, A_weft=1.81, l_x=12.7, l_y=12.7, n_layers=1)
    mod = build_module(dict(l_x=12.7, l_y=12.7, n_layers=1))
    solids = assembly_solids(mod, "TMSE", UNIT)
    nominal, mods = homogenise_modules(m, solids, mod.h)
    assert len(mods) == 5 and all(x["L_warp"] > 0 and x["L_weft"] > 0 for x in mods)
    for x in mods:   # laid rovings cover the developed facet area while inclined facets are thinner than h: above the plate value
        assert 0.5 * nominal["V_f"] < x["V_f"] < 2.0 * nominal["V_f"]
        assert x["E"] > 23800
    assert abs(mods[0]["V_f"] - mods[1]["V_f"]) < 1e-6                 # the quarters carry the same laid density as the full module
