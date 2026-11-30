"""
slab_lca - GWP and material cost per m2 of floor, RC slab and bolted waterbomb assembly

Reads the assumed coefficients of 09_life_cycle_assessment/lca_model.yaml (11_LCA_Cost of the thesis), boundary A1-A3, materials only. Every function takes
level = low, central or high, so one call gives one end of the band; all coefficients move together.

    RC:  GWP = k_c h + k_s m_s
    WB:  GWP = k_lc3 V_c + n_L k_t A_t + n_b k_b        per m2 of floor

Run as a script to write 09_life_cycle_assessment/lca_report.md.
"""
import os
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "..", "lca_model.yaml")
REPORT_PATH = os.path.join(HERE, "..", "lca_report.md")
LEVELS = ("low", "central", "high")


def one_gwp(model):
    """One kg CO2-eq and one price per unit of each material (user, 2026-11-06): low and high take the central value, the ranges of lca_model.yaml stay there as sources."""
    for group in ("gwp", "price"):
        for v in model[group].values():
            if isinstance(v, dict) and "central" in v:
                v["low"] = v["high"] = v["central"]
    return model


def load_model(path=MODEL_PATH):
    with open(path, encoding="utf8") as fh:
        return one_gwp(yaml.safe_load(fh))


MODEL = load_model()


def apply_inputs(values, model=MODEL):
    """The LC3 factor and the overrides of slab_inputs on the model; returns the model."""
    for key, v in (values.get("lca") or {}).items():
        a, b, c = key.split(".")
        model[a][b][c] = float(v)
    return one_gwp(model)


def lc3_gwp_m3(level="central", model=MODEL):
    """kg CO2-eq per m3 of the LC3 concrete, its own input in lca_model.yaml (gwp.lc3_concrete)."""
    return model["gwp"]["lc3_concrete"][level]


def textile_masses(model=MODEL, warp=1.0, spacing=None):
    """Fibre and resin of one impregnated layer [kg/m2]; a tex is g/km, so g/m = tex/1000 per roving. warp scales the area of the warp rovings,
    spacing is that of the square grid, warp and weft [mm], by default the one of the model."""
    t = model["textile"]
    rovings_per_m = 1000.0 / (t["spacing_mm"] if spacing is None else spacing)
    fibre = (warp * t["warp_tex"] + t["weft_tex"]) * 1e-6 * rovings_per_m
    v_f = t["fibre_volume_fraction"]
    resin = fibre / t["rho_fibre_kg_m3"] * (1.0 - v_f) / v_f * t["rho_resin_kg_m3"]
    return fibre, resin


def textile_gwp_m2(level="central", model=MODEL, warp=1.0, spacing=None):
    """GWP of one impregnated layer [kg CO2-eq per m2 of layer]."""
    fibre, resin = textile_masses(model, warp, spacing)
    g = model["gwp"]
    return fibre * g["carbon_fibre"][level] + resin * g["epoxy_resin"][level]


def textile_price_m2(level="central", model=MODEL, warp=1.0, spacing=None):
    """Price of one impregnated layer [EUR per m2 of layer], in proportion to its fibre mass when the warp rovings are larger or the grid wider."""
    return model["price"]["carbon_textile_impregnated"][level] * textile_masses(model, warp, spacing)[0] / textile_masses(model)[0]


def bolt_set(level="central", model=MODEL):
    """GWP [kg CO2-eq] and price [EUR] of one bolt with nut, two washers and inlay."""
    f, g, p = model["fasteners"], model["gwp"], model["price"]
    steel = f["bolt_kg"] + f["nut_kg"] + f["washers_kg"]
    return (steel * g["fasteners_steel"][level] + f["inlay_kg"] * g["rubber_inlay"][level],
            steel * p["fasteners_steel"][level] + f["inlay_kg"] * p["rubber_inlay"][level])


def rc_per_m2(h_mm, steel_kg_m2, level="central", concrete="rc_concrete_C30_37", model=MODEL):
    """RC slab per m2 of floor."""
    g, p = model["gwp"], model["price"]
    v = h_mm * 1e-3
    gwp_c, gwp_s = v * g[concrete][level], steel_kg_m2 * g["rebar_B500"][level]
    cost_c, cost_s = v * p["rc_concrete_C30_37"][level], steel_kg_m2 * p["rebar_B500"][level]
    return {"gwp": gwp_c + gwp_s, "cost": cost_c + cost_s, "gwp_concrete": gwp_c, "gwp_steel": gwp_s,
            "cost_concrete": cost_c, "cost_steel": cost_s}


def wb_per_m2(t_eq_mm, layer_area_ratio, n_layers, bolts_per_m2, level="central", model=MODEL, warp=1.0, spacing=None, strip_area=0.0, strip_spacing=None, web_area=0.0, web_spacing=None):
    """Bolted waterbomb per m2 of floor: equivalent thickness t_eq = V/A_floor, flat layer area per floor area, warp the area factor of the warp rovings.
    strip_area is the layer area of the extra layers in the strip per floor area, on their own grid strip_spacing, by default that of the full layers;
    web_area the part of the full layer in the webs and top flanges, on the grid web_spacing."""
    p = model["price"]
    v = t_eq_mm * 1e-3
    a_t = layer_area_ratio * n_layers
    b_g, b_c = bolt_set(level, model)
    s_e = spacing if strip_spacing is None else strip_spacing
    s_u = spacing if web_spacing is None else web_spacing
    gwp_c, gwp_t, gwp_b = v * lc3_gwp_m3(level, model), a_t * textile_gwp_m2(level, model, warp, spacing) + strip_area * textile_gwp_m2(level, model, warp, s_e) + web_area * textile_gwp_m2(level, model, warp, s_u), bolts_per_m2 * b_g
    cost_c = v * p["lc3_concrete"][level]
    cost_t, cost_b = a_t * textile_price_m2(level, model, warp, spacing) + strip_area * textile_price_m2(level, model, warp, s_e) + web_area * textile_price_m2(level, model, warp, s_u), bolts_per_m2 * b_c
    return {"gwp": gwp_c + gwp_t + gwp_b, "cost": cost_c + cost_t + cost_b, "gwp_concrete": gwp_c, "gwp_textile": gwp_t,
            "gwp_bolts": gwp_b, "cost_concrete": cost_c, "cost_textile": cost_t, "cost_bolts": cost_b}


def write_report(path=REPORT_PATH, model=MODEL):
    fibre, resin = textile_masses(model)
    rows = ["# LCA and material-cost coefficients", "",
            "Generated by `scripts/slab_lca.py` from `lca_model.yaml`. "
            f"Status: {model['meta']['status']}. Boundary {model['meta']['boundary']}, {model['meta']['scope']}.", "",
            "| Derived quantity | low | central | high |", "|---|---|---|---|",
            "| LC3 concrete, kg CO2-eq/m3 | " + " | ".join(f"{lc3_gwp_m3(k, model):.0f}" for k in LEVELS) + " |",
            "| Impregnated textile, kg CO2-eq per m2 of layer | "
            + " | ".join(f"{textile_gwp_m2(k, model):.2f}" for k in LEVELS) + " |",
            "| One bolt set, kg CO2-eq | " + " | ".join(f"{bolt_set(k, model)[0]:.3f}" for k in LEVELS) + " |",
            "| One bolt set, EUR | " + " | ".join(f"{bolt_set(k, model)[1]:.3f}" for k in LEVELS) + " |", "",
            f"One textile layer holds {fibre:.3f} kg/m2 of fibre and {resin:.3f} kg/m2 of resin.", ""]
    with open(path, "w", encoding="utf8") as fh:
        fh.write("\n".join(rows))
    return "\n".join(rows)


if __name__ == "__main__":
    print(write_report())
