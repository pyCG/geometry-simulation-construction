# 09 Life-cycle assessment

**Status: Available**: code and tests in this folder (counts below). The coefficients are assumed, no EPD has been checked.

Cradle-to-gate (A1–A3) global warming potential and material cost per m² of floor, materials only (no formwork, moulds, labour,
transport or end of life), for the RC slab and for the bolted waterbomb assembly. They are the objective of stage 08.

    RC:  GWP = k_c h + k_s m_s
    WB:  GWP = k_lc3 V_c + n_L k_t A_t + n_b k_b        per m² of floor

with the LC3 concrete per m³, one impregnated carbon textile layer per m² (fibre and resin masses from the roving tex, the
spacing and the fibre volume fraction, scaled with the warp roving area and the grid), and one bolt set (bolt, nut, washers,
rubber inlay). Each function takes the level low, central or high; since 6 Nov 2026 low and high take the central value
(one value per material) and the ranges in the YAML stay as their sources.

| Part | Where |
|---|---|
| Coefficients, each with the source it was read from, the textile and the bolt set | `lca_model.yaml` |
| GWP and cost per m²: RC slab, waterbomb assembly, textile masses, bolt set | `scripts/slab_lca.py` |
| The derived coefficients, written by `python scripts/slab_lca.py` | `lca_report.md` |
| Textile masses by hand, ordered bands, report equal to the model | `tests/test_slab_lca.py` |

## Run

```bash
pip install pyyaml pytest
cd 3_optimization/09_life_cycle_assessment
python scripts/slab_lca.py      # writes lca_report.md
pytest -q tests
```

`pytest -q tests` on an Apple M1 Pro:

```
3 passed
```

The values of the page of stage 08 (`lca` in its `input/slab_inputs.yaml`) override those of `lca_model.yaml` through
`slab_lca.apply_inputs`.

**Takes from:** 01, 02 (material quantities of the modules and assemblies: concrete volume, layer areas, bolts, through the
evaluation of stage 08). **Hands on to:** 08 (objective: kg CO2-eq per m², cost per m²).
