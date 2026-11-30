# 09 Life-cycle assessment

Global warming potential (GWP) and material cost per m² of floor, for the RC slab and for the bolted waterbomb assembly.
These two numbers are the objectives of the design optimization in stage 08.

The scope is cradle-to-gate (A1-A3) and materials only: no formwork, moulds, labour, transport or end of life.

    RC:  GWP = k_c h + k_s m_s
    WB:  GWP = k_lc3 V_c + n_L k_t A_t + n_b k_b        per m² of floor

The waterbomb terms are the LC3 concrete, the impregnated carbon textile layers and the bolt sets. Every function takes a
level `low`, `central` or `high`, but for now low and high return the central value. The coefficients are assumptions,
not checked against an EPD.

## What's in here

| File | What it does |
|---|---|
| `lca_model.yaml` | Coefficients, each with its source; the textile and the bolt set |
| `scripts/slab_lca.py` | GWP and cost per m² for the RC slab and the waterbomb assembly |
| `lca_report.md` | Derived coefficients, written by `slab_lca.py` |
| `tests/test_slab_lca.py` | Textile masses by hand, band order, report matches the model |

## Run it

```bash
pip install pyyaml pytest
cd 3_optimization/09_life_cycle_assessment
python scripts/slab_lca.py      # writes lca_report.md
pytest -q tests                 # 3 passed on an Apple M1 Pro
```

The values set on the page of stage 08 (`lca` in its `input/slab_inputs.yaml`) override `lca_model.yaml` through
`slab_lca.apply_inputs`.
