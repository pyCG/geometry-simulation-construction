# 08 Design optimization

This stage designs a floor of bolted waterbomb modules and a one-way reinforced-concrete (RC) slab for the same floor and
load, and compares them by embodied carbon, material cost, capacity and deflection.

The RC slab is designed to EN 1992-1-1 with the German National Annex, and the passing slab with the least kg CO2-eq is
the reference. A waterbomb design sets the units, depth, strip width, plate thickness and reinforcement, either per module
(tailored) or the same for all (uniform). Each module is checked with a moment-curvature (M-κ) curve at mid-span, and its
textile grid is chosen so that m_Ed ≤ M_Rd ≤ 1.05 m_Ed. GWP and cost come from stage 09. Designs that break a
manufacturing rule are rejected before any M-κ curve is computed.

The designs are searched with a guided grid search, NSGA-II, a genetic algorithm, simulated annealing, and a constrained
Bayesian optimization with Gaussian processes.

## What's in here

| File | What it does |
|---|---|
| `input/slab_inputs.yaml` | Floor, loads, RC slab, manufacturing rules and coefficients |
| `scripts/slab_rc_ec2.py`, `scripts/slab_rc_mk.py` | RC reference slab: Eurocode design and its M-κ curve |
| `scripts/slab_capacity.py` | One waterbomb design: capacity, deflection, GWP, cost, rules |
| `scripts/slab_guided.py`, `scripts/slab_nsga.py`, `scripts/slab_single.py` | Guided search, NSGA-II, genetic algorithm and simulated annealing |
| `scripts/mdo_surrogate.py` | Bayesian optimization against the genetic algorithm |
| `scripts/slab_size_study.py` | Square floors from 3 × 3 to 6 × 6 m, tailored against uniform |
| `scripts/slab_app.py` | Interactive page, stand-alone or in a notebook |
| `notebooks/slab_comparison.ipynb` | The problem written out step by step, with the page |

## Run it

```bash
pip install -e "1_geometry/01_differentiable_geometry"           # from the repository root
pip install numpy scipy pandas pyyaml numba pymoo scikit-learn matplotlib plotly anywidget traitlets pytest
cd 3_optimization/08_design_optimization
python scripts/slab_guided.py          # the guided search of input/slab_inputs.yaml -> output/Slab_Comparison/family<floor>.csv
python scripts/slab_app.py             # the page, http://127.0.0.1:8773/
python scripts/mdo_surrogate.py        # Bayesian optimization against the genetic algorithm -> output/MDO_Surrogate/
pytest -q tests
```

## Notes

- The page tests read the stored guided search of the default inputs, `output/Slab_Comparison/family.csv`, and skip without
  it. This command writes it (25 grids, 3285 M-κ designs, 0h08m12s on an Apple M1 Pro):

  ```bash
  SLAB_FLOOR="$(python -c 'import json, sys; sys.path.insert(0, "scripts"); import slab_inputs; print(json.dumps(slab_inputs.DEFAULTS))')" \
      python scripts/slab_guided.py
  ```

- Test results on an Apple M1 Pro: `22 passed, 1 skipped` with that file, `10 passed, 13 skipped` on a fresh clone.
  `test_slab_cframe.py` always skips here, because `slab_cframe/` needs `cframe`, the app frame of the CSCP group, which is
  not public.
- A short Bayesian optimization, `mdo_surrogate.bo_trial(seed=0, n_init=6, n_total=10)`, ran 10 evaluations in 0h03m59s on
  an Apple M1 Pro. That only checks the code path. The full comparison (8 BO trials, the genetic algorithm and the guided
  search) has not been run in this repository.
- `output/` holds every search and is not published. Stage 14 shows this page in its MDO tab and re-checks chosen designs
  with full M7 runs (`wbpipe.mdo_fe`, `wbpipe.mdo_batch`).
