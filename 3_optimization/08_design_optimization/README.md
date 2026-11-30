# 08 Design optimization

**Status: Available**: code and tests in this folder (counts below).

The multidisciplinary design optimization of a floor (12_MDO of the thesis): a one-way RC slab against the bolted waterbomb
assemblies that carry the same floor and load, compared by embodied carbon, material cost, capacity and deflection.

- **Reference**: the RC slab designed to EN 1992-1-1 with the German National Annex, ULS and SLS with its detailing, the one of
  least kg CO2-eq (`slab_rc_ec2.py`), and its M-κ curve with mean values (`slab_rc_mk.py`).
- **Design vector** per assembly: units n_x, n_y, depth L_z, strip e_x, plate h, roving area A_f, and per module i along the span
  the extra layers n_E,i and the grid s_F,i (tailored) or one of each for all modules (uniform). The module comes from the
  closed-form assembly finder of stage 02, so every design fills the floor exactly.
- **One evaluation**: the M-κ curve of the mid-span cut of every module (section model `fesolver.moment_curvature`, stage 05),
  the grid of each module tuned so that m_Ed,i ≤ M_Rd,i ≤ 1.05 m_Ed,i, the deflection by virtual work on the same curve, and
  GWP and cost per m² from stage 09 (`slab_capacity.py`).
- **Constraints**: the capacity band per module, and the manufacturing rules in closed form (castable facet thickness, room for
  the layers, module size and weight, unit counts, the floor size), so a design that breaks one never gets an M-κ curve.
- **Searches**: a guided two-level search (every grid, then a compass pattern search on L_z and e_x; `slab_guided.py`),
  NSGA-II on carbon against deflection (pymoo, `slab_pareto.py`, `slab_nsga.py`), a genetic algorithm and simulated annealing
  (`slab_single.py`), and **constrained Bayesian optimization with Gaussian processes** (`mdo_surrogate.py`): a GP classifier of
  "the module can be built", GPs on ln GWP and ln(M_R/m_Ed), and the acquisition EI × P(build) × P(M_R/m_Ed in [1, 1.05]),
  run against the genetic algorithm on the same problem.
- **Studies**: square floors of 3 × 3 to 6 × 6 m, tailored against uniform reinforcement (`slab_size_study.py`,
  `slab_size_pareto.py`, `slab_size_pareto_figures.py`); timings of the M-κ solver, reference against compiled and against a
  population solved in one compiled call (`bench_mk_solver.py`, `mk_batch.py`).
- **Page**: `slab_app.py`, a tabbed page (stand-alone on port 8773 or in a notebook through anywidget): rules and coefficients,
  loads and design moment, RC slab, the designs with their Pareto front and one design in 3-D, its cuts, and a list of runs
  (`slab_runs.py`) to start, stop, open and compare (`slab_compare.py`).

| Part | Where |
|---|---|
| Inputs of the floor, the RC slab, the rules and the coefficients (defaults in `slab_inputs.py`) | `input/slab_inputs.yaml`, `scripts/slab_inputs.py` |
| RC reference slab: EN 1992-1-1 design, M-κ, steel quantity | `scripts/slab_rc_ec2.py`, `scripts/slab_rc_mk.py`, `scripts/slab_rc_reference.py` |
| Section model of the waterbomb cut, room for the facet thickening | `scripts/slab_section.py`, `scripts/slab_facets.py` |
| One design: capacity, deflection table, GWP, cost, rules | `scripts/slab_capacity.py` |
| Guided search, NSGA-II, GA and SA | `scripts/slab_guided.py`, `scripts/slab_pareto.py`, `scripts/slab_nsga.py`, `scripts/slab_single.py` |
| Constrained Bayesian optimization (GPs) against the genetic algorithm | `scripts/mdo_surrogate.py` |
| Size study, tailored against uniform | `scripts/slab_size_study.py`, `scripts/slab_size_pareto.py`, `scripts/slab_size_pareto_figures.py` |
| M-κ solver timings, batched population | `scripts/bench_mk_solver.py`, `scripts/mk_batch.py` |
| Page, its tables, its runs, run comparison, notebook setup | `scripts/slab_app.py`, `scripts/slab_report.py`, `scripts/slab_runs.py`, `scripts/slab_compare.py`, `scripts/slab_steps.py` |
| The problem written out (RC slab, materials, loads, design vector, objective, section model, constraints, solution) and the page | `notebooks/slab_comparison.ipynb` |
| The same page in the cframe AppFrame (Streamlit) | `slab_cframe/` (needs `cframe`, the app frame of the CSCP group, not public) |
| Page answers against the M-κ tool, hand checks of the RC slab | `tests/` |

## Run

```bash
pip install -e "1_geometry/01_differentiable_geometry"           # from the repository root
pip install numpy scipy pandas pyyaml numba pymoo scikit-learn matplotlib plotly anywidget traitlets pytest
cd 3_optimization/08_design_optimization
python scripts/slab_guided.py          # the guided search of input/slab_inputs.yaml -> output/Slab_Comparison/family<floor>.csv
python scripts/slab_app.py             # the page, http://127.0.0.1:8773/
python scripts/mdo_surrogate.py        # Bayesian optimization against the genetic algorithm -> output/MDO_Surrogate/
pytest -q tests
```

The page tests read the stored guided search of the default inputs, `output/Slab_Comparison/family.csv`. Without it they skip;
this writes it (25 grids, 3285 M-κ designs, 0h08m12s on an Apple M1 Pro):

```bash
SLAB_FLOOR="$(python -c 'import json, sys; sys.path.insert(0, "scripts"); import slab_inputs; print(json.dumps(slab_inputs.DEFAULTS))')" \
    python scripts/slab_guided.py
```

`pytest -q tests` on an Apple M1 Pro without `cframe`, with and without that search:

```
22 passed, 1 skipped          # with output/Slab_Comparison/family.csv
10 passed, 13 skipped         # without it (a fresh clone): 12 page tests skip
```

The one test that always skips here is `test_slab_cframe.py`, which needs `cframe`.

A short Bayesian optimization, `mdo_surrogate.bo_trial(seed=0, n_init=6, n_total=10)`, runs in this folder: 10 evaluations in
0h03m59s on an Apple M1 Pro, most of it the pool of 20000 designs that meet the closed rules (built once, then read). This
checks the path only. The full comparison (`python scripts/mdo_surrogate.py`: 8 BO trials, the genetic algorithm, the guided
search) has not been run in this repository.

`output/` holds every search and is not published.

**Takes from:** 01 (module geometry), 02 (assembly finder: the module that fills the floor), 05 (M-κ section model,
`fesolver.moment_curvature`), 07 (surrogates), 09 (kg CO2-eq and EUR per material).
**Hands on to:** 14 (the MDO tab of the WB-Workflow shows this page; `wbpipe.mdo_fe` and `wbpipe.mdo_batch` check the
designs of `mdo_surrogate.py` with full M7 runs of stage 05), 01 (next design parameters), 12 (design to build).
