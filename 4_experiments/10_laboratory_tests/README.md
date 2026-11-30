# 10 Laboratory tests

Compares the simulations of stage 05 with the load tests of single WB1.0 modules (FOLD-S-24) and of the 2 × 2 assemblies
WB_1 and WB_2. The test data itself is not published.

Curves are never tuned to match a test, and a quarter model is multiplied by its symmetry factor. Converged steps are drawn
as full dots, the others as open dots, and the peak force comes from converged steps only. To predict the assembly from a
cheaper model, the module, the periodic unit and the assembly are compared as beams at midspan, m = F L / (4 b), at the
same curvature κ = 12 w / L² or the same rotation θ = 4 w / L. The assembly tests include the self weight G = 2.76 kN.

## What's in here

| File | What it does |
|---|---|
| `scripts/m7_vs_tests.py` | One or more runs against the tests: forces, peak, stiffness, converged range, figure |
| `scripts/compare_wb10_m7.py` | Tailored meshes (Hex27T, TET10T) of the module and the periodic unit against the module tests |
| `scripts/pu_steps.py` | Module, periodic unit and 2 × 2 assembly: curves, beam link, prediction of the assembly |

The test curves and reference runs per group are defined in stage 05, in `fesolver/curves.py` and
`outputs/wb10_module.py`.

## Run it

```bash
cd 4_experiments/10_laboratory_tests
pytest tests/                                              # stage 05 is found next to this folder
python scripts/m7_vs_tests.py <run> ...                    # runs of 2_simulation/05_nonlinear_solver/simulations
```

## Notes

- There are 6 tests. Without the laboratory data, 5 pass and 1 skips. With the data (set `WB_LAB_DATA`), all 6 pass and
  the three module tests come out as in the PhD record. The run summaries of `m7_vs_tests.py` also match the PhD record for
  both M7 runs (secant and consistent tangent).
- The test records (catman and testing-machine exports) and their evaluation notebook are not published. Stage 05 still
  reads the module and assembly records from fixed paths of the PhD tree.
