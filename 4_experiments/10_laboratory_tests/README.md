# 10 Laboratory tests

**Status: Available**, the comparison of the simulations with the load tests of modules and assemblies. The test data itself is
not published.

The runs of stage 05 are compared with the load tests of single WB1.0 modules (FOLD-S-24) and with the 2 × 2 assembly tests
WB_1 and WB_2. Curves are never tuned to match a test. A quarter model is multiplied by its symmetry factor. A step counts as
converged when its residual is within the run's own tolerance: converged steps are drawn as full dots and the others as open dots,
and the peak force is taken from the converged steps only. Each curve is summarized by the force at fixed deflections, the peak
and its deflection, the initial stiffness and the converged range. The module, the periodic unit and the assembly are linked as
beams at midspan: m = F L / (4 b) at the same curvature κ = 12 w / L² or the same rotation θ = 4 w / L. This link predicts the
assembly from a cheaper model, and the assembly tests carry the self weight G = 2.76 kN.

| Part | Where |
|---|---|
| Run vs tests: F at w, peak, initial stiffness, converged range, figure | `scripts/m7_vs_tests.py` |
| Tailored meshes (Hex27T, TET10T) on the module and the periodic unit against the module tests | `scripts/compare_wb10_m7.py` |
| Module, periodic unit and 2 × 2 assembly: curves, beam link κ/θ, prediction of the assembly, run tables | `scripts/pu_steps.py` |
| The tests and reference runs of each group | `fesolver/curves.py` (`references`, `trim`) (stage 05) |
| The module tests read (KMD1 against the midspan LVDT, unloading cycles removed) | `outputs/wb10_module.py` (`tests`) (stage 05) |
| Test files added in the app: table reader (separator and decimal comma found, columns guessed) | `wbpipe/experiments.py` (stage 14) |

## Run it

```bash
pytest tests/                                              # from this folder; stage 05 is found next to it
python scripts/m7_vs_tests.py <run> ...                    # runs of 2_simulation/05_nonlinear_solver/simulations
```

Tests: 6 in all. Without the laboratory data, 5 pass and 1 is skipped ("needs laboratory data that is not published"). With it,
all 6 pass: the three module tests come out as in the PhD record. The run summaries of `m7_vs_tests.py` also reproduce the PhD
record for both M7 runs (secant and consistent tangent).

## Not in this folder

- The test records (catman and testing-machine exports of the modules and the assemblies) and their evaluation notebook. They are
  laboratory data and are not published. With `WB_LAB_DATA` set, the test of the module records reads them. Stage 05
  (`fesolver.curves`, `outputs/wb10_module.py`) still reads the module and assembly records from fixed paths of the PhD tree.

**Takes from:** 05 (simulated force-deflection curves), 12 (cast modules). **Hands on to:** 05, 07 (validated model).
