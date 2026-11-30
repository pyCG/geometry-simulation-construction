# 03 Material calibration

**Status: Available** for the calibration on the tension coupons and its check on the bending coupon by the section;
**being added**: the 3-D finite element runs of the coupons (see *Not in this folder yet*).

The parameters of the concrete and the rovings come from the coupon tests of the carbon-reinforced concrete. The tension coupons
calibrate, the bending coupons validate, and nothing is fitted on bending. The point law of the tension coupon,
F(ε) = A_c σ_c(ε) + A_f E_r ε, is evaluated at the crack band of the coupon's mesh. E and f_c are held as measured. f_t, G_F and
E_r are found by a trust-region minimax search (`fesolver.calib.search`) against the mean of the tests, with the constraint that
the force must not fall after the concrete cracks. f_ru follows from the mean failure strain. Every calibration gives three sets:
M7 alone, Cementitious2 alone, and one common to both laws. The bending coupon is then predicted from a tension set through the N–M
section (closed forms for the cracked section, the crack-spacing ratio and the crushing failure). The M7 constants k1, c17, h0 that
reproduce (E, f_t, f_c, G_F) at a band come from `module_calibration.py` of stage 05.

| Part | Where |
|---|---|
| Calibration on the tension coupons: point laws of Cementitious2 and M7, no-fall rule, three sets | `outputs/tension_calibration.py` |
| Trust-region minimax search, test files read by fixed rules, the project | `fesolver/calib/search.py`, `experiments.py`, `project.py` (stage 05) |
| Bending coupon from a tension set by the N–M section, no fit | `outputs/bending_shift.py` |
| Calibration from the section alone, without the FE | `outputs/analytical_calibration.py` |
| Point-law identification on the tension tests | `outputs/identify_point.py` |
| Material grid and FE trust-region search on the bending coupon | `outputs/material_study.py`, `outputs/calibration_search.py` |
| Coupon study, the jobs of a calibration, mesh convergence of the set | `outputs/coupon_study.py`, `outputs/coupon_calibration.py`, `outputs/convergence_study.py` |
| Rovings on the three specimens at once (least largest misfit) | `outputs/calibrate_rovings.py` |
| M7 constants at a band (k1, c17, h0) | `outputs/module_calibration.py` (stage 05) |
| Module study with a material of one's choice | `outputs/module_study.py` |
| Earlier identification: test files read, crack detection | `legacy/fea_steps.py` |
| Where the solver and the laboratory data are | `outputs/_paths.py` |
| Coupon cases (final calibration) | `cases/predefined/coupon_tension.json`, `coupon_bending.json` (stage 05) |

## Run it

```bash
pytest tests/                                              # from this folder; stage 05 is found next to it
export WB_LAB_DATA=/path/to/the/laboratory/data            # not published, layout in outputs/_paths.py
python outputs/tension_calibration.py all                  # the three sets -> outputs/tension_only/result.json
```

Tests: 6 in all. Without the laboratory data, 4 pass and 2 are skipped ("needs laboratory data that is not published"). With it,
all 6 pass, and the Cementitious2 set and the misfit of the common set reproduce the PhD record exactly. The 9 tests of the section
(`2_simulation/05_nonlinear_solver/tests/test_bending_shift.py`, run from stage 05) need no data and pass.

## Not in this folder yet

- The laboratory data: the coupon curves, the testing-machine exports and the reference curves are not published. Every script
  reads them through `WB_LAB_DATA`; without it, a script stops at the first test it needs.
- The 3-D coupon runs. `run_bending.py` and the earlier coupon mesher (`damage.py`, `cells.py`) build the coupon with the TET10/Gmsh
  mesh API that was removed on 27 Nov 2026, and they do not run in the PhD either. Until they move onto `swept_mesh`, the steps that
  start a bending run (`material_study`, `calibration_search`, `coupon_study`, `coupon_calibration`, `convergence_study`, and
  `fesolver.coupon_jobs` / `fesolver.calib.engine` of stage 05) only read cached runs.

**Takes from:** laboratory coupon tests (not published), 05 (fesolver, M7 constants). **Hands on to:** 05 (material parameters of
the cases, `coupon_jobs.DEFAULTS`), 10 (the validated model).
