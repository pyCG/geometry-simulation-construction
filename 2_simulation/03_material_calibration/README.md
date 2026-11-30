# 03 Material calibration

Finds the parameters of the concrete and the carbon rovings from coupon tests. I calibrate on the tension coupons and use
the bending coupons only as a check, so nothing is fitted to bending. The cases of stage 05 use the result.

On the tension coupon, E and f_c are kept as measured. f_t, G_F and E_r come from a trust-region minimax search against the
mean test curve, with the rule that the force must not drop after cracking. Each run gives three sets: M7, Cementitious2,
and one shared by both laws. The bending coupon is then predicted from a tension set with a cross-section (N-M) model.

## What's in here

| File | What it does |
|---|---|
| `outputs/tension_calibration.py` | Calibration on the tension coupons, writes the three sets |
| `outputs/bending_shift.py` | Predicts the bending coupon from a tension set |
| `outputs/analytical_calibration.py` | Calibration from the section model alone, without FE |
| `outputs/calibrate_rovings.py` | Fits the rovings to the three specimens at once |
| `outputs/_paths.py` | Where the solver and the lab data are |
| `../05_nonlinear_solver/fesolver/calib/search.py` | The trust-region minimax search |
| `../05_nonlinear_solver/outputs/module_calibration.py` | The M7 constants k1, c17, h0 for given E, f_t, f_c, G_F |

## Run it

```bash
pytest tests/                                     # 6 tests
export WB_LAB_DATA=/path/to/the/lab/data          # not published; layout in outputs/_paths.py
python outputs/tension_calibration.py all         # writes outputs/tension_only/result.json
```

Without the lab data, 4 tests pass and 2 skip. With it, all 6 pass. The 9 section tests in
`../05_nonlinear_solver/tests/test_bending_shift.py` need no data and pass.

## Limitations

- The lab data is not published. Without `WB_LAB_DATA`, each script stops at the first test file it needs.
- The 3-D finite element runs of the coupons are not here yet. Their mesher used an old TET10/Gmsh API that has been
  removed. Until it moves to `swept_mesh`, the scripts that would start a bending run (`material_study`,
  `calibration_search`, `coupon_study`, `coupon_calibration`, `convergence_study`) only read cached runs.
