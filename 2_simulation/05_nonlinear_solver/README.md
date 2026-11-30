# 05 Nonlinear solver

`fesolver`, my nonlinear finite element solver for thin folded concrete, about 37,000 lines of Python. The same equations
run on the CPU or the GPU, chosen with `FE_DEVICE=cpu|gpu`; stage 06 covers the GPU side.

It takes meshes from stage 04 (same package) and material parameters from stage 03. Its results feed the surrogates of
stage 07 and are compared with the lab tests in stage 10.

## What's in here

| File | What it does |
|---|---|
| `fesolver/nonlinear.py` | Newton with line search and bisection, and arc-length control |
| `fesolver/microplane.py`, `fesolver/cementitious2.py` | Concrete laws: microplane M7 and Cementitious2 (crack band) |
| `fesolver/hex20.py`, `fesolver/hex27.py`, `fesolver/run.py` | Elements TET10, Hex20R, Hex20W, Hex27, and the model setup |
| `fesolver/hex_embed.py` | Carbon rovings as bars embedded in the concrete elements |
| `fesolver/fe_struct.py`, `fesolver/fe_kernels.py` | CPU path: SciPy sparse matrices, CHOLMOD, Numba kernels |
| `fesolver/krylov.py` | Newton-Krylov with smoothed-aggregation multigrid on the CPU |
| `cases/` | Example cases; `cases/predefined/` has the WB1.0, WB2.0 and coupon cases |

## Run it

```bash
pip install -e ../../1_geometry/01_differentiable_geometry
pytest tests/                                                 # GPU tests skip without CUDA
python -m fesolver.nlrun cases/<case>.json --out simulations  # one nonlinear run
```

Every element passes displacement and force patch tests, including the MacNeal-Harder patch
(`tests/test_element_verification.py`).

## Test status

643 tests: 601 pass, 36 skip, 1 is an expected failure and 5 fail (M1 CPU, 0h22m00s). The skipped tests need a GPU, or
lab and ATENA data that is not published. The 5 failures are known:

- 2 follow a mesher change: conforming assemblies must now sit at the flat fold (c = c_flat).
- 2 expect an older node count of the WB2.0 mesh, which the bolt-hole mesh changed.
- 1 looks for stored coupon runs (`calibration/WB2.0-LC3/coupon_jobs`) that are not in the repository.
