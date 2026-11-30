# 05 Nonlinear solver

**Status: Available**, the in-house solver (`fesolver`, about 37,000 lines of Python) and its tests.

Nonlinear finite elements for thin-walled folded concrete, with **one CPU path and one GPU path over the same equations**,
chosen by a switch (`FE_DEVICE=cpu|gpu`); the GPU path is described in stage 06.

| Part | Where |
|---|---|
| Newton with line search and bisection; arc-length control | `fesolver/nonlinear.py` (`solve`, `solve_arclength`) |
| Material laws: microplane M7, Cementitious2 (crack band) | `fesolver/microplane.py`, `fesolver/cementitious2.py` |
| Elements: TET10, Hex20R, Hex20W, Hex27 | `fesolver/hex20.py`, `fesolver/hex27.py`, `fesolver/run.py` |
| Rovings embedded as bars in their host elements | `fesolver/hex_embed.py` |
| Interface elements between bolted bodies; supports, ties and bolts as a null-space constraint | `fesolver/run.py`, `fesolver/conforming_mesh.py` |
| CPU path: SciPy sparse, CHOLMOD direct solves, Numba-compiled kernels | `fesolver/fe_struct.py`, `fesolver/fe_kernels.py` |
| Newton–Krylov with smoothed-aggregation AMG (CPU) | `fesolver/krylov.py` |
| Run a case | `python -m fesolver.nlrun cases/<case>.json --out simulations` |

The mesh generator of stage 04 lives in the same package (`fesolver/swept_mesh.py`).

```bash
pip install -e ../../1_geometry/01_differentiable_geometry
pytest tests/          # GPU tests skip without CUDA
```

Tests: 634 in all; 592 pass, 36 are skipped (GPU-only, or reading laboratory and ATENA reference data that is not
published), 1 is an expected failure, and 5 fail. The 5 failures follow recent changes of the mesher (assemblies must now sit
at the flat fold, the bolt-hole mesh changed the node count) and are being updated.

Element verification: displacement and force patch tests, including the MacNeal–Harder patch, for every element
(`outputs/element_verification/verify_elements.py`, run by `tests/test_element_verification.py`).

**Takes from:** 04 (mesh), 03 (material parameters). **Hands on to:** 06 (GPU path), 07 (training data), 10 (curves to compare).
