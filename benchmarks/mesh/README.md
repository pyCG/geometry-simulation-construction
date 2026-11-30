# Mesh benchmarks

The meshes of stage 04 (swept Hex20R, Hex20 3x3x3, Hex20W with wedge tips, Hex27, and TET10 cut from the same columns) measured
for element quality, discretisation accuracy, robustness of the elements, impact on the downstream solver and time from geometry
to solution. Every number below is printed by `make_mesh_tables.py` from the files of this folder; nothing is typed by hand.

```bash
python benchmarks/mesh/make_mesh_tables.py
```

Model: the WB1.0 module (test FOLD-S-24 geometry), two element layers through the 15 mm plates, refinement in plan with the element
size l_e. The linear and the nonlinear element studies use the module quarter (symmetry planes x = 0 and y = 0, deflection
w = 1 mm on the web top and the ridge); the quality of the wedge tips is shown on the full module. Machine: Apple M1 Pro, CPU.

| File | What | Written by |
|---|---|---|
| `element_study/linear.json` | 5 elements x 5 sizes: unknowns, nnz, stiffness k, energy, quality, phase times | `element_study/run_study.py --parts linear` |
| `element_study/solvers.json` | 7 linear solvers on the reduced system at l_e 20 | `run_study.py --parts solvers` |
| `element_study/solver_bench.json` | repeated solver timing, memory, flops, thread scaling, refactorisation | `element_study/solver_bench.py` |
| `element_study/nonlinear.json` | nonlinear quarter, Cementitious2 and M7, 4 elements | `run_study.py --parts nonlinear` |
| `element_study/report.md` | the study report (adds Newton iterations and s / iteration read from the run files, which stay out of this repo) | `element_study/report.py` |
| `element_verification/element_verification.{json,md}` | single elements, patches, cantilever, gates | `../../2_simulation/05_nonlinear_solver/outputs/element_verification/verify_elements.py` |
| `quality_wb10_module.csv` | scaled Jacobian of the full-module meshes, Hex20R and Hex20W, l_e 40 to 10 | `extract_quality.py` from the quality records of `fesolver.mesh_study` |

The scripts of `element_study/` are kept as written for the solver tree they ran in (they expect the solver's `outputs/` and
`simulations/` folders); `make_mesh_tables.py` and `extract_quality.py` run here. The full-module quality records (computed
21–22 Nov 2026) were recomputed with the solver copy of this repository for Hex20R and Hex20W at l_e 40 and 20: same element counts,
same minimum and mean scaled Jacobian, same counts below 0.1 / 0.2 / 0.3 / 0.5.

## 1 Mesh quality: scaled Jacobian per element and size

Scaled Jacobian of an element = the smallest value over its corners (Knupp 2001; 1 for a cube, not positive for an inverted
element; `fesolver/mesh_quality.py`). Module quarter, min / mean over the elements (`linear.json`):

| element | l_e 40 | l_e 30 | l_e 20 | l_e 15 | l_e 10 |
|---|---|---|---|---|---|
| TET10 | 0.002 / 0.121 | 0.003 / 0.155 | 0.007 / 0.221 | 0.014 / 0.290 | 0.016 / 0.368 |
| Hex20R | 0.072 / 0.792 | 0.097 / 0.794 | 0.115 / 0.809 | 0.112 / 0.812 | 0.078 / 0.815 |
| Hex20 | 0.072 / 0.792 | 0.097 / 0.794 | 0.115 / 0.809 | 0.112 / 0.812 | 0.078 / 0.815 |
| Hex20W | 0.418 / 0.809 | 0.441 / 0.805 | 0.441 / 0.819 | 0.441 / 0.827 | 0.441 / 0.834 |
| Hex27 | 0.072 / 0.792 | 0.097 / 0.794 | 0.115 / 0.809 | 0.112 / 0.812 | 0.078 / 0.815 |

Hex20R, Hex20 and Hex27 share their corner nodes, so their quality is the same. TET10: the tetrahedron scaled Jacobian
(normalised to 1 for the regular tetrahedron; the right-angled reference tetrahedron scores 0.707); share of tetrahedra below 0.2:
85.8 % at l_e 40, 69.2 % at 30, 47.3 % at 20, 32.2 % at 15, 19.4 % at 10.

## 2 Mesh quality: the wedge tips (Hex20R → Hex20W), full WB1.0 module

The sharp triangle tips of the facets, meshed as collapsed hexahedra in Hex20R, become wedges in Hex20W (`quality_wb10_module.csv`):

| l_e [mm] | Hex20R elements | Hex20R SJ min | Hex20R share < 0.2 | Hex20W elements | Hex20W SJ min | Hex20W share < 0.2 |
|---|---|---|---|---|---|---|
| 40 | 2060 | 0.072 | 7.0 % | 2504 | 0.418 | 0.0 % |
| 30 | 3344 | 0.097 | 4.3 % | 3968 | 0.441 | 0.0 % |
| 20 | 6616 | 0.115 | 2.9 % | 7680 | 0.441 | 0.0 % |
| 15 | 11968 | 0.112 | 1.6 % | 13256 | 0.441 | 0.0 % |
| 10 | 25044 | 0.079 | 1.3 % | 27512 | 0.441 | 0.0 % |

## 3 Element verification: patch test, hourglass modes, locking (27 Nov 2026)

`element_verification.md` holds every test; the summary:

| element | spurious modes, one element | spurious modes, patches (max) | patch test error, straight patches (max) | cantilever w / w_ref, nu 0.2 | nu 0.49 |
|---|---|---|---|---|---|
| TET10 | 0 | 0 | 1.3e-13 | 0.9979 | 0.9640 |
| Hex20R | 6 | 9 | 3.9e-14 | 0.9994 | 0.9864 |
| Hex20 | 0 | 0 | 1.2e-13 | 0.9986 | 0.9782 |
| Hex20W | 1 | 0 | 2.6e-13 | 0.9430 | 0.9350 |
| Hex27 | 0 | 0 | 9.9e-14 | 0.9992 | 0.9818 |
| Hex27W | 0 | 0 | 5.4e-13 | 0.9994 | 0.9915 |

Spurious modes: zero eigenvalues of K (|λ| < 1e-8 λ_max) beyond the six rigid-body modes. The one-element value is the largest
over the reference, distorted and curved element (Hex20W: 1 on the reference element, 0 distorted and curved). Patch error = the
largest of the displacement and force patch tests (u and σ, relative) over the patches with straight edges and no zero mode.
Cantilever: L = 500, b = 100, t = 15 mm, mesh 20 x 4 x 2, tip shear, against Hex27 40 x 8 x 4; nu = 0.49 measures locking.

Gates that fail (stated as they are): Hex20R in one-element-thick rows (`row2`, `row`, `row8`) has 3, 5 and 9 communicable
spurious modes, so its stiffness is singular there. The module meshes use two layers through the thickness; the four smallest
eigenvalues of the reduced stiffness of the quarter at l_e 40 are of the same size for all five elements, Hex20R 1.1e-08 to
1.8e-07 of the largest against Hex27 1.3e-08 to 2.0e-07 (`report.md`).

## 4 Discretisation accuracy: linear convergence and GCI

Stiffness k = 4 F / w of the linear elastic quarter at l_e 40, 30, 20, 15, 10; observed order, Richardson value and fine-grid GCI
from the three finest levels (Celik et al. 2008). Reference k = 24.9917 kN/mm, the mean of the Richardson values of Hex20 and Hex27:

| element | unknowns l_e 40 → 10 | error l_e 40 | error l_e 10 | observed order | Richardson k [kN/mm] | GCI fine |
|---|---|---|---|---|---|---|
| TET10 | 16314 → 188496 | 6.98 % | 1.01 % | 2.41 | 25.1331 | 0.55 % |
| Hex20R | 9318 → 105273 | 2.07 % | 0.21 % | 0.82 | 24.8191 | 1.12 % |
| Hex20 | 9318 → 105273 | 5.24 % | 0.83 % | 1.87 | 25.0616 | 0.69 % |
| Hex20W | 10980 → 116100 | 1.74 % | 0.13 % | 0.50 | 24.6626 | 1.81 % |
| Hex27 | 16506 → 189168 | 3.92 % | 0.18 % | 1.92 | 24.9219 | 0.58 % |

The refinement is in plan with two layers at every size, so the limit is that of two layers. Hex20R and Hex20W converge with an
observed order below 1: their levels are not in the asymptotic range.

## 5 Downstream solver impact

Reduced system of the quarter at l_e 20 mm (`solvers.json`; one timed solve each, true relative residual 1e-8 for PCG):

| element | retained unknowns | nnz(K_r) | nnz(L) | CHOLMOD supernodal METIS | PCG + SA-AMG | PCG + Jacobi |
|---|---|---|---|---|---|---|
| TET10 | 50282 | 3622771 | 14997017 | 0.83 s | 155 it, 5.59 s | 9798 it, 22.36 s |
| Hex20R | 28025 | 3692460 | 9785123 | 0.28 s | 206 it, 6.50 s | 10534 it, 23.12 s |
| Hex20 | 28025 | 3692176 | 9759411 | 0.28 s | 182 it, 5.85 s | 10304 it, 22.78 s |
| Hex20W | 31772 | 4236301 | 11416383 | 0.31 s | 288 it, 10.07 s | 11134 it, 27.91 s |
| Hex27 | 50602 | 7845013 | 16948866 | 0.47 s | 207 it, 14.28 s | 9308 it, 42.56 s |

Repeated timing (`solver_bench.json`; warm-up discarded, median and min–max of the repeats):

| element | CHOLMOD supernodal METIS factor | solve | flops of the factorisation |
|---|---|---|---|
| TET10 | 0.877 s (0.818–0.937, n 8) | 15.8 ms | 7.7e+09 |
| Hex20R | 0.265 s (0.241–0.271, n 9) | 9.6 ms | 4.55e+09 |
| Hex20 | 0.251 s (0.246–0.281, n 9) | 9.5 ms | 4.54e+09 |
| Hex20W | 0.304 s (0.298–0.322, n 9) | 11.0 ms | 5.56e+09 |
| Hex27 | 0.474 s (0.436–0.573, n 9) | 16.9 ms | 8.95e+09 |

Nonlinear runs of the quarter, one after the other on the same machine (`nonlinear.json`; Newton iterations and time per iteration
of the same runs: `element_study/report.md`):

| element | law | l_e [mm] | unknowns | steps in equilibrium | F_max [kN] | run time |
|---|---|---|---|---|---|---|
| TET10 | c2 | 40 | 14580 | 7 / 19 | 17.83 | 0h12m57s |
| Hex20R | c2 | 40 | 8352 | 10 / 20 | 20.70 | 0h02m52s |
| Hex20W | c2 | 40 | 9492 | 11 / 22 | 23.81 | 0h04m10s |
| Hex27 | c2 | 40 | 14772 | 10 / 19 | 20.71 | 0h07m07s |
| TET10 | c2 | 30 | 23685 | 9 / 19 | 21.63 | 0h03m56s |
| Hex20R | c2 | 30 | 13461 | 12 / 21 | 22.85 | 0h04m01s |
| Hex20W | c2 | 30 | 15138 | 9 / 20 | 20.25 | 0h07m37s |
| Hex27 | c2 | 30 | 23916 | 7 / 20 | 18.91 | 0h08m43s |
| Hex20R | c2 | 20 | 27549 | 10 / 19 | 21.94 | 0h04m28s |
| TET10 | m7 | 30 | 23685 | 14 / 22 | 27.63 | 0h04m50s |
| Hex20R | m7 | 30 | 13461 | 17 / 26 | 29.76 | 0h04m50s |
| Hex20W | m7 | 30 | 15138 | 18 / 26 | 29.88 | 0h05m08s |
| Hex27 | m7 | 30 | 23916 | 16 / 23 | 30.01 | 0h06m10s |
| Hex20R | m7 | 20 | 27549 | 17 / 24 | 30.38 | 0h03m56s |

c2 = Cementitious2, m7 = microplane M7. Run time includes the set-up (`nonlinear.json`, `seconds`).

## 6 End to end: geometry → mesh → solution

Linear quarter at l_e 20 mm, one process (`linear.json`, `times`):

| element | unknowns | geometry | mesh | assembly | constraints | factor | solve | total |
|---|---|---|---|---|---|---|---|---|
| TET10 | 51459 | 0.090 s | 0.676 s | 1.568 s | 0.036 s | 0.817 s | 0.015 s | 3.20 s |
| Hex20R | 28977 | 0.111 s | 0.265 s | 0.547 s | 0.029 s | 0.237 s | 0.010 s | 1.20 s |
| Hex20 | 28977 | 0.084 s | 0.295 s | 0.801 s | 0.030 s | 0.235 s | 0.010 s | 1.45 s |
| Hex20W | 32811 | 0.085 s | 0.363 s | 0.677 s | 0.034 s | 0.278 s | 0.011 s | 1.45 s |
| Hex27 | 51798 | 0.088 s | 0.386 s | 1.479 s | 0.040 s | 0.462 s | 0.017 s | 2.47 s |

The nonlinear end-to-end run of the module on the CPU and on the H100: [`../gpu_solver`](../gpu_solver) and
[`../README.md`](../README.md).

## Not covered yet

- **Geometry conversion** (STEP/B-Rep import → mesh): no benchmark file. The meshes here come from the closed-form geometry.
- **Robustness of the mesher** over the design space: no sweep file. Known limits (stage 04): the swept mesher needs vertical
  walls, so curved modules (c far from c_flat, tilted end walls) do not mesh, and overlapping bodies are refused.
