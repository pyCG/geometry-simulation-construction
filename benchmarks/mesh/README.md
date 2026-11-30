# Mesh benchmarks

How the element types of stage 04 compare: element quality, verification tests, mesh convergence, cost in the linear
solver and time from geometry to solution. The types are swept Hex20R, Hex20 (3×3×3 integration), Hex20W with wedge tips,
Hex27, and TET10 cut from the same columns. Every number below is printed by `make_mesh_tables.py` from the files in this
folder.

```bash
python benchmarks/mesh/make_mesh_tables.py
```

The model is the WB1.0 module (geometry of test FOLD-S-24) with two element layers through the 15 mm plates, refined in
plan with the element size l_e. The element studies use the module quarter (symmetry planes x = 0 and y = 0, deflection
w = 1 mm on the web top and the ridge); the wedge-tip quality is shown on the full module. All runs are on an Apple M1 Pro
CPU.

The data are in `element_study/` (linear, solver and nonlinear studies, and `report.md`), `element_verification/` and
`quality_wb10_module.csv`. The scripts in `element_study/` are kept as written for the solver tree they ran in;
`make_mesh_tables.py` and `extract_quality.py` run here.

## Element quality: wedge tips

The sharp triangle tips of the facets are collapsed hexahedra in Hex20R and become wedges in Hex20W. Scaled Jacobian (SJ)
of the full WB1.0 module, 1 for a cube:

| l_e [mm] | Hex20R elements | Hex20R SJ min | Hex20R share < 0.2 | Hex20W elements | Hex20W SJ min | Hex20W share < 0.2 |
|---|---|---|---|---|---|---|
| 40 | 2060 | 0.072 | 7.0 % | 2504 | 0.418 | 0.0 % |
| 30 | 3344 | 0.097 | 4.3 % | 3968 | 0.441 | 0.0 % |
| 20 | 6616 | 0.115 | 2.9 % | 7680 | 0.441 | 0.0 % |
| 15 | 11968 | 0.112 | 1.6 % | 13256 | 0.441 | 0.0 % |
| 10 | 25044 | 0.079 | 1.3 % | 27512 | 0.441 | 0.0 % |

Hex20R, Hex20 and Hex27 share their corner nodes, so their quality is the same. TET10 scores far lower on the quarter: the
share of tetrahedra below 0.2 falls from 85.8 % at l_e 40 to 19.4 % at l_e 10.

## Element verification

| element | spurious modes, one element | spurious modes, patches (max) | patch test error (max) | cantilever w / w_ref, nu 0.2 | nu 0.49 |
|---|---|---|---|---|---|
| TET10 | 0 | 0 | 1.3e-13 | 0.9979 | 0.9640 |
| Hex20R | 6 | 9 | 3.9e-14 | 0.9994 | 0.9864 |
| Hex20 | 0 | 0 | 1.2e-13 | 0.9986 | 0.9782 |
| Hex20W | 1 | 0 | 2.6e-13 | 0.9430 | 0.9350 |
| Hex27 | 0 | 0 | 9.9e-14 | 0.9992 | 0.9818 |
| Hex27W | 0 | 0 | 5.4e-13 | 0.9994 | 0.9915 |

Spurious modes are zero eigenvalues of K beyond the six rigid-body modes. The patch error is the largest relative error of
the displacement and force patch tests on patches with straight edges. The cantilever (500 × 100 × 15 mm, mesh 20 × 4 × 2,
tip shear) is compared with a fine Hex27 mesh; nu = 0.49 measures locking. Details: `element_verification.md`.

One gate fails: Hex20R in rows one element thick has 3, 5 and 9 spurious modes, so its stiffness is singular there. The
module meshes use two layers through the thickness, and there the four smallest eigenvalues of the reduced stiffness at
l_e 40 are of the same size for all five elements.

## Mesh convergence

Stiffness k = 4 F / w of the linear elastic quarter at l_e 40, 30, 20, 15 and 10. Observed order, Richardson value and
fine-grid GCI come from the three finest levels (Celik et al. 2008). The reference k = 24.9917 kN/mm is the mean of the
Richardson values of Hex20 and Hex27.

| element | unknowns l_e 40 to 10 | error l_e 40 | error l_e 10 | observed order | Richardson k [kN/mm] | GCI fine |
|---|---|---|---|---|---|---|
| TET10 | 16314 to 188496 | 6.98 % | 1.01 % | 2.41 | 25.1331 | 0.55 % |
| Hex20R | 9318 to 105273 | 2.07 % | 0.21 % | 0.82 | 24.8191 | 1.12 % |
| Hex20 | 9318 to 105273 | 5.24 % | 0.83 % | 1.87 | 25.0616 | 0.69 % |
| Hex20W | 10980 to 116100 | 1.74 % | 0.13 % | 0.50 | 24.6626 | 1.81 % |
| Hex27 | 16506 to 189168 | 3.92 % | 0.18 % | 1.92 | 24.9219 | 0.58 % |

Every size keeps two layers through the thickness, so the limit is that of two layers. Hex20R and Hex20W converge with an
observed order below 1, so their levels are not yet in the asymptotic range.

## Cost in the solver

Reduced system of the quarter at l_e 20 mm, one timed solve each (PCG to a true relative residual of 1e-8):

| element | retained unknowns | CHOLMOD | PCG + SA-AMG | PCG + Jacobi |
|---|---|---|---|---|
| TET10 | 50282 | 0.83 s | 155 it, 5.59 s | 9798 it, 22.36 s |
| Hex20R | 28025 | 0.28 s | 206 it, 6.50 s | 10534 it, 23.12 s |
| Hex20 | 28025 | 0.28 s | 182 it, 5.85 s | 10304 it, 22.78 s |
| Hex20W | 31772 | 0.31 s | 288 it, 10.07 s | 11134 it, 27.91 s |
| Hex27 | 50602 | 0.47 s | 207 it, 14.28 s | 9308 it, 42.56 s |

The nonlinear runs of the quarter (Cementitious2 and M7, four elements) are in `element_study/nonlinear.json` and
`element_study/report.md`.

## Geometry to solution

Linear quarter at l_e 20 mm, one process:

| element | unknowns | geometry | mesh | assembly | constraints | factor | solve | total |
|---|---|---|---|---|---|---|---|---|
| TET10 | 51459 | 0.090 s | 0.676 s | 1.568 s | 0.036 s | 0.817 s | 0.015 s | 3.20 s |
| Hex20R | 28977 | 0.111 s | 0.265 s | 0.547 s | 0.029 s | 0.237 s | 0.010 s | 1.20 s |
| Hex20 | 28977 | 0.084 s | 0.295 s | 0.801 s | 0.030 s | 0.235 s | 0.010 s | 1.45 s |
| Hex20W | 32811 | 0.085 s | 0.363 s | 0.677 s | 0.034 s | 0.278 s | 0.011 s | 1.45 s |
| Hex27 | 51798 | 0.088 s | 0.386 s | 1.479 s | 0.040 s | 0.462 s | 0.017 s | 2.47 s |

The nonlinear run of the full module on the CPU and on the H100 is in [`../gpu_solver`](../gpu_solver).

Not covered yet: import of STEP/B-Rep geometry (the meshes here come from the closed-form geometry), and a sweep of the
mesher over the design space. The swept mesher needs vertical walls, so curved modules do not mesh, and it refuses
overlapping bodies.
