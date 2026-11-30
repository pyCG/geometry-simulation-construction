# Element, mesh, solver and run-time study, WB1.0 module quarter (M1 CPU)

## Linear elastic convergence (WB1.0 module quarter, w = 1 mm on the web top and ridge, quarter x 4)

![](fig_linear_convergence.png)

Reference $k_\infty$ = 24.9917 kN/mm: the mean of the Richardson values of Hex20 (3x3x3) and Hex27 (the fully integrated elements). Two layers through the thickness at every size: the refinement is in plan, the limit is that of two layers.

| element | l_e [mm] | unknowns | k [kN/mm] | error | mesh | assembly | factor | solve |
|---|---|---|---|---|---|---|---|---|
| TET10 | 40 | 16314 | 26.7365 | 6.98 % | 0.27 s | 0.49 s | 0.22 s | 0.004 s |
| TET10 | 30 | 26259 | 26.1994 | 4.83 % | 0.36 s | 0.81 s | 0.38 s | 0.007 s |
| TET10 | 20 | 51459 | 25.7214 | 2.92 % | 0.68 s | 1.57 s | 0.82 s | 0.015 s |
| TET10 | 15 | 92670 | 25.4268 | 1.74 % | 1.18 s | 2.82 s | 1.64 s | 0.029 s |
| TET10 | 10 | 188496 | 25.2435 | 1.01 % | 2.31 s | 6.12 s | 3.70 s | 0.067 s |
| Hex20R | 40 | 9318 | 25.5102 | 2.07 % | 0.13 s | 0.16 s | 0.06 s | 0.002 s |
| Hex20R | 30 | 14889 | 25.3716 | 1.52 % | 0.17 s | 0.31 s | 0.11 s | 0.005 s |
| Hex20R | 20 | 28977 | 25.2143 | 0.89 % | 0.27 s | 0.55 s | 0.24 s | 0.010 s |
| Hex20R | 15 | 51963 | 25.1314 | 0.56 % | 0.38 s | 0.99 s | 0.52 s | 0.020 s |
| Hex20R | 10 | 105273 | 25.0431 | 0.21 % | 0.80 s | 2.40 s | 1.24 s | 0.046 s |
| Hex20 | 40 | 9318 | 26.3024 | 5.24 % | 0.13 s | 0.23 s | 0.06 s | 0.002 s |
| Hex20 | 30 | 14889 | 25.8914 | 3.60 % | 0.16 s | 0.39 s | 0.12 s | 0.004 s |
| Hex20 | 20 | 28977 | 25.5675 | 2.30 % | 0.29 s | 0.80 s | 0.24 s | 0.010 s |
| Hex20 | 15 | 51963 | 25.3573 | 1.46 % | 0.41 s | 1.35 s | 0.50 s | 0.020 s |
| Hex20 | 10 | 105273 | 25.2003 | 0.83 % | 0.81 s | 3.01 s | 1.17 s | 0.045 s |
| Hex20W | 40 | 10980 | 25.4267 | 1.74 % | 0.22 s | 0.20 s | 0.07 s | 0.003 s |
| Hex20W | 30 | 17175 | 25.2881 | 1.19 % | 0.26 s | 0.30 s | 0.13 s | 0.005 s |
| Hex20W | 20 | 32811 | 25.1760 | 0.74 % | 0.36 s | 0.68 s | 0.28 s | 0.011 s |
| Hex20W | 15 | 56160 | 25.1067 | 0.46 % | 0.55 s | 1.11 s | 0.63 s | 0.022 s |
| Hex20W | 10 | 116100 | 25.0246 | 0.13 % | 0.91 s | 2.54 s | 1.45 s | 0.054 s |
| Hex27 | 40 | 16506 | 25.9708 | 3.92 % | 0.17 s | 0.44 s | 0.12 s | 0.004 s |
| Hex27 | 30 | 26490 | 25.6228 | 2.52 % | 0.24 s | 0.69 s | 0.19 s | 0.007 s |
| Hex27 | 20 | 51798 | 25.3594 | 1.47 % | 0.39 s | 1.48 s | 0.46 s | 0.017 s |
| Hex27 | 15 | 93126 | 25.1738 | 0.73 % | 0.67 s | 2.99 s | 0.91 s | 0.033 s |
| Hex27 | 10 | 189168 | 25.0376 | 0.18 % | 1.26 s | 6.35 s | 2.12 s | 0.076 s |

| element | observed order (3 finest) | Richardson k [kN/mm] | GCI fine | quality: scaled Jacobian min / mean (l_e 20) | smallest eigenvalues / largest (l_e 40) |
|---|---|---|---|---|---|
| TET10 | 2.41 | 25.1331 | 0.55 % | 0.007 / 0.221 (tets) | 1.3e-08, 6.3e-08, 1.4e-07, 1.8e-07 |
| Hex20R | 0.82 | 24.8191 | 1.12 % | 0.115 / 0.809 | 1.1e-08, 5.0e-08, 1.2e-07, 1.8e-07 |
| Hex20 | 1.87 | 25.0616 | 0.69 % | 0.115 / 0.809 | 1.2e-08, 5.3e-08, 1.4e-07, 1.8e-07 |
| Hex20W | 0.50 | 24.6626 | 1.81 % | 0.441 / 0.819 | 9.9e-09, 4.8e-08, 1.1e-07, 1.7e-07 |
| Hex27 | 1.92 | 24.9219 | 0.58 % | 0.115 / 0.809 | 1.3e-08, 5.5e-08, 1.4e-07, 2.0e-07 |

## Linear solvers (reduced system of the module quarter, l_e 20 mm, M1 CPU)

| solver | TET10 (50282) | Hex20R (28025) | Hex20 (28025) | Hex20W (31772) | Hex27 (50602) |
|---|---|---|---|---|---|
| CHOLMOD supernodal metis | 0.83 s, 2e-14 | 0.28 s, 1e-14 | 0.28 s, 1e-14 | 0.31 s, 2e-14 | 0.47 s, 2e-14 |
| CHOLMOD supernodal amd | 0.31 s, 2e-14 | 0.18 s, 8e-15 | 0.19 s, 1e-14 | 0.24 s, 2e-14 | 0.38 s, 2e-14 |
| CHOLMOD simplicial metis | 2.90 s, 3e-14 | 1.47 s, 2e-14 | 1.46 s, 2e-14 | 1.81 s, 3e-14 | 2.85 s, 3e-14 |
| CHOLMOD simplicial amd | 3.85 s, 4e-14 | 1.41 s, 2e-14 | 1.91 s, 2e-14 | 2.21 s, 3e-14 | 3.73 s, 3e-14 |
| SuperLU (scipy) | 4.27 s, 2e-14 | 2.44 s, 8e-15 | 2.35 s, 8e-15 | 2.60 s, 1e-14 | 6.73 s, 1e-14 |
| PCG + SA-AMG (rigid-body modes) | 5.59 s, 1e-08, 155 it | 6.50 s, 1e-08, 206 it | 5.85 s, 1e-08, 182 it | 10.07 s, 1e-08, 288 it | 14.28 s, 1e-08, 207 it |
| PCG + Jacobi | 22.36 s, 1e-08, 9798 it | 23.12 s, 1e-08, 10534 it | 22.78 s, 1e-08, 10304 it | 27.91 s, 1e-08, 11134 it | 42.56 s, 1e-08, 9308 it |

## Nonlinear mesh study (module quarter, hinged plates, push-only beam, R6 solver)

![](fig_nonlinear_mesh.png)

| run | unknowns | steps in equilibrium | F_max [kN] | at w [mm] | Newton iterations | s / iteration | set-up | run |
|---|---|---|---|---|---|---|---|---|
| elstudy_wb10_mq_Hex20R_Cem2_le20 | 27549 | 10 / 19 | 21.94 | 5.0 | 809 | 0.27 | 0h00m50s | 0h04m28s |
| elstudy_wb10_mq_Hex20R_Cem2_le30 | 13461 | 12 / 21 | 22.85 | 6.0 | 823 | 0.29 | 0h00m02s | 0h04m01s |
| elstudy_wb10_mq_Hex20R_Cem2_le40 | 8352 | 10 / 20 | 20.70 | 5.0 | 888 | 0.19 | 0h00m01s | 0h02m52s |
| elstudy_wb10_mq_Hex20R_M7_le20 | 27549 | 17 / 24 | 30.38 | 9.0 | 878 | 0.26 | 0h00m03s | 0h03m56s |
| elstudy_wb10_mq_Hex20R_M7_le30 | 13461 | 17 / 26 | 29.76 | 9.0 | 1072 | 0.27 | 0h00m02s | 0h04m50s |
| elstudy_wb10_mq_Hex20W_Cem2_le30 | 15138 | 9 / 20 | 20.25 | 4.5 | 1011 | 0.32 | 0h02m07s | 0h07m37s |
| elstudy_wb10_mq_Hex20W_Cem2_le40 | 9492 | 11 / 22 | 23.81 | 7.0 | 1155 | 0.21 | 0h00m02s | 0h04m10s |
| elstudy_wb10_mq_Hex20W_M7_le30 | 15138 | 18 / 26 | 29.88 | 9.0 | 1003 | 0.30 | 0h00m05s | 0h05m08s |
| elstudy_wb10_mq_Hex27_Cem2_le30 | 23916 | 7 / 20 | 18.91 | 4.0 | 1330 | 0.39 | 0h00m03s | 0h08m43s |
| elstudy_wb10_mq_Hex27_Cem2_le40 | 14772 | 10 / 19 | 20.71 | 5.0 | 912 | 0.46 | 0h00m02s | 0h07m07s |
| elstudy_wb10_mq_Hex27_M7_le30 | 23916 | 16 / 23 | 30.01 | 9.0 | 961 | 0.38 | 0h00m03s | 0h06m10s |
| elstudy_wb10_mq_TET10_Cem2_le30 | 23685 | 9 / 19 | 21.63 | 5.0 | 918 | 0.25 | 0h00m03s | 0h03m56s |
| elstudy_wb10_mq_TET10_Cem2_le40 | 14580 | 7 / 19 | 17.83 | 3.5 | 1293 | 0.60 | 0h00m02s | 0h12m57s |
| elstudy_wb10_mq_TET10_M7_le30 | 23685 | 14 / 22 | 27.63 | 8.0 | 1052 | 0.26 | 0h00m14s | 0h04m50s |

## Nonlinear strategies (convergence study, WB1.0 module, M7, Hex20R l_e 20, 25 Nov 2026)

| run | options | tol | steps in equilibrium | F_max [kN] | iterations | time |
|---|---|---|---|---|---|---|
| R0_base | None | 0.05 | 18 / 26 | 28.56 | 353 | 0h08m47s |
| R1_norupture | None | 0.05 | 19 / 26 | 29.57 | 351 | 0h08m00s |
| R2_bisect4 | {'bisections': 4} | 0.05 | 20 / 26 | 28.57 | 907 | 0h20m01s |
| R3_tol1 | None | 0.01 | 4 / 26 | 26.45 | 670 | 0h15m01s |
| R4_anderson | {'accel': 'anderson'} | 0.05 | 17 / 26 | 28.45 | 330 | 0h08m16s |
| R5_implex_bisect4 | {'history': 'implex', 'bisections': 4} | 0.05 | 17 / 26 | 27.52 | 417 | 0h09m41s |
| R6_onegen_bisect4 | {'rupture_generations': 'one', 'bisections': 4} | 0.05 | 21 / 26 | 29.58 | 892 | 0h19m37s |

## Element verification

The patch tests, zero-energy modes, Jacobians and the cantilever of every element: outputs/element_verification/element_verification.md (verify_elements.py, 2026-11-27).
