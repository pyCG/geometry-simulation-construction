| id | combination | status | solve time | x vs D1 | Newton its | linear its (max) / builds | max dF/F vs D1 | peak [kN] |
|---|---|---|---|---|---|---|---|---|
| D1 | direct, assembled, fp64 | ok | 0h02m30s | 1.00x | 401 |  | 0 % | 28.56 |
| D2 | direct, assembled, mixed | ok | 0h05m26s | 0.46x | 401 | 1956 (14) / 372 | 0.00013 % | 28.56 |
| D3 | direct, mf, fp64 | not applicable: a direct solve factorises the assembled matrix; there is no matrix-free factorisation |  | | | | | |
| D4 | direct, mf, mixed | not applicable: a direct solve factorises the assembled matrix; there is no matrix-free factorisation |  | | | | | |
| K01 | pcg + factor, assembled, fp64 | ok | 0h03m37s | 0.69x | 401 | 14139 (81) / 98 | 6.1e-06 % | 28.56 |
| K02 | pcg + factor, assembled, mixed | not run |  | | | | | |
| K03 | pcg + factor, mf, fp64 | ok | 0h03m41s | 0.68x | 401 | 14128 (81) / 98 | 6.1e-06 % | 28.56 |
| K04 | pcg + factor, mf, mixed | not run |  | | | | | |
| K05 | pcg + amg, assembled, fp64 | failed in step 1: fesolver.gpu_solvers.LinearSolveFailed: pcg/amg/assembled/fp64: maxiter after 1000 iterations (tangent 1, solve 2, rtol 1e-08) | 0h00m30s | | | | | |
| K06 | pcg + amg, assembled, mixed | not run |  | | | | | |
| K07 | pcg + amg, mf, fp64 | not run |  | | | | | |
| K08 | pcg + amg, mf, mixed | not run |  | | | | | |
| K09 | pcg + jacobi, assembled, fp64 | not run |  | | | | | |
| K10 | pcg + jacobi, assembled, mixed | not run |  | | | | | |
| K11 | pcg + jacobi, mf, fp64 | not run |  | | | | | |
| K12 | pcg + jacobi, mf, mixed | not run |  | | | | | |
| K13 | pcg + chebyshev, assembled, fp64 | not run |  | | | | | |
| K14 | pcg + chebyshev, assembled, mixed | not run |  | | | | | |
| K15 | pcg + chebyshev, mf, fp64 | not run |  | | | | | |
| K16 | pcg + chebyshev, mf, mixed | not run |  | | | | | |
| K17 | pipelined + factor, assembled, fp64 | not run |  | | | | | |
| K18 | pipelined + factor, assembled, mixed | not run |  | | | | | |
| K19 | pipelined + factor, mf, fp64 | not run |  | | | | | |
| K20 | pipelined + factor, mf, mixed | not run |  | | | | | |
| K21 | pipelined + amg, assembled, fp64 | not run |  | | | | | |
| K22 | pipelined + amg, assembled, mixed | not run |  | | | | | |
| K23 | pipelined + amg, mf, fp64 | not run |  | | | | | |
| K24 | pipelined + amg, mf, mixed | not run |  | | | | | |
| K25 | pipelined + jacobi, assembled, fp64 | not run |  | | | | | |
| K26 | pipelined + jacobi, assembled, mixed | not run |  | | | | | |
| K27 | pipelined + jacobi, mf, fp64 | not run |  | | | | | |
| K28 | pipelined + jacobi, mf, mixed | not run |  | | | | | |
| K29 | pipelined + chebyshev, assembled, fp64 | not run |  | | | | | |
| K30 | pipelined + chebyshev, assembled, mixed | not run |  | | | | | |
| K31 | pipelined + chebyshev, mf, fp64 | not run |  | | | | | |
| K32 | pipelined + chebyshev, mf, mixed | not run |  | | | | | |
| K33 | sstep + factor, assembled, fp64 | not run |  | | | | | |
| K34 | sstep + factor, assembled, mixed | not run |  | | | | | |
| K35 | sstep + factor, mf, fp64 | not run |  | | | | | |
| K36 | sstep + factor, mf, mixed | not run |  | | | | | |
| K37 | sstep + amg, assembled, fp64 | not run |  | | | | | |
| K38 | sstep + amg, assembled, mixed | not run |  | | | | | |
| K39 | sstep + amg, mf, fp64 | not run |  | | | | | |
| K40 | sstep + amg, mf, mixed | not run |  | | | | | |
| K41 | sstep + jacobi, assembled, fp64 | not run |  | | | | | |
| K42 | sstep + jacobi, assembled, mixed | not run |  | | | | | |
| K43 | sstep + jacobi, mf, fp64 | not run |  | | | | | |
| K44 | sstep + jacobi, mf, mixed | not run |  | | | | | |
| K45 | sstep + chebyshev, assembled, fp64 | not run |  | | | | | |
| K46 | sstep + chebyshev, assembled, mixed | not run |  | | | | | |
| K47 | sstep + chebyshev, mf, fp64 | not run |  | | | | | |
| K48 | sstep + chebyshev, mf, mixed | not run |  | | | | | |
| K49 | gmres + factor, assembled, fp64 | not run |  | | | | | |
| K50 | gmres + factor, assembled, mixed | not run |  | | | | | |
| K51 | gmres + factor, mf, fp64 | not run |  | | | | | |
| K52 | gmres + factor, mf, mixed | not run |  | | | | | |
| K53 | gmres + amg, assembled, fp64 | not run |  | | | | | |
| K54 | gmres + amg, assembled, mixed | not run |  | | | | | |
| K55 | gmres + amg, mf, fp64 | not run |  | | | | | |
| K56 | gmres + amg, mf, mixed | not run |  | | | | | |
| K57 | gmres + jacobi, assembled, fp64 | not run |  | | | | | |
| K58 | gmres + jacobi, assembled, mixed | not run |  | | | | | |
| K59 | gmres + jacobi, mf, fp64 | not run |  | | | | | |
| K60 | gmres + jacobi, mf, mixed | not run |  | | | | | |
| K61 | gmres + chebyshev, assembled, fp64 | not run |  | | | | | |
| K62 | gmres + chebyshev, assembled, mixed | not run |  | | | | | |
| K63 | gmres + chebyshev, mf, fp64 | not run |  | | | | | |
| K64 | gmres + chebyshev, mf, mixed | not run |  | | | | | |
| S1 | dd, assembled, fp64 | not run |  | | | | | |
| S2 | dd, assembled, mixed | not run |  | | | | | |
| S3 | dd, mf, fp64 | not run |  | | | | | |
| S4 | dd, mf, mixed | not run |  | | | | | |

Ranking per regime (Newton iterations of the steps of the reference regime; fewer = the linear solve did not slow Newton):
- pre (steps 1-13): D1 244, K01 244, K03 244, D2 244
- cracked (steps 14-30): D1 157, K01 157, K03 157, D2 157
- post (steps 31-30): D1 0, K01 0, K03 0, D2 0
