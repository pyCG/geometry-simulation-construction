Run P1: 0h06m48s in all, of it 268.91 s the shadows of the profile (in no phase). Rule: GPU only if GPU + copies < CPU by at least 1 % of the run.

| phase | calls | CPU | GPU | copies (MB) | decision | why |
|---|---|---|---|---|---|---|
| strains | 886 | 14.08 s | 213.1 ms | 540.1 ms (3040) | GPU | saves 13.33 s (3.3 % of the run) |
| law | 886 | 75.57 s | 18.24 s | 0.0 ms (0) | GPU | saves 57.34 s (14.1 % of the run) |
| force | 905 | 21.99 s | 355.4 ms | 2.47 s (9218) | GPU | saves 19.16 s (4.7 % of the run) |
| tangent | 401 | 396.27 s | 1.95 s | 0.0 ms (0) | GPU | saves 394.32 s (96.7 % of the run) |
| reduce | 372 | 34.85 s | 94.1 ms | 0.0 ms (0) | GPU | saves 34.75 s (8.5 % of the run) |
| factor | 372 | 1798.52 s | 16.35 s | 0.0 ms (0) | GPU | saves 1782.17 s (437.1 % of the run) |
| solve | 402 | 34.09 s | 979.8 ms | 0.0 ms (0) | GPU | saves 33.11 s (8.1 % of the run) |
| rovings | 844 | 13.49 s | 185.5 ms | 460.0 ms (227) | GPU | saves 12.84 s (3.1 % of the run) |
| norms | 401 | 425.8 ms | 227.9 ms | 143.0 ms (36) | either | they differ by 55.0 ms (< 1 % of the run) |
| newton |  | 70.15 s |  |  | CPU | the Python Newton control (line search, convergence tests, step logic): serial control flow |
| recorder |  | 4.23 s |  |  | CPU | the step recorder of the WB-Workflow: host bookkeeping per step |
| output |  | 5.00 s |  |  | CPU | writing the result files: file output |
| setup |  | 4.36 s |  |  | CPU | mesh, constraints, rovings before the first step |
