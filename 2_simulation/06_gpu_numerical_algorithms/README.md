# 06 GPU numerical algorithms

**Status: Being added.** The runs below are measured; the code is moving into this folder.

The nonlinear solver of stage 05 has a GPU path beside the CPU one (same equations, chosen by a switch):

- linear solves: direct (cuDSS), conjugate gradients and their pipelined and s-step variants, GMRES;
- preconditioners: a kept factor of an earlier tangent, smoothed-aggregation algebraic multigrid, Jacobi, Chebyshev;
- operators: assembled sparse matrix or **matrix-free** (K·v element by element, no stored matrix);
- precision: FP64 or mixed FP32/FP64;
- material laws (M7, Cementitious2) and embedded rovings evaluated on the device.

A separate C++/CUDA library holds the kernels on structured meshes: matrix-free Q1/Q2 operators with sum factorisation,
geometric multigrid with Chebyshev smoothing, pipelined CG, FP32 multigrid.

## Measured so far (NVIDIA H100)

WB1.0 module, swept Hex20R mesh, 20 mm, microplane M7: 6,616 elements, 111,339 unknowns, 30 load steps, 401 Newton
iterations, converged peak 28.56 kN.

| Run | Linear solve | Operator | Precision | Time | Peak [kN] |
|---|---|---|---|---|---|
| D1 | direct (cuDSS) | assembled | FP64 | 0h02m30s | 28.56 |
| D2 | direct (cuDSS) | assembled | mixed | 0h05m26s | 28.56 |
| K01 | CG + kept factor | assembled | FP64 | 0h03m37s | 28.56 |
| K03 | CG + kept factor | matrix-free | FP64 | 0h03m41s | 28.56 |
| K05 | CG + algebraic multigrid | assembled | FP64 | failed in step 1 (no convergence in 1000 iterations) | — |

What they show: the matrix-free operator matches the assembled one in time and result; the direct solve is fastest on this
size; algebraic multigrid does not converge on the tangent with interface elements, which makes a preconditioner robust
across interfaces the open problem. The M1 CPU time of the same case and the remaining variants (pipelined and s-step
Krylov, Chebyshev, mixed precision) are next.
