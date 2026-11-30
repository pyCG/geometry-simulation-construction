# 06 GPU numerical algorithms

This stage runs the nonlinear FE solver of stage 05 on an NVIDIA GPU. It also holds `gpufem`, a separate C++/CUDA finite
element library for matrix-free operators, multigrid, Krylov solvers and multi-GPU runs.

## CPU and GPU solvers on the same case

WB1.0 module, swept Hex20R mesh at 20 mm, microplane M7: 6,616 elements, 111,339 unknowns, 30 load steps, 401 Newton
iterations. Every run reaches the same peak of 28.56 kN on the same force-deflection curve.

| Run | Hardware | Linear solve | Precision | Time | Speed-up vs M1 |
|---|---|---|---|---|---|
| CPU | Apple M1 Pro | direct (CHOLMOD) | FP64 | 0h13m50s | 1.0× |
| D1 | NVIDIA H100 | direct (cuDSS) | FP64 | 0h02m30s | 5.5× |
| D2 | NVIDIA H100 | direct (cuDSS) | FP32 + FP64 refinement | 0h05m26s | 2.5× |
| K01 | NVIDIA H100 | CG, preconditioned by the factor of an earlier tangent | FP64 | 0h03m37s | 3.8× |
| K03 | NVIDIA H100 | as K01, with a matrix-free operator | FP64 | 0h03m41s | 3.8× |
| P3 | NVIDIA H100 | as D1, with the rovings also on the GPU | FP64 | 0h01m51s | 7.5× |
| K05 | NVIDIA H100 | CG with algebraic multigrid | FP64 | failed in step 1 | - |

Moving the whole Newton loop to the GPU gives 5.5×, and moving the rovings too gives 7.5×. At this size the direct solve
beats the iterative ones. Algebraic multigrid does not converge on a tangent with interface elements, so a preconditioner
that is robust across interfaces is still an open problem. Raw files: [`benchmarks/gpu_solver`](../../benchmarks/gpu_solver).

## Multi-GPU scaling

`gpufem` on NVIDIA H100s, linear elasticity on a Hex8 box, Jacobi-PCG with NCCL:

| Scaling | Unknowns | GPUs | Iterations | Solve time | Efficiency |
|---|---|---|---|---|---|
| strong | 12,442,080 | 1 | 905 | 0h00m06.6s | 1.00 |
| strong | 12,442,080 | 2 | 905 | 0h00m03.4s | 0.96 |
| strong | 12,442,080 | 4 | 905 | 0h00m01.7s | 0.96 |
| weak | 2,709,792 per GPU | 1 | 543 | 0h00m00.8s | 1.00 |
| weak | 2,709,792 per GPU | 4 | 987 | 0h00m01.6s | 0.97 |

Weak-scaling efficiency is per iteration: the iteration count grows with the problem, the time per iteration stays nearly
flat. Raw files: [`benchmarks/multigpu`](../../benchmarks/multigpu).

## What's in here

| Path | What it does |
|---|---|
| [`../05_nonlinear_solver/fesolver`](../05_nonlinear_solver/fesolver) `gpu_newton.py`, `warp_kernels.py` | Newton loop on the GPU, with NVIDIA Warp kernels |
| `gpu_c2.py`, `gpu_m7.py`, `gpu_rovings.py` | material laws and embedded rovings on the GPU |
| `gpu_linsolve.py`, `gpu_solvers.py`, `gpu_mf.py` | cuDSS direct solves, Krylov solvers, matrix-free operator |
| `gpu_place.py` | runs each phase on the CPU or the GPU, whichever was measured faster |
| [`gpufem/`](gpufem) | the C++/CUDA library, see its [README](gpufem/README.md) |

Set `FE_DEVICE=gpu` to use the GPU path; without it the CPU code runs unchanged.

## Run it

```bash
cd gpufem
cmake -S . -B build -DPython_EXECUTABLE=$(which python) && cmake --build build -j   # C++ core, needs pybind11
pytest                                                                               # GPU tests skip without CUDA
```

On an Apple M1 Pro with Python 3.12, pybind11 3.1.0 and Homebrew's `libomp`: `78 passed`. Without `libomp` the core
builds serial.
