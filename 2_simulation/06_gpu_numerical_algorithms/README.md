# 06 GPU numerical algorithms

**Status: Available**: the GPU path of the solver (Python, NVIDIA Warp, CuPy, cuDSS) and a C++/CUDA library.

## CPU and GPU solvers on the same case

WB1.0 module, swept Hex20R mesh, 20 mm, microplane M7: 6,616 elements, 111,339 unknowns, 30 load steps, 401 Newton
iterations. Every run reaches the same converged peak, 28.56 kN, and the same force-deflection curve.

| Run | Hardware | Linear solve | Operator | Precision | Time | Speed-up vs M1 |
|---|---|---|---|---|---|---|
| CPU | Apple M1 Pro | direct (CHOLMOD) | assembled | FP64 | 0h13m50s | 1.0× |
| D1 | NVIDIA H100 | direct (cuDSS) | assembled | FP64 | 0h02m30s | 5.5× |
| D2 | NVIDIA H100 | direct (cuDSS) | assembled | FP32 + FP64 refinement | 0h05m26s | 2.5× |
| K01 | NVIDIA H100 | CG + kept factor | assembled | FP64 | 0h03m37s | 3.8× |
| K03 | NVIDIA H100 | CG + kept factor | **matrix-free** | FP64 | 0h03m41s | 3.8× |
| P3 | NVIDIA H100 | as D1, rovings also on the GPU | assembled | FP64 | 0h01m51s | **7.5×** |
| K05 | NVIDIA H100 | CG + algebraic multigrid | assembled | FP64 | failed in step 1 | — |

What they show: moving the whole Newton loop to the GPU gives 5.5×, and the rovings on the device 7.5×; the matrix-free
operator matches the assembled one; the direct solve beats the iterative ones at this size; algebraic multigrid does not
converge on the tangent with interface elements, which makes a preconditioner robust across interfaces the open problem.

Raw files (the case, every run's `nl_meta.json` and log, the combination table) and the script that rebuilds this table:
[`../../benchmarks/gpu_solver`](../../benchmarks/gpu_solver), `python benchmarks/make_tables.py`.

## GPU path of the solver (`../05_nonlinear_solver/fesolver`)

| Part | Where |
|---|---|
| Newton loop on the device (`FE_DEVICE=gpu`): strains, internal forces, tangent blocks as NVIDIA Warp kernels | `gpu_newton.py`, `warp_kernels.py` |
| Material laws on the device: Cementitious2, microplane M7 | `gpu_c2.py`, `gpu_m7.py` |
| Embedded rovings on the device | `gpu_rovings.py` |
| Direct solves with cuDSS (FP64, FP32 + refinement) | `gpu_linsolve.py` |
| CG, pipelined and s-step CG, GMRES; preconditioners kept factor, smoothed-aggregation AMG, Jacobi, Chebyshev; assembled or matrix-free; FP64 or mixed | `gpu_solvers.py`, `gpu_mf.py` |
| CPU/GPU placement of each phase by measured time | `gpu_place.py` |

## C++/CUDA library (`gpufem/`)

A finite element library built step by step, Python → C++ → CUDA → matrix-free → multigrid:

| Part | Where |
|---|---|
| C++17 core (pybind11, OpenMP): element stiffness, CSR assembly, SpMV, Jacobi-PCG, element colouring | `gpufem/src/cpp/gpufem_core.cpp` |
| CUDA kernels: CSR SpMV (scalar, vector), coloured Hex8 assembly, matrix-free apply (coloured, atomic) | `gpufem/src/gpufem/gpu_kernels.cu` |
| Matrix-free Q1/Q2 hexahedra with sum factorisation | `gpufem/src/gpufem/matrixfree.py` |
| Geometric multigrid, Chebyshev smoother, FP32 levels | `gpufem/src/gpufem/multigrid.py` |
| Pipelined and s-step Krylov | `gpufem/src/gpufem/krylov.py` |
| Multi-GPU: distributed Jacobi-PCG and pipelined CG over the GPUs of one node with NCCL | `gpufem/src/gpufem/multigpu.py` |
| Benchmark scripts (roofline, strong/weak scaling, CPU vs GPU) | `gpufem/benchmarks/`; results in [`../../benchmarks`](../../benchmarks) |

### Multi-GPU scaling (NVIDIA H100, elasticity on a Hex8 box, Jacobi-PCG)

| Scaling | Unknowns | GPUs | Iterations | Solve time | Efficiency |
|---|---|---|---|---|---|
| strong | 12,442,080 | 1 | 905 | 0h00m06.6s | 1.00 |
| strong | 12,442,080 | 2 | 905 | 0h00m03.4s | 0.96 |
| strong | 12,442,080 | 4 | 905 | 0h00m01.7s | 0.96 |
| weak | 2,709,792 per GPU | 1 | 543 | 0h00m00.8s | 1.00 |
| weak | 2,709,792 per GPU | 4 | 987 | 0h00m01.6s | 0.97 |

Weak-scaling efficiency is per iteration: the iteration count grows with the problem, the time per iteration stays nearly flat.
Raw files (every row of the run, the job log and the job script): [`../../benchmarks/multigpu`](../../benchmarks/multigpu).

```bash
cd gpufem
cmake -S . -B build -DPython_EXECUTABLE=$(which python) && cmake --build build -j   # the C++ core, into src/gpufem/ (needs pybind11)
pytest                                            # GPU tests skip without CUDA
```

On macOS, Apple clang has no OpenMP: CMake uses Homebrew's `libomp` when it is installed and builds the core serial otherwise
(`-DGPUFEM_OPENMP=OFF` forces serial). Apple M1 Pro, Python 3.12, pybind11 3.1.0, libomp found: `78 passed`.

**Takes from:** 05 (the solver). **Hands on to:** 07 (fast runs for training data), 14 (cluster runs).
