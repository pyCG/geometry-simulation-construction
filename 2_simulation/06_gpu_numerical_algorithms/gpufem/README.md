# 15_GPU_FEM — `gpufem`

A 3D finite element solver built in stages, from a NumPy reference to a matrix-free,
multigrid-preconditioned CUDA solver. Each milestone adds one concept and must
reproduce the previous milestone's results (same patch tests, same CG iterations) before
it is allowed to be faster.

Goal: a public, benchmarked GPU solver for the GPU numerical-methods roles
(NVIDIA "GPU-Native Numerical Algorithms" and similar) — sparse linear algebra, Krylov,
matrix-free FEM, multigrid, mixed precision, Newton-Krylov.

## Roadmap

| | milestone | adds | done when |
|---|---|---|---|
| ✅ | **M1** Python reference | Hex8 elasticity, vectorized assembly, own Jacobi-PCG, patch tests, baseline benchmark | 16 tests green, `results/m1_baseline.csv` |
| ✅ | **M2** C++ core | assembly + CSR + PCG in C++17 via pybind11, CMake | same iterations as M1 (46/67/91/136/182 for n = 8…32), assembly 4–17× faster — `results/m2_core.csv` |
| ✅ | **M3** CUDA | element kernels, CSR SpMV, PCG on the device; Nsight profiles; roofline. Developed and timed on a B200 (MIT Engaging), one build also for the H100 of CLAIX (`sm_90` + `sm_100`) | Same iterations as M1 (46/67/91/136/182), x to ≤ 3e-11. n = 128 (6.4 M DOFs, 510 M nonzeros): Jacobi-PCG 724 its in 1.41 s on the B200 against 98.4 s for the C++ PCG on 16 cores of the same node; SpMV 3.66 TB/s (own warp-per-row kernel, 57 % of the 6.4 TB/s measured) and 4.19 TB/s (cuSPARSE, 65 %); Hex8 assembly on the GPU 3.5 s vs 6.5 s (C++, 16 cores). Nsight Systems: SpMV = 71 % of GPU time, GPU busy 0.26 of 0.34 ms per iteration (rest = host reads of the dot products). Nsight Compute counters closed on Engaging (`ERR_NVGPUCTRPERM`): roofline from byte/FLOP models — `results/m3_cuda_*.csv`, `m3_cuda_roofline.png` |
| ✅ | **M4** matrix-free | element-by-element operator, sum factorization for Q1 and Q2 | = assembled K x to 1e-15; no global K (4–24× fewer bytes); CPU: Q2 beats CSR SpMV 3–7× (1 thread), Q1 does not (0.6–1.0×) — `results/m4_matrix_free.csv`. GPU (B200, one thread per element, atomic scatter): Q2 n = 96 (21.6 M DOFs) 1.60 ms per apply FP64 = 0.074 ns/DOF against 0.23 ns/DOF for the cuSPARSE Q1 SpMV; about 7 TFLOP/s FP64 by the FLOP model, 23 % of the bandwidth: bound by neither roof (registers spill) — `results/m3_cuda_mf.csv` |
| ✅ | **M5** multigrid | geometric multigrid preconditioner; vs PETSc GAMG / AmgX | CG iterations flat in n: 7/7/7/7 (box) and 8/8/8/9 (distorted) for n = 8/16/32/64, Jacobi 46 → 363 — `results/m5_multigrid.csv`. GPU V-cycle (same hierarchy, Chebyshev(3)): same iterations as the CPU; n = 128 distorted, matrix-free fine level: 12 its in 0.199 s (CPU, 16 cores: 31.4 s) — `results/m3_cuda_mg.csv`. GAMG/AmgX comparison open |
| ◐ | **M6** nonlinear + mixed precision | Newton-Krylov with a plasticity/damage model; FP32 multigrid inside FP64 CG | FP32 multigrid in FP64 CG done (CPU and GPU): same iterations, same solution to 1e-14; on the B200 at n = 128 the FP32 cycle cuts the solve from 0.199 to 0.146 s — `results/g3_mixed_precision.csv`, `m3_cuda_mg.csv`. Newton-Krylov open |
| ✅ | **M3b/H6** pipelined CG | Ghysels–Vanroose pipelined PCG, s-step CG, Chebyshev; NCCL multi-GPU | CPU and GPU: same iterations and solution as PCG, 1 reduction per iteration instead of 3 (as written) — `results/h6_pipelined_cg.csv`. One GPU: no gain (0.218 vs 0.199 s at n = 128 with MG), see `results/method_comparison.md`. Multi-GPU (NCCL, slab partition, `gpufem.multigpu`): Jacobi-PCG at 6.4 M DOFs on 4 B200 0.51 s against 1.53 s on one (efficiency 0.75; pipelined 0.81), on 4 H100 eff 0.92 / 0.98, same iterations on every GPU count — `results/m3_multigpu.csv`, `results/h100/m3_multigpu.csv`. Multigrid across GPUs open |
| ☐ | **M7** publish | CI, docs, write-up, conference abstract | public repo + talk |

The package milestones above are what you build. The learning notebooks below teach each step,
including three extra topics: M3b Krylov, M5b domain decomposition / direct, M8 multi-GPU / frameworks.

## Quickstart

Uses the workspace interpreter (`Parametrization/bin/python`, Python 3.12). From this folder:

```bash
../../Parametrization/bin/python -m pytest -q
PYTHONPATH=src ../../Parametrization/bin/python examples/cantilever.py
PYTHONPATH=src ../../Parametrization/bin/python benchmarks/bench_m1.py
```

The C++ core (M2, M4 kernels) is optional; without it every path falls back to the M1 NumPy code
(`gpufem.core.HAVE_CORE` is False and the C++-only tests skip). Build it with the venv's CMake and
pybind11; on macOS, OpenMP comes from Homebrew's libomp (`brew install libomp`), else the build is serial:

```bash
../../Parametrization/bin/cmake -S . -B build -DPython_EXECUTABLE=$PWD/../../Parametrization/bin/python
../../Parametrization/bin/cmake --build build -j      # -> src/gpufem/_core.cpython-312-darwin.so
```

Benchmarks of M2–M6 (each writes a CSV in `results/`; `--threads 4` is what was used on a busy laptop):

```bash
PYTHONPATH=src ../../Parametrization/bin/python benchmarks/bench_m2.py
PYTHONPATH=src ../../Parametrization/bin/python benchmarks/bench_m4.py --threads 4
PYTHONPATH=src ../../Parametrization/bin/python benchmarks/bench_m5.py --threads 4
PYTHONPATH=src ../../Parametrization/bin/python benchmarks/bench_h6_pipelined.py --threads 4
PYTHONPATH=src ../../Parametrization/bin/python benchmarks/bench_g3_mixed.py --threads 4
```

GPU (NVIDIA GPU + CuPy; on MIT Engaging through the job scripts in `cluster/`, which also hold the environment recipe):

```bash
PYTHONPATH=src python benchmarks/bench_m3_gpu.py --parts pcg mf mg      # CPU C++ core vs GPU -> results/m3_cuda_*.csv
PYTHONPATH=src python benchmarks/bench_methods.py                      # method comparison  -> results/m3_methods.csv
PYTHONPATH=src python benchmarks/bench_multigpu.py --gpus 1 2 4        # NCCL multi-GPU     -> results/m3_multigpu.csv
python benchmarks/roofline_m3.py                                       # roofline figure (byte/FLOP model)
```

Standalone (outside the workspace): `pip install -e ".[dev]"`, then `pytest`.

## Learning guide: the notebook series

The notebooks in [`notebooks/`](notebooks/) are a course, from FEA practice to the level of a GPU
numerical-methods engineer. Every method is presented the same way:

- **Concept**: the intuition, and why the method exists.
- **Mathematical description**: the derivation, its assumptions and where they break.
- **How it works**: the algorithm step by step, with a worked example by hand.
- **Check**: code that verifies the claim. The prediction is written first, and any gap is explained.
- **Trade-offs and a decision guide** against the alternatives in the series.
- **In your workflow**: what the method would change in `../10_Modeling` (the in-house solver), the DOE
  sweeps and the RWTH cluster.

Each section has three levels:
- ★ **foundations**: read first;
- ★★ **practitioner**: the full math and implementation;
- ★★★ **expert / staff**: proofs, finite precision, scale to 10⁹ DOFs. Skip on a first pass.

Hands-on parts:
- **"Your turn" cells** with a solution and an assert self-check.
- **Checkpoint questions** with hidden answers.
- **At the end of each notebook:** a design-review memo, senior-interview questions with model answers,
  state of the art, glossary and references.

| order | notebook | topic | builds on |
|---|---|---|---|
| 1 | [M1_derivation](notebooks/M1_derivation.ipynb) | FEM from the weak form to CG: Hex8, assembly, CSR, Dirichlet, CG, κ ~ n², patch test, locking, roofline | — |
| 2 | [M2_cpp](notebooks/M2_cpp.ipynb) | C++ for numerics: compiler, memory, `%%cpp` + pybind11 cells, CMake, SpMV/PCG/Hex8 in C++, OpenMP, races vs colouring, memory layout | M1 |
| 3 | [M3_cuda](notebooks/M3_cuda.ipynb) | GPU execution model: threads/warps, occupancy, coalescing, reductions, CSR/ELL/SELL-C-σ/BSR SpMV, atomics vs colouring, PCG on the device, Nsight, roofline | M2 |
| 4 | [M3b_krylov_sync_avoiding](notebooks/M3b_krylov_sync_avoiding.ipynb) | Krylov methods: Arnoldi/Lanczos, CG, MINRES, GMRES, BiCGStab, flexible variants, pipelined and s-step CG, Chebyshev | M1, M3 |
| 5 | [M4_matrix_free](notebooks/M4_matrix_free.ipynb) | Matrix-free operators, matrix-free diagonal, Q_p elements, sum factorization, Q2 against locking, libCEED/MFEM/deal.II/Warp | M1, M3 |
| 6 | [M5_multigrid](notebooks/M5_multigrid.ipynb) | Smoothing, coarse-grid correction, V-cycle, Chebyshev smoothers, geometric MG for elasticity, smoothed-aggregation AMG, near-null space, AMG on GPUs | M1, M3b |
| 7 | [M5b_domain_decomposition_direct](notebooks/M5b_domain_decomposition_direct.ipynb) | Sparse Cholesky and fill, orderings, nested dissection, IC/ILU, level scheduling, one- and two-level Schwarz, Schur complement, FETI/BDDC | M1, M5 |
| 8 | [M6_nonlinear_mixed_precision](notebooks/M6_nonlinear_mixed_precision.ipynb) | Newton–Raphson, J2 return mapping and consistent tangent, inexact Newton, JFNK, softening and arc-length, contact; floating point, iterative refinement, mixed-precision preconditioning, tensor cores | M1, M3b, M5 |
| 9 | [M7_verification_publish](notebooks/M7_verification_publish.ipynb) | V&V, manufactured solutions, observed order, Richardson/GCI, benchmarking statistics, CI, packaging, write-up | M1 |
| 10 | [M8_multigpu_frameworks](notebooks/M8_multigpu_frameworks.ipynb) | Distributed SpMV/dot/PCG, halos, α–β model, allreduce, strong/weak scaling, CUDA-aware MPI, NCCL; PETSc, Trilinos, hypre, AmgX, MFEM, libCEED, deal.II, OpenFOAM, Warp, cuSPARSE/cuSOLVER/cuDSS | M3, M5 |

### Where each topic of the target role is taught

| topic (role reading list) | notebook § |
|---|---|
| CUDA basics, profiling (Nsight), roofline | M3 §2–5, §11; roofline also M1 §16, M2 §15, M4 §5 |
| Sparse formats CSR / ELL / SELL-C-σ, SpMV bandwidth bound | M3 §6–7 |
| CG, GMRES, BiCGStab, MINRES, preconditioning | M1 §12, M3b |
| Krylov methods that avoid synchronization (pipelined, s-step) | M3b §6–8 |
| Multigrid and AMG (GAMG, BoomerAMG, AmgX) | M5 (AMG §9, on GPUs §14) |
| Domain decomposition | M5b §8–13 |
| Hybrids of sparse direct and iterative solvers | M5b §2–7 (direct, ILU) and §8–13 (Schwarz with direct local solves, FETI) |
| Matrix-free high-order FEM, sum factorization (libCEED, MFEM) | M4 |
| Mixed precision, iterative refinement, tensor cores / FP64 emulation | M6 §9–14 |
| Newton–Krylov, JFNK, nonlinear mechanics, contact | M6 §2–8 |
| Multi-GPU: CUDA-aware MPI, NCCL, PETSc on several GPUs | M8 §2–13 |
| PETSc, Trilinos, MFEM, libCEED, OpenFOAM, Warp, cuSPARSE, cuSOLVER | M8 §14–16 (+ hands-on in M4 §17, M5 §14) |
| Verification, benchmarking, publishing | M7 |

### Environment
- **Interpreter:** run everything with the workspace interpreter (`Parametrization/bin/python`, Python 3.12). pybind11 and CMake are installed in it for M2.
- **No NVIDIA GPU on the Mac:** the notebook M3 runs real `numba.cuda` kernels on Numba's CUDA simulator, which checks correctness, not speed. The measured GPU path is `gpufem.gpu` (CuPy, kernels in `src/gpufem/gpu_kernels.cu` compiled at run time) and the CUDA C++ program `results/M3/cuda/pcg.cu`, run on a B200 of MIT Engaging with `cluster/m3_gpu_engaging.sh` (see `cluster/README.md`).
- **CUDA C++ program:** `results/M3/cuda/` (`make`, or CMake `-DGPUFEM_CUDA=ON` target `pcg_cuda`) builds for `sm_90` + `sm_100` + `compute_90` PTX; compiled and checked on the B200 (job 30221936), not yet run on the CLAIX H100.
- **Unexecuted hands-on commands:** the PETSc, MFEM, libCEED and AmgX commands in M4, M5 and M8 were written from the documentation and are marked "verify in the docs".
- **Timings:** they depend on the machine and its load. The markdown never hardcodes them, so read the printed numbers.

## What M1 contains

```
src/gpufem/
  mesh.py      structured box meshes, interior perturbation, DOF numbering
  element.py   Hex8: shape functions, Gauss rules, Jacobians, B, K_e (vectorized over elements)
  assembly.py  COO -> CSR assembly, consistent face tractions
  solver.py    Dirichlet elimination, explicit Jacobi-PCG (the loop M2/M3 must reproduce), SuperLU
  post.py      element-centre strains, stresses, von Mises
  io.py        legacy VTK output for ParaView
tests/         element checks, patch tests, solver checks, cantilever convergence
examples/      cantilever refinement study vs Timoshenko
benchmarks/    M1 baseline timings
```

Conventions: node ids x-fastest; Hex8 local order = VTK_HEXAHEDRON; DOFs interleaved
(`3*node + component`); Voigt `[xx, yy, zz, yz, xz, xy]` with engineering shear.

### Verification
- **Element:** symmetric K_e; the 6 rigid-body modes carry no energy; exactly 6 zero
  eigenvalues at 2×2×2 Gauss; 18 at one-point integration (6 rigid + 12 hourglass).
- **Patch tests** on distorted meshes (interior nodes moved ±25 % of the spacing): an
  arbitrary linear field `u = A x + c` is reproduced to 1e-12 by both SuperLU and PCG; uniaxial
  tension with a traction load recovers `σ/E·x`, `−νσ/E·y`, `−νσ/E·z` exactly.
- **Bending:** cantilever L/H = 10, tip load, against Timoshenko:

  | mesh | DOFs | tip / Timoshenko |
  |---|---|---|
  | 5×1×1 | 72 | 0.367 |
  | 10×1×1 | 132 | 0.643 |
  | 20×2×2 | 567 | 0.869 |
  | 40×4×4 | 3 075 | 0.957 |
  | 80×8×8 | 19 683 | 0.984 |

  Fully integrated Hex8 shear-locks, so the deflection converges from below.

### Baseline (M1, Apple Silicon laptop, 2026-11-08)
Unit cube, n³ Hex8, clamped at z = 0, traction on z = 1; PCG to 1e-8.

| n | DOFs | nnz | K [MB] | assembly [s] | PCG [s] | PCG its | SuperLU [s] | SpMV [GB/s] |
|---|---|---|---|---|---|---|---|---|
| 8 | 1 944 | 0.12 M | 1.5 | 0.02 | 0.01 | 46 | 0.04 | 17.9 |
| 12 | 6 084 | 0.42 M | 5.1 | 0.07 | 0.02 | 67 | 0.34 | 16.2 |
| 16 | 13 872 | 0.99 M | 12.0 | 0.18 | 0.08 | 91 | 2.01 | 16.8 |
| 24 | 45 000 | 3.36 M | 40.5 | 1.06 | 0.45 | 136 | 26.6 | 15.4 |
| 32 | 104 544 | 7.96 M | 95.9 | 1.33 | 1.14 | 182 | — | 16.6 |

What the numbers already say, and which milestone answers each point:
- **PCG iterations grow linearly in n** (≈ 5.7 n). Jacobi does not fix the condition number
  κ ~ h⁻², and CG needs ~√κ iterations. → multigrid (M5) makes the count independent of n.
- **Sparse LU explodes in 3D** (fill-in): 26 s at 45k DOFs against 0.45 s for PCG.
  → this is why iterative methods dominate on GPUs.
- **SpMV runs at ~16 GB/s**, single-threaded SciPy, far below the memory bandwidth of the
  machine. It moves ~12 bytes per nonzero for 2 flops, so it is bandwidth-bound everywhere.
  → C++ (M2), GPU (M3), then cut the bytes with matrix-free (M4) and FP32 (M6).
- **The assembled K costs ~920 bytes per DOF**, and the COO stage of assembly costs ~10 kB
  per element. → matrix-free (M4) never builds K.

## What M2, M4, M5 and the CPU parts of M6/H6 contain (2026-11-20)

```
CMakeLists.txt         pybind11 + OpenMP (Homebrew libomp) build of gpufem._core
src/cpp/gpufem_core.cpp  C++17: element stiffness for any tensor-product hex (Hex8, Q2), assembly
                         straight into CSR (pattern from the node graph, colour-by-colour scatter),
                         CSR SpMV (float64/float32), Jacobi-PCG (the M1 loop), matrix-free Q1/Q2
                         operator with sum factorisation (float64/float32)
src/gpufem/core.py       Python side of M2; falls back to M1 when the extension is not built
src/gpufem/matrixfree.py Q_p meshes and reference element, geometry per quadrature point,
                         MatrixFreeElasticity (C++ or NumPy einsum), matrix-free diagonal
src/gpufem/multigrid.py  geometric multigrid: coarsening by node injection, trilinear P,
                         rediscretised or Galerkin coarse operators, Chebyshev or damped-Jacobi
                         smoother (lmax by Lanczos), SuperLU coarsest, float64 or float32 cycle
src/gpufem/krylov.py     PCG with any preconditioner (+ flexible variant), pipelined PCG
tests/test_core_cpp.py, test_matrix_free.py, test_multigrid_krylov.py
benchmarks/bench_m2.py, bench_m4.py, bench_m5.py, bench_h6_pipelined.py, bench_g3_mixed.py
```

Determinism: every C++ parallel loop writes disjoint memory (scatters go colour by colour; dot
products sum fixed blocks in a fixed order), so results do not depend on the thread count. That is
what makes the iteration counts reproducible.

**Timing caveat.** Measured on the M1 Pro laptop with other jobs running (load average 18–33 on 10
cores). Old and new paths always run back to back in the same row, but absolute times move by up to 3×
between runs. More than 4 OpenMP threads made kernels slower under that load, so the 1-thread
columns are the stable comparison.

### M2: C++ core against M1 (`results/m2_core.csv`, PCG to 1e-8)

| n | DOFs | assembly M1 [s] | assembly C++ [s] | PCG its M1 / C++ | PCG M1 [s] | PCG C++ [s] | SpMV scipy [GB/s] | SpMV C++ 10 thr [GB/s] |
|---|---|---|---|---|---|---|---|---|
| 8 | 1 944 | 0.023 | 0.003 | 46 / 46 | 0.009 | 0.008 | 9.4 | 14.5 |
| 16 | 13 872 | 0.152 | 0.012 | 91 / 91 | 0.103 | 0.074 | 10.8 | 19.7 |
| 24 | 45 000 | 0.833 | 0.048 | 136 / 136 | 0.381 | 0.186 | 16.3 | 55.0 |
| 32 | 104 544 | 2.068 | 0.535 | 182 / 182 | 1.556 | 0.612 | 12.1 | 43.1 |

Same CSR pattern and values to 1.3e-15. Solutions agree to 1e-11 at tol 1e-8, and to better than
1e-10 at tol 1e-12 in the tests.

### M4: matrix-free against assembled SpMV (`results/m4_matrix_free.csv`, ms per y = K x)

| el | n | DOFs | K [MB] | MF [MB] | CSR 1 thr | MF 1 thr | CSR / MF | CSR 4 thr | MF 4 thr | MF f32 4 thr |
|---|---|---|---|---|---|---|---|---|---|---|
| Q1 | 16 | 14 739 | 12.8 | 2.9 | 1.21 | 1.20 | 1.01 | 0.86 | 3.14 | 3.14 |
| Q1 | 32 | 107 811 | 99.0 | 23.1 | 7.08 | 10.02 | 0.71 | 3.76 | 4.36 | 2.76 |
| Q1 | 48 | 352 947 | 330.7 | 77.9 | 21.11 | 34.65 | 0.61 | 9.22 | 7.76 | 5.39 |
| Q2 | 8 | 14 739 | 29.7 | 1.2 | 3.34 | 0.47 | 7.08 | 2.42 | 0.98 | 0.26 |
| Q2 | 16 | 107 811 | 232.3 | 9.7 | 21.87 | 3.31 | 6.61 | 9.43 | 3.31 | 2.57 |

The matrix-free operator equals K x to 1e-15 (f32: 1e-7). Q2 is where sum factorisation pays: K has
~190 nonzeros per row, while the operator keeps 10 numbers per quadrature point. For Q1 the scalar
per-element kernel moves 4× fewer bytes but does more flops than the SpMV and does not win on the CPU.
Vectorising across elements (deal.II style) or the GPU is the next step. The NumPy einsum version is the
readable reference (40–400 ms).

### M5: geometric multigrid, CG to 1e-8 (`results/m5_multigrid.csv`, 4 threads)

| n | DOFs | Jacobi its (box / distorted) | MG its, box | MG its, distorted | MG levels | MG solve [s] box | Jacobi solve [s] box |
|---|---|---|---|---|---|---|---|
| 8 | 1 944 | 46 / 93 | 7 | 8 | 2 | 0.01 | 0.01 |
| 16 | 13 872 | 91 / 179 | 7 | 8 | 3 | 0.06 | 0.11 |
| 32 | 104 544 | 182 / 346 | 7 | 8 | 4 | 0.41 | 1.40 |
| 64 | 811 200 | 363 / 678 (matrix-free) | 7 | 9 | 5 | 5.00 (matrix-free fine) | 29.18 |

Chebyshev degree 3 on D⁻¹A over [λmax/15, 1.1 λmax], coarsest 4³ solved directly. Galerkin and
rediscretised coarse operators give the same iteration counts. On a box they are the same matrices
(tested). At n = 64 the fine level is matrix-free, so the finest mesh never has a global K.

### H6 (CPU): pipelined CG against PCG, tol 1e-10 (`results/h6_pipelined_cg.csv`)

| n | prec | its PCG / pipelined | global reductions PCG / pipelined | true residual PCG / pipelined | ‖x_pipe − x_pcg‖/‖x_pcg‖ |
|---|---|---|---|---|---|
| 16 | MG | 9 / 9 | 18 / 9 | 1.2e-11 / 1.2e-11 | 2.4e-14 |
| 32 | MG | 9 / 9 | 18 / 9 | 1.5e-11 / 1.5e-11 | 1.3e-14 |
| 64 | MG | 9 / 9 | 18 / 9 | 1.6e-11 / 1.6e-11 | 8.4e-16 |
| 32 | Jacobi | 208 / 208 | 416 / 208 | 8.3e-11 / 1.9e-10 | 1.1e-11 |

Pipelined CG keeps 10 vectors instead of 5 (+4.2 MB at n = 32, +32 MB at n = 64). Long Jacobi runs
show the known residual gap of the recurrences: the true residual ends at 1.9e-10 for a 1e-10 target.
On one CPU nothing overlaps, so there is no speed-up here. The point is the single synchronisation per
iteration. **It needs a linear preconditioner:** with the float32 multigrid the recurrence u = M r drifts,
the residual stalls at 1e-5 and the solver stops with `converged=False` (tested). Use standard or
flexible CG there.

### G3 (CPU): float32 multigrid inside float64 CG, distorted mesh, tol 1e-10 (`results/g3_mixed_precision.csv`)

| n | fine level | variant | its | solve [s] | MG hierarchy [MB] | true residual | ‖x − x_mg64‖/‖x_mg64‖ |
|---|---|---|---|---|---|---|---|
| 32 | assembled | mg64 PCG | 11 | 0.25 | 120.4 | 3.0e-11 | — |
| 32 | assembled | mg32 PCG | 11 | 0.26 | 80.5 | 3.0e-11 | 3.9e-15 |
| 64 | matrix-free | mg64 PCG | 11 | 8.87 | 379.5 | 4.2e-11 | — |
| 64 | matrix-free | mg32 PCG | 11 | 5.65 | 230.9 | 4.3e-11 | 2.5e-14 |
| 64 | matrix-free | mg32 flexible | 11 | 7.02 | 230.9 | 4.3e-11 | 2.4e-14 |

Same iterations and the same answer: the float32 cycle is only a preconditioner, and the float64
outer CG sets the accuracy. Bytes drop by 33 % for assembled levels (8 instead of 12 bytes per
nonzero) and by 40 % for the matrix-free fine level. The CPU time gain is small and noisy: the cycle is
Python-driven, and the gain from moving fewer bytes shows best on a bandwidth-bound GPU (M3, M6).

## Reading for M1 → M2
- Trefethen & Bau, *Numerical Linear Algebra*: lectures on Krylov methods and CG.
- Saad, *Iterative Methods for Sparse Linear Systems* (free PDF): ch. 3 (sparse storage), 6, 9–10.
- Stroustrup, *A Tour of C++*; pybind11 docs (NumPy arrays, buffer protocol); CMake basics.

## Licence
Not chosen yet — decide before making the repository public (M7).
