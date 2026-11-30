# gpufem

A 3D linear elasticity finite element library, built in steps from a NumPy reference to a matrix-free,
multigrid-preconditioned CUDA solver. Each step had to reproduce the results of the step before it (same patch tests, same
CG iterations) before it was allowed to be faster.

## Steps and results

| Step | Adds | Result |
|---|---|---|
| 1 Python reference | Hex8 elasticity, vectorised assembly, Jacobi-PCG, patch tests | 16 tests pass |
| 2 C++ core | assembly, CSR and PCG in C++17 through pybind11 | same CG iterations as step 1 (46/67/91/136/182 for n = 8 to 32), assembly 4-17× faster |
| 3 CUDA | element kernels, CSR SpMV and PCG on the GPU | same iterations; at n = 128 (6.4 M DOFs, 510 M nonzeros) Jacobi-PCG takes 724 iterations in 0h00m01.41s; SpMV reaches 3.66 TB/s with my own kernel and 4.19 TB/s with cuSPARSE |
| 4 Matrix-free | element-by-element operator with sum factorisation for Q1 and Q2 | equals the assembled K x to 1e-15 with 4-24× fewer bytes; on one CPU thread Q2 beats the CSR SpMV 3-7×, Q1 does not |
| 5 Multigrid | geometric multigrid preconditioner with a Chebyshev smoother | CG iterations stay flat as the mesh grows: 7/7/7/7 on a box, 8/8/8/9 on a distorted mesh for n = 8 to 64, against 46 to 363 with Jacobi; on the GPU at n = 128, 12 iterations in 0h00m00.199s |
| 6 Mixed precision | FP32 multigrid inside FP64 CG | same iterations, same solution to 1e-14; on the GPU the solve drops from 0h00m00.199s to 0h00m00.146s |
| 7 Pipelined CG, multi-GPU | pipelined and s-step CG, NCCL across the GPUs of one node | same iterations and solution as PCG with one global reduction per iteration instead of two; no gain on one GPU; H100 scaling in the [stage README](../README.md#multi-gpu-scaling) |

The CPU results were measured on an Apple M1 Pro. The single-GPU results of steps 3, 5 and 6 come from an NVIDIA B200,
the multi-GPU table from H100s. Still open: Newton-Krylov for a nonlinear material, multigrid across
several GPUs, and a comparison with PETSc GAMG and AmgX.

What the numbers show: with Jacobi, CG iterations grow linearly with n because the condition number grows as h⁻²;
multigrid removes that growth. The SpMV moves about 12 bytes per nonzero for 2 flops, so it is bandwidth-bound everywhere,
which is why matrix-free operators and FP32 preconditioners pay off. Sparse LU fills in badly in 3D: on the M1 it took
0h00m26.6s at 45,000 DOFs against 0h00m00.45s for PCG.

## What's in here

| Path | What it does |
|---|---|
| `src/gpufem/mesh.py`, `element.py`, `assembly.py`, `solver.py` | Python reference: box meshes, Hex8 elements, CSR assembly, Jacobi-PCG |
| `src/cpp/gpufem_core.cpp` | C++17 core (pybind11, OpenMP): element stiffness, CSR assembly, SpMV, Jacobi-PCG, matrix-free Q1/Q2 |
| `src/gpufem/gpu.py`, `src/gpufem/gpu_kernels.cu` | GPU path with CuPy: SpMV, coloured Hex8 assembly, matrix-free apply, CG, pipelined CG, multigrid |
| `src/gpufem/matrixfree.py`, `multigrid.py`, `krylov.py` | matrix-free operator, geometric multigrid, Krylov solvers (CG, pipelined and s-step CG, Chebyshev) |
| `src/gpufem/multigpu.py` | Jacobi-PCG and pipelined CG across GPUs with NCCL |
| `tests/`, `examples/`, `benchmarks/` | tests, a cantilever study, and one benchmark script per step |

## Run it

```bash
pip install -e ".[dev]"
pytest                                    # the C++-only and GPU tests skip when those parts are missing

# optional C++ core (needs pybind11 and CMake); builds src/gpufem/_core
cmake -S . -B build -DPython_EXECUTABLE=$(which python) && cmake --build build -j

python examples/cantilever.py
python benchmarks/bench_m5.py --threads 4               # CPU benchmarks: bench_m1, m2, m4, m5, h6_pipelined, g3_mixed
python benchmarks/bench_m3_gpu.py --parts pcg mf mg     # needs an NVIDIA GPU and CuPy
python benchmarks/bench_multigpu.py --gpus 1 2 4        # needs several GPUs and NCCL
```

Without the C++ core every path falls back to the NumPy code (`gpufem.core.HAVE_CORE` is False). On macOS, OpenMP comes from
Homebrew's `libomp` (`brew install libomp`); without it the core builds serial. Each benchmark writes a CSV to `results/`.

## Notes

- **Verification.** The element has exactly 6 zero eigenvalues (the rigid-body modes) at 2×2×2 Gauss points. Patch tests
  on distorted meshes reproduce a linear field to 1e-12. A cantilever with L/H = 10 converges from below to 0.984 of the
  Timoshenko deflection at 80×8×8, because fully integrated Hex8 shear-locks.
- **Determinism.** Every parallel C++ loop writes disjoint memory: scatters go colour by colour, and dot products sum fixed
  blocks in a fixed order. Results do not depend on the thread count, so iteration counts are reproducible.
- **Timings.** The M1 numbers were measured with other jobs running, so absolute times move by up to 3× between runs; old
  and new paths always ran back to back. The roofline uses byte and FLOP models, because the Nsight Compute counters were
  not accessible on the cluster.
- **Conventions.** Node ids x-fastest, Hex8 local order as `VTK_HEXAHEDRON`, DOFs interleaved (`3*node + component`),
  Voigt order `[xx, yy, zz, yz, xz, xy]` with engineering shear.

Licence: see [`LICENSE`](../../../LICENSE) at the repository root.
