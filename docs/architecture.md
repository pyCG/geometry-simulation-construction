# Architecture

## Layers and their interfaces

Each layer imports only the layers below it and never edits them. Data crosses a boundary as plain arrays and one JSON
case file, so every layer can be tested and replaced on its own.

```mermaid
flowchart TB
    G["Geometry (01, 02)<br/>7 parameters → closed-form solids, exact derivatives"]
    M["Mesh generation (04)<br/>nodes, elements, facets, element quality"]
    L["Material laws (03, 05)<br/>strain → stress, tangent per integration point"]
    A["Operator and assembly (05, 06)<br/>3×3 node blocks, constraints T, g"]
    N["Nonlinear solver (05)<br/>Newton, line search, bisection, arc length"]
    S["Linear solvers (05, 06)<br/>CHOLMOD · cuDSS · CG/pipelined/s-step/GMRES · AMG · multigrid · matrix-free"]
    W["Workflow and viewer (14, 15)<br/>cached stages, web page"]
    G -->|solids| M -->|mesh| A
    L -->|stress, tangent| A -->|K_t, R| N -->|K_t u = r| S
    N -->|curves, fields| W
```

| Boundary | What crosses it |
|---|---|
| Geometry → mesh | facet polygons and thicknesses of each body, in the body's own frame |
| Mesh → assembly | node coordinates `(n, 3)`, element connectivity `(e, k)`, facet sets for supports and loads |
| Law → assembly | stresses and tangents of every integration point, as batched arrays |
| Assembly → solver | reduced tangent `K_t` (CSR) and residual `r`, or an operator `y = K_t x` (matrix-free) |
| Solver → output | one `_nl_meta.json` (case, curve, timings) and `.npz` arrays of the fields |

**Backends behind switches.** The GPU path, the Krylov solvers and the compiled kernels are chosen by a switch
(`FE_DEVICE`, `FE_LINSOLVE`, `FE_KERNELS`); the default path stays unchanged, and tests compare each new backend with it.

## Data structures

| Structure | Where | Why |
|---|---|---|
| One sparsity pattern of 3×3 node blocks, upper triangle only | `fesolver/fe_struct.py` | elements, rovings, springs and bolt shanks scatter into the same array: no sparse matrix is ever added to another |
| Rank-one roving tangent `k g gᵀ` | `fesolver/fe_struct.py` | one number per roving piece instead of a dense 60×60 block (535 MB → a vector, on a five-module unit) |
| Null-space constraint `u = T û + g` | `fesolver/run.py` | supports, ties and bolts eliminate unknowns exactly, with no penalty factor to tune |
| `Tᵀ K T` as a fixed linear map `P · D` over the block values | `fesolver/fe_struct.py` | the pattern never changes, so the reduced matrix is one sparse product per iteration |
| METIS nested-dissection ordering, computed once | `fesolver/fe_struct.py` | reused for every later factorisation (it was more than half of each factorisation) |
| KD-tree of element centroids | `fesolver/hex_embed.py` | host element of every roving point in O(log n) per query |
| Node → element and node → node graphs, greedy element colouring | `gpufem/src/cpp/gpufem_core.cpp` | race-free parallel scatter without atomics |
| CSR matrices in contiguous arrays | `gpufem/` | the same layout on CPU (C++/OpenMP) and GPU (CUDA) |

## Algorithms and their cost

| Algorithm | Cost | Where |
|---|---|---|
| Swept meshing from the closed-form geometry | one pass over the facets and the layers through the thickness | `fesolver/swept_mesh.py` |
| Matrix-free product with sum factorisation (Q_p hexahedra) | O(p⁴) per element instead of O(p⁶) for a dense element matrix; 9 numbers stored per point | `gpufem/src/gpufem/matrixfree.py`, `fesolver/gpu_mf.py` |
| Pipelined CG (Ghysels & Vanroose 2014) | one global reduction per iteration instead of two, overlapped with the operator | `gpufem/src/gpufem/krylov.py` |
| Geometric multigrid: trilinear prolongation, Galerkin coarse operator, Chebyshev smoother with a Lanczos estimate of λ_max | O(n) per V-cycle | `gpufem/src/gpufem/multigrid.py` |
| Smoothed-aggregation AMG with rigid-body modes as near-null space | setup once per refresh, O(n) per cycle | `fesolver/krylov.py`, `fesolver/gpu_solvers.py` |
| Multi-GPU CG: z-slab partition, one halo plane per neighbour and SpMV, NCCL all-reduce | halo independent of the slab thickness | `gpufem/src/gpufem/multigpu.py` |
| CPU/GPU placement of each phase by its measured time | — | `fesolver/gpu_place.py` |

## Engineering rules

- **Determinism.** In the C++ core every parallel loop writes disjoint memory: scatters go colour by colour, and dot
  products sum fixed blocks in a fixed order, so results do not depend on the number of threads.
- **Verification before speed.** The GPU path reproduces the CPU run (same 401 Newton iterations, same curve, same peak);
  the elements pass displacement and force patch tests, including the MacNeal–Harder patch
  (`2_simulation/05_nonlinear_solver/outputs/element_verification/`).
- **Clean C++.** The C++17 core builds with zero warnings under `-Wall -Wextra`; CI compiles it on every push.
- **Reproducible timings.** Every speed-up is measured on the same case and settings, against the Apple M1 run.
