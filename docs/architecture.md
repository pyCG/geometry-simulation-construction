# Architecture

The code is split into layers, from the closed-form geometry of a waterbomb module to the web page that shows the results.
Each layer imports only the layers below it and never edits them. Data passes between layers as plain arrays plus one JSON
case file, so each layer can be tested and replaced on its own.

```mermaid
flowchart TB
    G["Geometry (01, 02)<br/>7 parameters to closed-form solids"]
    M["Mesh generation (04)<br/>nodes, elements, facets"]
    L["Material laws (03, 05)<br/>stress and tangent per integration point"]
    A["Assembly (05, 06)<br/>3×3 node blocks, constraints"]
    N["Nonlinear solver (05)<br/>Newton, line search, bisection"]
    S["Linear solvers (05, 06)<br/>CHOLMOD, cuDSS, Krylov, multigrid"]
    W["Workflow and viewer (14, 15)<br/>cached stages, web page"]
    G -->|solids| M -->|mesh| A
    L -->|stress, tangent| A -->|K_t, R| N -->|K_t u = r| S
    N -->|curves, fields| W
```

The geometry hands each body to the mesher as facet polygons and thicknesses in the body's own frame. The mesh is node
coordinates, element connectivity and facet sets for supports and loads. The solver receives the reduced tangent `K_t`
(CSR) and residual `r`, or a function `y = K_t x` when it runs matrix-free. Each run writes one `_nl_meta.json` (case,
curve, timings) and `.npz` arrays of the fields.

New backends sit behind environment switches: `FE_DEVICE` for the GPU path, `FE_LINSOLVE` for the linear solver and
`FE_KERNELS` for the compiled kernels. The default path stays as it is, and the tests compare each new backend with it.

## Main data structures

| Structure | Where | Why |
|---|---|---|
| One sparsity pattern of 3×3 node blocks, upper triangle only | `fesolver/fe_struct.py` | elements, rovings, springs and bolts all scatter into the same array |
| Rank-one roving tangent `k g gᵀ` | `fesolver/fe_struct.py` | one number per roving piece instead of a dense 60×60 block |
| Constraints as `u = T û + g` | `fesolver/run.py` | supports, ties and bolts remove unknowns exactly, with no penalty factor |
| METIS ordering, computed once | `fesolver/fe_struct.py` | the pattern never changes, so every later factorisation reuses it |
| KD-tree of element centroids | `fesolver/hex_embed.py` | finds the host element of each roving point in O(log n) |
| Element colouring | `gpufem/src/cpp/gpufem_core.cpp` | parallel scatter without races or atomics |

`fesolver/` is in [`2_simulation/05_nonlinear_solver`](../2_simulation/05_nonlinear_solver) and `gpufem/` in
[`2_simulation/06_gpu_numerical_algorithms`](../2_simulation/06_gpu_numerical_algorithms).

## Main algorithms

| Algorithm | Why it matters | Where |
|---|---|---|
| Swept meshing from the closed-form geometry | one pass over the facets and the layers through the thickness | `fesolver/swept_mesh.py` |
| Matrix-free product with sum factorisation | O(p⁴) per element instead of O(p⁶), 10 numbers stored per quadrature point | `gpufem/src/gpufem/matrixfree.py`, `fesolver/gpu_mf.py` |
| Pipelined CG (Ghysels and Vanroose 2014) | one global reduction per iteration instead of two | `gpufem/src/gpufem/krylov.py` |
| Geometric multigrid with a Chebyshev smoother | O(n) per V-cycle | `gpufem/src/gpufem/multigrid.py` |
| Smoothed-aggregation AMG, rigid-body modes as near-null space | O(n) per cycle | `fesolver/krylov.py`, `fesolver/gpu_solvers.py` |
| Multi-GPU CG on z-slabs with NCCL | one halo plane per neighbour, whatever the slab thickness | `gpufem/src/gpufem/multigpu.py` |
| CPU or GPU per phase | each phase runs where it was measured faster | `fesolver/gpu_place.py` |

## Engineering rules

- **Determinism.** Every parallel loop in the C++ core writes to separate memory: scatters go colour by colour, and dot
  products sum fixed blocks in a fixed order. Results do not depend on the number of threads.
- **Verification before speed.** The GPU path reproduces the CPU run: same 401 Newton iterations, same curve, same peak.
  The elements pass displacement and force patch tests, including the MacNeal-Harder patch
  ([`element_verification`](../2_simulation/05_nonlinear_solver/outputs/element_verification)).
- **Clean C++.** The C++17 core compiles without warnings under `-Wall -Wextra`, and CI builds and tests it on every push.
- **Fair timings.** Every speed-up is measured on the same case and settings, against the Apple M1 run.
