# Thin-walled folded shells: geometry, simulation and construction

**A GPU-accelerated CAD-to-simulation workflow:** differentiable geometry → mesh generation → GPU-native nonlinear finite
elements → surrogate-based design optimization → laboratory tests and 3-D scans → fabrication and construction of
thin-walled folded concrete shells.

![Crack opening in a thin-walled folded concrete module](docs/figures/crack_opening_wb10.png)

*Cracks in the WB1.0 module at its peak load, 28.56 kN at 8.8 mm imposed deflection: microplane M7 concrete, embedded carbon rovings,
swept hexahedral mesh (drawn on top), computed on an NVIDIA H100. Each plate is a crack at an integration point, in its
crack plane, larger and redder as it opens wider (0.05 mm to 0.28 mm, the 98th percentile of the run; dark red above).*

The shells are built from waterbomb modules: thin carbon-reinforced concrete plates folded like origami and bolted into
slabs and façades. Every stage works on the same closed-form geometry, so a change of one design parameter runs through the
mesh, the solver, the surrogates and the optimizer without manual steps, and the tests and scans of the built modules feed
back into the model.

## CPU and GPU solvers

The in-house nonlinear solver runs the same equations on the CPU or the GPU (one switch), and a C++/CUDA library adds
matrix-free operators, multigrid and multi-GPU Krylov solvers. Same case, same curve, same 28.56 kN peak:

| Run (WB1.0 module, 111,339 unknowns, 401 Newton iterations) | Time | Speed-up |
|---|---|---|
| CPU: Apple M1 Pro, CHOLMOD | 0h13m50s | 1.0× |
| GPU: NVIDIA H100, whole Newton loop on the device, cuDSS | 0h02m30s | 5.5× |
| GPU: NVIDIA H100, rovings also on the device | 0h01m51s | 7.5× |

Multi-GPU (C++/CUDA library, 12.4 million unknowns): 4 H100s solve 3.8× faster than one, 0.96 strong-scaling efficiency.
Details: [stage 06](2_simulation/06_gpu_numerical_algorithms).

## Architecture

Layered: geometry → mesh → material laws and assembly → nonlinear solver → linear-solver backends (CHOLMOD, cuDSS, Krylov,
multigrid, matrix-free) → workflow and viewer, each behind a small array interface, with the GPU backends behind switches.
Data structures, algorithms and their cost: [docs/architecture.md](docs/architecture.md).

## The workflow

```mermaid
flowchart LR
    subgraph G1[1 Geometry]
        DG[01 Differentiable geometry] --> AD[02 Assembly design]
    end
    subgraph S2[2 Simulation]
        MC[03 Material calibration]
        MG[04 Mesh generation] --> NS[05 Nonlinear solver] --> GPU[06 GPU numerical algorithms]
        MC --> NS
    end
    subgraph O3[3 Optimization]
        SU[07 Surrogates] --> DO[08 Design optimization]
        LCA[09 Life-cycle assessment] --> DO
    end
    subgraph E4[4 Experiments]
        LT[10 Laboratory tests]
        SC[11 Scan-to-simulation]
    end
    subgraph C5[5 Construction]
        FA[12 Fabrication] --> AS[13 Assembly on site]
    end
    DG --> MG
    AD --> MG
    NS --> SU
    DO -->|next design| DG
    NS <-->|validation| LT
    DO --> FA
    FA --> SC
    SC -->|as-built geometry| MG
```

## Stages

| Stage | What it does | Status |
|---|---|---|
| **1 Geometry** | | |
| [01 Differentiable geometry](1_geometry/01_differentiable_geometry) | 7 parameters → folded module with exact parameter derivatives; STEP import, STL and Grasshopper export; symmetric and semi-symmetric families | Available |
| [02 Assembly design](1_geometry/02_assembly_design) | Modules → slabs, vaults and façades that fit a given footprint | Available |
| **2 Simulation** | | |
| [03 Material calibration](2_simulation/03_material_calibration) | Inverse calibration of the crack-band and microplane laws on tension coupons, bending predicted blind from the N–M section (lab data not published; 3-D coupon runs being added) | Available |
| [04 Mesh generation](2_simulation/04_mesh_generation) | Structure-aware hexahedral meshes (Hex20R, Hex20W, Hex27) and TET10 from the closed-form geometry: interval assignment by integer program, conforming node-to-node assemblies, parametric mesh X(p) with fixed connectivity, element quality; [mesh benchmarks](benchmarks/mesh) | Available |
| [05 Nonlinear solver](2_simulation/05_nonlinear_solver) | CPU path: Newton with line search and arc length, microplane M7, interface elements, embedded reinforcement, CHOLMOD | Available |
| [06 GPU numerical algorithms](2_simulation/06_gpu_numerical_algorithms) | GPU path (Warp, CuPy, cuDSS) and a C++/CUDA library: matrix-free, multigrid, Krylov, mixed precision, multi-GPU | Available |
| **3 Optimization** | | |
| [07 Surrogates](3_optimization/07_surrogates) | Graph network (MeshGraphNet, PhysicsNeMo backend) and mirror-equivariant U-Net on the FE meshes, smoke scale; Gaussian-process surrogates live in stage 14 | Available |
| [08 Design optimization](3_optimization/08_design_optimization) | NSGA-II, GA and constrained Bayesian optimization of folded floors on an M-κ section model against an EN 1992 RC reference slab | Available |
| [09 Life-cycle assessment](3_optimization/09_life_cycle_assessment) | Cradle-to-gate (A1–A3) GWP and material cost per m², sourced and assumed coefficients | Available |
| **4 Experiments** | | |
| [10 Laboratory tests](4_experiments/10_laboratory_tests) | Simulation – test comparison: quarter-symmetry scaling, convergence-aware peaks, F–w metrics, beam-equivalence scale bridging (lab data not published) | Available |
| [11 Scan-to-simulation](4_experiments/11_scan_to_simulation) | 3-D scans → cleaning, RANSAC floor removal, ICP registration, deviation maps, as-built parameter refit (tests on synthetic clouds; scan data not published) | Available |
| **5 Construction** | | |
| [12 Fabrication](5_construction/12_fabrication) | 3-D printed casting formwork (CSG, demoulding check) and textile reinforcement spacers, STL output | Available |
| [13 Assembly on site](5_construction/13_assembly_on_site) | Assembly sequence and bolting of the modules | Planned |
| **Platform** | | |
| [14 Workflow orchestration](platform/14_workflow_orchestration) | Content-hash cached stages, one command for the whole chain, Slurm array jobs, Docker and Apptainer images | Available |
| [15 Visualization](platform/15_visualization) | vtk.js viewer of every design and run, FastAPI app (code in the stage 14 package) | Available |

**Available**: code and tests in this repository. **Being added**: developed in the PhD, moving into this repository.
**Planned**: not started.

## Skills shown

| Area | Keywords | Stages |
|---|---|---|
| Computational geometry and meshing | CAD-to-simulation, differentiable geometry, parameterization, persistent correspondence, B-Rep/STEP, feature recognition, hexahedral and tetrahedral mesh generation, high-order elements, mesh quality, [mesh benchmarks](benchmarks/mesh) | 01, 02, 04, 11 |
| GPU-native numerical algorithms | CUDA, cuDSS, Newton–Krylov, multigrid, matrix-free, mixed precision, H100 benchmarks | 05, 06, [benchmarks](benchmarks) |
| Nonlinear mechanics | Finite elements, microplane concrete model, interface elements, embedded reinforcement, calibration | 03, 05, 10 |
| Design optimization | Gaussian processes, Bayesian optimization, MDO, life-cycle assessment | 07, 08, 09 |
| Digital twin of the built structure | 3-D scanning, registration, as-built geometry, laboratory validation | 10, 11, 12 |
| Scientific software engineering | Python, C++, CUDA, tests, CI, web viewer, SLURM | all, 14, 15 |

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e "1_geometry/01_differentiable_geometry[viz,dev,scan]" -e "platform/14_workflow_orchestration[serve,dev]"
pytest 1_geometry/01_differentiable_geometry 1_geometry/02_assembly_design
pytest 2_simulation/05_nonlinear_solver/tests        # GPU tests skip without CUDA
pytest 3_optimization/07_surrogates/tests 3_optimization/08_design_optimization/tests 3_optimization/09_life_cycle_assessment/tests
pytest 2_simulation/03_material_calibration 4_experiments/10_laboratory_tests   # lab-data tests skip
pytest 4_experiments/11_scan_to_simulation 5_construction/12_fabrication
(cd platform/14_workflow_orchestration && pytest)

# C++ core of the GPU library
cd 2_simulation/06_gpu_numerical_algorithms/gpufem
pip install pybind11 && cmake -S . -B build -DPython_EXECUTABLE=$(which python) && cmake --build build -j && pytest
```

The whole chain in one command, geometry → mesh → solver → surrogate → optimization → web page and report
(0h00m37s on an Apple M1 Pro; output in `platform/14_workflow_orchestration/runs/`):

```bash
python -m wbpipe run config/smoke.yaml
```

## Units

N, mm, MPa throughout.

## License

Copyright © 2026 Carlos G. Gomes. All rights reserved. Published for review only; see [LICENSE](LICENSE).
