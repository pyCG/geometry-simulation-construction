# Thin-walled folded shells: geometry, simulation and construction

**A GPU-accelerated CAD-to-simulation workflow:** differentiable geometry → mesh generation → GPU-native nonlinear finite
elements → surrogate-based design optimization → laboratory tests and 3-D scans → fabrication and construction of
thin-walled folded concrete shells.

![Crack opening in a thin-walled folded concrete module](docs/figures/crack_opening_wb10.png)

*Crack opening in the WB1.0 module (structure-aware hexahedral mesh, nonlinear concrete law), at 4.40 mm deflection and
20.47 kN. Blue: no opening; red: 0.083 mm and more. Red bars: load lines; blue: supports.*

The shells are built from waterbomb modules: thin carbon-reinforced concrete plates folded like origami and bolted into
slabs and façades. Every stage works on the same closed-form geometry, so a change of one design parameter runs through the
mesh, the solver, the surrogates and the optimizer without manual steps, and the tests and scans of the built modules feed
back into the model.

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
| [03 Material calibration](2_simulation/03_material_calibration) | Coupon tests → parameters of the concrete and roving laws | Being added |
| [04 Mesh generation](2_simulation/04_mesh_generation) | Structure-aware swept hexahedral meshes (Hex20R, Hex27) and TET10, element quality | Being added |
| [05 Nonlinear solver](2_simulation/05_nonlinear_solver) | Newton with line search, microplane M7, interface elements, embedded reinforcement | Being added |
| [06 GPU numerical algorithms](2_simulation/06_gpu_numerical_algorithms) | Matrix-free operators, multigrid, Krylov solvers, mixed precision, CUDA and cuDSS | Being added |
| **3 Optimization** | | |
| [07 Surrogates](3_optimization/07_surrogates) | Gaussian-process and neural surrogates trained on the FE runs | Being added |
| [08 Design optimization](3_optimization/08_design_optimization) | Bayesian and multidisciplinary design optimization of the geometry | Being added |
| [09 Life-cycle assessment](3_optimization/09_life_cycle_assessment) | Global warming potential and cost per design | Planned |
| **4 Experiments** | | |
| [10 Laboratory tests](4_experiments/10_laboratory_tests) | Module and assembly load tests against the simulations | Being added |
| [11 Scan-to-simulation](4_experiments/11_scan_to_simulation) | 3-D scans of cast modules → registration → as-built geometry | Being added |
| **5 Construction** | | |
| [12 Fabrication](5_construction/12_fabrication) | Formwork and textile reinforcement spacers | Being added |
| [13 Assembly on site](5_construction/13_assembly_on_site) | Assembly sequence and bolting of the modules | Planned |
| **Platform** | | |
| [14 Workflow orchestration](platform/14_workflow_orchestration) | Cached stages, one command for the whole chain, SLURM on GPU clusters | Being added |
| [15 Visualization](platform/15_visualization) | Web viewer of every design and run | Being added |

**Available**: code and tests in this repository. **Being added**: developed in the PhD, moving into this repository.
**Planned**: not started.

## Skills shown

| Area | Keywords | Stages |
|---|---|---|
| Computational geometry and meshing | CAD-to-simulation, differentiable geometry, parameterization, B-Rep/STEP, mesh generation, hexahedral meshing, element quality | 01, 02, 04, 11 |
| GPU-native numerical algorithms | CUDA, cuDSS, Newton–Krylov, multigrid, matrix-free, mixed precision, H100 benchmarks | 05, 06, [benchmarks](benchmarks) |
| Nonlinear mechanics | Finite elements, microplane concrete model, interface elements, embedded reinforcement, calibration | 03, 05, 10 |
| Design optimization | Gaussian processes, Bayesian optimization, MDO, life-cycle assessment | 07, 08, 09 |
| Digital twin of the built structure | 3-D scanning, registration, as-built geometry, laboratory validation | 10, 11, 12 |
| Scientific software engineering | Python, C++, CUDA, tests, CI, web viewer, SLURM | all, 14, 15 |

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e "1_geometry/01_differentiable_geometry[viz,dev]"
pytest 1_geometry/01_differentiable_geometry 1_geometry/02_assembly_design
```

The whole chain in one command (`config/smoke.yaml`) arrives with stage 14.

## Units

N, mm, MPa throughout.

## License

Copyright © 2026 Carlos G. Gomes. All rights reserved. Published for review only; see [LICENSE](LICENSE).
