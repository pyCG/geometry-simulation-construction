# Thin-walled folded shells: geometry, simulation and construction

This is the code from my PhD on thin folded concrete shells. The shells are built from *waterbomb* modules: thin plates of
carbon-reinforced concrete, folded like origami and bolted together into floors and façades.

The repository follows one design from start to finish. A module is described by seven numbers. From those, the code builds
the geometry, meshes it, simulates how it cracks and fails (on a CPU or a GPU), optimizes the design, compares the result
with lab tests and 3-D scans, and produces the parts needed to cast it.

![Simulated cracks in a folded concrete module](docs/figures/crack_opening_wb10.png)

*The WB1.0 module at its peak load in the simulation (28.56 kN). Each red plate is a crack: the larger and darker, the wider it opens.
The finite element mesh is drawn on top.*

## CPU vs GPU

The solver runs the same equations on the CPU or the GPU, switched by one setting. Same module, same result (28.56 kN peak):

| Run | Time | Speed-up |
|---|---|---|
| CPU, Apple M1 Pro | 0h13m50s | 1.0× |
| GPU, NVIDIA H100 | 0h02m30s | 5.5× |
| GPU, NVIDIA H100, reinforcement also on the GPU | 0h01m51s | 7.5× |

A separate C++/CUDA library solves larger linear problems on several GPUs: on 12.4 million unknowns, 4 H100s are 3.8× faster
than one. More in [stage 06](2_simulation/06_gpu_numerical_algorithms).

## What's in the repository

| Folder | What it does | Status |
|---|---|---|
| **1 Geometry** | | |
| [01 Geometry](1_geometry/01_differentiable_geometry) | Builds a module from its seven parameters, with exact derivatives; exports STL and Grasshopper | Ready |
| [02 Assembly design](1_geometry/02_assembly_design) | Finds the modules that fill a floor, a vault or a façade | Ready |
| **2 Simulation** | | |
| [03 Material calibration](2_simulation/03_material_calibration) | Fits the concrete and reinforcement parameters to coupon tests | Ready (test data not included) |
| [04 Mesh generation](2_simulation/04_mesh_generation) | Builds hexahedral and tetrahedral meshes directly from the geometry | Ready |
| [05 Nonlinear solver](2_simulation/05_nonlinear_solver) | Finite element solver for cracking concrete with embedded reinforcement | Ready |
| [06 GPU algorithms](2_simulation/06_gpu_numerical_algorithms) | The GPU version of the solver and a C++/CUDA library | Ready |
| **3 Optimization** | | |
| [07 Surrogates](3_optimization/07_surrogates) | Fast models trained on the simulations | Ready |
| [08 Design optimization](3_optimization/08_design_optimization) | Optimizes folded floors and compares them with a standard concrete slab | Ready |
| [09 Life-cycle assessment](3_optimization/09_life_cycle_assessment) | CO₂ and material cost per m² | Ready |
| **4 Experiments** | | |
| [10 Laboratory tests](4_experiments/10_laboratory_tests) | Compares simulations with the load tests | Ready (test data not included) |
| [11 Scans](4_experiments/11_scan_to_simulation) | Turns 3-D scans of built modules into as-built geometry | Ready (scan data not included) |
| **5 Construction** | | |
| [12 Fabrication](5_construction/12_fabrication) | 3-D printed formwork and reinforcement spacers | Ready |
| [13 Assembly on site](5_construction/13_assembly_on_site) | Assembly sequence and bolting | Planned |
| **Platform** | | |
| [14 Workflow](platform/14_workflow_orchestration) | Runs the whole chain with one command and caches each step | Ready |
| [15 Viewer](platform/15_visualization) | Web page to browse every design and simulation in 3-D | Ready |

The benchmark data behind every number above is in [benchmarks](benchmarks). How the code is organised:
[docs/architecture.md](docs/architecture.md).

## Getting started

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e "1_geometry/01_differentiable_geometry[viz,dev,scan]" -e "platform/14_workflow_orchestration[serve,dev]"

# the whole chain on a small example (0h00m37s on an Apple M1 Pro)
python -m wbpipe run config/smoke.yaml
```

Running the tests:

```bash
pytest 1_geometry/01_differentiable_geometry 1_geometry/02_assembly_design
pytest 2_simulation/05_nonlinear_solver/tests        # GPU tests skip without CUDA
pytest 3_optimization/07_surrogates/tests 3_optimization/08_design_optimization/tests 3_optimization/09_life_cycle_assessment/tests
pytest 2_simulation/03_material_calibration 4_experiments/10_laboratory_tests   # tests that need lab data skip
pytest 4_experiments/11_scan_to_simulation 5_construction/12_fabrication
(cd platform/14_workflow_orchestration && pytest)
```

The C++ part of the GPU library:

```bash
cd 2_simulation/06_gpu_numerical_algorithms/gpufem
pip install pybind11 && cmake -S . -B build -DPython_EXECUTABLE=$(which python) && cmake --build build -j && pytest
```

Units are N, mm and MPa throughout.

## License

Copyright © 2026 Carlos G. Gomes. All rights reserved. Published for review only; see [LICENSE](LICENSE).
