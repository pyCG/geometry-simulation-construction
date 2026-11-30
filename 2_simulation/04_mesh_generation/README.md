# 04 Mesh generation

Meshes built from the closed-form geometry of stage 01, not from a CAD file. Each facet is swept through the plate
thickness, so the elements follow the folds. The code lives in the solver package of stage 05.

![Swept hexahedral mesh of the WB1.0 module](../../docs/figures/hex_mesh_wb10.png)

*Swept Hex20R mesh of the WB1.0 module, 20 mm elements, two layers through the thickness: 6,616 elements.*

It meshes modules (stage 01), assemblies (stage 02) and scanned as-built geometry (stage 11) for the solver of stage 05.

## What's in here

All in `../05_nonlinear_solver/fesolver/`:

| File | What it does |
|---|---|
| `swept_mesh.py` | The swept mesher: Hex20R, Hex20W, Hex27, and TET10 cut from the same columns. Refuses overlapping bodies |
| `tailored_mesh.py` | Mesh settings derived from the module itself |
| `conforming_mesh.py` | Assembly meshes that match node for node across the contact faces |
| `param_mesh.py` | One mesh connectivity for a range of designs, with nodes moving with the parameters |
| `mesh_quality.py` | Element quality (scaled Jacobian) |

## Run it

The mesher runs inside every solver case. To test it:

```bash
cd ../05_nonlinear_solver
pytest tests/test_swept_mesh.py tests/test_conforming_mesh.py tests/test_tailored_mesh.py tests/test_param_mesh.py
```

Benchmarks: [`benchmarks/mesh`](../../benchmarks/mesh).
