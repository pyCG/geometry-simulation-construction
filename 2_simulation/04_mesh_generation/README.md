# 04 Mesh generation

**Status: Available**, inside the solver package of stage 05.

![Structure-aware hexahedral mesh of the WB1.0 module](../../docs/figures/hex_mesh_wb10.png)

*Swept Hex20R mesh of the WB1.0 module, 20 mm elements, two layers through the thickness: 6,616 elements.*

Meshes built from the closed-form geometry of stage 01, not from a CAD file: every facet is swept through the plate
thickness, so the elements follow the folds.

| Part | Where |
|---|---|
| Swept hexahedral mesher (Hex20R, Hex20W, Hex27) and TET10 cut from the same columns | `../05_nonlinear_solver/fesolver/swept_mesh.py` |
| Tailored meshes for the waterbomb structure | `../05_nonlinear_solver/fesolver/tailored_mesh.py` |
| Conforming node-to-node assembly meshes | `../05_nonlinear_solver/fesolver/conforming_mesh.py` |
| Element quality (scaled Jacobian) | `../05_nonlinear_solver/fesolver/mesh_quality.py` |
| Overlap check between bodies | `swept_mesh.check_overlap` |

**Takes from:** 01, 02 (solids), 11 (as-built geometry). **Hands on to:** 05 (mesh).
