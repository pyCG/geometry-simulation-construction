# 01 Differentiable geometry

**Status: Available**, code and 278 tests in this folder.

Seven parameters (a, b, c, e_x, e_y, γ, h) define a waterbomb module in closed form. The package builds it in five steps,
ZTM → TM → TMS → TMSE → TMSEB: the folded zero-thickness pattern, its thickness, the slits, the end walls, the bolt holes.

![Structure-aware hexahedral mesh of the WB1.0 module with its supports and loads](../../docs/figures/swept_hex_mesh_wb10.png)

*The WB1.0 module as stage 04 meshes it from this geometry.*

| Feature | Where |
|---|---|
| Closed-form module construction, five module kinds | `waterbomb/symmetric/` |
| Exact parameter derivatives, forward-mode dual numbers | `waterbomb/dual.py`, `waterbomb/symmetric/derivatives.py` |
| Design constraints (bolts, slits, folds) | `waterbomb/symmetric/constraints.py` |
| STEP import of the built WB1.0 prototype, bolt-hole recognition | `WB1.0/step_faces.py` |
| STL and Grasshopper export | `waterbomb/symmetric/api.py` |
| Semi-symmetric family: module construction, vertex-loop closure (numerical and analytical), assembly | `waterbomb/semisymmetric/`, `notebooks/semi_symmetric/` |
| Prototype parameters | `WB1.0/`, `WB2.0/`, `presets/` |

```python
import waterbomb as wb        # wb.compute / wb.plot / wb.export
```

```bash
pip install -e ".[viz,dev]" && pytest
```

**Hands on to:** 02 (modules → assemblies), 04 (solid → mesh).

**Next:** the semi-symmetric geometry is generated from notebook S01 and builds its reference module on import. It becomes a
function with tests, like the symmetric family.
