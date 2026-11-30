# 01 Differentiable geometry

The `waterbomb` Python package. Seven parameters (a, b, c, e_x, e_y, γ, h) define a waterbomb module, and the package
builds its solid in closed form, with exact derivatives with respect to each parameter.

![Swept hexahedral mesh of the WB1.0 module with its supports and loads](../../docs/figures/hex_mesh_wb10.png)

*The WB1.0 module as stage 04 meshes it from this geometry.*

The module is built in five steps: the folded pattern with zero thickness (ZTM), then the plate thickness (TM), the slits
(TMS), the end walls (TMSE) and the bolt holes (TMSEB). Stage 02 assembles these modules and stage 04 meshes them.

## What's in here

| Path | What it is |
|---|---|
| `waterbomb/symmetric/` | Module construction, design constraints, STL and Grasshopper export |
| `waterbomb/dual.py`, `waterbomb/symmetric/derivatives.py` | Exact derivatives with forward-mode dual numbers |
| `waterbomb/semisymmetric/`, `notebooks/semi_symmetric/` | A second, semi-symmetric module family |
| `WB1.0/`, `WB2.0/`, `presets/` | Parameters of the two built prototypes |
| `tests/` | 278 tests |

## Run it

```bash
pip install -e ".[viz,dev]"
pytest
```

```python
from waterbomb import WaterbombModule

wb = WaterbombModule(a=250, b=403.75, c=161.25, e_x=71.5, gamma=0.583, h=15)   # WB1.0, mm
wb.compute.all()      # all five steps; wb.plot.* draws them, wb.export.* writes STL and Grasshopper data
```

## Notes

The semi-symmetric geometry is still generated from notebook S01 and builds its reference module on import. It will become
a tested function like the symmetric family.
