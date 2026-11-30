# 02 Assembly design

Give it the size of a slab, a vault or a façade, and it finds the module parameters and module count that fill it. It uses
the module geometry of stage 01; stage 04 meshes the assemblies and stage 12 fabricates them.

## What's in here

| Script | What it does |
|---|---|
| `scripts/assembly_finder.py` | Flat slabs: module parameters, module count and assembly instructions from the overall size |
| `scripts/curved_assembly_finder.py` | Vaults: the module in closed form from the span and the rise |
| `scripts/facade_finder.py`, `scripts/facade_page.py` | Façades with cut modules and window openings, and a page to explore them |
| `scripts/assembly_explorer.py` | Interactive explorer of the assemblies |

## Run it

```bash
pip install -e ../01_differentiable_geometry
pytest                                                                   # 97 tests
python scripts/assembly_finder.py 2400 3000 100 --nx 4 --ny 3 --verify   # a 2400 x 3000 x 100 mm slab
```

## Notes

96 tests pass. One is marked as an expected failure: it predates the bolt constraint and builds a design the bolts do not
fit. Grasshopper/Rhino components are not here yet.
