# 02 Assembly design

**Status: Available**, code and 97 tests in this folder (96 pass; one is marked as an expected failure: it was written before the bolt constraint and builds a design the bolts do not fit).

Finds the module parameters and the module count that fill a given footprint, as a flat slab, a curved vault or a façade.

| Script | What it does |
|---|---|
| `scripts/assembly_finder.py` | Flat slabs: footprint → module lattice, assembly instructions |
| `scripts/curved_assembly_finder.py` | Vaults: closed-form backward process from span and rise |
| `scripts/facade_finder.py`, `scripts/facade_page.py` | Façades: cut modules, window openings, a page to explore them |
| `scripts/assembly_explorer.py` | Interactive explorer of the assemblies |

```bash
pytest          # needs stage 01 installed: pip install -e ../01_differentiable_geometry
```

**Takes from:** 01 (module geometry). **Hands on to:** 04 (assembly meshes), 12 (fabrication).

**Next:** the Grasshopper/Rhino components (being added).
