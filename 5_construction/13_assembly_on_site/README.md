# 13 Assembly on site

**Status: Planned**

This stage will give the assembly sequence and the bolting of the modules into slabs, vaults and façades, and the
tolerance budget and clearance rule that come from the scanned deviations. It has no code of its own yet.

What other stages already provide:

| Part | Where |
|---|---|
| Where every module of an assembly goes: an instruction list `[ref, new, quadrant, type]`, with each neighbour placed by a rigid motion about a shared corner (an involution); rectangles of n_x × n_y units | `1_geometry/01_differentiable_geometry/waterbomb/symmetric/assembly_instructions.py` (`AssemblyInstructions`, `rectangle_instructions`, `lattice_pieces`) |
| Bolt axes and solid bolts of every connection of an instruction assembly | `1_geometry/01_differentiable_geometry/waterbomb/symmetric/bolts.py` |
| Assemblies that fit a given footprint (flat and curved) | `1_geometry/02_assembly_design` |
| Virtual assembly of scanned modules: the gap of every joint, split into position and thickness of the two facets; slabs of scanned modules | `4_experiments/11_scan_to_simulation/WB2-LC3/scripts/scan_assembly.py` |

These place the modules and check whether the as-built modules fit together. They do not give the order of assembly
on site or the work steps.

**Takes from:** 02 (assembly), 11 (joint gaps of the scanned modules), 12 (modules). **Hands on to:** the built structure.
