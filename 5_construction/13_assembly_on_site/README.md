# 13 Assembly on site

Planned. This stage will give the order in which modules are bolted into slabs, vaults and façades on site, and a
tolerance budget and clearance rule based on the deviations measured in the scans. It has no code yet.

Parts that already exist elsewhere:

- [`assembly_instructions.py`](../../1_geometry/01_differentiable_geometry/waterbomb/symmetric/assembly_instructions.py) and
  [`bolts.py`](../../1_geometry/01_differentiable_geometry/waterbomb/symmetric/bolts.py) in stage 01 place every module of
  an assembly and its bolts.
- [Stage 02](../../1_geometry/02_assembly_design) finds assemblies that fit a given footprint.
- [`scan_assembly.py`](../../4_experiments/11_scan_to_simulation/WB2-LC3/scripts/scan_assembly.py) in stage 11 measures the
  joint gaps between scanned modules.
