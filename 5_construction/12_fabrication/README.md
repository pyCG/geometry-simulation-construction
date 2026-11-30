# 12 Fabrication

**Status: Available**, code and 7 tests in this folder.

Two things are needed to cast a folded module: the 3-D printed formwork and the spacers that hold the textile
reinforcement at its layer while the concrete is cast. Both are rules on the closed-form module of stage 01, so every
module of the module page gets its own formwork and spacers. The formwork rules were written from the hand-made
Rhino formwork of WB 2.0 that was used in the casting campaign.

| Part | Where |
|---|---|
| Casting formwork: lower and upper moulds, side parts, slit parts, flanges, legs and clamp bars, built by CSG (manifold3d). M5 bolts into heat-set inserts, a bolt spacing rule, the tolerance `dz` of the upper mould per facet. The cast module (`module_solid`), STL per part | `scripts/formwork.py` (`FormworkDesign`, `build`, `module_solid`, `export_stl`) |
| Printability per part (fit on the bed, bridges, overhangs, PLA mass), bolt list, demoulding check (each removal step moved in steps up to 300 mm, overlaps measured pair by pair) | `formwork.part_table`, `bolt_table`, `demould_check` |
| Formwork page (three.js, exploded view, section planes) and panel (ipywidgets sliders over the page) | `scripts/formwork_page.py`, `scripts/formwork_panel.py`, `scripts/formwork_steps.py`, `notebooks/formwork.ipynb` |
| Robustness of the rules: one parameter at a time over its valid range, every design built and checked (demoulding, overlaps, closure, bed) | `scripts/formwork_sweep.py` |
| Textile spacer: two concave cones base to base on the facet normal, the textile clamped between them, a split pin that clicks into a socket. Thickness from the facet, `t = (h - dz) abs(n_z)`. Open frame or solid, printable without support (`a_p`), facet names engraved. Checks refuse a spacer whose click or marks do not fit | `scripts/textile_clip.py` (`TextileClip`, `Textile`, `facet_thickness`, `place_clips`, `print_table`, `volume_table`) |
| The spacers of a module: one per facet thickness, placed at every 8th mesh opening of the folded textile, with their count; the click chosen automatically; STL of pin and socket | `scripts/spacer_page.py` (`derive`, `auto_click`, `spacer_set`, `set_stl_files`), `notebooks/spacers.ipynb` |
| Spacer page (three.js view, dimensioned section, checks) in a notebook (anywidget) or a browser (FastAPI) | `scripts/spacer_page.py` (`SpacerPage`, `serve`) |
| Tables and figures of the spacer derivation | `scripts/clip_steps.py`, `docs/spacers_derivation.md` |

Stage 01 also has a smaller formwork module, `waterbomb/symmetric/formwork.py`: a sliding core for the slit. The
formwork here is the full casting formwork, and the scan comparison of stage 11 uses its cast module as the reference.

## Run it

```bash
pip install -e "../../1_geometry/01_differentiable_geometry[viz,atena]"
pip install trimesh manifold3d rtree pandas scipy fastapi uvicorn anywidget ipywidgets pytest
pytest tests/                          # 7 tests, about 10 s
python scripts/spacer_page.py          # the spacer page, http://127.0.0.1:8766/
```

The STL files are written to `outputs/` (not in the repository). The tests run on WB 2.0 and write only to a
temporary folder. They check:

- the facet thicknesses: 14.67 mm on IV and VII, 7.34 on V and VI, 11.73 on VII with `dz = 3`;
- the standard spacer set: 48, 16 and 24 spacers per module, none on I to III;
- every spacer piece is a closed single volume, and its STL is written;
- the spacer page builds without a server;
- every formwork part is closed, in one piece and fits the print bed;
- the four demoulding steps are free.

The tests were added with this port; the PhD folder had none.

Not in this repository: the Grasshopper definition of the spacers (its component reads a local path), the Rhino
reference formwork, the textile data sheets, the casting plan and the build files of the derivation.

**Takes from:** 01 (module geometry, facet normals, the folded textile grid), 02 (assemblies), 08 (the chosen design).
**Hands on to:** 10 and 11 (cast modules; 11 compares every scan with `module_solid`), 13 (modules to assemble).
