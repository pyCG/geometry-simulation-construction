# Presets of the module page

Each JSON file here is a saved state of the module page (`../waterbomb/symmetric/module_page.py`, served by
`python -m waterbomb.symmetric.module_page`): its sliders, switches and text fields. Lengths in mm, angles in rad.

- `WB2.0.json` comes from `../WB2.0/wb20_parameters.json`: 2 x 3 modules with M10 bolts.
- `WB1.0.json` is the module read from `../WB1.0/WB1.0.stp` (see `../WB1.0/README.md`), 2 x 2 modules. It uses stage
  TMSB, the slit module with bolt holes but no end walls. Two M10 bolts per quarter sit in 12.3 mm openings at the
  measured holes A and B (bolt_config `[[4, 3, 1, 34.0, 0.62, 95.75], [4, 3, 1, 34.0, 69.592, 376.087]]`, to 0.02 mm).

"add preset" on the page saves the current inputs here as `<name>.json`, replacing a file of the same name. Hand-edited
files work too. The two files above are only rewritten when missing, so your edits are kept.

## Notes

- The WB1.0 bolts on the lateral quad come from the package's neighbour, which has no 8 mm pads, so they sit about 36 mm
  from the measured holes C and D.
- An earlier FE job, wb_1_test, ran with gamma 0.687 and c 161.
