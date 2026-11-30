# WB2.0 parameters

`wb20_parameters.json` holds the parameters of the WB2.0 module, written on 13 Oct 2026.

| parameter | value |
|---|---|
| a | 120 mm |
| b | 330 mm |
| c | 80 mm |
| gamma | 0.524 rad (30.02 deg) |
| e_x, e_y | 40, 20 mm |
| h | 15 mm |

The seven values equal the design point `DP-SERIES` of `../inputs/symmetric_inputs.json`, so
`WaterbombModule(**module_inputs("DP-SERIES"))` builds this module in every notebook. The 2 x 3 demonstrator
assembly is taken from the same design point.

Bolts (16 Oct 2026): M10, d_b 10 mm, at the positions of `../GH-Rhino/WB2.0-Reference.3dm`. The two bolts of a
quarter have their own offsets, so the layout is per bolt, the long form [reference node, TMSE facet, sign, e_b,
d_1, d_2] of `bolt_config`:

| bolt | corner | e_b | d_1 | d_2 | centre in the upper-right quarter (module frame) |
|---|---|---|---|---|---|
| 1, plate VII | node 23, facet 13 | 36 | 67.146 | 14.000 | (216.01, 311.67, 21.64) mm |
| 2, plate IV | node 31, facet 3 | 36 | 10.850 | 31.007 | (92.99, 366.72, 74.42) mm |

The neighbour's bolts follow by the flap map, at (50.00, 120.85, 21.65) and (173.02, 65.81, 74.43) mm. Both
corners are right angles, so the geometry fixes e_b + d_1 and e_b + d_2 only, and e_b keeps 36 mm. The 16
openings of the reference (Ø18, the placeholders of the fabrication) lie on these axes within 0.004 mm, and
`TMSEB.check_bolts` passes. `DP-SERIES` keeps the earlier layout (e_b 36, d_1 31, d_2 14 for both bolts).

`../outputs/folding_table/folding_table.pdf` and `.csv` are the folding table drawings of this module (two A3
sheets: flat state with the module and bolt tables, centroids with the isometric of both states) and their points.

Derived values from the package (venv, 13 Oct 2026):

| quantity | value |
|---|---|
| flat rule c_flat = a (1 - sin gamma) / cos^2 gamma | 79.98 mm |
| dihedral angle theta | -0.0001 rad (c is 0.02 mm above the flat rule) |
| module spacing S_x, S_y (centre of module i to centre of its diagonal neighbour j) | 266.01, 432.52 mm |
| placement of the neighbour on quadrant 1 | R_1 = R_x(theta) S_z, s_1 = (266.01, 432.52, -0.02) mm |
| 2 x 3 demonstrator L^A (assembly finder) | 1064 x 2595 x 84 mm |

Grasshopper: `../GH-Rhino/make_gh.py` reads this file for the slider defaults of the forward group and the panels
bolt_config and bolt_size, and `python make_gh.py --update --set-wb20` sets them in the saved definition without
touching the other sliders. The HTML page `../notebooks/module_page.ipynb` starts from this file as well. The forward component's output `placements` lists R_k and s_k of every
piece of the assembly (see `../GH-Rhino/GH_Rhino_setup_guide.pdf`).
