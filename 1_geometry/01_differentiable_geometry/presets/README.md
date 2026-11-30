# Presets of the module page

One JSON file per preset of `notebooks/module_page.ipynb` (`waterbomb/symmetric/module_page.py`): the sliders
(a, b, c, gamma, e_x, e_y, h, n_x, n_y, d_b, e_b, d1, d2, gamma_map, l_x, l_y, c_reinf, z_m), the switches
(stage, scope, flat_rule, mapping, flat, centroids, rovings, bolts) and the texts (bolt_config, bolt, name).
Lengths in mm, angles in rad.

- `WB2.0.json` from `../WB2.0/wb20_parameters.json` (M10 bolts per bolt, 2 x 3 modules, TMSEB).
- `WB1.0.json` the WB1.0 module read off `../WB1.0/WB1.0.stp` (24 Oct 2026, `../WB1.0/README.md`): a 250, b 403.75,
  c 161.25, gamma 0.583 (33.4 deg, the package's fold angle; the paper's 39.1 deg is the ridge dihedral), e_x 71.5,
  e_y 0, h 15, 2 x 2, slit modules; flat (theta 0), 963.5 x 761.3 x 149.6. The FE job wb_1_test of 7 Oct 2026
  ran with gamma 0.687, c 161. Since 19 Nov 2026 with its bolt openings: stage TMSB (the slit module with bolts),
  M10 in 12.3 mm openings, two bolts a quarter on the top trapezoid at the measured holes A and B (bolt_config
  `[[4, 3, 1, 34.0, 0.62, 95.75], [4, 3, 1, 34.0, 69.592, 376.087]]`, to 0.02 mm). Their partners on the lateral quad
  come from the package's neighbour, which has no 8 mm pads: about 36 mm from the measured C and D of
  `../WB1.0/README.md`.

The page lists every file of this folder, WB2.0 and WB1.0 first. "add preset" on the page writes the current inputs as
`<name>.json` here (a file of the same name is replaced). A file copied or edited by hand works the same way.
The two files above are written only when they are missing, so an edited WB2.0.json stays as it is.
