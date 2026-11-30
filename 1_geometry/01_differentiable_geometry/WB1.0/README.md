# WB1.0 parameters

`WB1.0.stp` is the WB1.0 module as modelled in Rhino 8 (24 Oct 2026): the concrete module, the four
compensation pads and the web. `step_faces.py` reads it with gmsh into `wb10_faces.json` (every face as a
polygon in the module frame, the bolt holes as axes), `analyse_wb10.py` reads the parameters off the lower
facets and writes `wb10_parameters.json`. The lower facets are the design surface: they meet along the crease
lines, the 15 mm of the sheet lie above them normal to every facet (not extruded in z as the package does),
the 8 mm pads sit on the four lateral quads and the web stands in the valley, both on the upper side.

| parameter | value | read from |
|---|---|---|
| a | 250.0 mm | ridge V to M less e_x |
| b | 403.75 mm | distance centre to H, the middle of the outer edge (y_folded 380.65, z_folded 134.61) |
| c | 161.25 mm | diagonal valley fold C_i to V |
| e_x, e_y | 71.5, 0 mm | half the central crease, the crease has no width |
| gamma | 0.583 rad (33.4 deg) | the fold C_i to V against the vertical, the package's convention |
| h | 15.0 mm | normal distance of the parallel faces of a facet |
| t_pad | 8.0 mm | the pads on the lateral quads |
| web | 309.8 x 15 mm, from the valley at z 15.9 to the ridge at 150.5 | the bar in the plane y = 0 |
| L_x, L_y, L_z | 963.5, 761.3 (771.3 over the upper corners), 149.6 mm | design surface |

The paper's table (fabricated module, Fig. "fabricated-modules-1") gives gamma = 39.1 deg: that is the
dihedral angle at the mountain ridge, twice the 19.5 deg inclination of the lateral quads (38.96 deg here),
not the package's gamma. With the package's gamma of 0.583 the module obeys the flat rule exactly,
z_folded = c cos gamma = 134.6 (theta = -0.00007 rad), and `WaterbombModule(a=250, b=403.75, c=161.25,
e_x=71.5, gamma=0.583, h=15)` reproduces the design surface to 0.1 mm (963.5 x 761.3 x 149.6); the preset
`../presets/WB1.0.json` carries these values since 24 Oct 2026.

Bolt holes, d 12.3 mm (the modelled openings), four per quarter, centres on the design surface of the
upper-right quarter:

| hole | facet | centre (x, y, z) | distances in the facet |
|---|---|---|---|
| A | top trapezoid | (102.4, 108.8, 38.5) | 115.4 from the central crease, 34.5 from the diagonal fold |
| B | top trapezoid | (181.0, 333.5, 118.0) | 50.0 from the outer edge, 93.2 from the diagonal fold |
| C | lateral quad | (353.2, 108.8, 96.2) | 115.4 from the ridge, 103.3 from the diagonal fold |
| D | lateral quad | (431.8, 333.5, 16.7) | 50.0 from the outer edge and 50.0 from the module end |

The diagonal neighbour is the module turned by 180 deg about z and shifted by s = (534.1, 450.0, 0): then its
holes B and A fall on the axes of C and D of this module, the two design surfaces h + t_pad = 23 mm apart
along the facet normal, so the neighbour's top trapezoid rests on this module's lateral quad over its pad,
and the assembly is flat (s_z = 0 to 0.1 mm). Module pitch therefore 1068.2 along x and 900.0 along y.

Drawing: `../../90_Papers/01_JP_Design/nc_review/make_module.py` -> `module_wb10.pdf/.svg/.png`.
