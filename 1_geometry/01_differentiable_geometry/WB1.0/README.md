# WB1.0 parameters

`WB1.0.stp` is the WB1.0 module as modelled in Rhino 8, with its four compensation pads and the web. `step_faces.py` reads
it with gmsh into `wb10_faces.json`, and `analyse_wb10.py` reads the parameters off the lower facets into
`wb10_parameters.json`.

The lower facets are the design surface. The 15 mm sheet lies above them, normal to each facet (the package extrudes in z
instead). The 8 mm pads sit on the four lateral quads, and the web stands in the valley.

| Parameter | Value | Read from |
|---|---|---|
| a | 250.0 mm | ridge V to M, minus e_x |
| b | 403.75 mm | centre to H, the middle of the outer edge (y_folded 380.65, z_folded 134.61) |
| c | 161.25 mm | diagonal valley fold C_i to V |
| e_x, e_y | 71.5, 0 mm | half the central crease; the crease has no width |
| gamma | 0.583 rad (33.4 deg) | fold C_i to V against the vertical |
| h | 15.0 mm | thickness of a facet |
| t_pad | 8.0 mm | pads on the lateral quads |
| web | 309.8 x 15 mm, from the valley at z 15.9 to the ridge at 150.5 | the bar in the plane y = 0 |
| L_x, L_y, L_z | 963.5, 761.3 (771.3 over the upper corners), 149.6 mm | design surface |

`WaterbombModule(a=250, b=403.75, c=161.25, e_x=71.5, gamma=0.583, h=15)` reproduces the design surface to 0.1 mm, and
the module is flat (theta = -0.00007 rad). `../presets/WB1.0.json` uses these values.

The paper gives gamma = 39.1 deg for the fabricated module. That is another angle: the dihedral angle at the ridge, twice
the 19.5 deg slope of the lateral quads (38.96 deg here).

## Bolt holes

Four holes per quarter, 12.3 mm diameter. Centres on the design surface of the upper-right quarter:

| Hole | Facet | Centre (x, y, z) | Distances in the facet |
|---|---|---|---|
| A | top trapezoid | (102.4, 108.8, 38.5) | 115.4 from the central crease, 34.5 from the diagonal fold |
| B | top trapezoid | (181.0, 333.5, 118.0) | 50.0 from the outer edge, 93.2 from the diagonal fold |
| C | lateral quad | (353.2, 108.8, 96.2) | 115.4 from the ridge, 103.3 from the diagonal fold |
| D | lateral quad | (431.8, 333.5, 16.7) | 50.0 from the outer edge and 50.0 from the module end |

The diagonal neighbour is this module turned 180 deg about z and shifted by s = (534.1, 450.0, 0). Its holes B and A then
line up with C and D here, with the two design surfaces h + t_pad = 23 mm apart. The assembly stays flat (s_z = 0 to
0.1 mm), and the module pitch is 1068.2 mm along x and 900.0 mm along y.
