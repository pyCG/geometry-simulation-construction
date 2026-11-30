# WB2.0 parameters

`wb20_parameters.json` holds the WB2.0 module.

| Parameter | Value |
|---|---|
| a | 120 mm |
| b | 330 mm |
| c | 80 mm |
| gamma | 0.524 rad (30.02 deg) |
| e_x, e_y | 40, 20 mm |
| h | 15 mm |

These match design point `DP-SERIES` in `../inputs/symmetric_inputs.json`, so `WaterbombModule(**module_inputs("DP-SERIES"))`
builds the same module. The 2 x 3 demonstrator uses this design point too.

## Bolts

M10 bolts, d_b 10 mm, placed as in the Rhino reference model. The two bolts of a quarter have different offsets, so each
gets its own `bolt_config` entry: [reference node, TMSE facet, sign, e_b, d_1, d_2].

| Bolt | Corner | e_b | d_1 | d_2 | Centre in the upper-right quarter (module frame) |
|---|---|---|---|---|---|
| 1, plate VII | node 23, facet 13 | 36 | 67.146 | 14.000 | (216.01, 311.67, 21.64) mm |
| 2, plate IV | node 31, facet 3 | 36 | 10.850 | 31.007 | (92.99, 366.72, 74.42) mm |

The neighbour's bolts sit at (50.00, 120.85, 21.65) and (173.02, 65.81, 74.43) mm. The 16 openings of the reference model
(Ø18, placeholders for fabrication) lie on these axes within 0.004 mm, and `TMSEB.check_bolts` passes. `DP-SERIES` still
has the older layout (e_b 36, d_1 31, d_2 14 for both bolts).

## Derived values

| Quantity | Value |
|---|---|
| flat rule c_flat = a (1 - sin gamma) / cos^2 gamma | 79.98 mm |
| dihedral angle theta | -0.0001 rad (c is 0.02 mm above the flat rule) |
| spacing S_x, S_y to the diagonal neighbour | 266.01, 432.52 mm |
| placement of the neighbour on quadrant 1 | R_1 = R_x(theta) S_z, s_1 = (266.01, 432.52, -0.02) mm |
| 2 x 3 demonstrator L^A (assembly finder) | 1064 x 2595 x 84 mm |
