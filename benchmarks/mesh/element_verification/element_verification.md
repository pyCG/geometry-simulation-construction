# Element verification of fesolver (2026-11-27)

E = 30000 MPa, nu = 0.2; zero eigenvalue: |lambda| < 1e-08 lambda_max; seed 20261127; run time 0h00m53s on arm64 (Python 3.12.9, NumPy 2.5.0).

Expectations (literature): 6 rigid-body modes for every element; Hex20 with 2x2x2 Gauss has 6 spurious zero-energy modes as a single element, none surviving in an assembled patch; Hex20 3x3x3, Hex27 3x3x3 and TET10 4-point have none. The patch tests pass to round-off on straight-edged elements.

## 1. Single elements: shape functions, Jacobian, stiffness

| element | case | PU | lin. parent | quad. parent | quad. physical | map vs corner map | grad compl. | dN FD | det J min (GP) | SJ corners min/mean (nan) | SJ GP min/mean | mesh_quality | sym | zero modes | spurious | min eig/lmax | 1st nonzero/lmax |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TET10 | reference | 4.4e-16 | 2.2e-16 | 1.1e-16 | 4.4e-16 | 2.2e-16 | 6.7e-16 | 2.2e-10 | 1.0000 | 0.707/0.707 (0) | 1.000/1.000 | 0.707 | 5.6e-17 | 6 | 0 | -5.9e-17 | 6.5e-03 |
| TET10 | distorted | 4.4e-16 | 2.2e-16 | 1.1e-16 | 3.3e-16 | 2.2e-16 | 7.8e-16 | 2.3e-10 | 0.9045 | 0.598/0.598 (0) | 0.960/0.960 | 0.598 | 8.4e-17 | 6 | 0 | -6.3e-17 | 3.7e-03 |
| TET10 | curved | 4.4e-16 | 2.2e-16 | 1.1e-16 | 4.0e-02 | 9.6e-02 | 8.9e-16 | 2.2e-10 | 1.1401 | 0.651/0.651 (0) | 0.792/0.895 | 0.651 | 6.2e-17 | 6 | 0 | -1.1e-16 | 6.8e-03 |
| Hex20R | reference | 4.4e-16 | 4.4e-16 | 5.6e-16 | 5.6e-16 | 4.4e-16 | 8.9e-16 | 1.7e-10 | 0.1250 | 1.000/1.000 (0) | 1.000/1.000 | 1.000 | 9.3e-17 | 12 | 6 | -1.4e-16 | 1.3e-02 |
| Hex20R | distorted | 4.4e-16 | 4.4e-16 | 5.0e-16 | 8.5e-03 | 5.6e-16 | 2.0e-15 | 1.7e-10 | 0.1162 | 0.909/0.944 (0) | 0.958/0.972 | 0.909 | 8.5e-17 | 12 | 6 | -1.7e-16 | 8.4e-03 |
| Hex20R | curved | 4.4e-16 | 5.6e-16 | 6.4e-16 | 6.6e-02 | 1.3e-01 | 2.1e-15 | 1.3e-10 | 0.0857 | 0.575/0.804 (0) | 0.793/0.909 | 0.575 | 9.3e-17 | 12 | 6 | -1.5e-16 | 5.5e-03 |
| Hex20 | reference | 4.4e-16 | 4.4e-16 | 6.0e-16 | 6.7e-16 | 4.4e-16 | 1.3e-15 | 1.2e-10 | 0.1250 | 1.000/1.000 (0) | 1.000/1.000 | 1.000 | 7.7e-17 | 6 | 0 | -1.4e-16 | 1.4e-02 |
| Hex20 | distorted | 4.4e-16 | 5.6e-16 | 6.1e-16 | 4.2e-03 | 3.3e-16 | 1.6e-15 | 1.5e-10 | 0.1010 | 0.900/0.962 (0) | 0.947/0.979 | 0.900 | 8.8e-17 | 6 | 0 | -1.1e-16 | 1.0e-02 |
| Hex20 | curved | 4.4e-16 | 3.3e-16 | 5.6e-16 | 1.4e-01 | 1.1e-01 | 2.1e-15 | 1.3e-10 | 0.0979 | 0.656/0.844 (0) | 0.794/0.943 | 0.656 | 9.2e-17 | 6 | 0 | -1.6e-16 | 7.7e-03 |
| Hex20W | reference | 4.4e-16 | 4.4e-16 | 6.1e-16 | 6.2e-02 | 4.4e-16 | 9.7e-16 | 1.4e-10 | 0.0264 | 0.894/0.894 (4) | 0.961/0.961 | 0.894 | 1.7e-16 | 7 | 1 | -9.9e-17 | 1.3e-03 |
| Hex20W | distorted | 4.4e-16 | 4.4e-16 | 7.4e-16 | 7.8e-02 | 4.4e-16 | 1.5e-15 | 1.7e-10 | 0.0227 | 0.808/0.837 (4) | 0.889/0.926 | 0.808 | 1.6e-16 | 6 | 0 | -1.5e-16 | 1.1e-06 |
| Hex20W | curved | 3.3e-16 | 3.3e-16 | 5.8e-16 | 7.2e-02 | 7.4e-02 | 2.1e-15 | 1.8e-10 | 0.0202 | 0.681/0.782 (4) | 0.828/0.926 | 0.681 | 1.6e-16 | 6 | 0 | -8.5e-17 | 2.4e-04 |
| Hex27 | reference | 5.6e-16 | 3.3e-16 | 4.4e-16 | 4.4e-16 | 4.4e-16 | 1.0e-15 | 1.1e-10 | 0.1250 | 1.000/1.000 (0) | 1.000/1.000 | 1.000 | 4.9e-17 | 6 | 0 | -3.1e-17 | 8.8e-03 |
| Hex27 | distorted | 3.3e-16 | 3.3e-16 | 2.2e-16 | 6.7e-16 | 4.4e-16 | 1.2e-15 | 1.4e-10 | 0.1089 | 0.960/0.980 (0) | 0.969/0.985 | 0.960 | 6.9e-17 | 6 | 0 | -4.6e-17 | 7.9e-03 |
| Hex27 | curved | 4.4e-16 | 3.3e-16 | 4.4e-16 | 2.3e-02 | 9.2e-02 | 1.2e-15 | 1.5e-10 | 0.0796 | 0.622/0.857 (0) | 0.855/0.957 | 0.622 | 6.6e-17 | 6 | 0 | -2.8e-16 | 7.3e-03 |
| Hex27W | reference | 4.4e-16 | 2.2e-16 | 3.3e-16 | 7.8e-16 | 4.4e-16 | 8.9e-15 | 1.5e-10 | 0.0141 | 0.894/0.894 (4) | 0.933/0.955 | 0.894 | 1.0e-16 | 6 | 0 | -4.8e-17 | 1.9e-03 |
| Hex27W | distorted | 4.4e-16 | 2.2e-16 | 3.3e-16 | 5.6e-16 | 4.4e-16 | 1.3e-14 | 1.6e-10 | 0.0087 | 0.834/0.891 (4) | 0.857/0.943 | 0.834 | 5.9e-17 | 6 | 0 | -9.0e-17 | 1.3e-03 |
| Hex27W | curved | 4.4e-16 | 3.3e-16 | 3.3e-16 | 3.4e-02 | 9.6e-02 | 1.6e-14 | 1.3e-10 | 0.0099 | 0.523/0.728 (4) | 0.586/0.886 | 0.523 | 5.6e-17 | 6 | 0 | -4.8e-17 | 1.7e-03 |

TET10: the solver takes the affine Jacobian of the four corners (elements.jacobians); isoparametric det J at the Gauss points / affine det J, min: reference 1.0000, distorted 1.0000, curved 0.7546. 'map vs corner map' of a curved element is the mid-node offset, not an error.

## 2. Patches: zero modes and patch tests

| element | patch | elements (wedges) | nodes | det J min | zero modes | spurious (communicable) | sym | disp. test u err | disp. test sigma err | force test u err | force test sigma err | force reaction |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TET10 | lattice2 | 48 (0) | 125 | 0.7232 | 6 | 0 | 6.1e-17 | 5.1e-16 | 5.4e-15 | 1.1e-14 | 9.1e-15 | 4.2e-15 |
| TET10 | plate | 24 (0) | 75 | 0.8124 | 6 | 0 | 6.0e-17 | 2.9e-16 | 4.2e-15 | 7.0e-15 | 6.2e-15 | 2.5e-15 |
| TET10 | strip | 48 (0) | 135 | 0.7359 | 6 | 0 | 5.8e-17 | 3.3e-16 | 4.0e-15 | 1.4e-14 | 1.4e-14 | 3.9e-15 |
| TET10 | row2 | 12 (0) | 45 | 0.8851 | 6 | 0 | 5.8e-17 | 2.2e-16 | 2.0e-15 | 9.5e-15 | 6.4e-15 | 2.6e-15 |
| TET10 | row | 24 (0) | 81 | 0.8688 | 6 | 0 | 6.0e-17 | 2.5e-16 | 2.9e-15 | 5.3e-15 | 1.6e-14 | 4.3e-15 |
| TET10 | row8 | 48 (0) | 153 | 0.7452 | 6 | 0 | 6.0e-17 | 4.7e-16 | 5.0e-15 | 1.3e-13 | 9.9e-14 | 4.3e-14 |
| TET10 | lattice2 curved | 48 (0) | 125 | 0.5943 | 6 | 0 | 6.2e-17 | 1.8e-02 | 5.9e-15 | 1.6e-02 | 2.4e-14 | 8.0e-15 |
| Hex20R | lattice2 | 8 (0) | 81 | 0.1011 | 6 | 0 | 7.9e-17 | 2.0e-15 | 5.0e-15 | 2.4e-14 | 2.0e-14 | 4.8e-15 |
| Hex20R | plate | 4 (0) | 51 | 0.1125 | 6 | 0 | 8.3e-17 | 2.9e-16 | 2.2e-15 | 3.9e-14 | 1.3e-14 | 4.5e-15 |
| Hex20R | strip | 8 (0) | 89 | 0.1045 | 6 | 0 | 8.6e-17 | 7.5e-16 | 2.6e-15 | 3.4e-14 | 2.9e-14 | 5.8e-15 |
| Hex20R | row2 | 2 (0) | 32 | 0.1145 | 9 | 3 | 8.5e-17 | 0.0e+00 | 1.2e-15 | 2.5e-01 | 3.4e-15 | 1.8e-15 |
| Hex20R | row | 4 (0) | 56 | 0.1104 | 11 | 5 | 8.3e-17 | 0.0e+00 | 1.9e-15 | 5.5e+00 | 4.5e-14 | 1.1e-14 |
| Hex20R | row8 | 8 (0) | 104 | 0.1114 | 15 | 9 | 8.8e-17 | 0.0e+00 | 3.6e-15 | 2.2e+01 | 3.1e-13 | 7.9e-14 |
| Hex20R | mh | 7 (0) | 48 | 0.0046 | 6 | 0 | 7.6e-17 | 5.3e-15 | 3.2e-14 | 1.2e-14 | 1.8e-14 | 2.2e-15 |
| Hex20R | lattice2 curved | 8 (0) | 81 | 0.0968 | 6 | 0 | 7.8e-17 | 2.0e-15 | 5.4e-15 | 2.0e-03 | 2.2e-03 | 1.4e-04 |
| Hex20R | mh curved | 7 (0) | 48 | 0.0036 | 6 | 0 | 7.1e-17 | 3.9e-03 | 3.5e-02 | 6.7e-03 | 2.4e-02 | 6.7e-04 |
| Hex20 | lattice2 | 8 (0) | 81 | 0.0987 | 6 | 0 | 7.1e-17 | 2.4e-15 | 1.5e-14 | 1.2e-14 | 3.1e-14 | 3.5e-15 |
| Hex20 | plate | 4 (0) | 51 | 0.1047 | 6 | 0 | 7.6e-17 | 2.9e-16 | 4.0e-15 | 1.3e-14 | 2.7e-14 | 3.1e-15 |
| Hex20 | strip | 8 (0) | 89 | 0.1001 | 6 | 0 | 7.6e-17 | 6.7e-16 | 4.2e-15 | 4.5e-14 | 3.3e-14 | 6.1e-15 |
| Hex20 | row2 | 2 (0) | 32 | 0.1115 | 6 | 0 | 8.0e-17 | 0.0e+00 | 1.9e-15 | 7.5e-15 | 1.3e-14 | 3.3e-15 |
| Hex20 | row | 4 (0) | 56 | 0.1094 | 6 | 0 | 7.1e-17 | 0.0e+00 | 3.6e-15 | 1.1e-14 | 1.7e-14 | 3.6e-15 |
| Hex20 | row8 | 8 (0) | 104 | 0.0991 | 6 | 0 | 7.7e-17 | 0.0e+00 | 1.0e-14 | 1.2e-13 | 1.0e-13 | 1.4e-14 |
| Hex20 | mh | 7 (0) | 48 | 0.0025 | 6 | 0 | 7.3e-17 | 2.4e-15 | 4.1e-14 | 3.1e-14 | 5.4e-14 | 3.8e-15 |
| Hex20 | lattice2 curved | 8 (0) | 81 | 0.0970 | 6 | 0 | 6.9e-17 | 2.3e-15 | 1.2e-14 | 1.8e-14 | 2.8e-14 | 3.2e-15 |
| Hex20 | mh curved | 7 (0) | 48 | 0.0028 | 6 | 0 | 6.8e-17 | 4.0e-15 | 7.7e-14 | 4.1e-14 | 5.9e-14 | 5.6e-15 |
| Hex20W | lattice2 | 16 (16) | 93 | 0.0209 | 6 | 0 | 1.3e-16 | 7.2e-16 | 1.9e-14 | 1.4e-14 | 2.6e-14 | 2.6e-15 |
| Hex20W | plate | 8 (8) | 59 | 0.0221 | 6 | 0 | 1.3e-16 | 2.9e-16 | 7.8e-15 | 1.6e-14 | 1.9e-14 | 2.9e-15 |
| Hex20W | strip | 16 (16) | 101 | 0.0201 | 6 | 0 | 1.4e-16 | 4.2e-16 | 1.0e-14 | 8.9e-14 | 5.5e-14 | 8.1e-15 |
| Hex20W | row2 | 4 (4) | 36 | 0.0245 | 6 | 0 | 1.4e-16 | 0.0e+00 | 6.2e-15 | 1.7e-14 | 2.1e-14 | 4.5e-15 |
| Hex20W | row | 8 (8) | 64 | 0.0224 | 6 | 0 | 1.5e-16 | 0.0e+00 | 1.1e-14 | 2.1e-14 | 6.2e-14 | 9.9e-15 |
| Hex20W | row8 | 16 (16) | 120 | 0.0224 | 6 | 0 | 1.4e-16 | 0.0e+00 | 1.6e-14 | 1.7e-13 | 1.8e-13 | 3.4e-14 |
| Hex20W | fan | 8 (4) | 65 | 0.0092 | 6 | 0 | 1.2e-16 | 1.9e-15 | 1.3e-14 | 2.6e-13 | 9.5e-14 | 1.0e-14 |
| Hex20W | lattice2 curved | 16 (16) | 93 | 0.0164 | 6 | 0 | 1.2e-16 | 3.7e-05 | 3.0e-04 | 4.5e-03 | 1.4e-02 | 4.2e-04 |
| Hex27 | lattice2 | 8 (0) | 125 | 0.0963 | 6 | 0 | 5.4e-17 | 3.6e-16 | 5.6e-15 | 6.5e-14 | 9.9e-14 | 1.2e-14 |
| Hex27 | plate | 4 (0) | 75 | 0.1051 | 6 | 0 | 5.3e-17 | 2.2e-16 | 3.8e-15 | 5.2e-14 | 6.5e-14 | 8.3e-15 |
| Hex27 | strip | 8 (0) | 135 | 0.0977 | 6 | 0 | 6.1e-17 | 4.2e-16 | 4.3e-15 | 2.2e-14 | 6.3e-14 | 7.5e-15 |
| Hex27 | row2 | 2 (0) | 45 | 0.1108 | 6 | 0 | 5.0e-17 | 2.2e-16 | 3.1e-15 | 4.8e-15 | 9.9e-15 | 1.2e-15 |
| Hex27 | row | 4 (0) | 81 | 0.1089 | 6 | 0 | 5.7e-17 | 6.7e-16 | 6.5e-15 | 1.7e-14 | 7.4e-14 | 1.0e-14 |
| Hex27 | row8 | 8 (0) | 153 | 0.1046 | 6 | 0 | 5.6e-17 | 5.7e-16 | 1.4e-14 | 4.5e-14 | 4.6e-14 | 6.3e-15 |
| Hex27 | mh | 7 (0) | 79 | 0.0025 | 6 | 0 | 6.2e-17 | 1.6e-15 | 2.9e-14 | 6.4e-14 | 6.2e-14 | 6.2e-15 |
| Hex27 | lattice2 curved | 8 (0) | 125 | 0.0893 | 6 | 0 | 5.5e-17 | 5.8e-16 | 9.0e-15 | 1.1e-14 | 2.6e-14 | 2.8e-15 |
| Hex27 | mh curved | 7 (0) | 79 | 0.0001 | 6 | 0 | 5.9e-17 | 4.6e-15 | 8.7e-13 | 5.6e-14 | 4.1e-13 | 7.2e-15 |
| Hex27W | lattice2 | 16 (16) | 177 | 0.0103 | 6 | 0 | 7.3e-17 | 2.5e-15 | 7.5e-14 | 3.9e-14 | 1.2e-13 | 1.4e-14 |
| Hex27W | plate | 8 (8) | 105 | 0.0128 | 6 | 0 | 6.9e-17 | 1.3e-15 | 3.6e-14 | 4.3e-14 | 7.4e-14 | 1.2e-14 |
| Hex27W | strip | 16 (16) | 185 | 0.0111 | 6 | 0 | 7.2e-17 | 6.3e-16 | 5.2e-14 | 1.5e-13 | 1.4e-13 | 1.3e-14 |
| Hex27W | row2 | 4 (4) | 60 | 0.0123 | 6 | 0 | 9.8e-17 | 1.1e-15 | 3.3e-14 | 3.9e-14 | 6.4e-14 | 7.3e-15 |
| Hex27W | row | 8 (8) | 110 | 0.0113 | 6 | 0 | 8.1e-17 | 1.0e-15 | 5.0e-14 | 5.7e-14 | 3.3e-13 | 3.5e-14 |
| Hex27W | row8 | 16 (16) | 210 | 0.0111 | 6 | 0 | 6.2e-17 | 9.4e-16 | 9.2e-14 | 1.6e-13 | 5.4e-13 | 5.7e-14 |
| Hex27W | fan | 8 (4) | 107 | 0.0059 | 6 | 0 | 5.5e-17 | 7.1e-16 | 6.4e-14 | 5.1e-13 | 4.2e-13 | 3.4e-14 |
| Hex27W | lattice2 curved | 16 (16) | 177 | 0.0103 | 6 | 0 | 7.6e-17 | 1.3e-15 | 1.1e-13 | 2.2e-13 | 2.9e-13 | 4.2e-14 |

Patches: lattice2 = 2x2x2 lattice, interior and face lattice nodes moved by up to 15 % of h (box faces plane); plate = 2x2x1; strip = 4x1x2; row2 / row / row8 = 2 / 4 / 8 x 1 x 1 (one element in two directions); mh = MacNeal-Harder 7-element cube; fan = 2x2x2 lattice on a triangle whose top row ends in the tip (4 wedges); for the wedge elements lattice2 / plate / row are prism meshes (every quad split into two wedges). curved: the interior mid-edge nodes moved by up to 5 % of h (Hex27 face / body centres follow). Errors are max |error| / max |exact|; force reaction = max reaction at the three held nodes / max nodal load.

## 3. Cantilever L = 500, b = 100, t = 15 mm, mesh 20 x 4 x n_z, tip shear traction

| element | nu | mesh | dofs | w (mm) | w / (EB + Timoshenko) | w / w_ref (Hex27 40x8x4) | solve |
|---|---|---|---|---|---|---|---|
| TET10 | 0.2 | 20x4x1 | 3321 | 4.88812 | 0.9892 | 0.9970 | 0h00m00s (0.11 s) |
| TET10 | 0.2 | 20x4x2 | 5535 | 4.89250 | 0.9901 | 0.9979 | 0h00m00s (0.23 s) |
| Hex20R | 0.2 | 20x4x1 | 2049 | 4.89163 | 0.9899 | 0.9977 | 0h00m00s (0.04 s) |
| Hex20R | 0.2 | 20x4x2 | 3231 | 4.89996 | 0.9916 | 0.9994 | 0h00m00s (0.08 s) |
| Hex20 | 0.2 | 20x4x1 | 2049 | 4.88986 | 0.9896 | 0.9974 | 0h00m00s (0.05 s) |
| Hex20 | 0.2 | 20x4x2 | 3231 | 4.89589 | 0.9908 | 0.9986 | 0h00m00s (0.10 s) |
| Hex20W | 0.2 | 20x4x1 | 2529 | 4.61757 | 0.9345 | 0.9418 | 0h00m00s (0.04 s) |
| Hex20W | 0.2 | 20x4x2 | 3951 | 4.62339 | 0.9356 | 0.9430 | 0h00m00s (0.10 s) |
| Hex27 | 0.2 | 20x4x1 | 3321 | 4.89748 | 0.9911 | 0.9989 | 0h00m00s (0.09 s) |
| Hex27 | 0.2 | 20x4x2 | 5535 | 4.89862 | 0.9913 | 0.9992 | 0h00m00s (0.20 s) |
| Hex27W | 0.2 | 20x4x1 | 5013 | 4.89849 | 0.9913 | 0.9991 | 0h00m00s (0.13 s) |
| Hex27W | 0.2 | 20x4x2 | 8439 | 4.89962 | 0.9915 | 0.9994 | 0h00m00s (0.30 s) |
| Hex27 (ref) | 0.2 | 40x8x4 | 37179 | 4.90272 | 0.9922 | 1.0000 | 0h00m03s (3.29 s) |
| Hex20R (ref) | 0.2 | 40x8x4 | 20283 | 4.90361 | 0.9923 | 1.0002 | 0h00m01s (1.24 s) |
| TET10 | 0.49 | 20x4x1 | 3321 | 4.39379 | 0.8890 | 0.9425 | 0h00m00s (0.10 s) |
| TET10 | 0.49 | 20x4x2 | 5535 | 4.49421 | 0.9093 | 0.9640 | 0h00m00s (0.26 s) |
| Hex20R | 0.49 | 20x4x1 | 2049 | 4.56511 | 0.9237 | 0.9792 | 0h00m00s (0.04 s) |
| Hex20R | 0.49 | 20x4x2 | 3231 | 4.59851 | 0.9304 | 0.9864 | 0h00m00s (0.09 s) |
| Hex20 | 0.49 | 20x4x1 | 2049 | 4.54713 | 0.9201 | 0.9754 | 0h00m00s (0.05 s) |
| Hex20 | 0.49 | 20x4x2 | 3231 | 4.56037 | 0.9227 | 0.9782 | 0h00m00s (0.11 s) |
| Hex20W | 0.49 | 20x4x1 | 2529 | 4.32499 | 0.8751 | 0.9277 | 0h00m00s (0.05 s) |
| Hex20W | 0.49 | 20x4x2 | 3951 | 4.35894 | 0.8820 | 0.9350 | 0h00m00s (0.11 s) |
| Hex27 | 0.49 | 20x4x1 | 3321 | 4.57213 | 0.9251 | 0.9807 | 0h00m00s (0.10 s) |
| Hex27 | 0.49 | 20x4x2 | 5535 | 4.57734 | 0.9262 | 0.9818 | 0h00m00s (0.23 s) |
| Hex27W | 0.49 | 20x4x1 | 5013 | 4.61609 | 0.9340 | 0.9901 | 0h00m00s (0.14 s) |
| Hex27W | 0.49 | 20x4x2 | 8439 | 4.62256 | 0.9353 | 0.9915 | 0h00m00s (0.37 s) |
| Hex27 (ref) | 0.49 | 40x8x4 | 37179 | 4.66205 | 0.9433 | 1.0000 | 0h00m05s (4.88 s) |
| Hex20R (ref) | 0.49 | 40x8x4 | 20283 | 4.68892 | 0.9487 | 1.0058 | 0h00m02s (1.81 s) |

EB + Timoshenko: w = P L^3 / (3 E I) + P L / (kappa G A), kappa = 5/6 (the clamped 3-D plate strip is stiffer by its Poisson constraint at the clamp and the anticlastic width, so the fine-mesh reference is the locking measure).

## 4. Stiffness time per element (M1 CPU, median)

| element | Ke kernel (us / element) | elements per call | global stiffness() (us / element) | mesh elements |
|---|---|---|---|---|
| TET10 | 137.7 | 2000 | 163.1 | 1800 |
| Hex20R | 53.5 | 2000 | 277.1 | 2000 |
| Hex20 | 178.3 | 2000 | 404.5 | 2000 |
| Hex20W | 52.4 | 2000 | 197.1 | 2000 |
| Hex27 | 287.2 | 2000 | 813.8 | 2000 |
| Hex27W | 280.0 | 2000 | 647.0 | 2000 |

Ke kernel: hex20/hex27.element_stiffness (Hex) and the inner loop of elements.stiffness (TET10, local helper tet10_ke); global: the solver's stiffness() with its sparse assembly.

## 5. Gates

- FAIL: Hex20R row2: 3 communicable spurious zero modes (K singular: its patch tests are not evaluated)
- FAIL: Hex20R row: 5 communicable spurious zero modes (K singular: its patch tests are not evaluated)
- FAIL: Hex20R row8: 9 communicable spurious zero modes (K singular: its patch tests are not evaluated)
