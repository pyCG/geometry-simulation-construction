# Spacers for the textile of the WB 2.0 formwork, the derivation

The textile of a module has to stay at the height of its reinforcement layer in every facet while the concrete is cast. The spacer that holds it there is a clip of two cones standing base to base on the facet normal. The lower cone touches the formwork face with its point, the upper one touches the upper formwork the same way, and the two bases clamp the textile. A split pin on the lower piece passes through a mesh opening of the textile and clicks into a socket of the upper piece, so the clip closes by hand once the textile lies on the pins and stays in the concrete. The cone is concave, its generatrix a circular arc bowed towards the axis that runs tangentially into the tip circle of diameter $w_a$, so it touches the formwork in one point. The pyramid (`shape="pyramid"`) ends in its apex.

Each cone is an open frame. A ring at its base bears on the four rovings around the mesh opening, four ribs run along the surface at 45° to the axes, a solid tip carries the point, and on the axis the pin continues to the tip of the lower cone and the housing of the socket stands in the upper one. The concrete fills the cones through the bore of the ring and the windows between the ribs. The two sectors across the warp direction stay closed as plates and carry the names of the facets the clip belongs to, engraved as Roman numerals.

Code in `scripts/`: `textile_clip.py` the geometry, `spacer_page.py` the page and the lengths that depend on its inputs, `clip_steps.py` the steps of this notebook. The figures of this page are in `docs/figures/`, the STL files are written to `outputs/`; the Grasshopper definition and the textile data sheets are not in this repository. All lengths in mm.

## 1. The page

The page is `notebooks/spacers.ipynb` (`scripts/spacer_page.py`).

The page builds the spacers of a module from a few inputs. The module is a preset of the module page, WB 2.0, WB 1.0 or one saved from the page, or the sliders $a$, $b$, $c$, $\gamma$, $e_x$, $e_y$, $h$ and the stage, and its facets give the thickness of each spacer. The spacer of a facet takes the tolerance $d_z$ of the upper formwork of VII, the base diameter $w_c$, the shape, the switches "printable without support" and "marks", and the six lengths of the click. With "auto click" the click is the one of the standard spacers of WB 2.0 whose thickness is nearest to $t$ and that builds (`spacer_page.auto_click`), so every module gets a working spacer, and on WB 2.0 these are its standard spacers. The page shows the plan of a quarter of the module with its facets, their numbers I to VII, their thickness and the spacers on them, the two pieces, the section, the checks and the table of the spacers the module needs, one per thickness of the facets that take spacers and the spacers of VII with $d_z$, with their number on the module. A row of the table shows its spacer.

| input | the click |
|---|---|
| $d_p$ | pin diameter |
| $u$ | undercut of the hook head per side, the tooth |
| $l_h$ | lead-in of the head, the triangle that does the click |
| $t_l$ | lip of the socket, the hooks catch behind it |
| $c_l$ | radial clearance of the pin in the hole |
| $p$ | axial play of the head in the cavity |

Every other length depends on these (`spacer_page.derive`).

| derived | rule |
|---|---|
| $t$, $z_t$ | $t = (h - d_z)\,\lvert n_z\rvert$ of the facet, $d_z$ on VII only, and $z_t = \tfrac{h}{2}\,\lvert n_z\rvert$, the textile at the layer |
| $h_1$, $h_2$ | $h_1 = z_t - t_x/2$ under the textile and $h_2 = t - z_t - t_x/2$ over it, with the measured grid height $t_x = 1.3$ |
| $t_{tip} = w_a$ | $\min(1.5,\ h_1/3)$, the solid tip and the rounded point |
| $b_z$ | $\min(0.8,\ h_1/5)$, the ring |
| $w_{min}$ | $h_2/6$ between 0.6 and 0.8, the wall around the cavity |
| $s_p$, $l_s$ | $s_p = d_p/2$, two hooks as thick as the slot is wide, and $l_s = h_1 - t_{tip}$ down to 0.1 mm, the hooks as long as the core allows |
| marks | the facets of the same $t$, glyphs 3 mm high, 2.5 mm over a cone under 3.5 mm |
| $c_c$ | 0.03 where the socket cavity leaves room, else the straight cone |
| $\alpha_p$ | 30° with "printable without support", else 0 (Sec. 8) |

The textile (3200 tex warp, 800 tex weft, measured strands) and the frame members ($w_e = 1.2$, $w_b = 3.4$) stay fixed. "STL of the spacer" saves the two pieces of the spacer on the page as `outputs/stl/page_*.stl`, and "STL of the spacers of the module" every spacer of the table in `outputs/stl/<preset>/`.

## 2. Effective thickness of the facets

The thick module is the vertical extrusion of the zero-thickness facets by $h$ (`TM.py`), so a facet with unit normal $\mathbf{n}$ is

$$t = h\,|n_z|$$

thick in its normal direction, and the reinforcement layer at the vertical height $h/2$ lies $z_t = \tfrac{h}{2}\,|n_z|$ above the formwork face, in the mid-plane. The upper formwork of VII lies $d_z = 3$ mm lower, the tolerance of the casting, so VII is $t = (h - d_z)\,|n_z| = 11.73$ mm thick with the textile still at the layer, 7.33 mm above the formwork face and 4.40 mm under the free face. The facets are the seven of the upper-right quarter, numbered I to VII as in the assembly finder. The slits of the TMSE change the outline of IV and VI but not their planes.

Table: `steps.facet_table()` in `scripts/clip_steps.py`.

Where the seven thicknesses are. The facets are coloured on the upper face of the module and in the plan of the quarter. The vertical extrusion keeps $h$ along $z$ on every facet, so the slab is thinner across its slope, $t = h\cos\varphi$, 14.67 mm on the 12° facets IV and VII and 7.34 mm on the 61° facets V and VI.

![steps.facets_figure()](figures/textile_clip_facets.png)

Three clip sizes are in use. Facet IV is 14.67 mm thick, VII 11.73 mm with the tolerance, and the triangular facets V and VI at the ridge 7.34 mm. The strips I, II and III are $e_y = 20$ mm wide, narrower than a clip base, and get no clip.

## 3. The textile

The grid of `compute_TMSE_LR` has the warp rovings along $y$ spaced $l_x = 12.7$ mm apart and the weft rovings along $x$ spaced $l_y = 12.7$ mm, the weft layer over the warp layer. The WB 2.0 textile is 3200 tex in the warp and 800 tex in the weft. The fineness gives the fibre cross-section of a roving, $A_f = \text{tex} / (1000\,\rho_f)$ with $\rho_f = 1.78$ g/cm³ (SIGRAFIL C30 1.8, Tenax STS40 1.77), 1.80 mm² for 3200 tex and 0.45 mm² for 800 tex. The size of the impregnated strand comes from the two solidian GRID data sheets in `references/` (v2411, 11 Nov 2024), the only measured strand geometry I found.

| data sheet | fibre area per strand | strand width 0° / 90° | strand height 0° / 90° | nominal composite area | grid height |
|---|---|---|---|---|---|
| GRID Q85-CCE-21, 3300 tex at 21 mm | 1.81 mm² | 3.4 / 4.2 mm | 1.8 / 1.5 mm | 4.4 mm² | 2.1 mm |
| GRID Q95-CCE-38, 3.62 mm² at 38 mm | 3.62 mm² | 4.8 / 5.5 mm | 2.6 / 2.5 mm | 8.8 mm² | 3.3 mm |

Four constants describe both sheets. The fibre volume fraction of the strand $V_f = A_f / A_{nm} = 0.41$, the fill $A_{nm} / (w\,h) = 0.70$ of the lens shaped section, the width to height ratio 1.9 of the stitched warp strands and 2.2 to 2.8 of the laid-in weft strands, and the grid height $h_G = h_{warp} + h_{weft} - 0.75\,\min(h)$, since the strands nest at the crossing. The second sheet follows from the first with the factor $\sqrt{3.62 / 1.81} = 1.41$ within 10 %, so the strand size scales with $\sqrt{A_f}$ and the constants carry over to other finenesses.

For the WB 2.0 textile the strand widths and the grid height are measured, 4.03 mm for the 3200 tex warp, 2.07 mm for the 800 tex weft and 1.3 mm for the grid. The estimate from the tex alone gives 2.02 mm for the weft, 3.45 mm for the warp and 2.0 mm for the grid, so the warp strands of this textile are flatter and the grid thinner than solidian's. With the measured widths the model keeps only the areas, $h = A_f / (V_f\,\text{fill}\,w)$, and calibrates $V_f$ on the grid height, 0.55 instead of 0.41, a denser impregnation.

Table: `steps.textile_table()` in `scripts/clip_steps.py`.

## 4. The clips of WB 2.0

Local frame: origin on the clip axis in the textile mid-plane, $z$ along the facet normal from the formwork face to the free face, $x$ across the warp rovings. The textile is $t_x$ thick, so the two cones are

$$h_1 = z_t - \tfrac{t_x}{2}, \qquad h_2 = t - z_t - \tfrac{t_x}{2}$$

high. The four cases are the presets of the page. IV and VII without the tolerance share the clip of 14.67 mm and its two marks, V and VI share the clip of 7.34 mm. With the tolerance IV keeps the thick clip under its own mark, and VII gets a clip of 11.73 mm whose upper cone is only 3.75 mm high, so its head is short (undercut 0.8, lead-in 1.0, lip 1.0, play 0.2). The table gives the inputs, the lengths that follow from them, the hook strain, the faces that look down at the bed flatter than 20° and the PLA.

The ring of outer diameter $w_c = 17$ mm and width $w_b = 3.4$ covers the four rovings around a mesh opening, the warp strands 4.3 to 8.4 mm from the axis and the weft strands 5.3 to 7.4 mm, and the head of $d_p + 2u$ passes through the clear opening of $12.7 - 4.03 = 8.7$ mm. On the pin piece the pin continues down the axis to the tip, so each hook is a cantilever from the slot floor, $l_s$ under the base. Its strain at the click, the hook of thickness $(d_p - s_p)/2$ and length $L = l_s + t_x + t_l$ deflected by $u - c_l$, is

$$\varepsilon = \frac{3\,(u - c_l)\,(d_p - s_p)/4}{L^2} \le \varepsilon_{lim} = 2.5\,\%.$$

The head is the triangle of the section. It tapers over $l_h$ from the catch face at $d_p + 2u$ to the tip diameter $d_p - 2u$, which enters the hole of $d_p + 2c_l$ without pressing the hooks, and the socket cavity keeps the play $p$ over it. `TextileClip` raises when the slot reaches the solid tip, the cavity leaves a wall thinner than $w_{min}$ under the upper cone, the slot or the housing reaches the ring, a mark does not fit its plate or the hooks strain more than $\varepsilon_{lim}$. `Textile.clip_violations` checks the head against the clear opening and the base against the rovings.

Table: `steps.clip_table()` in `scripts/clip_steps.py`.

## 5. Drawing

The clip of VII with the tolerance. (a) and (b) are the two pieces in section at twice the scale of (c), the clicked clip between the lower and the upper formwork, section A–A through a mesh opening with the weft rovings cut and a warp roving behind the plane. (d) is the plan of the textile at a clip with the section line, the base circle, the ring bore, the four ribs and the marks of the socket piece. The socket of (b) stands on its fins and plates, and its cavity ends in the conical roof of Sec. 8. The PDF lies beside the PNG.

![steps.section_figure()](figures/textile_clip_section.png)

## 6. Rendered view

The pin piece (orange) and the socket piece (blue) of the same clip on the four rovings around the opening, the 3200 tex warp strands along $y$ and the 800 tex weft strands along $x$ at their measured width and height, exploded and clicked, the marks on the $+y$ faces towards the camera. The page of Sec. 1 turns the pieces.

![steps.render_figure()](figures/textile_clip_render.png)

## 7. Clips on the WB 2.0 module

The reinforcement grid of `compute_TMSE_LR` is laid out flat with warp lines at $x_{min} + l_x/2 + i\,l_x$ and weft lines at $y_{min} + l_y/2 + j\,l_y$, so the mesh openings are centred at $x_{min} + (i+1)\,l_x,\; y_{min} + (j+1)\,l_y$. An opening takes a clip when the whole base lies on the facet, that is its centre is at least $w_c/\sqrt{2}$ from the facet boundary in the flat state. Of these openings every eighth in both directions is used, a pitch of $8 \times 12.7 = 101.6$ mm, with the lattice phase that puts the most clips on the facet. The flat centre is folded with the facet map of the mapper and raised by the layer height, the clip axis is the facet normal and its $x$ axis the folded direction across the warp. The quarter is mirrored into the entire module (catalogue type E). The formwork is the one with the tolerance on VII, so every facet gets the clip of its thickness from the page (`spacer_page.body_for`).

Table: `steps.placement_table()` in `scripts/clip_steps.py`.

![steps.module_figure()](figures/textile_clip_wb20_module.png)

![steps.module_figure(part=1, file="textile_clip_wb20_quarter.png", size=20.0)](figures/textile_clip_wb20_quarter.png)

## 8. STL files and printing

One pin and one socket STL per spacer of the module, for the cone and for the pyramid, named by the shape and $t$ (`spacer_cone_pin_t14.67.stl`), with the marks engraved, 14.67 for IV, 11.73 for VII and 7.34 for V and VI. The pin piece prints tip down with its pin pointing up, the socket piece base down.

With "printable without support" ($\alpha_p = 30°$, `TextileClip.a_p`) no face looks down at the bed flatter than 30°. The ring of the pin piece has its underside chamfered at 30° from the bore out to the cone, and its windows end under the ring in a pointed top of two planes at 30°. The socket cavity has a conical roof at 30° instead of a flat ceiling, and the housing of the socket reaches the solid tip. The 3.75 mm socket of VII, whose cone leaves the bed at 24°, stands on fins under the ribs and on solid plate sectors. What still looks down at the bed are the catch faces of the hooks, ledges of width $u$ that the click needs, and the pole of the point inside the first layer, and the slicer profile (Bambu Studio, tree supports from 20°) leaves both without support. The pyramid takes the same shapes. The thin clip of V and VI cannot, its cones leave the bed at 20°, so it prints with support.

A member at the angle $\alpha$ over the bed moves by $l_z/\tan\alpha$ per layer of height $l_z$, and a line of 0.4 mm width still carries a step of 0.2 mm at $l_z = 0.1$ mm. The first table gives that step at the flattest member, the faces under the limit measured on the mesh and the catch faces apart. The PLA mass is at 1.24 g/cm³, and the second table compares the frame with the solid cones of the same clip, the difference being the concrete inside the cones.

Table: `steps.stl_table()` in `scripts/clip_steps.py`.

Table: `steps.print_table()` in `scripts/clip_steps.py`.

Table: `steps.volume_table()` in `scripts/clip_steps.py`.

## 9. Grasshopper

(The Grasshopper definition is not in this repository yet; this section records what it does.)

`GH-Rhino/Spacers.gh` builds the spacers in Rhino 8 on the module of the sliders $a$, $b$, $c$, $\gamma$, $e_x$, $e_y$ and $h$, WB 2.0 by default. The normals of its facets give the thickness $t = (h - d_z)\,|n_z|$ of Sec. 2 and the marks, and `spacer_page.derive` gives the other lengths. It shows the spacer of the facet in its panel with the inputs of the page of Sec. 1, and in a row beside it the spacers the module needs, one per thickness of the facets that take spacers as in Sec. 7 and the spacers of VII with $d_z$, with their number on the module. On WB 2.0 these are the standard spacers of Sec. 8, 14.67 for IV and VII, 7.34 for V and VI and 11.73 for VII with $d_z = 3$ mm. The button auto sets the click and the switch printable for the facet in the panel, the click of the preset of Sec. 4 whose thickness is nearest to $t$ and that builds, dz 3 does the same for VII with $d_z = 3$ mm, and reset puts every input back to WB 2.0. The pin piece and the socket piece are closed polysurfaces from the planar faces of `pin_faces` and `socket_faces` without a Boolean operation (the cone as one surface of revolution of its arc profile with circle caps, the pyramid ending in its apex). Rhino builds the solid envelope, not the frame, and the marks of the cone exist only in the STL files of this notebook.
