"""
The tables and figures of docs/spacers_derivation.md (the former sections of notebooks/spacers.ipynb, which
holds only the page since 2026-10-18), one function per table or figure.  The clips are those of the page: spacer_page.body_for gives the inputs of a
facet (the facet, h, the tolerance dz of VII and the click of its preset) and spacer_page.derive every other
length, so the page, the figures and the STL files show the same spacer.

    page               the HTML page of one clip (spacer_page.SpacerPage)
    facet_table        slope, t without and with the tolerance, z_t of the seven facets
    textile_table      the WB 2.0 textile, measured and estimated from the tex
    clip_table         the four WB 2.0 clips: inputs, derived lengths, hook strain, printing, PLA
    section_figure     dimensioned section of a clip (PNG and PDF in outputs/)
    render_figure      rendered pieces on the rovings, exploded and clicked
    placement_table    the clips at the mesh openings of the module, per facet
    module_figure      the module with textile and clips
    stl_table          pin and socket STL of every spacer of the module, cone and pyramid, with the PLA per module
    print_table, volume_table   printability and PLA of the clips of the module
"""
from __future__ import annotations

import warnings
from functools import lru_cache
from pathlib import Path

import pandas as pd

import spacer_page as cp
import textile_clip as tc

FOLDER = Path(__file__).resolve().parent.parent
OUT = FOLDER / "outputs"
#: the WB 2.0 formwork: the upper formwork of facet VII is 3 mm lower (the tolerance of the casting)
DZ = {"VII": 3.0}
#: the clips at every eighth mesh opening of the grid
PITCH = 8

warnings.filterwarnings("ignore", message=".*traittypes.*")


@lru_cache(maxsize=1)
def module():
    """The WB 2.0 module (DP-SERIES, h = 15, the textile layer at h/2)."""
    from waterbomb import build_module
    return build_module("DP-SERIES")


def textile():
    """The WB 2.0 textile of the page: 3200 tex warp, 800 tex weft, measured strand widths and grid height."""
    return tc.Textile(t_x=cp.FIXED["t_x"], **cp.TEXTILE)


def _image(path, width=900):
    from IPython.display import Image
    return Image(str(path), width=width)


# ---------------------------------------------------------------------------------- page --
def page():
    """The page of one clip, with the inputs, the pieces, the section and the checks."""
    return cp.SpacerPage()


# ----------------------------------------------------------------------------- thickness --
def facet_table():
    """Slope, t = h |n_z|, t with the tolerance DZ and the textile height z_t of the seven facets."""
    wb = module()
    return pd.DataFrame({"slope [deg]": tc.facet_slope(wb), "t [mm]": tc.facet_thickness(wb),
                         f"t with dz = {DZ['VII']:g} on VII [mm]": tc.facet_thickness(wb, DZ),
                         "z_t [mm]": tc.facet_textile_height(wb)}).round(2).T


def facets_figure():
    """Where the seven thicknesses are: the quarter, its plan and the extrusion by h."""
    import matplotlib.pyplot as plt
    path = OUT / "textile_clip_facets.png"
    plt.close(tc.fig_facets(module(), path))
    return _image(path)


# ------------------------------------------------------------------------------- textile --
def textile_table():
    """Strand sizes of the WB 2.0 textile from the measured widths and grid height and from the tex alone."""
    measured, estimate = textile(), tc.Textile(tex_warp=cp.TEXTILE["tex_warp"], tex_weft=cp.TEXTILE["tex_weft"])
    return pd.concat({"measured": pd.DataFrame(measured.table()), "estimate": pd.DataFrame(estimate.table())}, axis=1)


# --------------------------------------------------------------------------------- clips --
def clips():
    """The four WB 2.0 clips of the page presets, by preset name."""
    return {name: cp.spacer_from(dict(p))[0] for name, p in cp.PRESETS.items()}


def clip_table():
    """Inputs, derived lengths and results of the four WB 2.0 clips."""
    rows = {}
    for name, p in cp.PRESETS.items():
        c, tx = cp.spacer_from(dict(p))
        m = c.meshes()
        rows[name] = {
            "facet, dz": f"{p['facet']}, {p['dz']:g}", "printable": p["printable"],
            "d_p, u, l_h": f"{c.d_p:g}, {c.u:g}, {c.l_h:g}", "t_l, c_l, p": f"{c.t_l:g}, {c.cl:g}, {c.p:g}",
            "t, z_t": f"{c.t:.2f}, {c.z_t:.2f}", "h_1, h_2": f"{c.h_1:.2f}, {c.h_2:.2f}",
            "s_p, l_s": f"{c.s_p:g}, {c.l_s:g}", "t_tip = w_a, b_z, w_min, c_c": f"{c.t_tip:g}, {c.b_z:g}, {c.w_min:g}, {c.c_c:g}",
            "marks": " ".join(c.marks), "hook strain [%]": round(100 * c.hook_strain, 2),
            f"faces < {cp.SUPPORT_ANGLE:g} deg [mm2]": cp.overhang_text(c, m),
            "pin, socket [mm3]": f"{m['pin'].volume:.0f}, {m['socket'].volume:.0f}",
            "textile warnings": "; ".join(tx.clip_violations(c)) or "none"}
    return pd.DataFrame(rows)


def section_figure(name="WB 2.0 with dz = 3 on VII, VII (t = 11.73)", file="textile_clip_section.png"):
    """Dimensioned section of the clip of a preset, the pieces at 2:1, clicked in the formwork, plan."""
    c, tx = cp.spacer_from(dict(cp.PRESETS[name]))
    return _image(tc.fig_section(c, OUT / file, w_r=tx.w_weft, l_x=tx.l_x, l_y=tx.l_y))


def render_figure(name="WB 2.0 with dz = 3 on VII, VII (t = 11.73)", file="textile_clip_render.png"):
    """The two pieces of the clip of a preset on the rovings, exploded and clicked."""
    c, tx = cp.spacer_from(dict(cp.PRESETS[name]))
    return _image(tc.fig_render(c, tx, OUT / file))


# ---------------------------------------------------------------------------- the module --
@lru_cache(maxsize=None)
def _clip_of_facet(facet, shape="cone"):
    return cp.spacer_from(cp.body_for(facet, dz=DZ.get("VII", 0.0), h=module().h, shape=shape))[0]


def clip_of(t, shape="cone"):
    """The spacer of the facet of thickness t of the formwork with the tolerance DZ (the page's spacer), cone or
    pyramid."""
    t_f = tc.facet_thickness(module(), DZ)
    facet = min(t_f, key=lambda k: abs(t_f[k] - t))
    return _clip_of_facet(facet, shape)


@lru_cache(maxsize=2)
def placements(shape="cone"):
    """Spacers at every PITCH-th mesh opening of the folded grid inside the facets, the quarter mirrored."""
    return tuple(tc.place_clips(module(), lambda t: clip_of(t, shape), pitch=PITCH, part=0, dz=DZ))


def placement_table():
    """Per facet: slope, t, the clip heights and the number of clips."""
    return tc.placement_table(module(), list(placements()), clip_of, dz=DZ)


def module_figure(part=0, file="textile_clip_wb20_module.png", size=None):
    """The module (part 0) or its upper-right quarter (part 1) with the folded textile and the clips."""
    import matplotlib.pyplot as plt
    pl = list(placements())
    kw = {} if size is None else {"size": size}
    title = (f"WB 2.0 module, textile at the layer {module().layers[0]} and {len(pl)} clips" if part == 0
             else "upper-right quarter")
    plt.close(tc.fig_module(module(), pl, OUT / file, part=part, title=title, **kw))
    return _image(OUT / file)


# ----------------------------------------------------------------------- STL and printing --
def stl_table():
    """Pin and socket STL of every spacer of the module in outputs/stl, the cone and the pyramid
    (spacer_<shape>_<piece>_t<t>.stl), with volumes and the PLA per module."""
    rows = [dict(shape=shape, **rec) for shape in ("cone", "pyramid")
            for rec in tc.export_stl(list(placements(shape)), OUT / "stl", stem=f"spacer_{shape}")]
    table = pd.DataFrame(rows).set_index(["shape", "t [mm]"])
    table["PLA per module [g]"] = table["clips"] * (table["pin mass [g]"] + table["socket mass [g]"])
    return table


def _module_clips():
    seen = []
    for pl in placements():
        if pl["clip"] not in seen:
            seen.append(pl["clip"])
    return sorted(seen, key=lambda c: -c.t)


def print_table():
    """Printability of the pieces of the clips of the module (pin tip down, socket base down)."""
    return tc.print_table(_module_clips())


def volume_table():
    """PLA of the frame against the solid cones of the same clip, and the concrete in the cones."""
    return tc.volume_table(_module_clips())
