"""
The steps of notebooks/formwork.ipynb, one function per code cell, so that the notebook holds the text and the
calls.  The modules are the presets of the module page (1_geometry/01_differentiable_geometry/presets/<name>.json: WB2.0, WB1.0
and every module saved there or in the panel), built as the module page builds them, and the formwork casts the
stage of the preset (TMSEB for WB2.0, TMS for WB1.0).

    presets()                     {name: inputs} of the module presets
    module(name)                  (module, stage) of a preset, its bolt layout per bolt kept
    formwork(name, ...)           the formwork for the main inputs of FormworkDesign (dz, w_f, h_formwork,
                                  t_flange, ...), built once each
    page(name, ...)               the formwork in an HTML page that explodes the parts (also
                                  outputs/formwork/formwork.html)
    panel(name)                   the panel: module and formwork on sliders over the page, and saving the module
                                  as a new preset (formwork_panel.py)
    stl_table                     STL of every part of the last page or panel in its print orientation and the
                                  cast module
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

import formwork as fw
import formwork_page as fp

FOLDER = Path(__file__).resolve().parent.parent
OUT = FOLDER / "outputs" / "formwork"
#: the module of the manufactured series
MODULE = "WB2.0"


def presets():
    """{name: inputs} of the module presets of the module page, WB2.0 and WB1.0 first."""
    from waterbomb.symmetric import module_page
    return module_page.presets()


def module_of(values):
    """(module, stage) of preset inputs: built as the module page builds them (module_page.model, the bolt layout
    per bolt of bolt_config kept), the stage the one of the preset."""
    from waterbomb.symmetric import module_page
    p = module_page.inputs(values)
    return module_page.model(p)["wb"], p["stage"]


def module(name=MODULE):
    return module_of(presets()[name])


_LAST = {}


@lru_cache(maxsize=8)
def _build(name, items):
    OUT.mkdir(parents=True, exist_ok=True)
    wb, stage = module(name)
    inputs = dict(items)
    inputs.setdefault("cast", stage)
    return fw.build(wb, fw.FormworkDesign(**inputs))


def formwork(name=MODULE, **inputs):
    """The formwork of the module preset name for the main inputs given (the others at their defaults, the cast
    stage the one of the preset), built once per set of inputs.  dz may be a dict {facet: mm}."""
    if isinstance(inputs.get("dz"), dict):
        inputs["dz"] = tuple(sorted((k, float(v)) for k, v in inputs["dz"].items()))
    F = _build(name, tuple(sorted(inputs.items())))
    _LAST["F"], _LAST["name"] = F, name
    return F


def page(name=MODULE, height=640, **inputs):
    """The page of the formwork of a module preset; inputs are main inputs of FormworkDesign, e.g. dz, the
    tolerance of the upper formwork per facet ({facet: mm}), w_f, the width of the side parts, h_formwork, the
    thickness of the moulds, and t_flange, the thickness of the flanges."""
    F = formwork(name, **inputs)
    p = fp.page(F, title=f"Formwork {name}")
    fp.save(p, OUT / "formwork.html")
    fp.show(p, height)


def panel(name=MODULE, height=640):
    """The panel of the formwork: the module (preset, its inputs and bolts, the stage cast) and the formwork
    (tolerance per facet, w_f, h_formwork, t_flange, s_b) on sliders over the page, and a field that saves the
    module as a new preset (formwork_panel.py)."""
    import formwork_panel
    return formwork_panel.panel(name, height=height)


def stl_table():
    """STL of every part of the formwork of the last page or panel, and that page in outputs/formwork/."""
    F = _LAST.get("F") or formwork()
    files = fw.export_stl(F, OUT / "stl")
    fp.save(fp.page(F, title=f"Formwork {_LAST.get('name', MODULE)}"), OUT / "formwork.html")
    return pd.DataFrame({"file": [p.relative_to(OUT).as_posix() for p in files],
                         "size [MB]": [round(p.stat().st_size / 1e6, 2) for p in files]})
