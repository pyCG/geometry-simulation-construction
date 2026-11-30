"""
Single source of the input parameters of the symmetric waterbomb case.

The values live in ``PhD/01_Symmetric_Waterbomb/inputs/symmetric_inputs.json``,
written by ``notebooks/00_inputs.ipynb`` (edit the notebook, run it, and every
notebook of the folder picks the new values up).  The file holds named design
points (``WB_FIGURES``, ``DP-SERIES``, ``WB_FASSADE``, ``DP-UNIT``), the active one, the assembly
instruction lists and the material constants.

    from waterbomb import module_inputs, build_module, load_inputs
    wb = WaterbombModule(**module_inputs())            # the active design point
    wb = WaterbombModule(**module_inputs(gamma=0.7))   # ... with an override
    wb = build_module("WB_FIGURES")                     # a named design point
    inputs = load_inputs()                              # the whole record
"""
from __future__ import annotations

import copy
import json
import warnings
from pathlib import Path

INPUTS_PATH = Path(__file__).resolve().parents[2] / "inputs" / "symmetric_inputs.json"

#: fallback when the JSON is missing (an installed wheel without the folder): the package defaults
_FALLBACK = {
    "active": "WB_FIGURES",
    "design_points": {"WB_FIGURES": {"description": "package defaults (fallback, JSON not found)", "module": {
        "a": 150, "b": 400, "c": 100, "e_x": 40, "e_y": 20, "gamma": 0.524, "h": 15, "s_width": 12.7,
        "s_depth": 28, "layers": [7.5]}}},
    "assembly": {"kind": "TMSEB", "unit": [[0, 1, 1, "Q_ur"], [0, 2, 2, "Q_ul"], [0, 3, 3, "Q_ll"], [0, 4, 4, "Q_lr"]]},
    "material": {"rho_concrete_kg_per_m3": 2400.0},
}

_cache = {}

#: former names of design points, still accepted: DP-CAT was renamed WB_FIGURES on 2026-10-17
ALIASES = {"DP-CAT": "WB_FIGURES"}


def load_inputs(path=None, reload=False):
    """The whole input record as a dict (cached per path)."""
    p = Path(path) if path else INPUTS_PATH
    key = str(p)
    if reload or key not in _cache:
        if p.exists():
            _cache[key] = json.loads(p.read_text(encoding="utf-8"))
        else:
            warnings.warn(f"{p} not found; using the package defaults (WB_FIGURES)")
            _cache[key] = copy.deepcopy(_FALLBACK)
    return copy.deepcopy(_cache[key])


def design_point(name=None, path=None):
    """One named design point (default: the active one) as its record dict."""
    rec = load_inputs(path)
    name = ALIASES.get(name, name) or rec["active"]
    try:
        return rec["design_points"][name]
    except KeyError:
        raise KeyError(f"design point {name!r} not in {sorted(rec['design_points'])}") from None


def module_inputs(name=None, path=None, **overrides):
    """Constructor keyword arguments of WaterbombModule for a design point,
    with ``overrides`` applied on top (unknown keys are passed through so the
    constructor reports them)."""
    kw = dict(design_point(name, path)["module"])
    kw.update(overrides)
    return kw


def build_module(name=None, path=None, **overrides):
    """A WaterbombModule built from the design point (see module_inputs)."""
    from .module import WaterbombModule
    return WaterbombModule(**module_inputs(name, path, **overrides))


def assembly_inputs(path=None):
    """The assembly record: kind and the instruction lists."""
    return load_inputs(path)["assembly"]


def material_inputs(path=None):
    return load_inputs(path)["material"]
