"""
Waterbomb module family.

    waterbomb.symmetric      the parametric TMSEB module (WaterbombModule)
    waterbomb.semisymmetric  the semi-symmetric variant (geometry derived
                             in PhD/02_SemiSymmetric_Waterbomb/notebooks/S01)

The symmetric flagship class is re-exported at the top level, so
`from waterbomb import WaterbombModule` keeps working everywhere; the input
record of the symmetric case (inputs/symmetric_inputs.json, written by
notebooks/00_inputs.ipynb) is reachable as `module_inputs()` / `build_module()`.
"""
from . import symmetric
from .symmetric import (WaterbombModule, to_grasshopper, WaterbombMapper, SheetLayers, load_inputs,
                        design_point, module_inputs, build_module, assembly_inputs, material_inputs, INPUTS_PATH)

__all__ = ["symmetric", "semisymmetric", "WaterbombModule", "to_grasshopper", "WaterbombMapper", "SheetLayers",
           "load_inputs", "design_point", "module_inputs", "build_module", "assembly_inputs", "material_inputs",
           "INPUTS_PATH"]


def __getattr__(name):
    # semisymmetric executes its geometry construction on import; load lazily
    if name == "semisymmetric":
        import importlib
        return importlib.import_module(".semisymmetric", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
