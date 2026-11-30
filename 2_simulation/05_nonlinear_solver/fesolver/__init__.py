"""fesolver: in-house linear FE of TMS and TMSE waterbomb assemblies.

State 2026-10-05: the geometry adapter (``geometry``), the results schema
(``results``), a mock results generator (``mock``) and the HTML results
explorer (``explorer``) exist.  Mesher, elements, constraints and solver
follow in the step order of the folder README; the derivation of the
discrete model is docs/derivation.pdf.
"""
from .results import Case, Results
from .geometry import UNIT, assembly_solids, coincident_facets, skin, touching_facets

__all__ = ["Case", "Results", "UNIT", "assembly_solids", "coincident_facets", "touching_facets", "skin", "export_explorer"]


def __getattr__(name):
    if name == "export_explorer":                      # lazy, so `python -m fesolver.explorer` runs the module once
        from .explorer import export_explorer
        return export_explorer
    raise AttributeError(name)
