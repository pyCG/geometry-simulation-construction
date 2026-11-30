"""
WaterbombModule — assembles all section mixins into a single class.
"""
from .kinematics import Kinematics
from .ZTM import ZTM
from .TM import TM
from .assembly import Assembly
from .TMS import TMS
from .TMSE import TMSE
from .TMSEB import TMSEB
from .TMSB import TMSB
from .ZTMSEB import ZTMSEB
from .plot import Plot
from .atena import Atena
from .sheet_layers import SheetLayers
from .reinforcement import Reinforcement
from .catalogue import Catalogue
from .assembly_instructions import AssemblyInstructions
from .compatible import Compatible
from .bolts import Bolts
from .interactive import Interactive
from .formwork import Formwork
from .web import Web
from .sandwich import Sandwich
from .api import ComputeNamespace, PlotNamespace, ExportNamespace


class WaterbombModule(
    Kinematics,
    ZTM,
    TM,
    Assembly,
    TMS,
    TMSE,
    TMSEB,
    TMSB,
    ZTMSEB,
    Plot,
    Atena,
    SheetLayers,
    Reinforcement,
    Catalogue,
    AssemblyInstructions,
    Compatible,
    Bolts,
    Interactive,
    Formwork,
    Web,
    Sandwich,
):
    """
    Waterbomb origami module — parametric geometry, assembly, and export.

    Section files
    -------------
    kinematics.py  — __init__, folded-state kinematics
    ZTM.py         — Zero-Thickness Module
    TM.py          — Thick Module
    assembly.py    — rigid-body rotation / translation for assembly
    TMS.py         — Thick Module with Slits (mesh intersection)
    TMSE.py        — Thick Module with Slits Extended
    TMSB.py        — Thick Module with Slits and bolts (TMSEB bolts moved onto the TMS plates)
    plot.py        — k3d visualisation
    atena.py       — ATENA script export
    grasshopper.py — Rhino / Grasshopper export (standalone function)
    sheet_layers.py   — cross-sectional layer nodes (L)
    reinforcement.py  — rebar grids on the layers (LR)
    catalogue.py      — quarters / halves / full module by mirror symmetry
    assembly_instructions.py — multi-module assembly from an instruction list
    compatible.py     — contact facets of an assembly split into identical
                        contact surfaces (TMS / TMSB export to ATENA)
    interactive.py    — live folding-angle slider (k3d) + GIF export, any stage
    formwork.py       — mould for the module's slit: bolted frame block with
                        the slit shape cut through, plus a sliding core
    web.py            — webs in the planes y = 0 (t_xz) and x = 0 (t_yz)
                        filling the central pocket up to its cap, flat or curved
    sandwich.py       — lower and upper layers bolted through pads (central
                        zones) and ribs (strips of facet III), lower webs
    """

    @property
    def compute(self):
        """Standardized geometry-construction namespace (see waterbomb.api)."""
        ns = self.__dict__.get("_ns_compute")
        if ns is None:
            ns = self.__dict__["_ns_compute"] = ComputeNamespace(self)
        return ns

    @property
    def plot(self):
        """Standardized visualisation namespace (see waterbomb.api)."""
        ns = self.__dict__.get("_ns_plot")
        if ns is None:
            ns = self.__dict__["_ns_plot"] = PlotNamespace(self)
        return ns

    @property
    def export(self):
        """Standardized export namespace (see waterbomb.api)."""
        ns = self.__dict__.get("_ns_export")
        if ns is None:
            ns = self.__dict__["_ns_export"] = ExportNamespace(self)
        return ns
