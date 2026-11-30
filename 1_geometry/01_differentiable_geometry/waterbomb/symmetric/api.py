"""
Standardized facade namespaces for WaterbombModule.

Every capability of the module is reachable through three verbs:

    wb.compute.*   build geometry stages (ZTM -> TM -> TMS -> TMSE -> TMSEB),
                   layers, reinforcement, catalogue, assemblies
    wb.plot.*      k3d visualisations of any computed stage
    wb.export.*    ATENA scripts, STL meshes, folding GIFs, Grasshopper

The namespaces are thin, stateless wrappers: each method delegates to the
long-form method it standardizes (named in its docstring), so the existing
API keeps working unchanged. compute methods return the module itself so a
full build reads

    wb = WaterbombModule(a=150, b=400, gamma=0.524)
    wb.compute.all()
    wb.plot.tmseb()
"""


class _Namespace:
    __slots__ = ("_wb",)

    def __init__(self, wb):
        self._wb = wb


class ComputeNamespace(_Namespace):
    """Geometry construction, in pipeline order."""

    def ztm(self):
        """Zero-Thickness Module (delegates to zero_thickness_module)."""
        self._wb.zero_thickness_module()
        return self._wb

    def tm(self):
        """Thick Module (delegates to thick_module)."""
        self._wb.thick_module()
        return self._wb

    def translation(self):
        """Assembly translation vector (delegates to compute_translation_vector)."""
        self._wb.compute_translation_vector()
        return self._wb

    def tms(self, factor=0.5):
        """Thick Module with Slits (delegates to thick_module_slits)."""
        self._wb.thick_module_slits(factor=factor)
        return self._wb

    def tmse(self):
        """Slit extensions (delegates to thick_module_slits_extended)."""
        self._wb.thick_module_slits_extended()
        return self._wb

    def tmseb(self, bolt_config=None, e_b=None, d1=None, d2=None):
        """Bolt holes (delegates to thick_module_slits_extended_bolts)."""
        self._wb.thick_module_slits_extended_bolts(
            bolt_config=bolt_config, e_b=e_b, d1=d1, d2=d2)
        return self._wb

    def ztmseb(self):
        """Zero-thickness TMSEB (delegates to zero_thick_module_slits_extended_bolts)."""
        self._wb.zero_thick_module_slits_extended_bolts()
        return self._wb

    def web(self, t_xz=None, t_yz=None):
        """Webs of the module in the planes y = 0 (t_xz) and x = 0 (t_yz),
        flat or curved (delegates to build_web)."""
        self._wb.build_web(t_xz, t_yz)
        return self._wb

    def layers(self, stage="TMSEB", **kwargs):
        """Sheet-layer nodes for a stage (delegates to compute_<stage>_L)."""
        return getattr(self._wb, f"compute_{stage}_L")(**kwargs)

    def reinforcement(self, stage="TMSEB", **kwargs):
        """Reinforcement grid for a stage (delegates to compute_<stage>_LR)."""
        self._wb.compute_mapper()
        return getattr(self._wb, f"compute_{stage}_LR")(**kwargs)

    def catalogue(self, kind="TMSE", part=0, tol=1e-6):
        """Quarter/half/full-module catalogue (delegates to catalogue)."""
        return self._wb.catalogue(kind=kind, part=part, tol=tol)

    def assembly(self, kind="TMSE", instructions=None, tol=1e-6):
        """Multi-module assembly (delegates to assemble_instructions)."""
        return self._wb.assemble_instructions(
            kind=kind, instructions=instructions, tol=tol)

    def all(self, factor=0.5, bolt_config=None, layers=False,
            reinforcement=False):
        """Full stage chain: ztm -> tm -> translation -> tms -> tmse -> tmseb,
        optionally followed by sheet layers and reinforcement."""
        self.ztm()
        self.tm()
        self.translation()
        self.tms(factor=factor)
        self.tmse()
        self.tmseb(bolt_config=bolt_config)
        if layers or reinforcement:
            self.layers()
        if reinforcement:
            self.reinforcement()
        return self._wb


class PlotNamespace(_Namespace):
    """k3d visualisations. Each returns the k3d plot object."""

    def surfaces(self, geometries, **kwargs):
        """Generic mesh scene (delegates to plot_surfaces)."""
        return self._wb.plot_surfaces(geometries, **kwargs)

    def tmseb(self, **kwargs):
        """TMSEB surface with bolts (delegates to plot_TMSEB)."""
        return self._wb.plot_TMSEB(**kwargs)

    def ztmseb(self, **kwargs):
        """Zero-thickness TMSEB (delegates to plot_ztmseb)."""
        return self._wb.plot_ztmseb(**kwargs)

    def layers(self, stage="TMSEB"):
        """Sheet layers of a stage (delegates to plot_<stage>_L)."""
        return getattr(self._wb, f"plot_{stage}_L")()

    def reinforcement(self, stage="TMSEB", **kwargs):
        """Reinforcement of a stage (delegates to plot_<stage>_LR)."""
        return getattr(self._wb, f"plot_{stage}_LR")(**kwargs)

    def catalogue(self, **kwargs):
        """Mirror-symmetry catalogue (delegates to plot_catalogue)."""
        return self._wb.plot_catalogue(**kwargs)

    def instructions(self, kind="TMSE", instructions=None, **kwargs):
        """Assembly sequence (delegates to plot_instructions)."""
        return self._wb.plot_instructions(
            kind=kind, instructions=instructions, **kwargs)

    def assembly_bolts(self, **kwargs):
        """Bolt solids in an assembly (delegates to plot_assembly_bolts)."""
        return self._wb.plot_assembly_bolts(**kwargs)

    def folding(self, **kwargs):
        """Interactive folding slider (delegates to plot_folding)."""
        return self._wb.plot_folding(**kwargs)

    def formwork(self, **kwargs):
        """Slit formwork mould (delegates to plot_formwork)."""
        return self._wb.plot_formwork(**kwargs)


class ExportNamespace(_Namespace):
    """File exports."""

    def atena(self, geometries, filepath):
        """ATENA script for given geometries (delegates to create_atena_file)."""
        return self._wb.create_atena_file(geometries, filepath)

    def atena_assembly(self, **kwargs):
        """ATENA script for an assembly (delegates to create_atena_assembly_file)."""
        return self._wb.create_atena_assembly_file(**kwargs)

    def stl(self, path, mesh):
        """One mesh as binary STL (delegates to export_stl)."""
        return self._wb.export_stl(path, mesh)

    def stl_pieces(self, folder, meshes):
        """A folder of STL pieces (delegates to export_stl_pieces)."""
        return self._wb.export_stl_pieces(folder, meshes)

    def gif(self, path, **kwargs):
        """Folding animation GIF (delegates to save_folding_gif)."""
        return self._wb.save_folding_gif(path, **kwargs)

    def grasshopper(self, pts, connectivity, join_tolerance=0.01):
        """Rhino/Grasshopper geometry (delegates to to_grasshopper)."""
        from .grasshopper import to_grasshopper
        return to_grasshopper(pts, connectivity, join_tolerance)
