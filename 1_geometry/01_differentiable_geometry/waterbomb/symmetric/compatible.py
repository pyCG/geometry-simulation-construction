"""
Compatible contact surfaces of an instruction assembly.

In an assembly of TMS modules (slits not extended) neighbouring modules
touch on coplanar facets that overlap only partly: the contact region is
a sub-polygon of each facet, so the two solids share no common surface.
compatible_assembly splits every contact facet along the outline of the
facet it touches:

    contact region   facet A ∩ facet B — one surface in EACH module, built
                     from the same points (identical coordinates), so the
                     two copies are topologically identical
    remainder        facet minus its contact regions — one surface per
                     piece (a piece with an inner ring is cut through the
                     ring, so every surface has one boundary loop)

Every point of the assembly lying inside an edge of a module is inserted
into that edge, in every face loop using it, so each module stays a closed
solid (no T-junctions) and both copies of a contact region carry the same
points along their boundary.  A point that both of its lines pass
straight through, in every module using it, is no corner of any solid and
is dropped from all loops: it is left where the outlines of two facets run
along the same line, and its place there is ill-conditioned (mirrored
modules got different points, one 0.17 mm from a corner).

Contacts are coplanar facet pairs with OPPOSITE outward normals and an
overlap larger than a sliver (area > tol * perimeter of the facet).  An
overlap of coplanar facets with the SAME outward normal puts both solids
on one side of the facet, i.e. the modules overlap — that raises.
Polygon clipping uses shapely (optional dependency ``waterbomb[atena]``)
with snap rounding on a grid of tol / 10, so outlines that coincide up to
rounding noise give no sliver pieces.
"""
import numpy as np
import k3d
import ipywidgets

from .assembly_instructions import MODULE_COLORS
from .catalogue import SURFACE_OPACITY
from .holes import newell
from .line_topology import PointPool, clean_loop, insert_edge_points

#: plot colour of the contact surfaces (both copies)
CONTACT_COLOR = 0xff2222


def _frame(n):
    """In-plane axes (e1, e2) with e1 x e2 = n."""
    a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(n, a)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1)


class Compatible:
    """Mixin splitting the contact facets of an instruction assembly so
    that touching modules share identical contact surfaces."""

    # ── geometry helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _without_holes(poly):
        """Pieces of a shapely *poly* without inner rings: each ring is
        cut by the line through one of its inner points, parallel to the
        first frame axis."""
        from shapely.geometry import LineString, Polygon
        from shapely.ops import split

        out, todo = [], [poly]
        while todo:
            p = todo.pop()
            if not p.interiors:
                out.append(p)
                continue
            y = Polygon(p.interiors[0]).representative_point().y
            x0, _, x1, _ = p.bounds
            cut = LineString([(x0 - 1.0, y), (x1 + 1.0, y)])
            todo.extend(g for g in split(p, cut).geoms if g.area > 0.0)
        return out

    @staticmethod
    def _polygon_parts(geom, min_area):
        """Polygons of a shapely result larger than *min_area*."""
        parts = getattr(geom, "geoms", [geom])
        return [g for g in parts if g.geom_type == "Polygon" and g.area > min_area]

    @staticmethod
    def _straight_points(X, module_loops, tol):
        """Points of *X* that, in every module using them, are joined to
        exactly two points and lie on the segment between them (within
        *tol*).  Such a point is no corner of the solid: it is left where
        the outlines of two facets run along the same line, and its place
        on that line is ill-conditioned (one lands 0.17 mm from a corner
        and gives a sliver line), so dropping it from every loop changes
        no surface."""
        straight, kept = set(), set()
        for loops in module_loops:
            joined = {}
            for loop in loops:
                for k, p in enumerate(loop):
                    q = loop[(k + 1) % len(loop)]
                    joined.setdefault(p, set()).add(q)
                    joined.setdefault(q, set()).add(p)
            for p, nb in joined.items():
                if len(nb) == 2:
                    a, b = nb
                    d = X[b] - X[a]
                    t = (X[p] - X[a]) @ d / (d @ d)
                    if 0.0 < t < 1.0 and np.linalg.norm(X[a] + t * d - X[p]) <= tol:
                        straight.add(p)
                        continue
                kept.add(p)
        return straight - kept

    # ── public API ────────────────────────────────────────────────────────────

    def compatible_assembly(self, kind="TMS", instructions=None, tol=1e-6,
                            assembled=None):
        """Instruction assembly of *kind* with compatible contact surfaces.

        Returns (assembled, contacts):

        assembled  the module dicts of assemble_instructions with X / I
                   replaced by the split geometry (faces wound outward)
                   and 'contact_faces' {face index: contact name}
        contacts   one dict per contact region, in detection order:
                   name   'contact_m{i}_m{j}_{k}' (k counts the regions
                          of the module pair i < j)
                   faces  ((i, face in i), (j, face in j)) — module
                          indices and face indices of the split geometry
                   area   contact area (mm^2)

        An already assembled list can be passed as *assembled*.
        """
        from shapely.geometry import Polygon
        from shapely.geometry.polygon import orient
        from shapely import union_all

        if assembled is None:
            assembled = self.assemble_instructions(kind, instructions, tol)
        grid = tol / 10.0      # snap rounding of every polygon operation

        # outward faces with their planes and 2-D outlines
        mods = []
        for m in assembled:
            X = np.asarray(m["X"], dtype=float)
            I = self._orient_faces_outward(X, [[int(i) for i in f] for f in m["I"]])
            faces = []
            for f in I:
                P = X[f]
                n = newell(P)
                n /= np.linalg.norm(n)
                e1, e2 = _frame(n)
                poly = Polygon(np.column_stack([P @ e1, P @ e2]))
                faces.append({"loop": f, "n": n, "d": float(n @ P[0]),
                              "e1": e1, "e2": e2, "poly": poly,
                              "lo": P.min(axis=0), "hi": P.max(axis=0),
                              "min_area": tol * poly.length})
            mods.append({"m": m, "X": X, "faces": faces,
                         "lo": X.min(axis=0), "hi": X.max(axis=0)})

        def lift(face, poly2d):
            """3-D outline of a 2-D polygon in the frame of *face*."""
            uv = np.asarray(poly2d.exterior.coords)[:-1]
            return (face["d"] * face["n"] + uv[:, :1] * face["e1"]
                    + uv[:, 1:] * face["e2"])

        def boxes_meet(a, b):
            return np.all(a["lo"] <= b["hi"] + tol) and np.all(b["lo"] <= a["hi"] + tol)

        # contact regions: coplanar facets with opposite outward normals
        regions = {(a, f): [] for a, md in enumerate(mods) for f in range(len(md["faces"]))}
        contacts = []
        for a, b in ((a, b) for a in range(len(mods)) for b in range(a + 1, len(mods))):
            ma, mb = mods[a], mods[b]
            if not boxes_meet(ma, mb):
                continue
            k_pair = 0
            for fa, Fa in enumerate(ma["faces"]):
                for fb, Fb in enumerate(mb["faces"]):
                    cos = Fa["n"] @ Fb["n"]
                    opposite = cos < -1.0 + 1e-9
                    if (not (opposite or cos > 1.0 - 1e-9)
                            or abs(Fa["d"] + (1.0 if opposite else -1.0) * Fb["d"]) > tol
                            or not boxes_meet(Fa, Fb)):
                        continue
                    Pb = mb["X"][Fb["loop"]]
                    poly_b = Polygon(np.column_stack([Pb @ Fa["e1"], Pb @ Fa["e2"]]))
                    inter = Fa["poly"].intersection(poly_b, grid_size=grid)
                    min_area = max(Fa["min_area"], Fb["min_area"])
                    parts = self._polygon_parts(inter, min_area)
                    if parts and not opposite:
                        # both solids on the same side of a shared facet region
                        raise ValueError(
                            f"modules {ma['m']['index']} and {mb['m']['index']} "
                            f"overlap (facets {fa} / {fb}) — check the instructions")
                    for part in parts:
                        for piece in self._without_holes(part):
                            name = (f"contact_m{ma['m']['index']}"
                                    f"_m{mb['m']['index']}_{k_pair}")
                            k_pair += 1
                            outline = lift(Fa, piece)
                            regions[(a, fa)].append((outline, len(contacts)))
                            regions[(b, fb)].append((outline, len(contacts)))
                            contacts.append({"name": name, "faces": [None, None],
                                             "area": float(piece.area),
                                             "modules": (a, b)})

        # split loops in the assembly-wide point pool, wound like the facet
        pool = PointPool(tol)
        loops = []           # per module: [(pool loop, contact id or None)]
        for a, md in enumerate(mods):
            out = []
            for f, F in enumerate(md["faces"]):
                parts = regions[(a, f)]
                if not parts:
                    out.append(([pool.index(p) for p in md["X"][F["loop"]]], None))
                    continue
                pieces = list(parts)
                cut = union_all([Polygon(np.column_stack([o @ F["e1"], o @ F["e2"]]))
                                   for o, _ in parts], grid_size=grid)
                rest = F["poly"].difference(cut, grid_size=grid)
                for part in self._polygon_parts(rest, F["min_area"]):
                    for piece in self._without_holes(part):
                        pieces.append((lift(F, orient(piece, 1.0)), None))
                for outline, cid in pieces:
                    if newell(outline) @ F["n"] < 0.0:
                        outline = outline[::-1]
                    out.append((clean_loop(pool.index(p) for p in outline), cid))
            loops.append(out)

        # every pool point inside an edge goes into that edge
        Xp = np.asarray(pool.pts)
        for a, md in enumerate(mods):
            near = np.all((Xp >= md["lo"] - tol) & (Xp <= md["hi"] + tol), axis=1)
            split = insert_edge_points(Xp, [loop for loop, _ in loops[a]], tol,
                                       candidates=np.flatnonzero(near))
            loops[a] = [(loop, cid) for loop, (_, cid) in zip(split, loops[a])]

        # points that both of their lines pass straight through, in every
        # module using them, are dropped from all loops
        drop = self._straight_points(Xp, [[loop for loop, _ in lp] for lp in loops], tol)
        loops = [[([p for p in loop if p not in drop], cid) for loop, cid in lp]
                 for lp in loops]

        # per-module geometry: own points, face indices of the contacts
        out_modules = []
        for a, md in enumerate(mods):
            used = sorted({p for loop, _ in loops[a] for p in loop})
            remap = {old: new for new, old in enumerate(used)}
            m = dict(md["m"])
            m["X"] = Xp[used]
            m["I"] = [[remap[p] for p in loop] for loop, _ in loops[a]]
            m["contact_faces"] = {}
            for f, (_, cid) in enumerate(loops[a]):
                if cid is None:
                    continue
                c = contacts[cid]
                m["contact_faces"][f] = c["name"]
                c["faces"][c["modules"].index(a)] = (m["index"], f)
            out_modules.append(m)

        for c in contacts:
            c["faces"] = tuple(c["faces"])
            del c["modules"]
        return out_modules, contacts

    def plot_compatible_assembly(self, kind="TMS", instructions=None,
                                 show_point_labels=False, show_facet_labels=False,
                                 point_size=3, tol=1e-6):
        """k3d plot of compatible_assembly with an opacity slider: every
        module in its instruction colour, the contact surfaces (both
        copies) in CONTACT_COLOR."""
        assembled, _ = self.compatible_assembly(kind, instructions, tol)
        geometries = []
        for m in assembled:
            pc, sc = MODULE_COLORS[m["index"] % len(MODULE_COLORS)]
            contact = set(m["contact_faces"])
            free = [f for i, f in enumerate(m["I"]) if i not in contact]
            touch = [f for i, f in enumerate(m["I"]) if i in contact]
            geometries.append([m["X"], free,
                               {"name": f"module {m['index']} ({m['type']})",
                                "point_color": pc, "surface_color": sc}])
            if touch:
                geometries.append([m["X"], touch,
                                   {"name": f"module {m['index']} contacts",
                                    "point_color": pc,
                                    "surface_color": CONTACT_COLOR}])
        plot = self.plot_surfaces(geometries,
                                  show_point_labels=show_point_labels,
                                  show_facet_labels=show_facet_labels,
                                  surface_opacity=SURFACE_OPACITY,
                                  point_size=point_size)
        slider = ipywidgets.FloatSlider(value=SURFACE_OPACITY, min=0.0, max=1.0,
                                        step=0.05, description="opacity")
        for obj in plot.objects:
            if isinstance(obj, k3d.objects.Mesh):
                ipywidgets.jslink((slider, "value"), (obj, "opacity"))
        return ipywidgets.VBox([slider, plot])
