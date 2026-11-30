"""
ATENA CAE script export for the Waterbomb module.
"""
import numpy as np

from .line_topology import (PointPool, insert_edge_points, line_defects,
                            planarize_lines)


class Atena:

    #: geometry kinds exported to ATENA — the zero-thickness Z kinds and TM
    #: get no ATENA file
    ATENA_KINDS = ("TMS", "TMSB", "TMSE", "TMSEB")

    #: smallest sine of the turn between the first two lines of a surface
    #: (0.06 deg) — flatter corners cannot define ATENA's surface normal
    MIN_CORNER_SIN = 1e-3

    @staticmethod
    def build_atena_connectivity(face_connectivity, points=None):
        """
        Convert face-by-point connectivity into unique line connectivity and
        face-by-line connectivity, without repeating edges (even in reverse).

        With *points* given, the connectivity is additionally restructured
        for ATENA's orientation rule — the normal of a surface is the cross
        product of its first and second curves, respecting the right-hand
        rule — so that every surface normal points OUT of the solid:

        * the face loops are rewound into consistently outward-winding
          shells (adjacent faces traverse a shared edge in opposite
          directions, enclosed volume positive);
        * every surface's line list is rotated — flipping stored line
          directions where necessary — to start at a convex corner whose
          two lines BOTH run in the direction of the outward face loop,
          so cross(line 1, line 2) is the outward face normal.
        """
        faces = [[int(i) for i in face] for face in face_connectivity]
        if points is not None:
            faces = Atena._orient_faces_outward(points, faces)

        edge_to_idx = {}
        lines = []
        surfaces_by_lines = []

        for face in faces:
            n = len(face)
            face_line_ids = []
            for k in range(n):
                a = face[k]
                b = face[(k + 1) % n]
                key = (min(a, b), max(a, b))
                if key not in edge_to_idx:
                    edge_to_idx[key] = len(lines)
                    lines.append([a, b])
                face_line_ids.append(edge_to_idx[key])
            surfaces_by_lines.append(face_line_ids)

        if points is not None:
            Atena._orient_lines_for_outward_normals(
                points, faces, lines, surfaces_by_lines)

        return lines, surfaces_by_lines

    @staticmethod
    def _orient_faces_outward(points, faces):
        """Face loops rewound so every closed shell winds outward:
        adjacent faces traverse their shared edge in opposite directions
        and each shell's enclosed (divergence-theorem) volume is positive.
        Open or non-manifold meshes are returned unchanged."""
        X = np.asarray(points, dtype=float)
        edge_faces = {}
        for fi, face in enumerate(faces):
            n = len(face)
            for k in range(n):
                a, b = face[k], face[(k + 1) % n]
                edge_faces.setdefault((min(a, b), max(a, b)), []).append(fi)
        if any(len(fs) != 2 for fs in edge_faces.values()):
            return faces

        flip = [False] * len(faces)
        seen = [False] * len(faces)

        def directed_edges(fi):
            face = faces[fi]
            n = len(face)
            edges = [(face[k], face[(k + 1) % n]) for k in range(n)]
            return [(b, a) for a, b in edges] if flip[fi] else edges

        for root in range(len(faces)):
            if seen[root]:
                continue
            seen[root] = True
            comp, stack = [root], [root]
            while stack:
                fi = stack.pop()
                for a, b in directed_edges(fi):
                    for gi in edge_faces[(min(a, b), max(a, b))]:
                        if gi == fi or seen[gi]:
                            continue
                        # consistent shells traverse a shared edge oppositely
                        flip[gi] = (a, b) in directed_edges(gi)
                        seen[gi] = True
                        comp.append(gi)
                        stack.append(gi)
            vol = 0.0
            for fi in comp:
                loop = faces[fi][::-1] if flip[fi] else faces[fi]
                P = X[np.asarray(loop, dtype=int)]
                for k in range(1, len(loop) - 1):
                    vol += P[0] @ np.cross(P[k], P[k + 1])
            if vol < 0.0:
                for fi in comp:
                    flip[fi] = not flip[fi]

        return [faces[fi][::-1] if flip[fi] else faces[fi]
                for fi in range(len(faces))]

    @staticmethod
    def _orient_lines_for_outward_normals(points, faces, lines,
                                          surfaces_by_lines):
        """Flip stored line directions and rotate every surface's line
        list (both in place) so its first two lines follow the outward
        face loop around a convex corner — ATENA's surface normal, the
        cross product of the first and second curves by the right-hand
        rule, then points out of the solid.

        The cross product is invariant under negating BOTH vectors, so a
        surface normal is outward when its list starts at a convex corner
        with its two lines stored both forward or both backward along the
        loop, or at a reflex corner with exactly one of them reversed.
        Every face must pick one such (corner, direction pair); a line is
        shared between two faces, whose picks must agree on its stored
        direction — the picks are resolved by a backtracking search,
        preferring convex corners with both lines forward.

        A corner whose two lines turn by less than asin(MIN_CORNER_SIN)
        is no corner: a point inserted on an edge (a T-junction resolved
        by compatible_assembly) lies on a straight line up to rounding,
        and ATENA's normal from two nearly parallel lines is undefined —
        solidBrep then fails."""
        X = np.asarray(points, dtype=float)

        # options per face: (k, ((line id, direction), (line id, direction)))
        cand = []
        for face, ids in zip(faces, surfaces_by_lines):
            n = len(face)
            P = X[np.asarray(face, dtype=int)]
            nrm = np.zeros(3)             # Newell normal of the outward loop
            for k in range(n):
                nrm += np.cross(P[k], P[(k + 1) % n])
            convex, reflex = [], []
            for k in range(n):
                k1, k2 = (k + 1) % n, (k + 2) % n
                v1, v2 = P[k1] - P[k], P[k2] - P[k1]
                tol = (Atena.MIN_CORNER_SIN * np.linalg.norm(v1)
                       * np.linalg.norm(v2) * np.linalg.norm(nrm))
                turn = np.cross(v1, v2) @ nrm
                fwd1, fwd2 = (face[k], face[k1]), (face[k1], face[k2])
                rev1, rev2 = fwd1[::-1], fwd2[::-1]
                if turn > tol:
                    convex.append((k, ((ids[k], fwd1), (ids[k1], fwd2))))
                    convex.append((k, ((ids[k], rev1), (ids[k1], rev2))))
                elif turn < -tol:
                    reflex.append((k, ((ids[k], fwd1), (ids[k1], rev2))))
                    reflex.append((k, ((ids[k], rev1), (ids[k1], fwd2))))
            options = ([o for i, o in enumerate(convex) if i % 2 == 0]
                       + [o for i, o in enumerate(convex) if i % 2 == 1]
                       + reflex)   # both-forward at a convex corner first
            if not options:
                raise RuntimeError(
                    "a face with only degenerate corners cannot get an "
                    "outward ATENA surface normal")
            cand.append(options)

        # depth-first search, faces with the fewest options first; needed
        # maps line id -> [direction, use count] required by the picks so
        # far (two faces may require the SAME stored direction)
        order = sorted(range(len(faces)), key=lambda fi: len(cand[fi]))
        needed = {}
        picks = [[] for _ in faces]       # per face: constraints it added
        choice = [-1] * len(order)
        i, steps = 0, 0
        while 0 <= i < len(order):
            steps += 1
            if steps > 200 * len(faces) + 10000:
                raise RuntimeError(
                    "line orientation for outward ATENA surface normals "
                    "did not converge")
            fi = order[i]
            for e in picks[fi]:
                needed[e][1] -= 1
                if needed[e][1] == 0:
                    del needed[e]
            picks[fi] = []
            for j in range(choice[i] + 1, len(cand[fi])):
                _, pair = cand[fi][j]
                if all(e not in needed or needed[e][0] == d for e, d in pair):
                    for e, d in pair:
                        if e in needed:
                            needed[e][1] += 1
                        else:
                            needed[e] = [d, 1]
                        picks[fi].append(e)
                    choice[i] = j
                    break
            else:
                choice[i] = -1
                i -= 1
                continue
            i += 1
        if i < 0:
            raise RuntimeError(
                "no line orientation gives every surface an outward ATENA "
                "normal")

        for e, (d, _) in needed.items():
            lines[e] = list(d)
        for i, fi in enumerate(order):
            k = cand[fi][choice[i]][0]
            ids = surfaces_by_lines[fi]
            surfaces_by_lines[fi] = ids[k:] + ids[:k]

    # ── TMSEB bolt holes — parametrized circles / holes / ruled surfaces ──────

    @staticmethod
    def _polygon_contains(px, py, x, y):
        """Even-odd point-in-polygon test in 2-D face-plane coordinates."""
        inside = False
        n = len(px)
        for i in range(n):
            j = (i + 1) % n
            if (py[i] > y) != (py[j] > y):
                x_cross = px[i] + (y - py[i]) * (px[j] - px[i]) / (py[j] - py[i])
                if x < x_cross:
                    inside = not inside
        return inside

    def _find_pierced_facet(self, X, faces, centre, axis, radius, plane_tol=0.1):
        """(face index, snapped centre) of the face a bolt hole is cut
        into: perpendicular to the bolt *axis*, its plane within
        *plane_tol* of *centre*, the centre inside the face polygon — and
        the whole hole circle of *radius* around it too, so a circle
        crossing the facet boundary fails loudly here instead of silently
        producing an invalid surfaceHole.  The centre is snapped onto the
        facet plane (the far bolt exit 2c − p is exact only up to a small
        contact-plane asymmetry) so the hole circles lie exactly in the
        surface."""
        X = np.asarray(X, dtype=float)
        centre = np.asarray(centre, dtype=float)
        for f_idx, face in enumerate(faces):
            pts = X[np.asarray(face, dtype=int)]
            n = np.cross(pts[1] - pts[0], pts[-1] - pts[0])
            if np.linalg.norm(n) < 1e-9 * np.ptp(pts, axis=0).max() ** 2:
                # collinear first corner (a point inserted on an edge):
                # Newell normal of the whole loop
                n = sum(np.cross(pts[k], pts[(k + 1) % len(pts)])
                        for k in range(len(pts)))
            nrm = np.linalg.norm(n)
            if nrm < 1e-12:
                continue
            n /= nrm
            if abs(n @ axis) < 1.0 - 1e-6:          # face not ⟂ bolt axis
                continue
            d = (centre - pts[0]) @ n
            if abs(d) > plane_tol:
                continue
            e1 = pts[1] - pts[0]
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(n, e1)
            px, py = (pts - pts[0]) @ e1, (pts - pts[0]) @ e2
            cx, cy = (centre - pts[0]) @ e1, (centre - pts[0]) @ e2
            if not self._polygon_contains(px, py, cx, cy):
                continue
            theta = 2.0 * np.pi * np.arange(16) / 16
            if not all(
                self._polygon_contains(px, py,
                                       cx + radius * np.cos(t),
                                       cy + radius * np.sin(t))
                for t in theta
            ):
                raise ValueError(
                    f"bolt hole circle (r = {radius}) around {centre} crosses "
                    f"the boundary of facet {f_idx} — reduce the diameter or "
                    f"move the bolt (e_b / d1 / d2)"
                )
            return f_idx, centre - d * n
        raise ValueError(
            f"no facet perpendicular to the bolt axis contains {centre}"
        )

    @staticmethod
    def _atena_point(name, p, scale):
        p = np.asarray(p, dtype=float) * scale
        return f"{name} = point([{float(p[0])}, {float(p[1])}, {float(p[2])}]).Id"

    @staticmethod
    def _atena_circle(base, tag, centre_var, centre, radius, e1, e2, scale):
        """Commands drawing one full circle as TWO 180-degree arcs from a
        shared start point {base}_p_start_{tag} at centre + r·e1
        (joinIdenticalEndPoint joins the two computed arc ends at
        centre − r·e1 into one vertex).  The anglePoints at centre ± r·e2
        select the two halves.  Arc variables: {base}_circ_0_{tag} /
        {base}_circ_1_{tag}.  All circles of one bolt share e1 / e2, so
        coincident circles split at the same points and arc 0 / arc 1
        correspond geometrically."""
        cmds = [
            Atena._atena_point(f"{base}_p_start_{tag}",
                               centre + radius * e1, scale),
            Atena._atena_point(f"{base}_p_angle_0_{tag}",
                               centre + radius * e2, scale),
            Atena._atena_point(f"{base}_p_angle_1_{tag}",
                               centre - radius * e2, scale),
        ]
        for arc in (0, 1):
            cmds.append(
                f'{base}_circ_{arc}_{tag} = circularArc(method = "CenterStartAngle", '
                f"centerPoint = {centre_var}, startPoint = {base}_p_start_{tag}, "
                f'angleInDegrees = "180", anglePoint = {base}_p_angle_{arc}_{tag}, '
                f'joinIdenticalEndPoint = "True").Id'
            )
        return cmds

    def _atena_bolt_hole_commands(self, mod, k, pfx, s_free, s_contact,
                                  exit_pt, iface_pt, e1, e2,
                                  r_shaft, r_head, scale, groups):
        """Hole of bolt *k* through module *mod* (facets imported whole),
        appended to *groups* so the module block keeps the ATENA-required
        order — first every circle, then the surfaceHoles, then the
        surfaces.  Every module creates its OWN entities, including its
        own copy of the interface circle on the contact plane — the
        previously written layers are FROZEN while this module's layer is
        written, so the coincident copies are not joined.  Variables are
        named {mod}_b{k}_* with facet tags hc (facet with bolt head
        contact — the free surface) and nc (the contact facet, no head
        contact), circle tags h (head diameter) and b (bolt diameter):

        circles   h + b circles on the hc facet around a shared centre
                  point, and the b circle on the nc facet (the interface
                  circle), each as two 180-degree arcs
        holes     {mod}_sH_* — surfaceHole at the HEAD circle (hc facet)
                  and at the interface circle (nc facet)
        surfaces  the bearing annulus ({base}_ann_*) and the hole wall
                  through the thickness ({base}_wall_*), each pair of
                  half-surfaces a ruledSurface between the corresponding
                  arcs, ALWAYS with collapse = "True"

        The curve order of every ruled half-surface is chosen so its
        normal — cross product of the first curve's tangent and the
        ruling towards the second curve, right-hand rule — points OUT of
        the module plate: the annulus out of the free surface, the hole
        wall towards the bolt axis.  Arc 1 winds opposite to arc 0, so
        its curve order is always the reverse of arc 0's; both flip with
        the side of the connection (the plate lies on opposite sides of
        the hc facet for the ref and the new module).
        """
        base = f"{mod}_b{k}"
        circ = groups["circles"]
        circ.append(self._atena_point(f"{base}_center_hc", exit_pt, scale))
        circ += self._atena_circle(base, "h_hc", f"{base}_center_hc",
                                   exit_pt, r_head, e1, e2, scale)
        circ += self._atena_circle(base, "b_hc", f"{base}_center_hc",
                                   exit_pt, r_shaft, e1, e2, scale)
        circ.append(self._atena_point(f"{base}_center_nc", iface_pt, scale))
        circ += self._atena_circle(base, "b_nc", f"{base}_center_nc",
                                   iface_pt, r_shaft, e1, e2, scale)

        for surf, arc0, arc1 in (
            (s_free, f"{base}_circ_0_h_hc", f"{base}_circ_1_h_hc"),
            (s_contact, f"{base}_circ_0_b_nc", f"{base}_circ_1_b_nc"),
        ):
            groups["holes"].append(
                f"{mod}_sH_{len(groups['holes'])} = surfaceHole("
                f"surface = {pfx}s_{surf}, holeCurves = [{arc0}, {arc1}])")

        srf = groups["surfaces"]
        # +1 when the bolt axis (e1 x e2) runs from the hc facet INTO the
        # plate (ref module), -1 when out of it (new module)
        into = 1.0 if (np.asarray(iface_pt, dtype=float)
                       - np.asarray(exit_pt, dtype=float)) @ np.cross(e1, e2) > 0 else -1.0
        for name, c1, c2 in (
            ("ann",  *(("b_hc", "h_hc") if into > 0 else ("h_hc", "b_hc"))),
            ("wall", *(("b_nc", "b_hc") if into > 0 else ("b_hc", "b_nc"))),
        ):
            for arc, (ca, cb) in enumerate(((c1, c2), (c2, c1))):
                srf.append(
                    f"{base}_{name}_{arc} = ruledSurface("
                    f"curve1 = {base}_circ_{arc}_{ca}, "
                    f"curve2 = {base}_circ_{arc}_{cb}, "
                    f'collapse = "True").Id')

    def _atena_bolt_commands(self, k, p, c, q, u, e1, e2,
                             r_shaft, r_head, h_head, scale):
        """Closed bolt solid, variables named bolt{k}_*, built entirely
        from its OWN points / circles / surfaces: the ring circles on the
        two free-surface planes and on the contact plane, the bearing
        annuli and the hole walls are coincident copies of the module
        hole geometry — the module layers are FROZEN while the bolt layer
        is written, so ATENA does not join the identical entities, and
        the coincident surfaces make the meshes conform.  All lateral /
        ring surfaces are ruledSurfaces, ALWAYS with collapse = "True";
        only the two head cap disks are surfaceByEdges from their two
        arcs.  The solid is closed by solidBrep over the bolt layer.

        Every surface is oriented OUTWARD under ATENA's right-hand rule
        (normal = cross product of the first and second curves): the cap
        disks list first the arc whose winding gives the outward axial
        normal (-u for cap a, +u for cap b), and each ruled half-surface
        orders its curves so tangent(curve 1) x ruling(-> curve 2) points
        out of the bolt — axially for the bearing annuli, radially for
        the head bands and hole walls.  Arc 1 winds opposite to arc 0,
        so its curve order is always the reverse of arc 0's.

        Parameters: p / q — the snapped head-bearing exits on the two
        free surfaces; c — the interface point on the contact plane."""
        base = f"bolt{k}"
        cmds = []
        for name, centre in (("cap_a", p - h_head * u), ("a", p), ("c", c),
                             ("b", q), ("cap_b", q + h_head * u)):
            cmds.append(self._atena_point(f"{base}_center_{name}",
                                          centre, scale))
        for tag, cvar, centre, radius in (
            ("cap_a", "cap_a", p - h_head * u, r_head),
            ("h_a",   "a",     p,              r_head),
            ("b_a",   "a",     p,              r_shaft),
            ("b_c",   "c",     c,              r_shaft),
            ("b_b",   "b",     q,              r_shaft),
            ("h_b",   "b",     q,              r_head),
            ("cap_b", "cap_b", q + h_head * u, r_head),
        ):
            cmds += self._atena_circle(base, tag, f"{base}_center_{cvar}",
                                       centre, radius, e1, e2, scale)
        for cap, first, second in (("cap_a", 1, 0),   # arc 1 winds -u: outward
                                   ("cap_b", 0, 1)):  # arc 0 winds +u: outward
            cmds.append(f"{base}_s_{cap} = surfaceByEdges("
                        f"edges = [{base}_circ_{first}_{cap}, "
                        f"{base}_circ_{second}_{cap}]).Id")
        for name, c1, c2 in (
            ("head_a", "cap_a", "h_a"),   # head lateral band, side a
            ("ann_a",  "h_a",   "b_a"),   # bearing annulus, side a (+u)
            ("wall_a", "b_a",   "b_c"),   # hole wall, free surface a → interface
            ("wall_b", "b_c",   "b_b"),   # hole wall, interface → free surface b
            ("ann_b",  "b_b",   "h_b"),   # bearing annulus, side b (-u)
            ("head_b", "h_b",   "cap_b"), # head lateral band, side b
        ):
            for arc, (ca, cb) in enumerate(((c1, c2), (c2, c1))):
                cmds.append(
                    f"{base}_s_{name}_{arc} = ruledSurface("
                    f"curve1 = {base}_circ_{arc}_{ca}, "
                    f"curve2 = {base}_circ_{arc}_{cb}, "
                    f'collapse = "True").Id')
        return cmds

    @staticmethod
    def _surface_loop(lines, edge_ids):
        """Point loop of a surface given by consecutive line indices."""
        segs = [tuple(int(v) for v in lines[e]) for e in edge_ids]
        a, b = segs[0]
        if b not in segs[1]:
            a, b = b, a
        loop = [a, b]
        for s0, s1 in segs[1:-1]:
            if loop[-1] not in (s0, s1):
                raise ValueError(f"surface lines {list(edge_ids)} are not consecutive")
            loop.append(s1 if s0 == loop[-1] else s0)
        if set(segs[-1]) != {loop[-1], loop[0]}:
            raise ValueError(f"surface lines {list(edge_ids)} do not close a loop")
        return loop

    def _clean_geometry(self, geo, tol):
        """*geo* without duplicated points or lines and without a line
        crossing or touching another one away from their common end
        points.  A geometry of lines only (reinforcement bars) is split
        at every crossing, T-junction and overlap (planarize_lines); a
        geometry with surfaces gets each point lying inside an edge
        inserted into the surface loops that use the edge, and its lines
        rebuilt (surface order and indices unchanged).  Two edges of a
        solid crossing each other make no valid solid and raise.  A clean
        geometry is returned unchanged."""
        if "points" not in geo or not geo.get("lines"):
            return geo
        pts = np.asarray(geo["points"], dtype=float)
        defects = line_defects(pts, geo["lines"], tol)
        if not defects:
            return geo
        layer = geo["layer_name"]
        geo = dict(geo)
        if not geo.get("surfaces"):
            geo["points"], geo["lines"] = planarize_lines(pts, geo["lines"], tol)
        else:
            if "crossing" in defects:
                raise ValueError(f"layer {layer}: {defects['crossing']} pairs of "
                                 f"surface edges cross — not a valid solid")
            pool = PointPool(tol)
            merged = [pool.index(p) for p in pts]
            loops = [[merged[i] for i in self._surface_loop(geo["lines"], s)]
                     for s in geo["surfaces"]]
            P = np.asarray(pool.pts)
            loops = insert_edge_points(P, loops, tol)
            lines, surfaces = self.build_atena_connectivity(loops, P)
            used = sorted({i for ln in lines for i in ln})
            remap = {old: new for new, old in enumerate(used)}
            geo["points"] = P[used]
            geo["lines"] = [[remap[a], remap[b]] for a, b in lines]
            geo["surfaces"] = surfaces
        left = line_defects(geo["points"], geo["lines"], tol)
        if left:
            raise ValueError(f"layer {layer}: line topology still has {left}")
        print(f"  {layer}: fixed " + ", ".join(f"{v} {k}" for k, v in defects.items()))
        return geo

    @staticmethod
    def atena_names(geometries):
        """Variable names create_atena_file gives the entities of
        *geometries*: per geometry (p, l, s, v) — p(i), l(i), s(i) name its
        point / line / surface i, v its solid.  The numbers are ATENA's
        own, from 1 and counted over the whole script per entity type
        ({prefix}s_n is surface n of the model); with 'commands' in any
        geometry, which make entities not counted here, every geometry
        counts from 0 instead.  A geometry's surface count must be final
        (cleaning keeps it), its point and line counts only for p and l."""
        atena = not any(g.get("commands") for g in geometries)
        first = {"p": 1, "l": 1, "s": 1, "v": 1}
        out = []
        for g_idx, geo in enumerate(geometries):
            pfx = geo.get("prefix") or f"g{g_idx}_"
            start = {k: (n if atena else 0) for k, n in first.items()}
            out.append(tuple(
                (lambda i, pfx=pfx, k=k, n=start[k]: f"{pfx}{k}_{n + i}") for k in "pls")
                + (f"{pfx}v_{start['v']}",))
            first["p"] += len(geo.get("points", []))
            first["l"] += len(geo.get("lines") or [])
            first["s"] += len(geo.get("surfaces") or [])
            first["v"] += bool(geo.get("surfaces") or geo.get("solid"))
        return out

    def create_atena_file(self, geometries, filepath, header=None, tol=None,
                          interfaces=None):
        """
        Write an ATENA script for one or more geometries.

        Parameters
        ----------
        geometries : list of dict, each with keys:
            'points'     : (N, 3) array of node coordinates — optional
            'lines'      : list of [start_idx, end_idx] — optional
            'surfaces'   : list of lists of line indices — optional; a
                           geometry without surfaces (e.g. reinforcement
                           bars) writes points and lines only, no solid
            'surface_names' : {surface index: name} — ATENA names of
                           single surfaces (e.g. the contact surfaces) —
                           optional
            'commands'   : extra ATENA command strings written after the
                           surfaces, before the solid (bolt holes, circles,
                           ruled surfaces, ...) — optional
            'solid'      : force a solidBrep even without 'surfaces' (a
                           geometry built entirely from 'commands') — optional
            'prefix'     : variable-name prefix of the geometry's points /
                           lines / surfaces / solid (e.g. "m0_" → m0_p_*,
                           m0_l_*, m0_s_*, m0_v_*) — optional, default g{i}_
            'layer_name' : str
        filepath : str
        header : list of str written as '#' comment lines at the top of
                 the script — optional
        tol    : distance below which two points are the same — optional,
                 default 1e-9 times the extent of the model
        interfaces : surface pairs ((geometry, surface), (geometry,
                 surface)) — indices into *geometries* and their
                 'surfaces' — joined by an ATENA interface — optional

        Within every layer no point and no line is written twice, and no
        line crosses or touches another one away from their common end
        points: a geometry with such defects is repaired before it is
        written (_clean_geometry — crossing lines are split at a new
        point), and the repairs are printed.

        The names carry ATENA's own numbers: ATENA counts points, lines,
        surfaces and solids from 1, each over the whole model in the order
        they are made, so {prefix}s_n is surface n of the model (m0_s_1 is
        surface 1, the first surface of module 1 follows the last of
        module 0).  A script with 'commands' (TMSEB bolt holes and bolts)
        makes entities the writer does not count; its names count from 0
        within each geometry instead (atena_names).

        The solid of a geometry is solidBrep(surfaces = [...]) over its own
        surface variables; a geometry with 'commands' (whose surfaces come
        partly from the commands) takes the whole layer instead,
        solidBrep(surfaces = "{layer_name}").

        Every geometry lives in its own layer with its OWN points / lines /
        surfaces / volume.  Before a geometry is written, its layer is
        created and ALL previously written layers are FROZEN — coincident
        entities of different geometries (the bolt/module contact surfaces)
        are therefore not joined and cause no conflicts.  All layers are
        unfrozen again at the end of the script.

        The *interfaces* come last, once every solid exists: a layer
        "interface" and interfaces3dAuto(surfacePairs = [[a, b], ...]) over
        the surface variables, which hold ATENA's surface Ids (only
        external surfaces of solids can form an interface).
        """
        if tol is None:
            P = [np.asarray(g["points"], dtype=float).reshape(-1, 3)
                 for g in geometries if len(g.get("points", [])) > 0]
            extent = np.ptp(np.vstack(P), axis=0).max() if P else 1.0
            tol = 1e-9 * max(extent, 1e-12)
        geometries = [self._clean_geometry(g, tol) for g in geometries]
        names_of = self.atena_names(geometries)

        lines_out = [f"# {line}".rstrip() for line in header or []]
        if lines_out:
            lines_out.append("")
        written_layers = []

        for g_idx, geo in enumerate(geometries):
            pts = np.asarray(geo["points"]) if "points" in geo else np.zeros((0, 3))
            lns = geo.get("lines") or []
            surfaces = geo.get("surfaces") or []
            names = geo.get("surface_names") or {}
            layer_name = geo["layer_name"]
            p_, l_, s_, v_ = names_of[g_idx]

            if g_idx == 0:
                lines_out.append(
                    f'layerEdit(name = "Layer 1", parameter = "Name", value = "{layer_name}")'
                )
            else:
                lines_out.append(f'layer(name = "{layer_name}")')
            lines_out.append(
                f'layerEdit(name = "{layer_name}", parameter = "IsActive", value = "True")'
            )
            if written_layers:
                # freeze all previous geometries: earlier layers are already
                # frozen from the previous blocks, only the last one is new
                lines_out.append(
                    f'layerEdit(name = "{written_layers[-1]}", '
                    f'parameter = "IsFrozen", value = "True")'
                )
            written_layers.append(layer_name)

            for i, p in enumerate(pts):
                lines_out.append(
                    f"{p_(i)} = point([{float(p[0])}, {float(p[1])}, {float(p[2])}]).Id"
                )

            for i, (s, e) in enumerate(lns):
                lines_out.append(
                    f"{l_(i)} = line(startPoint = {p_(int(s))}, endPoint = {p_(int(e))}).Id"
                )

            for i, edge_ids in enumerate(surfaces):
                edge_str = ", ".join(l_(j) for j in edge_ids)
                name = f', name = "{names[i]}"' if i in names else ""
                lines_out.append(
                    f"{s_(i)} = surfaceByEdges(edges = [{edge_str}]{name}).Id")

            lines_out.extend(geo.get("commands") or [])

            if surfaces and not geo.get("commands"):
                surf_str = ", ".join(s_(i) for i in range(len(surfaces)))
                lines_out.append(f"{v_} = solidBrep(surfaces = [{surf_str}]).Id")
            elif surfaces or geo.get("solid"):
                # surfaces also made by the commands (bolt holes, bolts):
                # the solid takes every surface of the layer
                lines_out.append(f'{v_} = solidBrep(surfaces = "{layer_name}").Id')
            lines_out.append("")

        for name in written_layers[:-1]:
            lines_out.append(
                f'layerEdit(name = "{name}", parameter = "IsFrozen", value = "False")'
            )

        if interfaces:
            pairs = ", ".join(f"[{names_of[ga][2](sa)}, {names_of[gb][2](sb)}]"
                              for (ga, sa), (gb, sb) in interfaces)
            lines_out += ["", 'layer(name = "interface")',
                          f"interfaces3dAuto(surfacePairs = [{pairs}])"]

        with open(filepath, "w") as f:
            f.write("\n".join(lines_out))

        print(f"ATENA file written to: {filepath} ({len(geometries)} geometries)")

    def create_atena_assembly_file(self, kind="TMSE", instructions=None,
                                   filepath="atena_waterbomb_assembly.txt",
                                   scale=1e-3, reinforcement=True, bolts=True,
                                   compatible=None, tol=1e-6):
        """
        Write an ATENA script for an instruction assembly (see
        assembly_instructions.py), one layer per module plus one layer per
        module and rebar direction:

            module_0, module_1, ...        catalogue surfaces + solid
            module_0_warp, module_0_weft   reinforcement bars (lines only),
            ...                            all reinforcement heights merged

        Only the kinds of ATENA_KINDS (TMS / TMSB / TMSE / TMSEB) are exported;
        the zero-thickness Z kinds and TM get no ATENA file.  The rebar
        layers are written unless *reinforcement* is False.
        Missing reinforcement is computed with the constructor's inputs
        (l_x / l_y grid spacings, c_reinf boundary setback, margin) —
        call compute_<kind>_LR first to override them per call.

        For TMSEB and TMSB (unless *bolts* is False) every connection bolt
        of the assembly (assembly_bolts) is exported too, fully parametrized.
        Every geometry owns ALL of its entities — before each new layer
        is written, the previously written layers are frozen, so the
        coincident contact copies are not joined:

            module layers   get the bolt holes cut in — on the facet the
                            head bears on a surfaceHole at the HEAD
                            diameter plus the annulus ring under the head
                            (ruledSurface, collapse always "True"), on
                            the contact facet a surfaceHole at the
                            module's OWN interface circle, and the hole
                            wall through the thickness
            bolt_0, ...     one layer per bolt — its OWN circles on the
                            cap / free-surface / contact planes, cap
                            disks, head lateral bands, bearing annuli and
                            hole walls (all ruled surfaces, collapse
                            always "True"), closed by a solidBrep over
                            the layer; the annuli / walls coincide
                            exactly with the module hole surfaces, so
                            the meshes conform

        With *compatible* the contact facets are split first
        (compatible_assembly): every region where two modules touch is
        one surface in each module, both copies built from the same
        points and named alike in ATENA (contact_m{i}_m{j}_{k}), and the
        pairs are listed as comments at the top of the script under their
        surface variables (ATENA's surface numbers when the script has no
        bolt commands) and joined by interfaces at the end of the script
        (layer "interface", interfaces3dAuto).  TMS modules touch on
        facets that overlap only partly, so *compatible* defaults to True
        for them; the extended kinds TMSE / TMSEB match their contact
        facets by construction and default to False.  TMSB defaults to
        False too: it is written exactly like TMSEB (whole facets, frozen
        layers, the same bolt blocks, no interfaces), the build that runs
        in ATENA — the compatible TMSB script stopped at its first bolt
        circle (circularArc returned a list).

        Parameters
        ----------
        kind         : geometry kind (TMS / TMSB / TMSE / TMSEB)
        instructions : list of [ref, new, quadrant, type] entries; with an
                       empty (or missing) list only module 0 is exported
        filepath     : output path
        scale        : coordinate scale factor (default 1e-3 — mm to m)
        reinforcement: include the rebar layers (default True)
        bolts        : include the bolt holes + bolt solids (TMSEB / TMSB,
                       default True)
        compatible   : split the contact facets into identical contact
                       surfaces (default None — True for TMS only)
        """
        if kind not in self.ATENA_KINDS:
            raise ValueError(f"no ATENA file for {kind!r} — use one of {self.ATENA_KINDS}")
        assembled = self.assemble_instructions(kind, instructions, tol)
        if compatible is None:
            compatible = kind == "TMS"
        if compatible:
            assembled, contacts = self.compatible_assembly(assembled=assembled,
                                                           tol=tol)

        # every point of a module lying inside one of its edges goes into
        # that edge, so no line of a module touches another one away from
        # their end points (face indices unchanged)
        assembled = [dict(m, I=insert_edge_points(
                         m["X"], [[int(i) for i in f] for f in m["I"]], tol))
                     for m in assembled]

        geometries = []
        module_geo = {}
        for m in assembled:
            lines, surfaces_by_lines = self.build_atena_connectivity(
                m["I"], m["X"])
            # keep only points referenced by a line: the TMSEB node set also
            # carries the free bolt marker points, and a placed module's
            # markers sit at the UNSNAPPED bolt exits — within joining
            # tolerance of the snapped hole circle points, which would pull
            # the circles off the facet plane
            used = sorted({idx for seg in lines for idx in seg})
            remap = {old: new for new, old in enumerate(used)}
            geo = {
                "points"     : np.asarray(m["X"])[used] * scale,
                "lines"      : [[remap[a], remap[b]] for a, b in lines],
                "surfaces"   : surfaces_by_lines,
                "surface_names": m.get("contact_faces", {}),
                "layer_name" : f"module_{m['index']}",
                "prefix"     : f"m{m['index']}_",
            }
            module_geo[m["index"]] = (len(geometries), geo, m)
            geometries.append(geo)

            if not (reinforcement and "X_LR" in m):
                continue
            for direction in ("warp", "weft"):
                pts, segs = [], []
                for per_dir in m["X_LR"].values():
                    Xb, Ib = per_dir[direction]
                    if len(Ib) == 0:
                        continue
                    offset = sum(len(p) for p in pts)
                    pts.append(np.asarray(Xb, dtype=float))
                    segs.extend((np.asarray(Ib, dtype=int) + offset).tolist())
                if not segs:
                    continue
                geometries.append({
                    "points"     : np.vstack(pts) * scale,
                    "lines"      : segs,
                    "layer_name" : f"module_{m['index']}_{direction}",
                    "prefix"     : f"m{m['index']}_{direction}_",
                })

        if bolts and kind in ("TMSEB", "TMSB"):
            hole_groups = {}
            for k, bolt in enumerate(self.assembly_bolts(assembled=assembled,
                                                         tol=tol, kind=kind)):
                axis = bolt["axis"]
                p, c, q = axis["exit_ref"], axis["interface"], axis["exit_new"]
                u, e1, e2 = self._bolt_frame(p, c)
                # the bolt pierces both modules of the connection: ref side
                # from p (free surface) to c, new side from c to q — the
                # free exits snapped onto the found facet plane
                exits = {}
                for m_idx, exit_pt in ((bolt["ref"], p), (bolt["new"], q)):
                    g_idx, geo, m = module_geo[m_idx]
                    s_free, exit_pt = self._find_pierced_facet(
                        m["X"], m["I"], exit_pt, u, bolt["r_head"])
                    s_contact, _ = self._find_pierced_facet(
                        m["X"], m["I"], c, u, bolt["r_shaft"])
                    exits[m_idx] = exit_pt
                    self._atena_bolt_hole_commands(
                        f"m{m_idx}", k, geo["prefix"], s_free, s_contact,
                        exit_pt, c, e1, e2,
                        bolt["r_shaft"], bolt["r_head"], scale,
                        hole_groups.setdefault(
                            m_idx, {"circles": [], "holes": [], "surfaces": []}))
                geometries.append({
                    "layer_name": f"bolt_{k}",
                    "prefix"    : f"bolt{k}_",
                    "solid"     : True,
                    "commands"  : self._atena_bolt_commands(
                        k, exits[bolt["ref"]], c, exits[bolt["new"]],
                        u, e1, e2, bolt["r_shaft"], bolt["r_head"],
                        bolt["h_head"], scale),
                })
            # module blocks: every circle first, then the surfaceHoles,
            # then the annulus / wall ruled surfaces
            for m_idx, groups in hole_groups.items():
                _, geo, _ = module_geo[m_idx]
                geo["commands"] = (groups["circles"] + groups["holes"]
                                   + groups["surfaces"])

        header, interfaces = [], None
        if compatible:
            names = self.atena_names(geometries)
            s_name = {i: names[g_idx][2] for i, (g_idx, _, _) in module_geo.items()}
            numbered = not any(g.get("commands") for g in geometries)
            header.append(f"{kind} assembly, {len(contacts)} contact surface "
                          f"pairs (identical copies, same name"
                          + ("; m*_s_n is ATENA surface n" if numbered else "")
                          + "), joined by interfaces at the end:")
            header += [f"  {c['name']}: {s_name[i](fi)} = {s_name[j](fj)}"
                       for c in contacts for (i, fi), (j, fj) in [c["faces"]]]
            # (geometry, surface) pairs in surface order, as ATENA numbers them
            interfaces = sorted(
                tuple((module_geo[i][0], f) for i, f in c["faces"])
                for c in contacts)
        self.create_atena_file(geometries, filepath, header,
                               interfaces=interfaces)
