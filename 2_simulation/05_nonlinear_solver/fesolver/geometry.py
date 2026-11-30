"""Assembly geometry for the solver (step 1 of the README).

The modules of an instruction assembly are taken from the ``waterbomb``
package exactly as the ATENA export takes them: ``assemble_instructions``
gives every module its node array ``X`` and its face loops ``I`` after the
rigid motion of the instruction.  Here each module becomes a closed solid
with outward facets (duplicate points merged, degenerate loops dropped, the
winding of the ATENA orientation routine), the coincident facets of two
modules are paired, and the outer skin is triangulated for the mesher's
surface definition and for the results explorer.
"""
from __future__ import annotations

import numpy as np

#: the ATENA unit assembly of atena/export: one full module and the
#: four quarters at its corners (``inputs/symmetric_inputs.json`` -> assembly.unit)
UNIT = [[0, 1, 1, "Q_ur"], [0, 2, 2, "Q_ul"], [0, 3, 3, "Q_ll"], [0, 4, 4, "Q_lr"]]


def _newell(P):
    """Area-weighted normal of a planar polygon (Newell), any winding."""
    n = np.zeros(3)
    for i in range(len(P)):
        p, q = P[i], P[(i + 1) % len(P)]
        n += np.cross(p, q)
    return 0.5 * n


def _merge_points(X, faces, tol):
    """Merge coincident points (within ``tol``) and drop loops that collapse."""
    key = np.round(X / tol).astype(np.int64)
    first, remap, keep = {}, np.empty(len(X), dtype=int), []
    for i, k in enumerate(map(tuple, key)):
        if k in first:
            remap[i] = first[k]
        else:
            first[k] = len(keep)
            remap[i] = len(keep)
            keep.append(i)
    Xm = X[keep]
    out = []
    for f in faces:
        loop = []
        for v in (int(remap[i]) for i in f):
            if not loop or loop[-1] != v:
                loop.append(v)
        if len(loop) > 1 and loop[0] == loop[-1]:
            loop.pop()
        if len(loop) >= 3 and np.linalg.norm(_newell(Xm[loop])) > tol * tol:
            out.append(loop)
    return Xm, out


def assembly_solids(mod, kind="TMSE", instructions=None, tol=1e-6, web=None):
    """Closed solids of an instruction assembly.

    Returns one dict per module (module 0 first): ``index``, ``type``,
    ``transform`` (A, b), ``X`` (n, 3) merged points, ``faces`` (loops, outward
    winding), ``normals`` (f, 3) unit outward normals, ``areas`` (f,),
    ``centroids`` (f, 3) and ``volume``.  The orientation routine of the
    ATENA export (``_orient_faces_outward``) does the winding; its result is
    verified by the signed volume, which has to be positive.
    """
    from waterbomb.symmetric.atena import Atena

    modules = mod.assemble_instructions(kind, instructions if instructions is not None else [], tol)
    out = []
    for m in modules:
        X = np.asarray(m["X"], dtype=float)
        faces = [list(map(int, f)) for f in m["I"] if len(f) >= 3]
        X, faces = _merge_points(X, faces, tol)
        faces = Atena._orient_faces_outward(X, faces)
        normals = np.array([_newell(X[f]) for f in faces])
        areas = np.linalg.norm(normals, axis=1)
        normals = normals / areas[:, None]
        volume = sum(X[f[0]] @ np.cross(X[f[k]], X[f[k + 1]]) for f in faces for k in range(1, len(f) - 1)) / 6.0
        if volume <= 0:
            raise ValueError(f"module {m['index']} ({m['type']}): facets not oriented outward (volume {volume:.3g})")
        out.append(dict(index=int(m["index"]), type=m["type"], transform=m["transform"], X=X, faces=faces,
                        normals=normals, areas=areas,
                        centroids=np.array([X[f].mean(axis=0) for f in faces]), volume=float(volume),
                        X_LR=m.get("X_LR")))
    if web and (web.get("t_xz") or web.get("t_yz")):
        if len(out) != 1:
            raise ValueError("a web is modelled on a single module only (model: single module)")
        out.append(web_solid(mod, web, index=len(out), tol=tol))
    return out


def _clip_halfplane(P, c, z_top, tol=1e-9):
    """The plan polygon P (k x 2) where the plane c = (c_0, c_x, c_y) lies at or below z_top (Sutherland-Hodgman)."""
    f = lambda p: c[0] + c[1] * p[0] + c[2] * p[1] - z_top                 # noqa: E731
    out = []
    for k in range(len(P)):
        a, b = P[k], P[(k + 1) % len(P)]; fa, fb = f(a), f(b)
        if fa <= tol:
            out.append(a)
        if (fa < -tol and fb > tol) or (fa > tol and fb < -tol):
            out.append(a + (b - a) * fa / (fa - fb))
    return np.array(out) if len(out) >= 3 else np.zeros((0, 2))


def web_solid(mod, web, index=1, tol=1e-6):
    """The web of a single module as a closed solid of its own, bonded to the module where it stands on its upper facets
    (``touching_facets`` finds the overlaps). ``web`` = {"t_xz": mm, "t_yz": mm, "z_top": mm}: the plates of the package's
    pocket (waterbomb.symmetric.web: over facets I, II, IV, V, floor = the upper surface of the module), the top flat at
    z_top where given (the WB1.0 of the ATENA deck: t_xz 15, z_top 144.6) instead of the package's cap, the plan pieces
    clipped where the floor rises above the top. No rovings: the web is plain concrete."""
    from waterbomb.symmetric.atena import Atena
    t_xz, t_yz = float(web.get("t_xz") or 0.0), float(web.get("t_yz") or 0.0)
    pieces = mod.web_pieces(mod.web_rects(t_xz, t_yz))
    z_top = web.get("z_top")
    if z_top is not None:
        z_top = float(z_top); clipped = []
        for name, P, floor, _ in pieces:
            Q = _clip_halfplane(np.asarray(P, float), floor, z_top)
            if len(Q) >= 3 and abs(_shoelace(Q)) > 1e-9:
                clipped.append((name, Q, floor, (z_top, 0.0, 0.0)))
        pieces = clipped
    mod.X_ur_WEB, mod.I_ur_SURFACES_WEB = mod._column_solid(pieces)
    mod.t_xz, mod.t_yz = t_xz, t_yz
    X, I = mod.catalogue_web("E")
    X = np.asarray(X, float); faces = [list(map(int, f)) for f in I if len(f) >= 3]
    X, faces = _merge_points(X, faces, tol)
    faces = Atena._orient_faces_outward(X, faces)
    normals = np.array([_newell(X[f]) for f in faces]); areas = np.linalg.norm(normals, axis=1); normals = normals / areas[:, None]
    volume = sum(X[f[0]] @ np.cross(X[f[k]], X[f[k + 1]]) for f in faces for k in range(1, len(f) - 1)) / 6.0
    if volume <= 0:
        raise ValueError(f"the web: facets not oriented outward (volume {volume:.3g})")
    return dict(index=int(index), type="W", transform=(np.eye(3), np.zeros(3)), X=X, faces=faces, normals=normals, areas=areas,
                centroids=np.array([X[f].mean(axis=0) for f in faces]), volume=float(volume), X_LR=None)


def polyhedron_solid(X, faces, index, type_="X", tol=1e-6, role=None):
    """A closed solid of its own from its corners and planar faces (an MDO thickening, for instance), in the record of the
    solids: faces merged on coincident corners and turned outward, normals, areas, centroids, volume; no rovings (bars of the case
    lay them). Bonded to the solids it touches where the case's tie says so."""
    from waterbomb.symmetric.atena import Atena
    X = np.asarray(X, float); faces = [list(map(int, f)) for f in faces if len(f) >= 3]
    X, faces = _merge_points(X, faces, tol)
    faces = Atena._orient_faces_outward(X, faces)
    normals = np.array([_newell(X[f]) for f in faces]); areas = np.linalg.norm(normals, axis=1); normals = normals / areas[:, None]
    volume = sum(X[f[0]] @ np.cross(X[f[k]], X[f[k + 1]]) for f in faces for k in range(1, len(f) - 1)) / 6.0
    if volume <= 0:
        raise ValueError(f"solid {index} ({type_}): facets not oriented outward (volume {volume:.3g})")
    out = dict(index=int(index), type=type_, transform=(np.eye(3), np.zeros(3)), X=X, faces=faces, normals=normals, areas=areas,
               centroids=np.array([X[f].mean(axis=0) for f in faces]), volume=float(volume), X_LR=None)
    if role:
        out["role"] = role
    return out


def extra_solids(extra, start):
    """The solids of a case's ``extra_solids`` ([{X, faces, type, role}]), indexed from ``start`` after the modules."""
    return [polyhedron_solid(e["X"], e["faces"], start + k, e.get("type", "X"), role=e.get("role")) for k, e in enumerate(extra or [])]


def _shoelace(P):
    return 0.5 * float(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]))


def touching_facets(solids, tol_plane=1e-3, tol_area=1e-6):
    """Pairs ``(i, fi, j, fj)`` of facets of two different modules that touch: the
    normals antiparallel, the planes coincident within ``tol_plane`` [mm], and the
    two polygons overlapping by more than ``tol_area`` of the smaller facet.  These
    are the bonded interfaces.  TMSE contact facets are identical polygons, TMS
    contact facets overlap only in part (about 80 percent of their area), and the
    ties act on the overlap: a slave node outside the master facet stays free.
    ``touching_facets.overlaps`` keeps the overlap area of every pair of the last
    call."""
    from shapely.geometry import Polygon

    def frame(n):
        t = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
        e1 = np.cross(n, t)
        e1 /= np.linalg.norm(e1)
        return e1, np.cross(n, e1)

    pairs, overlaps = [], {}
    boxes = [[(s["X"][f].min(axis=0), s["X"][f].max(axis=0)) for f in s["faces"]] for s in solids]
    for a in range(len(solids)):
        A = solids[a]
        for b in range(a + 1, len(solids)):
            B = solids[b]
            for fi, nA in enumerate(A["normals"]):
                loA, hiA = boxes[a][fi]
                for fj, nB in enumerate(B["normals"]):
                    if nA @ nB > -1.0 + 1e-6:                                   # not antiparallel
                        continue
                    loB, hiB = boxes[b][fj]
                    if np.any(loA > hiB + tol_plane) or np.any(loB > hiA + tol_plane):   # boxes apart
                        continue
                    o = A["centroids"][fi]
                    if abs((B["centroids"][fj] - o) @ nA) > tol_plane:            # not the same plane
                        continue
                    e1, e2 = frame(nA)
                    PA = Polygon([((p - o) @ e1, (p - o) @ e2) for p in A["X"][A["faces"][fi]]])
                    PB = Polygon([((p - o) @ e1, (p - o) @ e2) for p in B["X"][B["faces"][fj]]])
                    if not (PA.is_valid and PB.is_valid):
                        PA, PB = PA.buffer(0), PB.buffer(0)
                    area = PA.intersection(PB).area
                    if area > tol_area * min(PA.area, PB.area):
                        pairs.append((A["index"], fi, B["index"], fj))
                        overlaps[pairs[-1]] = float(area)
    touching_facets.overlaps = overlaps
    return sorted(pairs)


BOLTED = ("TMSEB", "TMSB")        #: kinds whose modules are bolted on the overlap of their plates


def _facet_containing(solid, p, tol=1e-4):
    """Index of the facet whose plane holds ``p`` and whose polygon contains it, or None."""
    from shapely.geometry import Point, Polygon
    for fi, (f, n, c) in enumerate(zip(solid["faces"], solid["normals"], solid["centroids"])):
        if abs((p - c) @ n) > tol:
            continue
        t = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
        e1 = np.cross(n, t); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
        P = Polygon([((q - c) @ e1, (q - c) @ e2) for q in solid["X"][f]])
        if not P.is_valid:
            P = P.buffer(0)
        if P.buffer(tol).contains(Point((p - c) @ e1, (p - c) @ e2)):
            return fi
    return None


def bolt_records(mod, kind, instructions, solids, pairs=None, tol=1e-4):
    """The bolts of a TMSEB or TMSB assembly as records of the solver, and the
    holes they cut into the module solids.

    Every connection bolt of ``mod.assembly_bolts`` (the bolt geometry of the
    package: interface point on the contact plane, the exits through both plates
    along the axis, shaft and head radii) becomes one record with the modules it
    joins, its axis ``u`` from the exit of the reference module to the exit of
    the placed module, the plate thicknesses ``t_ref`` and ``t_new`` along the
    axis, the touching pair its interface point lies on, the exit facet of each
    plate and the index of its hole in each module.  Each module solid receives
    ``holes``, one entry ``{p0, p1, r, bolt}`` per bolt through it with ``p0`` the
    interface point and ``p1`` the exit, which the mesher cuts out.  Kinds without
    bolts return an empty list and no holes."""
    for s in solids:
        s["holes"] = []
    if kind not in BOLTED:
        return []
    by = {s["index"]: s for s in solids}
    pairs = touching_facets(solids) if pairs is None else pairs
    out = []
    for b in mod.assembly_bolts(instructions=instructions, kind=kind):
        ax = {k: np.asarray(v, dtype=float) for k, v in b["axis"].items()}
        i, j = int(b["ref"]), int(b["new"])
        u = ax["exit_new"] - ax["exit_ref"]
        u /= np.linalg.norm(u)
        pair = next((p for p in pairs if {p[0], p[2]} == {i, j}
                     and abs((ax["interface"] - by[p[0]]["centroids"][p[1]]) @ by[p[0]]["normals"][p[1]]) < tol
                     and _facet_containing(by[p[0]], ax["interface"], tol) == p[1]), None)
        rec = dict(index=len(out), ref=i, new=j, quadrant=int(b["quadrant"]), entry=int(b["entry"]), side=b["side"],
                   exit_ref=ax["exit_ref"], interface=ax["interface"], exit_new=ax["exit_new"], u=u,
                   r_b=float(b["r_shaft"]), r_head=float(b["r_head"]), h_head=float(b["h_head"]),
                   t_ref=float(np.linalg.norm(ax["interface"] - ax["exit_ref"])), t_new=float(np.linalg.norm(ax["exit_new"] - ax["interface"])),
                   pair=tuple(int(v) for v in pair) if pair is not None else None,
                   exit_facet={i: _facet_containing(by[i], ax["exit_ref"], tol), j: _facet_containing(by[j], ax["exit_new"], tol)},
                   contact_facet={i: _facet_containing(by[i], ax["interface"], tol), j: _facet_containing(by[j], ax["interface"], tol)},
                   hole={})
        for m, p1 in ((i, ax["exit_ref"]), (j, ax["exit_new"])):
            if rec["exit_facet"][m] is None or rec["contact_facet"][m] is None:
                raise ValueError(f"bolt {rec['index']} (m{i}-m{j}): its axis does not pierce module {m} on a facet")
            rec["hole"][m] = len(by[m]["holes"])
            by[m]["holes"].append(dict(p0=ax["interface"].copy(), p1=np.asarray(p1, dtype=float).copy(), r=rec["r_b"], bolt=rec["index"]))
        out.append(rec)
    return out


def bolts_json(bolts):
    """The bolt records as plain lists for the pages."""
    return [dict(index=b["index"], ref=b["ref"], new=b["new"], quadrant=b["quadrant"], entry=b["entry"], side=b["side"],
                 exit_ref=np.round(b["exit_ref"], 3).tolist(), interface=np.round(b["interface"], 3).tolist(),
                 exit_new=np.round(b["exit_new"], 3).tolist(), u=np.round(b["u"], 5).tolist(), r_b=b["r_b"], r_head=b["r_head"],
                 h_head=b["h_head"], t_ref=round(b["t_ref"], 3), t_new=round(b["t_new"], 3), pair=list(b["pair"]) if b["pair"] else None,
                 exit_facet={str(k): v for k, v in b["exit_facet"].items()}, contact_facet={str(k): v for k, v in b["contact_facet"].items()},
                 hole={str(k): v for k, v in b["hole"].items()}) for b in bolts]


def coincident_facets(solids, tol=1e-6):
    """Pairs ``(i, fi, j, fj)`` of facets of two different modules with the same
    vertex set: the identical contact facets of a TMSE assembly.  ``touching_facets``
    is the general detection the solver uses; this one stays as the exact check."""
    def vkey(X, f):
        return frozenset(map(tuple, np.round(X[f] / tol).astype(np.int64)))

    seen = {}
    for s in solids:
        for fi, f in enumerate(s["faces"]):
            seen.setdefault(vkey(s["X"], f), []).append((s["index"], fi))
    pairs = []
    for owners in seen.values():
        for a in range(len(owners)):
            for b in range(a + 1, len(owners)):
                if owners[a][0] != owners[b][0]:
                    pairs.append((*owners[a], *owners[b]))
    return sorted(pairs)


def skin(solids):
    """Triangulated outer skin of the assembly, one node set per module.

    Returns a dict with ``nodes`` (N, 3), ``node_module`` (N,), ``tris``
    (T, 3) fan triangles in the outward winding of their facet, ``tri_module``
    (T,), ``tri_facet`` (T,) and ``edges`` (E, 2), the polygon edges of every
    facet (the feature lines the explorer draws).  Nodes of different modules
    are never merged, since the modules are separate bodies.
    """
    nodes, node_module, tris, tri_module, tri_facet, edges = [], [], [], [], [], []
    off = 0
    for s in solids:
        X = s["X"]
        nodes.append(X)
        node_module.append(np.full(len(X), s["index"]))
        for fi, f in enumerate(s["faces"]):
            for k in range(1, len(f) - 1):
                tris.append((f[0] + off, f[k] + off, f[k + 1] + off))
                tri_module.append(s["index"])
                tri_facet.append(fi)
            for k in range(len(f)):
                a, b = f[k] + off, f[(k + 1) % len(f)] + off
                edges.append((min(a, b), max(a, b)))
        off += len(X)
    return dict(nodes=np.vstack(nodes), node_module=np.concatenate(node_module),
                tris=np.array(tris, dtype=int), tri_module=np.array(tri_module, dtype=int),
                tri_facet=np.array(tri_facet, dtype=int), edges=np.unique(np.array(edges, dtype=int), axis=0))


# ─── assemblies from parameters and a grid ─────────────────────────────────────

MODULE_PARAMS = ("a", "b", "c", "e_x", "e_y", "gamma", "h")
REINF_PARAMS = ("l_x", "l_y", "c_reinf", "margin")
BOLT_PARAMS = ("bolt_config", "e_b", "d1", "d2", "d_b", "d_head")     # optional: the bolt layout of the design (TMSEB)


def build_module(params=None):
    """``WaterbombModule`` of the design point of ``inputs/symmetric_inputs.json``
    with the module parameters of ``params`` (a, b, c, e_x, e_y, gamma, h) and
    the reinforcement inputs (l_x, l_y, c_reinf, margin, ``layers`` as a list of
    heights or ``n_layers`` evenly spaced through h) replacing the recorded ones. Without layers or n_layers, the recorded
    layers scale with h (fractions of the recorded thickness, 28 Nov 2026)."""
    from waterbomb import WaterbombModule
    from waterbomb.symmetric.inputs import module_inputs

    kw = module_inputs()
    h_rec = float(kw["h"])
    params = params or {}
    for k in MODULE_PARAMS + REINF_PARAMS:
        if params.get(k) is not None:
            kw[k] = float(params[k])
    if params.get("layers") is not None:
        kw["layers"] = [float(t) for t in params["layers"]]
    elif params.get("n_layers") is not None:
        n = int(params["n_layers"])
        kw["layers"] = [kw["h"] * k / (n + 1) for k in range(1, n + 1)] if n > 0 else []
    elif kw.get("layers") and kw["h"] != h_rec:
        # the recorded layers as fractions of h, as the node planes of the tailored mesh (tailored_mesh.textile) (user, 28 Nov
        # 2026: "option a"): at another h the rovings stay in the node plane of the textile instead of at their recorded mm.
        # At h = h_rec nothing changes. Runs before this rule with h != h_rec had the rovings at the recorded heights.
        kw["layers"] = [float(t) * kw["h"] / h_rec for t in kw["layers"]]
    # the bolt layout of a design (27 Nov 2026, the WB2.0 runs of the paper: the per-bolt long-form bolt_config of
    # WB2.0/wb20_parameters.json, M10): only when the case gives them; without, the recorded design point's layout as before
    for k in BOLT_PARAMS:
        if params.get(k) is not None:
            kw[k] = [list(e) for e in params[k]] if k == "bolt_config" else float(params[k])
    return WaterbombModule(**kw)


def reinforcement_record():
    """The reinforcement inputs of the design point (layers, l_x, l_y, c_reinf, margin)."""
    from waterbomb.symmetric.inputs import module_inputs
    kw = module_inputs()
    return {k: kw[k] for k in ("layers",) + REINF_PARAMS if k in kw}


def roving_lengths(solid):
    """Total length [mm] of the folded rovings of a module per layer and direction,
    {t: {"warp": L, "weft": L}}, from the reinforcement workflow of the package
    (warp = the lines x = x_i at the spacing l_x, running along y; weft = the
    lines y = y_j at l_y, along x; setback c_reinf at the external edges)."""
    out = {}
    for t, per_dir in (solid.get("X_LR") or {}).items():
        out[float(t)] = {}
        for d, (X, I) in per_dir.items():
            X, I = np.asarray(X, dtype=float), np.asarray(I, dtype=int).reshape(-1, 2)
            out[float(t)][d] = float(np.linalg.norm(X[I[:, 1]] - X[I[:, 0]], axis=1).sum()) if len(I) else 0.0
    return out


def flat_c(a, gamma):
    """``c`` of a flat assembly, the flatness condition c = a(1 - sin g)/cos^2 g."""
    import math
    return a * (1 - math.sin(gamma)) / math.cos(gamma) ** 2


def grid_instructions(n_x, n_y):
    """Instruction list of an ``n_x`` x ``n_y`` rectangle of units: full modules
    inside, halves on the edges, quarters at the corners, 2 n_x n_y + n_x + n_y + 1
    pieces (``rectangle_instructions`` of the assembly finder, 01_Symmetric_Waterbomb/scripts; 1 x 1 is the unit)."""
    import sys
    from pathlib import Path

    scripts = str(Path(__file__).resolve().parents[3] / "1_geometry" / "02_assembly_design" / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    from assembly_finder import rectangle_instructions

    instructions, _ = rectangle_instructions(int(n_x), int(n_y))
    return [list(e) for e in instructions]


def resolve_instructions(spec):
    """Instruction list from a case's ``assembly`` entry: ``"unit"``, a grid
    ``{"n_x": 2, "n_y": 3}`` or an explicit list ``[[ref, new, quadrant, type], ...]``."""
    if spec is None or spec == "unit":
        return [list(e) for e in UNIT]
    if isinstance(spec, dict):
        return grid_instructions(spec.get("n_x", 1), spec.get("n_y", 1))
    return [list(e) for e in spec]


def solids_json(solids):
    """The solids as plain lists for the setup page (points, faces, normals, centroids, areas)."""
    return [dict(index=s["index"], type=s["type"], X=np.round(s["X"], 4).tolist(), faces=s["faces"],
                 normals=np.round(s["normals"], 5).tolist(), centroids=np.round(s["centroids"], 3).tolist(),
                 areas=np.round(s["areas"], 2).tolist(), volume=round(s["volume"], 1),
                 holes=[dict(p0=np.round(h["p0"], 3).tolist(), p1=np.round(h["p1"], 3).tolist(), r=h["r"], bolt=h["bolt"]) for h in s.get("holes", [])])
            for s in solids]


def line_entries(case):
    """Every line of a case as (module, facet, p0, p1): the supports with a line and the load groups with lines."""
    out = [(int(e["module"]), int(e["facet"]), e["line"][0], e["line"][1]) for e in case.get("supports", []) if "line" in e and not e.get("band")]   # a band needs no cut
    for L in case.get("loads", []):
        if L.get("band"):                                     # a load band takes the nodes near its lines, no cut either
            continue
        out += [(int(m), int(fi), a, b) for m, fi, a, b in L.get("lines", [])]
    return out


def check_line(solid, facet, p0, p1, tol=1e-6):
    """The line must lie on the facet: both ends in its plane and inside its polygon, not along one of its edges."""
    X = np.asarray(solid["X"], float); f = solid["faces"][int(facet)]; n = np.asarray(solid["normals"][int(facet)], float)
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    if np.linalg.norm(p1 - p0) < 1e-3:
        raise ValueError(f"module {solid['index']}, facet {facet}: the line has no length")
    e1 = (X[f[1]] - X[f[0]]) / np.linalg.norm(X[f[1]] - X[f[0]]); e2 = np.cross(n, e1)
    uv = np.array([[(X[i] - X[f[0]]) @ e1, (X[i] - X[f[0]]) @ e2] for i in f])

    def inside(q):
        q2 = np.array([(q - X[f[0]]) @ e1, (q - X[f[0]]) @ e2]); c = False
        for k in range(len(uv)):
            a, b = uv[k], uv[(k + 1) % len(uv)]
            d = b - a; t = np.clip((q2 - a) @ d / (d @ d), 0.0, 1.0)
            if np.linalg.norm(a + t * d - q2) < 10 * tol:
                return True                                                    # on the boundary
            if (a[1] > q2[1]) != (b[1] > q2[1]) and q2[0] < a[0] + (q2[1] - a[1]) * d[0] / d[1]:
                c = not c
        return c
    for q in (p0, p1):
        if abs((q - X[f[0]]) @ n) > 1e-3 or not inside(q):
            raise ValueError(f"module {solid['index']}: the point {np.round(q, 3).tolist()} of the line is not on facet {facet}")
    for k in range(len(f)):
        a, b = X[f[k]], X[f[(k + 1) % len(f)]]; d = (b - a) / np.linalg.norm(b - a)
        if np.linalg.norm(np.cross(p0 - a, d)) < 10 * tol and np.linalg.norm(np.cross(p1 - a, d)) < 10 * tol:
            raise ValueError(f"module {solid['index']}, facet {facet}: the line runs along a polygon edge, select the edge instead")


SNAP = 0.5                                                                       # an end of a line this close to a corner or an edge of its facet [mm] lies on it: a shorter stub would mesh as slivers


def snap_to_facet(solid, facet, q):
    """The point of the facet's boundary within SNAP of q, a corner before an edge; q itself when there is none."""
    X = np.asarray(solid["X"], float); f = solid["faces"][int(facet)]; q = np.asarray(q, float)
    d = np.linalg.norm(X[f] - q, axis=1); i = int(np.argmin(d))
    if d[i] < SNAP:
        return X[f[i]].tolist()
    best, bd = None, SNAP
    for k in range(len(f)):
        a, b = X[f[k]], X[f[(k + 1) % len(f)]]; e = b - a; t = float(np.clip((q - a) @ e / (e @ e), 0.0, 1.0)); r = a + t * e; dd = float(np.linalg.norm(r - q))
        if dd < bd:
            best, bd = r, dd
    return best.tolist() if best is not None else q.tolist()


def _rel_point(solid, r):
    """The point of a place on a facet: on the polygon edge ``edge`` at ``t``, or in the triangle ``tri`` with the weights ``w``."""
    X = np.asarray(solid["X"], float)
    if "edge" in r:
        a, b = (int(v) for v in r["edge"])
        return (X[a] + float(r["t"]) * (X[b] - X[a])).tolist()
    return sum(float(w) * X[int(i)] for i, w in zip(r["tri"], r["w"])).tolist()


def follow_lines(solids, case):
    """The lines of the case at the places they keep on their facets (``rel`` of a support, ``lines_rel`` of a load group),
    for the parameters of this case: a design of experiments moves the corners of the facets."""
    by = {s["index"]: s for s in solids}
    for e in case.get("supports", []):
        if e.get("line") and e.get("rel"):
            e["line"] = [_rel_point(by[int(e["module"])], r) for r in e["rel"]]
    for L in case.get("loads", []):
        for k, r in enumerate(L.get("lines_rel") or []):
            L["lines"][k] = [L["lines"][k][0], L["lines"][k][1]] + [_rel_point(by[int(L["lines"][k][0])], q) for q in r]


def apply_lines(solids, case):
    """The solids with the lines of the case as ``cuts``, so that the mesh has element edges on them; returns the solids
    (copies of those that carry a line)."""
    follow_lines(solids, case)
    by = {s["index"]: s for s in solids}
    for e in case.get("supports", []):
        if e.get("line"):
            e["line"] = [snap_to_facet(by[int(e["module"])], e["facet"], q) for q in e["line"]]
    for L in case.get("loads", []):
        for k, (m, fi, a, b) in enumerate(L.get("lines") or []):
            L["lines"][k] = [m, fi, snap_to_facet(by[int(m)], fi, a), snap_to_facet(by[int(m)], fi, b)]
    lines = {}
    for m, fi, a, b in line_entries(case):
        lines.setdefault(m, []).append(dict(facet=fi, p0=[float(v) for v in a], p1=[float(v) for v in b]))
    out = []
    for s in solids:
        if s["index"] in lines:
            u, cuts = {}, []
            for c in lines[s["index"]]:
                check_line(s, c["facet"], c["p0"], c["p1"])
                k = (c["facet"], tuple(np.round(c["p0"], 6)), tuple(np.round(c["p1"], 6)))
                if k not in u:
                    u[k] = True; cuts.append(c)
            s = dict(s, cuts=cuts)
        out.append(s)
    return out


def locate_line(solids, p0, p1, tol=0.1):
    """The pieces of the line (p0, p1) on the facets of the solids: [(module, facet, a, b)], a line across several facets
    or modules gives one piece per facet, on the facet's plane (typed coordinates may be off by tol). A piece along a polygon
    edge is dropped: that is an edge, which is picked as one."""
    from shapely.geometry import LineString, Polygon
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    if np.linalg.norm(p1 - p0) < tol:
        raise ValueError("the line has no length")
    out = []
    for s in solids:
        X = np.asarray(s["X"], float)
        for fi, f in enumerate(s["faces"]):
            n = np.asarray(s["normals"][fi], float); c = X[f[0]]
            if abs((p0 - c) @ n) > tol or abs((p1 - c) @ n) > tol:
                continue
            e1 = (X[f[1]] - c) / np.linalg.norm(X[f[1]] - c); e2 = np.cross(n, e1)
            to2 = lambda q: (float((q - c) @ e1), float((q - c) @ e2))   # noqa: E731
            poly = Polygon([to2(X[i]) for i in f])
            if not poly.is_valid:
                poly = poly.buffer(0)
            chord = poly.intersection(LineString([to2(p0), to2(p1)]))
            for g in getattr(chord, "geoms", [chord]):
                if g.is_empty or g.geom_type != "LineString" or g.length < tol or poly.exterior.contains(g):
                    continue
                a, b = list(g.coords)[0], list(g.coords)[-1]
                out.append((int(s["index"]), fi, snap_to_facet(s, fi, c + a[0] * e1 + a[1] * e2), snap_to_facet(s, fi, c + b[0] * e1 + b[1] * e2)))
    return out
