"""STL and STEP of the geometry the Geometry tab shows: the symmetric module or assembly of the module page
(waterbomb.symmetric.module_page: the stage TM ... TMSEB, scope module or assembly) and the façade of the façade page
(01_Symmetric_Waterbomb/scripts/facade_page.py: the cut module E or the n_x x n_y façade). The pieces are those the pages draw,
from their own functions; every piece is one closed body.

    STL   the page's triangles of every piece (with the walls of the openings of TMSB / TMSEB), one file;
    STEP  every piece a solid of planar faces (gmsh, OpenCASCADE: a plane surface per face, sewn into a shell), the openings of
          TMSB / TMSEB cut as cylinders along their axes (radius d_b / 2); written in its own process, gmsh not being thread-safe:
              python -m wbpipe.geo_export step <pieces.json> <out.step>
"""
from __future__ import annotations

import json
import sys

import numpy as np

from .paths import WATERBOMB, add_thesis_packages


def _piece_parts(m, stage, kind):
    """The parts of one piece type in its frame: the planar faces without the openings (for STEP) and the openings drilled
    (interface point, exit point) with their radius."""
    from waterbomb.symmetric.holes import drill, hole_axes, planar_faces
    wb = m["wb"]
    X, I = wb.catalogue_surfaces(stage, kind)
    X = np.asarray(X, float)
    outer = []
    for f in planar_faces(X, I):
        f = f[0] if len(f) and isinstance(f[0], (list, tuple, np.ndarray)) else f      # the outer loop of a face with loops
        outer.append([int(i) for i in f])
    holes, r = [], 0.0
    if stage in ("TMSB", "TMSEB"):
        _, _, _, drilled, _ = drill(X, I, hole_axes(wb, kind, stage), wb.d_b / 2.0, skip=True)
        holes, r = [(np.asarray(a, float), np.asarray(b, float)) for a, b in drilled], float(wb.d_b / 2.0)
    return X, outer, holes, r


def symmetric_pieces(values: dict, scope: str | None = None) -> tuple[list, str]:
    """The pieces of the module page's values (module E, or the placed pieces of the n_x x n_y assembly) as dicts
    {X, faces (outer loops), Xt, tris (the page's triangles), holes [(p0, p1)], r}; the stage built."""
    add_thesis_packages()
    from waterbomb.symmetric import module_page as mp
    p = mp.inputs(dict(values))
    m = mp.model(p)
    scope = scope or p.get("scope", "module")
    if scope == "assembly":
        _, placed = mp.assembly(m, p["n_x"], p["n_y"])
        kinds = sorted({pl["type"] for pl in placed})
    else:
        placed, kinds = [dict(type="E", transform=(np.eye(3), np.zeros(3)))], ["E"]
    got, shown, _ = mp.pieces(m, p["stage"], kinds)
    parts = {k: _piece_parts(m, shown, k) for k in kinds}
    out = []
    for pl in placed:
        A, t = (np.asarray(v, float) for v in pl["transform"])
        X, faces, holes, r = parts[pl["type"]]
        Xt, tris = got[pl["type"]][0], got[pl["type"]][2]
        out.append(dict(X=X @ A.T + t, faces=faces, Xt=np.asarray(Xt, float) @ A.T + t, tris=np.asarray(tris, int),
                        holes=[(a @ A.T + t, b @ A.T + t) for a, b in holes], r=r))
    return out, shown


def facade_pieces(values: dict, scope: str = "assembly") -> tuple[list, str]:
    """The pieces of the façade page's values: the cut module E, or every cut piece of the façade at its site (no openings)."""
    add_thesis_packages()
    scripts = str(WATERBOMB / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import facade_page as fpg
    from waterbomb.symmetric import facade_view as fv
    v = fpg.values_of(dict(values))
    wb = fv.build(v, fixing=False)
    sites = [dict(type="E", b=[0.0, 0.0, 0.0])] if scope != "assembly" else fv.facade_pieces(wb, v["n_x"], v["n_y"])
    cache, out = {}, []
    for q in sites:
        if q["type"] not in cache:
            cache[q["type"]] = fv.cut_module_mesh(wb, part=q["type"])
        X, F = cache[q["type"]]
        out.append(dict(X=np.asarray(X, float) + np.asarray(q["b"], float), faces=[[int(i) for i in f] for f in F], holes=[], r=0.0))
    return out, ("façade module E" if scope != "assembly" else "façade %d x %d" % (v["n_x"], v["n_y"]))


def _triangles(P):
    """Triangles of the planar polygon P (corners in order), inside it (Delaunay of its corners, those inside kept)."""
    from shapely.geometry import Polygon
    from shapely.ops import triangulate
    P = np.asarray(P, float)
    if len(P) == 3:
        return [P]
    n = np.zeros(3)
    for k in range(len(P)):                                  # Newell's normal
        a, b = P[k], P[(k + 1) % len(P)]
        n += [(a[1] - b[1]) * (a[2] + b[2]), (a[2] - b[2]) * (a[0] + b[0]), (a[0] - b[0]) * (a[1] + b[1])]
    n /= np.linalg.norm(n) or 1.0
    u = P[1] - P[0]; u -= n * (u @ n); u /= np.linalg.norm(u) or 1.0; w = np.cross(n, u)
    Q = Polygon([((p - P[0]) @ u, (p - P[0]) @ w) for p in P])
    if not Q.is_valid:
        Q = Q.buffer(0)
    out = []
    for T in triangulate(Q):
        if Q.buffer(1e-9).contains(T.centroid):
            C = np.asarray(T.exterior.coords)[:3]
            tri = [P[0] + c[0] * u + c[1] * w for c in C]
            if np.cross(tri[1] - tri[0], tri[2] - tri[0]) @ n < 0:
                tri = tri[::-1]
            out.append(np.asarray(tri))
    return out


def write_stl(pieces, path, name="waterbomb"):
    """Binary STL of every piece: its triangles as the page draws them, else its faces triangulated."""
    import struct
    tris = []
    for q in pieces:
        if q.get("tris") is not None and len(q["tris"]):
            tris += [q["Xt"][t] for t in q["tris"]]
        else:
            tris += [t for f in q["faces"] if len(f) >= 3 for t in _triangles(q["X"][f])]
    with open(path, "wb") as fh:
        fh.write(name.encode()[:80].ljust(80, b" ")); fh.write(struct.pack("<I", len(tris)))
        for t in tris:
            n = np.cross(t[1] - t[0], t[2] - t[0]); n = n / (np.linalg.norm(n) or 1.0)
            fh.write(struct.pack("<12fH", *n, *t[0], *t[1], *t[2], 0))
    return path


def save_pieces(pieces, path):
    """The pieces for the STEP process (JSON): corners, outer faces, openings and radius."""
    with open(path, "w") as fh:
        json.dump([dict(X=np.round(q["X"], 6).tolist(), faces=q["faces"], holes=[[np.asarray(a).tolist(), np.asarray(b).tolist()] for a, b in q["holes"]],
                        r=q["r"]) for q in pieces], fh)


def step_from_json(src, out):
    """Every piece a solid, its openings cut, written as STEP; returns the number of pieces whose shell did not close."""
    import gmsh
    pieces = json.loads(open(src).read())
    gmsh.initialize(interruptible=False); gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("waterbomb")
    occ = gmsh.model.occ
    bad = 0
    for q in pieces:
        X = np.asarray(q["X"], float); pt, ln, surfs = {}, {}, []

        def P(i):
            key = tuple(np.round(X[i], 5))
            if key not in pt:
                pt[key] = occ.addPoint(*X[i])
            return pt[key]

        def L(a, b):
            if (a, b) in ln:
                return ln[(a, b)]
            if (b, a) in ln:
                return -ln[(b, a)]
            ln[(a, b)] = occ.addLine(a, b)
            return ln[(a, b)]
        for f in q["faces"]:
            g = [P(i) for i in f]
            g = [v for j, v in enumerate(g) if v != g[j - 1]]
            if len(g) < 3:
                continue
            try:
                surfs.append(occ.addPlaneSurface([occ.addCurveLoop([L(g[j], g[(j + 1) % len(g)]) for j in range(len(g))])]))
            except Exception:                           # a face that visits a corner twice: its triangles instead
                for t in _triangles(X[f]):
                    k = [occ.addPoint(*c) for c in t]
                    surfs.append(occ.addPlaneSurface([occ.addCurveLoop([occ.addLine(k[0], k[1]), occ.addLine(k[1], k[2]), occ.addLine(k[2], k[0])])]))
        try:
            vol = occ.addVolume([occ.addSurfaceLoop(surfs, sewing=True)])
        except Exception:
            bad += 1
            continue
        if q["holes"]:                                  # the openings through the plates, cylinders 1 mm past both ends
            cyl = []
            for a, b in q["holes"]:
                a, b = np.asarray(a, float), np.asarray(b, float); d = b - a; u = d / (np.linalg.norm(d) or 1.0)
                cyl.append((3, occ.addCylinder(*(a - u), *(d + 2.0 * u), q["r"])))
            occ.cut([(3, vol)], cyl)
    occ.synchronize()
    gmsh.write(str(out))
    gmsh.finalize()
    return bad


# ---- a case of the solver (a DoE point, a simulation): the solids as the run builds them, their bolt holes, the rovings it embeds
def case_parts(case: dict, rovings: bool = True) -> dict:
    """{pieces: [{X, faces, holes, r}], bars: [[p0, p1, r]]} of a solver case, from fesolver's own functions (nlrun: build_module,
    case_solids with the MDO additions, bolt_records, case_bars or roving_bars); a roving's radius from its area."""
    add_thesis_packages()
    from fesolver.geometry import bolt_records, build_module, resolve_instructions, touching_facets
    from fesolver.nlrun import case_bars, roving_bars
    from fesolver.real_assembly import case_solids
    material = dict(case.get("material") or {})
    mod = build_module({**(case.get("parameters") or {}), **{k: material[k] for k in ("l_x", "l_y", "n_layers") if k in material}})
    kind, instructions = case.get("kind", "TMSE"), resolve_instructions(case.get("assembly", case.get("instructions", "unit")))
    solids = case_solids(case, mod, kind, instructions)[0]          # the support and load lines only split facets: not needed for the shape
    if not case.get("real"):
        bolt_records(mod, kind, instructions, solids, touching_facets(solids))
    pieces = [dict(X=np.asarray(s["X"], float), faces=[[int(i) for i in f] for f in s["faces"]],
                   holes=[(np.asarray(h["p0"], float), np.asarray(h["p1"], float)) for h in s.get("holes") or []],
                   r=float((s.get("holes") or [{}])[0].get("r", 0.0)) if s.get("holes") else 0.0) for s in solids]
    bars = []
    if rovings:
        an = dict(A_warp=float(material.get("A_warp", 1.85)), A_weft=float(material.get("A_weft", 0.67)))
        B = case_bars(case) or roving_bars(solids, an)
        bars = [[np.asarray(p, float).tolist(), np.asarray(q, float).tolist(), float(np.sqrt(a / np.pi))] for p, q, a, _ in B]
    return dict(pieces=pieces, bars=bars)


def save_case_parts(parts, path):
    with open(path, "w") as fh:
        json.dump(dict(pieces=[dict(X=np.round(q["X"], 6).tolist(), faces=q["faces"], holes=[[np.asarray(a).tolist(), np.asarray(b).tolist()] for a, b in q["holes"]],
                                    r=q["r"]) for q in parts["pieces"]], bars=parts["bars"]), fh)


def _tube(p, q, r, n=6):
    """Triangles of a closed prism of n sides about the segment p q (a roving in STL)."""
    p, q = np.asarray(p, float), np.asarray(q, float); d = q - p; L = np.linalg.norm(d)
    if L < 1e-9:
        return []
    u = d / L; a = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0]); e1 = np.cross(u, a); e1 /= np.linalg.norm(e1); e2 = np.cross(u, e1)
    ring = [r * (np.cos(t) * e1 + np.sin(t) * e2) for t in np.linspace(0, 2 * np.pi, n, endpoint=False)]
    A, B = [p + v for v in ring], [q + v for v in ring]
    out = []
    for k in range(n):
        j = (k + 1) % n
        out += [np.array([A[k], A[j], B[j]]), np.array([A[k], B[j], B[k]])]
    out += [np.array([p, A[j], A[k]]) for k, j in ((k, (k + 1) % n) for k in range(n))]
    out += [np.array([q, B[k], B[j]]) for k, j in ((k, (k + 1) % n) for k in range(n))]
    return out


def case_file_from_json(src, out, fmt):
    """The parts of a case as STEP (solids, holes cut, rovings as curves) or STL (the solids meshed with their holes, the rovings as tubes)."""
    import struct
    import gmsh
    d = json.loads(open(src).read())
    gmsh.initialize(interruptible=False); gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("case"); occ = gmsh.model.occ
    for q in d["pieces"]:
        X = np.asarray(q["X"], float); pt, ln, surfs = {}, {}, []

        def P(i):
            key = tuple(np.round(X[i], 5))
            if key not in pt:
                pt[key] = occ.addPoint(*X[i])
            return pt[key]

        def L(a, b):
            if (a, b) in ln:
                return ln[(a, b)]
            if (b, a) in ln:
                return -ln[(b, a)]
            ln[(a, b)] = occ.addLine(a, b)
            return ln[(a, b)]
        for f in q["faces"]:
            g = [P(i) for i in f]; g = [v for j, v in enumerate(g) if v != g[j - 1]]
            if len(g) >= 3:
                try:
                    surfs.append(occ.addPlaneSurface([occ.addCurveLoop([L(g[j], g[(j + 1) % len(g)]) for j in range(len(g))])]))
                except Exception:
                    for t in _triangles(X[f]):
                        k = [occ.addPoint(*c) for c in t]
                        surfs.append(occ.addPlaneSurface([occ.addCurveLoop([occ.addLine(k[0], k[1]), occ.addLine(k[1], k[2]), occ.addLine(k[2], k[0])])]))
        try:
            vol = occ.addVolume([occ.addSurfaceLoop(surfs, sewing=True)])
        except Exception:
            continue
        if q["holes"]:
            cyl = []
            for a, b in q["holes"]:
                a, b = np.asarray(a, float), np.asarray(b, float); dd = b - a; u = dd / (np.linalg.norm(dd) or 1.0)
                cyl.append((3, occ.addCylinder(*(a - u), *(dd + 2.0 * u), q["r"])))
            occ.cut([(3, vol)], cyl)
    if fmt == "step":
        for p, q2, _ in d["bars"]:                         # the rovings as curves (their areas are in the case)
            occ.addLine(occ.addPoint(*p), occ.addPoint(*q2))
        occ.synchronize(); gmsh.write(str(out)); gmsh.finalize(); return
    occ.synchronize()
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 12); gmsh.option.setNumber("Mesh.MeshSizeMax", 1e4)
    gmsh.model.mesh.generate(2)
    tags, xyz, _ = gmsh.model.mesh.getNodes(); idx = {int(t): k for k, t in enumerate(tags)}; xyz = np.asarray(xyz).reshape(-1, 3)
    tris = []
    for et, _, nodes in zip(*gmsh.model.mesh.getElements(2)):
        if et == 2:
            tris += [xyz[[idx[int(n)] for n in tri]] for tri in np.asarray(nodes).reshape(-1, 3)]
    gmsh.finalize()
    for p, q2, r in d["bars"]:
        tris += _tube(p, q2, r)
    with open(out, "wb") as fh:
        fh.write(b"waterbomb case".ljust(80, b" ")); fh.write(struct.pack("<I", len(tris)))
        for t in tris:
            n = np.cross(t[1] - t[0], t[2] - t[0]); n = n / (np.linalg.norm(n) or 1.0)
            fh.write(struct.pack("<12fH", *n, *t[0], *t[1], *t[2], 0))


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "case":
        case_file_from_json(sys.argv[2], sys.argv[3], sys.argv[4]); print("written:", sys.argv[3])
        sys.exit(0)
    if len(sys.argv) == 4 and sys.argv[1] == "step":
        b = step_from_json(sys.argv[2], sys.argv[3])
        print(f"STEP written: {sys.argv[3]}" + (f", {b} pieces as open shells" if b else ""))
    else:
        sys.exit(__doc__)
