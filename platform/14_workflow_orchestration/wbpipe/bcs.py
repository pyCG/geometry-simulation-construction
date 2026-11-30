"""The boundary conditions of a design's FE case, named and drawn.

Every support and load entry of the case (fesolver.run) gets
  kind   point | line | surface: a facet is a surface, a line on a facet or an edge a line (a line shorter than 1 mm a point);
  type   for a support, from its fixed directions:
           x, y, z on a surface    encastre (clamped): every translation of the face held, which for a solid holds its rotation too
           x, y, z on a line/point fixed (pinned): the line can turn about itself
           n alone                 normal to the surface: the face slides in its plane (a roller on the facet)
           one direction           rolling: u_d = 0, free in the two others
           two directions          guided: free in the third
         for a load: imposed displacement, pressure, traction, plan load, edge load or self-weight, with its value;
and its geometry for the views: the facet polygons and the lines, a cone per fixed direction at the corners and ends of a
support (as the solver page draws them, blue) and arrows along the load at its points (red).
"""
from __future__ import annotations

import numpy as np

from .geometry import case_of, solid_of


def _kind_of(e: dict, solids: dict) -> tuple[str, list]:
    """(kind, points): the corners of a facet, the two ends of a line or an edge."""
    s = solids[int(e.get("module", 0))]
    if "line" in e:
        a, b = (np.asarray(p, float) for p in e["line"])
        return ("point" if np.linalg.norm(b - a) < 1.0 else "line"), [a, b]
    if "edge" in e:
        a, b = (s["X"][int(i)] for i in e["edge"])
        return "line", [np.asarray(a, float), np.asarray(b, float)]
    if "facet" in e:
        return "surface", [np.asarray(p, float) for p in s["X"][s["faces"][int(e["facet"])]]]
    return "body", []


def _number(items: list[dict]) -> None:
    """S1, S2, ... for the supports and L1, ... for the loads: the label in the views and in the list."""
    ns = nl = 0
    for it in items:
        if it["what"] == "support":
            ns += 1; it["id"] = f"S{ns}"
        else:
            nl += 1; it["id"] = f"L{nl}"


HINGE = "hinged plate: $u_n$ pushes only, turns and slides"     # a support line with "hinge" (the WB1.0 rig)


def support_type(kind: str, dirs: list[str]) -> str:
    """The held displacements in LaTeX ($...$, typeset on the page): u_z = 0, u_x = u_y = u_z = 0, u_n = 0."""
    d = sorted(set(dirs), key="xyzn".index)                         # only the held displacements (user: no type words)
    return "$" + " = ".join(f"u_{k}" for k in d) + " = 0$"


#: one colour per group: the supports in blues and greens, the loads in reds (the order of the solver page)
SUP_COL = ["#00549f", "#57ab27", "#0098a1", "#612158", "#7a6f00", "#5f8fd0", "#1f8a70", "#8f6bb3"]
LOAD_COL = ["#cc071e", "#e30066", "#a25b00", "#f6a800"]
_PLURAL = {"point": "points", "line": "lines", "surface": "surfaces", "body": "bodies"}


def _face(pts, normal) -> tuple:
    """A facet as (its corners rounded to 0.01 mm, its unit normal)."""
    n = np.asarray(normal, float); n = n / (np.linalg.norm(n) or 1.0)
    return frozenset(tuple(np.round(np.asarray(p, float), 2)) for p in pts), n


def _patches(faces) -> int:
    """The surfaces as one sees them: facets that share an edge (two corners) in one plane are one surface."""
    par = list(range(len(faces)))
    def root(i):
        while par[i] != i:
            par[i] = par[par[i]]; i = par[i]
        return i
    for i in range(len(faces)):
        for j in range(i + 1, len(faces)):
            (A, a), (B, b) = faces[i], faces[j]
            if abs(float(a @ b)) > 0.999 and len(A & B) >= 2:
                par[root(i)] = root(j)
    return len({root(i) for i in range(len(faces))})


class _Groups:
    """The conditions grouped by role and type (all the rolling u_z = 0 lines one group): a colour and the geometry per group."""

    def __init__(self):
        self.keys, self.geo = [], []

    def of(self, what: str, typ: str) -> dict:
        k = (what, typ)
        if k not in self.keys:
            self.keys.append(k); self.geo.append(dict(poly=_Mesh(), cone=_Mesh(), lines=[]))
        return self.geo[self.keys.index(k)]

    def finish(self, items: list[dict]) -> dict:
        """Numbers the items, gives each its group (index, colour, label) and returns the drawing per group and per role."""
        _number(items)
        ns = nl = 0; meta = []
        for what, typ in self.keys:
            if what == "support":
                col = SUP_COL[ns % len(SUP_COL)]; ns += 1
            else:
                col = LOAD_COL[nl % len(LOAD_COL)]; nl += 1
            meta.append(dict(what=what, label=typ, color=col))
        for it in items:
            g = self.keys.index((it["what"], it["type"])); it.update(group=g, gcolor=meta[g]["color"])
        for g, m in enumerate(meta):
            mem = [it for it in items if it["group"] == g]; cnt = {}
            faces = [f for it in mem for f in it.get("_faces", [])]
            for it in mem:
                for k in it["kind"].split(" + "):
                    if k != "surface" or not faces:
                        cnt[k] = cnt.get(k, 0) + 1
            if faces:
                cnt["surface"] = _patches(faces)
            m["count"] = ", ".join(f"{n} {k if n == 1 else _PLURAL.get(k, k)}" for k, n in cnt.items())
            for it in mem:
                it["gcount"] = m["count"]
        for it in items:
            it.pop("_faces", None)
        groups = [dict(m, poly=g["poly"].out(), cone=g["cone"].out(), lines=np.asarray(g["lines"], np.float32).reshape(-1, 2, 3)) for m, g in zip(meta, self.geo)]
        out = dict(items=items, groups=groups)
        for who in ("support", "load"):                                      # all of a role together
            G = [g for g in groups if g["what"] == who]; P, T, off = [], [], 0
            for part in ("poly", "cone"):
                for g in G:
                    P.append(g[part][0]); T.append(g[part][1] + off); off += len(g[part][0])
            key = "sup" if who == "support" else "load"
            out[f"{key}_poly"] = (np.vstack(P).astype(np.float32) if P else np.zeros((0, 3), np.float32), np.vstack(T).astype(np.uint32) if T else np.zeros((0, 3), np.uint32))
            out[f"{key}_cone"] = (np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint32))
            out[f"{key}_lines"] = np.vstack([g["lines"] for g in G]) if G else np.zeros((0, 2, 3), np.float32)
        return out


def _cone(tip, axis, L, r, n=10):
    """Triangles of a cone with its tip at ``tip`` and its base L back along ``axis``."""
    axis = np.asarray(axis, float); axis /= np.linalg.norm(axis) or 1.0
    a = np.array([1.0, 0, 0]) if abs(axis[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(axis, a); u /= np.linalg.norm(u); v = np.cross(axis, u)
    base = tip - L * axis
    ring = [base + r * (np.cos(t) * u + np.sin(t) * v) for t in np.linspace(0, 2 * np.pi, n, endpoint=False)]
    P = np.array([tip, base] + ring)
    T = [[0, 2 + i, 2 + (i + 1) % n] for i in range(n)] + [[1, 2 + (i + 1) % n, 2 + i] for i in range(n)]
    return P, np.array(T)


class _Mesh:
    def __init__(self):
        self.P, self.T = [], []

    def add(self, P, T):
        off = sum(len(p) for p in self.P); self.P.append(np.asarray(P, float)); self.T.append(np.asarray(T, int) + off)

    def polygon(self, pts, lift=None):
        pts = np.asarray(pts, float) + (0 if lift is None else lift)
        self.add(pts, [[0, i, i + 1] for i in range(1, len(pts) - 1)])

    def out(self):
        if not self.P:
            return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint32)
        return np.vstack(self.P).astype(np.float32), np.vstack(self.T).astype(np.uint32)


def _dir_vec(d: str, normal) -> np.ndarray:
    return dict(x=np.array([1.0, 0, 0]), y=np.array([0, 1.0, 0]), z=np.array([0, 0, 1.0])).get(d, np.asarray(normal, float))


def describe(design, solver) -> dict:
    """The named boundary conditions and their geometry (undeformed), in the keys of the page."""
    mod, s = solid_of(design)
    solids = {0: s}
    case = case_of(design, solver, "bc")
    X = np.asarray(s["X"], float); diag = float(np.linalg.norm(X.max(0) - X.min(0)))
    L, r = 0.022 * diag, 0.007 * diag
    G, items = _Groups(), []
    for e in case.get("supports", []):
        kind, pts = _kind_of(e, solids)
        dirs = list(e.get("directions", ["x", "y", "n"]))
        normal = np.asarray(s["normals"][int(e["facet"])], float) if "facet" in e else np.array([0, 0, 1.0])
        g = G.of("support", support_type(kind, dirs)); sup_poly, sup_cone, sup_lines = g["poly"], g["cone"], g["lines"]
        if kind == "surface":
            sup_poly.polygon(pts, lift=0.3 * normal)
            at = pts + [np.mean(pts, axis=0)]
        else:
            sup_lines.append([pts[0].tolist(), pts[-1].tolist()])
            at = [pts[0], 0.5 * (pts[0] + pts[-1]), pts[-1]] if kind == "line" else [pts[0]]
        for p in at:
            for d in dirs:
                v = _dir_vec(d, normal)
                o = v if np.dot(v, normal) >= 0 else -v                         # the cone stands outside the solid, its tip on the support
                sup_cone.add(*_cone(p, -o, L, r))
        length = float(np.linalg.norm(pts[-1] - pts[0])) if kind in ("line", "point") else None
        items.append(dict(what="support", kind=kind, type=support_type(kind, dirs), directions=dirs, at=np.mean(pts, axis=0).round(2).tolist(),
                          where=(f"facet {e.get('facet')}" + (f", line of {length:.0f} mm" if length else "") if "facet" in e else f"edge {e.get('edge')}"),
                          _faces=[_face(pts, normal)] if kind == "surface" else []))
    for e in case.get("loads", []):
        t = e.get("type")
        geo = []
        for m, f in e.get("facets", []):
            geo.append(("surface", [np.asarray(p, float) for p in s["X"][s["faces"][int(f)]]], np.asarray(s["normals"][int(f)], float)))
        for _, _, a, b in e.get("lines", []):
            geo.append(("line", [np.asarray(a, float), np.asarray(b, float)], None))
        for m, a, b in e.get("edges", []):
            geo.append(("line", [np.asarray(s["X"][int(a)], float), np.asarray(s["X"][int(b)], float)], None))
        if t == "displacement":
            vec = np.asarray(e["u"], float); value = f"imposed displacement $\\mathbf{{u}} = ({', '.join(f'{v:g}' for v in e['u'])})$ mm, ramped"
        elif t == "pressure":
            vec = None; value = f"pressure $p = {e['p']:g}$ MPa, normal to the face"
        elif t == "traction":
            vec = np.asarray(e["p"], float); value = f"traction $\\mathbf{{t}} = ({', '.join(f'{v:g}' for v in e['p'])})$ MPa"
        elif t == "plan_load":
            vec = np.array([0, 0, -1.0]); value = f"plan load $q = {e['q']:g}$ MPa"
        elif t == "edge_load":
            vec = np.asarray(e["q"], float); value = f"edge load $\\mathbf{{q}} = ({', '.join(f'{v:g}' for v in e['q'])})$ N/mm"
        else:
            vec = np.array([0, 0, -1.0]); value = "self-weight"
        kinds = sorted({g[0] for g in geo}) or ["body"]
        g = G.of("load", value); load_poly, load_cone, load_lines = g["poly"], g["cone"], g["lines"]
        for kind, pts, normal in geo:
            if kind == "surface":
                load_poly.polygon(pts, lift=0.4 * normal)
                at = [np.mean(pts, axis=0)] + list(pts)
            else:
                load_lines.append([pts[0].tolist(), pts[-1].tolist()])
                at = [pts[0], 0.5 * (pts[0] + pts[-1]), pts[-1]]
            v = np.asarray(-normal if vec is None else vec, float); v /= np.linalg.norm(v) or 1.0
            for p in at:
                load_cone.add(*_cone(p, v, 1.3 * L, 1.1 * r))                    # the head on the surface, pointing along the load
                load_lines.append([(p - 3.0 * L * v).tolist(), (p - 1.3 * L * v).tolist()])   # the shaft
        cen = np.mean(np.vstack([np.vstack(g[1]) for g in geo]), axis=0) if geo else np.zeros(3)
        items.append(dict(what="load", kind=" + ".join(kinds), type=value, at=cen.round(2).tolist(), where=f"{len(geo)} {'facets' if kinds == ['surface'] else 'entities'}",
                          _faces=[_face(g[1], g[2]) for g in geo if g[0] == "surface"]))
    return G.finish(items)


def from_entries(supports: list, loads: list, nodes, tris, tri_module, tri_facet) -> dict:
    """The same, from the support and load entries a solver run stores (fesolver.run._with_points: edge_points of lines and
    edges, corners and normal of facets) and the skin of the run, where a loaded facet is found by its triangles."""
    X = np.asarray(nodes, float); T = np.asarray(tris, int); tm, tf = np.asarray(tri_module), np.asarray(tri_facet)
    diag = float(np.linalg.norm(X.max(0) - X.min(0)))
    L, r = 0.022 * diag, 0.007 * diag
    G, items = _Groups(), []

    def facet_tris(m, f):
        return [X[t] for t in T[(tm == int(m)) & (tf == int(f))]]

    for e in supports:
        dirs = list(e.get("directions", ["x", "y", "n"])); normal = np.asarray(e.get("normal", [0, 0, 1.0]), float)
        hinge = bool(e.get("hinge"))                              # the rig's plate (fesolver.nlrun.hinge_plates): one-sided along the facet normal, turns and slides
        if hinge:
            dirs = ["n"]
        if e.get("corners"):
            kind, pts = "surface", [np.asarray(p, float) for p in e["corners"]]
            g = G.of("support", HINGE if hinge else support_type(kind, dirs)); sup_poly, sup_cone, sup_lines = g["poly"], g["cone"], g["lines"]
            sup_poly.polygon(pts, lift=0.3 * normal); at = pts + [np.mean(pts, axis=0)]
        elif e.get("edge_points"):
            segs = [[np.asarray(a, float), np.asarray(b, float)] for a, b in e["edge_points"]]
            ln = sum(float(np.linalg.norm(b - a)) for a, b in segs)
            kind = "point" if ln < 1.0 else "line"
            g = G.of("support", HINGE if hinge else support_type(kind, dirs)); sup_poly, sup_cone, sup_lines = g["poly"], g["cone"], g["lines"]
            at = []
            for a, b in segs:
                sup_lines.append([a.tolist(), b.tolist()]); at += [a, 0.5 * (a + b), b] if kind == "line" else [a]
        else:
            continue
        for p in at:
            for d in dirs:
                v = _dir_vec(d, normal); o = v if np.dot(v, normal) >= 0 else -v
                sup_cone.add(*_cone(p, -o, L, r))
        anchor = np.mean(np.vstack(at), axis=0)
        items.append(dict(what="support", kind=kind, type=HINGE if hinge else support_type(kind, dirs), directions=dirs, at=anchor.round(2).tolist(),
                          where=e.get("name") or (f"facet {e.get('facet')}" if "facet" in e else "edge"),
                          _faces=[_face(pts, normal)] if kind == "surface" else []))
    for e in loads:
        t = e.get("type")
        geo = []
        for m, f in e.get("facets", []):
            tr = facet_tris(m, f)
            if tr:
                n = np.cross(tr[0][1] - tr[0][0], tr[0][2] - tr[0][0]); n /= np.linalg.norm(n) or 1.0
                geo.append(("surface", tr, n))
        for a, b in e.get("edge_points", []):
            geo.append(("line", [np.asarray(a, float), np.asarray(b, float)], None))
        if t == "displacement":
            vec = np.asarray(e.get("u", [0, 0, -1.0]), float); value = "imposed displacement $\\mathbf{u} = (" + ", ".join(f"{v:g}" for v in e.get("u", [])) + ")$ mm" + (", ramped" if e.get("u") else "")
        elif t == "pressure":
            vec = None; value = f"pressure $p = {e.get('p', 0):g}$ MPa"
        elif t in ("traction", "edge_load", "plan_load"):
            vec = np.asarray(e.get("p", e.get("q", [0, 0, -1.0])) if t != "plan_load" else [0, 0, -1.0], float).ravel()[:3]; value = t.replace("_", " ")
        else:
            vec = np.array([0, 0, -1.0]); value = t or "load"
        kinds = sorted({g[0] for g in geo}) or ["body"]
        g = G.of("load", value); load_poly, load_cone, load_lines = g["poly"], g["cone"], g["lines"]
        for kind, pts, normal in geo:
            if kind == "surface":
                for tri in pts:
                    load_poly.polygon(tri, lift=0.4 * normal)
                c = np.mean(np.vstack(pts), axis=0); at = [c]
            else:
                load_lines.append([pts[0].tolist(), pts[-1].tolist()]); at = [pts[0], 0.5 * (pts[0] + pts[-1]), pts[-1]]
            v = np.asarray(-normal if vec is None else vec, float); v /= np.linalg.norm(v) or 1.0
            for p in at:
                load_cone.add(*_cone(p, v, 1.3 * L, 1.1 * r)); load_lines.append([(p - 3.0 * L * v).tolist(), (p - 1.3 * L * v).tolist()])
        pts_all = [np.vstack(g[1]) if g[0] == "surface" else np.vstack(g[1]) for g in geo]
        cen = np.mean(np.vstack(pts_all), axis=0) if pts_all else np.zeros(3)
        items.append(dict(what="load", kind=" + ".join(kinds), type=value, at=cen.round(2).tolist(), where=f"{len(geo)} {'facets' if kinds == ['surface'] else 'entities'}",
                          _faces=[_face(np.vstack(g[1]), g[2]) for g in geo if g[0] == "surface"]))
    return G.finish(items)
